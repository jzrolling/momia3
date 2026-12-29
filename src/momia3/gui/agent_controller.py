"""Thread-safe GUI controller bridging ``momia3.agent`` tools to ``MainShell``.

Marshals worker-thread agent tool calls onto the Qt main thread cleanly via a
queued signal + ``threading.Event`` (compatible with PyQt6 and PySide6 without
``Q_ARG`` quirks), keeping ``MainShell``, ``WorkflowDagPanel``, ``NodeParamInspector``,
``ProjectSidebar``, and Napari preview layers synchronized in real time.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
from qtpy.QtCore import QObject, Qt, QThread, Signal, Slot
from qtpy.QtWidgets import QMessageBox

if TYPE_CHECKING:  # pragma: no cover
    from momia3.agent.controller import ActionRecord, AsyncJobHandle, ExecutionScope
    from momia3.pipeline.dag import (
        DagExecutionResult,
        DagOpDescriptor,
        DagWorkflow,
    )

__all__ = ["GuiActionController"]


class _MainThreadBridge(QObject):
    """Executes queued callables on the Qt GUI main thread."""

    _wake = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._queue: deque[tuple[Callable[[], Any], list[Any], list[BaseException], threading.Event]] = deque()
        self._wake.connect(self._drain, Qt.QueuedConnection)

    @Slot()
    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    return
                fn, res_box, err_box, done = self._queue.popleft()
            try:
                res_box.append(fn())
            except BaseException as exc:
                err_box.append(exc)
            finally:
                done.set()

    def invoke(self, fn: Callable[[], Any]) -> Any:
        if QThread.currentThread() == self.thread():
            return fn()
        done = threading.Event()
        res_box: list[Any] = []
        err_box: list[BaseException] = []
        with self._lock:
            self._queue.append((fn, res_box, err_box, done))
        self._wake.emit()
        done.wait()
        if err_box:
            raise err_box[0]
        return res_box[0] if res_box else None


class GuiActionController:
    """``AgentController`` implementation backed by a live :class:`MainShell`."""

    def __init__(self, shell: Any, *, auto_confirm: bool = False) -> None:
        self.shell = shell
        self.auto_confirm = bool(auto_confirm)
        self._bridge = _MainThreadBridge(shell)
        self._jobs: dict[str, AsyncJobHandle] = {}
        self._action_history: list[ActionRecord] = []

    def _on_main(self, fn: Callable[[], Any]) -> Any:
        return self._bridge.invoke(fn)

    def _ensure_dag_panel(self) -> Any:
        self.shell._ensure_hyperview()
        self.shell._ensure_workflow_dag()
        return self.shell._workflow_dag

    def get_catalog(self) -> dict[str, DagOpDescriptor]:
        def _do() -> dict[str, DagOpDescriptor]:
            dag = self._ensure_dag_panel()
            if dag is not None:
                return dict(dag.catalog)
            from momia3.pipeline.dag import build_dag_catalog

            return build_dag_catalog()

        return self._on_main(_do)

    def get_project_summary(self) -> dict[str, Any]:
        def _do() -> dict[str, Any]:
            proj = self.shell._dataset_panel.project.active_project
            if proj is not None:
                summary = proj.summary()
                summary["active_fov_id"] = self.shell._dataset_panel.project.active_fov_id
                summary["active_bounds"] = list(self._read_bounds_unlocked())
                return summary
            dag = self._ensure_dag_panel()
            srcs, shape_2d, _ = dag._collect_sources() if dag is not None else ({}, None, "")
            return {
                "name": "gui_workspace",
                "root": None,
                "pixel_microns": self._read_pixel_microns_unlocked(),
                "channels": list(srcs.keys()),
                "n_fovs": 1 if srcs else 0,
                "image_shape_hw": list(shape_2d) if shape_2d else None,
                "active_bounds": list(self._read_bounds_unlocked()),
                "calibrations": {},
                "pipelines": [],
            }

        return self._on_main(_do)

    def get_sources(self) -> dict[str, np.ndarray]:
        def _do() -> dict[str, np.ndarray]:
            dag = self._ensure_dag_panel()
            if dag is None:
                return {}
            srcs, _, _ = dag._collect_sources()
            return {k: np.asarray(v) for k, v in srcs.items()}

        return self._on_main(_do)

    def _read_bounds_unlocked(self) -> tuple[int, int, int, int]:
        dag = self._ensure_dag_panel()
        if dag is None:
            return (0, 256, 0, 256)
        _, shape_2d, _ = dag._collect_sources()
        if shape_2d is None:
            return (0, 256, 0, 256)
        roi = dag._roi_bounds_from_viewer(shape_2d)
        if roi is not None:
            return roi
        h, w = shape_2d
        if h * w <= 512 * 512:
            return (0, h, 0, w)
        cy, cx = h // 2, w // 2
        return (max(0, cy - 128), min(h, cy + 128), max(0, cx - 128), min(w, cx + 128))

    def get_bounds(self) -> tuple[int, int, int, int]:
        return self._on_main(self._read_bounds_unlocked)

    def set_bounds(self, bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        def _do() -> tuple[int, int, int, int]:
            dag = self._ensure_dag_panel()
            if dag is None:
                return bounds
            _, shape_2d, _ = dag._collect_sources()
            h, w = shape_2d or (bounds[1], bounds[3])
            y0 = max(0, min(h - 1, int(bounds[0])))
            x0 = max(0, min(w - 1, int(bounds[2])))
            y1 = max(y0 + 1, min(h, int(bounds[1])))
            x1 = max(x0 + 1, min(w, int(bounds[3])))
            rect = np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float)
            viewer = dag.viewer
            if "Magic Wand ROI" in viewer.layers:
                viewer.layers["Magic Wand ROI"].data = [rect]
            else:
                viewer.add_shapes([rect], shape_type="rectangle", name="Magic Wand ROI", edge_color="#22d3ee")
            return (y0, y1, x0, x1)

        return self._on_main(_do)

    def select_fov(self, fov_id: int, *, frame: int = 0) -> dict[str, Any]:
        def _do() -> dict[str, Any]:
            proj = self.shell._dataset_panel.project.active_project
            if proj is None:
                raise RuntimeError("No active Project loaded in ProjectSidebar.")
            self.shell._load_project_fov(proj, int(fov_id), calibrated=False)
            hv = self.shell._viewer_panel._hyperview
            if hv is not None and hasattr(hv.viewer, "dims"):
                step = list(hv.viewer.dims.current_step)
                if step:
                    step[0] = int(frame)
                    hv.viewer.dims.current_step = tuple(step)
            return {
                "fov_id": int(fov_id),
                "frame": int(frame),
                "bounds": list(self._read_bounds_unlocked()),
            }

        return self._on_main(_do)

    def _read_pixel_microns_unlocked(self) -> float | None:
        proj = self.shell._dataset_panel.project.active_project
        if proj is not None:
            return float(getattr(proj, "pixel_microns", 0.065))
        return 0.065

    def get_pixel_microns(self) -> float | None:
        return self._on_main(self._read_pixel_microns_unlocked)

    def get_workflow(self) -> DagWorkflow:
        def _do() -> DagWorkflow:
            dag = self._ensure_dag_panel()
            if dag is not None:
                return dag.workflow.copy()
            from momia3.pipeline.dag import DagWorkflow

            return DagWorkflow()

        return self._on_main(_do)

    def set_workflow(
        self,
        workflow: DagWorkflow,
        *,
        description: str = "update workflow",
        edited_nodes: Sequence[str] = (),
        upstream_fix_nodes: Sequence[str] = (),
    ) -> ActionRecord:
        from momia3.agent.controller import ActionRecord

        rec = ActionRecord(
            action_id=uuid.uuid4().hex[:8],
            description=description,
            edited_nodes=list(edited_nodes),
            upstream_fix_nodes=list(upstream_fix_nodes),
        )

        def _do() -> ActionRecord:
            if not self.shell._workflow_mode:
                self.shell.set_workflow_mode(True)
            dag = self._ensure_dag_panel()
            if dag is not None:
                dag.set_workflow(workflow.copy())
            self._action_history.append(rec)
            return rec

        return self._on_main(_do)

    def undo(self) -> bool:
        def _do() -> bool:
            dag = self._ensure_dag_panel()
            if dag is None or not getattr(dag, "_undo_stack", None):
                return False
            dag._undo()
            return True

        return self._on_main(_do)

    def get_last_result(self) -> DagExecutionResult | None:
        def _do() -> DagExecutionResult | None:
            dag = self._ensure_dag_panel()
            return dag._last_result if dag is not None else None

        return self._on_main(_do)

    def get_focus_node_id(self) -> str | None:
        def _do() -> str | None:
            dag = self._ensure_dag_panel()
            return dag.workflow.active_node if dag is not None else None

        return self._on_main(_do)

    def set_focus_node_id(self, node_id: str | None) -> None:
        def _do() -> None:
            dag = self._ensure_dag_panel()
            if dag is None:
                return
            dag.workflow.active_node = node_id
            dag.graph_view.refresh_selection_visuals()
            dag._emit_selected_node()

        self._on_main(_do)

    def execute(
        self,
        *,
        scope: ExecutionScope = "roi",
        focus_node_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> DagExecutionResult:
        from momia3.gui.dag_engine import execute_dag as gui_execute_dag

        def _do() -> DagExecutionResult:
            if not self.shell._workflow_mode:
                self.shell.set_workflow_mode(True)
            dag = self._ensure_dag_panel()
            srcs, shape_2d, ctx_key = dag._collect_sources()
            if shape_2d is None or not srcs:
                raise RuntimeError("No source image loaded in viewer.")
            is_full = scope == "fov"
            bounds = (0, shape_2d[0], 0, shape_2d[1]) if is_full else self._read_bounds_unlocked()
            fid = focus_node_id or dag.workflow.active_node
            proj_tag = (
                f"|proj={dag._project_path or ''}|fov={dag._fov_id}|batch={dag._batch_id or ''}"
                f"|cal={dag._calibration_stamp}"
            )
            res = gui_execute_dag(
                dag.workflow,
                srcs,
                bounds,
                catalog=dag.catalog,
                cache=dag._full_frame_cache if is_full else dag.cache,
                context_key=f"{ctx_key}|bounds={bounds}{proj_tag}",
                focused_node_id=fid,
                is_full_frame=is_full,
                cancel_check=cancel_check,
                tolerate_incomplete=True,
                project_path=dag._project_path,
                fov_id=dag._fov_id,
                batch_id=dag._batch_id,
            )
            dag._last_result = res
            dag._last_was_full_frame = is_full
            dag.graph_view.update_execution_outputs(res.node_outputs)
            dag._sync_focused_to_viewer()
            self.shell._on_dag_results(res, "Full frame" if is_full else "ROI")
            return res

        return self._on_main(_do)

    def request_confirmation(self, action: str, details: Mapping[str, Any]) -> bool:
        if self.auto_confirm:
            return True

        def _ask() -> bool:
            detail_lines = "\n".join(f"• {k}: {v}" for k, v in details.items())
            reply = QMessageBox.question(
                self.shell,
                "Confirm Agent Action",
                f"Allow Agent to execute '{action}'?\n\n{detail_lines}",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            return reply == QMessageBox.Yes

        return bool(self._on_main(_ask))

    def compile_pipeline(self, name: str, *, overwrite: bool = False) -> dict[str, Any]:
        wf = self.get_workflow()
        catalog = self.get_catalog()
        from momia3.pipeline.dag import export_workflow_json, validate_dag

        errors = validate_dag(wf, catalog)
        if errors:
            raise ValueError("Cannot compile invalid workflow: " + "; ".join(errors))

        payload = export_workflow_json(wf)
        payload["compiled_from"] = {
            "scope_bounds_yxyx": list(self.get_bounds()),
            "pixel_microns": self.get_pixel_microns(),
        }

        def _save_to_project() -> str | None:
            proj = self.shell._dataset_panel.project.active_project
            if proj is None:
                return None
            existing = proj.list_pipelines()
            if name in existing and not overwrite:
                raise FileExistsError(
                    f"Pipeline {name!r} already exists in project; pass overwrite=True to replace."
                )
            if not self.request_confirmation(
                "compile_project_pipeline",
                {"pipeline_name": name, "overwrite": overwrite, "n_steps": len(payload["steps"])},
            ):
                raise PermissionError(
                    f"Confirmation required before saving pipeline {name!r} to project."
                )
            saved = proj.save_pipeline(name, payload)
            self.shell._dataset_panel.project.refresh()
            return str(saved)

        saved_path = self._on_main(_save_to_project)
        if saved_path:
            payload["saved_path"] = saved_path
        return payload

    def submit_job(
        self,
        scope: ExecutionScope,
        description: str,
        fn: Callable[[], Any],
    ) -> AsyncJobHandle:
        from momia3.agent.controller import AsyncJobHandle

        jid = uuid.uuid4().hex[:10]
        handle = AsyncJobHandle(job_id=jid, scope=scope, description=description, status="running")
        self._jobs[jid] = handle
        try:
            handle.result = fn()
            handle.progress = 1.0
            handle.status = "completed"
        except Exception as exc:
            handle.error = str(exc)
            handle.status = "failed"
        return handle

    def get_job(self, job_id: str) -> AsyncJobHandle:
        return self._jobs[job_id]
