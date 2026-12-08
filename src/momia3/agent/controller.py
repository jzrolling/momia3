"""Execution controllers bridging Agent tools to headless or GUI runtimes.

Zero Qt / napari dependencies in :class:`HeadlessController` so unit tests,
CLI batches, cloud workers, and ``momia3 mcp`` operate identically without a
display server. Phase 3 GUI integration will implement ``GuiActionController``
against the same :class:`AgentController` protocol.
"""

from __future__ import annotations

import copy
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

import numpy as np

from momia3.pipeline.dag import (
    BoundedDagCache,
    DagExecutionResult,
    DagOpDescriptor,
    DagWorkflow,
    build_dag_catalog,
    build_dag_template,
    execute_dag,
    export_workflow_json,
    validate_dag,
)

__all__ = [
    "ActionRecord",
    "AgentController",
    "AsyncJobHandle",
    "ExecutionScope",
    "HeadlessController",
]

ExecutionScope = Literal["roi", "fov", "batch_group", "project_table"]


@dataclass
class ActionRecord:
    """Audit record for one workflow mutation (supports Undo & Upstream Fix UI)."""

    action_id: str
    description: str
    edited_nodes: list[str] = field(default_factory=list)
    upstream_fix_nodes: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class AsyncJobHandle:
    """Future-compatible handle for long-running batch/tile/table operations."""

    job_id: str
    scope: ExecutionScope
    description: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"] = "pending"
    progress: float = 0.0
    result: Any = None
    error: str | None = None


class AgentController(Protocol):
    """Protocol implemented by both :class:`HeadlessController` and GUI proxies."""

    def get_project_summary(self) -> dict[str, Any]: ...

    def get_catalog(self) -> dict[str, DagOpDescriptor]: ...

    def get_sources(self) -> dict[str, np.ndarray]: ...

    def get_bounds(self) -> tuple[int, int, int, int]: ...

    def set_bounds(self, bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]: ...

    def select_fov(self, fov_id: int, *, frame: int = 0) -> dict[str, Any]: ...

    def get_pixel_microns(self) -> float | None: ...

    def get_workflow(self) -> DagWorkflow: ...

    def set_workflow(
        self,
        workflow: DagWorkflow,
        *,
        description: str = "update workflow",
        edited_nodes: Sequence[str] = (),
        upstream_fix_nodes: Sequence[str] = (),
    ) -> ActionRecord: ...

    def undo(self) -> bool: ...

    def get_last_result(self) -> DagExecutionResult | None: ...

    def get_focus_node_id(self) -> str | None: ...

    def set_focus_node_id(self, node_id: str | None) -> None: ...

    def execute(
        self,
        *,
        scope: ExecutionScope = "roi",
        focus_node_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> DagExecutionResult: ...

    def request_confirmation(self, action: str, details: Mapping[str, Any]) -> bool: ...

    def compile_pipeline(self, name: str, *, overwrite: bool = False) -> dict[str, Any]: ...

    def submit_job(
        self,
        scope: ExecutionScope,
        description: str,
        fn: Callable[[], Any],
    ) -> AsyncJobHandle: ...

    def get_job(self, job_id: str) -> AsyncJobHandle: ...


class HeadlessController:
    """In-memory / ``momia3.Project``-backed controller with zero GUI dependencies."""

    def __init__(
        self,
        *,
        project: Any | None = None,
        sources: Mapping[str, np.ndarray] | None = None,
        workflow: DagWorkflow | None = None,
        bounds: tuple[int, int, int, int] | None = None,
        pixel_microns: float | None = None,
        fov_id: int = 0,
        frame: int = 0,
        use_calibrated: bool = True,
        auto_confirm: bool = False,
        confirm_callback: Callable[[str, Mapping[str, Any]], bool] | None = None,
        max_undo: int = 30,
    ) -> None:
        self.project = project
        self.fov_id = int(fov_id)
        self.frame = int(frame)
        self.use_calibrated = bool(use_calibrated)
        self.auto_confirm = bool(auto_confirm)
        self._confirm_callback = confirm_callback
        self._max_undo = max(1, int(max_undo))

        self._pixel_microns = pixel_microns
        if self._pixel_microns is None and self.project is not None:
            self._pixel_microns = float(getattr(self.project, "pixel_microns", 0.065))

        self._sources: dict[str, np.ndarray] = (
            {str(k): np.asarray(v) for k, v in sources.items()} if sources else {}
        )
        self._catalog: dict[str, DagOpDescriptor] | None = None
        self._cache = BoundedDagCache()
        self._undo_stack: list[tuple[DagWorkflow, ActionRecord]] = []
        self._action_history: list[ActionRecord] = []
        self._last_result: DagExecutionResult | None = None
        self._jobs: dict[str, AsyncJobHandle] = {}

        if workflow is not None:
            self._workflow = workflow.copy()
        else:
            ch_names = list(self.get_sources().keys()) or (
                list(self.project.channels) if self.project is not None else ["Phase"]
            )
            self._workflow = build_dag_template("Phase Bacteria", ch_names)

        self._bounds: tuple[int, int, int, int] = (
            self._clamp_bounds(bounds) if bounds is not None else self._default_bounds()
        )

    @classmethod
    def from_project(
        cls,
        project_path: str | Path,
        *,
        fov_id: int = 0,
        frame: int = 0,
        read_only: bool = False,
        auto_confirm: bool = False,
    ) -> "HeadlessController":
        from momia3.project import Project

        proj = Project.open(project_path, read_only=read_only)
        return cls(
            project=proj,
            fov_id=fov_id,
            frame=frame,
            auto_confirm=auto_confirm,
        )

    @staticmethod
    def _open_image_sources(
        image_path: str | Path,
        *,
        scene: int = 0,
        frame: int = 0,
    ) -> tuple[dict[str, np.ndarray], float | None]:
        from momia3 import io as _io

        loaded = _io.open_image(image_path, scene=scene)
        sources: dict[str, np.ndarray] = {}
        t_axis = loaded.axes.index("T") if "T" in loaded.axes else None
        for ch in loaded.channels:
            arr = np.asarray(ch.data)
            if t_axis is not None and arr.ndim > 2 and t_axis < arr.ndim:
                arr = np.take(arr, min(frame, arr.shape[t_axis] - 1), axis=t_axis)
            sources[str(ch.name)] = arr
        return sources, loaded.pixel_microns

    @classmethod
    def from_image(
        cls,
        image_path: str | Path,
        *,
        scene: int = 0,
        frame: int = 0,
        bounds: tuple[int, int, int, int] | None = None,
        pixel_microns: float | None = None,
        auto_confirm: bool = False,
    ) -> "HeadlessController":
        sources, meta_px = cls._open_image_sources(image_path, scene=scene, frame=frame)
        return cls(
            sources=sources,
            bounds=bounds,
            pixel_microns=pixel_microns if pixel_microns is not None else meta_px,
            frame=frame,
            auto_confirm=auto_confirm,
        )

    def load_project(
        self,
        project_path: str | Path,
        *,
        fov_id: int = 0,
        frame: int = 0,
        read_only: bool = False,
    ) -> dict[str, Any]:
        from momia3.project import Project

        self.project = Project.open(project_path, read_only=read_only)
        self.fov_id = int(fov_id)
        self.frame = int(frame)
        self._pixel_microns = float(getattr(self.project, "pixel_microns", 0.065))
        self._sources = self._load_sources_from_project()
        self._catalog = None
        self._cache.clear()
        self._last_result = None
        self._bounds = self._default_bounds()
        ch_names = list(self._sources.keys()) or list(self.project.channels)
        self._workflow = build_dag_template("Phase Bacteria", ch_names)
        return self.get_project_summary()

    def load_image(
        self,
        image_path: str | Path,
        *,
        scene: int = 0,
        frame: int = 0,
        pixel_microns: float | None = None,
    ) -> dict[str, Any]:
        sources, meta_px = self._open_image_sources(image_path, scene=scene, frame=frame)
        self.project = None
        self.fov_id = 0
        self.frame = int(frame)
        self._sources = sources
        self._pixel_microns = pixel_microns if pixel_microns is not None else meta_px
        self._cache.clear()
        self._last_result = None
        self._bounds = self._default_bounds()
        self._workflow = build_dag_template("Phase Bacteria", list(sources.keys()))
        return self.get_project_summary()

    def get_catalog(self) -> dict[str, DagOpDescriptor]:
        if self._catalog is None:
            proj_dir = self.project.root if self.project is not None else None
            self._catalog = build_dag_catalog(proj_dir)
        return self._catalog

    def _load_sources_from_project(self) -> dict[str, np.ndarray]:
        if self.project is None:
            return {}
        loaded: dict[str, np.ndarray] = {}
        raw_fov = self.project.open_raw_fov(self.fov_id)
        for idx, ch in enumerate(raw_fov.channels):
            if self.use_calibrated:
                loaded[str(ch.name)] = self.project.get_calibrated_frame(
                    self.fov_id, idx, t=self.frame
                )
            else:
                loaded[str(ch.name)] = self.project.get_raw_frame(
                    self.fov_id, idx, t=self.frame
                )
        return loaded

    def get_sources(self) -> dict[str, np.ndarray]:
        if not self._sources and self.project is not None:
            self._sources = self._load_sources_from_project()
        return self._sources

    def _image_hw(self) -> tuple[int, int]:
        srcs = self.get_sources()
        if not srcs:
            return (256, 256)
        first = np.asarray(next(iter(srcs.values())))
        return (int(first.shape[-2]), int(first.shape[-1]))

    def _default_bounds(self) -> tuple[int, int, int, int]:
        h, w = self._image_hw()
        # Default to full image if small, or centered 256x256 ROI on large frames
        if h * w <= 512 * 512:
            return (0, h, 0, w)
        rh = min(256, h)
        rw = min(256, w)
        y0 = max(0, (h - rh) // 2)
        x0 = max(0, (w - rw) // 2)
        return (y0, y0 + rh, x0, x0 + rw)

    def _clamp_bounds(self, bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        h, w = self._image_hw()
        y0, y1, x0, x1 = [int(v) for v in bounds]
        y0 = max(0, min(h - 1, y0))
        x0 = max(0, min(w - 1, x0))
        y1 = max(y0 + 1, min(h, y1))
        x1 = max(x0 + 1, min(w, x1))
        return (y0, y1, x0, x1)

    def get_bounds(self) -> tuple[int, int, int, int]:
        return self._bounds

    def set_bounds(self, bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        self._bounds = self._clamp_bounds(bounds)
        self._cache.clear()
        return self._bounds

    def select_fov(self, fov_id: int, *, frame: int = 0) -> dict[str, Any]:
        if self.project is None:
            raise RuntimeError("No momia3.Project is attached to this controller.")
        self.fov_id = int(fov_id)
        self.frame = int(frame)
        self._sources = self._load_sources_from_project()
        self._cache.clear()
        self._last_result = None
        self._bounds = self._clamp_bounds(self._bounds)
        return {
            "fov_id": self.fov_id,
            "frame": self.frame,
            "bounds": list(self._bounds),
            "channels": list(self._sources.keys()),
        }

    def get_pixel_microns(self) -> float | None:
        return self._pixel_microns

    def get_project_summary(self) -> dict[str, Any]:
        if self.project is not None:
            summary = self.project.summary()
            summary["active_fov_id"] = self.fov_id
            summary["active_frame"] = self.frame
            summary["active_bounds"] = list(self._bounds)
            return summary
        srcs = self.get_sources()
        h, w = self._image_hw()
        return {
            "name": "in_memory_workspace",
            "root": None,
            "pixel_microns": self._pixel_microns,
            "channels": list(srcs.keys()),
            "n_fovs": 1 if srcs else 0,
            "image_shape_hw": [h, w],
            "active_bounds": list(self._bounds),
            "calibrations": {},
            "pipelines": [],
        }

    def get_workflow(self) -> DagWorkflow:
        return self._workflow.copy()

    def set_workflow(
        self,
        workflow: DagWorkflow,
        *,
        description: str = "update workflow",
        edited_nodes: Sequence[str] = (),
        upstream_fix_nodes: Sequence[str] = (),
    ) -> ActionRecord:
        rec = ActionRecord(
            action_id=uuid.uuid4().hex[:8],
            description=description,
            edited_nodes=list(edited_nodes),
            upstream_fix_nodes=list(upstream_fix_nodes),
        )
        self._undo_stack.append((self._workflow.copy(), rec))
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)
        self._workflow = workflow.copy()
        self._action_history.append(rec)
        return rec

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        prev_wf, _ = self._undo_stack.pop()
        self._workflow = prev_wf
        self._last_result = None
        return True

    def get_last_result(self) -> DagExecutionResult | None:
        return self._last_result

    def get_focus_node_id(self) -> str | None:
        return self._workflow.active_node

    def set_focus_node_id(self, node_id: str | None) -> None:
        self._workflow.active_node = node_id

    def execute(
        self,
        *,
        scope: ExecutionScope = "roi",
        focus_node_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> DagExecutionResult:
        sources = self.get_sources()
        if not sources:
            raise RuntimeError("No source images loaded in controller.")
        h, w = self._image_hw()
        if scope == "fov":
            bounds = (0, h, 0, w)
            is_full = True
        else:
            bounds = self._bounds
            is_full = False

        batch_id: str | None = None
        if self.project is not None:
            try:
                batch_id = self.project._fov_row(int(self.fov_id)).get("batch_id")
            except Exception:
                batch_id = None
        ctx_key = f"fov={self.fov_id}:t={self.frame}:b={bounds}:batch={batch_id or ''}"
        res = execute_dag(
            self._workflow,
            sources,
            bounds,
            catalog=self.get_catalog(),
            cache=self._cache,
            context_key=ctx_key,
            focused_node_id=focus_node_id or self._workflow.active_node,
            is_full_frame=is_full,
            cancel_check=cancel_check,
            tolerate_incomplete=True,
            render_thumbnails=False,
            pixel_microns=self._pixel_microns,
            project_path=str(self.project.root) if self.project is not None else None,
            fov_id=int(self.fov_id) if self.project is not None else None,
            batch_id=batch_id,
        )
        self._last_result = res
        return res

    def request_confirmation(self, action: str, details: Mapping[str, Any]) -> bool:
        if self._confirm_callback is not None:
            return bool(self._confirm_callback(action, details))
        return self.auto_confirm

    def compile_pipeline(self, name: str, *, overwrite: bool = False) -> dict[str, Any]:
        errors = validate_dag(self._workflow, self.get_catalog())
        if errors:
            raise ValueError("Cannot compile invalid workflow: " + "; ".join(errors))

        payload = export_workflow_json(self._workflow)
        payload["compiled_from"] = {
            "scope_bounds_yxyx": list(self._bounds),
            "fov_id": self.fov_id,
            "frame": self.frame,
            "pixel_microns": self._pixel_microns,
        }

        if self.project is not None:
            existing = self.project.list_pipelines()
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
            saved_path = self.project.save_pipeline(name, payload)
            payload["saved_path"] = str(saved_path)
        return payload

    def submit_job(
        self,
        scope: ExecutionScope,
        description: str,
        fn: Callable[[], Any],
    ) -> AsyncJobHandle:
        """Synchronous-capable seam for future async batch/tile/table execution."""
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
