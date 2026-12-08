"""Qt adapter for the headless ComfyUI-style DAG engine (:mod:`momia3.pipeline.dag`).

All core data structures, catalog discovery, bounded LRU caching, NumPy+Pillow
thumbnail rendering, and execution live in :mod:`momia3.pipeline.dag` with zero
Qt/napari dependencies. This module converts ``thumbnail_rgb`` buffers into
``QImage`` instances for the napari canvas cards and wraps execution in
:class:`DagWorker`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from qtpy.QtCore import QObject, QRunnable, Signal
from qtpy.QtGui import QImage

from momia3.pipeline.dag import (
    MAX_DAG_CACHE_BYTES,
    MAX_LIVE_DAG_PIXELS,
    OP_GROUP_ORDER,
    PORT_COLORS,
    BoundedDagCache,
    ChannelSourceParams,
    DagEdgeSpec,
    DagExecutionResult,
    DagNodeOutput,
    DagNodeSpec,
    DagOpDescriptor,
    DagPort,
    DagWorkflow,
    MultiMeasureParams,
    PortType,
    build_dag_catalog,
    build_dag_template,
    dag_ports_compatible,
    execute_dag as _core_execute_dag,
    export_workflow_json,
    load_workflow_json,
    render_micro_thumbnail_rgb,
    topological_sort_dag,
    validate_dag,
)

__all__ = [
    "MAX_DAG_CACHE_BYTES",
    "MAX_LIVE_DAG_PIXELS",
    "OP_GROUP_ORDER",
    "PORT_COLORS",
    "BoundedDagCache",
    "ChannelSourceParams",
    "DagEdgeSpec",
    "DagExecutionResult",
    "DagNodeOutput",
    "DagNodeSpec",
    "DagOpDescriptor",
    "DagPort",
    "DagWorker",
    "DagWorkflow",
    "MultiMeasureParams",
    "build_dag_catalog",
    "build_dag_template",
    "dag_ports_compatible",
    "execute_dag",
    "export_workflow_json",
    "load_workflow_json",
    "render_micro_thumbnail",
    "render_micro_thumbnail_rgb",
    "topological_sort_dag",
    "validate_dag",
]


def _rgb_to_qimage(rgb: np.ndarray | None) -> QImage | None:
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    buf = np.ascontiguousarray(rgb, dtype=np.uint8)
    th, tw, _ = buf.shape
    return QImage(buf.data, tw, th, tw * 3, QImage.Format_RGB888).copy()


def render_micro_thumbnail(
    kind: PortType,
    data: Any,
    size: tuple[int, int] = (128, 96),
) -> QImage:
    """Render an aspect-preserving micro RGB QImage thumbnail via NumPy + Pillow."""
    rgb = render_micro_thumbnail_rgb(kind, data, size=size)
    qimg = _rgb_to_qimage(rgb)
    assert qimg is not None
    return qimg


def execute_dag(
    workflow: DagWorkflow,
    sources: Mapping[str, np.ndarray],
    bounds: tuple[int, int, int, int],
    *,
    catalog: Mapping[str, DagOpDescriptor] | None = None,
    cache: BoundedDagCache | None = None,
    context_key: str = "",
    focused_node_id: str | None = None,
    is_full_frame: bool = False,
    allow_full_frame_cache: bool = False,
    cancel_check: Callable[[], bool] | None = None,
    tolerate_incomplete: bool = True,
    project_path: str | Any | None = None,
    fov_id: int | None = None,
    batch_id: str | None = None,
) -> DagExecutionResult:
    """Execute a DAG workflow and materialize ``QImage`` micro-thumbnails for GUI cards."""
    res = _core_execute_dag(
        workflow,
        sources,
        bounds,
        catalog=catalog,
        cache=cache,
        context_key=context_key,
        focused_node_id=focused_node_id,
        is_full_frame=is_full_frame,
        allow_full_frame_cache=allow_full_frame_cache,
        cancel_check=cancel_check,
        tolerate_incomplete=tolerate_incomplete,
        render_thumbnails=True,
        project_path=project_path,
        fov_id=fov_id,
        batch_id=batch_id,
    )
    for out in res.node_outputs.values():
        if out.thumbnail is None and out.thumbnail_rgb is not None:
            out.thumbnail = _rgb_to_qimage(out.thumbnail_rgb)
    return res


class _DagWorkerSignals(QObject):
    finished = Signal(int, object, str, bool)


class DagWorker(QRunnable):
    """Background worker executing a DAG with generation-id stale cancellation."""

    def __init__(
        self,
        request_id: int,
        workflow: DagWorkflow,
        sources: Mapping[str, np.ndarray],
        bounds: tuple[int, int, int, int],
        *,
        catalog: Mapping[str, DagOpDescriptor],
        cache: BoundedDagCache | None,
        context_key: str,
        focused_node_id: str | None,
        is_full_frame: bool,
        cancel_check: Callable[[], bool],
        allow_full_frame_cache: bool = False,
        project_path: str | Any | None = None,
        fov_id: int | None = None,
        batch_id: str | None = None,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.request_id = request_id
        self.workflow = workflow.copy()
        self.sources = dict(sources)
        self.bounds = bounds
        self.catalog = catalog
        self.cache = cache
        self.context_key = context_key
        self.focused_node_id = focused_node_id
        self.is_full_frame = is_full_frame
        self.allow_full_frame_cache = bool(allow_full_frame_cache)
        self.cancel_check = cancel_check
        self.project_path = project_path
        self.fov_id = fov_id
        self.batch_id = batch_id
        self.signals = _DagWorkerSignals()

    def run(self) -> None:
        try:
            res = execute_dag(
                self.workflow,
                self.sources,
                self.bounds,
                catalog=self.catalog,
                cache=self.cache,
                context_key=self.context_key,
                focused_node_id=self.focused_node_id,
                is_full_frame=self.is_full_frame,
                allow_full_frame_cache=self.allow_full_frame_cache,
                cancel_check=self.cancel_check,
                project_path=self.project_path,
                fov_id=self.fov_id,
                batch_id=self.batch_id,
            )
            self.signals.finished.emit(self.request_id, res, "", self.is_full_frame)
        except Exception as exc:
            self.signals.finished.emit(self.request_id, None, str(exc), self.is_full_frame)
