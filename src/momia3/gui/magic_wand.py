"""Magic Wand: an interactive ROI that previews an operator chain in place."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from qtpy.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, Signal
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from skimage.measure import label as cc_label

from napari.layers import Image, Labels, Points, Shapes

from ..pipeline.registry import OpSpec, StepContext, get, list_ops
from .icons import line_icon
from .theme import DARK, Tokens, build_stylesheet
from .widgets import ParamForm

__all__ = [
    "MagicWandPanel",
    "WandOpMeta",
    "WandRunResult",
    "WandStepOutput",
    "WandStepValidation",
    "build_wand_catalog",
    "execute_wand_chain",
    "export_wand_pipeline",
    "validate_wand_chain",
]

PREVIEW_PREFIX = "wand:"
RESULT_PREFIX = "wand result:"
ROI_LAYER_NAME = "Magic Wand ROI"
DEFAULT_HALO_PX = 32
MAX_LIVE_PIXELS = 512 * 512
MAX_APPLY_HISTORY = 10

PortType = Literal["image", "mask", "labels", "points", "outlines", "midlines"]
StreamType = Literal["image", "mask", "labels"]

_ARRAY_INPUT_PORTS: dict[str, StreamType] = {
    "image": "image",
    "mask": "mask",
    "labels": "labels",
}
_EXCLUDED_OPS = frozenset({
    "segment.prob_to_labels",
    "segment.prob_to_result",
    "segment.patchify",
    "segment.unpatchify",
    "segment.declump_result",
})
_TORCH_OPS = frozenset({"segment.omnipose_frame"})
_HEAVY_OPS = frozenset({"segment.omnipose_frame"})
_OPTIONAL_WIRING: dict[str, dict[str, str]] = {
    "characterize.find_puncta": {"mask": "latest_mask"},
    "outline.extract_outlines": {"intensity": "latest_image"},
    "midline.extract_midlines": {"outlines": "latest_outlines"},
}
_OVERLAY_MODES = ("Overlay (translucent)", "Contour", "Opaque")


@dataclass(frozen=True)
class WandOpMeta:
    """Descriptor for a Magic Wand compatible 2D operator."""

    spec: OpSpec
    input_port: StreamType
    output_port: PortType
    primary_input: str
    primary_output: str
    optional_wiring: Mapping[str, str] = field(default_factory=dict)
    accepts_any_stream: bool = False
    heavy: bool = False
    requires_torch: bool = False
    available: bool = True
    unavailable_reason: str = ""

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def badge(self) -> str:
        src = "any" if self.accepts_any_stream else self.input_port
        return f"{src} -> {self.output_port}"


@dataclass(frozen=True)
class WandStepValidation:
    """Validation result for one step in a Magic Wand chain."""

    index: int
    op: str
    valid: bool
    reason: str
    input_stream: StreamType
    output_stream: StreamType
    output_port: PortType | None = None
    coerced_from: StreamType | None = None


@dataclass
class WandStepOutput:
    """Preview payload produced by one step in the chain."""

    step_index: int
    op_name: str
    kind: PortType
    data: Any
    visible: bool
    elapsed_ms: float
    summary: str


@dataclass
class WandRunResult:
    """Complete execution result for a Magic Wand chain run."""

    bounds: tuple[int, int, int, int]
    outputs: list[WandStepOutput]
    mask_pixels: int | None = None
    n_instances: int | None = None
    n_points: int | None = None
    total_ms: float = 0.0


class _NonRotatingShapes(Shapes):
    """Rectangle layer whose rotation handle is folded onto the top handle."""

    def interaction_box(self, index):
        box = super().interaction_box(index)
        if box is not None:
            # Box.TOP_CENTER=7, Box.HANDLE=9. Keeping a valid handle
            # position preserves resize math while hiding the rotate affordance.
            box[9] = box[7]
        return box

    def _get_value(self, position):
        shape, vertex = super()._get_value(position)
        return shape, 7 if vertex == 9 else vertex


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _classify_output_port(spec: OpSpec) -> tuple[str, PortType] | None:
    if spec.name == "outline.extract_outlines":
        return "outlines", "outlines"
    if spec.name == "midline.extract_midlines":
        return "midlines", "midlines"
    if spec.name == "characterize.find_puncta":
        return "puncta", "points"
    output_kinds = {key: kind.rstrip("?") for key, kind in spec.outputs.items()}
    if not output_kinds or any(kind != "array" for kind in output_kinds.values()):
        return None
    primary = next(iter(output_kinds))
    if primary == "labels":
        return primary, "labels"
    if primary == "mask":
        return primary, "mask"
    if primary in ("image", "dist"):
        return primary, "image"
    return None


def build_wand_catalog() -> dict[str, WandOpMeta]:
    """Build metadata for all operators eligible for 2D ROI Magic Wand chains."""
    has_torch = _torch_available()
    catalog: dict[str, WandOpMeta] = {}
    for spec in list_ops():
        if spec.name.startswith("preview.") or spec.name in _EXCLUDED_OPS:
            continue
        required = [(k, v) for k, v in spec.inputs.items() if not v.endswith("?")]
        if len(required) != 1:
            continue
        in_key, in_kind = required[0]
        if in_kind != "array" or in_key not in _ARRAY_INPUT_PORTS:
            continue
        out_info = _classify_output_port(spec)
        if out_info is None:
            continue
        out_key, out_port = out_info
        requires_torch = spec.name in _TORCH_OPS
        available = (not requires_torch) or has_torch
        reason = "" if available else "Requires optional [inference] (torch)"
        catalog[spec.name] = WandOpMeta(
            spec=spec,
            input_port=_ARRAY_INPUT_PORTS[in_key],
            output_port=out_port,
            primary_input=in_key,
            primary_output=out_key,
            optional_wiring=_OPTIONAL_WIRING.get(spec.name, {}),
            accepts_any_stream=spec.name == "characterize.find_puncta",
            heavy=spec.name in _HEAVY_OPS,
            requires_torch=requires_torch,
            available=available,
            unavailable_reason=reason,
        )
    return catalog


def _stream_compatible(meta: WandOpMeta, stream: StreamType) -> tuple[bool, StreamType | None, str]:
    if meta.accepts_any_stream:
        return True, None, ""
    if meta.input_port == "image":
        if stream == "image":
            return True, None, ""
        return False, None, f"expects image, got {stream}"
    if meta.input_port == "mask":
        if stream == "mask":
            return True, None, ""
        if stream == "labels":
            return True, "labels", ""
        return False, None, f"expects mask/labels, got {stream}"
    if meta.input_port == "labels":
        if stream == "labels":
            return True, None, ""
        if stream == "mask":
            return True, "mask", ""
        return False, None, f"expects labels/mask, got {stream}"
    return False, None, f"unsupported input port {meta.input_port}"


def validate_wand_chain(
    chain: Sequence[Mapping[str, Any]],
    catalog: Mapping[str, WandOpMeta] | None = None,
) -> list[WandStepValidation]:
    """Validate port compatibility and dependency availability across a chain."""
    ops = catalog if catalog is not None else build_wand_catalog()
    stream: StreamType = "image"
    results: list[WandStepValidation] = []
    for index, node in enumerate(chain):
        op_name = str(node.get("op", ""))
        meta = ops.get(op_name)
        if meta is None:
            results.append(
                WandStepValidation(
                    index=index,
                    op=op_name,
                    valid=False,
                    reason=f"{op_name} is not supported in 2D Magic Wand",
                    input_stream=stream,
                    output_stream=stream,
                )
            )
            continue
        if not meta.available:
            results.append(
                WandStepValidation(
                    index=index,
                    op=op_name,
                    valid=False,
                    reason=meta.unavailable_reason or f"{op_name} is unavailable",
                    input_stream=stream,
                    output_stream=stream,
                    output_port=meta.output_port,
                )
            )
            continue
        ok, coerced, reason = _stream_compatible(meta, stream)
        if not ok:
            results.append(
                WandStepValidation(
                    index=index,
                    op=op_name,
                    valid=False,
                    reason=reason,
                    input_stream=stream,
                    output_stream=stream,
                    output_port=meta.output_port,
                )
            )
            continue
        next_stream: StreamType = (
            meta.output_port  # type: ignore[assignment]
            if meta.output_port in ("image", "mask", "labels")
            else stream
        )
        results.append(
            WandStepValidation(
                index=index,
                op=op_name,
                valid=True,
                reason="",
                input_stream=stream,
                output_stream=next_stream,
                output_port=meta.output_port,
                coerced_from=coerced,
            )
        )
        stream = next_stream
    return results


def _materialize_2d(crop: Any) -> np.ndarray:
    if hasattr(crop, "compute"):
        crop = crop.compute()
    arr = np.asarray(crop)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ROI crop, got shape {arr.shape}")
    return arr


def _filter_points_in_bounds(
    points_yx: np.ndarray,
    hy0: int,
    hx0: int,
    bounds: tuple[int, int, int, int],
) -> np.ndarray:
    y0, y1, x0, x1 = bounds
    pts = np.asarray(points_yx, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    pts = pts.reshape(-1, 2).copy()
    pts[:, 0] += hy0
    pts[:, 1] += hx0
    inside = (pts[:, 0] >= y0) & (pts[:, 0] < y1) & (pts[:, 1] >= x0) & (pts[:, 1] < x1)
    return pts[inside]


def _ring_intersects_bounds(coords_yx: np.ndarray, bounds: tuple[int, int, int, int]) -> bool:
    if len(coords_yx) == 0:
        return False
    y0, y1, x0, x1 = bounds
    cy, cx = float(coords_yx[:, 0].mean()), float(coords_yx[:, 1].mean())
    if y0 <= cy < y1 and x0 <= cx < x1:
        return True
    inside = (
        (coords_yx[:, 0] >= y0)
        & (coords_yx[:, 0] < y1)
        & (coords_yx[:, 1] >= x0)
        & (coords_yx[:, 1] < x1)
    )
    return bool(np.any(inside))


def _outlines_to_shapes(
    outlines_json: Mapping[str, Any],
    hy0: int,
    hx0: int,
    bounds: tuple[int, int, int, int],
) -> list[np.ndarray]:
    shapes: list[np.ndarray] = []
    for ring in outlines_json.values():
        xs = np.asarray(ring["x"], dtype=np.float64) + hx0
        ys = np.asarray(ring["y"], dtype=np.float64) + hy0
        if len(xs) < 3:
            continue
        poly = np.column_stack([ys, xs])
        if _ring_intersects_bounds(poly, bounds):
            shapes.append(poly)
    return shapes


def _midlines_to_shapes(
    midlines_json: Mapping[str, Any],
    hy0: int,
    hx0: int,
    bounds: tuple[int, int, int, int],
) -> list[np.ndarray]:
    paths: list[np.ndarray] = []
    for entry in midlines_json.values():
        for branch in entry.get("midline", ()):
            xs = np.asarray(branch["x"], dtype=np.float64) + hx0
            ys = np.asarray(branch["y"], dtype=np.float64) + hy0
            if len(xs) < 2:
                continue
            path = np.column_stack([ys, xs])
            if _ring_intersects_bounds(path, bounds):
                paths.append(path)
    return paths


def execute_wand_chain(
    frame: Any,
    bounds: tuple[int, int, int, int],
    chain: Sequence[Mapping[str, Any]],
    *,
    halo: int = DEFAULT_HALO_PX,
    catalog: Mapping[str, WandOpMeta] | None = None,
) -> WandRunResult:
    """Execute a Magic Wand chain over a 2D frame ROI with optional halo padding."""
    if not chain:
        raise ValueError("Add an operator to the chain.")
    ops = catalog if catalog is not None else build_wand_catalog()
    validations = validate_wand_chain(chain, ops)
    invalid = next((v for v in validations if not v.valid), None)
    if invalid is not None:
        raise ValueError(f"Step {invalid.index + 1} ({invalid.op}): {invalid.reason}")

    shape = tuple(frame.shape[-2:])
    y0, y1, x0, x1 = bounds
    halo = max(0, int(halo))
    hy0 = max(0, y0 - halo)
    hy1 = min(shape[0], y1 + halo)
    hx0 = max(0, x0 - halo)
    hx1 = min(shape[1], x1 + halo)
    cy0, cy1 = y0 - hy0, y1 - hy0
    cx0, cx1 = x0 - hx0, x1 - hx0

    crop = _materialize_2d(frame[hy0:hy1, hx0:hx1])
    t_total0 = time.perf_counter()

    latest_image: np.ndarray = crop
    latest_mask: np.ndarray | None = None
    latest_labels: np.ndarray | None = None
    latest_outlines: Any = None
    current: np.ndarray = crop
    stream: StreamType = "image"
    outputs: list[WandStepOutput] = []
    mask_pixels: int | None = None
    n_instances: int | None = None
    n_points: int | None = None

    with tempfile.TemporaryDirectory(prefix="momia3_wand_") as tmpdir:
        ctx = StepContext(step_id="magic_wand", workspace=Path(tmpdir))
        for index, (node, check) in enumerate(zip(chain, validations), start=1):
            meta = ops.get(node["op"])
            spec = meta.spec if meta is not None else get(node["op"])
            if meta is None:
                raise ValueError(f"{node['op']} is not supported in Magic Wand")

            # Prepare primary input with explicit stream coercion where allowed.
            if meta.accepts_any_stream:
                primary_val = latest_image
            elif check.coerced_from == "mask" and meta.input_port == "labels":
                primary_val = cc_label(current != 0).astype(np.int32)
            elif check.coerced_from == "labels" and meta.input_port == "mask":
                primary_val = current != 0
            else:
                primary_val = current

            op_inputs: dict[str, Any] = {meta.primary_input: primary_val}
            for opt_key, source_name in meta.optional_wiring.items():
                if source_name == "latest_image":
                    op_inputs[opt_key] = latest_image
                elif source_name == "latest_mask" and latest_mask is not None:
                    op_inputs[opt_key] = latest_mask
                elif source_name == "latest_outlines" and latest_outlines is not None:
                    op_inputs[opt_key] = latest_outlines

            params = spec.params_model.model_validate(node.get("params", {}))
            t0 = time.perf_counter()
            raw_result = spec.runner(op_inputs, params, ctx)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_out = raw_result[meta.primary_output]
            visible = bool(node.get("visible", True))

            if meta.output_port == "image":
                arr = np.asarray(raw_out)
                current = arr
                latest_image = arr
                stream = "image"
                cropped = np.ascontiguousarray(arr[cy0:cy1, cx0:cx1])
                summary = f"{cropped.dtype}"
                outputs.append(
                    WandStepOutput(index, spec.name, "image", cropped, visible, elapsed_ms, summary)
                )
            elif meta.output_port == "mask":
                arr = np.asarray(raw_out) != 0
                current = arr
                latest_mask = arr
                stream = "mask"
                cropped = np.ascontiguousarray(arr[cy0:cy1, cx0:cx1].astype(np.uint8))
                mask_pixels = int(np.count_nonzero(cropped))
                outputs.append(
                    WandStepOutput(
                        index, spec.name, "mask", cropped, visible, elapsed_ms, f"{mask_pixels} px"
                    )
                )
            elif meta.output_port == "labels":
                arr = np.asarray(raw_out)
                if not np.issubdtype(arr.dtype, np.integer):
                    arr = arr.astype(np.int32)
                current = arr
                latest_labels = arr
                latest_mask = arr != 0
                stream = "labels"
                cropped = np.ascontiguousarray(arr[cy0:cy1, cx0:cx1])
                mask_pixels = int(np.count_nonzero(cropped))
                unique_ids = np.unique(cropped)
                n_instances = int(np.count_nonzero(unique_ids))
                outputs.append(
                    WandStepOutput(
                        index,
                        spec.name,
                        "labels",
                        cropped,
                        visible,
                        elapsed_ms,
                        f"{n_instances} inst · {mask_pixels} px",
                    )
                )
            elif meta.output_port == "points":
                pts = _filter_points_in_bounds(np.asarray(raw_out), hy0, hx0, bounds)
                n_points = int(len(pts))
                outputs.append(
                    WandStepOutput(
                        index, spec.name, "points", pts, visible, elapsed_ms, f"{n_points} pts"
                    )
                )
            elif meta.output_port == "outlines":
                latest_outlines = raw_out
                shapes = _outlines_to_shapes(raw_out, hy0, hx0, bounds)
                outputs.append(
                    WandStepOutput(
                        index,
                        spec.name,
                        "outlines",
                        shapes,
                        visible,
                        elapsed_ms,
                        f"{len(shapes)} outlines",
                    )
                )
            elif meta.output_port == "midlines":
                paths = _midlines_to_shapes(raw_out, hy0, hx0, bounds)
                outputs.append(
                    WandStepOutput(
                        index,
                        spec.name,
                        "midlines",
                        paths,
                        visible,
                        elapsed_ms,
                        f"{len(paths)} branches",
                    )
                )

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    return WandRunResult(
        bounds=bounds,
        outputs=outputs,
        mask_pixels=mask_pixels,
        n_instances=n_instances,
        n_points=n_points,
        total_ms=total_ms,
    )


def export_wand_pipeline(chain: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return a clean JSON-serializable step list for pipeline reuse."""
    return [
        {
            "op": str(node["op"]),
            "params": dict(node.get("params", {})),
        }
        for node in chain
    ]


def _short_params(params: Mapping[str, Any], limit: int = 2) -> str:
    items = [f"{key}={value!r}" for key, value in list(params.items())[:limit]]
    return ", ".join(items)


def _auto_contrast_limits(arr: np.ndarray) -> tuple[float, float]:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return (0.0, 1.0)
    lo = float(np.percentile(finite, 1.0))
    hi = float(np.percentile(finite, 99.5))
    if hi <= lo:
        lo = float(finite.min())
        hi = float(finite.max())
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)


class _WorkerSignals(QObject):
    finished = Signal(int, object, str, bool)  # request_id, result_or_none, error_text, is_full_frame


class _WandWorker(QRunnable):
    def __init__(
        self,
        request_id: int,
        frame: Any,
        bounds: tuple[int, int, int, int],
        chain: list[dict[str, Any]],
        halo: int,
        catalog: Mapping[str, WandOpMeta],
        is_full_frame: bool = False,
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.frame = frame
        self.bounds = bounds
        self.chain = chain
        self.halo = halo
        self.catalog = catalog
        self.is_full_frame = is_full_frame
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            result = execute_wand_chain(
                self.frame,
                self.bounds,
                self.chain,
                halo=self.halo,
                catalog=self.catalog,
            )
            self.signals.finished.emit(self.request_id, result, "", self.is_full_frame)
        except Exception as exc:
            self.signals.finished.emit(self.request_id, None, str(exc), self.is_full_frame)


class MagicWandPanel(QWidget):
    """Right-side controls for the in-canvas Magic Wand ROI."""

    pipeline_exported = Signal(list)

    def __init__(
        self,
        viewer: Any,
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.tokens = tokens or Tokens()
        self.setObjectName("MagicWandPanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(build_stylesheet(self.tokens))
        self._roi_layer = None
        self._chain: list[dict[str, Any]] = []
        self._active_node: dict[str, Any] | None = None
        self._form: ParamForm | None = None
        self._building = False
        self._syncing_layers = False
        self._awaiting_draw = False
        self._preview_visible = True
        self._preview_layers: dict[int, Any] = {}
        self._result_layers: dict[int, Any] = {}
        self._current_applied: WandRunResult | None = None
        self._apply_undo_stack: list[WandRunResult | None] = []
        self._pending_apply_request_id: int | None = None
        self._request_id = 0
        self._active_workers: set[_WandWorker] = set()
        self._last_result: WandRunResult | None = None
        self._disposed = False
        self.destroyed.connect(self._mark_disposed)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._run_preview)
        self._catalog = build_wand_catalog()
        self._build_ui()
        self._refresh_sources()
        self.viewer.layers.events.inserted.connect(self._refresh_sources)
        self.viewer.layers.events.removed.connect(self._refresh_sources)
        self.viewer.layers.selection.events.active.connect(self._on_active_layer)
        self.viewer.dims.events.current_step.connect(self._on_dim_step)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(
            self.tokens.space(1.0),
            self.tokens.space(1.0),
            self.tokens.space(1.0),
            self.tokens.space(1.0),
        )
        root.setSpacing(self.tokens.space(0.7))

        title = QLabel("MAGIC WAND")
        title.setProperty("role", "section")
        root.addWidget(title)
        hint = QLabel("Drag a box on the image, then tune the chain. Results update inside the box.")
        hint.setWordWrap(True)
        hint.setProperty("role", "dim")
        root.addWidget(hint)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Source"))
        self.source_combo = QComboBox()
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        source_row.addWidget(self.source_combo, 1)
        root.addLayout(source_row)

        draw_row = QHBoxLayout()
        self.draw_button = QPushButton("Draw ROI")
        self.draw_button.setIcon(line_icon("wand"))
        self.draw_button.clicked.connect(self._draw_roi)
        draw_row.addWidget(self.draw_button)
        self.live_check = QCheckBox("Live preview")
        self.live_check.setChecked(True)
        self.live_check.toggled.connect(self._on_live_toggled)
        draw_row.addWidget(self.live_check)
        draw_row.addStretch(1)
        root.addLayout(draw_row)

        overlay_row = QHBoxLayout()
        overlay_row.addWidget(QLabel("Display"))
        self.overlay_combo = QComboBox()
        self.overlay_combo.addItems(_OVERLAY_MODES)
        self.overlay_combo.currentTextChanged.connect(self._apply_overlay_style)
        overlay_row.addWidget(self.overlay_combo, 1)
        root.addLayout(overlay_row)

        chain_label = QLabel("OPERATOR CHAIN")
        chain_label.setProperty("role", "section")
        root.addWidget(chain_label)
        add_row = QHBoxLayout()
        self.op_combo = QComboBox()
        for meta in self._catalog.values():
            suffix = meta.badge if meta.available else "missing torch"
            self.op_combo.addItem(f"{meta.name}  [{suffix}]", meta.name)
            idx = self.op_combo.count() - 1
            if not meta.available:
                self.op_combo.setItemData(idx, meta.unavailable_reason, Qt.ToolTipRole)
        add_row.addWidget(self.op_combo, 1)
        self.add_button = QPushButton("+")
        self.add_button.setToolTip("Add operator")
        self.add_button.clicked.connect(self._add_selected_op)
        add_row.addWidget(self.add_button)
        root.addLayout(add_row)

        self.chain_list = QListWidget()
        self.chain_list.setMaximumHeight(self.tokens.px(136))
        self.chain_list.currentRowChanged.connect(self._on_chain_row_changed)
        self.chain_list.itemChanged.connect(self._on_chain_item_changed)
        root.addWidget(self.chain_list)
        chain_buttons = QHBoxLayout()
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self._remove_node)
        chain_buttons.addWidget(self.remove_button)
        self.up_button = QPushButton("Up")
        self.up_button.clicked.connect(lambda: self._move_node(-1))
        chain_buttons.addWidget(self.up_button)
        self.down_button = QPushButton("Down")
        self.down_button.clicked.connect(lambda: self._move_node(1))
        chain_buttons.addWidget(self.down_button)
        chain_buttons.addStretch(1)
        root.addLayout(chain_buttons)

        params_label = QLabel("PARAMETERS")
        params_label.setProperty("role", "section")
        root.addWidget(params_label)
        self.form_holder = QWidget()
        self.form_holder.setObjectName("WandFormHolder")
        self.form_layout = QVBoxLayout(self.form_holder)
        self.form_layout.setContentsMargins(0, 0, 0, 0)
        self.form_layout.setSpacing(self.tokens.space(0.5))
        form_scroll = QScrollArea()
        form_scroll.setWidgetResizable(True)
        form_scroll.setFrameShape(QScrollArea.NoFrame)
        form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        form_scroll.viewport().setObjectName("WandFormViewport")
        form_scroll.setWidget(self.form_holder)
        form_scroll.setMinimumHeight(self.tokens.px(145))
        self.form_scroll = form_scroll
        root.addWidget(form_scroll, 1)

        preview_row = QHBoxLayout()
        self.preview_button = QPushButton("Preview")
        self.preview_button.setProperty("variant", "primary")
        self.preview_button.setToolTip("Run preview on the ROI")
        self.preview_button.clicked.connect(self._run_preview)
        preview_row.addWidget(self.preview_button)
        self.hide_button = QPushButton("Hide")
        self.hide_button.setToolTip("Toggle ROI preview visibility")
        self.hide_button.clicked.connect(self._toggle_preview_visibility)
        preview_row.addWidget(self.hide_button)
        self.export_button = QPushButton("Copy JSON")
        self.export_button.setProperty("variant", "ghost")
        self.export_button.setToolTip("Copy the operator chain JSON for pipeline use")
        self.export_button.clicked.connect(self._export_pipeline)
        preview_row.addWidget(self.export_button)
        preview_row.addStretch(1)
        root.addLayout(preview_row)

        apply_row = QHBoxLayout()
        self.apply_button = QPushButton("Apply frame")
        self.apply_button.setToolTip("Run the current chain across the full active 2D frame")
        self.apply_button.clicked.connect(self._apply_to_frame)
        apply_row.addWidget(self.apply_button)
        self.undo_apply_button = QPushButton("Undo")
        self.undo_apply_button.setToolTip("Revert the last applied frame result (or cancel pending apply)")
        self.undo_apply_button.setEnabled(False)
        self.undo_apply_button.clicked.connect(self._undo_apply)
        apply_row.addWidget(self.undo_apply_button)
        self.clear_apply_button = QPushButton("Clear")
        self.clear_apply_button.setProperty("variant", "ghost")
        self.clear_apply_button.setToolTip("Remove applied full-frame result layers (undoable)")
        self.clear_apply_button.setEnabled(False)
        self.clear_apply_button.clicked.connect(self._clear_applied)
        apply_row.addWidget(self.clear_apply_button)
        apply_row.addStretch(1)
        root.addLayout(apply_row)

        self.status = QLabel("Draw a rectangle to begin.")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "dim")
        self.status.setMinimumHeight(self.tokens.px(30))
        root.addWidget(self.status)

    # ------------------------------------------------------------------
    # lifecycle / source
    # ------------------------------------------------------------------
    def activate(self) -> None:
        layer = self._ensure_roi_layer()
        if not self._chain:
            self._seed_default_chain()
        if len(layer.data) == 0:
            self._draw_roi()
        else:
            self._set_roi_mode("select", activate_layer=True)

    def _ensure_roi_layer(self):
        if self._roi_layer is not None and self._roi_layer in self.viewer.layers:
            return self._roi_layer
        self._roi_layer = _NonRotatingShapes(
            name=ROI_LAYER_NAME,
            ndim=2,
            edge_color=DARK.accent,
            edge_width=2,
            face_color="transparent",
            blending="translucent_no_depth",
        )
        self.viewer.add_layer(self._roi_layer)
        self._roi_layer.metadata["magic_wand"] = True
        self._roi_layer.events.data.connect(self._on_roi_data)
        return self._roi_layer

    def _set_roi_mode(self, mode: str, *, activate_layer: bool = False) -> None:
        if self._roi_layer is None:
            return
        try:
            self._roi_layer.mode = mode
        except Exception:
            pass
        if activate_layer:
            self.viewer.layers.selection.active = self._roi_layer

    def _draw_roi(self) -> None:
        layer = self._ensure_roi_layer()
        self._awaiting_draw = True
        layer.data = []
        self._clear_preview_layers()
        self._set_roi_mode("add_rectangle", activate_layer=True)
        self._set_status("Drag a rectangle on the image.")

    def _mark_disposed(self, *_args: Any) -> None:
        self._disposed = True
        self._preview_timer.stop()

    def _on_roi_data(self, _event=None) -> None:
        if self._roi_layer is None:
            return
        if len(self._roi_layer.data) == 0:
            self._clear_preview_layers()
            self._set_status("Draw a rectangle to begin.")
            return
        if self._awaiting_draw:
            self._awaiting_draw = False
            QTimer.singleShot(0, lambda: self._set_roi_mode("select", activate_layer=True))
        self._schedule_preview()

    def _refresh_sources(self, _event=None) -> None:
        if self._syncing_layers:
            return
        if self._roi_layer is not None and self._roi_layer not in self.viewer.layers:
            self._roi_layer = None
        for idx, layer in list(self._preview_layers.items()):
            if layer not in self.viewer.layers:
                self._preview_layers.pop(idx, None)
        for idx, layer in list(self._result_layers.items()):
            if layer not in self.viewer.layers:
                self._result_layers.pop(idx, None)
        if not self._result_layers and self._current_applied is not None:
            self._current_applied = None
            self._update_apply_buttons()
        current = self.source_combo.currentText()
        self._building = True
        try:
            self.source_combo.clear()
            names = [
                layer.name
                for layer in self.viewer.layers
                if isinstance(layer, Image)
                and not layer.name.startswith(PREVIEW_PREFIX)
                and not layer.name.startswith(RESULT_PREFIX)
            ]
            self.source_combo.addItems(names)
            if current in names:
                self.source_combo.setCurrentText(current)
            elif names:
                self.source_combo.setCurrentText(names[0])
        finally:
            self._building = False

    def _on_active_layer(self, _event=None) -> None:
        if self._building:
            return
        layer = self.viewer.layers.selection.active
        if (
            isinstance(layer, Image)
            and not layer.name.startswith(PREVIEW_PREFIX)
            and not layer.name.startswith(RESULT_PREFIX)
            and layer.name in [self.source_combo.itemText(i) for i in range(self.source_combo.count())]
        ):
            if self.source_combo.currentText() != layer.name:
                self.source_combo.setCurrentText(layer.name)

    def _on_source_changed(self, _name: str) -> None:
        if not self._building:
            self._schedule_preview()

    def _on_live_toggled(self, enabled: bool) -> None:
        if enabled:
            self._schedule_preview()

    def _on_dim_step(self, _event=None) -> None:
        self._schedule_preview()

    # ------------------------------------------------------------------
    # chain editing
    # ------------------------------------------------------------------
    def _seed_default_chain(self) -> None:
        if "preprocess.denoise" in self._catalog:
            params = self._catalog["preprocess.denoise"].spec.params_model.model_validate({}).model_dump(mode="json")
            params["method"] = "gaussian"
            params["sigma"] = 1.0
            self._chain.append({"op": "preprocess.denoise", "params": params, "visible": False})
        if "segment.threshold_segment" in self._catalog:
            params = self._catalog["segment.threshold_segment"].spec.params_model.model_validate({}).model_dump(mode="json")
            params["method"] = "local"
            params["dark_foreground"] = False
            self._chain.append({"op": "segment.threshold_segment", "params": params})
        self._refresh_chain_list()
        if self._chain:
            self.chain_list.setCurrentRow(0)

    def _add_selected_op(self) -> None:
        name = self.op_combo.currentData() or self.op_combo.currentText()
        meta = self._catalog.get(name)
        if meta is None:
            return
        if not meta.available:
            self._set_status(meta.unavailable_reason or f"{name} is unavailable.", error=True)
            return
        params = meta.spec.params_model.model_validate({}).model_dump(mode="json")
        node = {"op": name, "params": params}
        validations = validate_wand_chain(self._chain, self._catalog)
        end_stream: StreamType = validations[-1].output_stream if validations else "image"
        insert_idx = len(self._chain)
        if meta.input_port == "image" and not meta.accepts_any_stream and end_stream != "image":
            # Insert image->image preprocessing before the first non-image step.
            for idx, check in enumerate(validations):
                if check.output_stream != "image":
                    insert_idx = idx
                    break
        self._chain.insert(insert_idx, node)
        self._refresh_chain_list()
        self.chain_list.setCurrentRow(insert_idx)
        self._schedule_preview()

    def _remove_node(self) -> None:
        row = self.chain_list.currentRow()
        if 0 <= row < len(self._chain):
            self._chain.pop(row)
            self._refresh_chain_list()
            self.chain_list.setCurrentRow(min(row, len(self._chain) - 1))
            self._schedule_preview()

    def _move_node(self, delta: int) -> None:
        row = self.chain_list.currentRow()
        new_row = row + delta
        if row < 0 or not 0 <= new_row < len(self._chain):
            return
        self._chain[row], self._chain[new_row] = self._chain[new_row], self._chain[row]
        self._refresh_chain_list()
        self.chain_list.setCurrentRow(new_row)
        self._schedule_preview()

    def _format_chain_item(self, index: int, node: Mapping[str, Any], check: WandStepValidation) -> str:
        meta = self._catalog.get(node["op"])
        badge = f"[{meta.badge}]" if meta is not None else ""
        if not check.valid:
            return f"{index + 1}. {node['op']}  [INVALID: {check.reason}]"
        params_str = _short_params(node.get("params", {}))
        return f"{index + 1}. {node['op']}  {badge}\n   {params_str}"

    def _refresh_chain_list(self) -> None:
        current = self.chain_list.currentRow()
        validations = validate_wand_chain(self._chain, self._catalog)
        self.chain_list.blockSignals(True)
        self.chain_list.clear()
        for index, (node, check) in enumerate(zip(self._chain, validations)):
            item = QListWidgetItem(self._format_chain_item(index, node, check))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if node.get("visible", True) else Qt.Unchecked)
            if not check.valid:
                item.setForeground(Qt.red)
                item.setToolTip(check.reason)
            else:
                item.setToolTip("Check to show this stage's preview layer")
            self.chain_list.addItem(item)
        self.chain_list.blockSignals(False)
        if self._chain:
            self.chain_list.setCurrentRow(min(max(current, 0), len(self._chain) - 1))
        else:
            self._show_node(None)

    def _on_chain_item_changed(self, item: QListWidgetItem) -> None:
        row = self.chain_list.row(item)
        if not 0 <= row < len(self._chain):
            return
        visible = item.checkState() == Qt.Checked
        self._chain[row]["visible"] = visible
        layer = self._preview_layers.get(row + 1)
        if layer is not None and layer in self.viewer.layers:
            layer.visible = self._preview_visible and visible

    def _on_chain_row_changed(self, row: int) -> None:
        self._show_node(self._chain[row] if 0 <= row < len(self._chain) else None)

    def _show_node(self, node: dict[str, Any] | None) -> None:
        self._active_node = node
        self.form_holder = QWidget()
        self.form_holder.setObjectName("WandFormHolder")
        self.form_layout = QVBoxLayout(self.form_holder)
        self.form_layout.setContentsMargins(0, 0, 0, 0)
        self.form_layout.setSpacing(self.tokens.space(0.5))
        self.form_scroll.setWidget(self.form_holder)
        self._form = None
        if node is None:
            return
        meta = self._catalog.get(node["op"])
        if meta is None:
            return
        form = ParamForm(meta.spec.params_model)
        for name, value in node.get("params", {}).items():
            try:
                widget = form.container[name]
                if isinstance(widget.value, str) and not isinstance(value, str):
                    widget.value = "" if value is None else json.dumps(value)
                else:
                    widget.value = "" if value is None else value
            except Exception:
                continue
        form.container.changed.connect(lambda *_: self._on_form_changed(node, form))
        self._form = form
        qform = QFormLayout()
        qform.setContentsMargins(0, 0, 0, 0)
        qform.setHorizontalSpacing(self.tokens.px(8))
        qform.setVerticalSpacing(self.tokens.px(6))
        qform.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        qform.setRowWrapPolicy(QFormLayout.DontWrapRows)
        qform.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        for widget in form.container:
            label = QLabel(widget.label or widget.name.replace("_", " "))
            label.setProperty("role", "dim")
            label.setMinimumWidth(self.tokens.px(124))
            label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            native = widget.native
            if isinstance(native, QCheckBox):
                native.setText("")
            native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            native.setMinimumWidth(0)
            native.setMaximumWidth(self.tokens.px(260))
            qform.addRow(label, native)
        self.form_layout.addLayout(qform)
        self.form_layout.addStretch(1)

    def _on_form_changed(self, node: dict[str, Any], form: ParamForm) -> None:
        try:
            node["params"] = form.validated_params()
        except Exception as exc:
            self._set_status(f"Invalid parameters: {exc}", error=True)
            return
        row = self.chain_list.currentRow()
        validations = validate_wand_chain(self._chain, self._catalog)
        if 0 <= row < self.chain_list.count() and row < len(validations):
            self.chain_list.blockSignals(True)
            self.chain_list.item(row).setText(self._format_chain_item(row, node, validations[row]))
            self.chain_list.blockSignals(False)
        self._schedule_preview()

    # ------------------------------------------------------------------
    # preview & execution
    # ------------------------------------------------------------------
    def _overlay_label_style(self) -> tuple[int, float]:
        mode = self.overlay_combo.currentText()
        if mode == "Contour":
            return 2, 0.9
        if mode == "Opaque":
            return 0, 1.0
        return 0, 0.55

    def _apply_overlay_style(self, _mode: str | None = None) -> None:
        contour, opacity = self._overlay_label_style()
        for layer in list(self._preview_layers.values()) + list(self._result_layers.values()):
            if isinstance(layer, Labels) and layer in self.viewer.layers:
                layer.contour = contour
                layer.opacity = opacity

    def _toggle_preview_visibility(self) -> None:
        self._preview_visible = not self._preview_visible
        self.hide_button.setText("Hide" if self._preview_visible else "Show")
        self._refresh_preview_visibility()

    def _refresh_preview_visibility(self, *, force_hide: bool = False) -> None:
        for index, node in enumerate(self._chain, start=1):
            layer = self._preview_layers.get(index)
            if layer is not None and layer in self.viewer.layers:
                layer.visible = False if force_hide else (self._preview_visible and bool(node.get("visible", True)))

    def _clear_result_layers(self) -> None:
        for layer in list(self.viewer.layers):
            if layer.name.startswith(RESULT_PREFIX):
                self.viewer.layers.remove(layer)
        self._result_layers.clear()

    def _push_apply_history(self, snapshot: WandRunResult | None) -> None:
        self._apply_undo_stack.append(snapshot)
        if len(self._apply_undo_stack) > MAX_APPLY_HISTORY:
            self._apply_undo_stack.pop(0)

    def _update_apply_buttons(self) -> None:
        can_undo = self._pending_apply_request_id is not None or bool(self._apply_undo_stack)
        self.undo_apply_button.setEnabled(can_undo)
        self.clear_apply_button.setEnabled(self._current_applied is not None)

    def _schedule_preview(self) -> None:
        if self.live_check.isChecked():
            self._preview_timer.start()

    def _clear_preview_layers(self) -> None:
        for layer in list(self.viewer.layers):
            if layer.name.startswith(PREVIEW_PREFIX):
                self.viewer.layers.remove(layer)
        self._preview_layers.clear()

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {DARK.danger};" if error else "")

    def _source_layer(self):
        name = self.source_combo.currentText()
        if not name:
            return None
        try:
            return self.viewer.layers[name]
        except KeyError:
            return None

    def _selected_frame(self, layer) -> Any:
        data = layer.data
        if data.ndim <= 2:
            return data
        step = tuple(getattr(self.viewer.dims, "current_step", ()))
        axes = str(layer.metadata.get("hyperview_axes", ""))
        selectors: list[int | slice] = []
        if len(step) >= data.ndim:
            offset = len(step) - data.ndim
            for index in range(data.ndim):
                if index >= data.ndim - 2:
                    selectors.append(slice(None))
                else:
                    dim_size = max(1, int(data.shape[index]))
                    selectors.append(min(max(0, int(step[offset + index])), dim_size - 1))
        else:
            for index in range(data.ndim):
                axis = axes[index] if index < len(axes) else ""
                if axis in ("T", "Z") and index < len(step):
                    dim_size = max(1, int(data.shape[index]))
                    selectors.append(min(max(0, int(step[index])), dim_size - 1))
                elif index >= data.ndim - 2:
                    selectors.append(slice(None))
                else:
                    selectors.append(0)
        return data[tuple(selectors)]

    def _roi_bounds(self, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
        if self._roi_layer is None or len(self._roi_layer.data) == 0:
            return None
        points = np.asarray(self._roi_layer.data[-1], dtype=float)
        if points.ndim != 2 or len(points) < 2:
            return None
        y0, y1 = int(np.floor(points[:, 0].min())), int(np.ceil(points[:, 0].max()))
        x0, x1 = int(np.floor(points[:, 1].min())), int(np.ceil(points[:, 1].max()))
        y0, y1 = max(0, y0), min(shape[0], y1)
        x0, x1 = max(0, x0), min(shape[1], x1)
        if y1 - y0 < 2 or x1 - x0 < 2:
            return None
        return y0, y1, x0, x1

    def _has_heavy_op(self) -> bool:
        return any(
            (meta := self._catalog.get(node.get("op", ""))) is not None and meta.heavy
            for node in self._chain
        )

    def _validate_before_run(self) -> bool:
        if not self._chain:
            self._set_status("Add an operator to the chain.")
            return False
        validations = validate_wand_chain(self._chain, self._catalog)
        invalid = next((v for v in validations if not v.valid), None)
        if invalid is not None:
            self._set_status(f"Step {invalid.index + 1} ({invalid.op}): {invalid.reason}", error=True)
            return False
        return True

    def _launch_worker(
        self,
        frame: Any,
        bounds: tuple[int, int, int, int],
        *,
        halo: int,
        is_full_frame: bool,
    ) -> None:
        self._request_id += 1
        req_id = self._request_id
        chain_copy = export_wand_pipeline(self._chain)
        for idx, node in enumerate(self._chain):
            chain_copy[idx]["visible"] = bool(node.get("visible", True))
        worker = _WandWorker(
            req_id,
            frame,
            bounds,
            chain_copy,
            halo=halo,
            catalog=self._catalog,
            is_full_frame=is_full_frame,
        )
        self._active_workers.add(worker)
        worker.signals.finished.connect(
            lambda rid, res, err, full, w=worker: self._on_worker_finished(w, rid, res, err, full)
        )
        QThreadPool.globalInstance().start(worker)

    def _run_preview(self) -> None:
        layer = self._source_layer()
        if layer is None:
            self._set_status("No image source selected.", error=True)
            return
        frame = self._selected_frame(layer)
        if getattr(frame, "ndim", 0) < 2:
            self._set_status("The selected source is not a 2D image.", error=True)
            return
        bounds = self._roi_bounds(tuple(frame.shape[-2:]))
        if bounds is None:
            self._set_status("Draw a rectangle to preview.")
            return
        if not self._validate_before_run():
            return
        y0, y1, x0, x1 = bounds
        area = (y1 - y0) * (x1 - x0)
        # Skip automatic live updates for heavy ops or oversized ROIs; manual click still runs.
        if self.sender() is self._preview_timer and (self._has_heavy_op() or area > MAX_LIVE_PIXELS):
            self._set_status(
                f"ROI {x1 - x0} x {y1 - y0} px · live preview paused (heavy/large) · click Preview chain"
            )
            return
        self._set_status(f"Computing ROI {x1 - x0} x {y1 - y0} px…")
        self._launch_worker(frame, bounds, halo=DEFAULT_HALO_PX, is_full_frame=False)

    def _apply_to_frame(self) -> None:
        layer = self._source_layer()
        if layer is None:
            self._set_status("No image source selected.", error=True)
            return
        frame = self._selected_frame(layer)
        if getattr(frame, "ndim", 0) < 2:
            self._set_status("The selected source is not a 2D image.", error=True)
            return
        if not self._validate_before_run():
            return
        h, w = int(frame.shape[-2]), int(frame.shape[-1])
        self._set_status(f"Applying chain to full frame ({w} x {h} px)…")
        self._launch_worker(frame, (0, h, 0, w), halo=0, is_full_frame=True)
        self._pending_apply_request_id = self._request_id
        self._update_apply_buttons()

    def _undo_apply(self) -> None:
        if self._pending_apply_request_id is not None:
            self._request_id += 1
            self._pending_apply_request_id = None
            self._update_apply_buttons()
            self._set_status("Cancelled pending full-frame apply.")
            return
        if not self._apply_undo_stack:
            return
        prev = self._apply_undo_stack.pop()
        if prev is None:
            self._clear_result_layers()
            self._current_applied = None
            self._refresh_preview_visibility()
            self._set_status("Reverted applied frame result.")
        else:
            self._sync_output_layers(prev, self._result_layers, RESULT_PREFIX, apply_visibility=False)
            self._current_applied = prev
            self._refresh_preview_visibility(force_hide=True)
            self._set_status("Restored previous applied frame result.")
        self._update_apply_buttons()

    def _clear_applied(self) -> None:
        if self._current_applied is None and not self._result_layers:
            return
        self._push_apply_history(self._current_applied)
        self._clear_result_layers()
        self._current_applied = None
        self._refresh_preview_visibility()
        self._update_apply_buttons()
        self._set_status("Cleared applied frame result (Undo available).")

    def _export_pipeline(self) -> None:
        if not self._chain:
            self._set_status("Nothing to export — add an operator first.", error=True)
            return
        pipeline = export_wand_pipeline(self._chain)
        payload = json.dumps(pipeline, indent=2)
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(payload)
        self.pipeline_exported.emit(pipeline)
        self._set_status(f"Copied {len(pipeline)}-step pipeline JSON to clipboard.")

    def _on_worker_finished(
        self,
        worker: _WandWorker,
        request_id: int,
        result: WandRunResult | None,
        error_text: str,
        is_full_frame: bool,
    ) -> None:
        self._active_workers.discard(worker)
        if self._pending_apply_request_id == request_id:
            self._pending_apply_request_id = None
        if self._disposed or request_id != self._request_id:
            if not self._disposed:
                self._update_apply_buttons()
            return
        try:
            if error_text or result is None:
                self._update_apply_buttons()
                self._set_status(f"Preview failed: {error_text}", error=True)
                return
            self._last_result = result
            if is_full_frame:
                self._push_apply_history(self._current_applied)
                self._current_applied = result
            target_map = self._result_layers if is_full_frame else self._preview_layers
            prefix = RESULT_PREFIX if is_full_frame else PREVIEW_PREFIX
            self._sync_output_layers(result, target_map, prefix, apply_visibility=not is_full_frame)
            if is_full_frame:
                self._refresh_preview_visibility(force_hide=True)
            self._update_apply_buttons()
            y0, y1, x0, x1 = result.bounds
            details = [f"{x1 - x0} x {y1 - y0} px", f"{len(result.outputs)} step(s)", f"{result.total_ms:.0f} ms"]
            if result.n_instances is not None:
                details.append(f"{result.n_instances} instances")
            elif result.mask_pixels is not None:
                details.append(f"mask {result.mask_pixels} px")
            if result.n_points is not None:
                details.append(f"{result.n_points} puncta")
            scope = "full frame" if is_full_frame else "in place"
            self._set_status(
                f"{'Applied' if is_full_frame else 'ROI'} {' · '.join(details)} ({scope})",
                error=result.mask_pixels == 0,
            )
        except RuntimeError:
            return

    def _expected_layer_type(self, kind: PortType) -> type:
        if kind in ("mask", "labels"):
            return Labels
        if kind in ("outlines", "midlines"):
            return Shapes
        if kind == "points":
            return Points
        return Image

    def _sync_output_layers(
        self,
        result: WandRunResult,
        layer_map: dict[int, Any],
        prefix: str,
        *,
        apply_visibility: bool,
    ) -> None:
        self._syncing_layers = True
        try:
            self._sync_output_layers_inner(
                result, layer_map, prefix, apply_visibility=apply_visibility
            )
        finally:
            self._syncing_layers = False

    def _sync_output_layers_inner(
        self,
        result: WandRunResult,
        layer_map: dict[int, Any],
        prefix: str,
        *,
        apply_visibility: bool,
    ) -> None:
        y0, _, x0, _ = result.bounds
        contour, opacity = self._overlay_label_style()
        active_indices = {out.step_index for out in result.outputs}
        for stale_idx in [idx for idx in layer_map if idx not in active_indices]:
            stale_layer = layer_map.pop(stale_idx)
            if stale_layer in self.viewer.layers:
                self.viewer.layers.remove(stale_layer)

        for out in result.outputs:
            label = f"{prefix}{out.step_index} {out.op_name.split('.')[-1]}"
            expected_cls = self._expected_layer_type(out.kind)
            existing = layer_map.get(out.step_index)
            if existing is not None and (
                existing not in self.viewer.layers or not isinstance(existing, expected_cls)
            ):
                if existing in self.viewer.layers:
                    self.viewer.layers.remove(existing)
                existing = None

            if out.kind in ("mask", "labels"):
                arr = np.asarray(out.data, dtype=np.int32 if out.kind == "labels" else np.uint8)
                if existing is None:
                    layer = self.viewer.add_labels(
                        arr,
                        name=label,
                        translate=(y0, x0),
                        opacity=opacity,
                        blending="translucent_no_depth",
                    )
                    layer.contour = contour
                else:
                    layer = existing
                    layer.name = label
                    layer.translate = (y0, x0)
                    layer.data = arr
                    layer.contour = contour
                    layer.opacity = opacity
                    layer.blending = "translucent_no_depth"
            elif out.kind == "outlines":
                shapes = out.data
                if existing is None:
                    layer = self.viewer.add_shapes(
                        shapes,
                        name=label,
                        shape_type="polygon",
                        edge_color=DARK.success,
                        edge_width=1.5,
                        face_color="transparent",
                        blending="translucent_no_depth",
                    )
                else:
                    layer = existing
                    layer.name = label
                    layer.data = []
                    if shapes:
                        layer.add(shapes, shape_type="polygon")
                    layer.blending = "translucent_no_depth"
            elif out.kind == "midlines":
                paths = out.data
                if existing is None:
                    layer = self.viewer.add_shapes(
                        paths,
                        name=label,
                        shape_type="path",
                        edge_color=DARK.warning,
                        edge_width=1.5,
                        face_color="transparent",
                        blending="translucent_no_depth",
                    )
                else:
                    layer = existing
                    layer.name = label
                    layer.data = []
                    if paths:
                        layer.add(paths, shape_type="path")
                    layer.blending = "translucent_no_depth"
            elif out.kind == "points":
                pts = np.asarray(out.data, dtype=np.float64)
                if existing is None:
                    layer = self.viewer.add_points(
                        pts,
                        name=label,
                        size=5,
                        face_color=DARK.warning,
                        border_color="#111111",
                        blending="translucent_no_depth",
                    )
                else:
                    layer = existing
                    layer.name = label
                    layer.data = pts
                    layer.blending = "translucent_no_depth"
            else:
                arr = np.asarray(out.data)
                clims = _auto_contrast_limits(arr)
                if existing is None:
                    layer = self.viewer.add_image(
                        arr,
                        name=label,
                        translate=(y0, x0),
                        colormap="inferno",
                        blending="translucent_no_depth",
                        opacity=0.45,
                        contrast_limits=clims,
                    )
                else:
                    layer = existing
                    layer.name = label
                    layer.translate = (y0, x0)
                    layer.data = arr
                    layer.contrast_limits = clims
                    layer.blending = "translucent_no_depth"

            layer.visible = (self._preview_visible and out.visible) if apply_visibility else True
            layer_map[out.step_index] = layer

        # Ensure later pipeline steps sit above earlier ones, with interactive ROI on top.
        for out in result.outputs:
            layer = layer_map.get(out.step_index)
            if layer is not None and layer in self.viewer.layers:
                try:
                    idx = self.viewer.layers.index(layer)
                    if idx < len(self.viewer.layers) - 1:
                        self.viewer.layers.move(idx, len(self.viewer.layers))
                except Exception:
                    pass

        if self._roi_layer is not None and self._roi_layer in self.viewer.layers:
            try:
                idx = self.viewer.layers.index(self._roi_layer)
                if idx < len(self.viewer.layers) - 1:
                    self.viewer.layers.move(idx, len(self.viewer.layers))
            except Exception:
                pass
