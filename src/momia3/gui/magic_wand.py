"""Minimalist interactive analysis composer with Magic Wand ROI preview
and an expandable drag-and-drop Pipeline Builder dialog.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import polars as pl
from qtpy.QtCore import QMimeData, QObject, QRunnable, QSize, QThreadPool, QTimer, Qt, Signal
from qtpy.QtGui import QDrag
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from skimage.measure import label as cc_label

from napari.layers import Image, Labels, Points, Shapes

from ..ops.segment import compute_dist
from ..pipeline.registry import OpSpec, StepContext, get, list_ops
from .icons import line_icon
from .theme import DARK, Tokens, build_stylesheet
from .widgets import ParamForm

__all__ = [
    "CATEGORY_SPECS",
    "MagicWandPanel",
    "PRESET_NAMES",
    "PipelineBuilderDialog",
    "PipelineComposer",
    "WandOpMeta",
    "WandRunResult",
    "WandStepOutput",
    "WandStepValidation",
    "build_preset_chain",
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

OP_MIME = "application/x-momia3-op"
ROW_MIME = "application/x-momia3-chain-row"

CategoryId = Literal["calibration", "enhance", "segment", "geometry", "measure", "characterize"]
PortType = Literal["image", "mask", "labels", "points", "outlines", "midlines", "table", "metrics"]
StreamType = Literal["image", "mask", "labels"]

CATEGORY_SPECS: tuple[tuple[CategoryId, str, str, str], ...] = (
    ("calibration", "Calibrate", "op-calibrate", "#9e9e9e"),
    ("enhance", "Enhance", "op-enhance", "#63e0e0"),
    ("segment", "Segment", "op-segment", "#2196f3"),
    ("geometry", "Geometry", "op-geometry", "#4caf50"),
    ("measure", "Measure", "op-measure", "#b388ff"),
    ("characterize", "Characterize", "op-characterize", "#ffb300"),
)
_CATEGORY_BY_ID: dict[str, tuple[str, str, str]] = {
    cid: (label, icon, color) for cid, label, icon, color in CATEGORY_SPECS
}

PRESET_NAMES = (
    "Phase Bacteria",
    "Fluorescent Cells",
    "Detect Puncta",
    "Custom",
)

_EXCLUDED_OPS = frozenset({
    "preprocess.shrink_img_local_min",
    "preprocess.illumination_correct",
    "preprocess.illumination_basicpy",
    "preprocess.bleach_correct",
    "preprocess.drift_correct",
    "segment.prob_to_labels",
    "segment.prob_to_result",
    "segment.patchify",
    "segment.unpatchify",
    "segment.declump_result",
    "segment.watershed_instances",
    "measure.colocalization",
    "localization.compartment_stats",
})
_CALIBRATION_OPS = frozenset({
    "preprocess.dark_correct",
    "preprocess.hot_pixel_correct",
    "preprocess.vignetting_correct",
    "preprocess.normalize",
})
_GEOMETRY_PROFILE_OPS = frozenset({
    "characterize.midline_profile",
    "characterize.outline_profile",
    "characterize.demographic_maps",
    "characterize.demographic_projection",
    "localization.rod_coordinates",
    "localization.rod_profile",
})
_DEFAULT_OVERRIDES: dict[str, dict[str, Any]] = {
    "preprocess.vignetting_correct": {"estimate": "single_smooth"},
}
_TORCH_OPS = frozenset({"segment.omnipose_frame"})
_HEAVY_OPS = frozenset({"segment.omnipose_frame"})
_OVERLAY_MODES = ("Contour", "Overlay (translucent)", "Opaque", "Distance transform")


@dataclass(frozen=True)
class WandOpMeta:
    """Descriptor for a 2D interactive pipeline operator."""

    spec: OpSpec
    category: CategoryId
    input_port: StreamType
    output_port: PortType
    primary_input: str
    primary_output: str
    optional_wiring: Mapping[str, str] = field(default_factory=dict)
    default_overrides: Mapping[str, Any] = field(default_factory=dict)
    accepts_any_stream: bool = False
    needs_cells: bool = False
    needs_geometry: bool = False
    heavy: bool = False
    requires_torch: bool = False
    available: bool = True
    unavailable_reason: str = ""

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def short_name(self) -> str:
        return self.spec.name.split(".", 1)[-1]

    @property
    def badge(self) -> str:
        src = "any" if self.accepts_any_stream else self.input_port
        return f"{src} -> {self.output_port}"


@dataclass(frozen=True)
class WandStepValidation:
    """Validation result for one step in a composed operator chain."""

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
    """Preview or diagnostic payload produced by one step in the chain."""

    step_index: int
    op_name: str
    kind: PortType
    data: Any
    visible: bool
    elapsed_ms: float
    summary: str


@dataclass
class WandRunResult:
    """Complete execution result for a composer chain run."""

    bounds: tuple[int, int, int, int]
    outputs: list[WandStepOutput]
    mask_pixels: int | None = None
    n_instances: int | None = None
    n_points: int | None = None
    cells_table: pl.DataFrame | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)
    total_ms: float = 0.0


class _NonRotatingShapes(Shapes):
    """Rectangle layer whose rotation handle is folded onto the top handle."""

    def interaction_box(self, index):
        box = super().interaction_box(index)
        if box is not None:
            box[9] = box[7]
        return box

    def _get_value(self, position):
        shape, vertex = super()._get_value(position)
        return shape, 7 if vertex == 9 else vertex


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _classify_category(spec: OpSpec, output_port: PortType) -> CategoryId:
    name = spec.name
    if name in _CALIBRATION_OPS:
        return "calibration"
    if name.startswith("preprocess."):
        return "enhance"
    if name == "segment.mask_qc":
        return "measure"
    if name.startswith("segment."):
        return "segment"
    if name in ("outline.extract_outlines", "midline.extract_midlines"):
        return "geometry"
    if name.startswith("measure."):
        return "measure"
    if output_port in ("points", "metrics", "table"):
        return "characterize"
    return "characterize"


def _classify_output_port(spec: OpSpec) -> tuple[str, PortType] | None:
    if spec.name == "outline.extract_outlines":
        return "outlines", "outlines"
    if spec.name == "midline.extract_midlines":
        return "midlines", "midlines"
    if spec.name == "characterize.find_puncta":
        return "puncta", "points"
    if len(spec.outputs) != 1:
        return None
    out_key, out_kind = next(iter(spec.outputs.items()))
    base_kind = out_kind.rstrip("?")
    if base_kind == "array":
        if out_key == "labels":
            return out_key, "labels"
        if out_key == "mask":
            return out_key, "mask"
        if out_key in ("image", "dist"):
            return out_key, "image"
        return None
    if base_kind in ("table", "table:cells"):
        return out_key, "table"
    if base_kind == "json":
        return out_key, "metrics"
    return None


def build_wand_catalog() -> dict[str, WandOpMeta]:
    """Build metadata for all operators eligible for interactive 2D composition."""
    has_torch = _torch_available()
    supported_inputs = {"image", "mask", "labels", "cells"}
    catalog: dict[str, WandOpMeta] = {}

    for spec in list_ops():
        if spec.name.startswith(("preview.", "io.", "gui.", "track.")) or spec.name in _EXCLUDED_OPS:
            continue
        required = {k: v for k, v in spec.inputs.items() if not v.endswith("?")}
        if not required or not set(required).issubset(supported_inputs):
            continue
        valid_req = True
        for key, kind in required.items():
            if key == "cells" and kind not in ("table", "table:cells"):
                valid_req = False
            elif key != "cells" and kind != "array":
                valid_req = False
        if not valid_req:
            continue

        out_info = _classify_output_port(spec)
        if out_info is None:
            continue
        out_key, out_port = out_info

        if "image" in required and "labels" not in required and "cells" not in required:
            input_port: StreamType = "image"
            primary_input = "image"
        elif "mask" in required:
            input_port = "mask"
            primary_input = "mask"
        elif "labels" in required:
            input_port = "labels"
            primary_input = "labels"
        elif "cells" in required:
            input_port = "labels"
            primary_input = "labels" if "labels" in spec.inputs else "cells"
        else:
            continue

        wiring: dict[str, str] = {}
        for arg_name in spec.inputs:
            if arg_name == primary_input:
                continue
            if arg_name in ("image", "intensity"):
                wiring[arg_name] = "latest_image"
            elif arg_name == "mask":
                wiring[arg_name] = "latest_mask"
            elif arg_name == "labels":
                wiring[arg_name] = "latest_labels"
            elif arg_name == "outlines":
                wiring[arg_name] = "latest_outlines"
            elif arg_name == "cells":
                wiring[arg_name] = "latest_cells"

        requires_torch = spec.name in _TORCH_OPS
        available = (not requires_torch) or has_torch
        reason = "" if available else "Requires optional [inference] (torch)"
        category = _classify_category(spec, out_port)

        catalog[spec.name] = WandOpMeta(
            spec=spec,
            category=category,
            input_port=input_port,
            output_port=out_port,
            primary_input=primary_input,
            primary_output=out_key,
            optional_wiring=wiring,
            default_overrides=_DEFAULT_OVERRIDES.get(spec.name, {}),
            accepts_any_stream=spec.name == "characterize.find_puncta",
            needs_cells=("cells" in required),
            needs_geometry=(spec.name in _GEOMETRY_PROFILE_OPS),
            heavy=(spec.name in _HEAVY_OPS),
            requires_torch=requires_torch,
            available=available,
            unavailable_reason=reason,
        )

    order = {cid: i for i, (cid, *_rest) in enumerate(CATEGORY_SPECS)}
    return dict(sorted(catalog.items(), key=lambda kv: (order.get(kv[1].category, 99), kv[0])))


def _default_params_for(meta: WandOpMeta) -> dict[str, Any]:
    params = meta.spec.params_model.model_validate({}).model_dump(mode="json")
    params.update(meta.default_overrides)
    return params


def build_preset_chain(
    preset: str,
    catalog: Mapping[str, WandOpMeta] | None = None,
) -> list[dict[str, Any]]:
    """Construct a curated beginner-friendly operator chain for a named preset."""
    ops = catalog if catalog is not None else build_wand_catalog()

    def _node(op_name: str, *, visible: bool = False, **overrides: Any) -> dict[str, Any]:
        meta = ops[op_name]
        params = _default_params_for(meta)
        params.update(overrides)
        return {"op": op_name, "params": params, "visible": visible}

    if preset == "Fluorescent Cells":
        return [
            _node("preprocess.normalize", lower_percentile=0.5, upper_percentile=99.5, dtype="float32"),
            _node("preprocess.denoise", method="gaussian", sigma=1.0),
            _node(
                "segment.threshold_segment",
                method="local",
                dark_foreground=False,
                block_size=25,
                local_offset=-0.06,
                min_size=25,
            ),
            _node("segment.declump", visible=True, min_distance=5, min_cell_size=25),
            _node("segment.mask_qc"),
            _node("measure.labels_to_cells"),
        ]
    if preset == "Detect Puncta":
        return [
            _node("preprocess.denoise", method="gaussian", sigma=0.5),
            _node("segment.threshold_segment", method="isodata", dark_foreground=False, min_size=15),
            _node("characterize.find_puncta", visible=True, smooth_sigma=0.5, log_sigma=1.0, threshold_rel=0.1),
        ]
    # Default: Phase Bacteria
    return [
        _node("preprocess.normalize", lower_percentile=0.5, upper_percentile=99.5, dtype="float32"),
        _node("preprocess.denoise", method="gaussian", sigma=1.0),
        _node(
            "segment.threshold_segment",
            method="local",
            dark_foreground=True,
            block_size=25,
            local_offset=0.06,
            min_size=25,
        ),
        _node("segment.declump", visible=True, min_distance=5, min_cell_size=25),
        _node("segment.mask_qc"),
        _node("measure.labels_to_cells"),
    ]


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
                    reason=f"{op_name} is not supported in interactive composer",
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


def _summarize_metrics(op_name: str, raw_out: Any) -> tuple[str, dict[str, Any]]:
    if op_name == "segment.mask_qc" and isinstance(raw_out, Mapping):
        total = int(raw_out.get("total_cells", 0))
        ok = bool(raw_out.get("ok", True))
        issues = list(raw_out.get("issues", []))
        frames = raw_out.get("frames") or []
        f0 = frames[0] if frames else {}
        summary = f"{total} cells · {'ok' if ok else f'{len(issues)} issue(s)'}"
        details: dict[str, Any] = {
            "ok": ok,
            "total_cells": total,
            "border_cells": int(f0.get("border_object_count", 0)),
            "small_cells": int(f0.get("small_object_count", 0)),
            "area_median": f0.get("area_median"),
            "issues": issues,
        }
        return summary, details

    if op_name == "characterize.orientation_coherence" and isinstance(raw_out, Mapping):
        coh = float(raw_out.get("coherence", 0.0))
        return f"coherence {coh:.3f}", {"coherence": coh}

    if isinstance(raw_out, Mapping):
        scalar_means: dict[str, Any] = {}
        for key, val in raw_out.items():
            if isinstance(val, (int, float, bool)):
                scalar_means[key] = val
            elif isinstance(val, list) and val and all(isinstance(v, (int, float)) for v in val):
                arr = np.asarray(val, dtype=float)
                scalar_means[f"{key}_mean"] = float(arr.mean())
        if scalar_means:
            first_k, first_v = next(iter(scalar_means.items()))
            if isinstance(first_v, float):
                summary = f"{len(raw_out)} keys · {first_k}={first_v:.3g}"
            else:
                summary = f"{len(raw_out)} keys · {first_k}={first_v}"
            return summary, scalar_means
        return f"{len(raw_out)} items", {"count": len(raw_out)}

    return str(raw_out), {"value": str(raw_out)}


def _to_polars(table_obj: Any) -> pl.DataFrame:
    if isinstance(table_obj, pl.DataFrame):
        return table_obj
    return pl.from_arrow(table_obj)


def _build_lazy_cells(
    labels_2d: np.ndarray,
    intensity_2d: np.ndarray,
    *,
    need_geometry: bool,
    outlines_json: Any | None,
    midlines_json: Any | None,
) -> tuple[Any, Any | None, Any | None]:
    from ..ops.measure import labels_to_cells as raw_labels_to_cells
    from ..ops.midline import extract_midlines, fill_cells_midline
    from ..ops.outline import extract_outlines, fill_cells_geometry
    from ..pipeline.steps import _outlines_from_json, _outlines_to_json

    cells = raw_labels_to_cells(labels_2d, 0, 0, intensity={"phase": intensity_2d})
    if not need_geometry:
        return cells, outlines_json, midlines_json

    outlines_dict = _outlines_from_json(outlines_json) if outlines_json else extract_outlines(labels_2d, intensity_2d)
    if outlines_json is None:
        outlines_json = _outlines_to_json(outlines_dict)
    cells = fill_cells_geometry(cells, outlines_dict)

    midlines_dict = extract_midlines(labels_2d, outlines_dict)
    cells = fill_cells_midline(cells, midlines_dict)
    return cells, outlines_json, midlines_json


def execute_wand_chain(
    frame: Any,
    bounds: tuple[int, int, int, int],
    chain: Sequence[Mapping[str, Any]],
    *,
    halo: int = DEFAULT_HALO_PX,
    catalog: Mapping[str, WandOpMeta] | None = None,
) -> WandRunResult:
    """Execute a composed chain over a 2D frame ROI with optional halo padding."""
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
    latest_midlines: Any = None
    latest_cells: Any = None
    has_geometry_on_cells = False
    current: np.ndarray = crop
    outputs: list[WandStepOutput] = []
    metrics: list[dict[str, Any]] = []
    mask_pixels: int | None = None
    n_instances: int | None = None
    n_points: int | None = None

    with tempfile.TemporaryDirectory(prefix="momia3_wand_") as tmpdir:
        ctx = StepContext(step_id="magic_wand", workspace=Path(tmpdir))
        for index, (node, check) in enumerate(zip(chain, validations), start=1):
            meta = ops.get(node["op"])
            spec = meta.spec if meta is not None else get(node["op"])
            if meta is None:
                raise ValueError(f"{node['op']} is not supported in composer")

            if meta.accepts_any_stream:
                primary_val: Any = latest_image
            elif check.coerced_from == "mask" and meta.input_port == "labels":
                coerced_labels = cc_label(current != 0).astype(np.int32)
                latest_labels = coerced_labels
                primary_val = coerced_labels
            elif check.coerced_from == "labels" and meta.input_port == "mask":
                primary_val = current != 0
            elif meta.primary_input == "cells":
                primary_val = None
            else:
                primary_val = current

            if meta.needs_cells and (latest_cells is None or (meta.needs_geometry and not has_geometry_on_cells)):
                labels_src = latest_labels
                if labels_src is None and latest_mask is not None:
                    labels_src = cc_label(latest_mask).astype(np.int32)
                    latest_labels = labels_src
                if labels_src is None:
                    raise ValueError(f"{spec.name} requires segmented labels or mask upstream.")
                latest_cells, latest_outlines, latest_midlines = _build_lazy_cells(
                    labels_src,
                    latest_image,
                    need_geometry=meta.needs_geometry,
                    outlines_json=latest_outlines,
                    midlines_json=latest_midlines,
                )
                has_geometry_on_cells = has_geometry_on_cells or meta.needs_geometry

            if meta.primary_input == "cells":
                primary_val = latest_cells

            op_inputs: dict[str, Any] = {meta.primary_input: primary_val}
            for opt_key, source_name in meta.optional_wiring.items():
                if source_name == "latest_image":
                    op_inputs[opt_key] = latest_image
                elif source_name == "latest_mask" and latest_mask is not None:
                    op_inputs[opt_key] = latest_mask
                elif source_name == "latest_labels" and latest_labels is not None:
                    op_inputs[opt_key] = latest_labels
                elif source_name == "latest_outlines" and latest_outlines is not None:
                    op_inputs[opt_key] = latest_outlines
                elif source_name == "latest_cells" and latest_cells is not None:
                    op_inputs[opt_key] = latest_cells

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
                cropped = np.ascontiguousarray(arr[cy0:cy1, cx0:cx1])
                outputs.append(
                    WandStepOutput(index, spec.name, "image", cropped, visible, elapsed_ms, f"{cropped.dtype}")
                )
            elif meta.output_port == "mask":
                arr = np.asarray(raw_out) != 0
                current = arr
                latest_mask = arr
                latest_labels = None
                latest_cells = None
                latest_outlines = None
                latest_midlines = None
                has_geometry_on_cells = False
                cropped = np.ascontiguousarray(arr[cy0:cy1, cx0:cx1].astype(np.uint8))
                mask_pixels = int(np.count_nonzero(cropped))
                outputs.append(
                    WandStepOutput(index, spec.name, "mask", cropped, visible, elapsed_ms, f"{mask_pixels} px")
                )
            elif meta.output_port == "labels":
                arr = np.asarray(raw_out)
                if not np.issubdtype(arr.dtype, np.integer):
                    arr = arr.astype(np.int32)
                current = arr
                latest_labels = arr
                latest_mask = arr != 0
                latest_cells = None
                latest_outlines = None
                latest_midlines = None
                has_geometry_on_cells = False
                cropped = np.ascontiguousarray(arr[cy0:cy1, cx0:cx1])
                mask_pixels = int(np.count_nonzero(cropped))
                n_instances = int(np.count_nonzero(np.unique(cropped)))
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
                    WandStepOutput(index, spec.name, "points", pts, visible, elapsed_ms, f"{n_points} pts")
                )
            elif meta.output_port == "outlines":
                latest_outlines = raw_out
                shapes = _outlines_to_shapes(raw_out, hy0, hx0, bounds)
                outputs.append(
                    WandStepOutput(index, spec.name, "outlines", shapes, visible, elapsed_ms, f"{len(shapes)} outlines")
                )
            elif meta.output_port == "midlines":
                latest_midlines = raw_out
                paths = _midlines_to_shapes(raw_out, hy0, hx0, bounds)
                outputs.append(
                    WandStepOutput(index, spec.name, "midlines", paths, visible, elapsed_ms, f"{len(paths)} branches")
                )
            elif meta.output_port == "table":
                latest_cells = raw_out
                df = _to_polars(raw_out)
                outputs.append(
                    WandStepOutput(index, spec.name, "table", df, False, elapsed_ms, f"{df.height} cells")
                )
            elif meta.output_port == "metrics":
                summary, details = _summarize_metrics(spec.name, raw_out)
                metrics.append({"op": spec.name, "summary": summary, "details": details})
                outputs.append(
                    WandStepOutput(index, spec.name, "metrics", details, False, elapsed_ms, summary)
                )

    cells_df = _to_polars(latest_cells) if latest_cells is not None else None
    total_ms = (time.perf_counter() - t_total0) * 1000.0
    return WandRunResult(
        bounds=bounds,
        outputs=outputs,
        mask_pixels=mask_pixels,
        n_instances=n_instances,
        n_points=n_points,
        cells_table=cells_df,
        metrics=metrics,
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
    finished = Signal(int, object, str, bool)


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
        self.setAutoDelete(False)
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


class _OpPaletteList(QListWidget):
    """Draggable operator catalog list inside the Pipeline Builder dialog."""

    op_activated = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("OpPaletteList")
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.itemDoubleClicked.connect(self._on_double_click)

    def _on_double_click(self, item: QListWidgetItem) -> None:
        op_name = item.data(Qt.UserRole)
        if op_name:
            self.op_activated.emit(str(op_name))

    def startDrag(self, supported_actions) -> None:
        item = self.currentItem()
        if item is None:
            return
        op_name = item.data(Qt.UserRole)
        if not op_name:
            return
        mime = QMimeData()
        mime.setData(OP_MIME, str(op_name).encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class _ChainDropList(QListWidget):
    """Reorderable operator chain list accepting external drops from the palette."""

    op_dropped = Signal(str, int)
    row_moved = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChainDropList")
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def startDrag(self, supported_actions) -> None:
        row = self.currentRow()
        if row < 0:
            return
        mime = QMimeData()
        mime.setData(ROW_MIME, str(row).encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.MoveAction)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(OP_MIME) or event.mimeData().hasFormat(ROW_MIME):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasFormat(OP_MIME) or event.mimeData().hasFormat(ROW_MIME):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def _drop_index(self, pos) -> int:
        index = self.indexAt(pos)
        if not index.isValid():
            return self.count()
        rect = self.visualRect(index)
        return index.row() + (1 if pos.y() > rect.center().y() else 0)

    def dropEvent(self, event) -> None:
        pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        target_row = self._drop_index(pos)
        mime = event.mimeData()
        if mime.hasFormat(OP_MIME):
            op_name = bytes(mime.data(OP_MIME)).decode("utf-8")
            self.op_dropped.emit(op_name, target_row)
            event.acceptProposedAction()
            return
        if mime.hasFormat(ROW_MIME):
            from_row = int(bytes(mime.data(ROW_MIME)).decode("utf-8"))
            self.row_moved.emit(from_row, target_row)
            event.acceptProposedAction()
            return
        super().dropEvent(event)


class _ChainCardWidget(QWidget):
    """Compact step card inside the builder chain list."""

    visibility_toggled = Signal(int, bool)
    remove_clicked = Signal(int)

    def __init__(
        self,
        row: int,
        meta: WandOpMeta | None,
        node: Mapping[str, Any],
        check: WandStepValidation,
        tokens: Tokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.row = row
        layout = QHBoxLayout(self)
        layout.setContentsMargins(tokens.px(4), tokens.px(4), tokens.px(4), tokens.px(4))
        layout.setSpacing(tokens.px(6))

        color = _CATEGORY_BY_ID.get(meta.category, ("", "", DARK.accent))[2] if meta else DARK.danger
        stripe = QFrame()
        stripe.setFixedSize(tokens.px(3), tokens.px(28))
        stripe.setStyleSheet(f"background-color: {DARK.danger if not check.valid else color}; border-radius: 1px;")
        stripe.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        layout.addWidget(stripe)

        grip = QLabel()
        grip.setPixmap(line_icon("grip", DARK.text_dim, 12).pixmap(12, 12))
        grip.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        layout.addWidget(grip)

        self.vis_check = QCheckBox()
        is_visual = meta is not None and meta.output_port not in ("table", "metrics")
        self.vis_check.setVisible(is_visual)
        self.vis_check.setChecked(bool(node.get("visible", True)))
        self.vis_check.setToolTip("Show or hide this step on canvas")
        self.vis_check.toggled.connect(lambda checked: self.visibility_toggled.emit(self.row, checked))
        layout.addWidget(self.vis_check)

        icon_name = _CATEGORY_BY_ID.get(meta.category, ("", "op-enhance", color))[1] if meta else "wand"
        icon_lbl = QLabel()
        icon_lbl.setPixmap(line_icon(icon_name, color if check.valid else DARK.danger, 14).pixmap(14, 14))
        icon_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        layout.addWidget(icon_lbl)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        title_str = f"{row + 1}. {meta.short_name if meta else node.get('op', '?')}"
        title = QLabel(title_str)
        title.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        if not check.valid:
            title.setStyleSheet(f"color: {DARK.danger}; font-weight: bold;")
        else:
            title.setStyleSheet("font-weight: bold;")
        text_col.addWidget(title)

        if not check.valid:
            sub_str = f"INVALID: {check.reason}"
        else:
            p_str = _short_params(node.get("params", {}))
            sub_str = p_str or (meta.badge if meta else "")
        sub = QLabel(sub_str)
        sub.setProperty("role", "dim")
        sub.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        if not check.valid:
            sub.setStyleSheet(f"color: {DARK.danger}; font-size: 10px;")
        else:
            sub.setStyleSheet(f"color: {DARK.text_dim}; font-size: 10px;")
        text_col.addWidget(sub)
        layout.addLayout(text_col, 1)

        if meta is not None and check.valid:
            badge = QLabel(meta.output_port)
            badge.setProperty("role", "chip")
            badge.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            layout.addWidget(badge)

        rm = QPushButton("×")
        rm.setObjectName("ChainRemoveButton")
        rm.setFixedSize(tokens.px(20), tokens.px(20))
        rm.setToolTip("Remove step")
        rm.clicked.connect(lambda: self.remove_clicked.emit(self.row))
        layout.addWidget(rm)


class PipelineBuilderDialog(QDialog):
    """Spacious popup dialog for drag-and-drop operator composition & tuning."""

    def __init__(
        self,
        chain: Sequence[Mapping[str, Any]],
        catalog: Mapping[str, WandOpMeta],
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self._catalog = catalog
        self._chain: list[dict[str, Any]] = copy.deepcopy(list(chain))
        self._selected_category = "all"
        self._form: ParamForm | None = None

        self.setObjectName("PipelineBuilderDialog")
        self.setWindowTitle("Edit Pipeline Steps")
        self.resize(self.tokens.px(760), self.tokens.px(560))
        self.setStyleSheet(build_stylesheet(self.tokens))
        self._build_ui()
        self._refresh_chain_list()
        if self._chain:
            self.chain_list.setCurrentRow(0)

    @property
    def chain(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._chain)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(self.tokens.space(1.5), self.tokens.space(1.5), self.tokens.space(1.5), self.tokens.space(1.5))
        root.setSpacing(self.tokens.space(1.0))

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left column: category icon strip + search + draggable operator palette
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(self.tokens.space(0.6))

        op_lbl = QLabel(f"OPERATORS ({len(self._catalog)})")
        op_lbl.setProperty("role", "section")
        left_layout.addWidget(op_lbl)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Filter operators…")
        self.search_edit.textChanged.connect(self._refresh_palette)
        left_layout.addWidget(self.search_edit)

        cat_row = QHBoxLayout()
        cat_row.setSpacing(self.tokens.px(4))
        all_btn = QToolButton()
        all_btn.setObjectName("CategoryButton")
        all_btn.setText("All")
        all_btn.setCheckable(True)
        all_btn.setAutoExclusive(True)
        all_btn.setChecked(True)
        all_btn.setToolTip("All operators")
        all_btn.clicked.connect(lambda: self._select_category("all"))
        cat_row.addWidget(all_btn)

        for cid, label, icon_kind, color in CATEGORY_SPECS:
            btn = QToolButton()
            btn.setObjectName("CategoryButton")
            btn.setIcon(line_icon(icon_kind, color, 15))
            btn.setIconSize(QSize(15, 15))
            btn.setFixedSize(self.tokens.px(28), self.tokens.px(24))
            btn.setCheckable(True)
            btn.setAutoExclusive(True)
            btn.setToolTip(label)
            btn.clicked.connect(lambda _checked=False, c=cid: self._select_category(c))
            cat_row.addWidget(btn)
        cat_row.addStretch(1)
        left_layout.addLayout(cat_row)

        self.palette_list = _OpPaletteList()
        self.palette_list.op_activated.connect(self.add_operator)
        left_layout.addWidget(self.palette_list, 1)

        hint = QLabel("Drag operators onto the chain or double-click to add.")
        hint.setProperty("role", "dim")
        hint.setWordWrap(True)
        left_layout.addWidget(hint)

        # Right column: drag-and-drop chain + parameters
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(self.tokens.space(0.6))

        chain_lbl = QLabel("PIPELINE CHAIN")
        chain_lbl.setProperty("role", "section")
        right_layout.addWidget(chain_lbl)

        self.chain_list = _ChainDropList()
        self.chain_list.setMinimumHeight(self.tokens.px(190))
        self.chain_list.currentRowChanged.connect(self._on_chain_row_changed)
        self.chain_list.op_dropped.connect(self._on_op_dropped)
        self.chain_list.row_moved.connect(self._on_row_moved)
        right_layout.addWidget(self.chain_list, 1)

        chain_btns = QHBoxLayout()
        self.up_button = QPushButton("Up")
        self.up_button.clicked.connect(lambda: self._move_node(-1))
        chain_btns.addWidget(self.up_button)
        self.down_button = QPushButton("Down")
        self.down_button.clicked.connect(lambda: self._move_node(1))
        chain_btns.addWidget(self.down_button)
        self.remove_button = QPushButton("Remove")
        self.remove_button.clicked.connect(self._remove_node)
        chain_btns.addWidget(self.remove_button)
        chain_btns.addStretch(1)
        self.copy_json_button = QPushButton("Copy JSON")
        self.copy_json_button.setProperty("variant", "ghost")
        self.copy_json_button.clicked.connect(self._copy_json)
        chain_btns.addWidget(self.copy_json_button)
        right_layout.addLayout(chain_btns)

        param_lbl = QLabel("STEP PARAMETERS")
        param_lbl.setProperty("role", "section")
        right_layout.addWidget(param_lbl)

        self.form_holder = QWidget()
        self.form_holder.setObjectName("WandFormHolder")
        self.form_layout = QVBoxLayout(self.form_holder)
        self.form_layout.setContentsMargins(0, 0, 0, 0)
        self.form_layout.setSpacing(self.tokens.space(0.5))
        self.form_scroll = QScrollArea()
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setFrameShape(QScrollArea.NoFrame)
        self.form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.form_scroll.viewport().setObjectName("WandFormViewport")
        self.form_scroll.setWidget(self.form_holder)
        self.form_scroll.setMinimumHeight(self.tokens.px(160))
        right_layout.addWidget(self.form_scroll, 1)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([self.tokens.px(290), self.tokens.px(440)])
        root.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.status_label = QLabel("")
        self.status_label.setProperty("role", "dim")
        footer.addWidget(self.status_label, 1)
        cancel = QPushButton("Cancel")
        cancel.setProperty("variant", "ghost")
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        apply_btn = QPushButton("Apply steps")
        apply_btn.setProperty("variant", "primary")
        apply_btn.clicked.connect(self.accept)
        footer.addWidget(apply_btn)
        root.addLayout(footer)

    def _select_category(self, category_id: str) -> None:
        self._selected_category = category_id
        self._refresh_palette()

    def _refresh_palette(self) -> None:
        query = self.search_edit.text().strip().lower()
        validations = validate_wand_chain(self._chain, self._catalog)
        end_stream: StreamType = validations[-1].output_stream if validations else "image"

        self.palette_list.clear()
        for meta in self._catalog.values():
            if self._selected_category != "all" and meta.category != self._selected_category:
                continue
            if query and query not in meta.name.lower() and query not in meta.spec.description.lower():
                continue
            label_cat, icon_kind, color = _CATEGORY_BY_ID[meta.category]
            compat_ok, _, _ = _stream_compatible(meta, end_stream)
            suffix = meta.badge if meta.available else "missing torch"
            item = QListWidgetItem(
                line_icon(icon_kind, color if meta.available else DARK.text_disabled, 14),
                f"{meta.short_name}   [{suffix}]",
            )
            item.setData(Qt.UserRole, meta.name)
            tip = f"{meta.name} ({label_cat})\n{meta.spec.description}"
            if not meta.available:
                tip = f"{tip}\n\nUnavailable: {meta.unavailable_reason}"
                item.setForeground(Qt.gray)
            elif not compat_ok:
                tip = f"{tip}\n\nNote: expects {meta.input_port} (chain ends with {end_stream})"
            item.setToolTip(tip)
            self.palette_list.addItem(item)

    def add_operator(self, name: str, target_row: int | None = None) -> None:
        meta = self._catalog.get(name)
        if meta is None:
            return
        if not meta.available:
            self.status_label.setText(meta.unavailable_reason or f"{name} is unavailable.")
            return
        node = {"op": name, "params": _default_params_for(meta), "visible": meta.output_port != "image"}
        if target_row is None:
            validations = validate_wand_chain(self._chain, self._catalog)
            end_stream: StreamType = validations[-1].output_stream if validations else "image"
            insert_idx = len(self._chain)
            if meta.input_port == "image" and not meta.accepts_any_stream and end_stream != "image":
                for idx, check in enumerate(validations):
                    if check.output_stream != "image":
                        insert_idx = idx
                        break
        else:
            insert_idx = max(0, min(int(target_row), len(self._chain)))
        self._chain.insert(insert_idx, node)
        self._refresh_chain_list()
        self.chain_list.setCurrentRow(insert_idx)

    def _on_op_dropped(self, op_name: str, target_row: int) -> None:
        self.add_operator(op_name, target_row=target_row)

    def _on_row_moved(self, from_row: int, target_row: int) -> None:
        if not 0 <= from_row < len(self._chain):
            return
        target = max(0, min(target_row, len(self._chain)))
        if target > from_row:
            target -= 1
        if target == from_row:
            return
        node = self._chain.pop(from_row)
        self._chain.insert(target, node)
        self._refresh_chain_list()
        self.chain_list.setCurrentRow(target)

    def _remove_at(self, row: int) -> None:
        if 0 <= row < len(self._chain):
            self._chain.pop(row)
            self._refresh_chain_list()
            if self._chain:
                self.chain_list.setCurrentRow(min(row, len(self._chain) - 1))

    def _remove_node(self) -> None:
        self._remove_at(self.chain_list.currentRow())

    def _move_node(self, delta: int) -> None:
        row = self.chain_list.currentRow()
        new_row = row + delta
        if row < 0 or not 0 <= new_row < len(self._chain):
            return
        self._chain[row], self._chain[new_row] = self._chain[new_row], self._chain[row]
        self._refresh_chain_list()
        self.chain_list.setCurrentRow(new_row)

    def _on_card_visibility(self, row: int, visible: bool) -> None:
        if 0 <= row < len(self._chain):
            self._chain[row]["visible"] = visible

    def _refresh_chain_list(self) -> None:
        current = self.chain_list.currentRow()
        validations = validate_wand_chain(self._chain, self._catalog)
        self.chain_list.blockSignals(True)
        self.chain_list.clear()
        for index, (node, check) in enumerate(zip(self._chain, validations)):
            meta = self._catalog.get(node["op"])
            item = QListWidgetItem()
            item.setSizeHint(QSize(0, self.tokens.px(44)))
            if not check.valid:
                item.setToolTip(check.reason)
            self.chain_list.addItem(item)
            card = _ChainCardWidget(index, meta, node, check, self.tokens, self.chain_list)
            card.visibility_toggled.connect(self._on_card_visibility)
            card.remove_clicked.connect(self._remove_at)
            self.chain_list.setItemWidget(item, card)
        self.chain_list.blockSignals(False)
        if self._chain:
            self.chain_list.setCurrentRow(min(max(current, 0), len(self._chain) - 1))
        else:
            self._show_node(None)
        self._refresh_palette()
        invalid = next((v for v in validations if not v.valid), None)
        if invalid:
            self.status_label.setText(f"Step {invalid.index + 1}: {invalid.reason}")
        else:
            self.status_label.setText(f"{len(self._chain)} step(s) valid.")

    def _on_chain_row_changed(self, row: int) -> None:
        self._show_node(self._chain[row] if 0 <= row < len(self._chain) else None)

    def _show_node(self, node: dict[str, Any] | None) -> None:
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
            native = widget.native
            if isinstance(native, QCheckBox):
                native.setText("")
            native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            native.setMinimumWidth(0)
            native.setMaximumWidth(self.tokens.px(250))
            qform.addRow(label, native)
        self.form_layout.addLayout(qform)
        self.form_layout.addStretch(1)

    def _on_form_changed(self, node: dict[str, Any], form: ParamForm) -> None:
        try:
            node["params"] = form.validated_params()
        except Exception as exc:
            self.status_label.setText(f"Invalid parameter: {exc}")
            return
        row = self.chain_list.currentRow()
        validations = validate_wand_chain(self._chain, self._catalog)
        if 0 <= row < self.chain_list.count() and row < len(validations):
            item = self.chain_list.item(row)
            meta = self._catalog.get(node["op"])
            card = _ChainCardWidget(row, meta, node, validations[row], self.tokens, self.chain_list)
            card.visibility_toggled.connect(self._on_card_visibility)
            card.remove_clicked.connect(self._remove_at)
            self.chain_list.setItemWidget(item, card)

    def _copy_json(self) -> None:
        payload = json.dumps(export_wand_pipeline(self._chain), indent=2)
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(payload)
        self.status_label.setText(f"Copied {len(self._chain)}-step JSON to clipboard.")


class PipelineComposer(QWidget):
    """Minimalist, intuition-first analysis panel with Preset + Quick Tune + Edit steps."""

    pipeline_exported = Signal(list)
    chain_changed = Signal(list)
    results_ready = Signal(object, str)
    roi_mode_changed = Signal(bool)

    def __init__(
        self,
        viewer: Any,
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.tokens = tokens or Tokens()
        self.setObjectName("PipelineComposer")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(build_stylesheet(self.tokens))
        self._catalog = build_wand_catalog()
        self._chain: list[dict[str, Any]] = []
        self._roi_layer = None
        self._roi_mode_enabled = False
        self._building = False
        self._syncing_tune = False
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
        self._workers_by_id: dict[int, _WandWorker] = {}
        self._last_result: WandRunResult | None = None
        self._last_display_mode = _OVERLAY_MODES[0]
        self._preview_paused = False
        self._disposed = False
        self.destroyed.connect(self._mark_disposed)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._run_preview)

        self._build_ui()
        self._apply_preset("Phase Bacteria", trigger_preview=False)
        self._refresh_sources()
        self.viewer.layers.events.inserted.connect(self._refresh_sources)
        self.viewer.layers.events.removed.connect(self._refresh_sources)
        self.viewer.layers.selection.events.active.connect(self._on_active_layer)
        self.viewer.dims.events.current_step.connect(self._on_dim_step)

    # ------------------------------------------------------------------
    # Minimalist UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(
            self.tokens.space(1.2),
            self.tokens.space(1.2),
            self.tokens.space(1.2),
            self.tokens.space(1.2),
        )
        root.setSpacing(self.tokens.space(1.0))

        # Source & preview overlay style
        src_row = QHBoxLayout()
        src_row.setSpacing(self.tokens.space(0.6))
        src_lbl = QLabel("Source")
        src_lbl.setProperty("role", "dim")
        src_row.addWidget(src_lbl)
        self.source_combo = QComboBox()
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        src_row.addWidget(self.source_combo, 1)
        self.overlay_combo = QComboBox()
        self.overlay_combo.addItems(_OVERLAY_MODES)
        self.overlay_combo.setToolTip("Preview overlay style (Contour / Fill / Distance transform)")
        self.overlay_combo.currentTextChanged.connect(self._apply_overlay_style)
        src_row.addWidget(self.overlay_combo)
        root.addLayout(src_row)

        # Preset row + Edit steps button
        preset_lbl = QLabel("RECIPE")
        preset_lbl.setProperty("role", "section")
        root.addWidget(preset_lbl)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(self.tokens.space(0.6))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(PRESET_NAMES)
        self.preset_combo.currentTextChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self.preset_combo, 1)
        self.edit_steps_button = QPushButton("Edit steps…")
        self.edit_steps_button.setFocusPolicy(Qt.NoFocus)
        self.edit_steps_button.setAutoDefault(False)
        self.edit_steps_button.setToolTip("Open drag-and-drop Pipeline Builder")
        self.edit_steps_button.clicked.connect(self.open_builder)
        preset_row.addWidget(self.edit_steps_button)
        root.addLayout(preset_row)

        self.chain_summary = QLabel("")
        self.chain_summary.setProperty("role", "dim")
        self.chain_summary.setWordWrap(True)
        root.addWidget(self.chain_summary)

        # Key intuitive controls card
        tune_lbl = QLabel("QUICK TUNE")
        tune_lbl.setProperty("role", "section")
        root.addWidget(tune_lbl)

        tune_card = QFrame()
        tune_card.setObjectName("QuickTuneCard")
        tune_layout = QVBoxLayout(tune_card)
        tune_layout.setContentsMargins(self.tokens.space(1.2), self.tokens.space(1.2), self.tokens.space(1.2), self.tokens.space(1.2))
        tune_layout.setSpacing(self.tokens.space(0.9))

        self.smooth_slider, self.smooth_spin, smooth_row = self._make_float_control(
            "Smoothing", 0.0, 4.0, 0.1, 1.0,
            "Gaussian blur radius (px) before segmentation",
        )
        self.smooth_spin.valueChanged.connect(self._on_quick_tune_changed)
        tune_layout.addLayout(smooth_row)

        self.sens_slider, self.sens_spin, sens_row = self._make_float_control(
            "Sensitivity", -0.25, 0.25, 0.01, -0.06,
            "Higher captures fainter signal; lower suppresses background noise",
        )
        self.sens_spin.valueChanged.connect(self._on_quick_tune_changed)
        tune_layout.addLayout(sens_row)

        size_row = QHBoxLayout()
        size_lbl = QLabel("Min size")
        size_lbl.setMinimumWidth(self.tokens.px(84))
        size_row.addWidget(size_lbl)
        self.min_size_slider = QSlider(Qt.Horizontal)
        self.min_size_slider.setRange(5, 300)
        self.min_size_slider.setValue(25)
        self.min_size_spin = QSpinBox()
        self.min_size_spin.setRange(1, 2000)
        self.min_size_spin.setValue(25)
        self.min_size_spin.setSuffix(" px")
        self.min_size_spin.setFixedWidth(self.tokens.px(78))
        self.min_size_slider.valueChanged.connect(self.min_size_spin.setValue)
        self.min_size_spin.valueChanged.connect(lambda v: self._sync_slider_int(self.min_size_slider, v))
        self.min_size_spin.valueChanged.connect(self._on_quick_tune_changed)
        size_row.addWidget(self.min_size_slider, 1)
        size_row.addWidget(self.min_size_spin)
        tune_layout.addLayout(size_row)

        self.split_check = QCheckBox("Split touching cells")
        self.split_check.setChecked(True)
        self.split_check.setToolTip("Separate touching bacteria via distance watershed")
        self.split_check.toggled.connect(self._on_split_toggled)
        tune_layout.addWidget(self.split_check)

        root.addWidget(tune_card)

        # ROI Preview row
        roi_row = QHBoxLayout()
        self.draw_button = QPushButton("Test in Box")
        self.draw_button.setFocusPolicy(Qt.NoFocus)
        self.draw_button.setAutoDefault(False)
        self.draw_button.setIcon(line_icon("wand"))
        self.draw_button.setToolTip("Draw a box on the image to preview quickly")
        self.draw_button.clicked.connect(self._draw_roi)
        roi_row.addWidget(self.draw_button)
        self.live_check = QCheckBox("Live")
        self.live_check.setChecked(True)
        self.live_check.setFocusPolicy(Qt.NoFocus)
        self.live_check.toggled.connect(self._on_live_toggled)
        roi_row.addWidget(self.live_check)
        roi_row.addStretch(1)
        self.hide_button = QPushButton("Hide")
        self.hide_button.setProperty("variant", "ghost")
        self.hide_button.setFocusPolicy(Qt.NoFocus)
        self.hide_button.setAutoDefault(False)
        self.hide_button.clicked.connect(self._toggle_preview_visibility)
        self.hide_button.hide()
        roi_row.addWidget(self.hide_button)
        root.addLayout(roi_row)

        root.addStretch(1)

        # Primary Apply + contextual Undo / Clear
        action_row = QHBoxLayout()
        self.apply_button = QPushButton("Apply to Frame")
        self.apply_button.setProperty("variant", "primary")
        self.apply_button.setFocusPolicy(Qt.NoFocus)
        self.apply_button.setAutoDefault(False)
        self.apply_button.setDefault(False)
        self.apply_button.setToolTip("Run the current recipe across the entire active image")
        self.apply_button.clicked.connect(self._on_apply_clicked)
        action_row.addWidget(self.apply_button, 1)

        self.undo_apply_button = QPushButton("Undo")
        self.undo_apply_button.setFocusPolicy(Qt.NoFocus)
        self.undo_apply_button.setAutoDefault(False)
        self.undo_apply_button.setToolTip("Revert the last applied frame result")
        self.undo_apply_button.clicked.connect(self._undo_apply)
        self.undo_apply_button.hide()
        action_row.addWidget(self.undo_apply_button)

        self.clear_apply_button = QPushButton("Clear")
        self.clear_apply_button.setProperty("variant", "ghost")
        self.clear_apply_button.setFocusPolicy(Qt.NoFocus)
        self.clear_apply_button.setAutoDefault(False)
        self.clear_apply_button.setToolTip("Remove applied full-frame overlay")
        self.clear_apply_button.clicked.connect(self._clear_applied)
        self.clear_apply_button.hide()
        action_row.addWidget(self.clear_apply_button)
        root.addLayout(action_row)

        self.status = QLabel("Pick a recipe, then click Test in Box or Apply to Frame.")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "dim")
        self.status.setMinimumHeight(self.tokens.px(24))
        root.addWidget(self.status)

    def _make_float_control(
        self,
        title: str,
        vmin: float,
        vmax: float,
        step: float,
        default: float,
        tooltip: str,
    ) -> tuple[QSlider, QDoubleSpinBox, QHBoxLayout]:
        row = QHBoxLayout()
        lbl = QLabel(title)
        lbl.setMinimumWidth(self.tokens.px(84))
        lbl.setToolTip(tooltip)
        row.addWidget(lbl)

        scale = round(1.0 / step)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(round(vmin * scale), round(vmax * scale))
        slider.setValue(round(default * scale))
        slider.setToolTip(tooltip)

        spin = QDoubleSpinBox()
        spin.setRange(vmin, vmax)
        spin.setSingleStep(step)
        spin.setDecimals(2 if step < 0.1 else 1)
        spin.setValue(default)
        spin.setFixedWidth(self.tokens.px(78))
        spin.setToolTip(tooltip)

        slider.valueChanged.connect(lambda val: spin.setValue(val / scale))
        spin.valueChanged.connect(lambda val: self._sync_slider_int(slider, round(val * scale)))

        row.addWidget(slider, 1)
        row.addWidget(spin)
        return slider, spin, row

    @staticmethod
    def _sync_slider_int(slider: QSlider, val: int) -> None:
        clamped = max(slider.minimum(), min(slider.maximum(), int(val)))
        if slider.value() != clamped:
            slider.blockSignals(True)
            slider.setValue(clamped)
            slider.blockSignals(False)

    # ------------------------------------------------------------------
    # Presets, Quick Tune & Builder Dialog
    # ------------------------------------------------------------------
    def _on_preset_selected(self, name: str) -> None:
        if self._building or name == "Custom":
            return
        self._apply_preset(name, trigger_preview=True)

    def _apply_preset(self, name: str, *, trigger_preview: bool) -> None:
        self._chain = build_preset_chain(name, self._catalog)
        self._building = True
        try:
            idx = self.preset_combo.findText(name)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
        finally:
            self._building = False
        self._sync_quick_tune_from_chain()
        self._refresh_chain_summary()
        self.chain_changed.emit(export_wand_pipeline(self._chain))
        if trigger_preview:
            self._schedule_preview()

    def set_chain(self, chain: Sequence[Mapping[str, Any]], *, preset_label: str = "Custom") -> None:
        self._chain = copy.deepcopy(list(chain))
        self._building = True
        try:
            idx = self.preset_combo.findText(preset_label)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
        finally:
            self._building = False
        self._sync_quick_tune_from_chain()
        self._refresh_chain_summary()
        self.chain_changed.emit(export_wand_pipeline(self._chain))
        self._schedule_preview()

    def _refresh_chain_summary(self) -> None:
        if not self._chain:
            self.chain_summary.setText("No steps — click Edit steps… to build.")
            return
        names = [str(node["op"]).split(".")[-1].replace("_", " ") for node in self._chain]
        self.chain_summary.setText(" → ".join(names))

    def _find_step(self, op_name: str) -> dict[str, Any] | None:
        return next((n for n in self._chain if n.get("op") == op_name), None)

    def _sync_quick_tune_from_chain(self) -> None:
        self._syncing_tune = True
        try:
            denoise_node = self._find_step("preprocess.denoise")
            self.smooth_slider.setEnabled(denoise_node is not None)
            self.smooth_spin.setEnabled(denoise_node is not None)
            if denoise_node is not None:
                self.smooth_spin.setValue(float(denoise_node["params"].get("sigma", 1.0)))

            thresh_node = self._find_step("segment.threshold_segment")
            puncta_node = self._find_step("characterize.find_puncta")
            if thresh_node is not None and thresh_node["params"].get("method") == "local":
                self.sens_slider.setEnabled(True)
                self.sens_spin.setEnabled(True)
                dark = bool(thresh_node["params"].get("dark_foreground", True))
                offset = float(thresh_node["params"].get("local_offset", 0.0))
                self.sens_spin.setValue(-offset if dark else offset)
            elif puncta_node is not None:
                self.sens_slider.setEnabled(True)
                self.sens_spin.setEnabled(True)
                self.sens_spin.setValue(float(puncta_node["params"].get("threshold_rel", 0.15)))
            else:
                self.sens_slider.setEnabled(False)
                self.sens_spin.setEnabled(False)

            declump_node = self._find_step("segment.declump")
            cleanup_node = self._find_step("segment.cleanup_labels")
            min_size = None
            if declump_node is not None:
                min_size = int(declump_node["params"].get("min_cell_size", 25))
            elif cleanup_node is not None:
                min_size = int(cleanup_node["params"].get("min_size", 25))
            elif thresh_node is not None:
                min_size = int(thresh_node["params"].get("min_size", 25))
            self.min_size_slider.setEnabled(min_size is not None)
            self.min_size_spin.setEnabled(min_size is not None)
            if min_size is not None:
                self.min_size_spin.setValue(min_size)

            has_seg = thresh_node is not None or declump_node is not None or cleanup_node is not None
            self.split_check.setEnabled(has_seg)
            self.split_check.setChecked(declump_node is not None)
        finally:
            self._syncing_tune = False

    def _on_quick_tune_changed(self, *_args: Any) -> None:
        if self._syncing_tune:
            return
        denoise_node = self._find_step("preprocess.denoise")
        if denoise_node is not None:
            denoise_node["params"]["sigma"] = float(self.smooth_spin.value())

        thresh_node = self._find_step("segment.threshold_segment")
        puncta_node = self._find_step("characterize.find_puncta")
        sens = float(self.sens_spin.value())
        if thresh_node is not None and thresh_node["params"].get("method") == "local":
            dark = bool(thresh_node["params"].get("dark_foreground", True))
            thresh_node["params"]["local_offset"] = -sens if dark else sens
        elif puncta_node is not None:
            puncta_node["params"]["threshold_rel"] = max(0.01, abs(sens))

        min_sz = int(self.min_size_spin.value())
        if thresh_node is not None:
            thresh_node["params"]["min_size"] = min_sz
        declump_node = self._find_step("segment.declump")
        if declump_node is not None:
            declump_node["params"]["min_cell_size"] = min_sz
        cleanup_node = self._find_step("segment.cleanup_labels")
        if cleanup_node is not None:
            cleanup_node["params"]["min_size"] = min_sz

        self.chain_changed.emit(export_wand_pipeline(self._chain))
        self._schedule_preview()

    def _on_split_toggled(self, enabled: bool) -> None:
        if self._syncing_tune:
            return
        min_sz = int(self.min_size_spin.value())
        if enabled:
            if self._find_step("segment.declump") is None:
                cleanup_idx = next((i for i, n in enumerate(self._chain) if n.get("op") == "segment.cleanup_labels"), None)
                params = _default_params_for(self._catalog["segment.declump"])
                params["min_distance"] = 5
                params["min_cell_size"] = min_sz
                new_node = {"op": "segment.declump", "params": params, "visible": True}
                if cleanup_idx is not None:
                    self._chain[cleanup_idx] = new_node
                else:
                    t_idx = next((i for i, n in enumerate(self._chain) if n.get("op") == "segment.threshold_segment"), len(self._chain) - 1)
                    self._chain.insert(t_idx + 1, new_node)
        else:
            declump_idx = next((i for i, n in enumerate(self._chain) if n.get("op") == "segment.declump"), None)
            if declump_idx is not None:
                params = _default_params_for(self._catalog["segment.cleanup_labels"])
                params["min_size"] = min_sz
                self._chain[declump_idx] = {"op": "segment.cleanup_labels", "params": params, "visible": True}
        self._refresh_chain_summary()
        self.chain_changed.emit(export_wand_pipeline(self._chain))
        self._schedule_preview()

    def open_builder(self) -> None:
        dlg = PipelineBuilderDialog(self._chain, self._catalog, self.tokens, self)
        if dlg.exec():
            self.set_chain(dlg.chain, preset_label="Custom")

    def add_operator(self, name: str, target_row: int | None = None) -> None:
        """Programmatic helper to add an operator directly (also used by tests)."""
        meta = self._catalog.get(name)
        if meta is None or not meta.available:
            return
        node = {"op": name, "params": _default_params_for(meta), "visible": meta.output_port != "image"}
        if target_row is None:
            validations = validate_wand_chain(self._chain, self._catalog)
            end_stream: StreamType = validations[-1].output_stream if validations else "image"
            insert_idx = len(self._chain)
            if meta.input_port == "image" and not meta.accepts_any_stream and end_stream != "image":
                for idx, check in enumerate(validations):
                    if check.output_stream != "image":
                        insert_idx = idx
                        break
        else:
            insert_idx = max(0, min(int(target_row), len(self._chain)))
        self._chain.insert(insert_idx, node)
        self._sync_quick_tune_from_chain()
        self._refresh_chain_summary()
        self.chain_changed.emit(export_wand_pipeline(self._chain))
        self._schedule_preview()

    # ------------------------------------------------------------------
    # lifecycle / source / ROI mode
    # ------------------------------------------------------------------
    def activate(self) -> None:
        self.set_roi_mode_enabled(True)

    def set_roi_mode_enabled(self, enabled: bool) -> None:
        self._roi_mode_enabled = bool(enabled)
        if enabled:
            layer = self._ensure_roi_layer()
            if len(layer.data) == 0:
                self._draw_roi()
            else:
                layer.visible = True
                self._set_roi_mode("select", activate_layer=True)
                self._schedule_preview()
        else:
            self._preview_timer.stop()
            self._request_id += 1
            self._clear_preview_layers()
            if self._roi_layer is not None and self._roi_layer in self.viewer.layers:
                self.viewer.layers.remove(self._roi_layer)
            self._roi_layer = None
            self._set_status("Magic Wand off — draw a box before previewing, or click Apply to Frame.")
        self.roi_mode_changed.emit(self._roi_mode_enabled)

    def on_source_dataset_changed(self) -> None:
        self._preview_timer.stop()
        self._request_id += 1
        self._pending_apply_request_id = None
        self._preview_layers.clear()
        self._result_layers.clear()
        self._current_applied = None
        self._apply_undo_stack.clear()
        self._roi_layer = None
        self._refresh_sources()
        self._update_action_buttons()
        if self._roi_mode_enabled:
            self.set_roi_mode_enabled(True)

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
        self._roi_mode_enabled = True
        layer = self._ensure_roi_layer()
        self._awaiting_draw = True
        layer.data = []
        self._clear_preview_layers()
        self._set_roi_mode("add_rectangle", activate_layer=True)
        self._set_status("Drag a rectangle on the image.")
        self.roi_mode_changed.emit(True)

    def _mark_disposed(self, *_args: Any) -> None:
        self._disposed = True
        self._preview_timer.stop()
        self._active_workers.clear()
        self._workers_by_id.clear()

    def _on_roi_data(self, _event=None) -> None:
        if self._roi_layer is None:
            return
        if len(self._roi_layer.data) == 0:
            self._preview_timer.stop()
            self._request_id += 1
            self._clear_preview_layers()
            self._set_status("Drag a rectangle on the image (full frame runs only via Apply to Frame).")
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
        self._update_action_buttons()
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
    # preview, distance transform & execution
    # ------------------------------------------------------------------
    def _overlay_label_style(self) -> tuple[int, float]:
        mode = self.overlay_combo.currentText()
        if mode == "Contour":
            return 2, 0.9
        if mode == "Opaque":
            return 0, 1.0
        return 0, 0.55

    def _apply_overlay_style(self, mode: str | None = None) -> None:
        current_mode = mode or self.overlay_combo.currentText()
        needs_resync = (current_mode == "Distance transform") != (self._last_display_mode == "Distance transform")
        self._last_display_mode = current_mode
        if needs_resync:
            if self._last_result is not None and self._preview_layers:
                self._sync_output_layers(self._last_result, self._preview_layers, PREVIEW_PREFIX, apply_visibility=True)
            if self._current_applied is not None and self._result_layers:
                self._sync_output_layers(self._current_applied, self._result_layers, RESULT_PREFIX, apply_visibility=False)
            return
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

    def _clear_preview_layers(self) -> None:
        for layer in list(self.viewer.layers):
            if layer.name.startswith(PREVIEW_PREFIX):
                self.viewer.layers.remove(layer)
        self._preview_layers.clear()
        self._update_action_buttons()

    def _push_apply_history(self, snapshot: WandRunResult | None) -> None:
        self._apply_undo_stack.append(snapshot)
        if len(self._apply_undo_stack) > MAX_APPLY_HISTORY:
            self._apply_undo_stack.pop(0)

    def _update_action_buttons(self) -> None:
        can_undo = self._pending_apply_request_id is not None or bool(self._apply_undo_stack)
        has_applied = self._current_applied is not None
        self.undo_apply_button.setVisible(can_undo)
        self.undo_apply_button.setEnabled(can_undo)
        self.clear_apply_button.setVisible(has_applied)
        self.clear_apply_button.setEnabled(has_applied)
        self.hide_button.setVisible(bool(self._preview_layers))

    def set_preview_paused(self, paused: bool) -> None:
        """Pause or resume Simple-mode ROI preview workers (e.g. when Workflow DAG owns preview)."""
        self._preview_paused = bool(paused)
        if self._preview_paused:
            self._preview_timer.stop()
            self._clear_preview_layers()
        elif self._roi_mode_enabled:
            self._schedule_preview()

    def _schedule_preview(self) -> None:
        if self._roi_mode_enabled and self.live_check.isChecked() and not self._preview_paused:
            self._preview_timer.start()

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
            self._set_status("No steps in recipe — click Edit steps…")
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
        self._preview_timer.stop()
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
        self._workers_by_id[req_id] = worker
        worker.signals.finished.connect(self._on_worker_finished)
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
            self._set_status("Drag a rectangle on the image.")
            return
        if not self._validate_before_run():
            return
        y0, y1, x0, x1 = bounds
        area = (y1 - y0) * (x1 - x0)
        if self.sender() is self._preview_timer and (self._has_heavy_op() or area > MAX_LIVE_PIXELS):
            self._set_status("Box too large for live update — click Test in Box or resize box.")
            return
        self._set_status("Updating preview…")
        self._launch_worker(frame, bounds, halo=DEFAULT_HALO_PX, is_full_frame=False)

    def _on_apply_clicked(self) -> None:
        layer = self._source_layer()
        if layer is not None:
            frame = self._selected_frame(layer)
            if getattr(frame, "ndim", 0) >= 2:
                h, w = int(frame.shape[-2]), int(frame.shape[-1])
                if (h * w > 1_048_576 or self._has_heavy_op()) and not self._disposed:
                    from qtpy.QtWidgets import QMessageBox

                    reply = QMessageBox.question(
                        self,
                        "Apply to Full Frame",
                        f"Run the current pipeline across the entire frame ({h} × {w} px)?",
                        QMessageBox.Yes | QMessageBox.Cancel,
                        QMessageBox.Cancel,
                    )
                    if reply != QMessageBox.Yes:
                        return
        self._apply_to_frame()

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
        self._set_status("Applying to full frame…")
        self._launch_worker(frame, (0, h, 0, w), halo=0, is_full_frame=True)
        self._pending_apply_request_id = self._request_id
        self._update_action_buttons()

    def _undo_apply(self) -> None:
        if self._pending_apply_request_id is not None:
            self._request_id += 1
            self._pending_apply_request_id = None
            self._update_action_buttons()
            self._set_status("Cancelled.")
            return
        if not self._apply_undo_stack:
            return
        prev = self._apply_undo_stack.pop()
        if prev is None:
            self._clear_result_layers()
            self._current_applied = None
            self._refresh_preview_visibility()
            self._set_status("Reverted full-frame result.")
        else:
            self._sync_output_layers(prev, self._result_layers, RESULT_PREFIX, apply_visibility=False)
            self._current_applied = prev
            self._refresh_preview_visibility(force_hide=True)
            self.results_ready.emit(prev, "Full frame")
            self._set_status("Restored previous result.")
        self._update_action_buttons()

    def _clear_applied(self) -> None:
        if self._current_applied is None and not self._result_layers:
            return
        self._push_apply_history(self._current_applied)
        self._clear_result_layers()
        self._current_applied = None
        self._refresh_preview_visibility()
        self._update_action_buttons()
        self._set_status("Cleared full-frame result.")

    def _on_worker_finished(
        self,
        request_id: int,
        result: WandRunResult | None,
        error_text: str,
        is_full_frame: bool,
    ) -> None:
        worker = self._workers_by_id.pop(request_id, None)
        if worker is not None:
            self._active_workers.discard(worker)
        if self._pending_apply_request_id == request_id:
            self._pending_apply_request_id = None
        if self._disposed or request_id != self._request_id:
            if not self._disposed:
                self._update_action_buttons()
            return
        try:
            if error_text or result is None:
                self._update_action_buttons()
                self._set_status(f"Error: {error_text}", error=True)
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
            self._update_action_buttons()
            scope = "Full frame" if is_full_frame else "ROI"
            self.results_ready.emit(result, scope)

            # Beginner-friendly summary sentence.
            if result.cells_table is not None:
                n = result.cells_table.height
                med = (
                    float(result.cells_table["area"].median())
                    if n > 0 and "area" in result.cells_table.columns
                    else None
                )
                med_txt = f" · median area {med:.0f} px" if med is not None else ""
                self._set_status(f"Found {n} cells{med_txt} ({scope})", error=(n == 0))
            elif result.n_instances is not None:
                self._set_status(f"Found {result.n_instances} cells ({scope})", error=(result.n_instances == 0))
            elif result.n_points is not None:
                self._set_status(f"Detected {result.n_points} puncta ({scope})")
            elif result.mask_pixels is not None:
                self._set_status(f"Mask {result.mask_pixels} px ({scope})", error=(result.mask_pixels == 0))
            else:
                self._set_status(f"Done ({scope})")
        except RuntimeError:
            return

    def _expected_layer_type(self, kind: PortType, display_mode: str) -> type | None:
        if kind in ("mask", "labels"):
            return Image if display_mode == "Distance transform" else Labels
        if kind in ("outlines", "midlines"):
            return Shapes
        if kind == "points":
            return Points
        if kind == "image":
            return Image
        return None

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
        prev_active = getattr(self.viewer.layers.selection, "active", None)
        y0, _, x0, _ = result.bounds
        display_mode = self.overlay_combo.currentText()
        contour, opacity = self._overlay_label_style()
        raster_outputs = [
            out
            for out in result.outputs
            if self._expected_layer_type(out.kind, display_mode) is not None
        ]
        fallback_visible_idx: int | None = None
        if not apply_visibility and raster_outputs and not any(out.visible for out in raster_outputs):
            fallback_visible_idx = raster_outputs[-1].step_index

        def _is_full_visible(out: WandStepOutput) -> bool:
            return bool(out.visible or out.step_index == fallback_visible_idx)

        raster_indices = {
            out.step_index
            for out in raster_outputs
            if apply_visibility or _is_full_visible(out)
        }
        for stale_idx in [idx for idx in layer_map if idx not in raster_indices]:
            stale_layer = layer_map.pop(stale_idx)
            if stale_layer in self.viewer.layers:
                self.viewer.layers.remove(stale_layer)

        for out in result.outputs:
            expected_cls = self._expected_layer_type(out.kind, display_mode)
            if expected_cls is None or out.step_index not in raster_indices:
                continue
            label = f"{prefix}{out.step_index} {out.op_name.split('.')[-1]}"
            existing = layer_map.get(out.step_index)
            if existing is not None and (
                existing not in self.viewer.layers or not isinstance(existing, expected_cls)
            ):
                if existing in self.viewer.layers:
                    self.viewer.layers.remove(existing)
                existing = None

            if out.kind in ("mask", "labels") and display_mode == "Distance transform":
                lbl_arr = np.asarray(out.data)
                if out.kind == "mask":
                    lbl_arr = cc_label(lbl_arr != 0).astype(np.int32)
                dist_arr = compute_dist(lbl_arr, max_value=7.0)
                if existing is None:
                    layer = self.viewer.add_image(
                        dist_arr,
                        name=f"{label} dist",
                        translate=(y0, x0),
                        colormap="magma",
                        blending="translucent_no_depth",
                        opacity=0.85,
                        contrast_limits=(0.0, 7.0),
                    )
                else:
                    layer = existing
                    layer.name = f"{label} dist"
                    layer.translate = (y0, x0)
                    layer.data = dist_arr
                    layer.colormap = "magma"
                    layer.contrast_limits = (0.0, 7.0)
                    layer.opacity = 0.85
                    layer.blending = "translucent_no_depth"
            elif out.kind in ("mask", "labels"):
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

            layer.visible = (self._preview_visible and out.visible) if apply_visibility else _is_full_visible(out)
            layer_map[out.step_index] = layer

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

        if prev_active is not None and prev_active in self.viewer.layers:
            try:
                self.viewer.layers.selection.active = prev_active
            except Exception:
                pass


MagicWandPanel = PipelineComposer
