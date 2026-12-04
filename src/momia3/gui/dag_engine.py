"""Memory-bounded ComfyUI-style DAG workflow engine for momia3.

Provides a lightweight node-graph model, port compatibility validation,
L1/LRU memory-capped incremental execution with topological reference
counting, small quantized ROI micro-thumbnails (~18 KB per node), and
``momia3.pipeline``-compatible JSON import/export.
"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field
from qtpy.QtCore import QObject, QPointF, QRunnable, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from skimage.measure import label as cc_label

from momia3.ops import measure as measure_ops
from momia3.ops.segment import compute_dist
from momia3.pipeline.registry import OpSpec, StepContext, get, list_ops

from .magic_wand import (
    _CALIBRATION_OPS,
    _DEFAULT_OVERRIDES,
    _EXCLUDED_OPS,
    _GEOMETRY_PROFILE_OPS,
    _HEAVY_OPS,
    _TORCH_OPS,
    CategoryId,
    PortType,
    WandOpMeta,
    _build_lazy_cells,
    _classify_category,
    _classify_output_port,
    _midlines_to_shapes,
    _outlines_to_shapes,
    _filter_points_in_bounds,
    _summarize_metrics,
    _to_polars,
    _torch_available,
)

__all__ = [
    "MAX_DAG_CACHE_BYTES",
    "OP_GROUP_ORDER",
    "PORT_COLORS",
    "BoundedDagCache",
    "DagEdgeSpec",
    "DagExecutionResult",
    "DagNodeOutput",
    "DagNodeSpec",
    "DagOpDescriptor",
    "DagPort",
    "DagWorker",
    "DagWorkflow",
    "build_dag_catalog",
    "build_dag_template",
    "dag_ports_compatible",
    "execute_dag",
    "export_workflow_json",
    "load_workflow_json",
    "render_micro_thumbnail",
    "topological_sort_dag",
]

MAX_DAG_CACHE_BYTES = 64 * 1024 * 1024  # 64 MB hard cap on cached node arrays
MAX_LIVE_DAG_PIXELS = 512 * 512

PORT_COLORS: dict[PortType, str] = {
    "image": "#22d3ee",
    "mask": "#3b82f6",
    "labels": "#818cf8",
    "outlines": "#4caf50",
    "midlines": "#8bc34a",
    "points": "#ffb300",
    "table": "#b388ff",
    "metrics": "#ce93d8",
}


class ChannelSourceParams(BaseModel):
    """Parameters of the GUI ``gui.channel_source`` node."""

    channel: str = Field("Phase", description="Source image layer name in napari")
    z_project: Literal["slice", "max", "mean"] = Field(
        "slice", description="Z handling when source volume has multiple Z planes"
    )


class MultiMeasureParams(BaseModel):
    """Parameters of ``gui.multi_measure`` (multi-channel measurement on labels)."""

    pixel_microns: float = Field(0.065, gt=0, description="Physical pixel size (um)")
    channels: str = Field(
        "", description="Optional comma-separated extra channel names (blank = connected inputs)"
    )


@dataclass(frozen=True)
class DagPort:
    """Typed input or output socket on a DAG node."""

    name: str
    kind: PortType
    required: bool = True


@dataclass(frozen=True)
class DagOpDescriptor:
    """Operator metadata for ComfyUI-style DAG node creation and wiring."""

    op: str
    short_name: str
    category: CategoryId | Literal["source"]
    description: str
    inputs: tuple[DagPort, ...]
    outputs: tuple[DagPort, ...]
    params_model: type[BaseModel]
    default_params: dict[str, Any]
    available: bool = True
    unavailable_reason: str = ""
    heavy: bool = False
    wand_meta: WandOpMeta | None = None
    group: str = "Measure & Characterize"
    subgroup: str = "General"
    origin: str = "momia3"


@dataclass
class DagNodeSpec:
    """Serializable state of one node in the DAG."""

    id: str
    op: str
    title: str
    params: dict[str, Any] = field(default_factory=dict)
    x: float = 0.0
    y: float = 0.0
    bypass: bool = False


@dataclass
class DagEdgeSpec:
    """Directed connection from ``src_node.src_port`` to ``dst_node.dst_port``."""

    src_node: str
    src_port: str
    dst_node: str
    dst_port: str


@dataclass
class DagWorkflow:
    """Complete ComfyUI-style DAG workflow with node layout."""

    name: str = "workflow"
    nodes: list[DagNodeSpec] = field(default_factory=list)
    edges: list[DagEdgeSpec] = field(default_factory=list)
    active_node: str | None = None

    def node_map(self) -> dict[str, DagNodeSpec]:
        return {n.id: n for n in self.nodes}

    def copy(self) -> DagWorkflow:
        return copy.deepcopy(self)


@dataclass
class DagNodeOutput:
    """Executed summary + thumbnail + optional retained buffer for one node."""

    node_id: str
    op: str
    kind: PortType
    data: Any
    thumbnail: QImage | None
    elapsed_ms: float
    summary: str
    cached: bool = False
    bypassed: bool = False
    cells_table: pl.DataFrame | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class DagExecutionResult:
    """Aggregated result from one DAG evaluation pass."""

    bounds: tuple[int, int, int, int]
    node_outputs: dict[str, DagNodeOutput]
    focused_node_id: str | None
    cells_table: pl.DataFrame | None
    metrics: list[dict[str, Any]]
    total_ms: float
    cancelled: bool = False


# ------------------------------------------------------------------
# Catalog & Compatibility
# ------------------------------------------------------------------


def dag_ports_compatible(src: PortType, dst: PortType) -> bool:
    """Return True if output socket ``src`` can wire into input socket ``dst``."""
    if src == dst:
        return True
    if {src, dst} == {"mask", "labels"}:
        return True
    return False


def _port_kind_for_arg(arg_name: str, kind_str: str) -> PortType | None:
    base = kind_str.rstrip("?")
    if arg_name in ("image", "intensity", "image_a", "image_b", "dist"):
        return "image"
    if arg_name in ("mask", "mask_a", "mask_b", "foreground"):
        return "mask"
    if arg_name == "labels":
        return "labels"
    if arg_name == "outlines":
        return "outlines"
    if arg_name == "midlines":
        return "midlines"
    if arg_name == "cells":
        return "table"
    if base == "table" or base.startswith("table:"):
        return "table"
    if base == "array":
        return "image"
    return None


def _default_params_for_model(model: type[BaseModel], op_name: str) -> dict[str, Any]:
    params = model.model_validate({}).model_dump(mode="json")
    params.update(_DEFAULT_OVERRIDES.get(op_name, {}))
    return params


OP_GROUP_ORDER: tuple[str, ...] = (
    "Sources & Input",
    "Basic & Primary Filters",
    "Calibration & Illumination",
    "Morphology",
    "Segmentation & Geometry",
    "Measure & Characterize",
)

# Atomic-function grouping independent of underlying .py modules:
# op_name -> (top_group, subgroup, origin_tag)
_OP_TAXONOMY: dict[str, tuple[str, str, str]] = {
    # Sources & Input
    "gui.channel_source": ("Sources & Input", "Channel Inputs", "napari"),
    # Basic & Primary Filters
    "preprocess.gaussian_blur": ("Basic & Primary Filters", "Smoothing & Denoising", "scipy / torch"),
    "preprocess.masked_gaussian": ("Basic & Primary Filters", "Smoothing & Denoising", "scipy / torch"),
    "preprocess.median_filter": ("Basic & Primary Filters", "Smoothing & Denoising", "scipy / torch"),
    "preprocess.denoise": ("Basic & Primary Filters", "Smoothing & Denoising", "skimage"),
    "preprocess.log_filter": ("Basic & Primary Filters", "Convolution & Derivatives", "scipy / torch"),
    "preprocess.multi_log": ("Basic & Primary Filters", "Convolution & Derivatives", "scipy / torch"),
    "preprocess.dog_filter": ("Basic & Primary Filters", "Convolution & Derivatives", "skimage / torch"),
    "preprocess.edge_filter": ("Basic & Primary Filters", "Convolution & Derivatives", "skimage / torch"),
    "preprocess.convolve": ("Basic & Primary Filters", "Convolution & Derivatives", "scipy / torch"),
    "preprocess.unsharp_mask": ("Basic & Primary Filters", "Convolution & Derivatives", "skimage / torch"),
    "preprocess.ridge_filter": ("Basic & Primary Filters", "Ridge & Vesselness", "skimage"),
    # Calibration & Illumination
    "preprocess.dark_correct": ("Calibration & Illumination", "Sensor Calibration", "momia3"),
    "preprocess.hot_pixel_correct": ("Calibration & Illumination", "Sensor Calibration", "momia3"),
    "preprocess.vignetting_correct": ("Calibration & Illumination", "Sensor Calibration", "momia3"),
    "preprocess.background_correct": ("Calibration & Illumination", "Background & Bandpass", "momia3 / skimage"),
    "preprocess.rolling_ball_background_fft": ("Calibration & Illumination", "Background & Bandpass", "momia3"),
    "preprocess.dual_bandpass": ("Calibration & Illumination", "Background & Bandpass", "momia3"),
    "preprocess.wavelet_background": ("Calibration & Illumination", "Background & Bandpass", "momia2 / Starlet wavelet"),
    "preprocess.normalize": ("Calibration & Illumination", "Intensity & Contrast", "momia3"),
    "preprocess.contrast_enhance": ("Calibration & Illumination", "Intensity & Contrast", "skimage"),
    "preprocess.invert_intensity": ("Calibration & Illumination", "Intensity & Contrast", "momia3"),
    # Morphology
    "preprocess.morph_filter": ("Morphology", "Grayscale Morphology", "skimage / torch"),
    "segment.binary_morphology": ("Morphology", "Binary Mask Operations", "skimage"),
    "segment.invert_mask": ("Morphology", "Binary Mask Operations", "momia3"),
    "segment.combine_masks": ("Morphology", "Binary Mask Operations", "momia3"),
    "segment.label_morphology": ("Morphology", "Instance Label Operations", "skimage"),
    "segment.cleanup_labels": ("Morphology", "Instance Label Operations", "momia3 / skimage"),
    # Segmentation & Geometry
    "segment.threshold_segment": ("Segmentation & Geometry", "Thresholding & AI Segmentation", "skimage"),
    "segment.omnipose_frame": ("Segmentation & Geometry", "Thresholding & AI Segmentation", "omnipose / torch"),
    "segment.declump": ("Segmentation & Geometry", "Distance & Instance Splitting", "momia3 / skimage"),
    "segment.compute_dist": ("Segmentation & Geometry", "Distance & Instance Splitting", "scipy"),
    "outline.extract_outlines": ("Segmentation & Geometry", "Outlines & Midlines", "momia3"),
    "midline.extract_midlines": ("Segmentation & Geometry", "Outlines & Midlines", "momia3"),
    # Measure & Characterize
    "gui.multi_measure": ("Measure & Characterize", "Cell Tables & Multi-Channel", "momia3"),
    "measure.labels_to_cells": ("Measure & Characterize", "Cell Tables & Multi-Channel", "momia3"),
    "segment.mask_qc": ("Measure & Characterize", "Cell Tables & Multi-Channel", "momia3"),
    "measure.intensity_stats": ("Measure & Characterize", "Intensity & Texture", "momia3"),
    "measure.intensity_moments": ("Measure & Characterize", "Intensity & Texture", "momia3"),
    "measure.texture_haralick": ("Measure & Characterize", "Intensity & Texture", "momia3"),
    "measure.texture_lbp": ("Measure & Characterize", "Intensity & Texture", "skimage"),
    "characterize.find_puncta": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3 / skimage"),
    "characterize.midline_profile": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "characterize.outline_profile": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "characterize.demographic_maps": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "characterize.demographic_projection": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "localization.radial_intensity_distribution": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "localization.rod_coordinates": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "localization.rod_profile": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "outline.fill_cells_geometry": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "midline.fill_cells_midline": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "characterize.contact_metrics": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "characterize.orientation_coherence": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "characterize.assign_pole_age": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "characterize.growth_stats": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
}


def _taxonomy_for_op(op_name: str, category: str) -> tuple[str, str, str]:
    if op_name in _OP_TAXONOMY:
        return _OP_TAXONOMY[op_name]
    fallback = {
        "source": ("Sources & Input", "Channel Inputs", "napari"),
        "calibration": ("Calibration & Illumination", "Sensor Calibration", "momia3"),
        "enhance": ("Basic & Primary Filters", "Other Filters", "momia3"),
        "segment": ("Segmentation & Geometry", "Segmentation", "momia3"),
        "geometry": ("Segmentation & Geometry", "Outlines & Midlines", "momia3"),
        "measure": ("Measure & Characterize", "Cell Tables & Multi-Channel", "momia3"),
        "characterize": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    }
    return fallback.get(category, ("Measure & Characterize", "General", "momia3"))


def build_dag_catalog() -> dict[str, DagOpDescriptor]:
    """Build operator descriptors for the ComfyUI DAG node editor."""
    has_torch = _torch_available()
    catalog: dict[str, DagOpDescriptor] = {}

    # Source node: selects a named image channel from napari
    src_grp, src_sub, src_orig = _taxonomy_for_op("gui.channel_source", "source")
    catalog["gui.channel_source"] = DagOpDescriptor(
        op="gui.channel_source",
        short_name="channel_source",
        category="source",
        description="Read a named 2D frame (or Z-projection) from a napari image layer.",
        inputs=(),
        outputs=(DagPort("image", "image", True),),
        params_model=ChannelSourceParams,
        default_params=ChannelSourceParams().model_dump(mode="json"),
        group=src_grp,
        subgroup=src_sub,
        origin=src_orig,
    )

    # Multi-channel measurement node: measures up to 3 image streams onto segmented labels
    mm_grp, mm_sub, mm_orig = _taxonomy_for_op("gui.multi_measure", "measure")
    catalog["gui.multi_measure"] = DagOpDescriptor(
        op="gui.multi_measure",
        short_name="multi_measure",
        category="measure",
        description="Measure segmented labels across multiple connected intensity channels.",
        inputs=(
            DagPort("labels", "labels", True),
            DagPort("ch_1", "image", False),
            DagPort("ch_2", "image", False),
            DagPort("ch_3", "image", False),
        ),
        outputs=(DagPort("cells", "table", True),),
        params_model=MultiMeasureParams,
        default_params=MultiMeasureParams().model_dump(mode="json"),
        group=mm_grp,
        subgroup=mm_sub,
        origin=mm_orig,
    )

    for spec in list_ops():
        if spec.name.startswith(("preview.", "io.", "gui.", "track.")) or spec.name in _EXCLUDED_OPS:
            continue
        out_info = _classify_output_port(spec)
        if out_info is None:
            continue
        out_key, out_port = out_info

        in_ports: list[DagPort] = []
        valid = True
        for arg_name, arg_type in spec.inputs.items():
            # Keep single-frame 2D compatible inputs
            if arg_type.rstrip("?") in ("store", "json") and arg_name not in ("outlines", "midlines"):
                valid = False
                break
            pk = _port_kind_for_arg(arg_name, arg_type)
            if pk is None:
                valid = False
                break
            in_ports.append(DagPort(arg_name, pk, required=not arg_type.endswith("?")))
        if not valid or not in_ports:
            continue

        # Build WandOpMeta equivalent for compatibility with existing single-op runner helpers
        req_names = {p.name for p in in_ports if p.required}
        primary = in_ports[0]
        requires_torch = spec.name in _TORCH_OPS
        avail = (not requires_torch) or has_torch
        reason = "" if avail else "Requires optional [inference] (torch)"
        category = _classify_category(spec, out_port)

        meta = WandOpMeta(
            spec=spec,
            category=category,
            input_port=primary.kind if primary.kind in ("image", "mask", "labels") else "labels",  # type: ignore[arg-type]
            output_port=out_port,
            primary_input=primary.name,
            primary_output=out_key,
            optional_wiring={},
            default_overrides=_DEFAULT_OVERRIDES.get(spec.name, {}),
            accepts_any_stream=spec.name == "characterize.find_puncta",
            needs_cells=("cells" in req_names),
            needs_geometry=(spec.name in _GEOMETRY_PROFILE_OPS),
            heavy=(spec.name in _HEAVY_OPS),
            requires_torch=requires_torch,
            available=avail,
            unavailable_reason=reason,
        )

        grp, subgrp, origin = _taxonomy_for_op(spec.name, category)
        catalog[spec.name] = DagOpDescriptor(
            op=spec.name,
            short_name=spec.name.split(".")[-1],
            category=category,
            description=spec.description,
            inputs=tuple(in_ports),
            outputs=(DagPort(out_key, out_port, True),),
            params_model=spec.params_model,
            default_params=_default_params_for_model(spec.params_model, spec.name),
            available=avail,
            unavailable_reason=reason,
            heavy=(spec.name in _HEAVY_OPS),
            wand_meta=meta,
            group=grp,
            subgroup=subgrp,
            origin=origin,
        )

    grp_order = {name: i for i, name in enumerate(OP_GROUP_ORDER)}
    return dict(
        sorted(
            catalog.items(),
            key=lambda kv: (grp_order.get(kv[1].group, 99), kv[1].subgroup, kv[1].short_name),
        )
    )


# ------------------------------------------------------------------
# Memory-Bounded LRU Cache & Thumbnails
# ------------------------------------------------------------------


def _estimate_bytes(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, pl.DataFrame):
        return max(1024, int(obj.estimated_size()))
    if isinstance(obj, list):
        return max(256, len(obj) * 128)
    if isinstance(obj, Mapping):
        return max(512, len(obj) * 512)
    return 1024


class BoundedDagCache:
    """Memory-bounded LRU cache for intermediate DAG node outputs."""

    def __init__(self, max_bytes: int = MAX_DAG_CACHE_BYTES) -> None:
        self.max_bytes = max(1024 * 64, int(max_bytes))
        self._entries: OrderedDict[str, tuple[str, Any, int]] = OrderedDict()
        self._total_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def get(self, node_id: str, signature: str) -> Any | None:
        item = self._entries.get(node_id)
        if item is None:
            return None
        cached_sig, val, _ = item
        if cached_sig != signature:
            self.remove(node_id)
            return None
        self._entries.move_to_end(node_id)
        return val

    def put(self, node_id: str, signature: str, value: Any) -> None:
        self.remove(node_id)
        nbytes = _estimate_bytes(value)
        if nbytes > self.max_bytes:
            # Never store an oversized buffer that would blow the memory budget
            return
        while self._entries and (self._total_bytes + nbytes > self.max_bytes):
            _, (_, _, evicted_bytes) = self._entries.popitem(last=False)
            self._total_bytes -= evicted_bytes
        self._entries[node_id] = (signature, value, nbytes)
        self._total_bytes += nbytes

    def remove(self, node_id: str) -> None:
        item = self._entries.pop(node_id, None)
        if item is not None:
            self._total_bytes -= item[2]

    def prune_to(self, valid_node_ids: set[str]) -> None:
        for nid in [k for k in self._entries if k not in valid_node_ids]:
            self.remove(nid)

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0


_LABEL_PALETTE = np.array(
    [
        [15, 18, 24],
        [76, 175, 80],
        [33, 150, 243],
        [255, 179, 0],
        [179, 136, 255],
        [99, 224, 224],
        [244, 114, 182],
        [251, 146, 60],
    ],
    dtype=np.uint8,
)


def render_micro_thumbnail(
    kind: PortType,
    data: Any,
    size: tuple[int, int] = (128, 96),
) -> QImage:
    """Render an aspect-preserving micro RGB QImage thumbnail without retaining source buffers."""
    max_w, max_h = int(size[0]), int(size[1])

    if kind in ("image", "mask", "labels") and isinstance(data, np.ndarray) and data.ndim == 2 and data.size > 0:
        h, w = data.shape
        scale = min(max_w / max(1, w), max_h / max(1, h))
        tw = max(16, min(max_w, int(round(w * scale))))
        th = max(12, min(max_h, int(round(h * scale))))
        rgb = np.full((th, tw, 3), 20, dtype=np.uint8)
        ys = np.linspace(0, h - 1, th).astype(int)
        xs = np.linspace(0, w - 1, tw).astype(int)
        patch = data[np.ix_(ys, xs)]
        if kind == "image":
            finite = patch[np.isfinite(patch)]
            if finite.size > 0:
                lo = float(np.percentile(finite, 1.0))
                hi = float(np.percentile(finite, 99.5))
                if hi > lo:
                    norm = np.clip((np.nan_to_num(patch, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
                else:
                    norm = np.zeros_like(patch, dtype=np.float32)
                gray = (norm * 255.0).astype(np.uint8)
                rgb[..., 0] = gray
                rgb[..., 1] = gray
                rgb[..., 2] = gray
        elif kind == "mask":
            fg = patch != 0
            rgb[fg] = np.array([59, 130, 246], dtype=np.uint8)
        else:  # labels
            lbl = np.asarray(patch, dtype=np.int64)
            fg = lbl > 0
            idx = (lbl[fg] % (len(_LABEL_PALETTE) - 1)) + 1
            rgb[fg] = _LABEL_PALETTE[idx]
    elif kind in ("outlines", "midlines") and isinstance(data, list) and len(data) > 0:
        # Compute normalized thumbnail aspect matching the shapes' bounding box
        pts_all = [np.asarray(poly, dtype=float) for poly in data if len(poly) >= 2]
        if not pts_all:
            tw, th = min(max_w, 96), min(max_h, 54)
            rgb = np.full((th, tw, 3), 20, dtype=np.uint8)
            qimg = QImage(rgb.data, tw, th, tw * 3, QImage.Format_RGB888)
            return qimg.copy()
        stacked = np.vstack(pts_all)
        y_min, x_min = float(stacked[:, 0].min()), float(stacked[:, 1].min())
        y_span = max(1.0, float(stacked[:, 0].max()) - y_min)
        x_span = max(1.0, float(stacked[:, 1].max()) - x_min)
        scale = min((max_w - 8) / x_span, (max_h - 8) / y_span)
        tw = max(32, min(max_w, int(round(x_span * scale)) + 8))
        th = max(24, min(max_h, int(round(y_span * scale)) + 8))
        img = QImage(tw, th, QImage.Format_RGB888)
        img.fill(QColor(20, 20, 20))
        painter = QPainter(img)
        painter.setRenderHint(QPainter.Antialiasing, True)
        color = QColor("#4caf50") if kind == "outlines" else QColor("#8bc34a")
        painter.setPen(QPen(color, 1.25))
        for poly in pts_all[:120]:
            qpoly = QPolygonF(
                [
                    QPointF(
                        float(px - x_min) * scale + 4.0,
                        float(py - y_min) * scale + 4.0,
                    )
                    for py, px in poly
                ]
            )
            if kind == "outlines":
                painter.drawPolygon(qpoly)
            else:
                painter.drawPolyline(qpoly)
        painter.end()
        return img
    elif kind == "points" and isinstance(data, np.ndarray) and len(data) > 0:
        tw, th = min(max_w, 96), min(max_h, 54)
        rgb = np.full((th, tw, 3), 20, dtype=np.uint8)
        pts = np.asarray(data, dtype=float)
        y_min, x_min = pts[:, 0].min(), pts[:, 1].min()
        y_span = max(1.0, pts[:, 0].max() - y_min)
        x_span = max(1.0, pts[:, 1].max() - x_min)
        for py, px in pts[:200]:
            ry = int(np.clip(((py - y_min) / y_span) * (th - 6) + 3, 1, th - 2))
            rx = int(np.clip(((px - x_min) / x_span) * (tw - 6) + 3, 1, tw - 2))
            rgb[ry - 1 : ry + 2, rx - 1 : rx + 2] = np.array([255, 179, 0], dtype=np.uint8)
    elif kind == "table" and isinstance(data, pl.DataFrame):
        tw, th = min(max_w, 96), min(max_h, 54)
        rgb = np.full((th, tw, 3), 20, dtype=np.uint8)
        # Stylized bar/table visual cue
        rgb[10:14, 10 : tw - 10] = np.array([179, 136, 255], dtype=np.uint8)
        rows = min(4, max(1, data.height))
        for r in range(rows):
            y0 = 18 + r * 8
            rgb[y0 : y0 + 3, 10 : tw - 16] = np.array([110, 118, 135], dtype=np.uint8)
    else:
        tw, th = min(max_w, 96), min(max_h, 54)
        rgb = np.full((th, tw, 3), 20, dtype=np.uint8)

    qimg = QImage(rgb.data, tw, th, tw * 3, QImage.Format_RGB888)
    return qimg.copy()


# ------------------------------------------------------------------
# Topological Sort & Bounded DAG Execution
# ------------------------------------------------------------------


def topological_sort_dag(workflow: DagWorkflow) -> list[str]:
    """Return node IDs in deterministic topological order; raises ValueError on cycles."""
    nmap = workflow.node_map()
    deps: dict[str, set[str]] = {nid: set() for nid in nmap}
    for edge in workflow.edges:
        if edge.src_node in nmap and edge.dst_node in nmap and edge.src_node != edge.dst_node:
            deps[edge.dst_node].add(edge.src_node)

    remaining = {k: set(v) for k, v in deps.items()}
    order: list[str] = []
    ready = sorted(nid for nid, ds in remaining.items() if not ds)
    while ready:
        nid = ready.pop(0)
        order.append(nid)
        remaining.pop(nid, None)
        for other, ds in remaining.items():
            if nid in ds:
                ds.discard(nid)
                if not ds:
                    ready.append(other)
        ready.sort()
    if remaining:
        raise ValueError(f"Cycle detected in workflow involving nodes: {sorted(remaining)}")
    return order


def _hash_signature(op: str, params: Mapping[str, Any], bypass: bool, upstream_sigs: list[str], ctx_key: str) -> str:
    payload = json.dumps(
        {"op": op, "params": params, "bypass": bypass, "up": upstream_sigs, "ctx": ctx_key},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _extract_source_slice(
    sources: Mapping[str, np.ndarray],
    channel_name: str,
    bounds: tuple[int, int, int, int],
    z_project: str,
) -> np.ndarray:
    """Slice ROI frame from ``sources`` cleanly."""
    if channel_name not in sources:
        if not sources:
            raise ValueError("No source image loaded in viewer.")
        channel_name = next(iter(sources))
    arr = np.asarray(sources[channel_name])
    if arr.ndim == 3:
        if z_project == "max":
            arr = arr.max(axis=0)
        elif z_project == "mean":
            arr = arr.mean(axis=0)
        else:
            arr = arr[0]
    y0, y1, x0, x1 = bounds
    return np.ascontiguousarray(arr[y0:y1, x0:x1], dtype=np.float32)


def _wire_to_display(
    out_kind: PortType,
    wire_val: Any,
    y0: int,
    x0: int,
    bounds: tuple[int, int, int, int],
) -> tuple[Any, str | None]:
    """Convert canonical wire output into display-ready Napari shapes/summary."""
    if out_kind == "outlines":
        if isinstance(wire_val, Mapping):
            shapes = _outlines_to_shapes(wire_val, y0, x0, bounds)
        else:
            shapes = list(wire_val) if isinstance(wire_val, (list, tuple)) else []
        return shapes, f"{len(shapes)} outlines"
    if out_kind == "midlines":
        if isinstance(wire_val, Mapping):
            paths = _midlines_to_shapes(wire_val, y0, x0, bounds)
        else:
            paths = list(wire_val) if isinstance(wire_val, (list, tuple)) else []
        return paths, f"{len(paths)} branches"
    return wire_val, None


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
) -> DagExecutionResult:
    """Execute a DAG workflow over an ROI or full frame with bounded memory."""
    ops = catalog if catalog is not None else build_dag_catalog()
    order = topological_sort_dag(workflow)
    nmap = workflow.node_map()

    # Count downstream consumers for eager memory release when is_full_frame=True
    downstream_refs: dict[str, int] = {nid: 0 for nid in order}
    incoming: dict[str, dict[str, DagEdgeSpec]] = {nid: {} for nid in order}
    for edge in workflow.edges:
        if edge.src_node in nmap and edge.dst_node in nmap:
            incoming[edge.dst_node][edge.dst_port] = edge
            downstream_refs[edge.src_node] += 1

    # Retain only ROI-bound outputs or the focused node in memory; free intermediates eagerly in full-frame runs
    y0, y1, x0, x1 = bounds
    focus_id = focused_node_id or workflow.active_node or (order[-1] if order else None)
    work_cache = (
        cache if (cache is not None and (not is_full_frame or allow_full_frame_cache)) else None
    )
    if work_cache is not None:
        work_cache.prune_to(set(order))

    t_total0 = time.perf_counter()
    node_sigs: dict[str, str] = {}
    node_kinds: dict[str, PortType] = {}
    live_values: dict[str, Any] = {}
    outputs: dict[str, DagNodeOutput] = {}
    latest_cells: pl.DataFrame | None = None
    all_metrics: list[dict[str, Any]] = []
    latest_image_ref: np.ndarray | None = None

    with tempfile.TemporaryDirectory(prefix="momia3_dag_") as tmpdir:
        ctx = StepContext(step_id="workflow_dag", workspace=Path(tmpdir))

        for nid in order:
            if cancel_check is not None and cancel_check():
                live_values.clear()
                return DagExecutionResult(
                    bounds=bounds,
                    node_outputs=outputs,
                    focused_node_id=focus_id,
                    cells_table=latest_cells,
                    metrics=all_metrics,
                    total_ms=(time.perf_counter() - t_total0) * 1000.0,
                    cancelled=True,
                )

            node = nmap[nid]
            desc = ops.get(node.op)
            if desc is None:
                raise ValueError(f"Unknown operator in DAG: {node.op}")

            in_edges = incoming[nid]
            up_sigs = [
                f"{p}={node_sigs.get(e.src_node, '')}"
                for p, e in sorted(in_edges.items())
            ]
            sig = _hash_signature(node.op, node.params, node.bypass, up_sigs, context_key)
            node_sigs[nid] = sig

            # Check incremental LRU cache first (only for ROI mode)
            cached_val = work_cache.get(nid, sig) if work_cache is not None else None
            t0 = time.perf_counter()
            was_cached = cached_val is not None
            cells_df: pl.DataFrame | None = None
            node_metrics: list[dict[str, Any]] = []

            if node.bypass and desc.inputs:
                # Pass-through first connected input port unchanged
                first_edge = next(
                    (in_edges[p.name] for p in desc.inputs if p.name in in_edges),
                    None,
                )
                if first_edge is None or first_edge.src_node not in live_values:
                    if tolerate_incomplete:
                        out_kind_fallback = desc.outputs[0].kind if desc.outputs else "image"
                        outputs[nid] = DagNodeOutput(
                            node_id=nid,
                            op=node.op,
                            kind=out_kind_fallback,
                            data=None,
                            thumbnail=None,
                            elapsed_ms=0.0,
                            summary="unwired",
                            bypassed=True,
                        )
                        continue
                    raise ValueError(f"Bypassed node {nid!r} has no connected input.")
                val = live_values[first_edge.src_node]
                out_kind = node_kinds[first_edge.src_node]
                display_val, _ = _wire_to_display(out_kind, val, y0, x0, bounds)
                elapsed_ms = 0.0
                summary = "bypassed"
            elif was_cached:
                val = cached_val
                out_kind = desc.outputs[0].kind
                elapsed_ms = 0.0
                display_val, cached_sum = _wire_to_display(out_kind, val, y0, x0, bounds)
                if cached_sum:
                    summary = cached_sum
                elif isinstance(val, pl.DataFrame):
                    cells_df = val
                    latest_cells = val
                    summary = f"{val.height} cells"
                elif out_kind == "image" and isinstance(val, np.ndarray) and val.ndim >= 2:
                    summary = f"{val.shape[-1]}×{val.shape[-2]}"
                elif out_kind == "mask" and isinstance(val, np.ndarray):
                    summary = f"{int(np.count_nonzero(val))} px"
                elif out_kind == "labels" and isinstance(val, np.ndarray):
                    summary = f"{int(np.count_nonzero(np.unique(val)))} cells"
                elif out_kind == "points" and isinstance(val, np.ndarray):
                    summary = f"{len(val)} pts"
                else:
                    summary = "cached"
            elif node.op == "gui.channel_source":
                p = ChannelSourceParams.model_validate(node.params)
                val = _extract_source_slice(sources, p.channel, bounds, p.z_project)
                display_val = val
                out_kind = "image"
                latest_image_ref = val
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                summary = f"{p.channel} {val.shape[1]}×{val.shape[0]}"
            elif node.op == "gui.multi_measure":
                p = MultiMeasureParams.model_validate(node.params)
                lbl_edge = in_edges.get("labels")
                if lbl_edge is None or lbl_edge.src_node not in live_values:
                    if tolerate_incomplete:
                        outputs[nid] = DagNodeOutput(
                            node_id=nid,
                            op=node.op,
                            kind="table",
                            data=None,
                            thumbnail=None,
                            elapsed_ms=0.0,
                            summary="unwired" if lbl_edge is None else "waiting",
                        )
                        continue
                    raise ValueError(f"{node.title} requires a labels/mask input.")
                lbl_val = np.asarray(live_values[lbl_edge.src_node])
                if node_kinds[lbl_edge.src_node] == "mask" or not np.issubdtype(lbl_val.dtype, np.integer):
                    lbl_val = cc_label(lbl_val != 0).astype(np.int32)
                intensity_map: dict[str, np.ndarray] = {}
                for port_name in ("ch_1", "ch_2", "ch_3"):
                    ed = in_edges.get(port_name)
                    if ed is not None and ed.src_node in live_values:
                        src_node = nmap[ed.src_node]
                        ch_label = str(src_node.params.get("channel", ed.src_node))
                        intensity_map[ch_label] = np.asarray(live_values[ed.src_node], dtype=np.float32)
                if not intensity_map and latest_image_ref is not None:
                    intensity_map["intensity"] = latest_image_ref
                cells_df = _to_polars(
                    measure_ops.labels_to_cells(
                        lbl_val,
                        fov_id=0,
                        frame=0,
                        intensity=intensity_map or None,
                        pixel_microns=float(p.pixel_microns),
                    )
                )
                val = cells_df
                display_val = val
                out_kind = "table"
                latest_cells = cells_df
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                summary = f"{cells_df.height} cells · {len(intensity_map)} ch"
            else:
                # Standard momia3.pipeline operator
                op_inputs: dict[str, Any] = {}
                local_mask: np.ndarray | None = None
                local_labels: np.ndarray | None = None
                local_img: np.ndarray | None = latest_image_ref
                missing_reason: str | None = None

                for port in desc.inputs:
                    edge = in_edges.get(port.name)
                    if edge is None or edge.src_node not in live_values:
                        if port.required:
                            if tolerate_incomplete:
                                missing_reason = "unwired" if edge is None else "waiting"
                                break
                            raise ValueError(f"{node.title} ({node.op}): missing required input {port.name!r}")
                        continue
                    src_val = live_values[edge.src_node]
                    src_kind = node_kinds[edge.src_node]
                    if port.kind == "labels" and src_kind == "mask":
                        src_val = cc_label(np.asarray(src_val) != 0).astype(np.int32)
                    elif port.kind == "mask" and src_kind == "labels":
                        src_val = np.asarray(src_val) != 0
                    elif port.kind == "labels" and isinstance(src_val, np.ndarray) and not np.issubdtype(src_val.dtype, np.integer):
                        src_val = cc_label(src_val != 0).astype(np.int32)

                    if port.kind == "image":
                        local_img = np.asarray(src_val, dtype=np.float32)
                    elif port.kind == "mask":
                        local_mask = np.asarray(src_val) != 0
                    elif port.kind == "labels":
                        local_labels = np.asarray(src_val)
                    op_inputs[port.name] = src_val

                if missing_reason is not None:
                    outputs[nid] = DagNodeOutput(
                        node_id=nid,
                        op=node.op,
                        kind=desc.outputs[0].kind if desc.outputs else "image",
                        data=None,
                        thumbnail=None,
                        elapsed_ms=0.0,
                        summary=missing_reason,
                    )
                    continue

                # Lazy geometry / cells coercion when connecting labels directly to cells-based ops
                if desc.wand_meta is not None and desc.wand_meta.needs_cells and "cells" not in op_inputs:
                    lbl_src = local_labels if local_labels is not None else (
                        cc_label(local_mask).astype(np.int32) if local_mask is not None else None
                    )
                    if lbl_src is None:
                        if tolerate_incomplete:
                            outputs[nid] = DagNodeOutput(
                                node_id=nid,
                                op=node.op,
                                kind=desc.outputs[0].kind,
                                data=None,
                                thumbnail=None,
                                elapsed_ms=0.0,
                                summary="needs labels",
                            )
                            continue
                        raise ValueError(f"{node.op} requires segmented labels or mask upstream.")
                    if local_img is None:
                        local_img = np.zeros(lbl_src.shape, dtype=np.float32)
                    cells_tbl, _, _ = _build_lazy_cells(
                        lbl_src, local_img, need_geometry=desc.wand_meta.needs_geometry
                    )
                    op_inputs["cells"] = cells_tbl

                try:
                    spec = get(node.op)
                    validated_params = spec.params_model.model_validate(node.params)
                    raw_res = spec.runner(op_inputs, validated_params, ctx)
                except Exception as exc:
                    if tolerate_incomplete:
                        outputs[nid] = DagNodeOutput(
                            node_id=nid,
                            op=node.op,
                            kind=desc.outputs[0].kind if desc.outputs else "image",
                            data=None,
                            thumbnail=None,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            summary=f"err: {str(exc)[:22]}",
                        )
                        continue
                    raise
                out_port = desc.outputs[0]
                raw_out = raw_res[out_port.name]
                out_kind = out_port.kind
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if out_kind == "image":
                    val = np.asarray(raw_out, dtype=np.float32)
                    display_val = val
                    latest_image_ref = val
                    summary = f"{val.shape[1]}×{val.shape[0]}"
                elif out_kind == "mask":
                    val = np.asarray(raw_out) != 0
                    display_val = val
                    summary = f"{int(np.count_nonzero(val))} px"
                elif out_kind == "labels":
                    arr = np.asarray(raw_out)
                    val = arr if np.issubdtype(arr.dtype, np.integer) else arr.astype(np.int32)
                    display_val = val
                    n_inst = int(np.count_nonzero(np.unique(val)))
                    summary = f"{n_inst} cells"
                elif out_kind == "points":
                    val = _filter_points_in_bounds(np.asarray(raw_out), y0, x0, bounds)
                    display_val = val
                    summary = f"{len(val)} pts"
                elif out_kind in ("outlines", "midlines"):
                    # Keep canonical JSON dict in wire/cache for downstream ops;
                    # materialize Napari-shifted shape polylines for preview/thumbnail.
                    val = raw_out
                    display_val, shape_sum = _wire_to_display(out_kind, val, y0, x0, bounds)
                    summary = shape_sum or ""
                elif out_kind == "table":
                    val = _to_polars(raw_out)
                    display_val = val
                    cells_df = val
                    latest_cells = val
                    summary = f"{val.height} cells"
                else:  # metrics
                    m_sum, m_details = _summarize_metrics(node.op, raw_out)
                    val = m_details
                    display_val = val
                    node_metrics = [{"op": node.op, "summary": m_sum, "details": m_details}]
                    all_metrics.extend(node_metrics)
                    summary = m_sum

                if work_cache is not None and not was_cached:
                    work_cache.put(nid, sig, val)

            node_kinds[nid] = out_kind
            live_values[nid] = val
            thumb = render_micro_thumbnail(out_kind, display_val)

            # Retain array data for focused node, or all nodes in ROI mode (small <= 512x512).
            # In full-frame mode, drop non-focused buffers to enforce strict memory bounds.
            keep_data = (nid == focus_id) or (not is_full_frame and (y1 - y0) * (x1 - x0) <= MAX_LIVE_DAG_PIXELS)
            outputs[nid] = DagNodeOutput(
                node_id=nid,
                op=node.op,
                kind=out_kind,
                data=display_val if keep_data else None,
                thumbnail=thumb,
                elapsed_ms=elapsed_ms,
                summary=summary,
                cached=was_cached,
                bypassed=node.bypass,
                cells_table=cells_df,
                metrics=node_metrics,
            )

            # Eagerly drop upstream buffers whose downstream consumers are all done
            if is_full_frame:
                for edge in in_edges.values():
                    src_id = edge.src_node
                    downstream_refs[src_id] -= 1
                    if downstream_refs[src_id] <= 0 and src_id != focus_id:
                        live_values.pop(src_id, None)
                        if src_id in outputs and outputs[src_id].data is not None:
                            outputs[src_id].data = None

    live_values.clear()
    return DagExecutionResult(
        bounds=bounds,
        node_outputs=outputs,
        focused_node_id=focus_id,
        cells_table=latest_cells,
        metrics=all_metrics,
        total_ms=(time.perf_counter() - t_total0) * 1000.0,
    )


# ------------------------------------------------------------------
# Built-in Starter Templates & JSON Workflow Export/Import
# ------------------------------------------------------------------


def build_dag_template(
    name: Literal["Phase Bacteria", "Dual-Channel Blobs"],
    channels: Sequence[str] = ("Phase", "Fluorescence"),
) -> DagWorkflow:
    """Create a starter multi-branch or single-channel ComfyUI DAG workflow."""
    primary_ch = channels[0] if channels else "Phase"
    secondary_ch = channels[1] if len(channels) > 1 else primary_ch

    if name == "Dual-Channel Blobs":
        nodes = [
            DagNodeSpec("src_phase", "gui.channel_source", f"Ch: {primary_ch}", {"channel": primary_ch, "z_project": "slice"}, 30, 36),
            DagNodeSpec("src_fl", "gui.channel_source", f"Ch: {secondary_ch}", {"channel": secondary_ch, "z_project": "slice"}, 30, 178),
            DagNodeSpec("blur_ph", "preprocess.gaussian_blur", "gaussian_blur", {"sigma": 1.0}, 225, 36),
            DagNodeSpec("seg_ph", "segment.threshold_segment", "threshold (Phase)", {"method": "local", "dark_foreground": True, "block_size": 25, "local_offset": 0.06, "min_size": 25}, 420, 36),
            DagNodeSpec("mlog_fl", "preprocess.multi_log", "multi_log (Spots)", {"sigma_min": 0.8, "sigma_max": 1.6, "sigma_step": 0.4, "invert": True, "clip_negative": True}, 225, 178),
            DagNodeSpec("seg_fl", "segment.threshold_segment", "threshold (Spots)", {"method": "isodata", "dark_foreground": False, "min_size": 10}, 420, 178),
            DagNodeSpec("combine", "segment.combine_masks", "combine_masks", {"operation": "or", "min_size": 20}, 620, 106),
            DagNodeSpec("declump", "segment.declump", "declump", {"min_distance": 5, "min_cell_size": 25}, 815, 106),
            DagNodeSpec("measure", "gui.multi_measure", "multi_measure", {"pixel_microns": 0.065}, 1010, 106),
        ]
        edges = [
            DagEdgeSpec("src_phase", "image", "blur_ph", "image"),
            DagEdgeSpec("blur_ph", "image", "seg_ph", "image"),
            DagEdgeSpec("src_fl", "image", "mlog_fl", "image"),
            DagEdgeSpec("mlog_fl", "image", "seg_fl", "image"),
            DagEdgeSpec("seg_ph", "mask", "combine", "mask_a"),
            DagEdgeSpec("seg_fl", "mask", "combine", "mask_b"),
            DagEdgeSpec("combine", "mask", "declump", "mask"),
            DagEdgeSpec("declump", "labels", "measure", "labels"),
            DagEdgeSpec("src_phase", "image", "measure", "ch_1"),
            DagEdgeSpec("src_fl", "image", "measure", "ch_2"),
        ]
        return DagWorkflow(name="dual_channel_blobs", nodes=nodes, edges=edges, active_node="declump")

    # Default: Phase Bacteria
    nodes = [
        DagNodeSpec("src_phase", "gui.channel_source", f"Ch: {primary_ch}", {"channel": primary_ch, "z_project": "slice"}, 30, 88),
        DagNodeSpec("blur", "preprocess.gaussian_blur", "gaussian_blur", {"sigma": 1.0}, 230, 88),
        DagNodeSpec("thresh", "segment.threshold_segment", "threshold_segment", {"method": "local", "dark_foreground": True, "block_size": 25, "local_offset": 0.06, "min_size": 25}, 430, 88),
        DagNodeSpec("declump", "segment.declump", "declump", {"min_distance": 5, "min_cell_size": 25}, 630, 88),
        DagNodeSpec("measure", "gui.multi_measure", "multi_measure", {"pixel_microns": 0.065}, 830, 88),
    ]
    edges = [
        DagEdgeSpec("src_phase", "image", "blur", "image"),
        DagEdgeSpec("blur", "image", "thresh", "image"),
        DagEdgeSpec("thresh", "mask", "declump", "mask"),
        DagEdgeSpec("declump", "labels", "measure", "labels"),
        DagEdgeSpec("src_phase", "image", "measure", "ch_1"),
    ]
    return DagWorkflow(name="phase_bacteria_dag", nodes=nodes, edges=edges, active_node="declump")


def export_workflow_json(workflow: DagWorkflow) -> dict[str, Any]:
    """Serialize ``DagWorkflow`` into ``momia3.pipeline``-compatible JSON + UI layout."""
    nmap = workflow.node_map()
    incoming: dict[str, list[DagEdgeSpec]] = {n.id: [] for n in workflow.nodes}
    for edge in workflow.edges:
        if edge.dst_node in incoming and edge.src_node in nmap:
            incoming[edge.dst_node].append(edge)

    steps: list[dict[str, Any]] = []
    layout_nodes: dict[str, Any] = {}
    for node in workflow.nodes:
        step: dict[str, Any] = {"id": node.id, "op": node.op}
        ins = incoming.get(node.id, [])
        if ins:
            step["inputs"] = {e.dst_port: f"{e.src_node}.{e.src_port}" for e in ins}
        step["params"] = copy.deepcopy(node.params)
        steps.append(step)
        layout_nodes[node.id] = {
            "title": node.title,
            "x": round(float(node.x), 1),
            "y": round(float(node.y), 1),
            "bypass": bool(node.bypass),
        }

    return {
        "name": workflow.name,
        "version": "1",
        "steps": steps,
        "layout": {
            "active_node": workflow.active_node,
            "nodes": layout_nodes,
        },
    }


def load_workflow_json(payload: Mapping[str, Any] | str) -> DagWorkflow:
    """Parse ``momia3.pipeline``-compatible workflow JSON back into a ``DagWorkflow``."""
    data = json.loads(payload) if isinstance(payload, str) else dict(payload)
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Workflow JSON must contain a non-empty 'steps' list.")
    layout = data.get("layout") or {}
    layout_nodes = layout.get("nodes") or {}
    catalog = build_dag_catalog()

    nodes: list[DagNodeSpec] = []
    edges: list[DagEdgeSpec] = []
    for idx, step in enumerate(steps):
        sid = str(step["id"])
        op = str(step["op"])
        ln = layout_nodes.get(sid) or {}
        desc = catalog.get(op)
        default_title = desc.short_name if desc is not None else op.split(".")[-1]
        nodes.append(
            DagNodeSpec(
                id=sid,
                op=op,
                title=str(ln.get("title") or default_title),
                params=dict(step.get("params") or {}),
                x=float(ln.get("x", 30 + idx * 195)),
                y=float(ln.get("y", 88)),
                bypass=bool(ln.get("bypass", False)),
            )
        )
        for dst_port, ref in (step.get("inputs") or {}).items():
            src_node, _, src_port = str(ref).rpartition(".")
            if src_node and src_port:
                edges.append(DagEdgeSpec(src_node, src_port, sid, str(dst_port)))

    return DagWorkflow(
        name=str(data.get("name", "workflow")),
        nodes=nodes,
        edges=edges,
        active_node=layout.get("active_node") or (nodes[-1].id if nodes else None),
    )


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
            )
            self.signals.finished.emit(self.request_id, res, "", self.is_full_frame)
        except Exception as exc:
            self.signals.finished.emit(self.request_id, None, str(exc), self.is_full_frame)
