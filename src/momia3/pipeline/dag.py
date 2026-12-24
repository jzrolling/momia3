"""Headless, Qt-free ComfyUI-style DAG workflow engine for ``momia3``.

Provides the canonical node-graph model (:class:`DagWorkflow`,
:class:`DagNodeSpec`, :class:`DagEdgeSpec`), operator catalog discovery
(:func:`build_dag_catalog`), port-compatibility & topology validation,
memory-bounded LRU intermediate caching (:class:`BoundedDagCache`),
aspect-preserving ``NumPy + Pillow`` micro-thumbnail rendering
(:func:`render_micro_thumbnail_rgb`), and bounded execution
(:func:`execute_dag`).

GUI layers (such as :mod:`momia3.gui.dag_engine`) adapt ``thumbnail_rgb``
to ``QImage`` and wrap execution inside ``QRunnable`` workers without
coupling the core DAG engine to Qt or napari.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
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
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from skimage.measure import label as cc_label

from momia3.ops import measure as measure_ops
from momia3.pipeline.registry import REGISTRY, OpSpec, StepContext, get, list_ops

__all__ = [
    "CATEGORY_SPECS",
    "MAX_DAG_CACHE_BYTES",
    "MAX_LIVE_DAG_PIXELS",
    "OP_GROUP_ORDER",
    "PORT_COLORS",
    "BoundedDagCache",
    "CategoryId",
    "ChannelSourceParams",
    "DagEdgeSpec",
    "DagExecutionResult",
    "DagNodeOutput",
    "DagNodeSpec",
    "DagOpDescriptor",
    "DagPort",
    "DagWorkflow",
    "MultiMeasureParams",
    "PortType",
    "StreamType",
    "WandOpMeta",
    "build_dag_catalog",
    "build_dag_template",
    "dag_ports_compatible",
    "ensure_ops_loaded",
    "execute_dag",
    "export_workflow_json",
    "load_workflow_json",
    "render_micro_thumbnail_rgb",
    "topological_sort_dag",
    "validate_dag",
]

MAX_DAG_CACHE_BYTES = 64 * 1024 * 1024  # 64 MB hard cap on cached node arrays
MAX_LIVE_DAG_PIXELS = 512 * 512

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
    "localization.compartment_stats",
})
_CALIBRATION_OPS = frozenset({
    "calibrate.apply_basic",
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
_TORCH_OPS = frozenset({"segment.omnipose_frame", "segment.ai_segment", "segment.cellsift_filter"})
_HEAVY_OPS = frozenset({"segment.omnipose_frame", "segment.ai_segment", "segment.cellsift_filter", "preprocess.deconvolve"})

# Progressive disclosure: operators tagged as "advanced" are hidden from the
# default DAG palette until "Show Advanced" is toggled or matched by Search.
_ADVANCED_OPS = frozenset({
    "preprocess.masked_gaussian",
    "preprocess.convolve",
    "preprocess.unsharp_mask",
    "preprocess.dark_correct",
    "preprocess.hot_pixel_correct",
    "preprocess.vignetting_correct",
    "preprocess.dual_bandpass",
    "preprocess.wavelet_background",
    "preprocess.image_math",
    "preprocess.scalar_math",
    "segment.invert_mask",
    "segment.combine_masks",
    "segment.compute_dist",
    "measure.image_qc",
    "measure.intensity_moments",
    "measure.texture_haralick",
    "measure.texture_lbp",
    "characterize.midline_profile",
    "characterize.outline_profile",
    "characterize.demographic_maps",
    "characterize.demographic_projection",
    "characterize.efd_shape_space",
    "characterize.orientation_coherence",
    "characterize.assign_pole_age",
    "characterize.growth_stats",
    "localization.radial_intensity_distribution",
    "localization.rod_coordinates",
    "localization.rod_profile",
    "outline.curvature_shape_descriptors",
    "outline.fill_cells_geometry",
    "midline.fill_cells_midline",
})

OP_GROUP_ORDER: tuple[str, ...] = (
    "Sources & Input",
    "Basic & Primary Filters",
    "Calibration & Illumination",
    "Morphology",
    "Segmentation & Geometry",
    "Measure & Characterize",
    "External Plugins",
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
    "preprocess.denoise": ("Basic & Primary Filters", "Smoothing & Denoising", "numba / cv2 / skimage"),
    "preprocess.deconvolve": ("Basic & Primary Filters", "Deconvolution", "momia3 / Deconwolf"),
    "preprocess.log_filter": ("Basic & Primary Filters", "Convolution & Derivatives", "scipy / torch"),
    "preprocess.multi_log": ("Basic & Primary Filters", "Convolution & Derivatives", "scipy / torch"),
    "preprocess.dog_filter": ("Basic & Primary Filters", "Convolution & Derivatives", "skimage / torch"),
    "preprocess.edge_filter": ("Basic & Primary Filters", "Convolution & Derivatives", "skimage / cv2 / torch"),
    "preprocess.convolve": ("Basic & Primary Filters", "Convolution & Derivatives", "scipy / torch"),
    "preprocess.unsharp_mask": ("Basic & Primary Filters", "Convolution & Derivatives", "skimage / torch"),
    "preprocess.ridge_filter": ("Basic & Primary Filters", "Ridge & Vesselness", "numba / skimage"),
    "preprocess.image_math": ("Basic & Primary Filters", "Arithmetic & Tensor Ops", "numpy / momia3"),
    "preprocess.scalar_math": ("Basic & Primary Filters", "Arithmetic & Tensor Ops", "numpy / momia3"),
    # Calibration & Illumination
    "calibrate.apply_basic": ("Calibration & Illumination", "Sensor Calibration", "momia3 / BaSiC"),
    "calibrate.picasso": ("Calibration & Illumination", "Multi-Channel Calibration", "momia3 / PICASSO"),
    "calibrate.drift_corr_global": ("Calibration & Illumination", "Multi-Channel Calibration", "momia3 / FFT"),
    "preprocess.dark_correct": ("Calibration & Illumination", "Sensor Calibration", "momia3"),
    "preprocess.hot_pixel_correct": ("Calibration & Illumination", "Sensor Calibration", "momia3"),
    "preprocess.vignetting_correct": ("Calibration & Illumination", "Sensor Calibration", "momia3"),
    "preprocess.background_correct": ("Calibration & Illumination", "Background & Bandpass", "momia3 / skimage"),
    "preprocess.rolling_ball_background_fft": ("Calibration & Illumination", "Background & Bandpass", "momia3"),
    "preprocess.dual_bandpass": ("Calibration & Illumination", "Background & Bandpass", "momia3"),
    "preprocess.wavelet_background": ("Calibration & Illumination", "Background & Bandpass", "momia2 / Starlet wavelet"),
    "preprocess.normalize": ("Calibration & Illumination", "Intensity & Contrast", "momia3"),
    "preprocess.contrast_enhance": ("Calibration & Illumination", "Intensity & Contrast", "cv2 / skimage"),
    "preprocess.invert_intensity": ("Calibration & Illumination", "Intensity & Contrast", "momia3"),
    # Morphology
    "preprocess.morph_filter": ("Morphology", "Grayscale Morphology", "cv2 / skimage / torch"),
    "segment.binary_morphology": ("Morphology", "Binary Mask Operations", "numba / cv2 / skimage"),
    "segment.invert_mask": ("Morphology", "Binary Mask Operations", "momia3"),
    "segment.combine_masks": ("Morphology", "Binary Mask Operations", "momia3"),
    "segment.label_morphology": ("Morphology", "Instance Label Operations", "numba / skimage"),
    "segment.cleanup_labels": ("Morphology", "Instance Label Operations", "momia3 / skimage"),
    "segment.mask_to_labels": ("Morphology", "Instance Label Operations", "skimage"),
    "segment.labels_to_mask": ("Morphology", "Instance Label Operations", "momia3 / numba"),
    # Segmentation & Geometry
    "segment.threshold_segment": ("Segmentation & Geometry", "Thresholding & AI Segmentation", "skimage"),
    "segment.ai_segment": ("Segmentation & Geometry", "Thresholding & AI Segmentation", "omnipose / unet / torch"),
    "segment.omnipose_frame": ("Segmentation & Geometry", "Thresholding & AI Segmentation", "omnipose / torch"),
    "segment.declump": ("Segmentation & Geometry", "Distance & Instance Splitting", "momia3 / skimage"),
    "segment.reconstruct": ("Segmentation & Geometry", "Distance & Instance Splitting", "momia3 / CPU"),
    "segment.compute_dist": ("Segmentation & Geometry", "Distance & Instance Splitting", "scipy"),
    "outline.extract_outlines": ("Segmentation & Geometry", "Outlines & Midlines", "momia3"),
    "midline.extract_midlines": ("Segmentation & Geometry", "Outlines & Midlines", "momia3"),
    "geometry.intrinsic_fields": ("Segmentation & Geometry", "Intrinsic Geometry Fields", "momia3"),
    "geometry.mask_position_fields": ("Segmentation & Geometry", "Intrinsic Geometry Fields", "momia3"),
    "geometry.curvature_propagation": ("Segmentation & Geometry", "Intrinsic Geometry Fields", "momia3"),
    "geometry.canonical_coordinates": ("Segmentation & Geometry", "Intrinsic Geometry Fields", "momia3"),
    # Measure & Characterize
    "gui.multi_measure": ("Measure & Characterize", "Cell Tables & Multi-Channel", "momia3"),
    "measure.labels_to_cells": ("Measure & Characterize", "Cell Tables & Multi-Channel", "momia3"),
    "measure.image_qc": ("Measure & Characterize", "Cell Tables & Multi-Channel", "numba / skimage"),
    "segment.mask_qc": ("Measure & Characterize", "Cell Tables & Multi-Channel", "momia3"),
    "segment.cellsift_filter": ("Measure & Characterize", "Cell Tables & Multi-Channel", "momia3 / CellSift v5"),
    "measure.intensity_stats": ("Measure & Characterize", "Intensity & Texture", "momia3"),
    "measure.colocalization": ("Measure & Characterize", "Intensity & Texture", "momia3 / skimage"),
    "measure.intensity_moments": ("Measure & Characterize", "Intensity & Texture", "momia3"),
    "measure.texture_haralick": ("Measure & Characterize", "Intensity & Texture", "momia3"),
    "measure.texture_lbp": ("Measure & Characterize", "Intensity & Texture", "skimage"),
    "characterize.find_puncta": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3 / skimage"),
    "characterize.spot_vs_donut": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3 / FISH"),
    "characterize.decode_barcodes": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3 / Hungarian"),
    "characterize.midline_profile": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "characterize.outline_profile": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "characterize.demographic_maps": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "characterize.demographic_projection": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "localization.radial_intensity_distribution": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "localization.rod_coordinates": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "localization.rod_profile": ("Measure & Characterize", "Subcellular Spots & Profiles", "momia3"),
    "outline.fill_cells_geometry": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "midline.fill_cells_midline": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "geometry.extract_geometry_table": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "characterize.contact_metrics": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "characterize.curvature_shape_space": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3 / InShaDe-alt"),
    "characterize.efd_shape_space": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "outline.curvature_shape_descriptors": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3 / InShaDe-alt"),
    "characterize.orientation_coherence": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "characterize.assign_pole_age": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "characterize.growth_stats": ("Measure & Characterize", "Morphology, Neighbor & Lineage", "momia3"),
    "analytics.embed_pca_umap": ("Measure & Characterize", "Downstream Analytics (Track B)", "momia3 / PCA+UMAP"),
    "analytics.length_binned_localization": ("Measure & Characterize", "Downstream Analytics (Track B)", "momia3 / GEMATRIA"),
    "analytics.gematria_nmf": ("Measure & Characterize", "Downstream Analytics (Track B)", "momia3 / GEMATRIA"),
    "analytics.lineage_conservation": ("Measure & Characterize", "Downstream Analytics (Track B)", "momia3 / Lineage"),
    "analytics.render_plots": ("Measure & Characterize", "Downstream Analytics (Track B)", "momia3 / matplotlib"),
    "analytics.remove_outliers_batch": ("Measure & Characterize", "Screening & Population Stats", "momia3 / Polars"),
    "analytics.aggregate_by_group": ("Measure & Characterize", "Screening & Population Stats", "momia3 / Polars"),
    "analytics.normalize_batch": ("Measure & Characterize", "Screening & Population Stats", "momia3 / ComBat+MAD"),
    "analytics.dose_trajectory_dtw": ("Measure & Characterize", "Screening & Population Stats", "momia3 / Numba DTW"),
    "analytics.rank_effect_sizes": ("Measure & Characterize", "Screening & Population Stats", "momia3 / Stats"),
}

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


def ensure_ops_loaded(project_dir: str | Path | None = None) -> None:
    """Import built-in pipeline registration modules and discover external plugins."""
    if not REGISTRY:
        for mod in (
            "momia3.pipeline.steps",
            "momia3.pipeline.cellsift_steps",
            "momia3.pipeline.io_ops",
            "momia3.pipeline.localization_steps",
            "momia3.pipeline.features",
            "momia3.pipeline.geometry_steps",
        ):
            importlib.import_module(mod)
    from momia3.pipeline.plugins import load_external_plugins

    load_external_plugins(project_dir)


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


class ChannelSourceParams(BaseModel):
    """Parameters of the ``gui.channel_source`` source node."""

    channel: str = Field("Phase", description="Source image channel name")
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
    persistence: Literal["ephemeral", "heavy", "product"] = "ephemeral"
    requires_columns: tuple[str, ...] = ()
    provides_columns: tuple[str, ...] = ()
    channel_role: Literal["any", "phase", "fluorescence"] = "any"
    tier: Literal["core", "advanced"] = "core"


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
    """Executed summary, thumbnail, and optional retained buffer for one node."""

    node_id: str
    op: str
    kind: PortType
    data: Any
    thumbnail: Any | None
    elapsed_ms: float
    summary: str
    cached: bool = False
    bypassed: bool = False
    cells_table: pl.DataFrame | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)
    thumbnail_rgb: np.ndarray | None = None
    port_outputs: dict[str, Any] = field(default_factory=dict)
    aux_data: dict[str, Any] = field(default_factory=dict)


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
# Classification, Port Compatibility & Catalog
# ------------------------------------------------------------------


def _classify_category(spec: OpSpec, output_port: PortType) -> CategoryId:
    name = spec.name
    if name in _CALIBRATION_OPS:
        return "calibration"
    if name.startswith("preprocess."):
        return "enhance"
    if name in ("segment.mask_qc", "segment.cellsift_filter"):
        return "measure"
    if name.startswith("segment."):
        return "segment"
    if name in ("outline.extract_outlines", "midline.extract_midlines") or name.startswith("geometry."):
        return "geometry"
    if name.startswith("measure."):
        return "measure"
    if output_port in ("points", "metrics", "table"):
        return "characterize"
    return "characterize"


def _classify_single_output(
    out_key: str,
    out_kind: str,
    *,
    allow_json: bool,
) -> PortType | None:
    base_kind = out_kind.rstrip("?")
    if base_kind == "array":
        if out_key == "labels":
            return "labels"
        if out_key in ("mask", "pass_mask"):
            return "mask"
        if out_key in ("image", "images", "channels", "dist", "score_map"):
            return "image"
    if base_kind in ("table", "table:cells"):
        return "table"
    if base_kind == "json" and allow_json:
        return "metrics"
    return None


def _classify_output_ports(spec: OpSpec) -> tuple[DagPort, ...]:
    if spec.name == "outline.extract_outlines":
        return (DagPort("outlines", "outlines", True),)
    if spec.name == "midline.extract_midlines":
        return (DagPort("midlines", "midlines", True),)
    if spec.name == "characterize.find_puncta":
        return (DagPort("puncta", "points", True),)
    if spec.name in (
        "characterize.curvature_shape_space",
        "characterize.efd_shape_space",
        "analytics.embed_pca_umap",
    ):
        return (DagPort("cells", "table", True),)
    if any(v.rstrip("?") == "store" for v in spec.outputs.values()):
        return ()
    if not spec.outputs:
        return ()
    allow_json = len(spec.outputs) == 1
    ports: list[DagPort] = []
    for out_key, out_kind in spec.outputs.items():
        pk = _classify_single_output(out_key, out_kind, allow_json=allow_json)
        if pk is not None:
            ports.append(DagPort(out_key, pk, True))
    return tuple(ports)


def _classify_output_port(spec: OpSpec) -> tuple[str, PortType] | None:
    ports = _classify_output_ports(spec)
    if not ports:
        return None
    return ports[0].name, ports[0].kind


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
    if arg_name in ("labels", "labels_b"):
        return "labels"
    if arg_name == "outlines":
        return "outlines"
    if arg_name == "midlines":
        return "midlines"
    if arg_name in ("spots", "puncta", "points"):
        return "points"
    if arg_name == "codebook" and base == "json":
        return "metrics"
    if arg_name == "cells":
        return "table"
    if base == "table" or base.startswith("table:"):
        return "table"
    if base == "array":
        return "image"
    return None


def _default_params_for_model(model: type[BaseModel], op_name: str) -> dict[str, Any]:
    try:
        params = model.model_validate({}).model_dump(mode="json")
    except Exception:
        # Defensive fallback for models with required fields (e.g. external plugins)
        params = {
            name: (
                field.default_factory()
                if field.default_factory is not None
                else (None if field.is_required() else field.default)
            )
            for name, field in model.model_fields.items()
        }
    params.update(_DEFAULT_OVERRIDES.get(op_name, {}))
    return params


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


def build_dag_catalog(project_dir: str | Path | None = None) -> dict[str, DagOpDescriptor]:
    """Build operator descriptors for the ComfyUI-style DAG workflow engine."""
    ensure_ops_loaded(project_dir)
    has_torch = _torch_available()
    catalog: dict[str, DagOpDescriptor] = {}

    src_grp, src_sub, src_orig = _taxonomy_for_op("gui.channel_source", "source")
    catalog["gui.channel_source"] = DagOpDescriptor(
        op="gui.channel_source",
        short_name="channel_source",
        category="source",
        description="Read a named 2D frame (or Z-projection) from a source image channel.",
        inputs=(),
        outputs=(DagPort("image", "image", True),),
        params_model=ChannelSourceParams,
        default_params=ChannelSourceParams().model_dump(mode="json"),
        group=src_grp,
        subgroup=src_sub,
        origin=src_orig,
    )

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
        out_ports = _classify_output_ports(spec)
        if not out_ports:
            continue
        out_key, out_port = out_ports[0].name, out_ports[0].kind

        in_ports: list[DagPort] = []
        valid = True
        for arg_name, arg_type in spec.inputs.items():
            if arg_type.rstrip("?") == "store":
                valid = False
                break
            if arg_type.rstrip("?") == "json" and arg_name not in ("outlines", "midlines", "codebook"):
                valid = False
                break
            pk = _port_kind_for_arg(arg_name, arg_type)
            if pk is None:
                valid = False
                break
            in_ports.append(DagPort(arg_name, pk, required=not arg_type.endswith("?")))
        if not valid or not in_ports:
            continue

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
        if spec.provenance.get("external_plugin") == "true":
            grp = "External Plugins"
            subgrp = str(spec.provenance.get("category") or category).capitalize()
            origin = f"plugin ({spec.provenance.get('scope', 'external')})"
        catalog[spec.name] = DagOpDescriptor(
            op=spec.name,
            short_name=spec.name.split(".")[-1],
            category=category,
            description=spec.description,
            inputs=tuple(in_ports),
            outputs=out_ports,
            params_model=spec.params_model,
            default_params=_default_params_for_model(spec.params_model, spec.name),
            available=avail,
            unavailable_reason=reason,
            heavy=(spec.name in _HEAVY_OPS),
            wand_meta=meta,
            group=grp,
            subgroup=subgrp,
            origin=origin,
            persistence=spec.persistence,
            requires_columns=spec.requires_columns,
            provides_columns=spec.provides_columns,
            channel_role=spec.channel_role,
            tier="advanced" if (spec.tier == "advanced" or spec.name in _ADVANCED_OPS) else "core",
        )

    grp_order = {name: i for i, name in enumerate(OP_GROUP_ORDER)}
    return dict(
        sorted(
            catalog.items(),
            key=lambda kv: (grp_order.get(kv[1].group, 99), kv[1].subgroup, kv[1].short_name),
        )
    )


# ------------------------------------------------------------------
# Memory-Bounded LRU Cache & NumPy+PIL Micro-Thumbnails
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
        if any(isinstance(v, (np.ndarray, pl.DataFrame, Mapping)) for v in obj.values()):
            return max(512, sum(_estimate_bytes(v) for v in obj.values()))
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


def render_micro_thumbnail_rgb(
    kind: PortType,
    data: Any,
    size: tuple[int, int] = (128, 96),
) -> np.ndarray:
    """Render an aspect-preserving ``(H, W, 3)`` uint8 RGB thumbnail via NumPy + Pillow."""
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
        else:
            lbl = np.asarray(patch, dtype=np.int64)
            fg = lbl > 0
            idx = (lbl[fg] % (len(_LABEL_PALETTE) - 1)) + 1
            rgb[fg] = _LABEL_PALETTE[idx]
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    if kind in ("outlines", "midlines") and isinstance(data, list) and len(data) > 0:
        pts_all = [np.asarray(poly, dtype=float) for poly in data if len(poly) >= 2]
        if not pts_all:
            tw, th = min(max_w, 96), min(max_h, 54)
            return np.full((th, tw, 3), 20, dtype=np.uint8)
        stacked = np.vstack(pts_all)
        y_min, x_min = float(stacked[:, 0].min()), float(stacked[:, 1].min())
        y_span = max(1.0, float(stacked[:, 0].max()) - y_min)
        x_span = max(1.0, float(stacked[:, 1].max()) - x_min)
        scale = min((max_w - 8) / x_span, (max_h - 8) / y_span)
        tw = max(32, min(max_w, int(round(x_span * scale)) + 8))
        th = max(24, min(max_h, int(round(y_span * scale)) + 8))
        im = Image.new("RGB", (tw, th), (20, 20, 20))
        draw = ImageDraw.Draw(im)
        color = (76, 175, 80) if kind == "outlines" else (139, 195, 74)
        for poly in pts_all[:120]:
            coords = [
                (float(px - x_min) * scale + 4.0, float(py - y_min) * scale + 4.0)
                for py, px in poly
            ]
            if kind == "outlines" and len(coords) >= 3:
                draw.polygon(coords, outline=color)
            elif len(coords) >= 2:
                draw.line(coords, fill=color, width=1)
        return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))

    if kind == "points" and isinstance(data, np.ndarray) and len(data) > 0:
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
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    if kind == "table" and isinstance(data, pl.DataFrame):
        tw, th = min(max_w, 96), min(max_h, 54)
        rgb = np.full((th, tw, 3), 20, dtype=np.uint8)
        rgb[10:14, 10 : tw - 10] = np.array([179, 136, 255], dtype=np.uint8)
        rows = min(4, max(1, data.height))
        for r in range(rows):
            y0 = 18 + r * 8
            rgb[y0 : y0 + 3, 10 : tw - 16] = np.array([110, 118, 135], dtype=np.uint8)
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    tw, th = min(max_w, 96), min(max_h, 54)
    return np.full((th, tw, 3), 20, dtype=np.uint8)


# ------------------------------------------------------------------
# Pure Wire / Geometry Helpers (Shared with Magic Wand)
# ------------------------------------------------------------------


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

    if op_name == "outline.curvature_shape_descriptors" and isinstance(raw_out, Mapping):
        feats = raw_out.get("features") or []
        names = raw_out.get("feature_names") or []
        return f"{len(feats)} cells · {len(names)} desc", {
            "n_cells": len(feats),
            "n_descriptors": len(names),
        }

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
    outlines_json: Any | None = None,
    midlines_json: Any | None = None,
) -> tuple[Any, Any | None, Any | None]:
    from momia3.ops.measure import labels_to_cells as raw_labels_to_cells
    from momia3.ops.midline import extract_midlines, fill_cells_midline
    from momia3.ops.outline import extract_outlines, fill_cells_geometry
    from momia3.pipeline.steps import _outlines_from_json, _outlines_to_json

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


# ------------------------------------------------------------------
# Topological Sort, Validation & Bounded DAG Execution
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


def check_column_contracts(
    workflow: DagWorkflow,
    catalog: Mapping[str, DagOpDescriptor] | None = None,
) -> list[str]:
    """Check CellProfiler-style ``requires_columns`` / ``provides_columns`` along table edges."""
    ops = catalog if catalog is not None else build_dag_catalog()
    nmap = workflow.node_map()
    order = topological_sort_dag(workflow)
    provided: dict[str, set[str]] = {}
    warnings: list[str] = []
    for nid in order:
        node = nmap[nid]
        desc = ops.get(node.op)
        if desc is None:
            continue
        cols: set[str] = set()
        for edge in workflow.edges:
            if edge.dst_node == nid:
                cols.update(provided.get(edge.src_node, set()))
        missing = [c for c in desc.requires_columns if c not in cols]
        if missing and any(e.dst_node == nid for e in workflow.edges):
            warnings.append(
                f"Node {node.id!r} ({node.op}) expects table column(s) {missing} from upstream."
            )
        cols.update(desc.provides_columns)
        provided[nid] = cols
    return warnings


def validate_dag(
    workflow: DagWorkflow,
    catalog: Mapping[str, DagOpDescriptor] | None = None,
) -> list[str]:
    """Validate node ops, parameters, port wiring, and acyclicity of ``workflow``."""
    ops = catalog if catalog is not None else build_dag_catalog()
    errors: list[str] = []
    nmap = workflow.node_map()

    if len(nmap) != len(workflow.nodes):
        errors.append("Duplicate node IDs detected in workflow.")

    for node in workflow.nodes:
        desc = ops.get(node.op)
        if desc is None:
            errors.append(f"Node {node.id!r}: unknown DAG operator {node.op!r}.")
            continue
        if not desc.available:
            errors.append(f"Node {node.id!r} ({node.op}): {desc.unavailable_reason or 'unavailable'}.")
        try:
            desc.params_model.model_validate(node.params)
        except Exception as exc:
            errors.append(f"Node {node.id!r} ({node.op}) invalid params: {exc}")

    for edge in workflow.edges:
        src_n = nmap.get(edge.src_node)
        dst_n = nmap.get(edge.dst_node)
        if src_n is None:
            errors.append(f"Edge references missing src_node {edge.src_node!r}.")
            continue
        if dst_n is None:
            errors.append(f"Edge references missing dst_node {edge.dst_node!r}.")
            continue
        if edge.src_node == edge.dst_node:
            errors.append(f"Self-loop edge on node {edge.src_node!r}.")
            continue
        src_desc = ops.get(src_n.op)
        dst_desc = ops.get(dst_n.op)
        if src_desc is None or dst_desc is None:
            continue
        src_port = next((p for p in src_desc.outputs if p.name == edge.src_port), None)
        dst_port = next((p for p in dst_desc.inputs if p.name == edge.dst_port), None)
        if src_port is None:
            errors.append(
                f"Edge {edge.src_node}.{edge.src_port} -> {edge.dst_node}.{edge.dst_port}: "
                f"{src_n.op} has no output port {edge.src_port!r}."
            )
            continue
        if dst_port is None:
            errors.append(
                f"Edge {edge.src_node}.{edge.src_port} -> {edge.dst_node}.{edge.dst_port}: "
                f"{dst_n.op} has no input port {edge.dst_port!r}."
            )
            continue
        if not dag_ports_compatible(src_port.kind, dst_port.kind):
            errors.append(
                f"Incompatible port types: {edge.src_node}.{edge.src_port} ({src_port.kind}) "
                f"-> {edge.dst_node}.{edge.dst_port} ({dst_port.kind})."
            )

    try:
        topological_sort_dag(workflow)
    except ValueError as exc:
        errors.append(str(exc))

    return errors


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
            raise ValueError("No source image loaded.")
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
    """Convert canonical wire output into display-ready polylines/summary."""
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
    render_thumbnails: bool = True,
    pixel_microns: float | None = None,
    project_path: str | Path | None = None,
    fov_id: int | None = None,
    batch_id: str | None = None,
    keep_all_outputs: bool = False,
    precomputed_cellsift: Mapping[str, Mapping[str, Any]] | None = None,
    roi_mask_gate_nodes: Mapping[str, np.ndarray] | None = None,
    precomputed_norm_bounds: Mapping[str, tuple[float, float]] | None = None,
) -> DagExecutionResult:
    """Execute a DAG workflow over an ROI or full frame with bounded memory."""
    ops = catalog if catalog is not None else build_dag_catalog()
    order = topological_sort_dag(workflow)
    nmap = workflow.node_map()

    downstream_refs: dict[str, int] = {nid: 0 for nid in order}
    incoming: dict[str, dict[str, DagEdgeSpec]] = {nid: {} for nid in order}
    for edge in workflow.edges:
        if edge.src_node in nmap and edge.dst_node in nmap:
            incoming[edge.dst_node][edge.dst_port] = edge
            downstream_refs[edge.src_node] += 1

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
    node_channels: dict[str, str] = {}
    live_values: dict[str, Any] = {}
    live_port_values: dict[tuple[str, str], Any] = {}
    live_port_kinds: dict[tuple[str, str], PortType] = {}
    outputs: dict[str, DagNodeOutput] = {}
    latest_cells: pl.DataFrame | None = None
    all_metrics: list[dict[str, Any]] = []
    latest_image_ref: np.ndarray | None = None

    def _resolve_edge(edge: DagEdgeSpec) -> tuple[Any, PortType] | None:
        pkey = (edge.src_node, edge.src_port)
        if pkey in live_port_values:
            return live_port_values[pkey], live_port_kinds[pkey]
        if edge.src_node in live_values:
            return live_values[edge.src_node], node_kinds[edge.src_node]
        return None

    def _coerce_port_value(
        p_kind: PortType,
        raw_out: Any,
        op_name: str,
    ) -> tuple[Any, Any, str, pl.DataFrame | None, list[dict[str, Any]]]:
        p_cells: pl.DataFrame | None = None
        p_metrics: list[dict[str, Any]] = []
        if p_kind == "image":
            v = np.asarray(raw_out, dtype=np.float32)
            return v, v, f"{v.shape[1]}×{v.shape[0]}", None, []
        if p_kind == "mask":
            v = np.asarray(raw_out) != 0
            return v, v, f"{int(np.count_nonzero(v))} px", None, []
        if p_kind == "labels":
            arr = np.asarray(raw_out)
            v = arr if np.issubdtype(arr.dtype, np.integer) else arr.astype(np.int32)
            n_inst = int(np.count_nonzero(np.unique(v)))
            return v, v, f"{n_inst} cells", None, []
        if p_kind == "points":
            v = _filter_points_in_bounds(np.asarray(raw_out), y0, x0, bounds)
            return v, v, f"{len(v)} pts", None, []
        if p_kind in ("outlines", "midlines"):
            disp, shape_sum = _wire_to_display(p_kind, raw_out, y0, x0, bounds)
            return raw_out, disp, shape_sum or "", None, []
        if p_kind == "table":
            v = _to_polars(raw_out)
            p_cells = v
            return v, v, f"{v.height} rows", p_cells, []
        m_sum, m_details = _summarize_metrics(op_name, raw_out)
        p_metrics = [{"op": op_name, "summary": m_sum, "details": m_details}]
        return m_details, m_details, m_sum, None, p_metrics

    resolved_project = Path(project_path) if project_path is not None else None
    with tempfile.TemporaryDirectory(prefix="momia3_dag_") as tmpdir:
        ctx = StepContext(
            step_id="workflow_dag",
            workspace=Path(tmpdir),
            project_path=resolved_project,
            metadata={
                "bounds": list(bounds),
                "fov_id": fov_id,
                "batch_id": batch_id,
            },
        )

        for nid in order:
            if cancel_check is not None and cancel_check():
                live_values.clear()
                live_port_values.clear()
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
                f"{p}={node_sigs.get(e.src_node, '')}:{e.src_port}"
                for p, e in sorted(in_edges.items())
            ]
            sig = _hash_signature(node.op, node.params, node.bypass, up_sigs, context_key)
            node_sigs[nid] = sig

            cached_val = work_cache.get(nid, sig) if work_cache is not None else None
            t0 = time.perf_counter()
            was_cached = cached_val is not None
            cells_df: pl.DataFrame | None = None
            node_metrics: list[dict[str, Any]] = []
            port_wire_vals: dict[str, Any] = {}
            port_disp_vals: dict[str, Any] = {}
            aux_data: dict[str, Any] = {}

            if node.bypass and desc.inputs:
                first_edge = next(
                    (in_edges[p.name] for p in desc.inputs if p.name in in_edges),
                    None,
                )
                resolved_in = _resolve_edge(first_edge) if first_edge is not None else None
                if resolved_in is None:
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
                val, out_kind = resolved_in
                display_val, _ = _wire_to_display(out_kind, val, y0, x0, bounds)
                elapsed_ms = 0.0
                summary = "bypassed"
                if desc.outputs:
                    port_wire_vals[desc.outputs[0].name] = val
                    port_disp_vals[desc.outputs[0].name] = display_val
            elif was_cached:
                out_kind = desc.outputs[0].kind
                elapsed_ms = 0.0
                if isinstance(cached_val, Mapping) and cached_val.get("__multi_port__"):
                    cached_ports = cached_val.get("ports") or {}
                    cached_metrics = list(cached_val.get("metrics") or [])
                    for op_port in desc.outputs:
                        if op_port.name in cached_ports:
                            pv = cached_ports[op_port.name]
                            pdisp, _ = _wire_to_display(op_port.kind, pv, y0, x0, bounds)
                            port_wire_vals[op_port.name] = pv
                            port_disp_vals[op_port.name] = pdisp
                            if op_port.kind == "table" and isinstance(pv, pl.DataFrame):
                                cells_df = pv
                                latest_cells = pv
                    if cached_metrics:
                        node_metrics = cached_metrics
                        all_metrics.extend(cached_metrics)
                    cached_aux = cached_val.get("aux_data")
                    if isinstance(cached_aux, Mapping):
                        aux_data = dict(cached_aux)
                    primary_name = desc.outputs[0].name
                    val = port_wire_vals[primary_name]
                    display_val = port_disp_vals[primary_name]
                else:
                    val = cached_val
                    display_val, cached_sum = _wire_to_display(out_kind, val, y0, x0, bounds)
                    port_wire_vals[desc.outputs[0].name] = val
                    port_disp_vals[desc.outputs[0].name] = display_val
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
                node_channels[nid] = p.channel
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                summary = f"{p.channel} {val.shape[1]}×{val.shape[0]}"
                port_wire_vals["image"] = val
                port_disp_vals["image"] = display_val
            elif node.op == "gui.multi_measure":
                p = MultiMeasureParams.model_validate(node.params)
                lbl_edge = in_edges.get("labels")
                lbl_resolved = _resolve_edge(lbl_edge) if lbl_edge is not None else None
                if lbl_resolved is None:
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
                lbl_raw, lbl_src_kind = lbl_resolved
                lbl_val = np.asarray(lbl_raw)
                if lbl_src_kind == "mask" or not np.issubdtype(lbl_val.dtype, np.integer):
                    lbl_val = cc_label(lbl_val != 0).astype(np.int32)
                intensity_map: dict[str, np.ndarray] = {}
                for port_name in ("ch_1", "ch_2", "ch_3"):
                    ed = in_edges.get(port_name)
                    ch_resolved = _resolve_edge(ed) if ed is not None else None
                    if ch_resolved is not None:
                        src_node = nmap[ed.src_node]
                        ch_label = str(src_node.params.get("channel", ed.src_node))
                        intensity_map[ch_label] = np.asarray(ch_resolved[0], dtype=np.float32)
                if not intensity_map and latest_image_ref is not None:
                    intensity_map["intensity"] = latest_image_ref
                effective_px = float(pixel_microns if pixel_microns is not None else p.pixel_microns)
                cells_df = _to_polars(
                    measure_ops.labels_to_cells(
                        lbl_val,
                        fov_id=0,
                        frame=0,
                        intensity=intensity_map or None,
                        pixel_microns=effective_px,
                    )
                )
                val = cells_df
                display_val = val
                out_kind = "table"
                latest_cells = cells_df
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                summary = f"{cells_df.height} cells · {len(intensity_map)} ch"
                port_wire_vals["cells"] = val
                port_disp_vals["cells"] = display_val
            else:
                op_inputs: dict[str, Any] = {}
                local_mask: np.ndarray | None = None
                local_labels: np.ndarray | None = None
                local_img: np.ndarray | None = latest_image_ref
                missing_reason: str | None = None

                for port in desc.inputs:
                    edge = in_edges.get(port.name)
                    resolved_in = _resolve_edge(edge) if edge is not None else None
                    if resolved_in is None:
                        if port.required:
                            if tolerate_incomplete:
                                missing_reason = "unwired" if edge is None else "waiting"
                                break
                            raise ValueError(f"{node.title} ({node.op}): missing required input {port.name!r}")
                        continue
                    src_val, src_kind = resolved_in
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
                    inferred_ch = None
                    for port in desc.inputs:
                        ed = in_edges.get(port.name)
                        if ed is not None and ed.src_node in node_channels:
                            inferred_ch = node_channels[ed.src_node]
                            break
                    if inferred_ch is not None:
                        node_channels[nid] = inferred_ch
                    ctx.metadata["inferred_channel"] = inferred_ch
                    if precomputed_cellsift is not None and nid in precomputed_cellsift:
                        ctx.metadata["precomputed_cellsift"] = precomputed_cellsift[nid]
                    else:
                        ctx.metadata.pop("precomputed_cellsift", None)

                    if (
                        node.op == "preprocess.normalize"
                        and precomputed_norm_bounds is not None
                        and nid in precomputed_norm_bounds
                        and "image" in op_inputs
                    ):
                        lo_b, hi_b = precomputed_norm_bounds[nid]
                        work_n = np.asarray(op_inputs["image"], dtype=np.float32)
                        if hi_b - lo_b < 1e-12:
                            out_n = np.zeros_like(work_n)
                        else:
                            out_n = np.clip((work_n - float(lo_b)) / float(hi_b - lo_b), 0.0, 1.0)
                        gamma_v = float(getattr(validated_params, "gamma", 1.0))
                        if gamma_v != 1.0:
                            out_n = out_n ** np.float32(gamma_v)
                        dtype_v = str(getattr(validated_params, "dtype", "float32"))
                        if dtype_v == "uint8":
                            out_n = np.round(out_n * 255.0).astype(np.uint8)
                        elif dtype_v == "uint16":
                            out_n = np.round(out_n * 65535.0).astype(np.uint16)
                        else:
                            out_n = out_n.astype(np.float32, copy=False)
                        raw_res = {"image": out_n}
                    else:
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

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                gate_mask = (
                    roi_mask_gate_nodes.get(nid)
                    if roi_mask_gate_nodes is not None
                    else None
                )
                for idx_out, op_port in enumerate(desc.outputs):
                    raw_port_val = raw_res[op_port.name]
                    if (
                        gate_mask is not None
                        and op_port.kind == "mask"
                        and isinstance(raw_port_val, np.ndarray)
                        and raw_port_val.shape == gate_mask.shape
                    ):
                        raw_port_val = (raw_port_val != 0) & gate_mask
                    p_val, p_disp, p_sum, p_cells, p_metrics = _coerce_port_value(
                        op_port.kind, raw_port_val, node.op
                    )
                    port_wire_vals[op_port.name] = p_val
                    port_disp_vals[op_port.name] = p_disp
                    if p_cells is not None:
                        cells_df = p_cells
                        latest_cells = p_cells
                    if p_metrics:
                        node_metrics.extend(p_metrics)
                        all_metrics.extend(p_metrics)
                    if idx_out == 0:
                        val = p_val
                        display_val = p_disp
                        out_kind = op_port.kind
                        summary = f"{p_val.height} cells" if (op_port.kind == "table" and isinstance(p_val, pl.DataFrame)) else p_sum
                        if op_port.kind == "image" and isinstance(p_val, np.ndarray):
                            latest_image_ref = p_val

                # Surface auxiliary JSON summary dicts & patch tables (e.g. segment.cellsift_filter)
                if isinstance(raw_res, Mapping):
                    if (
                        "summary" in raw_res
                        and isinstance(raw_res["summary"], Mapping)
                        and not any(p.name == "summary" for p in desc.outputs)
                    ):
                        m_sum, m_details = _summarize_metrics(node.op, raw_res["summary"])
                        extra_metric = {"op": node.op, "summary": m_sum, "details": m_details}
                        node_metrics.append(extra_metric)
                        all_metrics.append(extra_metric)
                        aux_data["summary"] = dict(raw_res["summary"])
                    if "patches" in raw_res and isinstance(raw_res["patches"], pl.DataFrame):
                        aux_data["patches"] = raw_res["patches"]

                if work_cache is not None and not was_cached:
                    if len(desc.outputs) > 1:
                        work_cache.put(
                            nid,
                            sig,
                            {
                                "__multi_port__": True,
                                "ports": dict(port_wire_vals),
                                "metrics": list(node_metrics),
                                "aux_data": dict(aux_data),
                            },
                        )
                    else:
                        work_cache.put(nid, sig, val)

            node_kinds[nid] = out_kind
            live_values[nid] = val
            for op_port in desc.outputs:
                if op_port.name in port_wire_vals:
                    live_port_values[(nid, op_port.name)] = port_wire_vals[op_port.name]
                    live_port_kinds[(nid, op_port.name)] = op_port.kind
            thumb_rgb = render_micro_thumbnail_rgb(out_kind, display_val) if render_thumbnails else None

            keep_data = bool(keep_all_outputs) or (nid == focus_id) or (not is_full_frame and (y1 - y0) * (x1 - x0) <= MAX_LIVE_DAG_PIXELS)
            outputs[nid] = DagNodeOutput(
                node_id=nid,
                op=node.op,
                kind=out_kind,
                data=display_val if keep_data else None,
                thumbnail=None,
                elapsed_ms=elapsed_ms,
                summary=summary,
                cached=was_cached,
                bypassed=node.bypass,
                cells_table=cells_df,
                metrics=node_metrics,
                thumbnail_rgb=thumb_rgb,
                port_outputs=dict(port_disp_vals) if keep_data else {},
                aux_data=dict(aux_data),
            )

            if is_full_frame:
                for edge in in_edges.values():
                    src_id = edge.src_node
                    downstream_refs[src_id] -= 1
                    if downstream_refs[src_id] <= 0 and src_id != focus_id:
                        live_values.pop(src_id, None)
                        for pkey in [k for k in live_port_values if k[0] == src_id]:
                            live_port_values.pop(pkey, None)
                            live_port_kinds.pop(pkey, None)
                        if not keep_all_outputs and src_id in outputs:
                            if outputs[src_id].data is not None:
                                outputs[src_id].data = None
                            if outputs[src_id].port_outputs:
                                outputs[src_id].port_outputs.clear()

    live_values.clear()
    live_port_values.clear()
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

    from momia3.pipeline.plugins import stamp_external_plugins

    return stamp_external_plugins(
        {
            "name": workflow.name,
            "version": "1",
            "steps": steps,
            "layout": {
                "active_node": workflow.active_node,
                "nodes": layout_nodes,
            },
        }
    )


def load_workflow_json(payload: Mapping[str, Any] | str) -> DagWorkflow:
    """Parse ``momia3.pipeline``-compatible workflow JSON back into a ``DagWorkflow``."""
    data = json.loads(payload) if isinstance(payload, str) else dict(payload)
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Workflow JSON must contain a non-empty 'steps' list.")
    layout = data.get("layout") or data.get("ui_layout") or {}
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
