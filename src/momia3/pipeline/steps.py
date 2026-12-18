"""Pipeline step runners: store-level composite ops and raw-op adapters.

Two families of registry entries live here:

1. **Composite chain steps** (the canonical pipeline of the demo):
   ``preprocess.drift``, ``segment.threshold``, ``measure.cells``,
   ``outline.extract``, ``midline.extract`` and ``track.link``. Each runner
   adapts the pure functions of :mod:`momia3.ops` to the engine protocol
   ``run(inputs, params, ctx) -> outputs`` and implements the sharding of
   ARCHITECTURE.md §3.2 (frame-sharded ops map over ``(fov, frame)`` via
   :meth:`momia3.pipeline.registry.StepContext.map_shards`; fov-sharded ops
   map over FOVs). No ``momia3.ops`` internals are modified — this module
   is the only adapter glue.
2. **Raw-op registrations** under the systematic names
   ``"<module>.<function>"`` for every public function of the seven ops
   modules, so the registry is complete for CLI/GUI/MCP schema export.
   These runners operate on workspace artifacts (``.npy`` arrays, parquet
   tables, JSON), converting containers at the boundary.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
import pyarrow as pa
from pydantic import BaseModel, Field
from scipy import sparse
from skimage import measure as ski_measure

from momia3 import keys as _keys
from momia3 import schema as _schema
from momia3.ops import basic_correction as basic_ops
from momia3.ops import characterize as characterize_ops
from momia3.ops import fish as fish_ops
from momia3.ops import measure as measure_ops
from momia3.ops import midline as midline_ops
from momia3.ops import multichannel as multichannel_ops
from momia3.ops import outline as outline_ops
from momia3.ops import preprocess as preprocess_ops
from momia3.ops import segment as segment_ops
from momia3.ops import track as track_ops
from momia3.ops import track_global as track_global_ops
from momia3.pipeline.registry import StepContext, register
from momia3.storage.zarr_store import ExperimentStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# conversion helpers
# ---------------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy containers/scalars to JSON-safe values."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _outlines_to_json(outlines: Mapping[int, np.ndarray]) -> dict[str, Any]:
    """``label -> (N, 2)`` outlines to a JSON-safe dict."""
    return {
        str(label): {
            "x": np.asarray(ring, dtype=np.float64)[:, 0].tolist(),
            "y": np.asarray(ring, dtype=np.float64)[:, 1].tolist(),
        }
        for label, ring in outlines.items()
    }


def _outlines_from_json(data: Mapping[str, Any]) -> dict[int, np.ndarray]:
    """Inverse of :func:`_outlines_to_json`."""
    return {
        int(label): np.column_stack([ring["x"], ring["y"]]).astype(np.float64)
        for label, ring in data.items()
    }


def _midlines_to_json(results: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """:func:`momia3.ops.midline.extract_midlines` output to JSON-safe dict."""
    out: dict[str, Any] = {}
    for label, res in results.items():
        entry = {k: _jsonable(v) for k, v in res.items() if k != "midline"}
        entry["midline"] = [
            {"x": np.asarray(b, dtype=np.float64)[:, 0].tolist(),
             "y": np.asarray(b, dtype=np.float64)[:, 1].tolist()}
            for b in res["midline"]
        ]
        out[str(label)] = entry
    return out


def _midlines_from_json(data: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """Inverse of :func:`_midlines_to_json` (branches back to arrays)."""
    out: dict[int, dict[str, Any]] = {}
    for label, res in data.items():
        entry = dict(res)
        entry["midline"] = [
            np.column_stack([b["x"], b["y"]]).astype(np.float64)
            for b in res["midline"]
        ]
        out[int(label)] = entry
    return out


def _patch_grid_to_json(grid: segment_ops.PatchGrid) -> dict[str, Any]:
    """Serialize a :class:`momia3.ops.segment.PatchGrid`."""
    return {
        "image_shape": list(grid.image_shape),
        "patch_size": grid.patch_size,
        "overlap": grid.overlap,
        "stride": grid.stride,
        "padded_shape": list(grid.padded_shape),
        "coords": [list(c) for c in grid.coords],
        "window": grid.window.tolist(),
    }


def _patch_grid_from_json(data: Mapping[str, Any]) -> segment_ops.PatchGrid:
    """Inverse of :func:`_patch_grid_to_json`."""
    return segment_ops.PatchGrid(
        image_shape=(int(data["image_shape"][0]), int(data["image_shape"][1])),
        patch_size=int(data["patch_size"]),
        overlap=int(data["overlap"]),
        stride=int(data["stride"]),
        padded_shape=(int(data["padded_shape"][0]), int(data["padded_shape"][1])),
        coords=tuple((int(y), int(x)) for y, x in data["coords"]),
        window=np.asarray(data["window"], dtype=np.float32),
    )


def _overlap_to_json(matrix: sparse.spmatrix) -> dict[str, Any]:
    """COO serialization of a sparse overlap matrix."""
    coo = sparse.coo_matrix(matrix)
    return {
        "row": coo.row.tolist(),
        "col": coo.col.tolist(),
        "data": np.asarray(coo.data, dtype=np.int64).tolist(),
        "shape": list(coo.shape),
    }


def _overlap_from_json(data: Mapping[str, Any]) -> sparse.coo_matrix:
    """Inverse of :func:`_overlap_to_json`."""
    return sparse.coo_matrix(
        (
            np.asarray(data["data"], dtype=np.int64),
            (np.asarray(data["row"], dtype=np.int64), np.asarray(data["col"], dtype=np.int64)),
        ),
        shape=tuple(int(v) for v in data["shape"]),
    )


def _normalize_cells_frame_table(table: pa.Table) -> pa.Table:
    """Ensure the extra ``weighted_orientation`` column for concat.

    Empty-frame tables from :func:`momia3.ops.measure.labels_to_cells` lack
    the derived column; append a typed empty one so
    :func:`pyarrow.concat_tables` sees identical schemas.
    """
    if "weighted_orientation" not in table.column_names:
        table = table.append_column(
            "weighted_orientation", pa.array([], type=pa.float32())
        )
    return table


def _row_index_by_cell_key(table: pa.Table) -> dict[int, int]:
    """Map cell_key to row index in one pass (no pandas import)."""
    keys = np.asarray(table.column("cell_key").to_pylist(), dtype=np.int64)
    return {int(k): i for i, k in enumerate(keys)}


def _rows_for_keys(row_of_key: Mapping[int, int], keys: np.ndarray) -> np.ndarray:
    """Row indices of keys (-1 when a key is absent from the table)."""
    return np.fromiter(
        (row_of_key.get(int(k), -1) for k in keys),
        dtype=np.int64,
        count=len(keys),
    )


def _frame_pairs(table: pa.Table) -> list[tuple[int, int]]:
    """Sorted unique (fov_id, frame) pairs of the cells table."""
    fov = np.asarray(table.column("fov_id").to_pylist(), dtype=np.int64)
    frame = np.asarray(table.column("frame").to_pylist(), dtype=np.int64)
    pairs = np.unique(np.stack([fov, frame], axis=1), axis=0)
    return [(int(f), int(t)) for f, t in pairs]


# ---------------------------------------------------------------------------
# chain step: preprocess.drift (shard = fov)
# ---------------------------------------------------------------------------


def _drift_fov_shard(args: tuple[str, str, int, list[str], dict[str, Any]]) -> tuple[int, list[list[float]]]:
    """Drift-correct one FOV's channel stacks and write them to the output store."""
    src_path, dst_path, fov_id, channels, params_dict = args
    src = ExperimentStore.open(src_path, mode="r")
    dst = ExperimentStore.open(dst_path, mode="a")
    stacks = {ch: np.asarray(src.images(fov_id, ch)[:]) for ch in channels}
    corrected, shifts = preprocess_ops.drift_correct(
        stacks, preprocess_ops.DriftParams(**params_dict)
    )
    for channel in channels:
        dst.write_images(fov_id, channel, corrected[channel])
    return fov_id, np.asarray(shifts, dtype=np.float64).tolist()


@register(
    "preprocess.drift",
    params_model=preprocess_ops.DriftParams,
    inputs={"experiment": "store"},
    outputs={"experiment": "store", "shifts": "json"},
    shard="fov",
    description=(
        "Phase-correlation drift correction of every channel of an experiment "
        "store (shifts estimated once on the reference channel per frame pair, "
        "applied to all channels); writes a corrected store plus the per-FOV "
        "cumulative shift series."
    ),
    func=preprocess_ops.drift_correct,
)
def run_drift(
    inputs: dict[str, Any], params: preprocess_ops.DriftParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``preprocess.drift`` (see registry description)."""
    src_path = Path(inputs["experiment"])
    dst_path = ctx.output_path("experiment")
    src = ExperimentStore.open(src_path, mode="r")
    dst = ExperimentStore.create(
        dst_path,
        pixel_microns=src.pixel_microns,
        channels=list(src.channels),
        time_interval_s=src.time_interval_s,
        provenance={"op": "preprocess.drift"},
    )
    del dst  # workers open their own handles
    items = [
        (str(src_path), str(dst_path), fov_id, list(src.channels), params.model_dump(mode="json"))
        for fov_id in src.fov_ids
    ]
    results = ctx.map_shards(_drift_fov_shard, items)
    shifts = {str(fov_id): series for fov_id, series in results}
    return {"experiment": dst_path, "shifts": shifts}


# ---------------------------------------------------------------------------
# chain step: segment.threshold (shard = frame)
# ---------------------------------------------------------------------------


class ThresholdRunParams(segment_ops.ThresholdParams):
    """``segment.threshold`` step parameters (threshold params + channel)."""

    channel: str | None = Field(
        None, description="Channel to segment; None uses the first store channel"
    )


def _normalized_frame(image: np.ndarray) -> np.ndarray:
    """Scale an integer frame to float32 ``[0, 1]`` (momia2 convention).

    The threshold operators (Sauvola in particular) assume normalized
    images; float frames are passed through unchanged.
    """
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.integer):
        return image.astype(np.float32) / np.float32(np.iinfo(image.dtype).max)
    return image.astype(np.float32, copy=False)


def _threshold_frame_shard(args: tuple[str, int, int, str, dict[str, Any]]) -> int:
    """Binarize one frame and write its instance labels into the store."""
    store_path, fov_id, t, channel, params_dict = args
    store = ExperimentStore.open(store_path, mode="a")
    image = _normalized_frame(store.get_frame(fov_id, channel, t))
    mask = segment_ops.threshold_segment(image, segment_ops.ThresholdParams(**params_dict))
    labels = ski_measure.label(mask).astype(np.uint32)
    store.set_labels_frame(fov_id, t, labels)
    return int(labels.max())


@register(
    "segment.threshold",
    params_model=ThresholdRunParams,
    inputs={"experiment": "store"},
    outputs={"experiment": "store"},
    shard="frame",
    description=(
        "Traditional threshold segmentation of every (fov, frame) shard of an "
        "experiment store; instance labels are written into the store's labels "
        "arrays in place."
    ),
    verify=("fov_*/labels",),
    func=segment_ops.threshold_segment,
)
def run_threshold(
    inputs: dict[str, Any], params: ThresholdRunParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``segment.threshold`` (see registry description)."""
    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="a")
    channel = params.channel or store.channels[0]
    seg_params = segment_ops.ThresholdParams(
        **{k: v for k, v in params.model_dump(mode="json").items() if k != "channel"}
    )
    items: list[tuple[str, int, int, str, dict[str, Any]]] = []
    for fov_id in store.fov_ids:
        shape = store.shape(fov_id, channel)
        # Pre-create the labels stack in the parent so parallel workers only
        # ever overwrite their own t-slice (never race on array creation).
        store.write_labels(fov_id, np.zeros(shape, dtype=np.uint32))
        items += [
            (str(store_path), fov_id, t, channel, seg_params.model_dump(mode="json"))
            for t in range(shape[0])
        ]
    counts = ctx.map_shards(_threshold_frame_shard, items)
    logger.info(
        "segment.threshold: %d shard(s), max %d instance(s)/frame",
        len(counts),
        max(counts, default=0),
    )
    return {"experiment": store_path}


# ---------------------------------------------------------------------------
# chain step: segment.declump_store (shard = frame)
# ---------------------------------------------------------------------------


def _declump_frame_shard(args: tuple[str, int, int, dict[str, Any]]) -> int:
    """Split merged blobs of one frame's labels and write back in place."""
    store_path, fov_id, t, params_dict = args
    store = ExperimentStore.open(store_path, mode="a")
    labels = store.get_labels_frame(fov_id, t)
    if labels.max() == 0:
        return 0
    new_labels = segment_ops.declump(
        labels > 0, params=segment_ops.DeclumpParams(**params_dict)
    )
    store.set_labels_frame(fov_id, t, new_labels.astype(np.uint32))
    return int(new_labels.max())


@register(
    "segment.declump_store",
    params_model=segment_ops.DeclumpParams,
    inputs={"experiment": "store"},
    outputs={"experiment": "store"},
    shard="frame",
    description=(
        "Split merged foreground blobs of every (fov, frame) shard of an "
        "experiment store (EDT + peak_local_max seeds + marker watershed); "
        "labels are rewritten in place."
    ),
    verify=("fov_*/labels",),
    func=segment_ops.declump,
)
def run_declump_store(
    inputs: dict[str, Any], params: segment_ops.DeclumpParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``segment.declump_store`` (see registry description)."""
    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="r")
    items: list[tuple[str, int, int, dict[str, Any]]] = []
    for fov_id in store.fov_ids:
        n_t = int(store.labels(fov_id).shape[0])
        items += [
            (str(store_path), fov_id, t, params.model_dump(mode="json"))
            for t in range(n_t)
        ]
    counts = ctx.map_shards(_declump_frame_shard, items)
    logger.info(
        "segment.declump_store: %d shard(s), max %d instance(s)/frame",
        len(counts),
        max(counts, default=0),
    )
    return {"experiment": store_path}


# ---------------------------------------------------------------------------
# chain step: measure.cells (shard = frame)
# ---------------------------------------------------------------------------


class CellsRunParams(BaseModel):
    """``measure.cells`` step parameters."""

    pixel_microns: float | None = Field(
        None, gt=0, description="Physical pixel size; None reads the store attrs"
    )
    channel: str | None = Field(
        None, description="Intensity channel; None uses the first store channel"
    )
    include_intensity: bool = Field(
        True, description="Add the per-channel intensity cluster columns"
    )


def _cells_frame_shard(
    args: tuple[str, int, int, str, bool, float],
) -> pa.Table:
    """Measure one frame's labels into a cells table (one row per instance)."""
    store_path, fov_id, t, channel, include_intensity, pixel_microns = args
    store = ExperimentStore.open(store_path, mode="r")
    labels = store.get_labels_frame(fov_id, t)
    intensity = None
    if include_intensity:
        intensity = {channel: store.get_frame(fov_id, channel, t)}
    return measure_ops.labels_to_cells(
        labels, fov_id, t, intensity=intensity, pixel_microns=pixel_microns
    )


@register(
    "measure.cells",
    params_model=CellsRunParams,
    inputs={"experiment": "store"},
    outputs={"cells": "table:cells"},
    shard="frame",
    description=(
        "Regionprops + intensity measurement of every (fov, frame) shard into "
        "one canonical cells table (geometry columns left null for the "
        "outline/midline steps)."
    ),
    func=measure_ops.labels_to_cells,
)
def run_cells(
    inputs: dict[str, Any], params: CellsRunParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``measure.cells`` (see registry description)."""
    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="r")
    channel = params.channel or (store.channels[0] if store.channels else "")
    if params.include_intensity and not channel:
        raise ValueError("measure.cells: include_intensity=True requires a store channel")
    pixel_microns = params.pixel_microns or store.pixel_microns
    items = [
        (str(store_path), fov_id, t, channel, params.include_intensity, pixel_microns)
        for fov_id in store.fov_ids
        for t in range(store.n_frames(fov_id))
    ]
    tables = [
        _normalize_cells_frame_table(t) for t in ctx.map_shards(_cells_frame_shard, items)
    ]
    channels = (channel,) if params.include_intensity else ()
    if tables:
        table = pa.concat_tables(tables, promote_options="none")
    else:
        table = _schema.empty_cells_table(channels)
    return {"cells": table}


# ---------------------------------------------------------------------------
# chain step: outline.extract (shard = frame)
# ---------------------------------------------------------------------------


class OutlineParams(BaseModel):
    """Sub-pixel outline extraction parameters (outline.extract step and the
    raw outline.extract_outlines op).

    Defaults mirror momia3.ops.outline._DEFAULT_PARAMS: pixel-equidistant
    sampling plus one round of edge+intensity subpixel refinement.
    """

    sigma: float = Field(1.0, ge=0, description="Mask Gaussian smoothing sigma (px)")
    level: float = Field(0.5, gt=0, lt=1, description="Marching-squares level")
    simplify: bool = Field(False, description="RDP polygon simplification")
    tolerance: float = Field(0.75, ge=0, description="RDP tolerance (px)")
    smooth: float = Field(1.0, ge=0, description="Closed B-spline smoothing factor")
    n_points: int | None = Field(
        None,
        ge=4,
        description="Uniform resample count; None = perimeter / downsample_factor "
        "(pixel-equidistant, the optimized default)",
    )
    downsample_factor: float = Field(
        2.0, gt=0, description="Target pixel spacing of the resampled outline (px/point)"
    )
    smooth_scale: float = Field(
        0.03, ge=0, description="B-spline stiffness as a fraction of the point count"
    )
    active_contour: bool = Field(
        False, description="Refine with an intensity-edge snake (needs channel)"
    )
    alpha: float = Field(0.015, ge=0, description="Snake length energy weight")
    beta: float = Field(10.0, ge=0, description="Snake smoothness energy weight")
    gamma: float = Field(0.001, gt=0, description="Snake explicit time step")
    pad: int = Field(2, ge=0, description="Bounding-box padding (px)")
    constriction_iters: int = Field(
        0, ge=0, description="Deprecated mask-target constriction rounds (0 = off)"
    )
    constriction_strength: float = Field(0.6, ge=0, le=1)
    constriction_smooth_scale: float = Field(0.01, ge=0)
    constriction_image_iters: int = Field(
        0, ge=0, description="Intensity-guided constriction rounds (0 = off)"
    )
    constriction_image_max_shift: float = Field(3.0, gt=0, description="Inward cap (px/round)")
    constriction_image_strength: float = Field(0.8, ge=0, le=1)
    constriction_image_threshold_frac: float = Field(0.55, gt=0, lt=1)
    refine_outline_iters: int = Field(
        1, ge=0, description="Combined edge+intensity refinement rounds (0 = off)"
    )
    refine_outline_mode: Literal["edge", "intensity", "edge+intensity"] = Field(
        "edge+intensity", description="Which refinement kernels each round applies"
    )
    refine_edge_step: float = Field(0.5, gt=0, description="Normal sampling step (px)")
    refine_edge_cutoff: float = Field(0.2, ge=0, description="Weak-edge cutoff")
    refine_edge_max_shift: float = Field(1.5, gt=0, description="Move cap (px/round)")
    refine_edge_max_round_shift: float = Field(
        1.5, gt=0, description="Revert points moving farther than this per round (px)"
    )
    refine_edge_pre_expand: float = Field(
        0.3, ge=0, description="Outward pre-expansion before the first round (px)"
    )
    advanced_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Escape hatch: raw momia3.ops.outline parameter overrides "
        "(keys not listed above, e.g. future tuning knobs)",
    )


class OutlineRunParams(OutlineParams):
    """outline.extract step parameters (adds the intensity channel)."""

    channel: str | None = Field(
        None,
        description="Intensity channel for edge/intensity refinement; "
        "None uses the first store channel",
    )


def _merged_params(params: BaseModel, exclude: tuple[str, ...] = ()) -> dict[str, Any]:
    """Validated params dict for an ops function, with advanced_params merged.

    Keys in exclude are dropped (e.g. the store channel or pixel_microns,
    which are passed separately); advanced_params entries override the typed
    fields, giving access to the full ops tuning surface without duplicating
    every knob in the pydantic schema.
    """
    data = params.model_dump(mode="json")
    advanced = dict(data.pop("advanced_params", {}) or {})
    for key in exclude:
        data.pop(key, None)
    data.update(advanced)
    return data


def _outline_frame_shard(
    args: tuple[str, int, int, str | None, dict[str, Any]],
) -> tuple[int, int, dict[int, np.ndarray]]:
    """Extract sub-pixel outlines of one frame's instances."""
    store_path, fov_id, t, channel, params_dict = args
    store = ExperimentStore.open(store_path, mode="r")
    labels = store.get_labels_frame(fov_id, t)
    intensity = None
    if channel is not None and params_dict.get("active_contour"):
        intensity = store.get_frame(fov_id, channel, t)
    return fov_id, t, outline_ops.extract_outlines(labels, intensity, params_dict)


@register(
    "outline.extract",
    params_model=OutlineRunParams,
    inputs={"experiment": "store", "cells": "table:cells"},
    outputs={"cells": "table:cells"},
    shard="frame",
    description=(
        "Sub-pixel outline extraction of every (fov, frame) shard; outlines "
        "and curvature scalars are filled into the cells table (keyed by "
        "cell_key)."
    ),
    func=outline_ops.extract_outlines,
)
def run_outline_extract(
    inputs: dict[str, Any], params: OutlineRunParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``outline.extract`` (see registry description)."""
    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="r")
    params_dict = _merged_params(params, exclude=("channel",))
    items = [
        (str(store_path), fov_id, t, params.channel, params_dict)
        for fov_id in store.fov_ids
        for t in range(store.n_frames(fov_id))
    ]
    by_cell_key: dict[int, np.ndarray] = {}
    for fov_id, t, outlines in ctx.map_shards(_outline_frame_shard, items):
        for label, ring in outlines.items():
            by_cell_key[_keys.encode_key(fov_id, t, label)] = ring
    table = outline_ops.fill_cells_geometry(inputs["cells"], by_cell_key)
    logger.info("outline.extract: %d outline(s) filled", len(by_cell_key))
    return {"cells": table}


# ---------------------------------------------------------------------------
# chain step: midline.extract (shard = frame)
# ---------------------------------------------------------------------------


class MidlineParams(BaseModel):
    """Midline extraction parameters (midline.extract step and the raw
    midline.extract_midlines op).

    The optimized route is midline_method="equidistant" (outline-SDF or
    mask-skeleton contour-cut midline with guard + degenerate gate); the
    default stays "spline" for backwards compatibility. Every key of
    momia3.ops.midline._DEFAULT_PARAMS can be overridden through
    advanced_params.
    """

    method: Literal["zhang", "lee"] = Field("zhang", description="Skeletonization")
    min_branch_length_um: float = Field(
        0.2, ge=0, description="Spur pruning threshold (um)"
    )
    n_points: int = Field(32, ge=2, description="Resampled main-branch size")
    smooth: float = Field(1.0, ge=0, description="Open B-spline smoothing factor")
    refine_iterations: int = Field(
        10, ge=0, description="Legacy perpendicular refinement iterations (unused)"
    )
    refine_tolerance: float = Field(
        0.1, gt=0, description="Legacy refinement convergence tolerance (px, unused)"
    )
    refine_anchor: int = Field(
        3, ge=0, description="Legacy end samples kept fixed (unused)"
    )
    refine_max_step: float = Field(
        1.5, gt=0, description="Legacy per-iteration move cap (px, unused)"
    )
    pole_fit_points: int = Field(5, ge=2, description="End-tangent fit window")
    knn: int = Field(24, ge=1, description="Outline segment candidates per query")
    pad: int = Field(2, ge=0, description="Bounding-box padding (px)")
    pixel_microns: float | None = Field(
        None, gt=0, description="Physical pixel size; None reads the store attrs"
    )
    midline_method: Literal["spline", "energy", "equidistant"] = Field(
        "spline",
        description="Algorithm route: legacy spline, experimental energy, or the "
        "optimized equidistant contour-cut method",
    )
    n_points_auto: bool = Field(
        False, description="Spline route: n = arc_length / n_points_target_spacing_px"
    )
    n_points_target_spacing_px: float = Field(2.0, gt=0)
    pole_endpoint: Literal["extended", "initial"] = Field(
        "extended", description="Pole handling: legacy extended or outline pole pair"
    )
    degenerate_ar: float = Field(1.4, gt=0, description="Aspect-ratio gate for near-round cells")
    degenerate_refine: bool = Field(
        True, description="One chord-midpoint equidistant pass on the degenerate axis"
    )
    degenerate_refine_iters: int = Field(1, ge=0)
    degenerate_refine_points: int = Field(12, ge=6)
    degenerate_refine_anchor: int = Field(2, ge=0)
    degenerate_refine_damp: float = Field(0.6, ge=0, le=1)
    degenerate_refine_smooth: float = Field(0.03, ge=0)
    degenerate_solidity_min: float = Field(0.85, gt=0, le=1)
    degenerate_simple_solidity: float = Field(0.88, gt=0, le=1)
    degenerate_simple_ellipse_dev: float = Field(0.12, ge=0)
    degenerate_simple_sagitta: float = Field(0.08, ge=0)
    equidistant_guard: bool = Field(
        True, description="Guarded equidistant: reject candidates that leave the chord/outline"
    )
    equidistant_skeleton_from_outline: bool = Field(
        True, description="Build the SDF skeleton from the smooth outline geometry"
    )
    equidistant_sdf_max_dim: int = Field(
        400, ge=8, description="Use the mask-skeleton route above this bbox size (px)"
    )
    equidistant_sdf_max_pixels: float = Field(
        4_000_000.0, gt=0, description="Supersampled SDF grid budget"
    )
    equidistant_n_points_auto: bool = Field(
        True, description="n = arc_length / equidistant_n_points_spacing_px"
    )
    equidistant_n_points_spacing_px: float = Field(2.0, gt=0)
    equidistant_inside_clamp: bool = Field(
        True, description="Clamp interior samples inside the mask on long bends"
    )
    equidistant_branch_min_px: float = Field(3.0, ge=0)
    equidistant_branch_min_um: float = Field(0.2, ge=0)
    equidistant_fill_holes: bool = Field(True)
    equidistant_opening_radius: float = Field(1.0, ge=0)
    equidistant_outline_from_clean_mask: bool = Field(True)
    equidistant_main_smooth_factor: float = Field(0.02, ge=0)
    equidistant_main_smooth_max: float = Field(60.0, ge=0)
    equidistant_guard_chord_solidity: float = Field(0.85, gt=0, le=1)
    equidistant_guard_chord_dev_frac: float = Field(0.30, gt=0)
    equidistant_guard_chord_dev_px: float = Field(1.5, gt=0)
    advanced_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Escape hatch: raw momia3.ops.midline parameter overrides for "
        "keys not listed above (e.g. equidistant axis sampling, Taubin smoothing)",
    )


def _midline_frame_shard(
    args: tuple[str, int, int, dict[str, Any], dict[str, Any], float],
) -> tuple[int, int, dict[int, dict[str, Any]]]:
    """Extract midlines/poles/width profiles of one frame's instances."""
    store_path, fov_id, t, outlines_json, params_dict, pixel_microns = args
    store = ExperimentStore.open(store_path, mode="r")
    labels = store.get_labels_frame(fov_id, t)
    outlines = _outlines_from_json(outlines_json)
    results = midline_ops.extract_midlines(
        labels, outlines or None, params_dict, pixel_microns=pixel_microns
    )
    return fov_id, t, results


@register(
    "midline.extract",
    params_model=MidlineParams,
    inputs={"experiment": "store", "cells": "table:cells"},
    outputs={"cells": "table:cells"},
    shard="frame",
    description=(
        "Midline/pole/width-profile extraction of every (fov, frame) shard, "
        "reusing the outlines already stored in the cells table (no recomputation); "
        "midline geometry and scalars are filled into the cells table."
    ),
    func=midline_ops.extract_midlines,
)
def run_midline_extract(
    inputs: dict[str, Any], params: MidlineParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``midline.extract`` (see registry description)."""
    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="r")
    pixel_microns = params.pixel_microns or store.pixel_microns
    params_dict = _merged_params(params, exclude=("pixel_microns",))
    cells = inputs["cells"]
    if not isinstance(cells, pa.Table):
        cells = cells.to_arrow()
    # Outlines already live in the cells table (outline.extract); group them
    # per (fov, frame) so the midline op never recomputes them (§3.2).
    outlines_by_frame: dict[tuple[int, int], dict[str, Any]] = {}
    for row in cells.select(["fov_id", "frame", "label", "outline"]).to_pylist():
        ring = row["outline"]
        if ring is None:
            continue
        outlines_by_frame.setdefault((int(row["fov_id"]), int(row["frame"])), {})[
            str(int(row["label"]))
        ] = ring
    items = [
        (
            str(store_path),
            fov_id,
            t,
            outlines_by_frame.get((fov_id, t), {}),
            params_dict,
            pixel_microns,
        )
        for fov_id in store.fov_ids
        for t in range(store.n_frames(fov_id))
    ]
    by_cell_key: dict[int, dict[str, Any]] = {}
    for fov_id, t, results in ctx.map_shards(_midline_frame_shard, items):
        for label, res in results.items():
            by_cell_key[_keys.encode_key(fov_id, t, label)] = res
    table = midline_ops.fill_cells_midline(cells, by_cell_key)
    logger.info("midline.extract: %d midline(s) filled", len(by_cell_key))
    return {"cells": table}


# ---------------------------------------------------------------------------
# chain step: track.link (shard = fov)
# ---------------------------------------------------------------------------


@register(
    "track.link",
    params_model=track_ops.TrackParams,
    inputs={"experiment": "store", "cells": "table:cells"},
    outputs={"edges": "table:edges", "tracks": "table:tracks"},
    shard="fov",
    description=(
        "LAP linking + gap closing of the labels stacks of an experiment "
        "store into canonical edges and tracks tables (per-FOV linking, "
        "Kalman-gated)."
    ),
    func=track_ops.link_timelapse,
)
def run_track_link(
    inputs: dict[str, Any], params: track_ops.TrackParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``track.link`` (see registry description)."""
    del ctx  # linking is serial in time per FOV; the op maps FOVs internally
    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="r")
    stacks = {fov_id: np.asarray(store.labels(fov_id)[:]) for fov_id in store.fov_ids}
    edges, tracks = track_ops.link_timelapse(stacks, inputs["cells"], params)
    return {"edges": edges, "tracks": tracks}


# ---------------------------------------------------------------------------
# chain step: track.colonies (independent colony tracking, shard = fov)
# ---------------------------------------------------------------------------


@register(
    "track.colonies",
    params_model=track_global_ops.ColonyTrackParams,
    inputs={"experiment": "store"},
    outputs={"colonies": "table:colonies", "colony_edges": "table:colony_edges"},
    shard="fov",
    description=(
        "Standalone microcolony/cluster tracking directly from binary or instance "
        "segmentation masks via global HiGHS MILP (supports continue, merge, split, "
        "gap-closing, and per-colony radial expansion estimation)."
    ),
    func=track_global_ops.track_colonies,
)
def run_track_colonies(
    inputs: dict[str, Any], params: track_global_ops.ColonyTrackParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``track.colonies`` (see registry description)."""
    del ctx
    import polars as pl

    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="r")
    col_tables: list[pa.Table] = []
    edge_tables: list[pa.Table] = []
    for fov_id in store.fov_ids:
        stack = np.asarray(store.labels(fov_id)[:])
        res = track_global_ops.track_colonies(stack, params, fov_id=fov_id)
        if res.colonies.height > 0:
            col_tables.append(res.colonies.to_arrow())
        if res.colony_edges.height > 0:
            edge_tables.append(res.colony_edges.to_arrow())
    colonies = (
        pa.concat_tables(col_tables, promote_options="none")
        if col_tables
        else _schema.empty_colonies_table()
    )
    colony_edges = (
        pa.concat_tables(edge_tables, promote_options="none")
        if edge_tables
        else _schema.empty_colony_edges_table()
    )
    del pl
    return {"colonies": colonies, "colony_edges": colony_edges}


# ---------------------------------------------------------------------------
# chain step: track.cells_global (global MILP cell tracking, optional colony prior)
# ---------------------------------------------------------------------------


@register(
    "track.cells_global",
    params_model=track_global_ops.GlobalCellTrackParams,
    inputs={
        "experiment": "store",
        "cells": "table:cells?",
        "colonies": "table:colonies?",
        "colony_edges": "table:colony_edges?",
    },
    outputs={
        "edges": "table:edges",
        "tracks": "table:tracks",
        "cells": "table:cells",
    },
    shard="fov",
    description=(
        "Global HiGHS MILP single-cell tracking with 1-step k-NN neighborhood "
        "topology consistency and V-snapping-tolerant division scoring. Runs "
        "independently or optionally coupled with colony motion priors "
        "(colonies + colony_edges), and reconciles lineage columns onto cells."
    ),
    func=track_global_ops.track_cells_global,
)
def run_track_cells_global(
    inputs: dict[str, Any], params: track_global_ops.GlobalCellTrackParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``track.cells_global`` (see registry description)."""
    del ctx
    import polars as pl

    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="r")
    cells_in = inputs.get("cells")
    cells_pl = (
        pl.from_arrow(cells_in.combine_chunks())
        if isinstance(cells_in, pa.Table)
        else (cells_in if isinstance(cells_in, pl.DataFrame) else None)
    )
    col_in = inputs.get("colonies")
    cedge_in = inputs.get("colony_edges")
    col_pl = (
        pl.from_arrow(col_in)
        if isinstance(col_in, pa.Table)
        else (col_in if isinstance(col_in, pl.DataFrame) else None)
    )
    cedge_pl = (
        pl.from_arrow(cedge_in)
        if isinstance(cedge_in, pa.Table)
        else (cedge_in if isinstance(cedge_in, pl.DataFrame) else None)
    )

    edge_tables: list[pa.Table] = []
    track_tables: list[pa.Table] = []
    cell_frames: list[pl.DataFrame] = []
    for fov_id in store.fov_ids:
        stack = np.asarray(store.labels(fov_id)[:])
        sub_cells = (
            cells_pl.filter(pl.col("fov_id") == int(fov_id)).rechunk()
            if (cells_pl is not None and cells_pl.height > 0)
            else None
        )
        prior = None
        if col_pl is not None and col_pl.height > 0:
            sub_col = col_pl.filter(pl.col("fov_id") == int(fov_id))
            if sub_col.height > 0:
                sub_cedge = (
                    cedge_pl
                    if cedge_pl is not None
                    else pl.from_arrow(_schema.empty_colony_edges_table())
                )
                cmasks = track_global_ops.extract_colony_masks(stack)
                prior = track_global_ops.ColonyTrackResult(
                    colonies=sub_col,
                    colony_edges=sub_cedge,
                    colony_masks=cmasks,
                )
        res = track_global_ops.track_cells_global(
            stack,
            sub_cells,
            params,
            fov_id=fov_id,
            colony_prior=prior,
        )
        if res.edges.height > 0:
            edge_tables.append(res.edges.to_arrow())
        if res.tracks.height > 0:
            track_tables.append(res.tracks.to_arrow())
        if res.cells.height > 0:
            cell_frames.append(res.cells)

    edges = (
        pa.concat_tables(edge_tables, promote_options="none")
        if edge_tables
        else _schema.empty_edges_table()
    )
    tracks = (
        pa.concat_tables(track_tables, promote_options="none")
        if track_tables
        else _schema.empty_tracks_table()
    )
    cells_out = (
        _schema.validate_cells(
            track_global_ops._safe_to_arrow(pl.concat(cell_frames))  # noqa: SLF001
        )
        if cell_frames
        else _schema.empty_cells_table()
    )
    return {"edges": edges, "tracks": tracks, "cells": cells_out}


# ---------------------------------------------------------------------------
# chain step: track.reconcile (backfill lineage columns onto cells)
# ---------------------------------------------------------------------------


class ReconcileParams(BaseModel):
    """``track.reconcile`` step parameters (no tuning knobs required)."""


@register(
    "track.reconcile",
    params_model=ReconcileParams,
    inputs={
        "cells": "table:cells",
        "edges": "table:edges",
        "tracks": "table:tracks",
    },
    outputs={"cells": "table:cells"},
    shard=None,
    description=(
        "Backfill canonical track_id, parent_track, generation, cell_age, "
        "birth_frame, division_frame, and clonal_root_id onto a cells table."
    ),
    func=track_global_ops.reconcile_cells_tracking,
)
def run_track_reconcile(
    inputs: dict[str, Any], params: ReconcileParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``track.reconcile`` (see registry description)."""
    del params, ctx
    reconciled = track_global_ops.reconcile_cells_tracking(
        inputs["cells"], inputs["edges"], inputs["tracks"]
    )
    return {"cells": reconciled.to_arrow()}


# ---------------------------------------------------------------------------
# P0: Project-native pipeline steps (project.open, project.segment_threshold,
#     project.persist_tables)
# ---------------------------------------------------------------------------


class ProjectOpenParams(BaseModel):
    """``project.open`` step parameters."""

    path: str | None = Field(
        None,
        description="Optional path to a .momia3 Project directory; None uses pipeline/run project.",
    )


@register(
    "project.open",
    params_model=ProjectOpenParams,
    inputs={},
    outputs={"experiment": "store"},
    shard=None,
    description=(
        "Open a momia3.Project and expose its derived.zarr ExperimentStore to "
        "downstream measure/outline/midline/track steps without copying raw images."
    ),
    func=None,
)
def run_project_open(
    inputs: dict[str, Any], params: ProjectOpenParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``project.open``."""
    del inputs
    from momia3.project import Project

    if params.path:
        proj = Project.open(params.path)
    else:
        proj = ctx.open_project()
    # Ensure derived.zarr exists
    _ = proj.store
    return {"experiment": proj.derived_zarr_path}


class CalibrateBasicParams(basic_ops.BasicPyParams):
    """``calibrate.basic`` step parameters."""

    channels: list[str | int] | None = Field(
        None,
        description=(
            "Channel names or 0-based indices to fit with BaSiC; None fits all channels. "
            "Uncalibrated channels in the saved (C, H, W) tensor are automatically filled with 1.0."
        ),
    )
    n_channels: int | None = Field(
        None,
        ge=1,
        description="Explicit total channel count C for the saved (C, H, W) tensor; None uses Project channel count.",
    )
    batch_by: str | None = Field(
        "batch_id",
        description="Metadata column in Project.fovs used to group FOVs into batches (default 'batch_id').",
    )
    batch_id: str | None = Field(
        None,
        description="Explicit calibration batch key (overrides batch_by grouping when set).",
    )
    fov_ids: list[int] | None = Field(
        None,
        description="Optional explicit FOV IDs to restrict candidate pool before batch sampling.",
    )
    max_fovs: int = Field(
        24, ge=1, description="Maximum number of FOV/frame samples drawn per batch."
    )
    sample_fraction: float | None = Field(
        None,
        gt=0.0,
        le=1.0,
        description="Optional fraction of each batch's FOVs to sample (capped by max_fovs, min 2).",
    )
    sample_strategy: Literal["random", "uniform", "first"] = Field(
        "random",
        description="Within-batch sampling order ('random' seeded, 'uniform' strided, or 'first').",
    )
    frame: int = Field(
        0,
        ge=0,
        description="Time frame sampled per FOV (for 1-FOV timelapse batches, frames are sampled across t).",
    )
    seed: int = Field(42, description="Deterministic RNG seed for within-batch sampling.")
    overwrite: bool = Field(
        True,
        description="Overwrite existing BaSiC calibration for the same batch key (False skips existing keys).",
    )
    project_path: str | None = Field(
        None,
        description="Optional path to a .momia3 Project directory; None uses pipeline/run project.",
    )


def _select_sample_positions(
    n_items: int,
    *,
    max_fovs: int,
    sample_fraction: float | None,
    sample_strategy: str,
    rng: np.random.Generator,
) -> list[int]:
    """Choose sorted deterministic sample indices within a batch."""
    target = n_items if sample_fraction is None else max(2, int(round(n_items * float(sample_fraction))))
    k = min(n_items, max(2, int(max_fovs)), target)
    if k >= n_items:
        return list(range(n_items))
    if sample_strategy == "first":
        return list(range(k))
    if sample_strategy == "uniform":
        return sorted({int(i) for i in np.linspace(0, n_items - 1, k, dtype=int)})
    return sorted(int(i) for i in rng.choice(n_items, size=k, replace=False))


def _resolve_basic_channel_plan(
    proj: Any,
    first_fov_id: int,
    params: CalibrateBasicParams,
) -> tuple[list[str], list[int]]:
    """Resolve full channel list ``(len == C)`` and indices entering BaSiC."""
    proj_channels = list(proj.channels)
    if not proj_channels:
        raw_loaded = proj.open_raw_fov(first_fov_id)
        proj_channels = [str(ch.name) for ch in raw_loaded.channels]

    total_c = max(int(params.n_channels or 0), len(proj_channels))
    if total_c < 1:
        raise ValueError(
            "calibrate.basic could not infer channel count; set params.n_channels or params.channels."
        )
    full_channels = list(proj_channels) + [
        f"ch{i}" for i in range(len(proj_channels), total_c)
    ]

    if params.channels is None:
        return full_channels, list(range(total_c))

    fit_indices: list[int] = []
    for item in params.channels:
        if isinstance(item, int) or (isinstance(item, str) and item.isdigit() and item not in full_channels):
            idx = int(item)
            if not 0 <= idx < total_c:
                raise IndexError(
                    f"Channel index {idx} out of range for C={total_c} ({full_channels})"
                )
        else:
            name = str(item)
            if name not in full_channels:
                raise KeyError(
                    f"Unknown channel {name!r} in project; available: {full_channels}"
                )
            idx = full_channels.index(name)
        if idx not in fit_indices:
            fit_indices.append(idx)

    if not fit_indices:
        raise ValueError("calibrate.basic params.channels resolved to an empty channel list.")
    return full_channels, fit_indices


def _sample_basic_batch_stack(
    proj: Any,
    batch_key: str,
    batch_fovs: list[tuple[int, int]],
    channel: str | int,
    *,
    max_fovs: int,
    sample_fraction: float | None,
    sample_strategy: str,
    frame: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[int], list[list[int]]]:
    """Sample a ``(N, H, W)`` float32 calibration stack for one batch & channel."""
    samples: list[np.ndarray] = []
    used_fovs: list[int] = []
    used_pairs: list[list[int]] = []

    if len(batch_fovs) >= 2:
        picks = _select_sample_positions(
            len(batch_fovs),
            max_fovs=max_fovs,
            sample_fraction=sample_fraction,
            sample_strategy=sample_strategy,
            rng=rng,
        )
        for pos in picks:
            fid, n_t = batch_fovs[pos]
            t_idx = min(int(frame), max(0, int(n_t) - 1))
            img = np.asarray(proj.get_raw_frame(fid, channel, t=t_idx), dtype=np.float32)
            samples.append(img)
            used_fovs.append(int(fid))
            used_pairs.append([int(fid), int(t_idx)])
    elif len(batch_fovs) == 1:
        fid, n_t = batch_fovs[0]
        if n_t < 2:
            raise ValueError(
                f"calibrate.basic batch {batch_key!r} requires >= 2 FOVs or >= 2 frames "
                f"for channel {channel!r} (got 1 frame)."
            )
        t_indices = _select_sample_positions(
            n_t,
            max_fovs=max_fovs,
            sample_fraction=sample_fraction,
            sample_strategy="uniform" if sample_strategy == "random" else sample_strategy,
            rng=rng,
        )
        used_fovs.append(int(fid))
        for t_idx in t_indices:
            img = np.asarray(proj.get_raw_frame(fid, channel, t=t_idx), dtype=np.float32)
            samples.append(img)
            used_pairs.append([int(fid), int(t_idx)])
    else:
        raise ValueError(f"calibrate.basic batch {batch_key!r} has no FOVs to sample.")

    ref_shape = samples[0].shape
    for arr, pair in zip(samples, used_pairs):
        if arr.shape != ref_shape:
            raise ValueError(
                f"calibrate.basic batch {batch_key!r} channel {channel!r} shape mismatch: "
                f"fov/frame {pair} has shape {arr.shape}, expected {ref_shape}."
            )
    return np.stack(samples, axis=0).astype(np.float32, copy=False), used_fovs, used_pairs


@register(
    "calibrate.basic",
    params_model=CalibrateBasicParams,
    inputs={"experiment": "store?"},
    outputs={"experiment": "store", "summary": "json"},
    shard=None,
    description=(
        "Fit BaSiCpy_torch flatfield/darkfield models per batch from sampled FOVs and "
        "save a full (C, H, W) tensor under calibrations/basic/ (uncalibrated channels = 1.0)."
    ),
    func=None,
    provenance={
        "algorithm": "BaSiC batch flatfield and darkfield calibration",
        "sources": "Peng et al., Nature Communications 8, 14836 (2017); BaSiCPy https://github.com/peng-lab/BaSiCPy",
        "retrieved_at": "2026-12-07T00:00:00+08:00",
        "implementation": "vendored BaSiCpy_torch via momia3.ops.basic_correction -> Project.save_basic_calibration",
    },
)
def run_calibrate_basic(
    inputs: dict[str, Any], params: CalibrateBasicParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``calibrate.basic``."""
    del inputs
    from momia3.project import Project

    proj = Project.open(params.project_path) if params.project_path else ctx.open_project()
    _ = proj.store

    fov_df = proj.fovs
    if fov_df.height == 0:
        raise ValueError("calibrate.basic requires at least one registered FOV in Project.")

    if params.fov_ids is not None:
        id_set = {int(f) for f in params.fov_ids}
        sel_rows = [
            row
            for row in fov_df.iter_rows(named=True)
            if int(row["fov_id"]) in id_set
        ]
    else:
        sel_rows = [
            row for row in fov_df.iter_rows(named=True) if bool(row.get("include", True))
        ]
    if not sel_rows:
        raise ValueError("calibrate.basic found no matching/included FOVs in Project.")

    full_channels, fit_indices = _resolve_basic_channel_plan(
        proj, int(sel_rows[0]["fov_id"]), params
    )
    total_c = len(full_channels)
    fitted_channel_names = [full_channels[i] for i in fit_indices]

    batch_col = params.batch_by if (params.batch_by and params.batch_by in fov_df.columns) else None
    batch_groups: dict[str, list[tuple[int, int]]] = {}
    if params.batch_id is not None:
        bkey = str(params.batch_id)
        if params.fov_ids is None and batch_col is not None:
            matched = [
                r for r in sel_rows if str(r.get(batch_col) or "") == bkey
            ]
            use_rows = matched if matched else sel_rows
        else:
            use_rows = sel_rows
        batch_groups[bkey] = sorted(
            (int(r["fov_id"]), max(1, int(r.get("n_frames") or 1))) for r in use_rows
        )
    else:
        for r in sel_rows:
            raw_val = r.get(batch_col) if batch_col else None
            bkey = str(raw_val) if (raw_val is not None and str(raw_val) != "") else "default"
            batch_groups.setdefault(bkey, []).append(
                (int(r["fov_id"]), max(1, int(r.get("n_frames") or 1)))
            )
        for bkey in batch_groups:
            batch_groups[bkey].sort()

    basic_params = basic_ops.BasicPyParams(
        get_darkfield=params.get_darkfield,
        smoothness_flatfield=params.smoothness_flatfield,
        smoothness_darkfield=params.smoothness_darkfield,
        sparse_cost_darkfield=params.sparse_cost_darkfield,
        fitting_mode=params.fitting_mode,
        max_iterations=params.max_iterations,
        working_size=params.working_size,
        device=params.device,
    )
    meta_params = {
        **basic_params.model_dump(mode="json"),
        "n_channels": total_c,
        "fitted_channels": fitted_channel_names,
        "fitted_indices": fit_indices,
        "batch_by": batch_col,
        "sample_strategy": params.sample_strategy,
        "max_fovs": params.max_fovs,
        "sample_fraction": params.sample_fraction,
    }

    batches_summary: dict[str, Any] = {}
    n_fitted = 0
    n_skipped = 0

    for bkey in sorted(batch_groups):
        if not params.overwrite and proj.has_calibration("basic", bkey):
            n_skipped += 1
            batches_summary[bkey] = {
                "status": "skipped_existing",
                "channels": full_channels,
                "fitted_channels": fitted_channel_names,
            }
            continue

        batch_fovs = batch_groups[bkey]
        stacks_by_ch: dict[int, np.ndarray] = {}
        used_fovs: list[int] = []
        used_samples: dict[str, list[list[int]]] = {}

        for pos_i, ch_idx in enumerate(fit_indices):
            ch_name = full_channels[ch_idx]
            ch_selector: str | int = ch_name if ch_name in proj.channels else ch_idx
            # Same deterministic FOV selection across all fitted channels of the batch
            rng = np.random.default_rng(int(params.seed))
            stack, ch_fovs, ch_pairs = _sample_basic_batch_stack(
                proj,
                bkey,
                batch_fovs,
                ch_selector,
                max_fovs=params.max_fovs,
                sample_fraction=params.sample_fraction,
                sample_strategy=params.sample_strategy,
                frame=params.frame,
                rng=rng,
            )
            if pos_i == 0:
                used_fovs = ch_fovs
            used_samples[ch_name] = ch_pairs
            stacks_by_ch[ch_idx] = stack

        flatfield_arr, darkfield_arr = basic_ops.basicpy_fit_channels(
            stacks_by_ch,
            n_channels=total_c,
            params=basic_params,
        )
        cal_path = proj.save_basic_calibration(
            bkey,
            flatfield=flatfield_arr,
            darkfield=darkfield_arr,
            channels=full_channels,
            used_fov_ids=used_fovs,
            seed=params.seed,
            params=meta_params,
        )
        n_fitted += 1
        batches_summary[bkey] = {
            "status": "fitted",
            "calibration_path": str(cal_path),
            "tensor_shape": list(flatfield_arr.shape),
            "channels": full_channels,
            "fitted_channels": fitted_channel_names,
            "identity_channels": [
                full_channels[i] for i in range(total_c) if i not in fit_indices
            ],
            "used_fov_ids": used_fovs,
            "sampled_fov_frames": used_samples,
            "flatfield_mean": [round(float(flatfield_arr[i].mean()), 4) for i in range(total_c)],
            "has_darkfield": darkfield_arr is not None,
        }

    return {
        "experiment": proj.derived_zarr_path,
        "summary": {
            "n_fitted": n_fitted,
            "n_skipped": n_skipped,
            "batches": batches_summary,
            "calibrations": proj.list_calibrations(),
        },
    }


class ApplyBasicParams(BaseModel):
    """``calibrate.apply_basic`` 2D DAG/frame BaSiC flatfield application parameters."""

    batch_id: str = Field(
        "",
        description="BaSiC calibration batch key (blank = active FOV batch or 'default').",
    )
    channel: str = Field(
        "",
        description="Channel name or 0-based index in saved (C, H, W) tensor (blank = infer upstream).",
    )
    fallback: Literal["identity", "vignette"] = Field(
        "identity",
        description="Action when no BaSiC calibration exists ('identity' passes through; 'vignette' estimates smooth gain).",
    )
    smooth_sigma: float = Field(
        32.0,
        ge=2.0,
        description="Gaussian sigma used when fallback='vignette' and no BaSiC calibration exists.",
    )
    project_path: str = Field(
        "",
        description="Optional .momia3 Project directory (blank = active GUI/run Project).",
    )


@register(
    "calibrate.apply_basic",
    params_model=ApplyBasicParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description=(
        "Apply saved (C, H, W) BaSiC flatfield/darkfield calibration from the active "
        "Project to a 2D image or ROI crop (use Project -> Fit BaSiC to fit)."
    ),
    func=None,
    provenance={
        "algorithm": "BaSiC flatfield/darkfield replay",
        "sources": "Peng et al., Nature Communications 8, 14836 (2017)",
        "implementation": "momia3.ops.basic_correction.basicpy_apply_2d",
    },
)
def run_calibrate_apply_basic(
    inputs: dict[str, Any], params: ApplyBasicParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``calibrate.apply_basic`` (2D image / ROI DAG compatible)."""
    from momia3.project import Project

    img = np.asarray(inputs["image"], dtype=np.float32)
    meta = dict(getattr(ctx, "metadata", {}) or {})
    p_str = params.project_path.strip()
    proj: Project | None = None
    if p_str:
        proj = Project.open(p_str, read_only=True)
    elif ctx.project_path is not None and Project.is_project(ctx.project_path):
        proj = Project.open(ctx.project_path, read_only=True)

    bkey = params.batch_id.strip() or str(meta.get("batch_id") or "").strip()
    if proj is not None and not bkey:
        fov_id = meta.get("fov_id")
        if fov_id is not None:
            try:
                bkey = str(proj._fov_row(int(fov_id)).get("batch_id") or "").strip()
            except Exception:
                bkey = ""
        if not bkey:
            if proj.has_calibration("basic", "default"):
                bkey = "default"
            else:
                avail = proj.list_calibrations().get("basic", [])
                if len(avail) == 1:
                    bkey = avail[0]

    ch_sel: str | int | None = params.channel.strip() or meta.get("inferred_channel")
    bounds = meta.get("bounds")

    if proj is not None and bkey and proj.has_calibration("basic", bkey):
        cal = proj.load_basic_calibration(bkey)
        corrected = basic_ops.basicpy_apply_2d(
            img,
            cal["flatfield"],
            cal.get("darkfield"),
            channel=ch_sel,
            meta_channels=cal.get("meta", {}).get("channels", ()),
            bounds_yxyx=bounds,
        )
        return {"image": corrected}

    if params.fallback == "vignette":
        corrected = preprocess_ops.vignetting_correct(
            img,
            preprocess_ops.VignettingParams(
                estimate="single_smooth", smooth_sigma=params.smooth_sigma
            ),
        )
        return {"image": np.asarray(corrected, dtype=np.float32)}

    return {"image": img}


class ProjectSegmentThresholdParams(segment_ops.ThresholdParams):
    """``project.segment_threshold`` step parameters."""

    channel: str | None = Field(
        None, description="Channel to segment; None uses the Project's first/segmentation channel."
    )
    fov_ids: list[int] | None = Field(
        None, description="Subset of FOV IDs to segment; None processes all included FOVs."
    )
    apply_basic: bool = Field(True, description="Replay saved BaSiC calibration on-the-fly.")
    apply_drift: bool = Field(True, description="Replay saved drift calibration on-the-fly.")
    apply_picasso: bool = Field(True, description="Replay saved PICASSO unmixing on-the-fly.")


def _project_segment_fov_shard(
    args: tuple[str, int, str | None, dict[str, Any], bool, bool, bool],
) -> tuple[int, int]:
    """Stream one FOV from read-only raw root -> replay calibrations -> write compressed labels."""
    from momia3.project import Project

    project_path, fov_id, channel, thresh_dict, apply_basic, apply_drift, apply_picasso = args
    proj = Project.open(project_path)
    row = proj._fov_row(fov_id)  # noqa: SLF001
    n_t = max(1, int(row.get("n_frames") or 1))
    ch = channel or (proj.channels[0] if proj.channels else None)
    seg_params = segment_ops.ThresholdParams(**thresh_dict)
    frames: list[np.ndarray] = []
    max_lbl = 0
    for t in range(n_t):
        img = proj.get_calibrated_frame(
            fov_id,
            ch,
            t=t,
            apply_basic=apply_basic,
            apply_drift=apply_drift,
            apply_picasso=apply_picasso,
        )
        norm = _normalized_frame(img)
        mask = segment_ops.threshold_segment(norm, seg_params)
        lab = ski_measure.label(mask).astype(np.uint32)
        if lab.size:
            max_lbl = max(max_lbl, int(lab.max()))
        frames.append(lab)
    stack = np.stack(frames, axis=0)
    proj.write_labels(fov_id, stack)
    return fov_id, max_lbl


@register(
    "project.segment_threshold",
    params_model=ProjectSegmentThresholdParams,
    inputs={"experiment": "store?"},
    outputs={"experiment": "store", "summary": "json"},
    shard="fov",
    description=(
        "Stream read-only raw FOVs from the active momia3.Project, replay saved "
        "calibrations in RAM, threshold-segment, and persist Zstd-5 adaptive "
        "compressed labels into derived.zarr."
    ),
    func=None,
)
def run_project_segment_threshold(
    inputs: dict[str, Any], params: ProjectSegmentThresholdParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``project.segment_threshold``."""
    del inputs
    proj = ctx.open_project()
    fov_df = proj.fovs
    if params.fov_ids is not None:
        target_fovs = [int(f) for f in params.fov_ids]
    else:
        target_fovs = [
            int(row["fov_id"])
            for row in fov_df.select(["fov_id", "include"]).iter_rows(named=True)
            if row["include"]
        ]
    thresh_dict = {
        k: v
        for k, v in params.model_dump(mode="json").items()
        if k not in {"channel", "fov_ids", "apply_basic", "apply_drift", "apply_picasso"}
    }
    items = [
        (
            str(proj.root),
            fid,
            params.channel,
            thresh_dict,
            params.apply_basic,
            params.apply_drift,
            params.apply_picasso,
        )
        for fid in target_fovs
    ]
    results = ctx.map_shards(_project_segment_fov_shard, items)
    return {
        "experiment": proj.derived_zarr_path,
        "summary": {
            "n_fovs": len(results),
            "max_labels_by_fov": {str(fid): mx for fid, mx in results},
        },
    }


class ProjectPersistTablesParams(BaseModel):
    """``project.persist_tables`` step parameters."""

    partition_prefix: str = Field(
        "fov", description="Prefix used when partitioning tables by fov_id."
    )


@register(
    "project.persist_tables",
    params_model=ProjectPersistTablesParams,
    inputs={
        "cells": "table:cells?",
        "edges": "table:edges?",
        "tracks": "table:tracks?",
        "colonies": "table:colonies?",
        "colony_edges": "table:colony_edges?",
    },
    outputs={"summary": "json"},
    shard=None,
    description=(
        "Atomically persist canonical pipeline tables (cells, edges, tracks, "
        "colonies, colony_edges) into the active momia3.Project's partitioned "
        "tables/ directory."
    ),
    func=None,
)
def run_project_persist_tables(
    inputs: dict[str, Any], params: ProjectPersistTablesParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of ``project.persist_tables``."""
    import polars as pl

    proj = ctx.open_project()
    written: dict[str, int] = {}

    def _to_pl(val: Any) -> pl.DataFrame:
        return pl.from_arrow(val) if isinstance(val, pa.Table) else val

    for kind in ("cells", "edges", "tracks", "colonies", "colony_edges"):
        tbl = inputs.get(kind)
        if tbl is None:
            continue
        df = _to_pl(tbl)
        if df.height == 0:
            written[kind] = 0
            continue
        writer = getattr(proj, f"write_{kind}")
        if "fov_id" in df.columns:
            fov_ids = sorted(int(x) for x in df["fov_id"].unique().to_list())
            for fid in fov_ids:
                sub = df.filter(pl.col("fov_id") == fid)
                pkey = f"{params.partition_prefix}_{fid:04d}"
                if kind == "cells":
                    chans = _infer_channels_from_df(sub)
                    writer(sub, partition_key=pkey, channels=chans)
                else:
                    writer(sub, partition_key=pkey)
            written[kind] = len(fov_ids)
        else:
            pkey = f"{params.partition_prefix}_all"
            writer(df, partition_key=pkey)
            written[kind] = 1
    return {"summary": {"written_shards": written}}


def _infer_channels_from_df(df: Any) -> tuple[str, ...]:
    """Infer intensity channel names from a cells Polars DataFrame."""
    names = set(df.columns)
    channels: set[str] = set()
    for col in names:
        if not col.endswith("_mean"):
            continue
        ch = col[: -len("_mean")]
        if all(f"{ch}_{s}" in names for s in ("max", "min", "std", "p25", "p75", "integrated")):
            channels.add(ch)
    return tuple(sorted(channels))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# chain step: segment.omnipose (shard = frame)
# ---------------------------------------------------------------------------


class OmniposeRunParams(segment_ops.OmniposeParams):
    """segment.omnipose / segment.omnipose_infer step parameters."""

    channel: str | None = Field(
        None, description="Channel to segment; None uses the first store channel"
    )
    save_mode: Literal["labels", "fields", "both"] = Field(
        "labels",
        description="Persist 'labels', intermediate 'fields' (int16+scale), or 'both'.",
    )
    labels_layer: str = Field(
        "default",
        description="Target labels layer name ('default', 'omnipose', 'manual_fix', ...).",
    )
    model_tag: str = Field(
        "omnipose",
        description="Subdirectory under fov_N/fields/ when save_mode persists fields.",
    )
    quantize_fields: bool = Field(
        True, description="Store fields as int16 + scale/offset (75% smaller than float32)."
    )


def _omnipose_frame_shard(args: tuple[str, int, int, str, dict[str, Any]]) -> int:
    """Segment one frame with Omnipose and persist labels and/or int16 fields."""
    store_path, fov_id, t, channel, params_dict = args
    p = dict(params_dict)
    save_mode = str(p.pop("save_mode", "labels"))
    labels_layer = str(p.pop("labels_layer", "default"))
    model_tag = str(p.pop("model_tag", "omnipose"))
    quantize_fields = bool(p.pop("quantize_fields", True))

    store = ExperimentStore.open(store_path, mode="a")
    image = store.get_frame(fov_id, channel, t)
    from momia3.models.omnipose_lite.segmenter import OmniposeSegmenter

    seg = OmniposeSegmenter(segment_ops.OmniposeParams(**p))
    if save_mode in ("fields", "both"):
        res = seg.predict(image)
        if res.distance is not None:
            store.write_field_frame(
                fov_id, t, model_tag, "dist", res.distance, quantize=quantize_fields
            )
        if res.flow is not None:
            store.write_field_frame(
                fov_id, t, model_tag, "flow", res.flow, quantize=quantize_fields
            )
        if res.boundary is not None:
            store.write_field_frame(
                fov_id, t, model_tag, "boundary", res.boundary, quantize=quantize_fields
            )
        if save_mode == "both":
            store.set_labels_frame(
                fov_id, t, res.labels.astype(np.uint32), layer=labels_layer
            )
        return int(res.labels.max())

    labels = seg.predict_labels(image)
    store.set_labels_frame(fov_id, t, labels.astype(np.uint32), layer=labels_layer)
    return int(labels.max())


@register(
    "segment.omnipose",
    params_model=OmniposeRunParams,
    inputs={"experiment": "store"},
    outputs={"experiment": "store"},
    shard="frame",
    description=(
        "Omnipose (reference CPnet weights) segmentation of every (fov, frame) "
        "shard of an experiment store; supports saving labels, int16 fields, or both."
    ),
    verify=("fov_*/labels",),
    func=None,
    persistence="heavy",
    channel_role="phase",
)
def run_omnipose(
    inputs: dict[str, Any], params: OmniposeRunParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of segment.omnipose (see registry description)."""
    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="a")
    channel = params.channel or store.channels[0]
    seg_fields = set(segment_ops.OmniposeParams.model_fields.keys())
    seg_params = segment_ops.OmniposeParams(
        **{k: v for k, v in params.model_dump(mode="json").items() if k in seg_fields}
    )
    shard_params = seg_params.model_dump(mode="json")
    shard_params.update(
        save_mode=params.save_mode,
        labels_layer=params.labels_layer,
        model_tag=params.model_tag,
        quantize_fields=params.quantize_fields,
    )
    if params.save_mode in ("fields", "both"):
        shard_params["return_flow"] = True
    items: list[tuple[str, int, int, str, dict[str, Any]]] = []
    for fov_id in store.fov_ids:
        shape = store.shape(fov_id, channel)
        if params.save_mode in ("labels", "both"):
            store.write_labels(
                fov_id, np.zeros(shape, dtype=np.uint32), layer=params.labels_layer
            )
        items += [
            (str(store_path), fov_id, t, channel, shard_params)
            for t in range(shape[0])
        ]

    from momia3.models.omnipose_lite.segmenter import resolve_device

    device = resolve_device(seg_params.device)
    if device == "cpu":
        counts = ctx.map_shards(_omnipose_frame_shard, items)
    else:
        logger.warning(
            "segment.omnipose: device %r -> serial parent execution so GPU model "
            "is not duplicated across process workers",
            device,
        )
        counts = [_omnipose_frame_shard(item) for item in items]
    logger.info(
        "segment.omnipose: %d shard(s), max %d instance(s)/frame (device=%s)",
        len(counts),
        max(counts, default=0),
        device,
    )
    return {"experiment": store_path}


@register(
    "segment.omnipose_frame",
    params_model=segment_ops.OmniposeParams,
    inputs={"image": "array"},
    outputs={"labels": "array"},
    shard="frame",
    description="Instance labels of one 2D image with the Omnipose CPnet backend.",
    func=None,
    persistence="heavy",
    channel_role="phase",
)
def _raw_omnipose_frame(
    inputs: dict[str, Any], params: segment_ops.OmniposeParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    from momia3.models.omnipose_lite.segmenter import omnipose_labels

    return {"labels": omnipose_labels(inputs["image"], params)}


@register(
    "segment.reconstruct",
    params_model=segment_ops.ReconstructParams,
    inputs={"dist": "array?", "prob": "array?", "mask": "array?"},
    outputs={"labels": "array"},
    shard="frame",
    description=(
        "CPU instance reconstruction from saved dist/prob fields or binary mask "
        "(tune thresholds/min_size without re-running GPU inference)."
    ),
    func=segment_ops.reconstruct,
    persistence="ephemeral",
)
def _raw_reconstruct(
    inputs: dict[str, Any], params: segment_ops.ReconstructParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {
        "labels": segment_ops.reconstruct(
            dist=inputs.get("dist"),
            prob=inputs.get("prob"),
            mask=inputs.get("mask"),
            params=params,
        )
    }


class ReconstructStoreParams(segment_ops.ReconstructParams):
    """Parameters of batch ``segment.reconstruct_store`` from persisted int16 fields."""

    model_tag: str = Field("omnipose", description="Field group under fov_N/fields/")
    field_name: str = Field("dist", description="Field name ('dist' or 'prob') to reconstruct")
    labels_layer: str = Field("omnipose", description="Target named labels layer in derived.zarr")


@register(
    "segment.reconstruct_store",
    params_model=ReconstructStoreParams,
    inputs={"experiment": "store"},
    outputs={"experiment": "store"},
    shard="frame",
    description=(
        "Reconstruct named labels/<layer> on CPU from persisted int16+scale fields "
        "across an ExperimentStore without re-running GPU inference."
    ),
    func=segment_ops.reconstruct,
    persistence="product",
)
def run_reconstruct_store(
    inputs: dict[str, Any], params: ReconstructStoreParams, ctx: StepContext
) -> dict[str, Any]:
    """Batch CPU reconstruction from persisted ``fov_N/fields/{model_tag}``."""
    del ctx
    store_path = Path(inputs["experiment"])
    store = ExperimentStore.open(store_path, mode="a")
    rec_params = segment_ops.ReconstructParams(
        **{
            k: v
            for k, v in params.model_dump(mode="json").items()
            if k in segment_ops.ReconstructParams.model_fields
        }
    )
    for fov_id in store.fov_ids:
        avail = store.list_fields(fov_id).get(params.model_tag, [])
        if params.field_name not in avail:
            continue
        group = store._fov_group(fov_id)
        zarr_arr = group["fields"][params.model_tag][params.field_name]
        for t in range(int(zarr_arr.shape[0])):
            field_arr = store.get_field_frame(fov_id, t, params.model_tag, params.field_name)
            if params.field_name == "prob" and field_arr.ndim == 3:
                lbl = segment_ops.reconstruct(prob=field_arr, params=rec_params)
            else:
                lbl = segment_ops.reconstruct(dist=field_arr, params=rec_params)
            store.set_labels_frame(fov_id, t, lbl, layer=params.labels_layer)
    return {"experiment": store_path}


# raw-op registrations ("<module>.<function>") — preprocess
# ---------------------------------------------------------------------------


@register(
    "preprocess.illumination_correct",
    params_model=preprocess_ops.IlluminationParams,
    inputs={"stack": "array"},
    outputs={"stack": "array"},
    shard="frame",
    description="Simplified BaSiC flatfield/darkfield correction of a (t, y, x) stack.",
    func=preprocess_ops.illumination_correct,
)
def _raw_illumination_correct(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"stack": preprocess_ops.illumination_correct(inputs["stack"], params)}


@register(
    "preprocess.rolling_ball_background_fft",
    params_model=preprocess_ops.RollingBallParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="FFT rolling-ball background subtraction of a 2D image or (t, y, x) stack.",
    func=preprocess_ops.rolling_ball_background_fft,
)
def _raw_rolling_ball(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.rolling_ball_background_fft(inputs["image"], params)}


class ShrinkLocalMinParams(BaseModel):
    """Parameters of the raw ``preprocess.shrink_img_local_min`` op."""

    shrink_factor: int = Field(4, ge=1, description="Block side (px)")


@register(
    "preprocess.shrink_img_local_min",
    params_model=ShrinkLocalMinParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Block-minimum downsample (momia2 rolling-ball amortization primitive).",
    func=preprocess_ops.shrink_img_local_min,
)
def _raw_shrink_img_local_min(inputs: dict[str, Any], params: ShrinkLocalMinParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {
        "image": preprocess_ops.shrink_img_local_min(
            inputs["image"], params.shrink_factor
        )
    }


@register(
    "preprocess.drift_correct",
    params_model=preprocess_ops.DriftParams,
    inputs={"stack": "array"},
    outputs={"stack": "array", "shifts": "array"},
    shard=None,
    description="Phase-correlation drift correction of a (t, y, x) stack (single channel).",
    func=preprocess_ops.drift_correct,
)
def _raw_drift_correct(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    corrected, shifts = preprocess_ops.drift_correct(inputs["stack"], params)
    return {"stack": corrected, "shifts": shifts}


@register(
    "preprocess.bleach_correct",
    params_model=preprocess_ops.BleachParams,
    inputs={"stack": "array"},
    outputs={"stack": "array"},
    shard=None,
    description="Exponential bleach correction of a (t, y, x) stack.",
    func=preprocess_ops.bleach_correct,
)
def _raw_bleach_correct(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"stack": preprocess_ops.bleach_correct(inputs["stack"], params)}


@register(
    "preprocess.normalize",
    params_model=preprocess_ops.NormalizeParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Percentile/gamma normalization with an explicit output dtype.",
    func=preprocess_ops.normalize,
)
def _raw_normalize(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.normalize(inputs["image"], params)}


@register(
    "preprocess.background_correct",
    params_model=preprocess_ops.BackgroundParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Background/illumination suppression (rolling-ball, black top-hat, "
    "block percentile, block median, dual-bandpass, or Starlet wavelet; optional mean "
    "restoration and light blur).",
    func=preprocess_ops.background_correct,
)
def _raw_background_correct(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.background_correct(inputs["image"], params)}


@register(
    "preprocess.dual_bandpass",
    params_model=preprocess_ops.DualBandpassParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="FFT dual-bandpass filter (keeps structures between min and max "
    "structure size; suppresses larger illumination background and smaller dust).",
    func=preprocess_ops.dual_bandpass,
)
def _raw_dual_bandpass(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.dual_bandpass(inputs["image"], params)}


@register(
    "preprocess.wavelet_background",
    params_model=preprocess_ops.WaveletBackgroundParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Starlet (a trous B3-spline) wavelet background removal across n_scales.",
    func=preprocess_ops.wavelet_background,
)
def _raw_wavelet_background(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.wavelet_background(inputs["image"], params)}


@register(
    "preprocess.denoise",
    params_model=preprocess_ops.DenoiseParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Denoise a 2D image (NLM / gaussian / bilateral).",
    func=preprocess_ops.denoise,
)
def _raw_denoise(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.denoise(inputs["image"], params)}


@register(
    "preprocess.gaussian_blur",
    params_model=preprocess_ops.GaussianBlurParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Smooth a 2D image or stack with an isotropic/anisotropic Gaussian filter.",
    func=preprocess_ops.gaussian_blur,
)
def _raw_gaussian_blur(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.gaussian_blur(inputs["image"], params)}


@register(
    "preprocess.masked_gaussian",
    params_model=preprocess_ops.MaskedGaussianParams,
    inputs={"image": "array", "mask": "array?"},
    outputs={"image": "array"},
    shard="frame",
    description="Normalized Gaussian smoothing restricted inside valid mask pixels.",
    func=preprocess_ops.masked_gaussian,
)
def _raw_masked_gaussian(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.masked_gaussian(inputs["image"], inputs.get("mask"), params)}


@register(
    "preprocess.median_filter",
    params_model=preprocess_ops.MedianFilterParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="2D spatial median filter for salt-and-pepper and impulse noise suppression.",
    func=preprocess_ops.median_filter,
)
def _raw_median_filter(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.median_filter(inputs["image"], params)}


@register(
    "preprocess.log_filter",
    params_model=preprocess_ops.LoGFilterParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Laplacian-of-Gaussian (LoG) blob, spot, and boundary enhancer.",
    func=preprocess_ops.log_filter,
)
def _raw_log_filter(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.log_filter(inputs["image"], params)}


@register(
    "preprocess.multi_log",
    params_model=preprocess_ops.MultiLoGParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Scale-normalized Multi-Scale Laplacian-of-Gaussian (Multi-LoG) for speckle detection.",
    func=preprocess_ops.multi_log,
)
def _raw_multi_log(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.multi_log(inputs["image"], params)}


@register(
    "preprocess.dog_filter",
    params_model=preprocess_ops.DoGFilterParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Difference-of-Gaussians (DoG) band-pass spot and edge filter.",
    func=preprocess_ops.dog_filter,
)
def _raw_dog_filter(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.dog_filter(inputs["image"], params)}


@register(
    "preprocess.convolve",
    params_model=preprocess_ops.ConvolveParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="2D convolution with built-in kernels (sharpen, laplacian, box, sobel) or custom JSON kernel.",
    func=preprocess_ops.convolve,
)
def _raw_convolve(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.convolve(inputs["image"], params)}


@register(
    "preprocess.unsharp_mask",
    params_model=preprocess_ops.UnsharpMaskParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Sharpen fine boundaries and features using unsharp masking.",
    func=preprocess_ops.unsharp_mask,
)
def _raw_unsharp_mask(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.unsharp_mask(inputs["image"], params)}


@register(
    "preprocess.edge_filter",
    params_model=preprocess_ops.EdgeFilterParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="2D edge magnitude (Sobel, Scharr, Prewitt, Roberts, Laplace, Farid).",
    func=preprocess_ops.edge_filter,
)
def _raw_edge_filter(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.edge_filter(inputs["image"], params)}


@register(
    "preprocess.ridge_filter",
    params_model=preprocess_ops.RidgeFilterParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Multi-scale Hessian ridge enhancement (Frangi, Meijering, Sato, Hessian).",
    func=preprocess_ops.ridge_filter,
)
def _raw_ridge_filter(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.ridge_filter(inputs["image"], params)}


@register(
    "preprocess.contrast_enhance",
    params_model=preprocess_ops.ContrastEnhanceParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Intensity/contrast adjustment (CLAHE, equalize_hist, gamma, log, sigmoid, rescale).",
    func=preprocess_ops.contrast_enhance,
)
def _raw_contrast_enhance(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.contrast_enhance(inputs["image"], params)}


@register(
    "preprocess.invert_intensity",
    params_model=preprocess_ops.InvertIntensityParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Invert intensity polarity (bright-background/dark-cell <-> dark-background/bright-cell).",
    func=preprocess_ops.invert_intensity,
)
def _raw_invert_intensity(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.invert_intensity(inputs["image"], params)}


@register(
    "preprocess.morph_filter",
    params_model=preprocess_ops.GrayMorphParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Grayscale morphology (erosion, dilation, opening, closing, top-hat, gradient, reconstruction).",
    func=preprocess_ops.morph_filter,
)
def _raw_morph_filter(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.morph_filter(inputs["image"], params)}


@register(
    "preprocess.image_math",
    params_model=preprocess_ops.ImageMathParams,
    inputs={"image_a": "array", "image_b": "array?"},
    outputs={"image": "array"},
    shard="frame",
    description=(
        "Two-image tensor arithmetic (+, -, *, /, add, subtract, multiply, divide, "
        "absdiff, min, max, weighted_sum, norm_diff) with optional clamping."
    ),
    func=preprocess_ops.image_math,
)
def _raw_image_math(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.image_math(inputs["image_a"], inputs.get("image_b"), params)}


@register(
    "preprocess.scalar_math",
    params_model=preprocess_ops.ScalarMathParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description=(
        "Single-image scalar arithmetic & math transforms (affine a*I+b, add, subtract, "
        "multiply, divide, abs, square, sqrt, log1p, power, clip)."
    ),
    func=preprocess_ops.scalar_math,
)
def _raw_scalar_math(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.scalar_math(inputs["image"], params)}


@register(
    "preprocess.deconvolve",
    params_model=preprocess_ops.DeconvolveParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    persistence="heavy",
    description=(
        "2D/3D microscopy deconvolution via built-in Biggs-Andrews accelerated FFT "
        "Richardson-Lucy (CPU/Torch) or Deconwolf ('dw') CLI with Gaussian/Airy/external PSF."
    ),
    func=preprocess_ops.deconvolve,
)
def _raw_deconvolve(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.deconvolve(inputs["image"], params)}


# ---------------------------------------------------------------------------
# raw-op registrations — segment
# ---------------------------------------------------------------------------


@register(
    "segment.threshold_segment",
    params_model=segment_ops.ThresholdParams,
    inputs={"image": "array"},
    outputs={"mask": "array"},
    shard="frame",
    description="Binarize a 2D image into a boolean foreground mask.",
    func=segment_ops.threshold_segment,
)
def _raw_threshold_segment(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"mask": segment_ops.threshold_segment(inputs["image"], params)}


class CleanupLabelsParams(BaseModel):
    """Parameters of the shared ``segment.cleanup_labels`` op."""

    min_size: int = Field(0, ge=0)
    max_size: int | None = Field(None, ge=1)
    hole_size: float = Field(0.0, ge=0.0, description="Hole limit as % of instance area")


@register(
    "segment.cleanup_labels",
    params_model=CleanupLabelsParams,
    inputs={"labels": "array"},
    outputs={"labels": "array"},
    shard="frame",
    description="Filter, fill and sequentially renumber a 2D instance-label image.",
    func=segment_ops.cleanup_labels,
)
def _raw_cleanup_labels(
    inputs: dict[str, Any], params: CleanupLabelsParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"labels": segment_ops.cleanup_labels(inputs["labels"], **params.model_dump())}


class WatershedInstancesParams(BaseModel):
    """Parameters of the shared ``segment.watershed_instances`` op."""

    compactness: float = Field(0.0, ge=0.0)
    watershed_line: bool = False
    min_size: int = Field(0, ge=0)
    max_size: int | None = Field(None, ge=1)


@register(
    "segment.watershed_instances",
    params_model=WatershedInstancesParams,
    inputs={"foreground": "array", "markers": "array", "elevation": "array"},
    outputs={"labels": "array"},
    shard="frame",
    description="Shared marker-controlled watershed and instance cleanup.",
    func=segment_ops.watershed_instances,
)
def _raw_watershed_instances(
    inputs: dict[str, Any], params: WatershedInstancesParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    labels = segment_ops.watershed_instances(
        inputs["foreground"],
        inputs["markers"],
        inputs["elevation"],
        **params.model_dump(),
    )
    return {"labels": labels}


@register(
    "segment.prob_to_result",
    params_model=segment_ops.ProbToLabelsParams,
    inputs={"prob": "array"},
    outputs={"labels": "array", "foreground": "array", "qc": "json"},
    shard="frame",
    description="Probability-map instance reconstruction with foreground and QC output.",
    func=segment_ops.prob_to_result,
)
def _raw_prob_to_result(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    result = segment_ops.prob_to_result(inputs["prob"], params)
    return {
        "labels": result.labels,
        "foreground": result.foreground,
        "qc": result.qc,
    }


@register(
    "segment.declump_result",
    params_model=segment_ops.DeclumpParams,
    inputs={"mask": "array", "dist": "array?"},
    outputs={"labels": "array", "foreground": "array", "distance": "array", "qc": "json"},
    shard="frame",
    description="Distance-watershed reconstruction with foreground, distance and QC output.",
    func=segment_ops.declump_result,
)
def _raw_declump_result(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    result = segment_ops.declump_result(
        inputs["mask"], inputs.get("dist"), params=params
    )
    return {
        "labels": result.labels,
        "foreground": result.foreground,
        "distance": result.distance,
        "qc": result.qc,
    }


@register(
    "segment.prob_to_labels",
    params_model=segment_ops.ProbToLabelsParams,
    inputs={"prob": "array"},
    outputs={"labels": "array"},
    shard="frame",
    description="Instance labels from a (c, y, x) 3-class probability map.",
    func=segment_ops.prob_to_labels,
)
def _raw_prob_to_labels(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"labels": segment_ops.prob_to_labels(inputs["prob"], params)}


@register(
    "segment.declump",
    params_model=segment_ops.DeclumpParams,
    inputs={"mask": "array", "dist": "array?"},
    outputs={"labels": "array"},
    shard="frame",
    description=(
        "Split merged foreground blobs into per-cell instances (EDT + "
        "peak_local_max seeds + marker watershed)."
    ),
    func=segment_ops.declump,
)
def _raw_declump(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {
        "labels": segment_ops.declump(inputs["mask"], inputs.get("dist"), params=params)
    }


class ComputeDistParams(BaseModel):
    """Parameters of the raw ``segment.compute_dist`` op."""

    max_value: float = Field(7.0, gt=0, description="Upper bound of the normalized range")


@register(
    "segment.compute_dist",
    params_model=ComputeDistParams,
    inputs={"labels": "array"},
    outputs={"dist": "array"},
    shard="frame",
    description="Normalized per-instance Euclidean distance transform of a label image.",
    func=segment_ops.compute_dist,
)
def _raw_compute_dist(inputs: dict[str, Any], params: ComputeDistParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"dist": segment_ops.compute_dist(inputs["labels"], max_value=params.max_value)}


@register(
    "segment.binary_morphology",
    params_model=segment_ops.BinaryMorphParams,
    inputs={"mask": "array"},
    outputs={"mask": "array"},
    shard="frame",
    description="Binary mask morphology (erosion, dilation, opening, closing, fill_holes, remove_small_objects, skeletonize, thin).",
    func=segment_ops.binary_morphology,
)
def _raw_binary_morphology(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"mask": segment_ops.binary_morphology(inputs["mask"], params)}


@register(
    "segment.label_morphology",
    params_model=segment_ops.LabelMorphParams,
    inputs={"labels": "array", "labels_b": "array?"},
    outputs={"labels": "array"},
    shard="frame",
    description="Instance-label morphology (expand_labels, erode_labels, clear_border, relabel_sequential, find_boundaries, join_segmentations).",
    func=segment_ops.label_morphology,
)
def _raw_label_morphology(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {
        "labels": segment_ops.label_morphology(
            inputs["labels"], params, labels_b=inputs.get("labels_b")
        )
    }


@register(
    "segment.invert_mask",
    params_model=segment_ops.InvertMaskParams,
    inputs={"mask": "array"},
    outputs={"mask": "array"},
    shard="frame",
    description="Invert a 2D boolean foreground mask.",
    func=segment_ops.invert_mask,
)
def _raw_invert_mask(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"mask": segment_ops.invert_mask(inputs["mask"], params)}


@register(
    "segment.combine_masks",
    params_model=segment_ops.CombineMasksParams,
    inputs={"mask_a": "array", "mask_b": "array?"},
    outputs={"mask": "array"},
    shard="frame",
    description="Combine two binary masks using OR / AND / XOR / subtract.",
    func=segment_ops.combine_masks,
)
def _raw_combine_masks(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"mask": segment_ops.combine_masks(inputs["mask_a"], inputs.get("mask_b"), params)}


@register(
    "segment.mask_to_labels",
    params_model=segment_ops.MaskToLabelsParams,
    inputs={"mask": "array"},
    outputs={"labels": "array"},
    shard="frame",
    description=(
        "Convert a 2D binary foreground mask into sequential int32 connected-component "
        "instance labels (mask 2 labels) with optional size/hole cleanup."
    ),
    func=segment_ops.mask_to_labels,
)
def _raw_mask_to_labels(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"labels": segment_ops.mask_to_labels(inputs["mask"], params)}


@register(
    "segment.labels_to_mask",
    params_model=segment_ops.LabelsToMaskParams,
    inputs={"labels": "array"},
    outputs={"mask": "array"},
    shard="frame",
    description=(
        "Convert a 2D integer instance-label image into a boolean foreground mask "
        "(labels 2 mask), with optional label ID filtering or 1-px inner boundaries."
    ),
    func=segment_ops.labels_to_mask,
)
def _raw_labels_to_mask(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"mask": segment_ops.labels_to_mask(inputs["labels"], params)}


class PatchifyParams(BaseModel):
    """Parameters of the raw ``segment.patchify`` op."""

    patch_size: int = Field(256, ge=1, description="Square patch side (px)")
    overlap: int = Field(64, ge=0, description="Overlap between adjacent patches (px)")


@register(
    "segment.patchify",
    params_model=PatchifyParams,
    inputs={"image": "array"},
    outputs={"patches": "array", "grid": "json"},
    shard=None,
    description="Split an image into overlapping patches (with stitching geometry).",
    func=segment_ops.patchify,
)
def _raw_patchify(inputs: dict[str, Any], params: PatchifyParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    patches, grid = segment_ops.patchify(inputs["image"], params.patch_size, params.overlap)
    return {"patches": patches, "grid": _patch_grid_to_json(grid)}


class UnpatchifyParams(BaseModel):
    """Parameters of the raw ``segment.unpatchify`` op."""

    mode: Literal["weighted", "mean", "max", "min"] = Field(
        "weighted", description="Patch merge mode"
    )


@register(
    "segment.unpatchify",
    params_model=UnpatchifyParams,
    inputs={"patches": "array", "grid": "json"},
    outputs={"image": "array"},
    shard=None,
    description="Stitch patches back into an image.",
    func=segment_ops.unpatchify,
)
def _raw_unpatchify(inputs: dict[str, Any], params: UnpatchifyParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    grid = _patch_grid_from_json(inputs["grid"])
    return {"image": segment_ops.unpatchify(inputs["patches"], grid, mode=params.mode)}


class GridParams(BaseModel):
    """Parameters of the raw ``segment.build_patch_grid`` op."""

    image_shape: tuple[int, int] = Field(description="(h, w) of the unpadded image")
    patch_size: int = Field(256, ge=1, description="Square patch side (px)")
    overlap: int = Field(64, ge=0, description="Overlap between adjacent patches (px)")


@register(
    "segment.build_patch_grid",
    params_model=GridParams,
    inputs={},
    outputs={"grid": "json"},
    shard=None,
    description="Compute the deterministic patch-stitching grid of an image shape.",
    func=segment_ops.build_patch_grid,
)
def _raw_build_patch_grid(inputs: dict[str, Any], params: GridParams, ctx: StepContext) -> dict[str, Any]:
    del inputs, ctx
    grid = segment_ops.build_patch_grid(tuple(params.image_shape), params.patch_size, params.overlap)
    return {"grid": _patch_grid_to_json(grid)}


class NameParams(BaseModel):
    """Single-name parameter (segmenter registry lookups)."""

    name: str = Field(description="Registered segmenter name")


@register(
    "segment.register_segmenter",
    params_model=NameParams,
    inputs={},
    outputs={"status": "json"},
    shard=None,
    description=(
        "Register an AI segmentation backend by name. Not executable through a "
        "JSON pipeline (callables cannot cross the JSON boundary); registered "
        "for schema completeness."
    ),
    func=segment_ops.register_segmenter,
)
def _raw_register_segmenter(inputs: dict[str, Any], params: NameParams, ctx: StepContext) -> dict[str, Any]:
    del inputs, ctx
    raise RuntimeError(
        "segment.register_segmenter cannot run inside a JSON pipeline: AI "
        "segmenter callables must be registered from Python via "
        "momia3.ops.register_segmenter"
    )


@register(
    "segment.get_segmenter",
    params_model=NameParams,
    inputs={},
    outputs={"info": "json"},
    shard=None,
    description="Look up a registered AI segmentation backend by name.",
    func=segment_ops.get_segmenter,
)
def _raw_get_segmenter(inputs: dict[str, Any], params: NameParams, ctx: StepContext) -> dict[str, Any]:
    del inputs, ctx
    registered = params.name in segment_ops.SEGMENTERS
    info: dict[str, Any] = {"name": params.name, "registered": registered, "type": None}
    if registered:
        info["type"] = type(segment_ops.SEGMENTERS[params.name]).__name__
    return {"info": info}


# ---------------------------------------------------------------------------
# raw-op registrations — measure
# ---------------------------------------------------------------------------


class CellsRawParams(BaseModel):
    """Parameters of the raw ``measure.labels_to_cells`` op."""

    fov_id: int = Field(0, ge=0, description="FOV id encoded into cell_key")
    frame: int = Field(0, ge=0, description="Frame index encoded into cell_key")
    pixel_microns: float = Field(1.0, gt=0, description="Physical pixel size (um)")
    channel: str = Field("phase", description="Intensity channel name")
    include_intensity: bool = Field(
        True, description="Add the per-channel intensity cluster columns"
    )


@register(
    "measure.labels_to_cells",
    params_model=CellsRawParams,
    inputs={"labels": "array", "image": "array?"},
    outputs={"cells": "table:cells"},
    shard="frame",
    description="Measure one frame's instance labels into a canonical cells table.",
    func=measure_ops.labels_to_cells,
)
def _raw_labels_to_cells(inputs: dict[str, Any], params: CellsRawParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    intensity = None
    if params.include_intensity and inputs.get("image") is not None:
        intensity = {params.channel: inputs["image"]}
    table = measure_ops.labels_to_cells(
        inputs["labels"],
        params.fov_id,
        params.frame,
        intensity=intensity,
        pixel_microns=params.pixel_microns,
    )
    return {"cells": table}


class PrefixParams(BaseModel):
    """Parameters of the raw ``measure.intensity_stats`` op."""

    prefix: str = Field("ch0", description="Channel name prefix of the output keys")


@register(
    "measure.intensity_stats",
    params_model=PrefixParams,
    inputs={"labels": "array", "image": "array"},
    outputs={"stats": "json"},
    shard="frame",
    description="Vectorized per-cell intensity statistics of one channel.",
    func=measure_ops.intensity_stats,
)
def _raw_intensity_stats(inputs: dict[str, Any], params: PrefixParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    stats = measure_ops.intensity_stats(inputs["labels"], inputs["image"], params.prefix)
    return {"stats": _jsonable(stats)}


class HaralickParams(BaseModel):
    """Parameters of the raw ``measure.texture_haralick`` op."""

    levels: int = Field(64, ge=2, description="Gray levels for quantization")
    distances: tuple[int, ...] = Field((1,), description="GLCM distances (px)")
    angles: tuple[float, ...] = Field(
        (0.0, float(np.pi / 4), float(np.pi / 2), float(3 * np.pi / 4)),
        description="GLCM angles (rad)",
    )


@register(
    "measure.texture_haralick",
    params_model=HaralickParams,
    inputs={"labels": "array", "image": "array"},
    outputs={"features": "json"},
    shard="frame",
    description="Per-cell Haralick texture features (CellProfiler analogue).",
    func=measure_ops.texture_haralick,
)
def _raw_texture_haralick(inputs: dict[str, Any], params: HaralickParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    features = measure_ops.texture_haralick(
        inputs["labels"],
        inputs["image"],
        levels=params.levels,
        distances=params.distances,
        angles=params.angles,
    )
    return {"features": _jsonable(features)}


class LbpParams(BaseModel):
    """Parameters of the raw ``measure.texture_lbp`` op."""

    P: int = Field(8, ge=1, description="Number of circularly symmetric neighbors")
    R: float = Field(1.0, gt=0, description="Radius of the sampling circle (px)")


@register(
    "measure.texture_lbp",
    params_model=LbpParams,
    inputs={"labels": "array", "image": "array"},
    outputs={"features": "json"},
    shard="frame",
    description="Per-cell uniform-LBP histogram features.",
    func=measure_ops.texture_lbp,
)
def _raw_texture_lbp(inputs: dict[str, Any], params: LbpParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    features = measure_ops.texture_lbp(inputs["labels"], inputs["image"], P=params.P, R=params.R)
    return {"features": _jsonable(features)}


class EmptyParams(BaseModel):
    """Parameterless operation."""


@register(
    "measure.add_features",
    params_model=EmptyParams,
    inputs={"cells": "table", "features": "json"},
    outputs={"cells": "table"},
    shard=None,
    description="Append per-cell feature columns to a cells table.",
    func=measure_ops.add_features,
)
def _raw_add_features(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    return {"cells": measure_ops.add_features(inputs["cells"], dict(inputs["features"]))}


@register(
    "measure.image_qc",
    params_model=measure_ops.ImageQCParams,
    inputs={"image": "array"},
    outputs={"qc": "json"},
    shard="frame",
    tier="advanced",
    description=(
        "Fast frame-level focus/contrast/noise QC metrics: blur_effect (Numba 50x), "
        "shannon_entropy (quantized), is_low_contrast, dynamic_range, and snr_est."
    ),
    func=measure_ops.image_qc,
)
def _raw_image_qc(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"qc": measure_ops.image_qc(inputs["image"], params)}


# ---------------------------------------------------------------------------
# raw-op registrations — outline / midline
# ---------------------------------------------------------------------------


@register(
    "outline.extract_outlines",
    params_model=OutlineParams,
    inputs={"labels": "array", "intensity": "array?"},
    outputs={"outlines": "json"},
    shard="frame",
    description="Sub-pixel closed outlines of every labelled instance of one frame.",
    func=outline_ops.extract_outlines,
)
def _raw_extract_outlines(inputs: dict[str, Any], params: OutlineParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    outlines = outline_ops.extract_outlines(
        inputs["labels"], inputs.get("intensity"), _merged_params(params)
    )
    return {"outlines": _outlines_to_json(outlines)}


class CurvatureParams(BaseModel):
    """Parameters of the raw ``outline.curvature_features`` op."""

    window: int = Field(3, ge=1, description="Bend-angle half-window (samples)")


@register(
    "outline.curvature_features",
    params_model=CurvatureParams,
    inputs={"outline": "json"},
    outputs={"curvature": "json"},
    shard=None,
    description="Windowed bend-angle statistics of one closed outline.",
    func=outline_ops.curvature_features,
)
def _raw_curvature_features(inputs: dict[str, Any], params: CurvatureParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    ring = np.column_stack([inputs["outline"]["x"], inputs["outline"]["y"]])
    return {"curvature": outline_ops.curvature_features(ring, window=params.window)}


class CurvatureSpectrumParams(BaseModel):
    """Parameters of the raw ``outline.curvature_spectrum`` op."""

    n_samples: int = Field(128, ge=16, description="Fixed arc-length resampling grid points")
    n_harmonics: int = Field(16, ge=1, description="Number of curvature Fourier harmonics")
    sigma_fine: float = Field(0.012, ge=0.0, description="Fine cyclic Gaussian band (cycles)")
    sigma_mid: float = Field(0.03, gt=0.0, description="Midscale cyclic Gaussian band (cycles)")
    sigma_coarse: float = Field(0.08, gt=0.0, description="Coarse cyclic Gaussian band (cycles)")
    include_unsigned: bool = Field(True, description="Include unsigned curvature harmonics")


class ResampleEquidistantParams(BaseModel):
    """Parameters of ``outline.resample_equidistant``."""

    n_samples: int = Field(128, ge=16, description="Fixed arc-length grid points")


def _rings_list_from_outlines(raw: Any) -> list[np.ndarray]:
    """Normalize either label->ring dict or list-of-ring-dicts into [(N, 2), ...]."""
    if isinstance(raw, Mapping):
        return list(_outlines_from_json(raw).values())
    return [np.column_stack([r["x"], r["y"]]).astype(np.float64) for r in raw]


@register(
    "outline.resample_equidistant",
    params_model=ResampleEquidistantParams,
    inputs={"outlines": "json"},
    outputs={"resampled": "json"},
    shard=None,
    description="Resample closed outlines onto fixed-length equidistant arc-length grids.",
    func=outline_ops.resample_equidistant,
)
def _raw_resample_equidistant(
    inputs: dict[str, Any], params: ResampleEquidistantParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    rings_in = _rings_list_from_outlines(inputs["outlines"])
    rings, perims, valid = outline_ops.resample_equidistant(
        rings_in, n_samples=params.n_samples
    )
    return {
        "resampled": {
            "rings": _jsonable(rings),
            "perimeters": _jsonable(perims),
            "valid": _jsonable(valid),
        }
    }


@register(
    "outline.curvature_shape_descriptors",
    params_model=CurvatureSpectrumParams,
    inputs={"outlines": "json"},
    outputs={"descriptors": "json"},
    shard=None,
    description=(
        "Fast InShaDe replacement: batch multi-scale signed curvature shape descriptors "
        "and geometric invariants (bending energy, roughness, mirror symmetry, harmonic spectra)."
    ),
    func=outline_ops.curvature_shape_descriptors,
)
def _raw_curvature_shape_descriptors(
    inputs: dict[str, Any], params: CurvatureSpectrumParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    rings_in = _rings_list_from_outlines(inputs["outlines"])
    feats, names = outline_ops.curvature_shape_descriptors(
        rings_in,
        n_samples=params.n_samples,
        n_harmonics=params.n_harmonics,
        sigma_fine=params.sigma_fine,
        sigma_mid=params.sigma_mid,
        sigma_coarse=params.sigma_coarse,
        include_unsigned=params.include_unsigned,
    )
    return {"descriptors": {"features": _jsonable(feats), "feature_names": list(names)}}


@register(
    "outline.curvature_spectrum",
    params_model=CurvatureSpectrumParams,
    inputs={"outline": "json"},
    outputs={"spectrum": "json"},
    shard=None,
    description=(
        "Multi-scale signed curvature spectrum + bending energy, roughness, and "
        "FFT mirror symmetry invariants for one closed outline."
    ),
    func=outline_ops.curvature_spectrum,
)
def _raw_curvature_spectrum(
    inputs: dict[str, Any], params: CurvatureSpectrumParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    ring = np.column_stack([inputs["outline"]["x"], inputs["outline"]["y"]])
    return {
        "spectrum": outline_ops.curvature_spectrum(
            ring,
            n_samples=params.n_samples,
            n_harmonics=params.n_harmonics,
            sigma_fine=params.sigma_fine,
            sigma_mid=params.sigma_mid,
            sigma_coarse=params.sigma_coarse,
            include_unsigned=params.include_unsigned,
        )
    }


class EfdParams(BaseModel):
    """Parameters of the raw ``outline.elliptic_fourier`` op."""

    n_harmonics: int = Field(10, ge=1, description="Number of harmonics")


@register(
    "outline.ellipse_deviation",
    params_model=EmptyParams,
    inputs={"outline": "json"},
    outputs={"value": "json"},
    shard=None,
    description="Mean relative deviation of one outline from its best-fit ellipse.",
    func=outline_ops.ellipse_deviation,
)
def _raw_ellipse_deviation(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    ring = np.column_stack([inputs["outline"]["x"], inputs["outline"]["y"]])
    return {"value": float(outline_ops.ellipse_deviation(ring))}


@register(
    "outline.chord_sagitta_ratio",
    params_model=EmptyParams,
    inputs={"outline": "json"},
    outputs={"value": "json"},
    shard=None,
    description="Max chord-midpoint sagitta of one outline, normalized by width.",
    func=outline_ops.chord_sagitta_ratio,
)
def _raw_chord_sagitta_ratio(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    ring = np.column_stack([inputs["outline"]["x"], inputs["outline"]["y"]])
    return {"value": float(outline_ops.chord_sagitta_ratio(ring))}


@register(
    "outline.shape_descriptors",
    params_model=EmptyParams,
    inputs={"outline": "json"},
    outputs={"shape": "json"},
    shard=None,
    description="Simple-shape descriptors (ellipse_dev, sagitta_ratio) of one outline.",
    func=outline_ops.shape_descriptors,
)
def _raw_shape_descriptors(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    ring = np.column_stack([inputs["outline"]["x"], inputs["outline"]["y"]])
    return {"shape": outline_ops.shape_descriptors(ring)}


@register(
    "outline.elliptic_fourier",
    params_model=EfdParams,
    inputs={"outline": "json"},
    outputs={"coefficients": "array"},
    shard=None,
    description="Kuhl-Giardina-normalized elliptic Fourier descriptors of an outline.",
    func=outline_ops.elliptic_fourier,
)
def _raw_elliptic_fourier(inputs: dict[str, Any], params: EfdParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    ring = np.column_stack([inputs["outline"]["x"], inputs["outline"]["y"]])
    return {"coefficients": outline_ops.elliptic_fourier(ring, n_harmonics=params.n_harmonics)}


@register(
    "outline.fill_cells_geometry",
    params_model=EmptyParams,
    inputs={"cells": "table", "outlines": "json"},
    outputs={"cells": "table"},
    shard=None,
    description="Write outline geometry and curvature scalars into a cells table.",
    func=outline_ops.fill_cells_geometry,
    provides_columns=("outline", "perimeter_um", "bending_energy"),
)
def _raw_fill_cells_geometry(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    outlines = _outlines_from_json(inputs["outlines"])
    return {"cells": outline_ops.fill_cells_geometry(inputs["cells"], outlines)}


@register(
    "midline.extract_midlines",
    params_model=MidlineParams,
    inputs={"labels": "array", "outlines": "json?"},
    outputs={"midlines": "json"},
    shard="frame",
    description="Midlines, poles and width profiles of every labelled instance of one frame.",
    func=midline_ops.extract_midlines,
)
def _raw_extract_midlines(inputs: dict[str, Any], params: MidlineParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    outlines = _outlines_from_json(inputs["outlines"]) if inputs.get("outlines") else None
    params_dict = _merged_params(params, exclude=("pixel_microns",))
    pixel_microns = params.pixel_microns if params.pixel_microns is not None else 0.065
    results = midline_ops.extract_midlines(
        inputs["labels"], outlines, params_dict, pixel_microns=pixel_microns
    )
    return {"midlines": _midlines_to_json(results)}


@register(
    "midline.fill_cells_midline",
    params_model=EmptyParams,
    inputs={"cells": "table", "midlines": "json"},
    outputs={"cells": "table"},
    shard=None,
    description="Write midline geometry and scalars into a cells table.",
    func=midline_ops.fill_cells_midline,
)
def _raw_fill_cells_midline(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    results = _midlines_from_json(inputs["midlines"])
    return {"cells": midline_ops.fill_cells_midline(inputs["cells"], results)}


# ---------------------------------------------------------------------------
# raw-op registrations — characterize
# ---------------------------------------------------------------------------


class DemographicParams(BaseModel):
    """Parameters of the raw ``characterize.demographic_projection`` op."""

    n_l: int = Field(64, ge=1, description="Samples along the midline")
    n_d: int = Field(16, ge=1, description="Samples across the cell width")


@register(
    "characterize.demographic_projection",
    params_model=DemographicParams,
    inputs={"cells": "table:cells", "image": "array", "labels": "array"},
    outputs={"projections": "json"},
    shard="frame",
    description="Resample channel intensities into normalized per-cell (l, d) coordinates.",
    func=characterize_ops.demographic_projection,
)
def _raw_demographic_projection(inputs: dict[str, Any], params: DemographicParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    projections = characterize_ops.demographic_projection(
        inputs["cells"], inputs["image"], inputs["labels"], n_l=params.n_l, n_d=params.n_d
    )
    return {"projections": _jsonable(projections)}


@register(
    "characterize.growth_stats",
    params_model=EmptyParams,
    inputs={"tracks": "table:tracks", "cells": "table:cells"},
    outputs={"growth": "json"},
    shard=None,
    description="Per-track growth dynamics plus the population adder/sizer summary.",
    func=characterize_ops.growth_stats,
)
def _raw_growth_stats(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    return {"growth": _jsonable(characterize_ops.growth_stats(inputs["tracks"], inputs["cells"]))}


class SeptumParams(BaseModel):
    """Parameters of the raw ``characterize.detect_septum`` op."""

    min_prominence: float = Field(
        0.05, gt=0, description="Minimum prominence of the width dip (same unit as the profile)"
    )


@register(
    "characterize.detect_septum",
    params_model=SeptumParams,
    inputs={"width_profile": "json"},
    outputs={"septum_pos": "json"},
    shard=None,
    description="Locate a septum as the deepest width dip along the midline.",
    func=characterize_ops.detect_septum,
)
def _raw_detect_septum(inputs: dict[str, Any], params: SeptumParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    pos = characterize_ops.detect_septum(inputs["width_profile"], params.min_prominence)
    return {"septum_pos": {"septum_pos": pos}}


@register(
    "characterize.orientation_coherence",
    params_model=EmptyParams,
    inputs={"labels": "array", "cells": "table:cells"},
    outputs={"coherence": "json"},
    shard="frame",
    description="Local nematic order parameter of cell major axes of one frame.",
    func=characterize_ops.orientation_coherence,
)
def _raw_orientation_coherence(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    value = characterize_ops.orientation_coherence(inputs["labels"], inputs["cells"])
    return {"coherence": {"coherence": float(value)}}


@register(
    "characterize.find_puncta",
    params_model=characterize_ops.PunctaParams,
    inputs={"image": "array", "mask": "array?"},
    outputs={"puncta": "array"},
    shard="frame",
    description="Subpixel point-source (FISH puncta) detection in one channel.",
    func=characterize_ops.find_puncta,
)
def _raw_find_puncta(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"puncta": characterize_ops.find_puncta(inputs["image"], inputs.get("mask"), params)}


@register(
    "characterize.assign_pole_age",
    params_model=EmptyParams,
    inputs={"cells": "table:cells", "edges": "table:edges"},
    outputs={"cells": "table"},
    shard=None,
    description=(
        "Pole-age inheritance across continue/division lineage edges; appends "
        "pole1_age/pole2_age int columns (-1 = unknown) to the cells table."
    ),
    func=characterize_ops.assign_pole_age,
)
def _raw_assign_pole_age(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    return {"cells": characterize_ops.assign_pole_age(inputs["cells"], inputs["edges"])}


@register(
    "characterize.track_demographic_mean",
    params_model=EmptyParams,
    inputs={"projections": "json", "cells": "table:cells"},
    outputs={"means": "table"},
    shard=None,
    description=(
        "Per-track mean of demographic_projection maps; rows of track_id, "
        "n_cells and the flattened mean map."
    ),
    func=characterize_ops.track_demographic_mean,
)
def _raw_track_demographic_mean(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    projections = {
        int(cell_key): np.asarray(proj, dtype=np.float32)
        for cell_key, proj in inputs["projections"].items()
    }
    return {"means": characterize_ops.track_demographic_mean(projections, inputs["cells"])}


class ShapeSpaceParams(BaseModel):
    """Parameters of the raw ``characterize.efd_shape_space`` op."""

    n_harmonics: int = Field(10, ge=1, description="EFD harmonics per outline")
    n_components: int = Field(3, ge=1, description="PCA components to keep")


@register(
    "characterize.efd_shape_space",
    params_model=ShapeSpaceParams,
    inputs={"cells": "table:cells"},
    outputs={"cells": "table", "pca": "json"},
    shard=None,
    description=(
        "PCA shape space over elliptic Fourier descriptors of the per-cell "
        "outlines; appends efd_pc1..n float columns (null without outlines)."
    ),
    func=characterize_ops.efd_shape_space,
    requires_columns=("outline",),
    provides_columns=("efd_pc1", "efd_pc2", "efd_pc3"),
)
def _raw_efd_shape_space(inputs: dict[str, Any], params: ShapeSpaceParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    table, info = characterize_ops.efd_shape_space(
        inputs["cells"],
        n_harmonics=params.n_harmonics,
        n_components=params.n_components,
    )
    return {"cells": table, "pca": _jsonable(info)}


class CurvatureShapeSpaceParams(BaseModel):
    """Parameters of ``characterize.curvature_shape_space``."""

    n_samples: int = Field(128, ge=16, description="Fixed arc-length resampling grid points")
    n_harmonics: int = Field(16, ge=1, description="Number of curvature Fourier harmonics")
    n_components: int = Field(3, ge=1, description="PCA components to keep (curv_pc1..n)")
    sigma_fine: float = Field(0.012, ge=0.0, description="Fine cyclic Gaussian band (cycles)")
    sigma_mid: float = Field(0.03, gt=0.0, description="Midscale cyclic Gaussian band (cycles)")
    sigma_coarse: float = Field(0.08, gt=0.0, description="Coarse cyclic Gaussian band (cycles)")
    include_unsigned: bool = Field(True, description="Include unsigned curvature harmonics")
    append_scalars: bool = Field(
        True, description="Append bending_energy, contour_roughness, mirror_symmetry, etc."
    )


@register(
    "characterize.curvature_shape_space",
    params_model=CurvatureShapeSpaceParams,
    inputs={"cells": "table:cells"},
    outputs={"cells": "table", "pca": "json"},
    shard=None,
    description=(
        "Fast InShaDe replacement: vectorized multi-scale signed curvature PCA shape space "
        "& contour invariants (bending_energy, contour_roughness, mirror_symmetry, curv_pc1..n)."
    ),
    func=characterize_ops.curvature_shape_space,
    provenance={
        "algorithm": "Multi-scale signed curvature Fourier spectrum and contour invariants",
        "implementation": "momia3 vectorized equidistant resampling + batch rfft",
    },
    requires_columns=("outline",),
    provides_columns=(
        "bending_energy",
        "contour_roughness",
        "mirror_symmetry",
        "curv_pc1",
        "curv_pc2",
        "curv_pc3",
    ),
)
def _raw_curvature_shape_space(
    inputs: dict[str, Any], params: CurvatureShapeSpaceParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    table, info = characterize_ops.curvature_shape_space(
        inputs["cells"],
        n_samples=params.n_samples,
        n_harmonics=params.n_harmonics,
        n_components=params.n_components,
        sigma_fine=params.sigma_fine,
        sigma_mid=params.sigma_mid,
        sigma_coarse=params.sigma_coarse,
        include_unsigned=params.include_unsigned,
        append_scalars=params.append_scalars,
    )
    return {"cells": table, "pca": _jsonable(info)}


@register(
    "characterize.contact_metrics",
    params_model=EmptyParams,
    inputs={"labels": "array", "cells": "table:cells"},
    outputs={"cells": "table"},
    shard="frame",
    description=(
        "Shared-boundary contact fraction and shared-boundary-weighted "
        "neighbour alignment of one frame; appends contact_fraction and "
        "mean_neighbor_alignment float columns."
    ),
    func=characterize_ops.contact_metrics,
)
def _raw_contact_metrics(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    return {"cells": characterize_ops.contact_metrics(inputs["labels"], inputs["cells"])}


# ---------------------------------------------------------------------------
# raw-op registrations — track
# ---------------------------------------------------------------------------


@register(
    "track.overlap_matrix",
    params_model=EmptyParams,
    inputs={"labels_t": "array", "labels_t1": "array"},
    outputs={"overlap": "json"},
    shard=None,
    description="Shared-pixel counts between two instance-label frames (COO JSON).",
    func=track_ops.overlap_matrix,
)
def _raw_overlap_matrix(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    return {"overlap": _overlap_to_json(track_ops.overlap_matrix(inputs["labels_t"], inputs["labels_t1"]))}


@register(
    "track.link_frames",
    params_model=track_ops.LinkParams,
    inputs={"cells_t": "json", "cells_t1": "json", "overlap": "json"},
    outputs={"edges": "json"},
    shard=None,
    description="Link one frame pair into lineage edge records (LAP + division detection).",
    func=track_ops.link_frames,
)
def _raw_link_frames(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    overlap = _overlap_from_json(inputs["overlap"])
    edges = track_ops.link_frames(inputs["cells_t"], inputs["cells_t1"], overlap, params)
    return {"edges": _jsonable(edges)}


@register(
    "track.link_timelapse",
    params_model=track_ops.TrackParams,
    inputs={"labels": "array", "cells": "table:cells?"},
    outputs={"edges": "table:edges", "tracks": "table:tracks"},
    shard="fov",
    description="Link a (t, y, x) labels stack into edges and tracks tables.",
    func=track_ops.link_timelapse,
)
def _raw_link_timelapse(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    edges, tracks = track_ops.link_timelapse(inputs["labels"], inputs.get("cells"), params)
    return {"edges": edges, "tracks": tracks}


@register(
    "track.refine_lineage",
    params_model=track_ops.RefineParams,
    inputs={"labels": "array", "edges": "table:edges"},
    outputs={"edges": "table:edges"},
    shard="fov",
    description="Correct spurious convergence events by re-splitting suspect cells.",
    func=track_ops.refine_lineage,
)
def _raw_refine_lineage(inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
    del ctx
    return {"edges": track_ops.refine_lineage(inputs["labels"], inputs["edges"], None, params)}


@register(
    "track.ctc_metrics",
    params_model=EmptyParams,
    inputs={
        "pred_edges": "json",
        "pred_labels": "array",
        "truth_edges": "json",
        "truth_labels": "array",
    },
    outputs={"metrics": "json"},
    shard=None,
    description="Lightweight Cell-Tracking-Challenge-style benchmark scores.",
    func=track_ops.ctc_metrics,
)
def _raw_ctc_metrics(inputs: dict[str, Any], params: EmptyParams, ctx: StepContext) -> dict[str, Any]:
    del params, ctx
    metrics = track_ops.ctc_metrics(
        inputs["pred_edges"],
        inputs["pred_labels"],
        inputs["truth_edges"],
        inputs["truth_labels"],
    )
    return {"metrics": _jsonable(metrics)}


# ---------------------------------------------------------------------------
# chain step: measure.intensity_moments_append
# ---------------------------------------------------------------------------


class IntensityMomentsAppendParams(BaseModel):
    """Parameters of the measure.intensity_moments_append step."""

    channel: str | None = Field(
        None, description="Intensity channel; None uses the first store channel"
    )
    stats: tuple[
        Literal["median", "cv", "skewness", "kurtosis", "entropy"], ...
    ] = ("median", "cv", "skewness", "kurtosis")


@register(
    "measure.intensity_moments_append",
    params_model=IntensityMomentsAppendParams,
    inputs={"experiment": "store", "cells": "table:cells"},
    outputs={"cells": "table:cells"},
    shard=None,
    description=(
        "Append per-cell median/CV/skewness/kurtosis/entropy columns to the "
        "cells table (one channel at a time)."
    ),
    func=measure_ops.intensity_moments,
)
def run_intensity_moments_append(
    inputs: dict[str, Any],
    params: IntensityMomentsAppendParams,
    ctx: StepContext,
) -> dict[str, Any]:
    """Runner of measure.intensity_moments_append.

    Moments whose ``{channel}_{stat}`` column already exists (e.g. the
    canonical ``cv``/``skewness``/``kurtosis`` cluster) are left untouched.
    """
    del ctx
    store = ExperimentStore.open(Path(inputs["experiment"]), mode="r")
    channel = params.channel or store.channels[0]
    table = inputs["cells"]
    if not isinstance(table, pa.Table):
        table = table.to_arrow()
    stats = tuple(params.stats)
    existing = set(table.column_names)
    stats = tuple(s for s in stats if f"{channel}_{s}" not in existing)
    row_of_key = _row_index_by_cell_key(table)
    features = {
        f"{channel}_{stat}": np.full(table.num_rows, np.nan, dtype=np.float32)
        for stat in stats
    }
    for fov_id, t in _frame_pairs(table):
        labels = store.get_labels_frame(fov_id, t)
        image = store.get_frame(fov_id, channel, t)
        moments = measure_ops.intensity_moments(
            labels, image, prefix=channel, stats=stats
        )
        label_ids = np.unique(labels)
        label_ids = label_ids[label_ids > 0]
        frame_keys = _keys.encode_keys(fov_id, t, label_ids.astype(np.int64))
        rows = _rows_for_keys(row_of_key, frame_keys)
        ok = rows >= 0
        for stat in stats:
            features[f"{channel}_{stat}"][rows[ok]] = moments[f"{channel}_{stat}"][ok]
    return {"cells": measure_ops.add_features(table, features)}


# ---------------------------------------------------------------------------
# chain step: measure.colocalization_append
# ---------------------------------------------------------------------------


class ColocalizationAppendParams(BaseModel):
    """Parameters of the measure.colocalization_append step."""

    channel_a: str | None = Field(None, description="First intensity channel")
    channel_b: str | None = Field(None, description="Second intensity channel")
    threshold_a: float = Field(0.0, ge=0.0, description="Threshold for Manders A denominator")
    threshold_b: float = Field(0.0, ge=0.0, description="Threshold for Manders B denominator")


@register(
    "measure.colocalization_append",
    params_model=ColocalizationAppendParams,
    inputs={"experiment": "store", "cells": "table:cells"},
    outputs={"cells": "table:cells"},
    shard=None,
    description=(
        "Append per-cell Pearson/Spearman/Manders/overlap columns for two "
        "channels to the cells table."
    ),
    func=measure_ops.colocalization,
)
def run_colocalization_append(
    inputs: dict[str, Any], params: ColocalizationAppendParams, ctx: StepContext
) -> dict[str, Any]:
    """Runner of measure.colocalization_append."""
    del ctx
    store = ExperimentStore.open(Path(inputs["experiment"]), mode="r")
    channel_a = params.channel_a or store.channels[0]
    channel_b = params.channel_b or store.channels[1]
    table = inputs["cells"]
    if not isinstance(table, pa.Table):
        table = table.to_arrow()
    row_of_key = _row_index_by_cell_key(table)
    keys = [
        f"{channel_a}_{channel_b}_pearson",
        f"{channel_a}_{channel_b}_spearman",
        f"{channel_a}_{channel_b}_manders_a",
        f"{channel_a}_{channel_b}_manders_b",
        f"{channel_a}_{channel_b}_overlap",
    ]
    features = {
        key: np.full(table.num_rows, np.nan, dtype=np.float32) for key in keys
    }
    for fov_id, t in _frame_pairs(table):
        labels = store.get_labels_frame(fov_id, t)
        a = store.get_frame(fov_id, channel_a, t)
        b = store.get_frame(fov_id, channel_b, t)
        result = measure_ops.colocalization(
            labels, a, b,
            prefix_a=channel_a, prefix_b=channel_b,
            threshold_a=params.threshold_a, threshold_b=params.threshold_b,
        )
        label_ids = np.unique(labels)
        label_ids = label_ids[label_ids > 0]
        frame_keys = _keys.encode_keys(fov_id, t, label_ids.astype(np.int64))
        rows = _rows_for_keys(row_of_key, frame_keys)
        ok = rows >= 0
        for key in keys:
            features[key][rows[ok]] = result[key][ok]
    return {"cells": measure_ops.add_features(table, features)}


class IntensityMomentsRawParams(BaseModel):
    """Parameters of the raw measure.intensity_moments op."""

    prefix: str = Field("ch0", description="Channel prefix of the output keys")
    stats: tuple[
        Literal["median", "cv", "skewness", "kurtosis", "entropy"], ...
    ] = ("median", "cv", "skewness", "kurtosis")


@register(
    "measure.intensity_moments",
    params_model=IntensityMomentsRawParams,
    inputs={"labels": "array", "image": "array"},
    outputs={"moments": "json"},
    shard="frame",
    description="Per-cell median/CV/skewness/kurtosis/entropy of one channel.",
    func=measure_ops.intensity_moments,
)
def _raw_intensity_moments(
    inputs: dict[str, Any], params: IntensityMomentsRawParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    moments = measure_ops.intensity_moments(
        inputs["labels"], inputs["image"], prefix=params.prefix, stats=tuple(params.stats)
    )
    return {"moments": _jsonable(moments)}


class ColocalizationRawParams(BaseModel):
    """Parameters of the raw measure.colocalization op."""

    prefix_a: str = Field("A", description="First channel prefix")
    prefix_b: str = Field("B", description="Second channel prefix")
    threshold_a: float = Field(0.0, ge=0.0, description="Channel A threshold for Manders")
    threshold_b: float = Field(0.0, ge=0.0, description="Channel B threshold for Manders")


@register(
    "measure.colocalization",
    params_model=ColocalizationRawParams,
    inputs={"labels": "array", "image_a": "array", "image_b": "array"},
    outputs={"colocalization": "json"},
    shard="frame",
    description="Per-cell Pearson/Spearman/Manders/overlap colocalization of two channels.",
    func=measure_ops.colocalization,
    provenance={
        "algorithm": "per-cell colocalization coefficients",
        "sources": "CellProfiler MeasureColocalization; Manders et al. 1993; Pearson/Spearman",
        "retrieved_at": "2026-10-23T23:59:00+08:00",
        "implementation": "momia3 vectorized label sums + bbox-local rankdata",
        "notes": "Manders thresholds are independent per channel; degenerate cells return NaN.",
    },
)
def _raw_colocalization(inputs: dict[str, Any], params: ColocalizationRawParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    result = measure_ops.colocalization(
        inputs["labels"], inputs["image_a"], inputs["image_b"],
        prefix_a=params.prefix_a, prefix_b=params.prefix_b,
        threshold_a=params.threshold_a, threshold_b=params.threshold_b,
    )
    return {"colocalization": _jsonable(result)}


class MidlineProfilesFillParams(BaseModel):
    """Parameters of the characterize.midline_profiles step."""

    channel: str | None = Field(
        None, description="Intensity channel; None uses the first store channel"
    )
    n_points: int = Field(64, ge=2, description="Arc-length samples per profile")
    mode: Literal["mean", "max"] = Field("mean", description="Lateral aggregation")
    n_lateral: int = Field(5, ge=1, description="Samples across the cell width")


@register(
    "characterize.midline_profiles",
    params_model=MidlineProfilesFillParams,
    inputs={"experiment": "store", "cells": "table:cells"},
    outputs={"cells": "table:cells"},
    shard=None,
    description=(
        "Append one fixed-length fluorescence profile column per channel to "
        "the cells table by sampling along each stored midline."
    ),
    func=characterize_ops.midline_profile,
)
def run_midline_profiles(
    inputs: dict[str, Any],
    params: MidlineProfilesFillParams,
    ctx: StepContext,
) -> dict[str, Any]:
    """Runner of characterize.midline_profiles."""
    del ctx
    store = ExperimentStore.open(Path(inputs["experiment"]), mode="r")
    channel = params.channel or store.channels[0]
    table = inputs["cells"]
    if not isinstance(table, pa.Table):
        table = table.to_arrow()
    column = f"{channel}_midline_profile"
    if column in table.column_names:
        raise ValueError(f"column {column!r} already exists in the cells table")
    row_of_key = _row_index_by_cell_key(table)
    keys_np = table.column("cell_key").to_numpy(zero_copy_only=False).astype(np.uint64)
    fov_ids, frames, _labels = _keys.decode_keys(keys_np)
    # Group rows by (fov, frame) once (O(N log N)); no per-frame full-table
    # boolean mask is built.
    group = (fov_ids.astype(np.int64) << 20) | frames.astype(np.int64)
    order = np.argsort(group, kind="stable")
    sorted_group = group[order]
    profiles: dict[int, np.ndarray] = {}
    for g in np.unique(sorted_group):
        lo = int(np.searchsorted(sorted_group, g, side="left"))
        hi = int(np.searchsorted(sorted_group, g, side="right"))
        rows = order[lo:hi]
        fov_id = int(fov_ids[rows[0]])
        t = int(frames[rows[0]])
        labels = store.get_labels_frame(fov_id, t)
        image = store.get_frame(fov_id, channel, t)
        subset = table.take(pa.array(rows.astype(np.int64)))
        result = characterize_ops.midline_profile(
            subset,
            image,
            labels,
            n_points=params.n_points,
            mode=params.mode,
            n_lateral=params.n_lateral,
            pixel_microns=store.pixel_microns,
        )
        profiles.update(result)
    values: list[list[float] | None] = [None] * table.num_rows
    for key, prof in profiles.items():
        i = row_of_key.get(int(key))
        if i is not None:
            values[i] = np.asarray(prof, dtype=np.float32).tolist()
    table = table.append_column(column, pa.array(values, type=pa.list_(pa.float32())))
    return {"cells": table}


# ---------------------------------------------------------------------------
# chain step: characterize.demographic_maps
# ---------------------------------------------------------------------------


class MidlineProfileRawParams(BaseModel):
    """Parameters of the raw characterize.midline_profile op."""

    n_points: int = Field(64, ge=2, description="Arc-length samples per profile")
    mode: Literal["mean", "max"] = Field("mean", description="Lateral aggregation")
    n_lateral: int = Field(5, ge=1, description="Samples across the cell width")
    pixel_microns: float = Field(1.0, gt=0, description="Pixel size for width conversion")


@register(
    "characterize.midline_profile",
    params_model=MidlineProfileRawParams,
    inputs={"cells": "table", "image": "array", "labels": "array"},
    outputs={"profiles": "json"},
    shard="frame",
    description="Fixed-length fluorescence profiles sampled along cell midlines.",
    func=characterize_ops.midline_profile,
)
def _raw_midline_profile(
    inputs: dict[str, Any], params: MidlineProfileRawParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    profiles = characterize_ops.midline_profile(
        inputs["cells"],
        inputs["image"],
        inputs["labels"],
        n_points=params.n_points,
        mode=params.mode,
        n_lateral=params.n_lateral,
        pixel_microns=params.pixel_microns,
    )
    return {"profiles": _jsonable(profiles)}


class OutlineProfileRawParams(BaseModel):
    """Parameters of the raw characterize.outline_profile op."""

    n_points: int = Field(128, ge=8, description="Arc-length samples along the closed outline")
    mode: Literal["mean", "max"] = Field("mean", description="Lateral band aggregation")
    band_px: float = Field(1.0, ge=0.0, description="Symmetric sampling band around the outline (px)")
    n_lateral: int = Field(5, ge=1, description="Samples across the outline band")
    align_to: Literal["pole1", "pole2", "none"] = Field(
        "pole1", description="Roll the closed ring so index 0 is nearest a midline endpoint"
    )


@register(
    "characterize.outline_profile",
    params_model=OutlineProfileRawParams,
    inputs={"cells": "table", "image": "array", "labels": "array"},
    outputs={"profiles": "json"},
    shard="frame",
    description="Fixed-length intensity profiles sampled along the closed membrane outline.",
    func=characterize_ops.outline_profile,
    provenance={
        "algorithm": "closed-loop outline intensity profile",
        "sources": (
            "CellProfiler MeasureObjectIntensityDistribution; "
            "MicrobeJ/Oufti membrane fluorescence profiles; "
            "Fourier descriptor boundary sampling"
        ),
        "retrieved_at": "2026-10-23T23:59:00+08:00",
        "implementation": "momia3 pure Python / NumPy / SciPy",
        "notes": "By default the closed ring is rolled so profile index 0 is "
                 "the outline point nearest pole1; align_to='pole2' or 'none' "
                 "can be selected explicitly. Use boundary_fourier for phase-invariant harmonics.",
    },
)
def _raw_outline_profile(
    inputs: dict[str, Any], params: OutlineProfileRawParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    profiles = characterize_ops.outline_profile(
        inputs["cells"],
        inputs["image"],
        inputs["labels"],
        n_points=params.n_points,
        mode=params.mode,
        band_px=params.band_px,
        n_lateral=params.n_lateral,
        align_to=params.align_to,
    )
    return {"profiles": _jsonable(profiles)}


class DemographMatrixParams(BaseModel):
    """Parameters of the raw ``characterize.demograph_matrix`` op."""

    channels: list[str] | None = Field(
        None, description="Channel subset/order; None uses every demograph column"
    )


@register(
    "characterize.demograph_matrix",
    params_model=DemographMatrixParams,
    inputs={"demograph": "table"},
    outputs={"cell_keys": "array", "matrices": "array"},
    shard=None,
    description="Stack a demographic sidecar into (N, C, n_l, n_d) matrices.",
    func=characterize_ops.demograph_matrix,
)
def _raw_demograph_matrix(inputs: dict[str, Any], params: DemographMatrixParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    keys, matrices = characterize_ops.demograph_matrix(
        inputs["demograph"], channels=params.channels
    )
    return {"cell_keys": keys, "matrices": matrices}


class DemographicMapsRawParams(BaseModel):
    """Parameters of the raw characterize.demographic_maps op."""

    n_l: int = Field(64, ge=2, description="Samples along the midline")
    n_d: int = Field(16, ge=2, description="Samples across the cell width")
    normalize: Literal["none", "zscore", "robust", "quantile"] = Field(
        "none", description="Per-cell matrix normalization"
    )


@register(
    "characterize.demographic_maps",
    params_model=DemographicMapsRawParams,
    inputs={"cells": "table:cells", "image": "array", "labels": "array"},
    outputs={"maps": "json"},
    shard="frame",
    description="Resample one channel into shared normalized per-cell (l, d) matrices.",
    func=characterize_ops.demographic_maps,
)
def _raw_demographic_maps(
    inputs: dict[str, Any], params: DemographicMapsRawParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    maps = characterize_ops.demographic_maps(
        inputs["cells"],
        {"phase": inputs["image"]},
        inputs["labels"],
        n_l=params.n_l,
        n_d=params.n_d,
        normalize=params.normalize,
    )
    return {"maps": _jsonable(maps)}


class MaskQCParams(BaseModel):
    """Parameters of segment.mask_qc and segment.mask_qc_store."""

    min_area: float = Field(10.0, ge=0.0, description="Minimum object area (px)")
    max_area: float | None = Field(None, gt=0.0, description="Maximum object area (px); None disables")
    border_width: int = Field(1, ge=1, description="Border band width for edge-touching detection")
    max_listed: int = Field(20, ge=1, description="Maximum ids listed per issue")


@register(
    "segment.mask_qc",
    params_model=MaskQCParams,
    inputs={"labels": "array"},
    outputs={"report": "json"},
    shard=None,
    description="Quality-control report for an instance-label image or stack.",
    func=segment_ops.mask_qc,
    provenance={
        "algorithm": "label-mask quality control",
        "sources": "momia3 mask-ingress plan; CellProfiler/ImageJ mask QA conventions",
        "retrieved_at": "2026-10-23T23:59:00+08:00",
        "implementation": "momia3 vectorized NumPy",
        "notes": "Checks empty frames, label-id continuity, small/large objects and border touching.",
    },
)
def _raw_mask_qc(inputs: dict[str, Any], params: MaskQCParams, ctx: StepContext) -> dict[str, Any]:
    del ctx
    report = segment_ops.mask_qc(
        inputs["labels"],
        min_area=params.min_area,
        max_area=params.max_area,
        border_width=params.border_width,
        max_listed=params.max_listed,
    )
    return {"report": report}


@register(
    "segment.mask_qc_store",
    params_model=MaskQCParams,
    inputs={"experiment": "store"},
    outputs={"report": "json"},
    shard=None,
    description="Run segment.mask_qc on every FOV labels stack of an experiment store.",
    func=segment_ops.mask_qc,
)
def run_mask_qc_store(
    inputs: dict[str, Any], params: MaskQCParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    store = ExperimentStore.open(Path(inputs["experiment"]), mode="r")
    report = {}
    for fov_id in store.fov_ids:
        labels = np.asarray(store.labels(fov_id)[:])
        report[str(fov_id)] = segment_ops.mask_qc(
            labels,
            min_area=params.min_area,
            max_area=params.max_area,
            border_width=params.border_width,
            max_listed=params.max_listed,
        )
    return {"report": report}


@register(
    "preprocess.illumination_basicpy",
    params_model=basic_ops.BasicPyParams,
    inputs={"stack": "array"},
    outputs={"stack": "array"},
    shard="frame",
    description="BaSiC background/shading correction with the vendored PyTorch implementation.",
    func=basic_ops.basicpy_correct,
    provenance={
        "algorithm": "BaSiC background and shading correction",
        "sources": "Peng et al., Nature Communications 8, 14836 (2017); BaSiCPy https://github.com/peng-lab/BaSiCPy",
        "retrieved_at": "2026-11-13T00:00:00+08:00",
        "implementation": "vendored BaSiCpy_torch under momia3.vendor.basicpy_torch; lazy torch import",
        "notes": "Fits per stack; requires >=2 frames and torch. The simplified fast path remains preprocess.illumination_correct.",
    },
)
def _raw_illumination_basicpy(
    inputs: dict[str, Any], params: basic_ops.BasicPyParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"stack": basic_ops.basicpy_correct(inputs["stack"], params)}


@register(
    "preprocess.dark_correct",
    params_model=preprocess_ops.DarkCorrectionParams,
    inputs={"image": "array", "dark": "array?"},
    outputs={"image": "array"},
    shard="frame",
    description="Subtract a camera dark/bias frame or a robustly estimated offset.",
    func=preprocess_ops.dark_correct,
    provenance={
        "algorithm": "camera dark/bias correction",
        "sources": "standard camera calibration: dark-frame subtraction and border/overscan bias estimation",
        "retrieved_at": "2026-11-13T00:00:00+08:00",
        "implementation": "momia3 numpy/scipy",
        "notes": "Dark frame may be 2-D or (t, y, x); otherwise offset is estimated per frame.",
    },
)
def _raw_dark_correct(
    inputs: dict[str, Any], params: preprocess_ops.DarkCorrectionParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.dark_correct(inputs["image"], params, inputs.get("dark"))}


@register(
    "preprocess.hot_pixel_correct",
    params_model=preprocess_ops.HotPixelParams,
    inputs={"image": "array"},
    outputs={"image": "array"},
    shard="frame",
    description="Replace hot and dead camera pixels with a local median.",
    func=preprocess_ops.hot_pixel_correct,
    provenance={
        "algorithm": "hot/dead pixel detection by local median residual",
        "sources": "standard camera defect correction; robust sigma from median absolute deviation",
        "retrieved_at": "2026-11-13T00:00:00+08:00",
        "implementation": "momia3 numpy/scipy",
        "notes": "Supports hot, dead, or both polarities; absolute or robust-sigma thresholds.",
    },
)
def _raw_hot_pixel_correct(
    inputs: dict[str, Any], params: preprocess_ops.HotPixelParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.hot_pixel_correct(inputs["image"], params)}


@register(
    "preprocess.vignetting_correct",
    params_model=preprocess_ops.VignettingParams,
    inputs={"image": "array", "gain": "array?"},
    outputs={"image": "array"},
    shard="frame",
    description="Correct multiplicative vignetting with a smooth normalized gain surface.",
    func=preprocess_ops.vignetting_correct,
    provenance={
        "algorithm": "flat-field / vignetting correction",
        "sources": "BaSiC (Peng et al., Nat Commun 2017); CIDRE (Smith et al., Nat Methods 2015); standard flat-field calibration",
        "retrieved_at": "2026-11-13T00:00:00+08:00",
        "implementation": "momia3 numpy/scipy with optional supplied gain",
        "notes": "Without a supplied gain, estimates from a stack percentile; single-frame estimation is approximate.",
    },
)
def _raw_vignetting_correct(
    inputs: dict[str, Any], params: preprocess_ops.VignettingParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"image": preprocess_ops.vignetting_correct(inputs["image"], params, inputs.get("gain"))}


# ---------------------------------------------------------------------------
# Track B downstream analytics (GEMATRIA / RodFrame / PCA & UMAP / static plots)
# ---------------------------------------------------------------------------

from momia3.analytics import (
    EmbedParams as _AnalyticsEmbedParams,
    GematriaNmfParams as _AnalyticsGematriaNmfParams,
    LengthLocalizationParams as _AnalyticsLengthLocParams,
    LineageConservationParams as _AnalyticsLineageParams,
    PLOT_REGISTRY as _PLOT_REGISTRY,
    embed_pca_umap as _analytics_embed_pca_umap,
    gematria_nmf as _analytics_gematria_nmf,
    length_binned_localization as _analytics_length_loc,
    lineage_conservation as _analytics_lineage_cons,
    render_selected_plots as _analytics_render_plots,
)


@register(
    "analytics.length_binned_localization",
    params_model=_AnalyticsLengthLocParams,
    inputs={"cells": "table:cells"},
    outputs={"localization": "table"},
    shard=None,
    description=(
        "Bin cells by length and compute septal/polar/diffuse localization fractions "
        "with Wilson 95% confidence intervals."
    ),
    func=_analytics_length_loc,
    requires_columns=("length_um",),
    provides_columns=("septal_frac", "septal_ci_low", "septal_ci_high", "polar_frac"),
)
def _raw_length_binned_localization(
    inputs: dict[str, Any], params: _AnalyticsLengthLocParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"localization": _analytics_length_loc(inputs["cells"], params=params)}


@register(
    "analytics.gematria_nmf",
    params_model=_AnalyticsGematriaNmfParams,
    inputs={"tensors": "array"},
    outputs={"weights": "table", "nmf": "json"},
    shard=None,
    description=(
        "GEMATRIA-style pure-NumPy NMF decomposition over standardized (N, L, D) "
        "RodFrame cell coordinate tensors."
    ),
    func=_analytics_gematria_nmf,
    persistence="product",
    provides_columns=("nmf_0", "nmf_dominant_mode"),
)
def _raw_gematria_nmf(
    inputs: dict[str, Any], params: _AnalyticsGematriaNmfParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    res = _analytics_gematria_nmf(inputs["tensors"], params=params)
    return {
        "weights": res["weights_table"],
        "nmf": {
            "reconstruction_error": res["reconstruction_error"],
            "explained_variance_ratio": res["explained_variance_ratio"],
            "basis_shape": list(res["basis_maps"].shape),
        },
    }


@register(
    "analytics.lineage_conservation",
    params_model=_AnalyticsLineageParams,
    inputs={"cells": "table:cells", "edges": "table:edges"},
    outputs={"metrics": "table", "summary": "json"},
    shard=None,
    description=(
        "Compute mother-daughter and sister-sister trait correlations and division "
        "size homeostasis from cells and lineage edges tables."
    ),
    func=_analytics_lineage_cons,
)
def _raw_lineage_conservation(
    inputs: dict[str, Any], params: _AnalyticsLineageParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    res = _analytics_lineage_cons(inputs["cells"], inputs["edges"], params=params)
    return {"metrics": res["metrics_table"], "summary": res["summary"]}


@register(
    "analytics.embed_pca_umap",
    params_model=_AnalyticsEmbedParams,
    inputs={"cells": "table:cells"},
    outputs={"cells": "table", "embedding_info": "json"},
    shard=None,
    description=(
        "Compute standardized PCA (NumPy SVD) and/or optional UMAP 2D single-cell "
        "embeddings on a cells table."
    ),
    func=_analytics_embed_pca_umap,
    provides_columns=("pca_1", "pca_2"),
)
def _raw_embed_pca_umap(
    inputs: dict[str, Any], params: _AnalyticsEmbedParams, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    df, info = _analytics_embed_pca_umap(inputs["cells"], params=params)
    return {"cells": df, "embedding_info": info}


class RenderPlotsParams(BaseModel):
    """Parameters for one-click standard static plot export (``analytics.render_plots``)."""

    plots: list[str] = Field(
        default_factory=lambda: [
            pid for pid, spec in _PLOT_REGISTRY.items() if spec.default_checked
        ],
        description="Selected plot IDs from PLOT_REGISTRY",
    )
    output_dir: str = Field(
        "",
        description="Target directory for exported figures (blank = <project>/figures or <workspace>/figures)",
    )
    channel: str = Field(
        "",
        description="Optional RodFrame tensor channel name to load from Project derived.zarr",
    )
    fmt: Literal["png", "svg"] = Field("png", description="Output figure format")
    dpi: int = Field(180, ge=72, le=600, description="Output DPI for raster formats")


@register(
    "analytics.render_plots",
    params_model=RenderPlotsParams,
    inputs={"cells": "table:cells?"},
    outputs={"saved_plots": "json"},
    shard=None,
    description="Batch-render selected standard static publication plots (PNG/SVG) in one click.",
    func=_analytics_render_plots,
    persistence="product",
)
def _raw_render_plots(
    inputs: dict[str, Any], params: RenderPlotsParams, ctx: StepContext
) -> dict[str, Any]:
    from momia3.project import Project

    cells_df = inputs.get("cells")
    edges_df = None
    rod_tensors = None
    out_dir = Path(params.output_dir) if params.output_dir.strip() else (ctx.workspace / "figures")

    if ctx.project_path is not None and Project.is_project(ctx.project_path):
        proj = Project.open(ctx.project_path, read_only=True)
        if not params.output_dir.strip():
            out_dir = proj.root / "figures"
        if cells_df is None and any(proj.tables_dir.glob("cells/**/*.parquet")):
            cells_df = proj.scan_cells().collect()
        if any(proj.tables_dir.glob("edges/**/*.parquet")):
            edges_df = proj.scan_edges().collect()
        if params.channel.strip():
            rod_tensors = proj.load_all_rod_tensors(params.channel.strip())

    saved = _analytics_render_plots(
        params.plots,
        output_dir=out_dir,
        cells_df=cells_df,
        edges_df=edges_df,
        rod_tensors=rod_tensors,
        fmt=params.fmt,
        dpi=params.dpi,
    )
    return {"saved_plots": saved}


# ---------------------------------------------------------------------------
# Multi-channel calibration (PICASSO & global drift), FISH ops, unified AI segment
# ---------------------------------------------------------------------------


@register(
    "calibrate.picasso",
    params_model=multichannel_ops.PicassoParams,
    inputs={"images": "array", "mask": "array?"},
    outputs={"images": "array", "matrix": "array"},
    shard="frame",
    tier="advanced",
    channel_role="fluorescence",
    description=(
        "Masked PICASSO blind spectral unmixing: fits a (C, C) unmixing matrix via "
        "mutual-information/correlation minimization and unmixes multi-channel fluorescence."
    ),
    func=multichannel_ops.masked_mosaic_picasso,
)
def _raw_calibrate_picasso(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    unmixed, mat = multichannel_ops.masked_mosaic_picasso(
        inputs["images"], mask=inputs.get("mask"), params=params
    )
    return {"images": unmixed, "matrix": mat}


@register(
    "calibrate.drift_corr_global",
    params_model=multichannel_ops.GlobalDriftParams,
    inputs={"channels": "array"},
    outputs={"channels": "array", "shifts": "json"},
    shard="frame",
    tier="advanced",
    description=(
        "Globally consistent multi-channel registration (chromatic/filter-wheel shift) "
        "via all-pairs phase cross-correlation and confidence-weighted least squares."
    ),
    func=multichannel_ops.drift_corr_global,
)
def _raw_drift_corr_global(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    aligned, shifts = multichannel_ops.drift_corr_global(inputs["channels"], params=params)
    return {"channels": aligned, "shifts": _jsonable(shifts)}


@register(
    "characterize.spot_vs_donut",
    params_model=fish_ops.SpotDonutParams,
    inputs={"image": "array", "spots": "array", "labels": "array?"},
    outputs={"spots_table": "table"},
    shard="frame",
    tier="core",
    channel_role="fluorescence",
    description=(
        "Spot-vs-Donut local aperture photometry for FISH/puncta: computes inner spot "
        "signal, concentric donut background, local SNR, ratio, and QC pass flag."
    ),
    func=fish_ops.spot_vs_donut,
)
def _raw_spot_vs_donut(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    tbl = fish_ops.spot_vs_donut(
        inputs["image"],
        inputs["spots"],
        labels=inputs.get("labels"),
        params=params,
    )
    return {"spots_table": tbl}


@register(
    "characterize.decode_barcodes",
    params_model=fish_ops.BarcodeDecodeParams,
    inputs={"spot_intensities": "array", "codebook": "json"},
    outputs={"barcodes": "table"},
    shard="frame",
    tier="advanced",
    channel_role="fluorescence",
    description=(
        "Hungarian/cosine FISH barcode decoding against a multi-round codebook with "
        "second-best margin QC."
    ),
    func=fish_ops.decode_barcodes_hungarian,
)
def _raw_decode_barcodes(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    tbl = fish_ops.decode_barcodes_hungarian(
        inputs["spot_intensities"],
        inputs["codebook"],
        params=params,
    )
    return {"barcodes": tbl}


@register(
    "segment.ai_segment",
    params_model=segment_ops.AISegmentParams,
    inputs={"image": "array"},
    outputs={"labels": "array"},
    shard="frame",
    tier="core",
    persistence="heavy",
    description=(
        "Unified AI instance segmentation family node supporting Omnipose-Lite "
        "(auto-downloading bact_phase/fluor weights) and Probability U-Net / AttResUNet / DINO-Omni."
    ),
    func=segment_ops.ai_segment,
)
def _raw_ai_segment(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"labels": segment_ops.ai_segment(inputs["image"], params)}


# ---------------------------------------------------------------------------
# P3 #3 Screening & Population Statistics steps (analytics.*)
# ---------------------------------------------------------------------------

from momia3.analytics import screening as _screening_ops  # noqa: E402


def _as_polars_df(table: Any) -> Any:
    import polars as pl

    if isinstance(table, pl.DataFrame):
        return table
    if isinstance(table, pa.Table):
        return pl.from_arrow(table)
    return pl.DataFrame(table)


@register(
    "analytics.remove_outliers_batch",
    params_model=_screening_ops.OutlierBatchParams,
    inputs={"cells": "table"},
    outputs={"cells": "table"},
    shard=None,
    tier="advanced",
    description="Filter or flag per-group single-cell outliers via Robust MAD, Tukey IQR, or Z-score.",
    func=_screening_ops.remove_outliers_batch,
)
def _raw_remove_outliers_batch(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"cells": _screening_ops.remove_outliers_batch(_as_polars_df(inputs["cells"]), params)}


@register(
    "analytics.aggregate_by_group",
    params_model=_screening_ops.AggregateGroupParams,
    inputs={"cells": "table"},
    outputs={"summary": "table"},
    shard=None,
    tier="core",
    persistence="product",
    description="Aggregate single-cell features to well/condition profiles (MEAN, MEDIAN, STD, IQR, CV, SKEW).",
    func=_screening_ops.aggregate_by_group,
)
def _raw_aggregate_by_group(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"summary": _screening_ops.aggregate_by_group(_as_polars_df(inputs["cells"]), params)}


@register(
    "analytics.normalize_batch",
    params_model=_screening_ops.BatchNormParams,
    inputs={"cells": "table"},
    outputs={"cells": "table"},
    shard=None,
    tier="core",
    persistence="product",
    description="Batch/plate normalization: DMSO Robust MAD Z-score, per-batch Z-score, log2 fold-change, or Empirical Bayes ComBat.",
    func=_screening_ops.normalize_batch,
)
def _raw_normalize_batch(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"cells": _screening_ops.normalize_batch(_as_polars_df(inputs["cells"]), params)}


@register(
    "analytics.dose_trajectory_dtw",
    params_model=_screening_ops.DoseDTWParams,
    inputs={"table": "table"},
    outputs={"dtw": "json"},
    shard=None,
    tier="advanced",
    description="Pairwise Numba-accelerated Dynamic Time Warping (DTW) distance matrix across compound dose trajectories.",
    func=_screening_ops.dose_trajectory_dtw,
)
def _raw_dose_trajectory_dtw(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    entities, dist_mat = _screening_ops.dose_trajectory_dtw(_as_polars_df(inputs["table"]), params)
    return {"dtw": {"entities": entities, "distance_matrix": dist_mat.tolist()}}


@register(
    "analytics.rank_effect_sizes",
    params_model=_screening_ops.EffectSizeParams,
    inputs={"cells": "table"},
    outputs={"effects": "table"},
    shard=None,
    tier="core",
    persistence="product",
    description="Rank discriminative features vs control via Cohen's d, Cliff's delta, Mann-Whitney U p-value, and BH-FDR q-value.",
    func=_screening_ops.rank_effect_sizes,
)
def _raw_rank_effect_sizes(
    inputs: dict[str, Any], params: BaseModel, ctx: StepContext
) -> dict[str, Any]:
    del ctx
    return {"effects": _screening_ops.rank_effect_sizes(_as_polars_df(inputs["cells"]), params)}
