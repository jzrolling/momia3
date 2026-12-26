"""Registry adapters for intrinsic geometry, mask position, curvature propagation,
and canonical PCA coordinate operators.

Follows the progressive-disclosure tier guardrail:
- ``core`` (2 high-reuse aggregate operators):
  - ``geometry.intrinsic_fields``
  - ``geometry.mask_position_fields``
- ``advanced`` (3 fine-grained / tabular operators):
  - ``geometry.curvature_propagation``
  - ``geometry.canonical_coordinates``
  - ``geometry.extract_geometry_table``

Strictly headless (no Qt / napari / vispy / torch / matplotlib imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa

from momia3.ops import geometry as geometry_ops
from momia3.pipeline.registry import StepContext, register

_RETRIEVED = "2026-12-21T00:00:00+08:00"

_INTRINSIC_SOURCES = (
    "OmniMOMIA stage1_geometry (W1/W_div); "
    "input_repair_v2 (foreground-constrained MCP_Geometric W4_repaired with topological QC); "
    "geometry_representation_v2 (intracellular geodesic curvature propagation K+/K-)"
)
_POSITION_SOURCES = (
    "OmniMOMIA r1_mask_positions (RELDEPTH, FFT FILL); "
    "r1_div_xy_linear (corner-safe 8-connected sqrt(2) exact Takes-Kosters GEOECC_sqrt2); "
    "r1_xy_origin (midline half-arclength XY_MIDARC); "
    "2D covariance principal-axis canonical frame (u_canon, v_canon)"
)


def _jsonable(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays to JSON-safe Python objects."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float) and not np.isfinite(val):
            return None
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return [_jsonable(v) for v in obj]
    return obj


def _prov(algorithm: str, sources: str, notes: str = "") -> dict[str, str]:
    return {
        "algorithm": algorithm,
        "sources": sources,
        "retrieved_at": _RETRIEVED,
        "implementation": "momia3 pure Python / NumPy / SciPy / scikit-image",
        "notes": notes,
    }


def _decode_outlines(raw: Any) -> dict[int, np.ndarray] | None:
    if raw is None or not isinstance(raw, Mapping):
        return None
    out: dict[int, np.ndarray] = {}
    for k, v in raw.items():
        cid = int(k)
        if isinstance(v, np.ndarray):
            out[cid] = np.asarray(v, dtype=np.float64)
        elif isinstance(v, Mapping) and "x" in v and "y" in v:
            out[cid] = np.column_stack([v["x"], v["y"]]).astype(np.float64)
    return out


def _decode_midlines(raw: Any) -> dict[int, Any] | None:
    if raw is None or not isinstance(raw, Mapping):
        return None
    out: dict[int, Any] = {}
    for k, v in raw.items():
        out[int(k)] = v
    return out


# ---------------------------------------------------------------------------
# Core aggregate operators (tier="core", strictly 2 entries)
# ---------------------------------------------------------------------------


@register(
    "geometry.intrinsic_fields",
    params_model=geometry_ops.IntrinsicFieldsParams,
    inputs={"labels": "array"},
    outputs={"image": "array", "qc": "json"},
    shard="frame",
    description=(
        "Topology-independent intrinsic geometric fields per cell: boundary distance W1, "
        "foreground-constrained axial geodesic W4_repaired (with QC), inward-flow divergence "
        "W_div, and optional propagated curvature K_positive/K_negative; supports dimensionless "
        "cell_scale normalization."
    ),
    func=geometry_ops.intrinsic_fields,
    provenance=_prov(
        "intrinsic cell geometry fields (W1, W4_repaired, W_div, K+/K-)",
        _INTRINSIC_SOURCES,
        notes="Omits legacy 45-deg biased W2_sym/W3_sym; defaults to dimensionless cell_scale.",
    ),
    persistence="ephemeral",
    tier="core",
)
def _run_intrinsic_fields(
    inputs: dict[str, Any],
    params: geometry_ops.IntrinsicFieldsParams,
    ctx: StepContext,
) -> dict[str, Any]:
    del ctx
    res = geometry_ops.intrinsic_fields(inputs["labels"], params)
    return {
        "image": res["image"],
        "qc": _jsonable(res["qc"]),
    }


@register(
    "geometry.mask_position_fields",
    params_model=geometry_ops.MaskPositionFieldsParams,
    inputs={"labels": "array", "intensity": "array?"},
    outputs={"image": "array", "qc": "json"},
    shard="frame",
    description=(
        "Per-cell morphological position fields: relative inscribed-disk depth RELDEPTH, "
        "corner-safe 8-connected sqrt(2) geodesic eccentricity GEOECC_sqrt2, local disk "
        "occupancy FILL, midline half-arclength coordinates XY_MIDARC, and 2D PCA canonical "
        "coordinates (u_canon, v_canon)."
    ),
    func=geometry_ops.mask_position_fields,
    provenance=_prov(
        "mask morphological position fields (RELDEPTH, GEOECC_sqrt2, FILL, XY_MIDARC, u/v_canon)",
        _POSITION_SOURCES,
        notes="Uses exact float64 Takes-Kosters pruned Dijkstra on corner-safe 8-connected sqrt(2) graph.",
    ),
    persistence="ephemeral",
    tier="core",
)
def _run_mask_position_fields(
    inputs: dict[str, Any],
    params: geometry_ops.MaskPositionFieldsParams,
    ctx: StepContext,
) -> dict[str, Any]:
    del ctx
    res = geometry_ops.mask_position_fields(
        inputs["labels"],
        params,
        intensity=inputs.get("intensity"),
    )
    return {
        "image": res["image"],
        "qc": _jsonable(res["qc"]),
    }


# ---------------------------------------------------------------------------
# Advanced fine-grained & tabular operators (tier="advanced", 3 entries)
# ---------------------------------------------------------------------------


@register(
    "geometry.curvature_propagation",
    params_model=geometry_ops.CurvaturePropagationParams,
    inputs={"labels": "array", "outlines": "json?"},
    outputs={"image": "array", "qc": "json"},
    shard="frame",
    description=(
        "Intracellular corner-safe geodesic propagation of signed boundary curvature "
        "into foreground pixels (K_positive, K_negative, K_signed) with dimensionless "
        "cell_scale or raw pixel units."
    ),
    func=geometry_ops.curvature_propagation,
    provenance=_prov(
        "intracellular geodesic boundary curvature propagation",
        _INTRINSIC_SOURCES,
    ),
    persistence="ephemeral",
    tier="advanced",
)
def _run_curvature_propagation(
    inputs: dict[str, Any],
    params: geometry_ops.CurvaturePropagationParams,
    ctx: StepContext,
) -> dict[str, Any]:
    del ctx
    res = geometry_ops.curvature_propagation(
        inputs["labels"],
        params,
        outlines=_decode_outlines(inputs.get("outlines")),
    )
    return {
        "image": res["image"],
        "qc": _jsonable(res["qc"]),
    }


@register(
    "geometry.canonical_coordinates",
    params_model=geometry_ops.CanonicalCoordsParams,
    inputs={"labels": "array", "midlines": "json?", "intensity": "array?"},
    outputs={"image": "array", "qc": "json"},
    shard="frame",
    description=(
        "Per-cell midline half-arclength normalized coordinates (XY_MIDARC) and "
        "rotation-invariant 2D covariance principal-axis canonical coordinates "
        "(u_canon, v_canon) with geometric bend/skew or intensity polarity."
    ),
    func=geometry_ops.canonical_coordinates,
    provenance=_prov(
        "midline half-arclength and PCA canonical coordinates",
        _POSITION_SOURCES,
    ),
    persistence="ephemeral",
    tier="advanced",
)
def _run_canonical_coordinates(
    inputs: dict[str, Any],
    params: geometry_ops.CanonicalCoordsParams,
    ctx: StepContext,
) -> dict[str, Any]:
    del ctx
    res = geometry_ops.canonical_coordinates(
        inputs["labels"],
        params,
        midlines=_decode_midlines(inputs.get("midlines")),
        intensity=inputs.get("intensity"),
    )
    return {
        "image": res["image"],
        "qc": _jsonable(res["qc"]),
    }


@register(
    "geometry.extract_geometry_table",
    params_model=geometry_ops.GeometryTableParams,
    inputs={"labels": "array", "intensity": "array?", "cells": "table?"},
    outputs={"cells": "table"},
    shard="frame",
    description=(
        "Extract per-cell scalar summary table of intrinsic geometric fields (W1, W4_repaired, "
        "W_div, K+/K-), mask position descriptors (RELDEPTH, GEOECC_sqrt2, FILL), and PCA "
        "canonical coordinate metrics; optionally joins onto an upstream cells table."
    ),
    func=geometry_ops.extract_geometry_table,
    provenance=_prov(
        "per-cell intrinsic geometry & position feature table",
        f"{_INTRINSIC_SOURCES}; {_POSITION_SOURCES}",
    ),
    persistence="product",
    provides_columns=(
        "w1_max",
        "w4_repaired_max",
        "w4_valid",
        "reldepth_mean",
        "geoecc_sqrt2_mean",
        "fill_mean",
        "u_canon_span",
        "v_canon_bend",
    ),
    tier="advanced",
)
def _run_extract_geometry_table(
    inputs: dict[str, Any],
    params: geometry_ops.GeometryTableParams,
    ctx: StepContext,
) -> dict[str, Any]:
    del ctx
    table = geometry_ops.extract_geometry_table(
        inputs["labels"],
        params,
        intensity=inputs.get("intensity"),
        cells=inputs.get("cells"),
    )
    if isinstance(table, pl.DataFrame):
        table = table.to_arrow()
    elif not isinstance(table, pa.Table):
        raise TypeError(f"Expected pyarrow.Table or polars.DataFrame, got {type(table).__name__}")
    return {"cells": table}
