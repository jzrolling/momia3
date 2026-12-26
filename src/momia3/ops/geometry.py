"""Topology-independent intrinsic geometry fields, mask position descriptors,
intracellular curvature propagation, and canonical PCA coordinates.

All operators in this module are pure, headless (Qt/napari/vispy/torch-free)
functions operating on 2D binary cell masks or 2D instance label images:

1. **Intrinsic geometric fields** (:func:`compute_intrinsic_fields`,
   :func:`intrinsic_fields`):
   - ``W1`` — Gaussian-smoothed Euclidean distance transform from the cell boundary.
   - ``W4_repaired`` — Foreground-constrained axial/radial geodesic distance
     using :class:`skimage.graph.MCP_Geometric` with strict topological QC
     diagnostics (single component, hole-free, foreground-projected centroid
     and endpoints); supports ``scale_mode`` in ``{"cell_scale", "global_px",
     "raw_px"}`` for cross-magnification dimensionless reproducibility.
   - ``W_div`` — Divergence of the smoothed inward distance-gradient unit flow
     field (symmetric-normalized scalar topology map; omits legacy 45-deg
     rotation-biased ``W2_sym``/``W3_sym``).
   - Optional ``K_positive``, ``K_negative`` — Intracellular geodesic
     propagation of signed boundary curvature.

2. **Mask morphological position fields & canonical coordinates**
   (:func:`compute_mask_position_fields`, :func:`mask_position_fields`):
   - ``RELDEPTH`` — Relative maximal inscribed-disk depth in ``(0, 1]``.
   - ``GEOECC_sqrt2`` — Corner-safe 8-connected ``sqrt(2)`` geodesic
     eccentricity computed exactly in float64 via Takes-Kosters lower/upper
     bound pruned Dijkstra (replaces Manhattan-step eccentricity).
   - ``FILL`` — Local adaptive-radius disk occupancy fraction via FFT
     convolution.
   - ``XY_MIDARC_row``, ``XY_MIDARC_col`` — RMS-radius-normalized coordinates
     anchored at the ordered midline half-arclength midpoint.
   - ``u_canon``, ``v_canon`` — Rotation-invariant 2D covariance principal-axis
     canonical coordinates with geometric bend/skew (and optional intensity)
     sign canonicalization.

3. **Dedicated fine-grained & tabular operators**:
   - :func:`compute_curvature_propagation`, :func:`curvature_propagation`
   - :func:`compute_midline_arc_origin`, :func:`compute_canonical_uv`,
     :func:`canonical_coordinates`
   - :func:`extract_geometry_table`

Coordinate convention:
- Image/mask arrays use NumPy ``(row, col)`` = ``(y, x)`` indexing.
- Outline and midline polylines follow the rest of ``momia3``: ``(N, 2)``
  arrays of ``(x, y)`` pixel coordinates (``x = col``, ``y = row``).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Literal, Mapping

import numpy as np
import polars as pl
import pyarrow as pa
from pydantic import BaseModel, Field
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage import measure, morphology
from skimage.graph import MCP_Geometric

from momia3.ops import midline as midline_ops
from momia3.ops import outline as outline_ops
from momia3.ops._batch import FrameBatch

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MAX_LENGTH_PX",
    "DEFAULT_MAX_RADIUS_PX",
    "CanonicalCoordsParams",
    "CurvaturePropagationParams",
    "GeometryTableParams",
    "IntrinsicFieldsParams",
    "MaskPositionFieldsParams",
    "build_corner_safe_graph",
    "canonical_coordinates",
    "compute_boundary_curvature",
    "compute_canonical_uv",
    "compute_curvature_propagation",
    "compute_geoecc_sqrt2",
    "compute_intrinsic_fields",
    "compute_mask_position_fields",
    "compute_midline_arc_origin",
    "compute_w4_repaired",
    "curvature_propagation",
    "extract_geometry_table",
    "intrinsic_fields",
    "mask_position_fields",
    "propagate_boundary_curvature",
]

DEFAULT_MAX_RADIUS_PX: float = 50.0
DEFAULT_MAX_LENGTH_PX: float = 200.0
_SQRT2: float = math.sqrt(2.0)
_PRUNE_TOL: float = 1e-9
_EPS: float = 1e-12
_NEIGHBOR_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Pydantic parameter models (all fields provide valid defaults for DAG catalog)
# ---------------------------------------------------------------------------


class IntrinsicFieldsParams(BaseModel):
    """Parameters of :func:`compute_intrinsic_fields` and :func:`intrinsic_fields`."""

    scale_mode: Literal["cell_scale", "global_px", "raw_px"] = Field(
        "cell_scale",
        description=(
            "Scaling mode for W1, W4_repaired, and optional curvature: "
            "'cell_scale' (dimensionless per-cell normalization for cross-magnification stability), "
            "'global_px' (fixed pixel constants MAX_RADIUS/MAX_LENGTH clipped to [0, 1]), "
            "or 'raw_px' (unscaled pixel units)"
        ),
    )
    w4_mode: Literal["repaired", "legacy"] = Field(
        "repaired",
        description=(
            "Axial geodesic W4 algorithm: 'repaired' (strict foreground-constrained "
            "MCP_Geometric with topological QC) or 'legacy' (permissive multi-endpoint blend)"
        ),
    )
    smooth_sigma: float = Field(
        2.0, ge=0.0, description="Gaussian smoothing sigma for boundary distance W1 (px)"
    )
    flow_smooth_sigma: float = Field(
        1.5, ge=0.0, description="Gaussian smoothing sigma for inward gradient flow (px)"
    )
    div_smooth_sigma: float = Field(
        0.8, ge=0.0, description="Gaussian smoothing sigma for flow divergence W_div (px)"
    )
    max_radius_px: float = Field(
        DEFAULT_MAX_RADIUS_PX,
        gt=0.0,
        description="Global radius constant (px) for W1 when scale_mode='global_px'",
    )
    max_length_px: float = Field(
        DEFAULT_MAX_LENGTH_PX,
        gt=0.0,
        description="Global axial length constant (px) for W4 when scale_mode='global_px'",
    )
    include_curvature: bool = Field(
        False,
        description="Also compute intracellular propagated boundary curvature fields K_positive and K_negative",
    )
    curvature_step_px: float = Field(
        1.0, gt=0.0, description="Boundary arc-length knot spacing for curvature (px)"
    )
    curvature_outline_sigma: float = Field(
        1.5, ge=0.0, description="Periodic outline Gaussian smoothing sigma for curvature (px)"
    )
    curvature_sigma: float = Field(
        2.0, ge=0.0, description="Signed boundary curvature Gaussian smoothing sigma (px)"
    )
    curvature_boundary_sigma: float = Field(
        4.0, gt=0.0, description="Geodesic Gaussian propagation kernel width along boundary (px)"
    )
    curvature_decay_px: float = Field(
        5.0, gt=0.0, description="Intracellular depth decay length for curvature propagation (px)"
    )
    curvature_max_snap_px: float = Field(
        2.5, gt=0.0, description="Maximum allowed distance from outline to foreground inner rim (px)"
    )
    pad: int = Field(
        10, ge=1, description="Zero-padding applied around each cell bounding box (px)"
    )
    field: Literal["W1", "W4_repaired", "W_div", "K_positive", "K_negative"] = Field(
        "W1",
        description="Primary 2D field channel materialized for single-image DAG / GUI preview",
    )


class MaskPositionFieldsParams(BaseModel):
    """Parameters of :func:`compute_mask_position_fields` and :func:`mask_position_fields`."""

    fill_radius_factor: float = Field(
        1.5, gt=0.0, description="Disk radius factor relative to max EDT for local FILL fraction"
    )
    fill_min_radius: int = Field(
        2, ge=1, description="Minimum disk radius (px) for local FILL fraction"
    )
    include_midarc: bool = Field(
        True,
        description="Compute midline half-arclength normalized coordinates (XY_MIDARC_row, XY_MIDARC_col)",
    )
    include_canonical_uv: bool = Field(
        True,
        description="Compute 2D covariance principal-axis canonical coordinates (u_canon, v_canon)",
    )
    bend_threshold: float = Field(
        0.03,
        ge=0.0,
        description="Minimum bend projection |b_v| to canonicalize short-axis v sign from mask curvature",
    )
    pad: int = Field(
        4, ge=1, description="Zero-padding around each cell bounding box for midline/outline extraction (px)"
    )
    field: Literal[
        "RELDEPTH",
        "GEOECC_sqrt2",
        "FILL",
        "XY_MIDARC_row",
        "XY_MIDARC_col",
        "u_canon",
        "v_canon",
    ] = Field(
        "GEOECC_sqrt2",
        description="Primary 2D field channel materialized for single-image DAG / GUI preview",
    )


class CurvaturePropagationParams(BaseModel):
    """Parameters of :func:`compute_curvature_propagation` and :func:`curvature_propagation`."""

    step_px: float = Field(1.0, gt=0.0, description="Boundary arc-length sampling step (px)")
    outline_sigma: float = Field(
        1.5, ge=0.0, description="Periodic outline Gaussian smoothing sigma (px)"
    )
    curvature_sigma: float = Field(
        2.0, ge=0.0, description="Signed boundary curvature Gaussian smoothing sigma (px)"
    )
    boundary_sigma: float = Field(
        4.0, gt=0.0, description="Geodesic Gaussian propagation kernel sigma along boundary (px)"
    )
    decay_px: float = Field(
        5.0, gt=0.0, description="Intracellular depth decay sigma (px)"
    )
    max_snap_px: float = Field(
        2.5, gt=0.0, description="Maximum allowed outline-to-inner-rim snap distance (px)"
    )
    scale_mode: Literal["cell_scale", "raw_px"] = Field(
        "cell_scale",
        description="Curvature scale: 'cell_scale' (dimensionless kappa * rms_radius) or 'raw_px' (px^-1)",
    )
    pad: int = Field(4, ge=1, description="Zero-padding around each cell bounding box (px)")
    channel: Literal["K_positive", "K_negative", "K_signed"] = Field(
        "K_positive",
        description="Primary curvature field channel materialized for single-image DAG / GUI preview",
    )


class CanonicalCoordsParams(BaseModel):
    """Parameters of :func:`canonical_coordinates`."""

    origin_mode: Literal["midarc", "centroid"] = Field(
        "midarc",
        description=(
            "Origin for normalized coordinates: 'midarc' (midline half-arclength midpoint with "
            "centroid fallback for round/branched cells) or 'centroid' (area centroid)"
        ),
    )
    bend_threshold: float = Field(
        0.03,
        ge=0.0,
        description="Minimum bend projection |b_v| for geometric short-axis sign canonicalization",
    )
    pad: int = Field(4, ge=1, description="Zero-padding around each cell bounding box (px)")
    component: Literal["u_canon", "v_canon", "XY_MIDARC_row", "XY_MIDARC_col"] = Field(
        "u_canon",
        description="Primary 2D coordinate channel materialized for single-image DAG / GUI preview",
    )


class GeometryTableParams(BaseModel):
    """Parameters of :func:`extract_geometry_table`."""

    scale_mode: Literal["cell_scale", "global_px", "raw_px"] = Field(
        "cell_scale",
        description="Scaling mode for W1, W4_repaired, and propagated curvature",
    )
    w4_mode: Literal["repaired", "legacy"] = Field(
        "repaired",
        description="Axial geodesic W4 algorithm ('repaired' or 'legacy')",
    )
    include_curvature: bool = Field(
        True, description="Include propagated boundary curvature summary columns (K_positive/K_negative)"
    )
    include_canonical_uv: bool = Field(
        True, description="Include midline half-arc and PCA canonical frame summary columns"
    )
    fill_radius_factor: float = Field(
        1.5, gt=0.0, description="Disk radius factor relative to max EDT for local FILL fraction"
    )
    fill_min_radius: int = Field(2, ge=1, description="Minimum disk radius (px) for FILL")
    bend_threshold: float = Field(
        0.03, ge=0.0, description="Bend threshold for canonical short-axis sign disambiguation"
    )
    pad: int = Field(10, ge=1, description="Zero-padding around each cell bounding box (px)")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _as_bool_mask(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D mask array, got shape {arr.shape}")
    return arr > 0


def _rms_radius_from_rc(rc: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(centroid_rc, scale)`` where ``scale = max(1.0, rms_radius)``."""
    pts = np.asarray(rc, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(2, dtype=np.float64), 1.0
    center = pts.mean(axis=0)
    rms = float(np.sqrt(np.mean(np.sum((pts - center) ** 2, axis=1))))
    return center, max(1.0, rms)


def _norm_sym(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.asarray(field, dtype=np.float64).copy()
    vals = out[mask]
    if vals.size == 0:
        out[:] = 0.0
        return out
    absmax = float(max(abs(float(vals.min())), abs(float(vals.max()))))
    if absmax > _EPS:
        out = out / absmax
    else:
        out[:] = 0.0
    out[~mask] = 0.0
    return out


def _boundary_distance(mask: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    w1 = ndimage.distance_transform_edt(mask)
    if sigma > 0.0:
        w1 = ndimage.gaussian_filter(w1, sigma=float(sigma))
    w1[~mask] = 0.0
    return w1


def _raw_flow(w1: np.ndarray, mask: np.ndarray, sigma: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    if w1.shape[0] < 2 or w1.shape[1] < 2:
        zeros = np.zeros_like(w1, dtype=np.float64)
        return zeros, zeros.copy()
    grad_y, grad_x = np.gradient(w1)
    fx, fy = -grad_x, -grad_y
    mag = np.sqrt(fx * fx + fy * fy) + 1e-10
    fx, fy = fx / mag, fy / mag
    bg = ~mask
    fx[bg] = 0.0
    fy[bg] = 0.0
    if sigma > 0.0:
        fx = ndimage.gaussian_filter(fx, sigma=float(sigma))
        fy = ndimage.gaussian_filter(fy, sigma=float(sigma))
        mag = np.sqrt(fx * fx + fy * fy) + 1e-10
        fx, fy = fx / mag, fy / mag
        fx[bg] = 0.0
        fy[bg] = 0.0
    return fx, fy


def _divergence(
    fx: np.ndarray, fy: np.ndarray, mask: np.ndarray, sigma: float = 0.8
) -> np.ndarray:
    if fx.shape[0] < 2 or fx.shape[1] < 2:
        return np.zeros_like(fx, dtype=np.float64)
    dfx_dx = np.gradient(fx, axis=1)
    dfy_dy = np.gradient(fy, axis=0)
    div = dfx_dx + dfy_dy
    if sigma > 0.0:
        div = ndimage.gaussian_filter(div, sigma=float(sigma))
    div[~mask] = 0.0
    return div


def _skeleton_endpoint_coords(skel: np.ndarray) -> np.ndarray:
    """Return row-major ``(K, 2)`` coordinates of degree-1 pixels in ``skel``."""
    if not np.any(skel):
        return np.empty((0, 2), dtype=np.int64)
    deg = ndimage.convolve(skel.astype(np.uint8), _NEIGHBOR_KERNEL, mode="constant", cval=0)
    return np.argwhere(skel & (deg == 1))


def _get_robust_endpoints(mask: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Extract pruned skeleton endpoints using the verified morphological pipeline."""
    filled = ndimage.binary_fill_holes(mask)
    smoothed_float = ndimage.gaussian_filter(filled.astype(np.float64), sigma=1.5)
    smoothed = smoothed_float > 0.5
    smoothed = morphology.opening(smoothed, footprint=morphology.disk(3))
    smoothed = morphology.closing(smoothed, footprint=morphology.disk(4))
    smoothed = morphology.opening(smoothed, footprint=morphology.disk(3))
    if int(smoothed.sum()) < max(5, int(filled.sum() * 0.1)):
        smoothed = filled
    skel = morphology.skeletonize(smoothed)
    orig_ep_arr = _skeleton_endpoint_coords(skel)
    if len(orig_ep_arr) <= 2:
        return [(int(y), int(x)) for y, x in orig_ep_arr], skel

    w1_max = float(ndimage.distance_transform_edt(mask).max())
    prune_depth = max(3, int(w1_max * 1.5))

    pruned = skel.copy()
    for _ in range(prune_depth):
        curr_ep = _skeleton_endpoint_coords(pruned)
        if len(curr_ep) <= 2:
            break
        pruned[curr_ep[:, 0], curr_ep[:, 1]] = False

    labeled_skel = measure.label(pruned, connectivity=2)
    for region in measure.regionprops(labeled_skel):
        if region.area < prune_depth:
            pruned[region.coords[:, 0], region.coords[:, 1]] = False

    pruned_ep = _skeleton_endpoint_coords(pruned)
    if len(pruned_ep) > 0 and len(orig_ep_arr) > 0:
        final_endpoints: list[tuple[int, int]] = []
        for py, px in pruned_ep:
            dists = np.sum((orig_ep_arr - np.array([py, px])) ** 2, axis=1)
            best = orig_ep_arr[int(np.argmin(dists))]
            final_endpoints.append((int(best[0]), int(best[1])))
        unique_ep = sorted(set(final_endpoints))
    else:
        unique_ep = sorted({(int(y), int(x)) for y, x in orig_ep_arr})
    return unique_ep, skel


def _mcp_foreground_geodesic(mask: np.ndarray, seeds: np.ndarray | list[tuple[int, int]]) -> np.ndarray:
    """Foreground-only geodesic distance in pixel units via ``MCP_Geometric``."""
    seed_arr = np.asarray(seeds, dtype=np.int64).reshape(-1, 2)
    if len(seed_arr) == 0 or (seed_arr < 0).any() or (seed_arr >= mask.shape).any():
        raise ValueError("invalid_geodesic_seed_coordinates")
    if not mask[seed_arr[:, 0], seed_arr[:, 1]].all():
        raise ValueError("background_geodesic_seed")
    cost = np.where(mask, 1.0, np.inf)
    dist, _ = MCP_Geometric(cost, fully_connected=True).find_costs(seed_arr.tolist())
    if not np.isfinite(dist[mask]).all():
        raise ValueError("unreachable_foreground")
    dist[~mask] = 0.0
    return dist


def _project_seed_to_foreground(mask: np.ndarray, point_rc: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return foreground seed coordinate(s) for ``point_rc`` plus ``was_background`` flag."""
    seed = np.rint(point_rc).astype(np.int64)
    in_bounds = bool(0 <= seed[0] < mask.shape[0] and 0 <= seed[1] < mask.shape[1])
    if in_bounds and bool(mask[seed[0], seed[1]]):
        return seed[None, :], False
    fg = np.argwhere(mask)
    d2 = np.sum((fg - point_rc) ** 2, axis=1)
    nearest = fg[np.isclose(d2, d2.min(), rtol=0.0, atol=1e-10)]
    return nearest, True


# ---------------------------------------------------------------------------
# Corner-safe 8-connected sqrt(2) foreground graph & exact GEOECC_sqrt2
# ---------------------------------------------------------------------------


def build_corner_safe_graph(rc: np.ndarray):
    """Build corner-safe 8-connected foreground CSR graph with ``1.0`` / ``sqrt(2)`` weights.

    Orthogonal neighbors have edge weight ``1.0``. Diagonal neighbors have edge
    weight ``sqrt(2)`` and are included ONLY when both shared orthogonal
    neighbors are foreground pixels (preventing diagonal jumps across exterior
    corners or thin background slits).
    """
    pts = np.asarray(rc, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        raise ValueError("rc must be a non-empty (N, 2) integer array")
    n = len(pts)
    loc = pts - pts.min(axis=0) + 1
    h = int(loc[:, 0].max()) + 2
    w = int(loc[:, 1].max()) + 2
    mask = np.zeros((h, w), dtype=bool)
    mask[loc[:, 0], loc[:, 1]] = True
    ids = np.full((h, w), -1, dtype=np.int64)
    ids[loc[:, 0], loc[:, 1]] = np.arange(n, dtype=np.int64)

    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        nr = loc[:, 0] + dr
        nc = loc[:, 1] + dc
        keep = mask[nr, nc]
        if dr and dc:
            keep = keep & mask[nr, loc[:, 1]] & mask[loc[:, 0], nc]
        idx_i = np.flatnonzero(keep)
        if idx_i.size == 0:
            continue
        idx_j = ids[nr[idx_i], nc[idx_i]]
        weight = _SQRT2 if (dr and dc) else 1.0
        w_arr = np.full(idx_i.size, weight, dtype=np.float64)
        src_list.extend([idx_i, idx_j])
        dst_list.extend([idx_j, idx_i])
        w_list.extend([w_arr, w_arr])

    if not src_list:
        return coo_matrix((n, n), dtype=np.float64).tocsr()
    return coo_matrix(
        (np.concatenate(w_list), (np.concatenate(src_list), np.concatenate(dst_list))),
        shape=(n, n),
        dtype=np.float64,
    ).tocsr()


def _exact_eccentricity_component(sub_graph) -> tuple[np.ndarray, float, int]:
    """Exact float64 geodesic eccentricity on a connected CSR graph via Takes-Kosters pruning."""
    n = sub_graph.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64), 0.0, 0

    lower = np.zeros(n, dtype=np.float64)
    upper = np.full(n, np.inf, dtype=np.float64)
    done = np.zeros(n, dtype=bool)

    calls = 0
    pick_high = True
    pivot = 0
    while True:
        dist = dijkstra(sub_graph, directed=False, indices=pivot)
        calls += 1
        ecc_v = float(dist.max())
        lower[pivot] = ecc_v
        upper[pivot] = ecc_v
        done[pivot] = True

        # Exact triangle-inequality bounds:
        #   ecc(u) >= d(u, v)
        #   ecc(u) >= ecc(v) - d(u, v)
        #   ecc(u) <= d(u, v) + ecc(v)
        lower = np.maximum(lower, np.maximum(dist, ecc_v - dist))
        upper = np.minimum(upper, dist + ecc_v)
        done = done | ((upper - lower) <= _PRUNE_TOL)

        if done.all():
            break
        rem = np.flatnonzero(~done)
        if pick_high:
            pivot = int(rem[int(np.argmax(upper[rem]))])
        else:
            pivot = int(rem[int(np.argmin(lower[rem]))])
        pick_high = not pick_high

    ecc = 0.5 * (lower + upper)
    max_ecc = float(ecc.max())
    if max_ecc <= 0.0:
        return np.zeros(n, dtype=np.float64), 0.0, calls
    return ecc / max_ecc, max_ecc, calls


def compute_geoecc_sqrt2(
    mask_or_rc: np.ndarray,
    *,
    as_coords: bool | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute corner-safe ``sqrt(2)`` normalized geodesic eccentricity.

    Parameters
    ----------
    mask_or_rc : numpy.ndarray
        Either a 2D binary mask (returns a 2D float32 map with ``0`` on
        background) or an ``(N, 2)`` integer array of foreground ``(row, col)``
        coordinates (returns a 1D float32 array of length ``N``).
    as_coords : bool, optional
        Explicitly disambiguate whether ``mask_or_rc`` is an ``(N, 2)`` list of
        ``(row, col)`` foreground coordinates (``True``) or a 2D binary mask
        (``False``). When ``None`` (default), integer non-bool ``(N, 2)`` arrays
        are treated as coordinates unless they contain only ``{0, 1}`` values
        with ``N == 2`` or ``N > 4`` (which cannot be unique binary coordinates
        and therefore denote a 2D binary mask).

    Returns
    -------
    values : numpy.ndarray
        Float32 normalized eccentricity in ``[0, 1]`` matching input layout.
    info : dict
        Diagnostics: ``n_components``, ``max_diameter_px``, ``dijkstra_calls``,
        ``n_pixels``.
    """
    arr = np.asarray(mask_or_rc)
    if as_coords is not None:
        is_rc = bool(as_coords)
        if is_rc and (arr.ndim != 2 or arr.shape[1] != 2):
            raise ValueError(f"Expected (N, 2) coordinate array, got shape {arr.shape}")
    else:
        is_int_pairs = (
            arr.ndim == 2
            and arr.shape[1] == 2
            and np.issubdtype(arr.dtype, np.integer)
            and arr.dtype != np.bool_
        )
        if is_int_pairs:
            is_binary_vals = arr.size > 0 and int(arr.min()) >= 0 and int(arr.max()) <= 1
            is_rc = not (is_binary_vals and (arr.shape[0] == 2 or arr.shape[0] > 4))
        else:
            is_rc = False
    if is_rc:
        rc = arr.astype(np.int64, copy=False)
        mask_shape: tuple[int, int] | None = None
    else:
        mask = _as_bool_mask(arr)
        mask_shape = mask.shape
        rc = np.argwhere(mask)

    n = len(rc)
    if n == 0:
        out_empty = (
            np.zeros(mask_shape, dtype=np.float32)
            if mask_shape is not None
            else np.empty(0, dtype=np.float32)
        )
        return out_empty, {
            "n_components": 0,
            "max_diameter_px": 0.0,
            "dijkstra_calls": 0,
            "n_pixels": 0,
        }
    if n == 1:
        vals = np.zeros(1, dtype=np.float32)
        if mask_shape is not None:
            out_2d = np.zeros(mask_shape, dtype=np.float32)
            out_2d[rc[0, 0], rc[0, 1]] = 0.0
            return out_2d, {
                "n_components": 1,
                "max_diameter_px": 0.0,
                "dijkstra_calls": 0,
                "n_pixels": 1,
            }
        return vals, {
            "n_components": 1,
            "max_diameter_px": 0.0,
            "dijkstra_calls": 0,
            "n_pixels": 1,
        }

    graph = build_corner_safe_graph(rc)
    n_comp, comp_labels = connected_components(graph, directed=False)
    if n_comp == 1:
        norm_ecc, max_diam, total_calls = _exact_eccentricity_component(graph)
        vals = norm_ecc.astype(np.float32)
    else:
        out_vec = np.zeros(n, dtype=np.float64)
        total_calls = 0
        max_diam = 0.0
        for comp_id in range(n_comp):
            idx = np.flatnonzero(comp_labels == comp_id)
            if idx.size <= 1:
                out_vec[idx] = 0.0
                continue
            sub = graph[idx][:, idx]
            sub_ecc, sub_max, sub_calls = _exact_eccentricity_component(sub)
            out_vec[idx] = sub_ecc
            total_calls += sub_calls
            max_diam = max(max_diam, sub_max)
        vals = out_vec.astype(np.float32)

    info = {
        "n_components": int(n_comp),
        "max_diameter_px": float(max_diam),
        "dijkstra_calls": int(total_calls),
        "n_pixels": int(n),
    }
    if mask_shape is not None:
        out_2d = np.zeros(mask_shape, dtype=np.float32)
        out_2d[rc[:, 0], rc[:, 1]] = vals
        return out_2d, info
    return vals, info


# ---------------------------------------------------------------------------
# Foreground-constrained W4_repaired & Intrinsic Geometric Fields
# ---------------------------------------------------------------------------


def compute_w4_repaired(
    mask: np.ndarray,
    *,
    mode: Literal["repaired", "legacy"] = "repaired",
    scale_mode: Literal["cell_scale", "global_px", "raw_px"] = "cell_scale",
    max_length_px: float = DEFAULT_MAX_LENGTH_PX,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Compute foreground-constrained axial geodesic field ``W4_repaired`` with QC.

    Parameters
    ----------
    mask : 2D numpy.ndarray
        Binary mask of a single cell instance.
    mode : {"repaired", "legacy"}
        ``"repaired"`` enforces the strict single-axis foreground contract
        (single 8-connected component, hole-free, <=2 skeleton endpoints,
        unambiguous foreground skeleton projection). ``"legacy"`` permits
        multi-branch topologies by computing multi-endpoint geodesic distance
        strictly within foreground pixels.
    scale_mode : {"cell_scale", "global_px", "raw_px"}
        Distance normalization mode:
        - ``"cell_scale"``: divide by per-cell max foreground distance (dimensionless ``[0, 1]``).
        - ``"global_px"``: divide by ``max_length_px`` and clip to ``[0, 1]``.
        - ``"raw_px"``: raw foreground geodesic distance in pixel units.
    max_length_px : float
        Global length constant used when ``scale_mode="global_px"``.

    Returns
    -------
    w4 : (H, W) float32 numpy.ndarray or None
        Repaired W4 field (background = 0.0), or ``None`` if strict QC fails.
    qc : dict
        Diagnostic dictionary containing ``valid``, ``reason``, ``mode``,
        ``area_px``, ``components``, ``hole_pixels``, ``axis_ratio``,
        ``skeleton_endpoints``, ``background_centroid``, ``scale_factor``,
        ``raw_w4_min``, ``raw_w4_max``, etc.
    """
    m = _as_bool_mask(mask)
    qc: dict[str, Any] = {
        "valid": False,
        "reason": "pending",
        "mode": None,
        "version": "w4_repaired_v2",
        "scale_mode": scale_mode,
        "scale_factor": 1.0,
    }

    def _fail(reason: str) -> tuple[None, dict[str, Any]]:
        qc["reason"] = reason
        return None, qc

    if min(m.shape) < 2:
        return _fail("not_2d_geometry")
    area = int(m.sum())
    qc["area_px"] = area
    if area == 0:
        return _fail("empty_mask")
    if area < 10 and mode == "repaired":
        return _fail("too_few_foreground")

    n_comp = int(ndimage.label(m, np.ones((3, 3), dtype=np.int8))[1])
    qc["components"] = n_comp
    if n_comp != 1:
        return _fail("disconnected_instance")

    hole_pixels = int((ndimage.binary_fill_holes(m) & ~m).sum())
    qc["hole_pixels"] = hole_pixels
    if hole_pixels > 0 and mode == "repaired":
        return _fail("hole_no_single_axis_contract")

    props = measure.regionprops(m.astype(np.uint8))
    if not props:
        return _fail("empty_mask")
    p = props[0]
    minor = float(p.axis_minor_length)
    major = float(p.axis_major_length)
    qc["axis_ratio"] = float(major / max(minor, _EPS))
    if minor < 1e-6 and mode == "repaired":
        return _fail("one_dimensional_instance")

    centroid = np.asarray(p.centroid, dtype=np.float64)
    radial_seeds, bg_centroid = _project_seed_to_foreground(m, centroid)
    qc["background_centroid"] = bg_centroid
    qc["radial_seed_count"] = int(len(radial_seeds))
    radial = _mcp_foreground_geodesic(m, radial_seeds)

    h_box = max(1, int(p.bbox[2] - p.bbox[0]))
    w_box = max(1, int(p.bbox[3] - p.bbox[1]))
    bbox_ar = max(h_box, w_box) / max(min(h_box, w_box), 1)
    weight = float(1.0 / (1.0 + math.exp(-10.0 * (bbox_ar - 1.35))))
    qc["skeleton_weight"] = weight

    endpoints, skeleton_raw = _get_robust_endpoints(m)
    qc["legacy_endpoint_count"] = int(len(endpoints))
    qc["skeleton_background_pixels"] = int((skeleton_raw & ~m).sum())
    skeleton = skeleton_raw & m
    skel_comp = int(ndimage.label(skeleton, np.ones((3, 3), dtype=np.int8))[1])
    qc["skeleton_components"] = skel_comp
    qc["skeleton_endpoints"] = int(len(endpoints))

    if mode == "repaired":
        if skel_comp > 1:
            return _fail("foreground_skeleton_disconnected")
        if len(endpoints) > 2:
            return _fail("branched_skeleton_no_single_axis")

    candidates = np.argwhere(skeleton)
    projected: list[tuple[int, int]] = []
    for ep in endpoints:
        if 0 <= ep[0] < m.shape[0] and 0 <= ep[1] < m.shape[1] and m[ep[0], ep[1]] and skeleton[ep[0], ep[1]]:
            projected.append(ep)
        elif len(candidates) > 0:
            d2 = np.sum((candidates - np.asarray(ep)) ** 2, axis=1)
            ties = candidates[d2 == d2.min()]
            if len(ties) != 1 and mode == "repaired":
                return _fail("ambiguous_skeleton_endpoint_projection")
            best = ties[np.lexsort((ties[:, 1], ties[:, 0]))[0]]
            projected.append((int(best[0]), int(best[1])))
    qc["endpoint_projection_count"] = int(sum(a != b for a, b in zip(endpoints, projected)))
    proj_unique = sorted(set(projected))

    if len(proj_unique) < 2 or len(candidates) == 0:
        if mode == "repaired" and qc["axis_ratio"] > 1.35:
            return _fail("elongated_degenerate_skeleton")
        qc["mode"] = "radial_only_degenerate_round_skeleton"
        raw = radial
    else:
        de = _mcp_foreground_geodesic(m, proj_unique)
        vals = de[candidates[:, 0], candidates[:, 1]]
        mids = candidates[vals == vals.max()]
        mid = mids[np.lexsort((mids[:, 1], mids[:, 0]))[0]]
        qc["midpoint_ties"] = int(len(mids))
        qc["skeleton_seed"] = [int(mid[0]), int(mid[1])]
        axial = _mcp_foreground_geodesic(m, [mid])
        smooth = ndimage.gaussian_filter(axial, sigma=1.0)
        smooth[~m] = 0.0
        raw = (1.0 - weight) * radial + weight * smooth
        qc["mode"] = (
            "repaired_radial_axial_blend" if mode == "repaired" else "legacy_multi_endpoint_blend"
        )

    raw[~m] = 0.0
    raw_fg = raw[m]
    raw_min = float(raw_fg.min())
    raw_max = float(raw_fg.max())
    qc["raw_w4_min"] = raw_min
    qc["raw_w4_max"] = raw_max

    if scale_mode == "cell_scale":
        denom = raw_max if raw_max > _EPS else 1.0
        scaled = np.clip(raw / denom, 0.0, 1.0) if raw_max > _EPS else np.zeros_like(raw)
        qc["scale_factor"] = denom
    elif scale_mode == "global_px":
        denom = float(max_length_px)
        scaled = np.clip(raw / denom, 0.0, 1.0)
        qc["scale_factor"] = denom
        qc["clip_fraction"] = float(np.mean(raw_fg >= denom))
    else:  # raw_px
        scaled = raw.copy()
        qc["scale_factor"] = 1.0

    scaled[~m] = 0.0
    if not np.isfinite(scaled).all():
        return _fail("nonfinite_w4")

    qc["valid"] = True
    qc["reason"] = str(qc["mode"])
    return scaled.astype(np.float32), qc


# ---------------------------------------------------------------------------
# Boundary curvature & intracellular geodesic propagation (K+, K-)
# ---------------------------------------------------------------------------


def _is_simple_ring(xy: np.ndarray) -> bool:
    """Return True if closed polyline ``xy`` has no non-adjacent self-intersections."""
    pts = np.asarray(xy, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return False
    a = pts
    b = np.roll(pts, -1, axis=0)

    def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    for i in range(n - 2):
        js = np.arange(i + 2, n - (1 if i == 0 else 0))
        if js.size == 0:
            continue
        boxes = (
            np.maximum(np.minimum(a[i], b[i]), np.minimum(a[js], b[js]))
            <= np.minimum(np.maximum(a[i], b[i]), np.maximum(a[js], b[js])) + 1e-9
        ).all(axis=1)
        if not np.any(boxes):
            continue
        c, d = a[js], b[js]
        intersects = (
            _cross(b[i] - a[i], c - a[i]) * _cross(b[i] - a[i], d - a[i]) <= 0.0
        ) & (_cross(d - c, a[i] - c) * _cross(d - c, b[i] - c) <= 0.0)
        if np.any(boxes & intersects):
            return False
    return True


def _periodic_interpolate(s: np.ndarray, points: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(query, s, col) for col in points.T])


def compute_boundary_curvature(
    outline_xy: np.ndarray,
    *,
    step_px: float = 1.0,
    outline_sigma: float = 1.5,
    curvature_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed boundary curvature and arc-length weights on a closed ``(x, y)`` outline.

    Canonicalizes ring orientation (counter-clockwise in Cartesian ``(x, -y)``)
    and seam start so results are invariant to traversal direction and starting
    vertex.

    Returns
    -------
    calc_xy : (M, 2) float64 numpy.ndarray
        Smoothed boundary knot coordinates in ``(x, y)`` image coordinates.
    kappa : (M,) float64 numpy.ndarray
        Signed curvature ``(px^-1)`` at each knot (positive = convex outward).
    weights : (M,) float64 numpy.ndarray
        Trapezoidal arc-length quadrature weights ``(px)``.
    """
    pts = np.asarray(outline_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 5 or not np.isfinite(pts).all():
        raise ValueError("invalid_outline")
    points = pts * np.array([1.0, -1.0], dtype=np.float64)
    if np.allclose(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 5 or len(np.unique(points, axis=0)) != len(points) or not _is_simple_ring(points):
        raise ValueError("duplicate_or_crossing")

    x, y = points.T
    area2 = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if abs(area2) < 1e-8:
        raise ValueError("zero_area")
    if area2 < 0.0:
        points = points[::-1]
    start = int(np.lexsort((points[:, 1], points[:, 0]))[0])
    points = np.roll(points, -start, axis=0)

    loop = np.vstack((points, points[0]))
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
    n_fine = max(16, int(math.ceil(s[-1] / 0.25)))
    grid = np.arange(n_fine, dtype=np.float64) * (s[-1] / n_fine)
    fine = _periodic_interpolate(s, loop, grid)
    if outline_sigma > 0.0:
        sm = ndimage.gaussian_filter1d(
            fine, sigma=float(outline_sigma) / (s[-1] / n_fine), axis=0, mode="wrap"
        )
    else:
        sm = fine
    sm = np.vstack((sm, sm[0]))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(sm, axis=0), axis=1))]
    length = float(arc[-1])
    min_len = max(6.0 * float(curvature_sigma), 4.0 * float(step_px))
    if length < min_len or float(np.min(np.diff(arc))) < 1e-8:
        raise ValueError("short_or_degenerate_ring")

    spline = CubicSpline(arc, sm, axis=0, bc_type="periodic")
    n_eval = max(16, int(math.ceil(length / 0.25)))
    eval_grid = np.arange(n_eval, dtype=np.float64) * (length / n_eval)
    center = spline(eval_grid)
    h = float(step_px)
    before = spline((eval_grid - h) % length)
    after = spline((eval_grid + h) % length)
    vel = (after - before) / (2.0 * h)
    acc = (after + before - 2.0 * center) / (h * h)
    speed = np.linalg.norm(vel, axis=1)
    if float(speed.min()) < 1e-6:
        raise ValueError("zero_tangent")
    signed = (vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0]) / (speed**3)
    if curvature_sigma > 0.0:
        signed = ndimage.gaussian_filter1d(
            signed, sigma=float(curvature_sigma) / (length / n_eval), mode="wrap"
        )

    knots = np.arange(0.0, length - 1e-8, h)
    if len(knots) < 4:
        raise ValueError("short_or_degenerate_ring")
    ds = np.diff(np.r_[knots, length])
    weights = (ds + np.roll(ds, 1)) * 0.5
    calc_xy = spline(knots) * np.array([1.0, -1.0], dtype=np.float64)
    if not _is_simple_ring(calc_xy):
        raise ValueError("smoothed_ring_crosses")
    kappa = np.interp(knots, np.r_[eval_grid, length], np.r_[signed, signed[0]])
    if not np.isfinite(kappa).all():
        raise ValueError("nonfinite_curvature")
    return calc_xy, kappa, weights


def propagate_boundary_curvature(
    mask: np.ndarray,
    boundary_xy: np.ndarray,
    kappa: np.ndarray,
    arc_weights: np.ndarray,
    *,
    boundary_sigma: float = 4.0,
    decay_px: float = 5.0,
    max_snap_px: float = 2.5,
) -> tuple[np.ndarray, float]:
    """Propagate boundary curvature into foreground pixels via corner-safe geodesics.

    Returns
    -------
    fields_fg : (N_fg, 3) float32 numpy.ndarray
        Columns ``[K_positive, K_negative, K_signed]`` in row-major order of
        ``np.argwhere(mask)``.
    max_snap_px : float
        Maximum distance (px) between boundary knots and the foreground inner rim.
    """
    m = _as_bool_mask(mask)
    rc = np.argwhere(m)
    n = len(rc)
    if n == 0:
        raise ValueError("empty_mask")

    graph = build_corner_safe_graph(rc)
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("disconnected_pixel_graph")

    ids = np.full(m.shape, -1, dtype=np.int64)
    ids[rc[:, 0], rc[:, 1]] = np.arange(n, dtype=np.int64)

    rim = m & ~ndimage.binary_erosion(m)
    rim_rc = np.argwhere(rim)
    if len(rim_rc) == 0:
        raise ValueError("empty_rim")

    b_xy = np.asarray(boundary_xy, dtype=np.float64)
    k_arr = np.asarray(kappa, dtype=np.float64)
    w_arr = np.asarray(arc_weights, dtype=np.float64)
    if b_xy.shape != (len(k_arr), 2) or len(k_arr) == 0 or w_arr.shape != k_arr.shape:
        raise ValueError("invalid_boundary_sources")

    gap, match = cKDTree(rim_rc).query(b_xy[:, ::-1])
    max_gap = float(np.max(gap))
    if max_gap > float(max_snap_px):
        raise ValueError("computed_outline_snap_exceeds_max_snap")

    seeds, inv = np.unique(ids[rim_rc[match, 0], rim_rc[match, 1]], return_inverse=True)
    area = np.bincount(inv, weights=w_arr, minlength=len(seeds))
    vals = np.column_stack((np.maximum(k_arr, 0.0), np.maximum(-k_arr, 0.0), k_arr))
    summed = np.zeros((len(seeds), 3), dtype=np.float64)
    np.add.at(summed, inv, vals * w_arr[:, None])

    depth = dijkstra(graph, directed=False, indices=seeds, min_only=True)
    if not np.isfinite(depth).all():
        raise ValueError("disconnected_intracellular_paths")

    num = np.zeros((n, 3), dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    two_sig2 = 2.0 * float(boundary_sigma) ** 2
    for start in range(0, len(seeds), 32):
        sl = slice(start, start + 32)
        d = dijkstra(graph, directed=False, indices=seeds[sl])
        kern = np.exp(-np.maximum(d * d - depth * depth, 0.0) / two_sig2)
        num += kern.T @ summed[sl]
        den += area[sl] @ kern

    decay = np.exp(-(depth * depth) / (2.0 * float(decay_px) ** 2))
    field = (num / np.maximum(den[:, None], _EPS)) * decay[:, None]
    if not np.isfinite(field).all() or float(np.min(field[:, :2])) < -1e-12:
        raise ValueError("invalid_propagation")
    field[:, :2] = np.maximum(field[:, :2], 0.0)
    return field.astype(np.float32), max_gap


def compute_curvature_propagation(
    mask: np.ndarray,
    outline_xy: np.ndarray | None = None,
    params: CurvaturePropagationParams | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute 2D propagated boundary curvature fields ``K_positive``, ``K_negative``, ``K_signed``."""
    p = (
        params
        if isinstance(params, CurvaturePropagationParams)
        else CurvaturePropagationParams.model_validate(dict(params or {}))
    )
    m = _as_bool_mask(mask)
    rc = np.argwhere(m)
    k_pos = np.zeros(m.shape, dtype=np.float32)
    k_neg = np.zeros(m.shape, dtype=np.float32)
    k_signed = np.zeros(m.shape, dtype=np.float32)
    qc: dict[str, Any] = {
        "valid": False,
        "reason": "pending",
        "max_snap_px": None,
        "scale_mode": p.scale_mode,
        "scale_factor": 1.0,
    }

    if len(rc) == 0:
        qc["reason"] = "empty_mask"
        return {"K_positive": k_pos, "K_negative": k_neg, "K_signed": k_signed, "qc": qc}

    # Check single connected hole-free foreground topology
    n_comp = int(ndimage.label(m, np.ones((3, 3), dtype=np.int8))[1])
    hole_px = int((ndimage.binary_fill_holes(m) & ~m).sum())
    if n_comp != 1:
        qc["reason"] = "disconnected_instance"
        k_pos[m] = np.nan
        k_neg[m] = np.nan
        k_signed[m] = np.nan
        return {"K_positive": k_pos, "K_negative": k_neg, "K_signed": k_signed, "qc": qc}
    if hole_px > 0:
        qc["reason"] = "mask_holes"
        k_pos[m] = np.nan
        k_neg[m] = np.nan
        k_signed[m] = np.nan
        return {"K_positive": k_pos, "K_negative": k_neg, "K_signed": k_signed, "qc": qc}

    ring = outline_xy
    if ring is None:
        outlines = outline_ops.extract_outlines(
            m.astype(np.uint8), params={"refine_outline_iters": 0}
        )
        ring = outlines.get(1)
    if ring is None or len(ring) < 5:
        qc["reason"] = "missing_outline"
        k_pos[m] = np.nan
        k_neg[m] = np.nan
        k_signed[m] = np.nan
        return {"K_positive": k_pos, "K_negative": k_neg, "K_signed": k_signed, "qc": qc}

    try:
        calc_xy, kappa, weights = compute_boundary_curvature(
            ring,
            step_px=p.step_px,
            outline_sigma=p.outline_sigma,
            curvature_sigma=p.curvature_sigma,
        )
        fg_vals, max_gap = propagate_boundary_curvature(
            m,
            calc_xy,
            kappa,
            weights,
            boundary_sigma=p.boundary_sigma,
            decay_px=p.decay_px,
            max_snap_px=p.max_snap_px,
        )
    except ValueError as exc:
        qc["reason"] = str(exc)
        k_pos[m] = np.nan
        k_neg[m] = np.nan
        k_signed[m] = np.nan
        return {"K_positive": k_pos, "K_negative": k_neg, "K_signed": k_signed, "qc": qc}

    scale_factor = 1.0
    if p.scale_mode == "cell_scale":
        _, rms = _rms_radius_from_rc(rc)
        scale_factor = float(rms)
        fg_vals = (fg_vals * scale_factor).astype(np.float32)

    k_pos[rc[:, 0], rc[:, 1]] = fg_vals[:, 0]
    k_neg[rc[:, 0], rc[:, 1]] = fg_vals[:, 1]
    k_signed[rc[:, 0], rc[:, 1]] = fg_vals[:, 2]
    qc.update(valid=True, reason="pass", max_snap_px=float(max_gap), scale_factor=scale_factor)
    return {"K_positive": k_pos, "K_negative": k_neg, "K_signed": k_signed, "qc": qc}


def compute_intrinsic_fields(
    mask: np.ndarray,
    params: IntrinsicFieldsParams | Mapping[str, Any] | None = None,
    *,
    outline_xy: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute intrinsic geometric fields for a single binary cell mask.

    Returns ``W1``, ``W4_repaired``, ``W_div`` (and ``K_positive``,
    ``K_negative`` when ``params.include_curvature=True`` or requested via
    ``params.field``), omitting legacy 45-degree-biased ``W2_sym``/``W3_sym``.
    """
    p = (
        params
        if isinstance(params, IntrinsicFieldsParams)
        else IntrinsicFieldsParams.model_validate(dict(params or {}))
    )
    m = _as_bool_mask(mask)
    h, w = m.shape
    rc = np.argwhere(m)
    need_curv = bool(p.include_curvature or p.field in ("K_positive", "K_negative"))

    if len(rc) == 0:
        out: dict[str, Any] = {
            "W1": np.zeros((h, w), dtype=np.float32),
            "W4_repaired": np.zeros((h, w), dtype=np.float32),
            "W_div": np.zeros((h, w), dtype=np.float32),
            "mask": m,
            "qc": {
                "area_px": 0,
                "scale_mode": p.scale_mode,
                "w4_valid": False,
                "w4_reason": "empty_mask",
                "w4_mode": None,
                "curvature_valid": False,
                "curvature_reason": "empty_mask" if need_curv else "disabled",
            },
        }
        if need_curv:
            out["K_positive"] = np.zeros((h, w), dtype=np.float32)
            out["K_negative"] = np.zeros((h, w), dtype=np.float32)
        return out

    # Pad internally when mask touches border so smoothing / morphology stay well-behaved
    pad = int(p.pad)
    touches_edge = bool(
        (rc[:, 0] == 0).any()
        or (rc[:, 0] == h - 1).any()
        or (rc[:, 1] == 0).any()
        or (rc[:, 1] == w - 1).any()
    )
    work = np.pad(m, pad, mode="constant", constant_values=False) if touches_edge else m
    shift_xy = np.array([float(pad), float(pad)], dtype=np.float64) if touches_edge else np.zeros(2)

    w1_raw = _boundary_distance(work, sigma=p.smooth_sigma)
    fx, fy = _raw_flow(w1_raw, work, sigma=p.flow_smooth_sigma)
    div_raw = _divergence(fx, fy, work, sigma=p.div_smooth_sigma)

    w1_fg_max = float(w1_raw[work].max()) if np.any(work) else 0.0
    if p.scale_mode == "cell_scale":
        w1_scale = w1_fg_max if w1_fg_max > _EPS else 1.0
        w1 = np.clip(w1_raw / w1_scale, 0.0, 1.0) if w1_fg_max > _EPS else np.zeros_like(w1_raw)
        w_div = _norm_sym(div_raw, work)
    elif p.scale_mode == "global_px":
        w1_scale = float(p.max_radius_px)
        w1 = np.clip(w1_raw / w1_scale, 0.0, 1.0)
        w_div = _norm_sym(div_raw, work)
    else:  # raw_px
        w1_scale = 1.0
        w1 = w1_raw.copy()
        w_div = div_raw.copy()
    w1[~work] = 0.0
    w_div[~work] = 0.0

    w4_arr, w4_qc = compute_w4_repaired(
        work,
        mode=p.w4_mode,
        scale_mode=p.scale_mode,
        max_length_px=p.max_length_px,
    )
    if w4_arr is None:
        w4_work = np.zeros(work.shape, dtype=np.float32)
        w4_work[work] = np.nan
    else:
        w4_work = w4_arr

    def _unpad(arr: np.ndarray) -> np.ndarray:
        if touches_edge:
            return arr[pad : pad + h, pad : pad + w].astype(np.float32, copy=False)
        return arr.astype(np.float32, copy=False)

    _, rms_radius = _rms_radius_from_rc(rc)
    qc: dict[str, Any] = {
        "area_px": int(len(rc)),
        "touches_edge": touches_edge,
        "scale_mode": p.scale_mode,
        "w1_scale": float(w1_scale),
        "w4_scale": float(w4_qc.get("scale_factor", 1.0)),
        "rms_radius_px": float(rms_radius),
        "w4_valid": bool(w4_qc["valid"]),
        "w4_reason": str(w4_qc["reason"]),
        "w4_mode": w4_qc.get("mode"),
        "components": int(w4_qc.get("components", 0)),
        "hole_pixels": int(w4_qc.get("hole_pixels", 0)),
        "axis_ratio": w4_qc.get("axis_ratio"),
        "skeleton_endpoints": w4_qc.get("skeleton_endpoints"),
        "background_centroid": w4_qc.get("background_centroid"),
        "curvature_valid": False,
        "curvature_reason": "disabled",
    }

    res: dict[str, Any] = {
        "W1": _unpad(w1),
        "W4_repaired": _unpad(w4_work),
        "W_div": _unpad(w_div),
        "mask": m,
        "qc": qc,
    }

    if need_curv:
        curv_params = CurvaturePropagationParams(
            step_px=p.curvature_step_px,
            outline_sigma=p.curvature_outline_sigma,
            curvature_sigma=p.curvature_sigma,
            boundary_sigma=p.curvature_boundary_sigma,
            decay_px=p.curvature_decay_px,
            max_snap_px=p.curvature_max_snap_px,
            scale_mode="cell_scale" if p.scale_mode == "cell_scale" else "raw_px",
            pad=p.pad,
        )
        shifted_outline = (
            np.asarray(outline_xy, dtype=np.float64) + shift_xy
            if outline_xy is not None
            else None
        )
        curv_res = compute_curvature_propagation(work, outline_xy=shifted_outline, params=curv_params)
        res["K_positive"] = _unpad(curv_res["K_positive"])
        res["K_negative"] = _unpad(curv_res["K_negative"])
        qc["curvature_valid"] = bool(curv_res["qc"]["valid"])
        qc["curvature_reason"] = str(curv_res["qc"]["reason"])
        qc["curvature_max_snap_px"] = curv_res["qc"].get("max_snap_px")

    return res


# ---------------------------------------------------------------------------
# Mask Position Fields (RELDEPTH, GEOECC_sqrt2, FILL) + XY_MIDARC + (u_canon, v_canon)
# ---------------------------------------------------------------------------


def _component_reldepth_fill(
    component: np.ndarray,
    *,
    fill_radius_factor: float = 1.5,
    fill_min_radius: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(RELDEPTH, FILL)`` on foreground pixels of one 8-connected component."""
    padded = np.pad(component, 1, mode="constant", constant_values=False)
    pts = np.argwhere(padded)
    d = ndimage.distance_transform_edt(padded)
    squared = np.rint(d * d).astype(np.int64)
    covering = np.zeros_like(squared)
    h, w = padded.shape
    for y, x in pts:
        r2 = int(squared[y, x])
        span = int(math.isqrt(max(0, r2 - 1)))
        y0, y1 = max(0, y - span), min(h, y + span + 1)
        x0, x1 = max(0, x - span), min(w, x + span + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        view = covering[y0:y1, x0:x1]
        np.maximum(view, r2, out=view, where=(yy - y) ** 2 + (xx - x) ** 2 < r2)
    depth = np.sqrt(squared[padded] / np.maximum(covering[padded], 1)).astype(np.float32)

    radius = max(int(fill_min_radius), int(math.floor(float(fill_radius_factor) * float(d.max()) + 0.5)))
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = (yy * yy + xx * xx) <= (radius * radius)
    count = np.rint(fftconvolve(padded.astype(np.float64), disk.astype(np.float64), mode="same")[padded])
    fill = np.clip(count / float(disk.sum()), 0.0, 1.0).astype(np.float32)
    return depth, fill


def _half_arclength_point(line_rc: np.ndarray) -> tuple[np.ndarray, float]:
    """Return exact half-arclength midpoint ``(row, col)`` and total arc length (px)."""
    pts = np.asarray(line_rc, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.isfinite(pts).all():
        raise ValueError("degenerate_line")
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pts = pts[np.r_[True, ds > 0.0]]
    if len(pts) < 2:
        raise ValueError("degenerate_line")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    total = float(s[-1])
    if total <= 1e-8:
        raise ValueError("zero_arclength")
    half = total * 0.5
    j = int(np.searchsorted(s, half)) - 1
    j = max(0, min(j, len(pts) - 2))
    frac = (half - s[j]) / max(s[j + 1] - s[j], _EPS)
    mid = pts[j] + (pts[j + 1] - pts[j]) * frac
    return mid, total


def compute_midline_arc_origin(
    mask: np.ndarray,
    *,
    midline_xy: np.ndarray | None = None,
    pad: int = 4,
) -> dict[str, Any]:
    """Compute midline half-arclength normalized coordinates ``XY_MIDARC`` for one mask.

    Parameters
    ----------
    mask : 2D numpy.ndarray
        Binary mask of a single cell instance.
    midline_xy : (N, 2) numpy.ndarray, optional
        Precomputed ordered main midline branch in local ``(x, y)`` coordinates.
        If omitted, extracted via :func:`momia3.ops.outline.extract_outlines`
        and :func:`momia3.ops.midline.extract_midlines`.
    pad : int
        Internal zero-padding when extracting outlines/midlines.

    Returns
    -------
    dict
        Contains ``valid`` (bool), ``reason`` (str), ``xy_midarc`` (``(N_fg, 2)``
        float32 ``[row, col]`` or ``None``), ``xy_centroid`` (``(N_fg, 2)`` float32),
        ``midpoint_rc``, ``centroid_rc``, ``rms_scale``, ``length_px``,
        ``bend_ratio``.
    """
    m = _as_bool_mask(mask)
    rc = np.argwhere(m)
    if len(rc) == 0:
        return {
            "valid": False,
            "reason": "empty_mask",
            "xy_midarc": None,
            "xy_centroid": np.empty((0, 2), dtype=np.float32),
            "midpoint_rc": None,
            "centroid_rc": None,
            "rms_scale": 1.0,
            "length_px": None,
            "bend_ratio": None,
        }

    centroid, scale = _rms_radius_from_rc(rc)
    xy_centroid = ((rc.astype(np.float64) - centroid) / scale).astype(np.float32)

    if len(rc) < 10:
        return {
            "valid": False,
            "reason": "too_few_foreground",
            "xy_midarc": None,
            "xy_centroid": xy_centroid,
            "midpoint_rc": None,
            "centroid_rc": centroid.tolist(),
            "rms_scale": float(scale),
            "length_px": None,
            "bend_ratio": None,
        }

    line_rc: np.ndarray | None = None
    if midline_xy is not None:
        arr = np.asarray(midline_xy, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 2 and np.isfinite(arr).all():
            line_rc = arr[:, ::-1]
        else:
            return {
                "valid": False,
                "reason": "invalid_midline_input",
                "xy_midarc": None,
                "xy_centroid": xy_centroid,
                "midpoint_rc": None,
                "centroid_rc": centroid.tolist(),
                "rms_scale": float(scale),
                "length_px": None,
                "bend_ratio": None,
            }
    else:
        n_comp = int(ndimage.label(m, np.ones((3, 3), dtype=np.int8))[1])
        hole_px = int((ndimage.binary_fill_holes(m) & ~m).sum())
        if n_comp != 1:
            return {
                "valid": False,
                "reason": "disconnected_instance",
                "xy_midarc": None,
                "xy_centroid": xy_centroid,
                "midpoint_rc": None,
                "centroid_rc": centroid.tolist(),
                "rms_scale": float(scale),
                "length_px": None,
                "bend_ratio": None,
            }
        if hole_px > 0:
            return {
                "valid": False,
                "reason": "mask_holes",
                "xy_midarc": None,
                "xy_centroid": xy_centroid,
                "midpoint_rc": None,
                "centroid_rc": centroid.tolist(),
                "rms_scale": float(scale),
                "length_px": None,
                "bend_ratio": None,
            }

        p_pad = max(2, int(pad))
        padded = np.pad(m, p_pad, mode="constant", constant_values=False)
        lbl_u8 = padded.astype(np.uint8)
        outlines = outline_ops.extract_outlines(lbl_u8, params={"refine_outline_iters": 0})
        if 1 not in outlines:
            return {
                "valid": False,
                "reason": "missing_outline",
                "xy_midarc": None,
                "xy_centroid": xy_centroid,
                "midpoint_rc": None,
                "centroid_rc": centroid.tolist(),
                "rms_scale": float(scale),
                "length_px": None,
                "bend_ratio": None,
            }
        mid_res = midline_ops.extract_midlines(lbl_u8, outlines, pixel_microns=1.0).get(1, {})
        branches = [
            np.asarray(b, dtype=np.float64)
            for b in mid_res.get("midline", ())
            if len(b) >= 2 and np.isfinite(b).all()
        ]
        quality = str(mid_res.get("midline_quality", "failed"))
        if quality in ("failed", "missing"):
            return {
                "valid": False,
                "reason": f"midline_{quality}",
                "xy_midarc": None,
                "xy_centroid": xy_centroid,
                "midpoint_rc": None,
                "centroid_rc": centroid.tolist(),
                "rms_scale": float(scale),
                "length_px": None,
                "bend_ratio": None,
            }
        if quality == "degenerate":
            # In momia3.ops.midline, "degenerate" is also used as the fast chord-midpoint
            # path for simple straight rods; only reject truly near-circular cells whose
            # major-axis orientation is ill-posed.
            props = measure.regionprops(m.astype(np.uint8))
            ar = (
                float(props[0].axis_major_length / max(float(props[0].axis_minor_length), _EPS))
                if props
                else 1.0
            )
            if ar < 1.25:
                return {
                    "valid": False,
                    "reason": "near_circular_degenerate",
                    "xy_midarc": None,
                    "xy_centroid": xy_centroid,
                    "midpoint_rc": None,
                    "centroid_rc": centroid.tolist(),
                    "rms_scale": float(scale),
                    "length_px": None,
                    "bend_ratio": None,
                }
        if len(branches) != 1:
            return {
                "valid": False,
                "reason": "branched_midline" if len(branches) > 1 else "missing_midline",
                "xy_midarc": None,
                "xy_centroid": xy_centroid,
                "midpoint_rc": None,
                "centroid_rc": centroid.tolist(),
                "rms_scale": float(scale),
                "length_px": None,
                "bend_ratio": None,
            }
        line_rc = branches[0][:, ::-1] - float(p_pad)

    try:
        mid_rc, length_px = _half_arclength_point(line_rc)
    except ValueError as exc:
        return {
            "valid": False,
            "reason": str(exc),
            "xy_midarc": None,
            "xy_centroid": xy_centroid,
            "midpoint_rc": None,
            "centroid_rc": centroid.tolist(),
            "rms_scale": float(scale),
            "length_px": None,
            "bend_ratio": None,
        }

    ir = np.rint(mid_rc).astype(np.int64)
    if (ir < 0).any() or ir[0] >= m.shape[0] or ir[1] >= m.shape[1] or not bool(m[ir[0], ir[1]]):
        return {
            "valid": False,
            "reason": "midpoint_outside_mask",
            "xy_midarc": None,
            "xy_centroid": xy_centroid,
            "midpoint_rc": mid_rc.tolist(),
            "centroid_rc": centroid.tolist(),
            "rms_scale": float(scale),
            "length_px": float(length_px),
            "bend_ratio": None,
        }

    chord = max(1.0, float(np.linalg.norm(line_rc[-1] - line_rc[0])))
    bend_ratio = float(length_px / chord)
    xy_midarc = ((rc.astype(np.float64) - mid_rc) / scale).astype(np.float32)
    return {
        "valid": True,
        "reason": "pass",
        "xy_midarc": xy_midarc,
        "xy_centroid": xy_centroid,
        "midpoint_rc": mid_rc.tolist(),
        "centroid_rc": centroid.tolist(),
        "rms_scale": float(scale),
        "length_px": float(length_px),
        "bend_ratio": bend_ratio,
    }


def compute_canonical_uv(
    coords_rc: np.ndarray,
    *,
    intensity_fg: np.ndarray | None = None,
    bend_threshold: float = 0.03,
) -> dict[str, Any]:
    """Compute rotation-invariant 2D covariance principal-axis canonical coordinates ``(u_canon, v_canon)``.

    Parameters
    ----------
    coords_rc : (N, 2) numpy.ndarray
        Normalized foreground pixel coordinates ``(row, col)`` (e.g., ``XY_MIDARC``
        or centroid-centered RMS-normalized coordinates).
    intensity_fg : (N,) numpy.ndarray, optional
        Foreground intensity weights aligned with ``coords_rc``. When provided,
        resolves axial polarity (``+u`` = brighter half-axis) and falls back to
        intensity-guided ``+v`` when mask bend ``|b_v| <= bend_threshold``.
    bend_threshold : float
        Minimum absolute bend projection ``|mean(p) @ e2|`` required to resolve
        ``v`` polarity purely from mask geometry.

    Returns
    -------
    dict
        Contains ``uv`` (``(N, 2)`` float32 ``[u_canon, v_canon]``), ``theta_cam_rad``,
        ``theta_cam_deg``, ``theta_signed_deg``, ``b_v``, ``u_rule``, ``v_rule``,
        ``eig_ratio``.
    """
    p = np.asarray(coords_rc, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) coordinates, got shape {p.shape}")
    n = len(p)
    if n == 0:
        return {
            "uv": np.empty((0, 2), dtype=np.float32),
            "theta_cam_rad": 0.0,
            "theta_cam_deg": 0.0,
            "theta_signed_deg": 0.0,
            "b_v": 0.0,
            "u_rule": "empty",
            "v_rule": "empty",
            "eig_ratio": 1.0,
        }
    if n == 1:
        return {
            "uv": np.zeros((1, 2), dtype=np.float32),
            "theta_cam_rad": 0.0,
            "theta_cam_deg": 0.0,
            "theta_signed_deg": 0.0,
            "b_v": 0.0,
            "u_rule": "single_pixel",
            "v_rule": "single_pixel",
            "eig_ratio": 1.0,
        }

    y_fg: np.ndarray | None = None
    if intensity_fg is not None:
        y_fg = np.asarray(intensity_fg, dtype=np.float64).reshape(-1)
        if len(y_fg) != n:
            raise ValueError(f"intensity_fg length {len(y_fg)} != coords length {n}")

    p_mean = p.mean(axis=0)
    dp = p - p_mean
    cov = (dp.T @ dp) / float(n)
    eigvals, eigvecs = np.linalg.eigh(cov)

    # e1 = major axis (largest eigenvalue), e2 = minor axis
    e1 = eigvecs[:, 1].copy()
    e2 = eigvecs[:, 0].copy()

    # Undirected camera orientation in [-pi/2, pi/2]
    e1_undir = e1.copy()
    if e1_undir[1] < 0.0 or (e1_undir[1] == 0.0 and e1_undir[0] < 0.0):
        e1_undir = -e1_undir
    theta_cam_rad = float(math.atan2(e1_undir[0], e1_undir[1]))
    theta_cam_deg = float(math.degrees(theta_cam_rad))

    u = p @ e1
    v = p @ e2

    # Short axis v intrinsic sign canonicalization
    b_v = float(p_mean @ e2)
    v_skew = float(np.mean((v - v.mean()) ** 3))
    v_intrinsic = True
    if abs(b_v) > float(bend_threshold):
        v_rule = "geometry_bend"
        if b_v < 0.0:
            v = -v
            e2 = -e2
            b_v = -b_v
    elif y_fg is not None and abs(float(np.sum(y_fg * v))) > _EPS:
        v_rule = "intensity"
        if float(np.sum(y_fg * v)) < 0.0:
            v = -v
            e2 = -e2
            b_v = -b_v
    elif abs(v_skew) > 1e-6:
        v_rule = "geometry_skew"
        if v_skew < 0.0:
            v = -v
            e2 = -e2
            b_v = -b_v
    else:
        v_intrinsic = False
        v_rule = "right_handed"

    # Long axis u intrinsic sign canonicalization
    u_skew = float(np.mean((u - u.mean()) ** 3))
    u_intrinsic = True
    if y_fg is not None and abs(float(np.sum(y_fg * u))) > _EPS:
        u_rule = "intensity"
        if float(np.sum(y_fg * u)) < 0.0:
            u = -u
            e1 = -e1
    elif abs(u_skew) > 1e-6:
        u_rule = "geometry_skew"
        if u_skew < 0.0:
            u = -u
            e1 = -e1
    else:
        u_intrinsic = False
        u_rule = "right_handed"

    # Resolve any symmetric (non-intrinsic) axis via right-handed SO(2) orientation
    # so proper 2D rotations never introduce spurious sign flips.
    if v_intrinsic and not u_intrinsic:
        if (e1[0] * e2[1] - e1[1] * e2[0]) < 0.0:
            u = -u
            e1 = -e1
    elif u_intrinsic and not v_intrinsic:
        if (e1[0] * e2[1] - e1[1] * e2[0]) < 0.0:
            v = -v
            e2 = -e2
            b_v = -b_v
    elif not u_intrinsic and not v_intrinsic:
        u_rule = "canonical_halfplane"
        if e1[1] < 0.0 or (e1[1] == 0.0 and e1[0] < 0.0):
            u = -u
            e1 = -e1
        v_rule = "right_handed"
        if (e1[0] * e2[1] - e1[1] * e2[0]) < 0.0:
            v = -v
            e2 = -e2
            b_v = -b_v

    theta_signed_deg = float(math.degrees(math.atan2(e1[0], e1[1])))
    eig_ratio = float(eigvals[1] / max(float(eigvals[0]), _EPS))
    uv = np.column_stack([u, v]).astype(np.float32)

    return {
        "uv": uv,
        "theta_cam_rad": theta_cam_rad,
        "theta_cam_deg": theta_cam_deg,
        "theta_signed_deg": theta_signed_deg,
        "b_v": float(b_v),
        "u_rule": u_rule,
        "v_rule": v_rule,
        "eig_ratio": eig_ratio,
    }


def compute_mask_position_fields(
    mask: np.ndarray,
    params: MaskPositionFieldsParams | Mapping[str, Any] | None = None,
    *,
    intensity: np.ndarray | None = None,
    midline_xy: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute morphological position fields and canonical coordinates for one binary cell mask.

    Fields returned:
    - ``RELDEPTH``: relative maximal inscribed-disk depth in ``(0, 1]``.
    - ``GEOECC_sqrt2``: corner-safe 8-connected ``sqrt(2)`` geodesic eccentricity in ``[0, 1]``.
    - ``FILL``: adaptive-radius local disk occupancy fraction in ``(0, 1]``.
    - Optional ``XY_MIDARC_row``, ``XY_MIDARC_col`` (when ``include_midarc=True``).
    - Optional ``u_canon``, ``v_canon`` (when ``include_canonical_uv=True``).
    """
    p = (
        params
        if isinstance(params, MaskPositionFieldsParams)
        else MaskPositionFieldsParams.model_validate(dict(params or {}))
    )
    m = _as_bool_mask(mask)
    if intensity is not None:
        inten_arr = np.asarray(intensity, dtype=np.float64)
        if inten_arr.shape != m.shape:
            raise ValueError(f"intensity shape {inten_arr.shape} != mask shape {m.shape}")
    else:
        inten_arr = None

    h, w = m.shape
    reldepth = np.zeros((h, w), dtype=np.float32)
    geoecc = np.zeros((h, w), dtype=np.float32)
    fill = np.zeros((h, w), dtype=np.float32)

    need_midarc = bool(p.include_midarc or p.field in ("XY_MIDARC_row", "XY_MIDARC_col"))
    need_uv = bool(p.include_canonical_uv or p.field in ("u_canon", "v_canon"))

    rc = np.argwhere(m)
    if len(rc) == 0:
        out: dict[str, Any] = {
            "RELDEPTH": reldepth,
            "GEOECC_sqrt2": geoecc,
            "FILL": fill,
            "mask": m,
            "qc": {
                "area_px": 0,
                "n_components_8conn": 0,
                "geoecc_components": 0,
                "geoecc_max_diam_px": 0.0,
                "midarc_valid": False,
                "midarc_reason": "empty_mask",
            },
        }
        if need_midarc:
            out["XY_MIDARC_row"] = np.zeros((h, w), dtype=np.float32)
            out["XY_MIDARC_col"] = np.zeros((h, w), dtype=np.float32)
        if need_uv:
            out["u_canon"] = np.zeros((h, w), dtype=np.float32)
            out["v_canon"] = np.zeros((h, w), dtype=np.float32)
        return out

    # Process RELDEPTH & FILL per 8-connected component (matches native lattice contract)
    comp_labels, n_comp8 = ndimage.label(m, np.ones((3, 3), dtype=np.int8))
    for comp_id, slices in enumerate(ndimage.find_objects(comp_labels), start=1):
        if slices is None:
            continue
        comp = comp_labels[slices] == comp_id
        d_vals, f_vals = _component_reldepth_fill(
            comp,
            fill_radius_factor=p.fill_radius_factor,
            fill_min_radius=p.fill_min_radius,
        )
        reldepth[slices][comp] = d_vals
        fill[slices][comp] = f_vals

    # Corner-safe 8-connected sqrt(2) exact geodesic eccentricity
    geo_vals, geo_info = compute_geoecc_sqrt2(rc, as_coords=True)
    geoecc[rc[:, 0], rc[:, 1]] = geo_vals

    qc: dict[str, Any] = {
        "area_px": int(len(rc)),
        "n_components_8conn": int(n_comp8),
        "geoecc_components": int(geo_info["n_components"]),
        "geoecc_max_diam_px": float(geo_info["max_diameter_px"]),
        "geoecc_dijkstra_calls": int(geo_info["dijkstra_calls"]),
        "midarc_valid": False,
        "midarc_reason": "disabled",
    }

    res: dict[str, Any] = {
        "RELDEPTH": reldepth,
        "GEOECC_sqrt2": geoecc,
        "FILL": fill,
        "mask": m,
        "qc": qc,
    }

    mid_info: dict[str, Any] | None = None
    if need_midarc or need_uv:
        mid_info = compute_midline_arc_origin(m, midline_xy=midline_xy, pad=p.pad)
        qc["midarc_valid"] = bool(mid_info["valid"])
        qc["midarc_reason"] = str(mid_info["reason"])
        qc["rms_scale"] = float(mid_info["rms_scale"])
        qc["midarc_length_px"] = mid_info["length_px"]
        qc["midarc_bend_ratio"] = mid_info["bend_ratio"]

    if need_midarc and mid_info is not None:
        mid_row = np.zeros((h, w), dtype=np.float32)
        mid_col = np.zeros((h, w), dtype=np.float32)
        if mid_info["valid"] and mid_info["xy_midarc"] is not None:
            mid_row[rc[:, 0], rc[:, 1]] = mid_info["xy_midarc"][:, 0]
            mid_col[rc[:, 0], rc[:, 1]] = mid_info["xy_midarc"][:, 1]
        else:
            mid_row[m] = np.nan
            mid_col[m] = np.nan
        res["XY_MIDARC_row"] = mid_row
        res["XY_MIDARC_col"] = mid_col

    if need_uv and mid_info is not None:
        coords_for_uv = (
            mid_info["xy_midarc"]
            if (mid_info["valid"] and mid_info["xy_midarc"] is not None)
            else mid_info["xy_centroid"]
        )
        inten_fg = inten_arr[rc[:, 0], rc[:, 1]] if inten_arr is not None else None
        canon = compute_canonical_uv(
            coords_for_uv,
            intensity_fg=inten_fg,
            bend_threshold=p.bend_threshold,
        )
        u_map = np.zeros((h, w), dtype=np.float32)
        v_map = np.zeros((h, w), dtype=np.float32)
        u_map[rc[:, 0], rc[:, 1]] = canon["uv"][:, 0]
        v_map[rc[:, 0], rc[:, 1]] = canon["uv"][:, 1]
        res["u_canon"] = u_map
        res["v_canon"] = v_map
        qc.update(
            uv_origin="midarc" if (mid_info["valid"] and mid_info["xy_midarc"] is not None) else "centroid",
            theta_cam_rad=float(canon["theta_cam_rad"]),
            theta_cam_deg=float(canon["theta_cam_deg"]),
            theta_signed_deg=float(canon["theta_signed_deg"]),
            b_v=float(canon["b_v"]),
            u_rule=str(canon["u_rule"]),
            v_rule=str(canon["v_rule"]),
            eig_ratio=float(canon["eig_ratio"]),
        )

    return res


# ---------------------------------------------------------------------------
# Frame-level multi-instance operators (accept 2D instance labels)
# ---------------------------------------------------------------------------


def _ensure_2d_labels(labels: np.ndarray) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D labels array, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return measure.label(arr, connectivity=2).astype(np.int32)
    return arr


def _extract_main_midline_xy(entry: Any) -> np.ndarray | None:
    """Return longest midline branch ``(N, 2)`` ``(x, y)`` from a midline dict or array."""
    if entry is None:
        return None
    if isinstance(entry, np.ndarray):
        return entry if (entry.ndim == 2 and entry.shape[1] == 2 and len(entry) >= 2) else None
    if isinstance(entry, Mapping):
        branches = entry.get("midline")
        if not branches:
            return None
        best: np.ndarray | None = None
        best_len = -1.0
        for b in branches:
            if isinstance(b, Mapping):
                arr = np.column_stack([b["x"], b["y"]]).astype(np.float64)
            else:
                arr = np.asarray(b, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2:
                continue
            length = float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))
            if length > best_len:
                best_len = length
                best = arr
        return best
    return None


def intrinsic_fields(
    labels: np.ndarray,
    params: IntrinsicFieldsParams | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute per-instance intrinsic geometric fields across a 2D label frame.

    Returns ``{"image": (H, W) float32, "fields": dict[str, ndarray], "qc": dict[int, dict]}``.
    """
    p = (
        params
        if isinstance(params, IntrinsicFieldsParams)
        else IntrinsicFieldsParams.model_validate(dict(params or {}))
    )
    lbl = _ensure_2d_labels(labels)
    h, w = lbl.shape
    need_curv = bool(p.include_curvature or p.field in ("K_positive", "K_negative"))
    field_names = ["W1", "W4_repaired", "W_div"] + (["K_positive", "K_negative"] if need_curv else [])
    out_fields = {name: np.zeros((h, w), dtype=np.float32) for name in field_names}
    qc_map: dict[int, dict[str, Any]] = {}

    batch = FrameBatch(lbl)
    for lid in batch.label_ids:
        cid = int(lid)
        sl = batch.slices[cid - 1]
        if sl is None:
            continue
        tight = lbl[sl] == cid
        pad = int(p.pad)
        padded = np.pad(tight, pad, mode="constant", constant_values=False)
        cell_res = compute_intrinsic_fields(padded, p)
        unpad = (slice(pad, pad + tight.shape[0]), slice(pad, pad + tight.shape[1]))
        for name in field_names:
            out_fields[name][sl][tight] = cell_res[name][unpad][tight]
        qc_map[cid] = cell_res["qc"]

    return {
        "image": out_fields[p.field],
        "fields": out_fields,
        "qc": qc_map,
    }


def mask_position_fields(
    labels: np.ndarray,
    params: MaskPositionFieldsParams | Mapping[str, Any] | None = None,
    *,
    intensity: np.ndarray | None = None,
    midlines: Mapping[int, Any] | None = None,
) -> dict[str, Any]:
    """Compute per-instance morphological position fields across a 2D label frame.

    Returns ``{"image": (H, W) float32, "fields": dict[str, ndarray], "qc": dict[int, dict]}``.
    """
    p = (
        params
        if isinstance(params, MaskPositionFieldsParams)
        else MaskPositionFieldsParams.model_validate(dict(params or {}))
    )
    lbl = _ensure_2d_labels(labels)
    h, w = lbl.shape
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float64)
        if inten.shape != lbl.shape:
            raise ValueError(f"intensity shape {inten.shape} != labels shape {lbl.shape}")
    else:
        inten = None

    need_midarc = bool(p.include_midarc or p.field in ("XY_MIDARC_row", "XY_MIDARC_col"))
    need_uv = bool(p.include_canonical_uv or p.field in ("u_canon", "v_canon"))
    field_names = ["RELDEPTH", "GEOECC_sqrt2", "FILL"]
    if need_midarc:
        field_names.extend(["XY_MIDARC_row", "XY_MIDARC_col"])
    if need_uv:
        field_names.extend(["u_canon", "v_canon"])

    out_fields = {name: np.zeros((h, w), dtype=np.float32) for name in field_names}
    qc_map: dict[int, dict[str, Any]] = {}

    batch = FrameBatch(lbl)
    for lid in batch.label_ids:
        cid = int(lid)
        sl = batch.slices[cid - 1]
        if sl is None:
            continue
        y0, x0 = int(sl[0].start), int(sl[1].start)
        tight = lbl[sl] == cid
        inten_crop = inten[sl] if inten is not None else None
        local_mid: np.ndarray | None = None
        if midlines is not None:
            raw_entry = midlines.get(cid)
            if raw_entry is None:
                raw_entry = midlines.get(str(cid))  # type: ignore[arg-type]
            m_xy = _extract_main_midline_xy(raw_entry)
            if m_xy is not None:
                local_mid = m_xy - np.array([float(x0), float(y0)], dtype=np.float64)
        cell_res = compute_mask_position_fields(
            tight,
            p,
            intensity=inten_crop,
            midline_xy=local_mid,
        )
        for name in field_names:
            out_fields[name][sl][tight] = cell_res[name][tight]
        qc_map[cid] = cell_res["qc"]

    return {
        "image": out_fields[p.field],
        "fields": out_fields,
        "qc": qc_map,
    }


def curvature_propagation(
    labels: np.ndarray,
    params: CurvaturePropagationParams | Mapping[str, Any] | None = None,
    *,
    outlines: Mapping[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute per-instance intracellular propagated curvature across a 2D label frame."""
    p = (
        params
        if isinstance(params, CurvaturePropagationParams)
        else CurvaturePropagationParams.model_validate(dict(params or {}))
    )
    lbl = _ensure_2d_labels(labels)
    h, w = lbl.shape
    out_fields = {
        "K_positive": np.zeros((h, w), dtype=np.float32),
        "K_negative": np.zeros((h, w), dtype=np.float32),
        "K_signed": np.zeros((h, w), dtype=np.float32),
    }
    qc_map: dict[int, dict[str, Any]] = {}

    batch = FrameBatch(lbl)
    for lid in batch.label_ids:
        cid = int(lid)
        sl = batch.slices[cid - 1]
        if sl is None:
            continue
        y0, x0 = int(sl[0].start), int(sl[1].start)
        tight = lbl[sl] == cid
        pad = int(p.pad)
        padded = np.pad(tight, pad, mode="constant", constant_values=False)
        local_ring: np.ndarray | None = None
        if outlines is not None and cid in outlines:
            ring_glob = np.asarray(outlines[cid], dtype=np.float64)
            local_ring = ring_glob - np.array([float(x0 - pad), float(y0 - pad)], dtype=np.float64)
        cell_res = compute_curvature_propagation(padded, outline_xy=local_ring, params=p)
        unpad = (slice(pad, pad + tight.shape[0]), slice(pad, pad + tight.shape[1]))
        for name in ("K_positive", "K_negative", "K_signed"):
            out_fields[name][sl][tight] = cell_res[name][unpad][tight]
        qc_map[cid] = cell_res["qc"]

    return {
        "image": out_fields[p.channel],
        "fields": out_fields,
        "qc": qc_map,
    }


def canonical_coordinates(
    labels: np.ndarray,
    params: CanonicalCoordsParams | Mapping[str, Any] | None = None,
    *,
    midlines: Mapping[int, Any] | None = None,
    intensity: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-instance ``XY_MIDARC`` and PCA canonical ``(u_canon, v_canon)`` across a frame."""
    p = (
        params
        if isinstance(params, CanonicalCoordsParams)
        else CanonicalCoordsParams.model_validate(dict(params or {}))
    )
    lbl = _ensure_2d_labels(labels)
    h, w = lbl.shape
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float64)
        if inten.shape != lbl.shape:
            raise ValueError(f"intensity shape {inten.shape} != labels shape {lbl.shape}")
    else:
        inten = None

    out_fields = {
        "u_canon": np.zeros((h, w), dtype=np.float32),
        "v_canon": np.zeros((h, w), dtype=np.float32),
        "XY_MIDARC_row": np.zeros((h, w), dtype=np.float32),
        "XY_MIDARC_col": np.zeros((h, w), dtype=np.float32),
    }
    qc_map: dict[int, dict[str, Any]] = {}

    batch = FrameBatch(lbl)
    for lid in batch.label_ids:
        cid = int(lid)
        sl = batch.slices[cid - 1]
        if sl is None:
            continue
        y0, x0 = int(sl[0].start), int(sl[1].start)
        tight = lbl[sl] == cid
        rc = np.argwhere(tight)
        local_mid: np.ndarray | None = None
        if midlines is not None:
            raw_entry = midlines.get(cid)
            if raw_entry is None:
                raw_entry = midlines.get(str(cid))  # type: ignore[arg-type]
            m_xy = _extract_main_midline_xy(raw_entry)
            if m_xy is not None:
                local_mid = m_xy - np.array([float(x0), float(y0)], dtype=np.float64)

        mid_info = compute_midline_arc_origin(tight, midline_xy=local_mid, pad=p.pad)
        if mid_info["valid"] and mid_info["xy_midarc"] is not None:
            out_fields["XY_MIDARC_row"][sl][tight] = mid_info["xy_midarc"][:, 0]
            out_fields["XY_MIDARC_col"][sl][tight] = mid_info["xy_midarc"][:, 1]
        else:
            out_fields["XY_MIDARC_row"][sl][tight] = np.nan
            out_fields["XY_MIDARC_col"][sl][tight] = np.nan

        use_mid = (
            p.origin_mode == "midarc"
            and mid_info["valid"]
            and mid_info["xy_midarc"] is not None
        )
        coords_uv = mid_info["xy_midarc"] if use_mid else mid_info["xy_centroid"]
        inten_fg = inten[sl][rc[:, 0], rc[:, 1]] if inten is not None else None
        canon = compute_canonical_uv(
            coords_uv,
            intensity_fg=inten_fg,
            bend_threshold=p.bend_threshold,
        )
        out_fields["u_canon"][sl][tight] = canon["uv"][:, 0]
        out_fields["v_canon"][sl][tight] = canon["uv"][:, 1]
        qc_map[cid] = {
            "area_px": int(len(rc)),
            "origin_used": "midarc" if use_mid else "centroid",
            "midarc_valid": bool(mid_info["valid"]),
            "midarc_reason": str(mid_info["reason"]),
            "rms_scale": float(mid_info["rms_scale"]),
            "midarc_length_px": mid_info["length_px"],
            "midarc_bend_ratio": mid_info["bend_ratio"],
            "theta_cam_rad": float(canon["theta_cam_rad"]),
            "theta_cam_deg": float(canon["theta_cam_deg"]),
            "theta_signed_deg": float(canon["theta_signed_deg"]),
            "b_v": float(canon["b_v"]),
            "u_rule": str(canon["u_rule"]),
            "v_rule": str(canon["v_rule"]),
            "eig_ratio": float(canon["eig_ratio"]),
        }

    return {
        "image": out_fields[p.component],
        "fields": out_fields,
        "qc": qc_map,
    }


def _to_pa_table(table: pa.Table | pl.DataFrame) -> pa.Table:
    if isinstance(table, pa.Table):
        return table
    if isinstance(table, pl.DataFrame):
        return table.to_arrow()
    raise TypeError(f"expected pyarrow.Table or polars.DataFrame, got {type(table).__name__}")


def _upsert_pa_col(table: pa.Table, name: str, arr: pa.Array) -> pa.Table:
    field = pa.field(name, arr.type)
    if name in table.column_names:
        return table.set_column(table.column_names.index(name), field, arr)
    return table.append_column(field, arr)


def extract_geometry_table(
    labels: np.ndarray,
    params: GeometryTableParams | Mapping[str, Any] | None = None,
    *,
    intensity: np.ndarray | None = None,
    cells: pa.Table | pl.DataFrame | None = None,
) -> pa.Table | pl.DataFrame:
    """Summarize intrinsic geometric fields and mask position features per cell into a table.

    When ``cells`` is supplied, geometric columns are joined onto ``cells`` by
    ``label`` (preserving the caller's container type: Arrow or Polars).
    Otherwise a new :class:`pyarrow.Table` with one row per label is returned.
    """
    p = (
        params
        if isinstance(params, GeometryTableParams)
        else GeometryTableParams.model_validate(dict(params or {}))
    )
    lbl = _ensure_2d_labels(labels)
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float64)
        if inten.shape != lbl.shape:
            raise ValueError(f"intensity shape {inten.shape} != labels shape {lbl.shape}")
    else:
        inten = None

    intr_params = IntrinsicFieldsParams(
        scale_mode=p.scale_mode,
        w4_mode=p.w4_mode,
        include_curvature=p.include_curvature,
        pad=p.pad,
    )
    pos_params = MaskPositionFieldsParams(
        fill_radius_factor=p.fill_radius_factor,
        fill_min_radius=p.fill_min_radius,
        include_midarc=p.include_canonical_uv,
        include_canonical_uv=p.include_canonical_uv,
        bend_threshold=p.bend_threshold,
        pad=max(2, min(p.pad, 6)),
    )

    batch = FrameBatch(lbl)
    by_label: dict[int, dict[str, Any]] = {}
    for lid in batch.label_ids:
        cid = int(lid)
        sl = batch.slices[cid - 1]
        if sl is None:
            continue
        tight = lbl[sl] == cid
        pad = int(p.pad)
        padded = np.pad(tight, pad, mode="constant", constant_values=False)
        unpad = (slice(pad, pad + tight.shape[0]), slice(pad, pad + tight.shape[1]))

        intr = compute_intrinsic_fields(padded, intr_params)
        pos = compute_mask_position_fields(
            tight,
            pos_params,
            intensity=inten[sl] if inten is not None else None,
        )

        w1_fg = intr["W1"][unpad][tight]
        w4_fg = intr["W4_repaired"][unpad][tight]
        div_fg = intr["W_div"][unpad][tight]
        rel_fg = pos["RELDEPTH"][tight]
        geo_fg = pos["GEOECC_sqrt2"][tight]
        fill_fg = pos["FILL"][tight]

        row: dict[str, Any] = {
            "label": cid,
            "geom_area_px": int(tight.sum()),
            "w1_max": float(np.max(w1_fg)),
            "w1_mean": float(np.mean(w1_fg)),
            "w4_repaired_max": float(np.max(w4_fg)) if intr["qc"]["w4_valid"] else None,
            "w4_repaired_mean": float(np.mean(w4_fg)) if intr["qc"]["w4_valid"] else None,
            "w4_valid": bool(intr["qc"]["w4_valid"]),
            "w4_reason": str(intr["qc"]["w4_reason"]),
            "w_div_min": float(np.min(div_fg)),
            "w_div_max": float(np.max(div_fg)),
            "w_div_std": float(np.std(div_fg)),
            "reldepth_mean": float(np.mean(rel_fg)),
            "reldepth_min": float(np.min(rel_fg)),
            "geoecc_sqrt2_mean": float(np.mean(geo_fg)),
            "geoecc_sqrt2_min": float(np.min(geo_fg)),
            "geoecc_max_diam_px": float(pos["qc"]["geoecc_max_diam_px"]),
            "fill_mean": float(np.mean(fill_fg)),
            "fill_min": float(np.min(fill_fg)),
        }

        if p.include_curvature:
            c_ok = bool(intr["qc"]["curvature_valid"])
            row["curvature_valid"] = c_ok
            if c_ok:
                kp = intr["K_positive"][unpad][tight]
                kn = intr["K_negative"][unpad][tight]
                row["k_pos_mean"] = float(np.mean(kp))
                row["k_pos_max"] = float(np.max(kp))
                row["k_neg_mean"] = float(np.mean(kn))
                row["k_neg_max"] = float(np.max(kn))
            else:
                row["k_pos_mean"] = None
                row["k_pos_max"] = None
                row["k_neg_mean"] = None
                row["k_neg_max"] = None

        if p.include_canonical_uv:
            u_fg = pos["u_canon"][tight]
            v_fg = pos["v_canon"][tight]
            row["midarc_valid"] = bool(pos["qc"]["midarc_valid"])
            row["midarc_length_px"] = (
                float(pos["qc"]["midarc_length_px"])
                if pos["qc"].get("midarc_length_px") is not None
                else None
            )
            row["midarc_bend_ratio"] = (
                float(pos["qc"]["midarc_bend_ratio"])
                if pos["qc"].get("midarc_bend_ratio") is not None
                else None
            )
            row["u_canon_span"] = float(np.ptp(u_fg))
            row["v_canon_span"] = float(np.ptp(v_fg))
            row["v_canon_bend"] = float(pos["qc"].get("b_v", 0.0))
            row["theta_cam_deg"] = float(pos["qc"].get("theta_cam_deg", 0.0))
            row["eig_ratio"] = float(pos["qc"].get("eig_ratio", 1.0))
            row["u_rule"] = str(pos["qc"].get("u_rule", ""))
            row["v_rule"] = str(pos["qc"].get("v_rule", ""))

        by_label[cid] = row

    col_specs: list[tuple[str, pa.DataType]] = [
        ("geom_area_px", pa.int32()),
        ("w1_max", pa.float32()),
        ("w1_mean", pa.float32()),
        ("w4_repaired_max", pa.float32()),
        ("w4_repaired_mean", pa.float32()),
        ("w4_valid", pa.bool_()),
        ("w4_reason", pa.string()),
        ("w_div_min", pa.float32()),
        ("w_div_max", pa.float32()),
        ("w_div_std", pa.float32()),
        ("reldepth_mean", pa.float32()),
        ("reldepth_min", pa.float32()),
        ("geoecc_sqrt2_mean", pa.float32()),
        ("geoecc_sqrt2_min", pa.float32()),
        ("geoecc_max_diam_px", pa.float32()),
        ("fill_mean", pa.float32()),
        ("fill_min", pa.float32()),
    ]
    if p.include_curvature:
        col_specs.extend(
            [
                ("curvature_valid", pa.bool_()),
                ("k_pos_mean", pa.float32()),
                ("k_pos_max", pa.float32()),
                ("k_neg_mean", pa.float32()),
                ("k_neg_max", pa.float32()),
            ]
        )
    if p.include_canonical_uv:
        col_specs.extend(
            [
                ("midarc_valid", pa.bool_()),
                ("midarc_length_px", pa.float32()),
                ("midarc_bend_ratio", pa.float32()),
                ("u_canon_span", pa.float32()),
                ("v_canon_span", pa.float32()),
                ("v_canon_bend", pa.float32()),
                ("theta_cam_deg", pa.float32()),
                ("eig_ratio", pa.float32()),
                ("u_rule", pa.string()),
                ("v_rule", pa.string()),
            ]
        )

    if cells is None:
        ordered_ids = [int(lid) for lid in batch.label_ids]
        arrays: dict[str, pa.Array] = {
            "label": pa.array(ordered_ids, type=pa.int32()),
        }
        for name, dtype in col_specs:
            arrays[name] = pa.array([by_label[cid][name] for cid in ordered_ids], type=dtype)
        return pa.table(arrays)

    base = _to_pa_table(cells)
    if "label" not in base.column_names:
        raise ValueError("cells table must contain a 'label' column")
    row_labels = [int(v) if v is not None else -1 for v in base.column("label").to_pylist()]
    table = base
    for name, dtype in col_specs:
        vals = [by_label[cid][name] if cid in by_label else None for cid in row_labels]
        table = _upsert_pa_col(table, name, pa.array(vals, type=dtype))
    return pl.from_arrow(table) if isinstance(cells, pl.DataFrame) else table
