"""Comprehensive unit, numerical parity, invariance, DAG/Agent integration, and
headless-core invariant tests for :mod:`momia3.ops.geometry` and
:mod:`momia3.pipeline.geometry_steps`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from pydantic import ValidationError
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

from momia3.ops import geometry as geom
from momia3.ops import measure as measure_ops
from momia3.pipeline import registry
from momia3.pipeline.dag import (
    DagEdgeSpec,
    DagNodeSpec,
    DagWorkflow,
    build_dag_catalog,
    execute_dag,
)


# ---------------------------------------------------------------------------
# Synthetic mask fixtures
# ---------------------------------------------------------------------------


def _make_capsule(
    shape: tuple[int, int] = (96, 128),
    center: tuple[float, float] = (48.0, 64.0),
    half_len: float = 24.0,
    radius: float = 8.0,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Synthetic rod/capsule mask rotated by ``angle_deg`` in image coordinates."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    cy, cx = center
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    dx = xx - cx
    dy = yy - cy
    u = c * dx + s * dy
    v = -s * dx + c * dy
    u_clamped = np.clip(u, -half_len, half_len)
    dist2 = (u - u_clamped) ** 2 + v**2
    return dist2 <= (radius**2)


def _make_crescent(
    shape: tuple[int, int] = (96, 96),
    center: tuple[float, float] = (56.0, 48.0),
    arc_radius: float = 24.0,
    tube_radius: float = 7.0,
    span_deg: float = 130.0,
) -> np.ndarray:
    """Strongly bent C-shaped crescent mask (concave inner arc, background centroid)."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    cy, cx = center
    angles = np.linspace(
        -math.radians(span_deg) * 0.5,
        math.radians(span_deg) * 0.5,
        200,
    )
    # Arc bends upward (negative row) around center
    arc_y = cy - arc_radius * np.cos(angles)
    arc_x = cx + arc_radius * np.sin(angles)
    pts = np.column_stack([arc_y, arc_x])
    grid = np.column_stack([yy.ravel(), xx.ravel()])
    d2 = cdist(grid, pts).min(axis=1).reshape(shape)
    return d2 <= tube_radius


def _make_disk(
    shape: tuple[int, int] = (64, 64),
    center: tuple[float, float] = (32.0, 32.0),
    radius: float = 12.0,
) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return ((yy - center[0]) ** 2 + (xx - center[1]) ** 2) <= (radius**2)


def _make_ring(
    shape: tuple[int, int] = (64, 64),
    center: tuple[float, float] = (32.0, 32.0),
    r_outer: float = 18.0,
    r_inner: float = 7.0,
) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    d2 = (yy - center[0]) ** 2 + (xx - center[1]) ** 2
    return (d2 <= r_outer**2) & (d2 >= r_inner**2)


def _make_y_branch(shape: tuple[int, int] = (96, 96)) -> np.ndarray:
    """Three-arm Y-branched mask (3 skeleton endpoints)."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    c = np.array([48.0, 48.0])
    arms = [
        (c, np.array([18.0, 48.0])),
        (c, np.array([72.0, 24.0])),
        (c, np.array([72.0, 72.0])),
    ]
    mask = np.zeros(shape, dtype=bool)
    for a, b in arms:
        ts = np.linspace(0.0, 1.0, 80)[:, None]
        seg = a[None, :] * (1.0 - ts) + b[None, :] * ts
        d = cdist(np.column_stack([yy.ravel(), xx.ravel()]), seg).min(axis=1).reshape(shape)
        mask |= d <= 5.5
    return mask


def _make_teardrop(shape: tuple[int, int] = (80, 112)) -> np.ndarray:
    """Asymmetric rod (wider left pole, narrower right pole) with nonzero u-skew."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    xs = np.linspace(26.0, 86.0, 160)
    radii = np.linspace(11.0, 4.5, 160)
    mask = np.zeros(shape, dtype=bool)
    for x0, rad in zip(xs, radii):
        mask |= ((yy - 40.0) ** 2 + (xx - x0) ** 2) <= (rad**2)
    return mask


def _make_multi_cell_labels() -> tuple[np.ndarray, np.ndarray]:
    """2D label frame containing straight rod (1), crescent (2), and coccus (3) plus intensity."""
    h, w = 160, 220
    labels = np.zeros((h, w), dtype=np.int32)
    m1 = _make_capsule((h, w), center=(40.0, 60.0), half_len=24.0, radius=7.5, angle_deg=10.0)
    m2 = _make_crescent((h, w), center=(120.0, 68.0), arc_radius=20.0, tube_radius=6.0, span_deg=120.0)
    m3 = _make_disk((h, w), center=(75.0, 168.0), radius=11.0)
    labels[m1] = 1
    labels[m2 & (labels == 0)] = 2
    labels[m3 & (labels == 0)] = 3
    yy, xx = np.mgrid[0:h, 0:w]
    intensity = (100.0 + 2.0 * xx + 0.5 * yy).astype(np.float32)
    return labels, intensity


def _brute_force_reldepth_fill(mask: np.ndarray, radius_factor: float = 1.5, min_radius: int = 2):
    """Exact reference implementation matching the native lattice contract."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    fg = np.argwhere(padded)
    bg = np.argwhere(~padded)
    d = cdist(fg, bg).min(axis=1)
    d2 = np.rint(d * d).astype(np.int64)
    p2 = np.rint(cdist(fg, fg) ** 2).astype(np.int64)
    covering = np.where(p2 < d2[None, :], d2[None, :], 0).max(axis=1)
    reldepth = np.sqrt(d2 / np.maximum(covering, 1)).astype(np.float32)
    radius = max(min_radius, int(math.floor(radius_factor * float(d.max()) + 0.5)))
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk_area = float(((yy * yy + xx * xx) <= radius * radius).sum())
    fill = ((p2 <= radius * radius).sum(axis=1) / disk_area).astype(np.float32)
    return reldepth, fill


# ---------------------------------------------------------------------------
# 1. Corner-safe graph & exact GEOECC_sqrt2 tests
# ---------------------------------------------------------------------------


def test_corner_safe_graph_blocks_diagonal_slit_jumps():
    # Two 2x2 squares touching ONLY at a single diagonal corner:
    #   1 1 0 0
    #   1 1 0 0
    #   0 0 1 1
    #   0 0 1 1
    # Corner-safe graph must NOT connect (1,1) to (2,2) because (1,2) and (2,1) are background.
    mask = np.zeros((4, 4), dtype=bool)
    mask[0:2, 0:2] = True
    mask[2:4, 2:4] = True
    vals, info = geom.compute_geoecc_sqrt2(mask)
    assert info["n_components"] == 2
    assert vals.shape == (4, 4)
    assert np.all(vals[~mask] == 0.0)


def test_geoecc_sqrt2_matches_bruteforce_all_pairs_dijkstra():
    for mask in (
        _make_capsule((64, 80), center=(32.0, 40.0), half_len=16.0, radius=5.0, angle_deg=30.0),
        _make_crescent((64, 64), center=(38.0, 32.0), arc_radius=14.0, tube_radius=4.5, span_deg=120.0),
        _make_ring((48, 48), center=(24.0, 24.0), r_outer=14.0, r_inner=6.0),
    ):
        rc = np.argwhere(mask)
        graph = geom.build_corner_safe_graph(rc)
        dist = shortest_path(graph, directed=False)
        ref_raw = dist.max(axis=1)
        ref_norm = (ref_raw / ref_raw.max()).astype(np.float32)

        vals_rc, info_rc = geom.compute_geoecc_sqrt2(rc, as_coords=True)
        vals_2d, info_2d = geom.compute_geoecc_sqrt2(mask)

        assert np.allclose(vals_rc, ref_norm, atol=1e-6)
        assert np.allclose(vals_2d[mask], ref_norm, atol=1e-6)
        assert np.all(vals_2d[~mask] == 0.0)
        assert info_rc["n_components"] == 1
        assert info_2d["n_pixels"] == len(rc)
        assert math.isclose(info_rc["max_diameter_px"], float(ref_raw.max()), rel_tol=1e-6)
        # Takes-Kosters pruning should use far fewer Dijkstra calls than N
        assert info_rc["dijkstra_calls"] < len(rc)


def test_geoecc_sqrt2_45deg_isotropy_beats_manhattan():
    """45-deg rotated rod has much closer diameter to 0-deg rod under sqrt(2) than Manhattan."""
    rod0 = _make_capsule((120, 120), center=(60.0, 60.0), half_len=28.0, radius=7.0, angle_deg=0.0)
    rod45 = _make_capsule((120, 120), center=(60.0, 60.0), half_len=28.0, radius=7.0, angle_deg=45.0)
    _, info0 = geom.compute_geoecc_sqrt2(rod0)
    _, info45 = geom.compute_geoecc_sqrt2(rod45)
    sqrt2_ratio = info45["max_diameter_px"] / info0["max_diameter_px"]

    # Compare against 4-connected Manhattan graph diameter ratio (~sqrt(2) = 1.414)
    def _manhattan_diam(m: np.ndarray) -> float:
        rc = np.argwhere(m)
        g = geom.build_corner_safe_graph(rc)
        # Keep only orthogonal (weight == 1.0) edges
        g_orth = g.copy()
        g_orth.data[g_orth.data > 1.1] = 0.0
        g_orth.eliminate_zeros()
        d0 = shortest_path(g_orth, directed=False, indices=0)
        u = int(np.argmax(d0))
        return float(shortest_path(g_orth, directed=False, indices=u).max())

    manh_ratio = _manhattan_diam(rod45) / _manhattan_diam(rod0)
    assert abs(sqrt2_ratio - 1.0) < 0.05
    assert abs(sqrt2_ratio - 1.0) < abs(manh_ratio - 1.0) * 0.25


def test_geoecc_sqrt2_edge_cases_and_narrow_binary_mask():
    # Empty mask
    empty = np.zeros((10, 10), dtype=bool)
    vals, info = geom.compute_geoecc_sqrt2(empty)
    assert vals.shape == (10, 10) and info["n_pixels"] == 0

    # Single pixel
    single = np.zeros((5, 5), dtype=bool)
    single[2, 2] = True
    vals, info = geom.compute_geoecc_sqrt2(single)
    assert vals.shape == (5, 5)
    assert vals[2, 2] == 0.0 and info["n_pixels"] == 1 and info["max_diameter_px"] == 0.0

    # Narrow (10, 2) binary uint8 mask must NOT be misclassified as (N, 2) coords
    narrow = np.zeros((10, 2), dtype=np.uint8)
    narrow[1:9, :] = 1
    vals_narrow, info_narrow = geom.compute_geoecc_sqrt2(narrow)
    assert vals_narrow.shape == (10, 2)
    assert info_narrow["n_pixels"] == 16
    assert vals_narrow[0, 0] == 0.0
    assert float(vals_narrow[narrow > 0].max()) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. RELDEPTH & FILL parity + edge cases
# ---------------------------------------------------------------------------


def test_reldepth_and_fill_exact_parity_and_single_pixel():
    # Single pixel contract: RELDEPTH=1.0, GEOECC_sqrt2=0.0, FILL=1/13
    single = np.zeros((7, 7), dtype=bool)
    single[3, 3] = True
    res = geom.compute_mask_position_fields(
        single,
        {"include_midarc": False, "include_canonical_uv": False},
    )
    assert res["RELDEPTH"][3, 3] == pytest.approx(1.0, abs=1e-6)
    assert res["GEOECC_sqrt2"][3, 3] == pytest.approx(0.0, abs=1e-6)
    assert res["FILL"][3, 3] == pytest.approx(1.0 / 13.0, abs=1e-6)

    # Rod & ring match exact brute-force cdist reference
    for m in (
        _make_capsule((60, 80), center=(30.0, 40.0), half_len=14.0, radius=5.0),
        _make_ring((48, 48), center=(24.0, 24.0), r_outer=14.0, r_inner=5.0),
    ):
        ref_rd, ref_fill = _brute_force_reldepth_fill(m)
        out = geom.compute_mask_position_fields(
            m, {"include_midarc": False, "include_canonical_uv": False}
        )
        assert np.allclose(out["RELDEPTH"][m], ref_rd, atol=1e-5)
        assert np.allclose(out["FILL"][m], ref_fill, atol=1e-5)
        assert np.all(out["RELDEPTH"][~m] == 0.0)
        assert np.all(out["FILL"][~m] == 0.0)

    # Disconnected 2-component mask computes per component cleanly
    disconn = np.zeros((64, 96), dtype=bool)
    disconn[12:24, 12:36] = True
    disconn[40:52, 60:84] = True
    out_dc = geom.compute_mask_position_fields(
        disconn, {"include_midarc": False, "include_canonical_uv": False}
    )
    assert out_dc["qc"]["n_components_8conn"] == 2
    assert out_dc["qc"]["geoecc_components"] == 2
    assert np.isfinite(out_dc["RELDEPTH"][disconn]).all()
    assert np.isfinite(out_dc["GEOECC_sqrt2"][disconn]).all()
    assert np.isfinite(out_dc["FILL"][disconn]).all()


# ---------------------------------------------------------------------------
# 3. Intrinsic fields: W1, W4_repaired (QC + scale_mode), W_div, no W2/W3
# ---------------------------------------------------------------------------


def test_intrinsic_fields_omits_legacy_w2_w3_and_validates_topologies():
    rod = _make_capsule((96, 128), center=(48.0, 64.0), half_len=24.0, radius=8.0)
    res = geom.compute_intrinsic_fields(rod, {"include_curvature": True})
    assert "W2_sym" not in res
    assert "W3_sym" not in res
    for k in ("W1", "W4_repaired", "W_div", "K_positive", "K_negative"):
        assert k in res
        assert res[k].shape == rod.shape
        assert res[k].dtype == np.float32
        assert np.all(res[k][~rod] == 0.0)
        assert np.isfinite(res[k][rod]).all()
    assert res["qc"]["w4_valid"] is True
    assert res["qc"]["curvature_valid"] is True
    assert float(res["W1"][rod].max()) == pytest.approx(1.0, abs=1e-5)
    assert float(res["W4_repaired"][rod].max()) == pytest.approx(1.0, abs=1e-5)
    assert float(res["W_div"][rod].min()) >= -1.0 - 1e-5
    assert float(res["W_div"][rod].max()) <= 1.0 + 1e-5

    # Strongly bent crescent whose geometric centroid falls in background still succeeds
    # in W4_repaired via foreground seed projection
    cres = _make_crescent(span_deg=185.0)
    res_c = geom.compute_intrinsic_fields(cres)
    assert res_c["qc"]["w4_valid"] is True
    assert res_c["qc"]["background_centroid"] is True
    assert np.isfinite(res_c["W4_repaired"][cres]).all()

    # Holed ring -> W4_repaired strict QC rejects cleanly
    ring = _make_ring()
    res_r = geom.compute_intrinsic_fields(ring)
    assert res_r["qc"]["w4_valid"] is False
    assert res_r["qc"]["w4_reason"] == "hole_no_single_axis_contract"
    assert np.isnan(res_r["W4_repaired"][ring]).all()
    assert np.all(res_r["W4_repaired"][~ring] == 0.0)

    # Disconnected mask -> rejected
    dc = np.zeros((64, 96), dtype=bool)
    dc[10:25, 10:30] = True
    dc[35:50, 60:80] = True
    res_dc = geom.compute_intrinsic_fields(dc)
    assert res_dc["qc"]["w4_valid"] is False
    assert res_dc["qc"]["w4_reason"] == "disconnected_instance"

    # Y-branched mask -> strict repaired rejects, legacy mode succeeds
    y_mask = _make_y_branch()
    res_y_rep = geom.compute_intrinsic_fields(y_mask, {"w4_mode": "repaired"})
    res_y_leg = geom.compute_intrinsic_fields(y_mask, {"w4_mode": "legacy"})
    assert res_y_rep["qc"]["w4_valid"] is False
    assert res_y_rep["qc"]["w4_reason"] == "branched_skeleton_no_single_axis"
    assert res_y_leg["qc"]["w4_valid"] is True
    assert np.isfinite(res_y_leg["W4_repaired"][y_mask]).all()


def test_intrinsic_fields_scale_modes_cross_magnification_invariance():
    rod_1x = _make_capsule((96, 128), center=(48.0, 64.0), half_len=16.0, radius=6.0)
    rod_2x = _make_capsule((160, 224), center=(80.0, 112.0), half_len=32.0, radius=12.0)

    # Dimensionless cell_scale: W1 and W4_repaired share [0, 1] scale & close means across 2x magnification
    r1_cs = geom.compute_intrinsic_fields(rod_1x, {"scale_mode": "cell_scale", "smooth_sigma": 1.0})
    r2_cs = geom.compute_intrinsic_fields(rod_2x, {"scale_mode": "cell_scale", "smooth_sigma": 2.0})
    assert r1_cs["qc"]["w4_valid"] and r2_cs["qc"]["w4_valid"]
    assert float(r1_cs["W1"][rod_1x].max()) == pytest.approx(1.0, abs=1e-5)
    assert float(r2_cs["W1"][rod_2x].max()) == pytest.approx(1.0, abs=1e-5)
    assert abs(float(r1_cs["W1"][rod_1x].mean()) - float(r2_cs["W1"][rod_2x].mean())) < 0.08
    assert abs(float(r1_cs["W4_repaired"][rod_1x].mean()) - float(r2_cs["W4_repaired"][rod_2x].mean())) < 0.08

    # Raw pixel units: 2x rod has ~2x larger W1 and W4 max
    r1_raw = geom.compute_intrinsic_fields(rod_1x, {"scale_mode": "raw_px", "smooth_sigma": 0.0})
    r2_raw = geom.compute_intrinsic_fields(rod_2x, {"scale_mode": "raw_px", "smooth_sigma": 0.0})
    assert r2_raw["W1"][rod_2x].max() / r1_raw["W1"][rod_1x].max() == pytest.approx(2.0, rel=0.12)
    assert r2_raw["W4_repaired"][rod_2x].max() / r1_raw["W4_repaired"][rod_1x].max() == pytest.approx(2.0, rel=0.15)

    # Global pixel constant mode clips to [0, 1]
    r2_glob = geom.compute_intrinsic_fields(
        rod_2x, {"scale_mode": "global_px", "max_radius_px": 50.0, "max_length_px": 200.0}
    )
    assert 0.0 < float(r2_glob["W1"][rod_2x].max()) < 0.5
    assert 0.0 < float(r2_glob["W4_repaired"][rod_2x].max()) < 0.5


def test_intrinsic_fields_border_touching_and_empty_mask():
    # Border-touching mask still computes cleanly without edge corruption
    m = np.zeros((40, 60), dtype=bool)
    m[0:12, 0:34] = True
    res = geom.compute_intrinsic_fields(m)
    assert res["qc"]["touches_edge"] is True
    assert res["qc"]["w4_valid"] is True
    assert np.isfinite(res["W1"][m]).all()
    assert np.isfinite(res["W4_repaired"][m]).all()

    # Empty mask
    empty = np.zeros((32, 32), dtype=bool)
    res_e = geom.compute_intrinsic_fields(empty, {"include_curvature": True})
    assert res_e["qc"]["area_px"] == 0
    assert res_e["qc"]["w4_valid"] is False
    assert np.all(res_e["W1"] == 0.0)


# ---------------------------------------------------------------------------
# 4. Boundary curvature & intracellular propagation (K_positive, K_negative)
# ---------------------------------------------------------------------------


def test_boundary_curvature_reversal_and_seam_invariance():
    theta = np.linspace(0.0, 2.0 * np.pi, 80, endpoint=False)
    outline = np.column_stack([40.0 + 18.0 * np.cos(theta), 40.0 + 10.0 * np.sin(theta)])
    xy0, k0, w0 = geom.compute_boundary_curvature(outline)
    xy_rev, k_rev, w_rev = geom.compute_boundary_curvature(outline[::-1])
    xy_roll, k_roll, w_roll = geom.compute_boundary_curvature(np.roll(outline, 19, axis=0))

    assert np.allclose(xy0, xy_rev, atol=1e-10)
    assert np.allclose(k0, k_rev, atol=1e-10)
    assert np.allclose(w0, w_rev, atol=1e-10)
    assert np.allclose(xy0, xy_roll, atol=1e-10)
    assert np.allclose(k0, k_roll, atol=1e-10)


def test_curvature_propagation_convex_vs_concave_and_scale_invariance():
    disk_1x = _make_disk((80, 80), center=(40.0, 40.0), radius=12.0)
    disk_2x = _make_disk((120, 120), center=(60.0, 60.0), radius=24.0)
    cres = _make_crescent()

    c_d1 = geom.compute_curvature_propagation(disk_1x, params={"scale_mode": "cell_scale"})
    c_d2 = geom.compute_curvature_propagation(disk_2x, params={"scale_mode": "cell_scale"})
    c_cres = geom.compute_curvature_propagation(cres, params={"scale_mode": "raw_px"})

    assert c_d1["qc"]["valid"] and c_d2["qc"]["valid"] and c_cres["qc"]["valid"]
    # Convex disk has positive boundary curvature and negligible negative curvature
    assert float(c_d1["K_positive"][disk_1x].max()) > 0.5
    assert float(c_d1["K_negative"][disk_1x].max()) < 0.05
    # Dimensionless kappa * rms_radius should be close across 2x scale
    assert c_d1["K_positive"][disk_1x].max() == pytest.approx(
        c_d2["K_positive"][disk_2x].max(), rel=0.18
    )
    # Concave crescent has significant negative curvature on inner rim
    assert float(c_cres["K_negative"][cres].max()) > 0.03


# ---------------------------------------------------------------------------
# 5. XY_MIDARC & (u_canon, v_canon) PCA canonical coordinates
# ---------------------------------------------------------------------------


def test_midline_arc_origin_reversal_invariance_and_coccus_fallback():
    rod = _make_capsule((96, 128), center=(48.0, 64.0), half_len=24.0, radius=7.0)
    mid_auto = geom.compute_midline_arc_origin(rod)
    assert mid_auto["valid"] is True
    assert mid_auto["xy_midarc"] is not None
    assert mid_auto["length_px"] > 35.0

    # Explicit polyline reversal invariance (< 1e-9 px)
    pts_xy = np.column_stack([np.linspace(40.0, 88.0, 41), 48.0 + 3.0 * np.sin(np.linspace(0, np.pi, 41))])
    m_fwd = geom.compute_midline_arc_origin(rod, midline_xy=pts_xy)
    m_rev = geom.compute_midline_arc_origin(rod, midline_xy=pts_xy[::-1])
    assert m_fwd["valid"] and m_rev["valid"]
    assert np.allclose(m_fwd["midpoint_rc"], m_rev["midpoint_rc"], atol=1e-9)
    assert np.allclose(m_fwd["xy_midarc"], m_rev["xy_midarc"], atol=1e-6)

    # Coccus (round disk) -> near-circular degenerate -> falls back to centroid for u/v
    disk = _make_disk((64, 64), center=(32.0, 32.0), radius=12.0)
    pos = geom.compute_mask_position_fields(disk)
    assert pos["qc"]["midarc_valid"] is False
    assert pos["qc"]["midarc_reason"] == "near_circular_degenerate"
    assert pos["qc"]["uv_origin"] == "centroid"
    assert np.isfinite(pos["u_canon"][disk]).all()
    assert np.isfinite(pos["v_canon"][disk]).all()


def test_canonical_uv_90_180_270_rotation_invariance():
    """(u_canon, v_canon) is invariant under exact 90/180/270-deg image rotations."""
    cres = _make_crescent((96, 96), center=(54.0, 48.0), arc_radius=22.0, tube_radius=6.5, span_deg=125.0)
    # Build an intensity field with an asymmetric gradient along one arm so +u is unambiguous
    yy, xx = np.mgrid[0:96, 0:96]
    inten = (10.0 + 3.0 * xx).astype(np.float32)

    base = geom.compute_mask_position_fields(cres, intensity=inten)
    assert base["qc"]["midarc_valid"] is True
    assert base["qc"]["v_rule"] == "geometry_bend"
    assert base["qc"]["u_rule"] == "intensity"

    for k in (1, 2, 3):
        cres_rot = np.rot90(cres, k)
        inten_rot = np.rot90(inten, k)
        res_rot = geom.compute_mask_position_fields(cres_rot, intensity=inten_rot)
        assert res_rot["qc"]["v_rule"] == "geometry_bend"
        assert res_rot["qc"]["u_rule"] == "intensity"

        # Rotate the result maps back by -k and compare pixel-for-pixel on foreground!
        u_back = np.rot90(res_rot["u_canon"], -k)
        v_back = np.rot90(res_rot["v_canon"], -k)
        # Allow minor midline sub-pixel discretization tolerance (~2e-2 normalized units)
        assert np.allclose(u_back[cres], base["u_canon"][cres], atol=0.04)
        assert np.allclose(v_back[cres], base["v_canon"][cres], atol=0.04)

    # Pure coordinate rotation invariance (exact < 1e-5) on compute_canonical_uv
    tear = _make_teardrop()
    rc = np.argwhere(tear)
    center, scale = geom._rms_radius_from_rc(rc)
    norm_rc = (rc - center) / scale
    uv0 = geom.compute_canonical_uv(norm_rc)["uv"]
    for deg in (90.0, 180.0, 270.0, 37.0):
        th = math.radians(deg)
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        uv_r = geom.compute_canonical_uv(norm_rc @ rot.T)["uv"]
        assert np.allclose(uv_r, uv0, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Multi-instance frame operators & extract_geometry_table
# ---------------------------------------------------------------------------


def test_frame_level_operators_and_table_joins():
    labels, intensity = _make_multi_cell_labels()

    intr = geom.intrinsic_fields(labels, {"include_curvature": True, "field": "W4_repaired"})
    assert intr["image"].shape == labels.shape
    assert set(intr["qc"].keys()) == {1, 2, 3}
    assert intr["qc"][1]["w4_valid"] and intr["qc"][2]["w4_valid"]
    assert np.all(intr["image"][labels == 0] == 0.0)

    pos = geom.mask_position_fields(labels, {"field": "GEOECC_sqrt2"}, intensity=intensity)
    assert pos["image"].shape == labels.shape
    assert set(pos["qc"].keys()) == {1, 2, 3}
    assert np.isfinite(pos["image"][labels > 0]).all()

    curv = geom.curvature_propagation(labels, {"channel": "K_negative"})
    assert curv["image"].shape == labels.shape
    assert curv["qc"][2]["valid"] is True
    assert float(curv["fields"]["K_negative"][labels == 2].max()) > float(
        curv["fields"]["K_negative"][labels == 3].max()
    )

    canon = geom.canonical_coordinates(labels, {"component": "u_canon"}, intensity=intensity)
    assert canon["image"].shape == labels.shape
    assert set(canon["qc"].keys()) == {1, 2, 3}

    # Standalone Arrow table
    tbl = geom.extract_geometry_table(labels, intensity=intensity)
    assert isinstance(tbl, pa.Table)
    assert tbl.num_rows == 3
    for col in (
        "label",
        "w1_max",
        "w4_repaired_max",
        "w4_valid",
        "reldepth_mean",
        "geoecc_sqrt2_mean",
        "fill_mean",
        "k_pos_max",
        "k_neg_max",
        "u_canon_span",
        "v_canon_bend",
    ):
        assert col in tbl.column_names

    # Join onto upstream cells table (both Arrow & Polars preserved)
    cells_pa = measure_ops.labels_to_cells(labels, 0, 0, intensity={"ch0": intensity})
    joined_pa = geom.extract_geometry_table(labels, intensity=intensity, cells=cells_pa)
    assert isinstance(joined_pa, pa.Table)
    assert joined_pa.num_rows == cells_pa.num_rows
    assert "geoecc_sqrt2_mean" in joined_pa.column_names

    cells_pl = pl.from_arrow(cells_pa)
    joined_pl = geom.extract_geometry_table(labels, intensity=intensity, cells=cells_pl)
    assert isinstance(joined_pl, pl.DataFrame)
    assert joined_pl.height == cells_pl.height
    assert "w4_repaired_max" in joined_pl.columns

    # Empty frame returns empty valid table & zero arrays
    empty_lbl = np.zeros((32, 32), dtype=np.int32)
    assert geom.extract_geometry_table(empty_lbl).num_rows == 0
    assert np.all(geom.intrinsic_fields(empty_lbl)["image"] == 0.0)
    assert np.all(geom.mask_position_fields(empty_lbl)["image"] == 0.0)


# ---------------------------------------------------------------------------
# 7. Registry, Tier guardrails, DAG execution, Magic Wand, & Agent search_ops
# ---------------------------------------------------------------------------


def test_registry_tiers_pydantic_validation_and_dag_execution():
    expected_tiers = {
        "geometry.intrinsic_fields": "core",
        "geometry.mask_position_fields": "core",
        "geometry.curvature_propagation": "advanced",
        "geometry.canonical_coordinates": "advanced",
        "geometry.extract_geometry_table": "advanced",
    }

    catalog = build_dag_catalog()
    for op_name, tier in expected_tiers.items():
        assert op_name in registry.REGISTRY
        spec = registry.get(op_name)
        assert spec.tier == tier
        # JSON-serializable describe() and MCP export
        desc_json = json.dumps(registry.describe(op_name))
        assert op_name in desc_json

        assert op_name in catalog
        dag_desc = catalog[op_name]
        assert dag_desc.tier == tier
        assert dag_desc.category == "geometry"
        assert dag_desc.available is True

    # Core tier budget guardrail (must remain within [25, 55])
    core_ops = [d for d in catalog.values() if d.tier == "core"]
    adv_ops = [d for d in catalog.values() if d.tier == "advanced"]
    assert 25 <= len(core_ops) <= 55
    assert len(adv_ops) >= 25

    # Pydantic validation rejects invalid params
    with pytest.raises(ValidationError):
        geom.IntrinsicFieldsParams(smooth_sigma=-1.0)
    with pytest.raises(ValidationError):
        geom.IntrinsicFieldsParams(scale_mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        geom.MaskPositionFieldsParams(field="W2_sym")  # type: ignore[arg-type]

    # End-to-end headless DAG execution through all 5 geometry operators
    labels, intensity = _make_multi_cell_labels()
    phase = np.where(labels > 0, 200.0, 20.0).astype(np.float32)

    wf = DagWorkflow(
        name="geometry_e2e",
        nodes=[
            DagNodeSpec(id="src", op="gui.channel_source", title="Phase", params={"channel": "Phase"}),
            DagNodeSpec(
                id="thr",
                op="segment.threshold_segment",
                title="Threshold",
                params={"method": "otsu", "dark_foreground": False, "min_size": 20},
            ),
            DagNodeSpec(id="lbl", op="segment.mask_to_labels", title="Labels", params={}),
            DagNodeSpec(id="out", op="outline.extract_outlines", title="Outlines", params={}),
            DagNodeSpec(id="mid", op="midline.extract_midlines", title="Midlines", params={}),
            DagNodeSpec(
                id="intr",
                op="geometry.intrinsic_fields",
                title="Intrinsic",
                params={"field": "W4_repaired", "scale_mode": "cell_scale"},
            ),
            DagNodeSpec(
                id="pos",
                op="geometry.mask_position_fields",
                title="Mask Pos",
                params={"field": "GEOECC_sqrt2"},
            ),
            DagNodeSpec(
                id="curv",
                op="geometry.curvature_propagation",
                title="Curvature",
                params={"channel": "K_positive"},
            ),
            DagNodeSpec(
                id="canon",
                op="geometry.canonical_coordinates",
                title="Canonical",
                params={"component": "u_canon"},
            ),
            DagNodeSpec(
                id="tbl",
                op="geometry.extract_geometry_table",
                title="Geom Table",
                params={"include_curvature": True, "include_canonical_uv": True},
            ),
        ],
        edges=[
            DagEdgeSpec("src", "image", "thr", "image"),
            DagEdgeSpec("thr", "mask", "lbl", "mask"),
            DagEdgeSpec("lbl", "labels", "out", "labels"),
            DagEdgeSpec("lbl", "labels", "mid", "labels"),
            DagEdgeSpec("out", "outlines", "mid", "outlines"),
            DagEdgeSpec("lbl", "labels", "intr", "labels"),
            DagEdgeSpec("lbl", "labels", "pos", "labels"),
            DagEdgeSpec("src", "image", "pos", "intensity"),
            DagEdgeSpec("lbl", "labels", "curv", "labels"),
            DagEdgeSpec("out", "outlines", "curv", "outlines"),
            DagEdgeSpec("lbl", "labels", "canon", "labels"),
            DagEdgeSpec("mid", "midlines", "canon", "midlines"),
            DagEdgeSpec("src", "image", "canon", "intensity"),
            DagEdgeSpec("lbl", "labels", "tbl", "labels"),
            DagEdgeSpec("src", "image", "tbl", "intensity"),
        ],
        active_node="tbl",
    )

    result = execute_dag(
        wf,
        sources={"Phase": phase},
        bounds=(0, phase.shape[0], 0, phase.shape[1]),
        catalog=catalog,
        keep_all_outputs=True,
        tolerate_incomplete=False,
    )
    assert result.node_outputs["intr"].kind == "image"
    assert result.node_outputs["intr"].data.shape == phase.shape
    assert result.node_outputs["pos"].kind == "image"
    assert result.node_outputs["pos"].data.shape == phase.shape
    assert result.node_outputs["curv"].kind == "image"
    assert result.node_outputs["canon"].kind == "image"
    assert result.node_outputs["tbl"].kind == "table"
    assert result.cells_table is not None
    assert result.cells_table.height == 3
    assert "geoecc_sqrt2_mean" in result.cells_table.columns
    assert "w4_repaired_max" in result.cells_table.columns


def test_magic_wand_and_bilingual_agent_search_ops():
    from momia3.agent.harness import build_core_capability_map
    from momia3.agent.tools import dispatch_tool
    from momia3.gui.magic_wand import build_wand_catalog

    catalog = build_dag_catalog()
    cap_map = build_core_capability_map(catalog)
    assert "geometry.intrinsic_fields" in cap_map
    assert "geometry.mask_position_fields" in cap_map
    # Advanced ops stay out of core capability map
    assert "geometry.curvature_propagation" not in cap_map
    assert "geometry.canonical_coordinates" not in cap_map
    assert "geometry.extract_geometry_table" not in cap_map
    assert len(cap_map) < 2500

    # Magic Wand catalog discovers all 5 geometry ops
    wand = build_wand_catalog()
    for op_name in (
        "geometry.intrinsic_fields",
        "geometry.mask_position_fields",
        "geometry.curvature_propagation",
        "geometry.canonical_coordinates",
        "geometry.extract_geometry_table",
    ):
        assert op_name in wand

    class _StubCtrl:
        def get_catalog(self):
            return catalog

    ctrl = _StubCtrl()
    for query, expected in (
        ("intrinsic geometry", "geometry.intrinsic_fields"),
        ("geodesic eccentricity", "geometry.mask_position_fields"),
        ("内禀几何", "geometry.intrinsic_fields"),
        ("测地偏心率", "geometry.mask_position_fields"),
        ("曲率传播", "geometry.curvature_propagation"),
        ("规范坐标", "geometry.canonical_coordinates"),
        ("几何特征", "geometry.extract_geometry_table"),
    ):
        out = dispatch_tool(ctrl, "search_ops", {"query": query})
        assert out.ok, out.error
        op_names = [item["op"] for item in out.data["ops"]]
        assert expected in op_names[:3], f"query={query!r} returned {op_names[:5]}"


# ---------------------------------------------------------------------------
# 8. Subprocess strict headless-core invariant check
# ---------------------------------------------------------------------------


def test_headless_core_invariant_subprocess():
    # 1) Subprocess runtime check: importing geometry ops, pipeline steps, and DAG
    #    must never pull in GUI/rendering backends (qtpy, PyQt, PySide, napari, vispy, matplotlib).
    code = (
        "import sys; "
        "import momia3.ops.geometry, momia3.pipeline.geometry_steps, momia3.pipeline.dag; "
        "banned = ('qtpy', 'PyQt', 'PySide', 'napari', 'vispy', 'matplotlib'); "
        "bad = [m for m in sys.modules if any(k in m for k in banned)]; "
        "assert not bad, f'Forbidden GUI/plotting modules imported by headless core: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # 2) Direct AST check: neither ops/geometry.py nor pipeline/geometry_steps.py
    #    contains any import of GUI, plotting, or torch modules.
    import ast
    from pathlib import Path

    forbidden_roots = {"qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6", "napari", "vispy", "torch", "matplotlib"}
    for mod in (geom, __import__("momia3.pipeline.geometry_steps", fromlist=["_prov"])):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots
