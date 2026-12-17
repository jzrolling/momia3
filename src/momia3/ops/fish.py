"""FISH & subcellular puncta quantification: Spot-vs-Donut photometry & Hungarian barcode decoding.

- :func:`spot_vs_donut` — local aperture photometry measuring inner spot intensity vs
  outer concentric donut background (with guard ring), returning local SNR,
  spot-to-donut ratio, background-subtracted net intensity, and optional parent cell IDs.
- :func:`link_spots_hungarian` — optimal round-to-round spot linking via the Hungarian
  algorithm (:func:`scipy.optimize.linear_sum_assignment`) with distance gating.
- :func:`decode_barcodes_hungarian` — decodes multi-round / multi-channel FISH
  intensity vectors against a codebook (direct codebook matching or full round-linking
  + decoding) with cosine distance and second-best margin QC.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
from pydantic import BaseModel, Field
from scipy import optimize
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)

__all__ = [
    "SpotDonutParams",
    "BarcodeDecodeParams",
    "spot_vs_donut",
    "link_spots_hungarian",
    "decode_barcodes_hungarian",
]

_EPS = 1e-8


# ---------------------------------------------------------------------------
# 1. Spot-vs-Donut Local Aperture Photometry
# ---------------------------------------------------------------------------


class SpotDonutParams(BaseModel):
    """Parameters of :func:`spot_vs_donut`."""

    spot_radius: float = Field(
        1.5, gt=0.2, le=15.0, description="Inner circular spot aperture radius (px)"
    )
    donut_inner_radius: float = Field(
        2.5, gt=0.5, le=20.0, description="Inner radius of background donut ring (px; guard gap > spot_radius)"
    )
    donut_outer_radius: float = Field(
        4.5, gt=1.0, le=30.0, description="Outer radius of background donut ring (px)"
    )
    min_snr: float = Field(
        3.0, ge=0.0, description="Minimum local SNR (net / local_noise_sigma) to pass QC"
    )
    min_ratio: float = Field(
        1.2, ge=0.0, description="Minimum spot_mean / donut_median ratio to pass QC"
    )


def spot_vs_donut(
    image: np.ndarray,
    spots: np.ndarray,
    labels: np.ndarray | None = None,
    params: SpotDonutParams | None = None,
) -> pa.Table:
    """Measure local Spot-vs-Donut photometry for every detected ``(y, x)`` spot.

    Parameters
    ----------
    image : numpy.ndarray
        2D fluorescence intensity image.
    spots : numpy.ndarray
        ``(K, 2)`` array of ``(y, x)`` spot coordinates (e.g. from ``find_puncta``).
    labels : numpy.ndarray, optional
        2D integer instance-label image to record each spot's parent ``cell_label``.
    params : SpotDonutParams, optional
        Aperture radii and QC thresholds.

    Returns
    -------
    pyarrow.Table
        One row per spot with ``spot_id``, ``y``, ``x``, ``cell_label``,
        ``spot_mean``, ``spot_max``, ``spot_sum``, ``donut_median``,
        ``donut_mean``, ``donut_sigma``, ``net_intensity``, ``integrated_net``,
        ``spot_to_donut_ratio``, ``local_snr``, ``passed_qc``.
    """
    params = params or SpotDonutParams()
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"spot_vs_donut expects a 2D image, got {img.shape}")
    pts = np.asarray(spots, dtype=np.float64)
    if pts.size == 0:
        pts = np.empty((0, 2), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"spots must have shape (K, 2), got {pts.shape}")

    lbl = np.asarray(labels) if labels is not None else None
    if lbl is not None and lbl.shape != img.shape:
        raise ValueError(f"labels shape {lbl.shape} != image shape {img.shape}")

    r_spot = float(params.spot_radius)
    r_in = max(float(params.donut_inner_radius), r_spot + 0.25)
    r_out = max(float(params.donut_outer_radius), r_in + 1.0)
    pad = int(np.ceil(r_out))

    h, w = img.shape
    n = pts.shape[0]
    spot_ids = np.arange(n, dtype=np.int32)
    cell_labels = np.zeros(n, dtype=np.int32)
    spot_mean = np.zeros(n, dtype=np.float32)
    spot_max = np.zeros(n, dtype=np.float32)
    spot_sum = np.zeros(n, dtype=np.float32)
    donut_median = np.zeros(n, dtype=np.float32)
    donut_mean = np.zeros(n, dtype=np.float32)
    donut_sigma = np.zeros(n, dtype=np.float32)
    net_intensity = np.zeros(n, dtype=np.float32)
    integrated_net = np.zeros(n, dtype=np.float32)
    ratio = np.zeros(n, dtype=np.float32)
    snr = np.zeros(n, dtype=np.float32)
    passed = np.zeros(n, dtype=bool)

    for i in range(n):
        cy, cx = float(pts[i, 0]), float(pts[i, 1])
        iy, ix = int(round(cy)), int(round(cx))
        if lbl is not None and 0 <= iy < h and 0 <= ix < w:
            cell_labels[i] = int(lbl[iy, ix])

        y0, y1 = max(0, iy - pad), min(h, iy + pad + 1)
        x0, x1 = max(0, ix - pad), min(w, ix + pad + 1)
        patch = img[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.hypot(yy - cy, xx - cx)

        s_mask = dist <= r_spot
        if not s_mask.any():
            # Ensure at least the nearest center pixel is included
            if 0 <= iy < h and 0 <= ix < w:
                s_vals = np.array([img[iy, ix]], dtype=np.float32)
            else:
                continue
        else:
            s_vals = patch[s_mask]

        d_mask = (dist >= r_in) & (dist <= r_out)
        d_vals = patch[d_mask] if d_mask.any() else patch[~s_mask]
        if d_vals.size == 0:
            d_vals = s_vals

        s_mu = float(s_vals.mean())
        s_mx = float(s_vals.max())
        s_sm = float(s_vals.sum())
        d_med = float(np.median(d_vals))
        d_mu = float(d_vals.mean())
        mad = float(np.median(np.abs(d_vals - d_med)))
        d_sig = 1.4826 * mad
        if d_sig <= _EPS:
            d_sig = float(d_vals.std())

        net = s_mu - d_med
        int_net = float(np.sum(s_vals - d_med))
        rat = s_mu / max(abs(d_med), _EPS)
        local_snr = net / max(d_sig, _EPS)

        spot_mean[i] = s_mu
        spot_max[i] = s_mx
        spot_sum[i] = s_sm
        donut_median[i] = d_med
        donut_mean[i] = d_mu
        donut_sigma[i] = d_sig
        net_intensity[i] = net
        integrated_net[i] = int_net
        ratio[i] = rat
        snr[i] = local_snr
        passed[i] = (local_snr >= float(params.min_snr)) and (rat >= float(params.min_ratio))

    return pa.table(
        {
            "spot_id": pa.array(spot_ids, type=pa.int32()),
            "y": pa.array(pts[:, 0].astype(np.float32), type=pa.float32()),
            "x": pa.array(pts[:, 1].astype(np.float32), type=pa.float32()),
            "cell_label": pa.array(cell_labels, type=pa.int32()),
            "spot_mean": pa.array(spot_mean, type=pa.float32()),
            "spot_max": pa.array(spot_max, type=pa.float32()),
            "spot_sum": pa.array(spot_sum, type=pa.float32()),
            "donut_median": pa.array(donut_median, type=pa.float32()),
            "donut_mean": pa.array(donut_mean, type=pa.float32()),
            "donut_sigma": pa.array(donut_sigma, type=pa.float32()),
            "net_intensity": pa.array(net_intensity, type=pa.float32()),
            "integrated_net": pa.array(integrated_net, type=pa.float32()),
            "spot_to_donut_ratio": pa.array(ratio, type=pa.float32()),
            "local_snr": pa.array(snr, type=pa.float32()),
            "passed_qc": pa.array(passed, type=pa.bool_()),
        }
    )


# ---------------------------------------------------------------------------
# 2. Hungarian Round-to-Round Spot Linking & FISH Barcode Decoding
# ---------------------------------------------------------------------------


class BarcodeDecodeParams(BaseModel):
    """Parameters of :func:`decode_barcodes_hungarian`."""

    max_link_distance_px: float = Field(
        3.0, gt=0.0, le=50.0, description="Max Euclidean distance (px) for Hungarian round-to-round spot linking"
    )
    max_cosine_distance: float = Field(
        0.35, ge=0.0, le=2.0, description="Maximum cosine distance (1 - cos_sim) to accept a barcode match"
    )
    min_margin: float = Field(
        0.05, ge=0.0, le=2.0, description="Minimum distance gap between best and second-best barcode"
    )
    normalize_channels: bool = Field(
        True, description="Z-score / scale-normalize each round/channel before cosine matching"
    )
    enforce_unique_assignment: bool = Field(
        False,
        description="If True, use global Hungarian one-to-one assignment between spots and codebook entries",
    )


def link_spots_hungarian(
    anchor_coords: np.ndarray,
    round_coords: Sequence[np.ndarray],
    round_intensities: Sequence[np.ndarray] | None = None,
    *,
    max_distance_px: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Link spots across hybridization rounds using the Hungarian algorithm.

    Parameters
    ----------
    anchor_coords : ``(N, 2)`` array
        Reference spot coordinates in round 0.
    round_coords : sequence of ``(K_r, 2)`` arrays
        Spot coordinates for each round ``r = 0..R-1``.
    round_intensities : sequence of ``(K_r,)`` arrays, optional
        Scalar spot intensities per round (defaults to 1.0 when linked, 0.0 when absent).
    max_distance_px : float
        Maximum allowed linking distance; pairs farther than this are gated out.

    Returns
    -------
    intensity_matrix : ``(N, R)`` float32 array
        Linked spot intensity matrix across ``R`` rounds.
    matched_indices : ``(N, R)`` int32 array
        Index of the matched spot in each round (``-1`` when unmatched).
    """
    anchors = np.asarray(anchor_coords, dtype=np.float64)
    n_anchors = anchors.shape[0]
    n_rounds = len(round_coords)
    intens = np.zeros((n_anchors, n_rounds), dtype=np.float32)
    matched = np.full((n_anchors, n_rounds), -1, dtype=np.int32)
    if n_anchors == 0 or n_rounds == 0:
        return intens, matched

    gate = float(max_distance_px)
    large_cost = gate * 100.0 + 1e3

    for r_idx, r_pts_raw in enumerate(round_coords):
        r_pts = np.asarray(r_pts_raw, dtype=np.float64)
        if r_pts.size == 0:
            continue
        r_vals = (
            np.asarray(round_intensities[r_idx], dtype=np.float32)
            if round_intensities is not None
            else np.ones(r_pts.shape[0], dtype=np.float32)
        )
        dist_mat = cdist(anchors, r_pts, metric="euclidean")
        cost = np.where(dist_mat <= gate, dist_mat, large_cost)
        row_ind, col_ind = optimize.linear_sum_assignment(cost)
        for ri, ci in zip(row_ind, col_ind):
            if dist_mat[ri, ci] <= gate:
                matched[ri, r_idx] = int(ci)
                intens[ri, r_idx] = float(r_vals[ci])

    return intens, matched


def decode_barcodes_hungarian(
    spot_intensities: np.ndarray,
    codebook: Mapping[str, Sequence[float]] | np.ndarray,
    *,
    codebook_names: Sequence[str] | None = None,
    params: BarcodeDecodeParams | None = None,
) -> pa.Table:
    """Decode ``(N, D)`` multi-round/channel spot intensities against a ``(M, D)`` codebook.

    Supports both independent per-spot nearest-codebook decoding (with second-best
    margin QC) and global one-to-one Hungarian assignment
    (``params.enforce_unique_assignment=True``).
    """
    params = params or BarcodeDecodeParams()
    X = np.asarray(spot_intensities, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"spot_intensities must be 2D (N, D), got {X.shape}")

    if isinstance(codebook, Mapping):
        names = [str(k) for k in codebook.keys()]
        C = np.asarray([list(v) for v in codebook.values()], dtype=np.float64)
    else:
        C = np.asarray(codebook, dtype=np.float64)
        names = (
            [str(n) for n in codebook_names]
            if codebook_names is not None
            else [f"barcode_{i}" for i in range(C.shape[0])]
        )

    if C.ndim != 2 or C.shape[1] != X.shape[1]:
        raise ValueError(
            f"codebook shape {C.shape} incompatible with spot_intensities shape {X.shape}"
        )
    if len(names) != C.shape[0]:
        raise ValueError(f"codebook_names length ({len(names)}) != codebook rows ({C.shape[0]})")

    n_spots, _ = X.shape
    n_codes = C.shape[0]
    if n_spots == 0 or n_codes == 0:
        return pa.table(
            {
                "spot_id": pa.array([], type=pa.int32()),
                "barcode_index": pa.array([], type=pa.int32()),
                "barcode_name": pa.array([], type=pa.string()),
                "cosine_distance": pa.array([], type=pa.float32()),
                "second_best_margin": pa.array([], type=pa.float32()),
                "passed_qc": pa.array([], type=pa.bool_()),
            }
        )

    Xw = X.copy()
    if params.normalize_channels:
        col_scale = np.percentile(np.abs(Xw), 95.0, axis=0)
        col_scale = np.where(col_scale > _EPS, col_scale, 1.0)
        Xw = Xw / col_scale[None, :]

    x_norm = np.linalg.norm(Xw, axis=1, keepdims=True)
    c_norm = np.linalg.norm(C, axis=1, keepdims=True)
    Xn = Xw / np.where(x_norm > _EPS, x_norm, 1.0)
    Cn = C / np.where(c_norm > _EPS, c_norm, 1.0)

    # Cosine distance in [0, 2]
    cos_sim = np.clip(Xn @ Cn.T, -1.0, 1.0)
    dist = 1.0 - cos_sim
    # Zero-norm spots get maximum distance
    zero_rows = (x_norm[:, 0] <= _EPS)
    if np.any(zero_rows):
        dist[zero_rows, :] = 2.0

    best_idx = np.full(n_spots, -1, dtype=np.int32)
    best_dist = np.full(n_spots, 2.0, dtype=np.float32)
    margin = np.zeros(n_spots, dtype=np.float32)
    passed = np.zeros(n_spots, dtype=bool)

    if params.enforce_unique_assignment:
        row_ind, col_ind = optimize.linear_sum_assignment(dist)
        for ri, ci in zip(row_ind, col_ind):
            d_best = float(dist[ri, ci])
            if n_codes > 1:
                others = np.delete(dist[ri], ci)
                d_second = float(others.min())
            else:
                d_second = 2.0
            m_val = max(0.0, d_second - d_best)
            best_idx[ri] = int(ci)
            best_dist[ri] = d_best
            margin[ri] = m_val
            passed[ri] = (d_best <= float(params.max_cosine_distance)) and (
                m_val >= float(params.min_margin)
            )
    else:
        order = np.argsort(dist, axis=1)
        for ri in range(n_spots):
            ci = int(order[ri, 0])
            d_best = float(dist[ri, ci])
            d_second = float(dist[ri, order[ri, 1]]) if n_codes > 1 else 2.0
            m_val = max(0.0, d_second - d_best)
            best_idx[ri] = ci
            best_dist[ri] = d_best
            margin[ri] = m_val
            passed[ri] = (d_best <= float(params.max_cosine_distance)) and (
                m_val >= float(params.min_margin)
            )

    decoded_names = [
        names[idx] if (ok and idx >= 0) else "unassigned"
        for idx, ok in zip(best_idx, passed)
    ]

    return pa.table(
        {
            "spot_id": pa.array(np.arange(n_spots, dtype=np.int32), type=pa.int32()),
            "barcode_index": pa.array(best_idx, type=pa.int32()),
            "barcode_name": pa.array(decoded_names, type=pa.string()),
            "cosine_distance": pa.array(best_dist, type=pa.float32()),
            "second_best_margin": pa.array(margin, type=pa.float32()),
            "passed_qc": pa.array(passed, type=pa.bool_()),
        }
    )
