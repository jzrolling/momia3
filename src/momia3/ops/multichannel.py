"""Multi-channel calibration operators: PICASSO spectral unmixing & global channel drift.

- :func:`masked_mosaic_picasso` — blind spectral unmixing via masked mutual-information
  (or correlation) minimization (Seo et al., *Nature Communications* 2022; port of
  ``momia2``'s ``masked_mosaic_picasso``). Output matrix follows ``momia3.Project``'s
  exact convention ``np.einsum("cyx,ck->kyx", arr, matrix)``.
- :func:`apply_picasso_matrix` — fast on-the-fly application of a fitted ``(C, C)``
  unmixing matrix to a ``(C, H, W)`` stack.
- :func:`drift_corr_global` — globally consistent multi-channel registration
  (chromatic aberration / filter-wheel shift) via pairwise phase cross-correlation
  and confidence-weighted least-squares graph optimization.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy import ndimage, optimize
from skimage.registration import phase_cross_correlation

logger = logging.getLogger(__name__)

__all__ = [
    "PicassoParams",
    "GlobalDriftParams",
    "apply_picasso_matrix",
    "fit_picasso_matrix",
    "masked_mosaic_picasso",
    "drift_corr_global",
]

_EPS = 1e-8


# ---------------------------------------------------------------------------
# 1. PICASSO Blind Spectral Unmixing
# ---------------------------------------------------------------------------


class PicassoParams(BaseModel):
    """Parameters of :func:`masked_mosaic_picasso`."""

    n_iter: int = Field(
        6, ge=1, le=50, description="Outer coordinate-descent unmixing iterations"
    )
    metric: Literal["mi", "correlation"] = Field(
        "mi",
        description="Independence objective: mutual information ('mi') or absolute Pearson correlation ('correlation')",
    )
    n_bins: int = Field(
        64, ge=8, le=256, description="2D histogram bins for mutual information estimation"
    )
    max_samples: int = Field(
        50_000,
        ge=500,
        le=500_000,
        description="Maximum foreground pixels sampled per iteration for fast fitting",
    )
    alpha_max: float = Field(
        1.5, gt=0.0, le=5.0, description="Upper bound on pairwise bleed-through coefficient"
    )
    step_scale: float = Field(
        0.8,
        gt=0.1,
        le=1.0,
        description="Damping factor applied to each coordinate update for stability",
    )
    bg_percentile: float = Field(
        5.0,
        ge=0.0,
        le=50.0,
        description="Optional per-channel low-percentile background floor subtracted before fitting (0 disables)",
    )
    clip_nonnegative: bool = Field(
        True, description="Clamp unmixed fluorescence intensities at >= 0"
    )
    seed: int = Field(42, description="Random seed for pixel subsampling")


def _mutual_information_1d(x: np.ndarray, y: np.ndarray, n_bins: int = 64) -> float:
    """Fast histogram-based mutual information I(X; Y) in nats."""
    x_lo, x_hi = float(x.min()), float(x.max())
    y_lo, y_hi = float(y.min()), float(y.max())
    if x_hi - x_lo <= _EPS or y_hi - y_lo <= _EPS:
        return 0.0
    hist2d, _, _ = np.histogram2d(
        x, y, bins=int(n_bins), range=((x_lo, x_hi), (y_lo, y_hi))
    )
    total = float(hist2d.sum())
    if total <= 0.0:
        return 0.0
    pxy = hist2d / total
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0.0
    denom = (px * py)[nz]
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / np.maximum(denom, 1e-15))))


def _abs_correlation_1d(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - float(x.mean())
    yc = y - float(y.mean())
    denom = float(np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)))
    if denom <= _EPS:
        return 0.0
    return abs(float(np.dot(xc, yc)) / denom)


def apply_picasso_matrix(
    images: np.ndarray,
    matrix: np.ndarray,
    *,
    clip_nonnegative: bool = True,
) -> np.ndarray:
    """Apply a ``(C, C)`` PICASSO unmixing matrix to ``(C, H, W)`` or ``(N, C, H, W)``.

    Matches ``momia3.Project``'s convention: ``np.einsum("cyx,ck->kyx", arr, matrix)``.
    """
    arr = np.asarray(images, dtype=np.float32)
    mat = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 3:
        out = np.einsum("cyx,ck->kyx", arr, mat)
    elif arr.ndim == 4:
        out = np.einsum("ncyx,ck->nkyx", arr, mat)
    else:
        raise ValueError(f"apply_picasso_matrix expects 3D (C,H,W) or 4D (N,C,H,W), got {arr.shape}")
    if clip_nonnegative:
        out = np.maximum(out, np.float32(0.0))
    return np.asarray(out, dtype=np.float32)


def fit_picasso_matrix(
    images: np.ndarray,
    mask: np.ndarray | None = None,
    params: PicassoParams | None = None,
) -> np.ndarray:
    """Estimate a ``(C, C)`` spectral unmixing matrix from multi-channel fluorescence data.

    Parameters
    ----------
    images : numpy.ndarray
        ``(C, H, W)`` or ``(N, C, H, W)`` fluorescence array with ``C >= 2``.
    mask : numpy.ndarray, optional
        Boolean/label foreground mask ``(H, W)`` or ``(N, H, W)`` restricting estimation
        to cellular signal pixels (``masked_mosaic_picasso``).
    params : PicassoParams, optional
        Optimization parameters.

    Returns
    -------
    numpy.ndarray
        ``(C, C)`` float32 unmixing matrix such that
        ``unmixed = np.einsum("cyx,ck->kyx", images, matrix)``.
    """
    params = params or PicassoParams()
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]  # (1, C, H, W)
    if arr.ndim != 4:
        raise ValueError(f"fit_picasso_matrix expects (C,H,W) or (N,C,H,W), got {arr.shape}")
    n_frames, n_ch, h, w = arr.shape
    if n_ch < 2:
        return np.eye(n_ch, dtype=np.float32)

    # Flatten to (N_pix, C) using foreground mask when provided
    if mask is not None:
        m = np.asarray(mask) > 0
        if m.ndim == 2 and n_frames == 1:
            m = m[None, ...]
        if m.shape != (n_frames, h, w):
            raise ValueError(f"mask shape {m.shape} does not match image spatial shape {(n_frames, h, w)}")
        pix = np.transpose(arr, (0, 2, 3, 1))[m]  # (K, C)
        if pix.shape[0] < 64:
            logger.warning("PICASSO mask has <64 pixels (%d); falling back to full frame", pix.shape[0])
            pix = np.transpose(arr, (0, 2, 3, 1)).reshape(-1, n_ch)
    else:
        pix = np.transpose(arr, (0, 2, 3, 1)).reshape(-1, n_ch)

    pix = pix.astype(np.float64, copy=True)
    if params.bg_percentile > 0.0:
        floors = np.percentile(pix, float(params.bg_percentile), axis=0)
        pix = np.maximum(pix - floors[None, :], 0.0)

    # Subsample pixels deterministically for fast optimization
    rng = np.random.default_rng(int(params.seed))
    if pix.shape[0] > int(params.max_samples):
        idx = rng.choice(pix.shape[0], size=int(params.max_samples), replace=False)
        samples = pix[idx].copy()
    else:
        samples = pix.copy()

    # Work matrix M: current_samples = orig_samples @ M
    mat = np.eye(n_ch, dtype=np.float64)
    cur = samples.copy()

    use_mi = params.metric == "mi"
    n_bins = int(params.n_bins)
    alpha_max = float(params.alpha_max)
    step_scale = float(params.step_scale)

    for _it in range(int(params.n_iter)):
        # For each unordered pair (a, b), evaluate both bleed directions a->b and b->a
        # with non-negative clipping inside the objective and apply the stronger direction
        # to prevent symmetric overshoot.
        step_mat = np.eye(n_ch, dtype=np.float64)
        max_delta = 0.0

        def _fit_dir(src_idx: int, tgt_idx: int) -> tuple[float, float]:
            y_src = cur[:, src_idx]
            y_tgt = cur[:, tgt_idx]
            if float(y_src.std()) <= _EPS or float(y_tgt.std()) <= _EPS:
                return 0.0, 0.0

            def _obj(alpha: float) -> float:
                cand = np.maximum(y_tgt - alpha * y_src, 0.0)
                if use_mi:
                    return _mutual_information_1d(cand, y_src, n_bins=n_bins)
                return _abs_correlation_1d(cand, y_src)

            base_val = _obj(0.0)
            res = optimize.minimize_scalar(
                _obj,
                bounds=(0.0, alpha_max),
                method="bounded",
                options={"xatol": 1e-3, "maxiter": 25},
            )
            gain = max(0.0, base_val - float(res.fun))
            return float(res.x), gain

        for a in range(n_ch):
            for b in range(a + 1, n_ch):
                alpha_ab, gain_ab = _fit_dir(a, b)
                alpha_ba, gain_ba = _fit_dir(b, a)
                if gain_ab >= gain_ba and gain_ab > 1e-4:
                    step = alpha_ab * step_scale
                    if step > 1e-4:
                        step_mat[a, b] -= step
                        if step > max_delta:
                            max_delta = step
                elif gain_ba > 1e-4:
                    step = alpha_ba * step_scale
                    if step > 1e-4:
                        step_mat[b, a] -= step
                        if step > max_delta:
                            max_delta = step

        if max_delta < 2e-3:
            break
        mat = mat @ step_mat
        cur = np.maximum(cur @ step_mat, 0.0)

    # Normalize columns so diagonal entries remain 1.0 (preserves channel intensity scale)
    diag = np.diag(mat).copy()
    safe_diag = np.where(np.abs(diag) > _EPS, diag, 1.0)
    mat = mat / safe_diag[None, :]
    return mat.astype(np.float32)


def masked_mosaic_picasso(
    images: np.ndarray | Mapping[str, np.ndarray],
    mask: np.ndarray | None = None,
    params: PicassoParams | None = None,
) -> tuple[np.ndarray | dict[str, np.ndarray], np.ndarray]:
    """Fit and apply masked PICASSO blind spectral unmixing to multi-channel fluorescence data.

    Returns ``(unmixed, matrix)`` where ``matrix`` is a ``(C, C)`` float32 array compatible
    with :meth:`momia3.Project.save_picasso_calibration`.
    """
    params = params or PicassoParams()
    if isinstance(images, Mapping):
        names = list(images.keys())
        stack = np.stack([np.asarray(images[k], dtype=np.float32) for k in names], axis=0)
        mat = fit_picasso_matrix(stack, mask=mask, params=params)
        unmixed_stack = apply_picasso_matrix(stack, mat, clip_nonnegative=params.clip_nonnegative)
        return {name: unmixed_stack[i] for i, name in enumerate(names)}, mat

    stack = np.asarray(images, dtype=np.float32)
    mat = fit_picasso_matrix(stack, mask=mask, params=params)
    unmixed = apply_picasso_matrix(stack, mat, clip_nonnegative=params.clip_nonnegative)
    return unmixed, mat


# ---------------------------------------------------------------------------
# 2. Multi-Channel Global Drift / Chromatic Registration
# ---------------------------------------------------------------------------


class GlobalDriftParams(BaseModel):
    """Parameters of :func:`drift_corr_global`."""

    reference_channel: int | str = Field(
        0, description="Reference channel index (int) or name (str) anchored at (0, 0) shift"
    )
    mode: Literal["global_ls", "star"] = Field(
        "global_ls",
        description="'global_ls' solves cycle-consistent all-pairs least-squares shifts; 'star' registers directly to reference",
    )
    upsample_factor: int = Field(
        10, ge=1, le=50, description="Subpixel phase cross-correlation upsampling factor"
    )
    max_shift_px: float = Field(
        25.0, gt=0.0, le=500.0, description="Reject pairwise shifts exceeding this radius (px)"
    )
    highpass_sigma: float = Field(
        0.0,
        ge=0.0,
        le=20.0,
        description="Optional Gaussian high-pass sigma subtracted before phase correlation (0 disables)",
    )
    order: Literal[1, 3] = Field(
        1, description="Spline interpolation order when applying subpixel shifts (1=bilinear, 3=cubic)"
    )


def _prep_for_pcc(img: np.ndarray, highpass_sigma: float) -> np.ndarray:
    f = np.asarray(img, dtype=np.float32)
    if highpass_sigma > 0.0:
        f = f - ndimage.gaussian_filter(f, sigma=float(highpass_sigma))
    std = float(f.std())
    if std > _EPS:
        f = (f - float(f.mean())) / std
    return f


def drift_corr_global(
    channels: np.ndarray | Mapping[str, np.ndarray],
    params: GlobalDriftParams | None = None,
) -> tuple[np.ndarray | dict[str, np.ndarray], dict[str, tuple[float, float]]]:
    """Globally consistent subpixel registration across multiple microscopy channels.

    Parameters
    ----------
    channels : ndarray ``(C, H, W)`` or mapping ``{channel_name: (H, W)}``
        Multi-channel 2D frames from the same FOV/timepoint.
    params : GlobalDriftParams, optional
        Registration mode, reference channel, upsampling factor, and shift clamp.

    Returns
    -------
    aligned : ndarray or dict
        Shift-corrected channels in the same container type as ``channels``.
    shifts : dict of str to (dy, dx)
        Estimated subpixel shift applied to each channel to align it onto the
        reference channel.
    """
    params = params or GlobalDriftParams()
    is_dict = isinstance(channels, Mapping)
    if is_dict:
        names = list(channels.keys())
        stack = np.stack([np.asarray(channels[k], dtype=np.float32) for k in names], axis=0)
    else:
        stack = np.asarray(channels, dtype=np.float32)
        if stack.ndim != 3:
            raise ValueError(f"drift_corr_global expects (C, H, W) or dict of 2D arrays, got {stack.shape}")
        names = [f"ch_{i}" for i in range(stack.shape[0])]

    n_ch = stack.shape[0]
    if isinstance(params.reference_channel, str):
        if params.reference_channel not in names:
            raise ValueError(
                f"reference_channel {params.reference_channel!r} not in channels {names}"
            )
        ref_idx = names.index(params.reference_channel)
    else:
        ref_idx = int(params.reference_channel)
        if not (0 <= ref_idx < n_ch):
            raise ValueError(f"reference_channel index {ref_idx} out of range [0, {n_ch})")

    if n_ch == 1:
        shifts_map = {names[0]: (0.0, 0.0)}
        return ({names[0]: stack[0].copy()} if is_dict else stack.copy()), shifts_map

    prepped = [_prep_for_pcc(stack[i], float(params.highpass_sigma)) for i in range(n_ch)]
    upsample = int(params.upsample_factor)
    max_shift = float(params.max_shift_px)

    if params.mode == "star" or n_ch == 2:
        solved_y = np.zeros(n_ch, dtype=np.float64)
        solved_x = np.zeros(n_ch, dtype=np.float64)
        for i in range(n_ch):
            if i == ref_idx:
                continue
            shift, _err, _phase = phase_cross_correlation(
                prepped[ref_idx], prepped[i], upsample_factor=upsample
            )
            dy, dx = float(shift[0]), float(shift[1])
            if np.hypot(dy, dx) <= max_shift:
                solved_y[i] = dy
                solved_x[i] = dx
    else:
        # All-pairs globally consistent least-squares:
        # phase_cross_correlation(I_a, I_b) returns shift_ab such that shifting I_b by shift_ab aligns it to I_a,
        # i.e. x_b - x_a = shift_ab. Anchor x_ref = 0.
        rows: list[np.ndarray] = []
        rhs_y: list[float] = []
        rhs_x: list[float] = []
        weights: list[float] = []

        for a in range(n_ch):
            for b in range(a + 1, n_ch):
                shift, err, _phase = phase_cross_correlation(
                    prepped[a], prepped[b], upsample_factor=upsample
                )
                dy, dx = float(shift[0]), float(shift[1])
                if np.hypot(dy, dx) > max_shift:
                    continue
                # Confidence weight inversely related to normalized RMS error
                w_pair = 1.0 / max(float(err), 0.05)
                row = np.zeros(n_ch, dtype=np.float64)
                row[b] = 1.0
                row[a] = -1.0
                rows.append(row)
                rhs_y.append(dy)
                rhs_x.append(dx)
                weights.append(w_pair)

        # Anchor constraint: x[ref_idx] = 0 with high weight
        anchor = np.zeros(n_ch, dtype=np.float64)
        anchor[ref_idx] = 1.0
        rows.append(anchor)
        rhs_y.append(0.0)
        rhs_x.append(0.0)
        weights.append(1e3)

        A = np.vstack(rows)
        W = np.sqrt(np.asarray(weights, dtype=np.float64))[:, None]
        solved_y, _, _, _ = np.linalg.lstsq(A * W, np.asarray(rhs_y) * W[:, 0], rcond=None)
        solved_x, _, _, _ = np.linalg.lstsq(A * W, np.asarray(rhs_x) * W[:, 0], rcond=None)
        solved_y -= solved_y[ref_idx]
        solved_x -= solved_x[ref_idx]

    aligned = np.empty_like(stack, dtype=np.float32)
    shifts_out: dict[str, tuple[float, float]] = {}
    for i, name in enumerate(names):
        dy, dx = float(solved_y[i]), float(solved_x[i])
        shifts_out[name] = (dy, dx)
        if i == ref_idx or (abs(dy) < 1e-4 and abs(dx) < 1e-4):
            aligned[i] = stack[i]
        else:
            aligned[i] = ndimage.shift(
                stack[i], shift=(dy, dx), order=int(params.order), mode="nearest"
            ).astype(np.float32, copy=False)

    logger.debug("drift_corr_global (%s): shifts=%s", params.mode, shifts_out)
    if is_dict:
        return {name: aligned[i] for i, name in enumerate(names)}, shifts_out
    return aligned, shifts_out
