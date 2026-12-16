"""Preprocessing operators (ARCHITECTURE.md §4.1).

Pure functions on 2D/3D numpy arrays with pydantic v2 parameter models:

- :func:`illumination_correct` — simplified BaSiC-style flatfield/darkfield
  correction (documented simplification: darkfield = temporal median,
  flatfield = gaussian-smoothed temporal mean of the darkfield-subtracted
  stack; the iterative low-rank + smooth-surface optimization of BaSiC is
  replaced by this one-shot estimate, which is sufficient for slowly
  varying illumination).
- :func:`rolling_ball_background_fft` — FFT-convolution approximation of
  the classical rolling-ball background, ported from
  ``momia2/external/mosaic_picasso_torch.py::rolling_ball_fft_background``
  with a mandatory numpy/scipy path (``momia3.backend.Ops`` has no
  rolling-ball primitive, so the kernel convolution is done directly with
  :func:`scipy.signal.fftconvolve`; both paths compute the same normalized
  parabola/ball kernel convolution).
- :func:`drift_correct` — phase cross-correlation drift correction:
  subpixel shifts are estimated **once** per frame pair on the reference
  channel, accumulated into a timeseries, and the *same* cumulative shift
  is applied to every channel via a single Fourier-shift resampling per
  frame.
- :func:`bleach_correct` — single/double exponential bleach correction.
- background_correct - background/illumination suppression with selectable
  estimators: FFT rolling ball, black top-hat, block percentile or block
  median (each restores the image mean so the output keeps the
  bright-background/dark-cell polarity expected by phase-contrast models).
- dual_bandpass - FFT dual-bandpass filter (momia2 port): keeps
  structures between min_structure_px and max_structure_px, removes
  larger illumination background and smaller dust/noise.
- :func:`wavelet_background` — isotropic à trous Starlet B3-spline wavelet
  background removal, ported from
  ``momia2/external/mosaic_picasso_torch.py::wavelet_background`` with a
  SciPy/NumPy path and optional PyTorch separable convolution path.
- :func:`normalize` — unified percentile/gamma normalization with an
  explicit output dtype.
- :func:`denoise` — skimage wrappers (NLM / gaussian / bilateral).

All functions are deterministic, have no side effects, and log through
the module logger.
"""

from __future__ import annotations

import json
import logging
from typing import Callable, Literal, Union

import numpy as np
from numba import njit, prange
from pydantic import BaseModel, Field
from scipy import ndimage, optimize, signal
from skimage import exposure, filters, morphology, restoration
from skimage.registration import phase_cross_correlation

from ..backend import HAS_TORCH, Ops
from ._fast_kernels import (
    deconvolve_deconwolf,
    fast_bilateral_2d,
    fast_canny_2d,
    fast_clahe_2d,
    fast_deconvolve_rl_2d,
    fast_ridge_2d,
    fast_tv_chambolle_2d,
    has_cv2,
    make_psf_2d,
)

logger = logging.getLogger(__name__)

__all__ = [
    "IlluminationParams",
    "RollingBallParams",
    "DriftParams",
    "BleachParams",
    "NormalizeParams",
    "DenoiseParams",
    "BackgroundParams",
    "DualBandpassParams",
    "WaveletBackgroundParams",
    "GaussianBlurParams",
    "MaskedGaussianParams",
    "MedianFilterParams",
    "LoGFilterParams",
    "MultiLoGParams",
    "DoGFilterParams",
    "ConvolveParams",
    "UnsharpMaskParams",
    "EdgeFilterParams",
    "RidgeFilterParams",
    "ContrastEnhanceParams",
    "InvertIntensityParams",
    "GrayMorphParams",
    "ImageMathParams",
    "ScalarMathParams",
    "DeconvolveParams",
    "illumination_correct",
    "dark_correct",
    "hot_pixel_correct",
    "vignetting_correct",
    "rolling_ball_background_fft",
    "shrink_img_local_min",
    "drift_correct",
    "bleach_correct",
    "normalize",
    "denoise",
    "background_correct",
    "dual_bandpass",
    "wavelet_background",
    "gaussian_blur",
    "masked_gaussian",
    "median_filter",
    "log_filter",
    "multi_log",
    "dog_filter",
    "convolve",
    "unsharp_mask",
    "edge_filter",
    "ridge_filter",
    "contrast_enhance",
    "invert_intensity",
    "morph_filter",
    "image_math",
    "scalar_math",
    "deconvolve",
]

_EPS = 1e-12


def _estimate_noise(image: np.ndarray) -> float:
    """Robust noise-sigma estimate (MAD of the high-pass residual).

    Self-contained replacement for ``skimage.restoration.estimate_sigma``
    (which requires the optional PyWavelets dependency): the image is
    high-pass filtered with a 3x3 median filter and the median absolute
    deviation of the residual is scaled by the gaussian consistency
    constant 0.6745.
    """
    residual = image - ndimage.median_filter(image, size=3)
    mad = float(np.median(np.abs(residual)))
    return mad / 0.6745


# ---------------------------------------------------------------------------
# Parameter models
# ---------------------------------------------------------------------------


class IlluminationParams(BaseModel):
    """Parameters of :func:`illumination_correct`."""

    smooth_sigma: float = Field(
        20.0, gt=0, description="Gaussian sigma (px) of the flatfield surface"
    )
    clip_min: float | None = Field(
        0.0,
        description="Lower clip bound of the corrected stack; None disables clipping",
    )


class RollingBallParams(BaseModel):
    """Parameters of :func:`rolling_ball_background_fft`."""

    radius: int = Field(50, ge=1, description="Rolling-ball kernel radius (px)")
    kind: Literal["parabola", "ball"] = Field(
        "parabola", description="Kernel profile: paraboloid or hemisphere"
    )
    shrink_factor: int | None = Field(
        4,
        ge=1,
        description=(
            "Local-min shrink factor applied before the FFT convolution "
            "(momia2 production-path amortization): the background is estimated "
            "on the shrunk image with a radius/shrink_factor kernel and resized "
            "back. None or 1 keeps the exact full-resolution estimate."
        ),
    )


class DriftParams(BaseModel):
    """Parameters of :func:`drift_correct`."""

    upsample_factor: int = Field(
        10, ge=1, description="Subpixel upsampling of the phase-correlation peak"
    )
    reference_channel: str | None = Field(
        None,
        description=(
            "Channel used to estimate shifts when the input is a dict of "
            "channels; None uses the first channel (sorted by name)"
        ),
    )


class BleachParams(BaseModel):
    """Parameters of :func:`bleach_correct`."""

    order: Literal[1, 2] = Field(
        1, description="Number of exponential components of the decay model"
    )


class NormalizeParams(BaseModel):
    """Parameters of :func:`normalize`."""

    lower_percentile: float = Field(
        1.0, ge=0.0, le=100.0, description="Lower intensity percentile"
    )
    upper_percentile: float = Field(
        99.9, ge=0.0, le=100.0, description="Upper intensity percentile"
    )
    gamma: float = Field(1.0, gt=0, description="Gamma applied after rescaling")
    dtype: Literal["uint8", "uint16", "float32"] = Field(
        "float32", description="Explicit output dtype"
    )


class BackgroundParams(BaseModel):
    """Parameters of background_correct.

    Four background estimators are available. All of them subtract an
    estimated background and optionally restore the image mean, so the
    output keeps the original bright-background/dark-object polarity:

    - rolling_ball: FFT rolling-ball convolution (rolling_ball_background_fft).
    - tophat: black top-hat background (grey closing, square structuring
      element of radius radius), suited to dark cells on a bright field.
    - tile_percentile: per-block percentile background, bilinearly upsampled.
    - tile_median: per-block median background, bilinearly upsampled.
    - dual_bandpass: FFT band-pass filter (momia2 port), keeps structures
      between min_structure_px and max_structure_px; restore_mean is not
      applied in this mode.
    - wavelet: isotropic à trous Starlet B3-spline wavelet decomposition
      (momia2 wavelet_background port), subtracting the coarse approximation at
      scale n_scales.

    post_blur_sigma applies a light Gaussian after the correction (0 = off;
    0.8-1.0 is useful before segmentation).
    """

    method: Literal[
        "rolling_ball", "tophat", "tile_percentile", "tile_median", "dual_bandpass", "wavelet"
    ] = Field("rolling_ball", description="Background estimator")
    radius: int = Field(
        50, ge=1, description="Rolling-ball radius / top-hat structuring-element radius (px)"
    )
    kind: Literal["parabola", "ball"] = Field(
        "ball", description="Rolling-ball kernel profile"
    )
    shrink_factor: int | None = Field(
        4, ge=1, description="Rolling-ball shrink factor (None or 1 = exact)"
    )
    block_size: int = Field(
        16, ge=2, description="Block size for tile_percentile/tile_median (px)"
    )
    percentile: float = Field(
        20.0, ge=0, le=100, description="Percentile for tile_percentile"
    )
    min_structure_px: float = Field(
        2.0, gt=0, description="dual_bandpass smallest kept structure (px)"
    )
    max_structure_px: float = Field(
        100.0, gt=0, description="dual_bandpass largest kept structure (px)"
    )
    n_scales: int = Field(
        3, ge=1, le=10, description="Starlet decomposition scales when method is wavelet"
    )
    post_blur_sigma: float = Field(
        0.0, ge=0, description="Gaussian sigma applied after correction (0 = off)"
    )
    restore_mean: bool = Field(
        True, description="Add back the image mean after background subtraction"
    )


class WaveletBackgroundParams(BaseModel):
    """Parameters of :func:`wavelet_background` (momia2 Starlet wavelet port)."""

    n_scales: int = Field(
        3, ge=1, le=10, description="Number of à trous Starlet B3-spline decomposition scales"
    )
    restore_mean: bool = Field(
        False, description="Add back input mean after subtracting the coarse wavelet background"
    )
    post_blur_sigma: float = Field(
        0.0, ge=0, description="Optional post-correction Gaussian blur sigma (0 = off)"
    )
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (numpy/scipy or torch)"
    )


class DualBandpassParams(BaseModel):
    """Parameters of dual_bandpass (momia2 dual-bandpass port).

    The FFT is multiplied by a Gaussian high-pass and low-pass mask: the
    result keeps structures with sizes between min_structure_px and
    max_structure_px, suppressing larger illumination background and
    smaller dust/noise. pixel_microns converts pixels to the filter
    frequency scale (1.0 keeps the units in pixels).
    """

    min_structure_px: float = Field(
        2.0, gt=0, description="Smallest structure kept (px)"
    )
    max_structure_px: float = Field(
        100.0, gt=0, description="Largest structure kept (px)"
    )
    pixel_microns: float = Field(1.0, gt=0, description="Pixel size in microns")


class DenoiseParams(BaseModel):
    """Parameters of :func:`denoise`."""

    method: Literal["nlm", "gaussian", "bilateral", "tv"] = Field(
        "nlm", description="Denoising algorithm (nlm, gaussian, bilateral, tv)"
    )
    sigma: float = Field(
        1.0, gt=0, description="Gaussian sigma / bilateral spatial sigma (px)"
    )
    h: float | None = Field(
        None,
        gt=0,
        description="NLM filtering strength; None derives it from the estimated noise",
    )
    patch_size: int = Field(5, ge=1, description="NLM patch size (px)")
    patch_distance: int = Field(6, ge=1, description="NLM search radius (px)")
    weight: float = Field(
        0.1, gt=0.0, le=10.0, description="Total-variation (tv) regularization weight"
    )
    n_iter: int = Field(
        30, ge=1, le=300, description="Total-variation (tv) Chambolle iterations"
    )
    backend: Literal["auto", "numba", "cv2", "skimage"] = Field(
        "auto",
        description="Compute backend for bilateral/tv (auto prefers cv2/numba acceleration)",
    )


# ---------------------------------------------------------------------------
# Illumination correction (simplified BaSiC)
# ---------------------------------------------------------------------------


def illumination_correct(
    stack: np.ndarray, params: IlluminationParams | None = None
) -> np.ndarray:
    """Flatfield/darkfield correction of a timelapse stack (simplified BaSiC).

    Simplification of the BaSiC low-rank smooth model: instead of
    iteratively fitting a low-rank intensity component plus a smooth
    shading surface, the darkfield is estimated once as the per-pixel
    temporal median and the flatfield as the gaussian-smoothed temporal
    mean of the darkfield-subtracted stack. The flatfield is normalized to
    unit mean so corrected intensities keep their original scale.

    Parameters
    ----------
    stack : numpy.ndarray
        Timelapse of shape ``(t, y, x)``, any real dtype.
    params : IlluminationParams, optional
        Smoothing sigma and clipping bound.

    Returns
    -------
    numpy.ndarray
        Corrected stack, float32, shape ``(t, y, x)``:
        ``(stack - darkfield) / flatfield``.
    """
    params = params or IlluminationParams()
    stack = np.asarray(stack)
    if stack.ndim != 3:
        raise ValueError(f"illumination_correct expects (t, y, x), got {stack.shape}")
    if stack.shape[0] < 2:
        logger.warning("illumination_correct on a single frame; returning float copy")
        return stack.astype(np.float32)

    work = stack.astype(np.float32, copy=False)
    darkfield = np.median(work, axis=0)
    subtracted = work - darkfield[None, :, :]
    flatfield = np.mean(subtracted, axis=0)
    flatfield = ndimage.gaussian_filter(flatfield, sigma=params.smooth_sigma)
    flatfield = np.where(
        np.abs(flatfield) < _EPS, np.float32(1.0), flatfield / np.mean(flatfield)
    )
    corrected = subtracted / flatfield[None, :, :].astype(np.float32)
    if params.clip_min is not None:
        corrected = np.maximum(corrected, np.float32(params.clip_min))
    logger.debug(
        "illumination_correct: t=%d, sigma=%.1f", stack.shape[0], params.smooth_sigma
    )
    return corrected.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Rolling-ball background (FFT approximation)
# ---------------------------------------------------------------------------


def _rolling_ball_kernel(radius: int, kind: str) -> np.ndarray:
    """Normalized 2D rolling-ball kernel (paraboloid or hemisphere).

    Same kernel definition as
    ``momia2/external/mosaic_picasso_torch.py::rolling_ball_fft_background``.
    """
    size = 2 * radius + 1
    ax = np.arange(size, dtype=np.float32) - float(radius)
    d2 = ax[:, None] ** 2 + ax[None, :] ** 2
    r2 = float(radius) ** 2
    if kind == "ball":
        kernel = np.sqrt(np.clip(r2 - d2, 0.0, None))
    elif kind == "parabola":
        kernel = np.clip(r2 - d2, 0.0, None)
    else:
        raise ValueError(f"kind must be 'ball' or 'parabola', got {kind!r}")
    return kernel / (kernel.sum() + _EPS)


def shrink_img_local_min(image: np.ndarray, shrink_factor: int = 4) -> np.ndarray:
    """Block-minimum downsample (pure-function port of momia2's numba
    ``shrink_img_local_min``).

    The image is divided into ``shrink_factor`` × ``shrink_factor`` blocks
    over its top-left ``(r // s) * s`` × ``(c // s) * c`` region (trailing
    rows/columns are dropped, exactly as in momia2) and each block is
    replaced by its minimum — dark objects (cells) therefore do not raise
    the estimated background after upsampling. Vectorized equivalent of
    momia2's ``@jit`` double loop; values are identical.

    Parameters
    ----------
    image : numpy.ndarray
        2D image ``(y, x)``.
    shrink_factor : int
        Block side (px).

    Returns
    -------
    numpy.ndarray
        Shrunk image ``(y // s, x // s)``, same dtype as ``image``.
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"shrink_img_local_min expects a 2D image, got {image.shape}")
    s = int(shrink_factor)
    if s < 1:
        raise ValueError(f"shrink_factor must be >= 1, got {shrink_factor}")
    r, c = image.shape
    r_s, c_s = int(r / s), int(c / s)
    if r_s == 0 or c_s == 0:
        raise ValueError(
            f"shrink_factor {s} too large for image shape {image.shape}"
        )
    cropped = image[: r_s * s, : c_s * s]
    return cropped.reshape(r_s, s, c_s, s).min(axis=(1, 3))


@njit(cache=True)
def _shrink_min_nb(frame: np.ndarray, s: int, out: np.ndarray) -> np.ndarray:
    """Numba hot-path twin of :func:`shrink_img_local_min` (float32).

    Single streaming pass over the image; min is exact, so values are
    identical to the vectorized numpy reference (verified in
    ``tests/test_preprocess.py``) while avoiding its two reduction
    temporaries (~2.6 ms → ~0.3 ms at 1024²).
    """
    r_s, c_s = out.shape
    for bi in range(r_s):
        y0 = bi * s
        for bj in range(c_s):
            x0 = bj * s
            m = frame[y0, x0]
            for dy in range(s):
                for dx in range(s):
                    v = frame[y0 + dy, x0 + dx]
                    if v < m:
                        m = v
            out[bi, bj] = m
    return out


@njit(cache=True, parallel=True)
def _upsample_subtract_nb(
    background_s: np.ndarray, frame: np.ndarray, out: np.ndarray
) -> np.ndarray:
    """Fused bilinear upsample of the shrunk background + subtraction.

    Center-aligned bilinear interpolation with edge clamping — the same
    coordinate convention and border handling as
    ``skimage.transform.resize(..., order=1, anti_aliasing=True)`` at
    upscale factors (anti-aliasing is a no-op when upsampling, so the
    interpolation math is identical). Fusing the upsample with the
    subtraction in one numba pass avoids skimage's generic warping
    overhead, which measured ~12.5 ms for 256²→1024² — slower than the
    exact full-resolution FFT path itself and the reason a plain
    ``resize`` composition caps the shrink-path speedup far below its
    target. Numerics match the resize-based composition to float32
    rounding (Pearson ≈ 1.0; see ``tests/test_preprocess.py``). Rows are
    independent, so the outer loop runs in parallel; each output pixel is
    written exactly once, keeping results deterministic.
    """
    h_s, w_s = background_s.shape
    h, w = frame.shape
    scale_y = h_s / h
    scale_x = w_s / w
    one = np.float32(1.0)
    for i in prange(h):
        sy = (i + 0.5) * scale_y - 0.5
        if sy < 0.0:
            sy = 0.0
        elif sy > h_s - 1.0:
            sy = h_s - 1.0
        y0 = int(sy)
        y1 = min(y0 + 1, h_s - 1)
        fy = np.float32(sy - y0)
        wy0 = one - fy
        for j in range(w):
            sx = (j + 0.5) * scale_x - 0.5
            if sx < 0.0:
                sx = 0.0
            elif sx > w_s - 1.0:
                sx = w_s - 1.0
            x0 = int(sx)
            x1 = min(x0 + 1, w_s - 1)
            fx = np.float32(sx - x0)
            wx0 = one - fx
            top = background_s[y0, x0] * wx0 + background_s[y0, x1] * fx
            bot = background_s[y1, x0] * wx0 + background_s[y1, x1] * fx
            out[i, j] = frame[i, j] - (top * wy0 + bot * fy)
    return out


def rolling_ball_background_fft(
    image: np.ndarray, params: RollingBallParams | None = None
) -> np.ndarray:
    """Rolling-ball background subtraction via FFT convolution.

    The smooth background is estimated by convolving the image with a
    normalized parabola/ball kernel and subtracted. This is the FFT-based
    approximation ported from momia2's ``rolling_ball_fft_background``;
    the numpy/scipy path (:func:`scipy.signal.fftconvolve`) is mandatory
    and matches the torch FFT path of momia2 up to float precision (the
    centered ``mode="same"`` crop is equivalent to momia2's manual
    ``kh//2`` crop because the kernel is symmetric).

    When ``params.shrink_factor`` is greater than 1 (the default), the
    convolution runs on a local-min shrunk image
    (:func:`shrink_img_local_min`, the same amortization momia2's
    production path applies to its numba kernel) with a
    ``radius / shrink_factor`` kernel (matching momia2's
    ``rolling_ball.radius`` scaling) and the background is upsampled back
    with a fused bilinear-upsample + subtract numba kernel
    (:func:`_upsample_subtract_nb`; same center-aligned bilinear math as
    ``skimage.transform.resize(order=1)``, whose generic warping overhead
    otherwise caps the speedup — documented deviation). The shrunk
    estimate tracks the exact full-resolution one at Pearson ≥ 0.995 on
    the benchmark shading phantom (see ``tests/test_preprocess.py``). Set
    ``shrink_factor`` to None or 1 for the exact full-resolution path.

    Parameters
    ----------
    image : numpy.ndarray
        2D image ``(y, x)`` or 3D stack ``(t, y, x)`` (filtered per frame).
    params : RollingBallParams, optional
        Kernel radius, profile and shrink factor.

    Returns
    -------
    numpy.ndarray
        Background-subtracted image, float32, same shape as ``image``.
    """
    params = params or RollingBallParams()
    image = np.asarray(image)
    if image.ndim not in (2, 3):
        raise ValueError(
            f"rolling_ball_background_fft expects 2D or (t, y, x), got {image.shape}"
        )
    work = image.astype(np.float32, copy=False)
    shrink = params.shrink_factor if params.shrink_factor is not None else 1

    if shrink > 1:
        radius_s = max(1, int(round(params.radius / shrink)))
        kernel = _rolling_ball_kernel(radius_s, params.kind)

        def _subtract(frame: np.ndarray) -> np.ndarray:
            frame = np.ascontiguousarray(frame, dtype=np.float32)
            r_s, c_s = frame.shape[0] // shrink, frame.shape[1] // shrink
            if r_s == 0 or c_s == 0:
                raise ValueError(
                    f"shrink_factor {shrink} too large for image shape {frame.shape}"
                )
            shrunk = np.empty((r_s, c_s), dtype=np.float32)
            _shrink_min_nb(frame, shrink, shrunk)
            background_s = np.ascontiguousarray(
                signal.fftconvolve(shrunk, kernel, mode="same"), dtype=np.float32
            )
            out = np.empty_like(frame)
            return _upsample_subtract_nb(background_s, frame, out)

    else:
        kernel = _rolling_ball_kernel(params.radius, params.kind)

        def _subtract(frame: np.ndarray) -> np.ndarray:
            background = signal.fftconvolve(frame, kernel, mode="same")
            return frame - background

    if image.ndim == 2:
        out = _subtract(work)
    else:
        out = np.empty_like(work)
        for t in range(work.shape[0]):
            out[t] = _subtract(work[t])
    logger.debug(
        "rolling_ball_background_fft: radius=%d kind=%s shrink=%s shape=%s",
        params.radius,
        params.kind,
        shrink,
        image.shape,
    )
    return out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Drift correction (phase cross-correlation)
# ---------------------------------------------------------------------------


def _fourier_shift_image(image: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """Subpixel shift of a 2D image, dispatched through ``backend.Ops``.

    Falls back to the scipy FFT path (``ndimage.fourier_shift`` applied to
    the image's FFT) when torch is unavailable; both are the Fourier shift
    theorem with wrap-around borders.
    """
    ops = Ops()
    return ops.fourier_shift(image, shift)


def drift_correct(
    stack: Union[np.ndarray, dict[str, np.ndarray]],
    params: DriftParams | None = None,
) -> tuple[Union[np.ndarray, dict[str, np.ndarray]], np.ndarray]:
    """Correct whole-field drift of a timelapse by phase cross-correlation.

    Pairwise shifts between consecutive frames are estimated **once** on
    the reference channel with
    :func:`skimage.registration.phase_cross_correlation`
    (subpixel, ``upsample_factor``), accumulated into a per-frame
    timeseries, and the *same* cumulative shift is applied to every
    channel of a frame via a single Fourier-shift resampling
    (:meth:`momia3.backend.Ops.fourier_shift`).

    Parameters
    ----------
    stack : numpy.ndarray or dict of str to numpy.ndarray
        Single-channel timelapse ``(t, y, x)``, or a dict mapping channel
        names to ``(t, y, x)`` stacks of identical shape.
    params : DriftParams, optional
        Upsampling factor and reference-channel selection.

    Returns
    -------
    corrected : numpy.ndarray or dict of str to numpy.ndarray
        Drift-corrected stack(s), float32, same structure as ``stack``.
    shifts : numpy.ndarray
        Cumulative ``(t, 2)`` float32 shifts ``(dy, dx)`` relative to
        frame 0; ``shifts[0] == (0, 0)``.
    """
    params = params or DriftParams()
    if isinstance(stack, dict):
        if not stack:
            raise ValueError("drift_correct received an empty channel dict")
        names = sorted(stack)
        ref_name = params.reference_channel or names[0]
        if ref_name not in stack:
            raise KeyError(f"reference channel {ref_name!r} not in channels {names}")
        channels = dict(stack)
    else:
        channels = {"image": np.asarray(stack)}
        ref_name = "image"

    reference = np.asarray(channels[ref_name])
    if reference.ndim != 3:
        raise ValueError(f"drift_correct expects (t, y, x), got {reference.shape}")
    n_frames = reference.shape[0]
    for name, arr in channels.items():
        if np.asarray(arr).shape != reference.shape:
            raise ValueError(
                f"channel {name!r} shape {np.asarray(arr).shape} does not match "
                f"reference shape {reference.shape}"
            )

    shifts = np.zeros((n_frames, 2), dtype=np.float32)
    for t in range(1, n_frames):
        pair_shift, _, _ = phase_cross_correlation(
            reference[t - 1].astype(np.float32, copy=False),
            reference[t].astype(np.float32, copy=False),
            upsample_factor=params.upsample_factor,
        )
        # phase_cross_correlation(ref, mov) returns the *correction* that
        # aligns mov onto ref; cumulative sum registers frame t onto frame 0.
        shifts[t] = shifts[t - 1] + np.asarray(pair_shift, dtype=np.float32)

    corrected: dict[str, np.ndarray] = {}
    for name, arr in channels.items():
        work = np.asarray(arr)
        out = np.empty(reference.shape, dtype=np.float32)
        for t in range(n_frames):
            if np.all(shifts[t] == 0.0):
                out[t] = work[t].astype(np.float32, copy=False)
            else:
                out[t] = _fourier_shift_image(
                    work[t].astype(np.float32, copy=False), tuple(shifts[t])
                )
        corrected[name] = out

    logger.debug(
        "drift_correct: %d frame(s), max |shift| = %.2f px",
        n_frames,
        float(np.abs(shifts).max()) if n_frames else 0.0,
    )
    if isinstance(stack, dict):
        return corrected, shifts
    return corrected["image"], shifts


# ---------------------------------------------------------------------------
# Bleach correction (exponential fit)
# ---------------------------------------------------------------------------


def _double_exp(t: np.ndarray, a1: float, tau1: float, a2: float, tau2: float) -> np.ndarray:
    """Double-exponential decay model."""
    return a1 * np.exp(-t / tau1) + a2 * np.exp(-t / tau2)


def bleach_correct(
    stack: np.ndarray, params: BleachParams | None = None
) -> np.ndarray:
    """Bleach correction by exponential fitting of the mean intensity trace.

    Fits ``I(t) = a * exp(-t / tau)`` (``order=1``, via a robust log-linear
    fit) or ``I(t) = a1 * exp(-t/tau1) + a2 * exp(-t/tau2)`` (``order=2``,
    via :func:`scipy.optimize.curve_fit`) to the per-frame mean intensity
    and divides the fitted decay out, preserving the frame-0 level.

    Parameters
    ----------
    stack : numpy.ndarray
        Timelapse of shape ``(t, y, x)``.
    params : BleachParams, optional
        Number of exponential components.

    Returns
    -------
    numpy.ndarray
        Bleach-corrected stack, float32, same shape as ``stack``.
    """
    params = params or BleachParams()
    stack = np.asarray(stack)
    if stack.ndim != 3:
        raise ValueError(f"bleach_correct expects (t, y, x), got {stack.shape}")
    work = stack.astype(np.float32, copy=False)
    n_frames = work.shape[0]
    if n_frames < 2:
        return work.copy()

    t = np.arange(n_frames, dtype=np.float64)
    trace = work.reshape(n_frames, -1).mean(axis=1).astype(np.float64)

    fitted: np.ndarray
    if params.order == 1 or np.any(trace <= 0):
        if params.order == 2 and np.any(trace <= 0):
            logger.warning(
                "non-positive mean intensities; falling back to order=1 fit"
            )
        slope, intercept = np.polyfit(t, np.log(np.maximum(trace, _EPS)), 1)
        fitted = np.exp(intercept + slope * t)
    else:
        span = max(float(n_frames - 1), 1.0)
        try:
            popt, _ = optimize.curve_fit(
                _double_exp,
                t,
                trace,
                p0=(trace[0] / 2.0, span / 3.0, trace[0] / 2.0, span * 3.0),
                bounds=([0.0, 1e-3, 0.0, 1e-3], [np.inf, np.inf, np.inf, np.inf]),
                maxfev=10000,
            )
            fitted = _double_exp(t, *popt)
        except (RuntimeError, ValueError) as exc:
            logger.warning("double-exponential fit failed (%s); using order=1", exc)
            slope, intercept = np.polyfit(t, np.log(trace), 1)
            fitted = np.exp(intercept + slope * t)

    fitted = np.maximum(fitted, _EPS)
    gain = (fitted[0] / fitted).astype(np.float32)
    corrected = work * gain[:, None, None]
    logger.debug("bleach_correct: order=%d, frames=%d", params.order, n_frames)
    return corrected.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalize(image: np.ndarray, params: NormalizeParams | None = None) -> np.ndarray:
    """Percentile/gamma normalization with an explicit output dtype.

    Maps the ``[lower_percentile, upper_percentile]`` intensity range to
    ``[0, 1]``, applies ``gamma``, and casts to the requested dtype with
    bounds clipping (``uint8`` → ``[0, 255]``, ``uint16`` → ``[0, 65535]``,
    ``float32`` → ``[0, 1]``).

    Parameters
    ----------
    image : numpy.ndarray
        2D image or ``(t, y, x)`` stack; percentiles are computed over the
        whole array so a stack shares one intensity mapping.
    params : NormalizeParams, optional
        Percentiles, gamma and output dtype.

    Returns
    -------
    numpy.ndarray
        Normalized image with dtype ``params.dtype``.
    """
    params = params or NormalizeParams()
    if params.upper_percentile < params.lower_percentile:
        raise ValueError(
            f"upper_percentile ({params.upper_percentile}) must be >= "
            f"lower_percentile ({params.lower_percentile})"
        )
    work = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(work, [params.lower_percentile, params.upper_percentile])
    if hi - lo < _EPS:
        logger.warning("normalize: degenerate intensity range; returning zeros")
        out = np.zeros_like(work)
    else:
        out = np.clip((work - lo) / (hi - lo), 0.0, 1.0)
    if params.gamma != 1.0:
        out = out ** np.float32(params.gamma)
    if params.dtype == "uint8":
        return np.round(out * 255.0).astype(np.uint8)
    if params.dtype == "uint16":
        return np.round(out * 65535.0).astype(np.uint16)
    return out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Denoising
# ---------------------------------------------------------------------------



def _block_background(
    image: np.ndarray, block_size: int, percentile: float | None
) -> np.ndarray:
    """Block-wise percentile/median background, bilinearly upsampled."""
    h, w = image.shape
    block = max(2, min(int(block_size), max(2, min(h, w) // 4)))
    bh, bw = max(1, h // block), max(1, w // block)
    hs, ws = bh * block, bw * block
    blocks = (
        image[:hs, :ws]
        .reshape(bh, block, bw, block)
        .transpose(0, 2, 1, 3)
        .reshape(bh, bw, block * block)
    )
    if percentile is None:
        small = np.median(blocks, axis=2).astype(np.float32)
    else:
        small = np.percentile(blocks, float(percentile), axis=2).astype(np.float32)
    background = ndimage.zoom(small, (h / bh, w / bw), order=1)
    return np.asarray(background[:h, :w], dtype=np.float32)



def _dual_bandpass_2d(
    image: np.ndarray, min_structure_px: float, max_structure_px: float, pixel_microns: float
) -> np.ndarray:
    h, w = image.shape
    u_max = round(1.0 / float(pixel_microns), 3) / 2.0
    u_axis = np.linspace(-u_max / 2.0, u_max / 2.0, w)
    v_axis = np.linspace(-u_max / 2.0, u_max / 2.0, h)
    u_mat, v_mat = np.meshgrid(u_axis, v_axis)
    freq = np.sqrt(u_mat ** 2 + v_mat ** 2)
    min_scale = float(min_structure_px) * float(pixel_microns)
    max_scale = float(max_structure_px) * float(pixel_microns)
    highpass = np.exp(-((freq * min_scale) ** 2))
    lowpass = 1.0 - np.exp(-((freq * max_scale) ** 2))
    spectrum = np.fft.fftshift(np.fft.fft2(image - np.mean(image)))
    filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * highpass * lowpass)).real
    filtered = filtered - filtered.min()
    return filtered.astype(np.float32)


def dual_bandpass(
    image: np.ndarray, params: DualBandpassParams | None = None
) -> np.ndarray:
    """FFT dual-bandpass filter (momia2 port).

    Keeps structures between params.min_structure_px and
    params.max_structure_px: larger-scale illumination and smaller-scale
    noise/dust are suppressed. The result is shifted to non-negative values
    (float32) and keeps the original image polarity, so it can be chained
    into normalize or used directly for visualisation/feature extraction.

    Parameters
    ----------
    image : numpy.ndarray
        2D image or (t, y, x) stack (filtered per frame).
    params : DualBandpassParams, optional
        Structure-size limits and pixel size.

    Returns
    -------
    numpy.ndarray
        Filtered image, float32, same shape as the input.
    """
    params = params or DualBandpassParams()
    if params.min_structure_px >= params.max_structure_px:
        raise ValueError("min_structure_px must be smaller than max_structure_px")
    work = np.asarray(image, dtype=np.float32)
    if work.ndim == 3:
        return np.stack([dual_bandpass(plane, params) for plane in work])
    if work.ndim != 2:
        raise ValueError(f"dual_bandpass expects 2D or (t, y, x), got {work.shape}")
    return _dual_bandpass_2d(
        work,
        float(params.min_structure_px),
        float(params.max_structure_px),
        float(params.pixel_microns),
    )


_STARLET_B3 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0


def _starlet_background_2d(
    image: np.ndarray,
    n_scales: int,
    backend: Literal["auto", "numpy", "torch"] = "auto",
) -> np.ndarray:
    """Coarse Starlet (à trous B3-spline) approximation background of a 2D image."""
    h, w = image.shape
    max_pad = 2 * (2 ** (n_scales - 1))
    use_torch = (
        backend == "torch"
        or (backend == "auto" and HAS_TORCH and min(h, w) > max_pad)
    )
    if use_torch and HAS_TORCH and min(h, w) > max_pad:
        import torch
        import torch.nn.functional as _F

        ops = _resolve_ops(backend)
        t = ops.xp(image.astype(np.float32, copy=False))
        dev = t.device if hasattr(t, "device") else None
        b3 = torch.tensor(_STARLET_B3, device=dev, dtype=torch.float32)
        cur = t
        for scale in range(n_scales):
            step = 2 ** scale
            ksize = 4 * step + 1
            pad = ksize // 2
            k = torch.zeros(ksize, device=dev, dtype=torch.float32)
            k[0::step] = b3
            batch = cur.unsqueeze(0).unsqueeze(0)
            row_pad = _F.pad(batch, (pad, pad, 0, 0), mode="reflect")
            out = _F.conv2d(row_pad, k.view(1, 1, 1, ksize))
            col_pad = _F.pad(out, (0, 0, pad, pad), mode="reflect")
            cur = _F.conv2d(col_pad, k.view(1, 1, ksize, 1)).squeeze(0).squeeze(0)
        return np.asarray(cur.detach().cpu().numpy(), dtype=np.float32)

    cur_np = np.asarray(image, dtype=np.float32)
    for scale in range(n_scales):
        step = 2 ** scale
        k = np.zeros(4 * step + 1, dtype=np.float32)
        k[0::step] = _STARLET_B3
        cur_np = ndimage.convolve1d(cur_np, k, axis=1, mode="mirror")
        cur_np = ndimage.convolve1d(cur_np, k, axis=0, mode="mirror")
    return np.asarray(cur_np, dtype=np.float32)


def wavelet_background(
    image: np.ndarray, params: WaveletBackgroundParams | None = None
) -> np.ndarray:
    """Starlet (à trous B3-spline) wavelet background removal (momia2 port).

    Decomposes the image with an isotropic undecimated B3-spline wavelet
    transform across ``params.n_scales`` scales, takes the coarsest smooth
    approximation as the background, and subtracts it from the input.

    Parameters
    ----------
    image : numpy.ndarray
        2D image or ``(t, y, x)`` stack (processed per frame).
    params : WaveletBackgroundParams, optional
        Number of decomposition scales, mean restoration, and compute backend.

    Returns
    -------
    numpy.ndarray
        Background-subtracted ``float32`` image with the same shape as ``image``.
    """
    params = params or WaveletBackgroundParams()
    work = np.asarray(image, dtype=np.float32)
    if work.ndim == 3:
        return np.stack([wavelet_background(plane, params) for plane in work])
    if work.ndim != 2:
        raise ValueError(f"wavelet_background expects 2D or (t, y, x), got {work.shape}")
    if params.backend == "torch" and not HAS_TORCH:
        raise RuntimeError("torch backend requested for wavelet_background, but torch is not installed")

    bg = _starlet_background_2d(work, int(params.n_scales), backend=params.backend)
    out = work - bg
    if params.restore_mean:
        out = out + float(work.mean())
    if params.post_blur_sigma > 0:
        out = ndimage.gaussian_filter(out, float(params.post_blur_sigma))
    return np.asarray(out, dtype=np.float32)


def background_correct(
    image: np.ndarray, params: BackgroundParams | None = None
) -> np.ndarray:
    """Background/illumination suppression with selectable estimators.

    Estimates a smooth background and subtracts it; with
    params.restore_mean the image mean is added back so the output keeps
    the bright-background/dark-object polarity used by phase-contrast
    segmentation models. A light Gaussian can be applied afterwards
    (post_blur_sigma).

    Parameters
    ----------
    image : numpy.ndarray
        2D image or (t, y, x) stack (filtered per frame).
    params : BackgroundParams, optional
        Estimator selection and its parameters.

    Returns
    -------
    numpy.ndarray
        Corrected image, float32, same shape as the input.
    """
    params = params or BackgroundParams()
    work = np.asarray(image, dtype=np.float32)
    if work.ndim == 3:
        return np.stack([background_correct(plane, params) for plane in work])
    if work.ndim != 2:
        raise ValueError(f"background_correct expects 2D or (t, y, x), got {work.shape}")

    method = str(params.method)
    if method == "dual_bandpass":
        corrected = dual_bandpass(
            work,
            DualBandpassParams(
                min_structure_px=float(params.min_structure_px),
                max_structure_px=float(params.max_structure_px),
            ),
        )
        if params.post_blur_sigma > 0:
            corrected = ndimage.gaussian_filter(
                corrected, float(params.post_blur_sigma)
            )
        return corrected.astype(np.float32, copy=False)
    if method == "rolling_ball":
        residual = rolling_ball_background_fft(
            work,
            RollingBallParams(
                radius=int(params.radius),
                kind=params.kind,
                shrink_factor=params.shrink_factor,
            ),
        )
    elif method == "tophat":
        size = 2 * int(params.radius) + 1
        background = ndimage.grey_closing(work, size=(size, size))
        residual = work - background
    elif method == "tile_percentile":
        background = _block_background(
            work, int(params.block_size), float(params.percentile)
        )
        residual = work - background
    elif method == "tile_median":
        background = _block_background(work, int(params.block_size), None)
        residual = work - background
    elif method == "wavelet":
        background = _starlet_background_2d(work, int(params.n_scales), backend="auto")
        residual = work - background
    else:  # pragma: no cover - Literal validation guards this
        raise ValueError(f"unknown background method: {method}")

    corrected = residual + (float(work.mean()) if params.restore_mean else 0.0)
    if params.post_blur_sigma > 0:
        corrected = ndimage.gaussian_filter(corrected, float(params.post_blur_sigma))
    return corrected.astype(np.float32, copy=False)


def denoise(image: np.ndarray, params: DenoiseParams | None = None) -> np.ndarray:
    """Denoise a 2D image with skimage algorithms.

    Parameters
    ----------
    image : numpy.ndarray
        2D image, any real dtype (converted to float32 internally).
    params : DenoiseParams, optional
        Algorithm selection and parameters. ``"nlm"`` uses
        :func:`skimage.restoration.denoise_nl_means` with the noise level
        estimated by a MAD high-pass estimator (self-contained;
        ``skimage.restoration.estimate_sigma`` needs the optional
        PyWavelets dependency);
        ``"gaussian"`` uses :func:`scipy.ndimage.gaussian_filter`;
        ``"bilateral"`` uses :func:`skimage.restoration.denoise_bilateral`.

    Returns
    -------
    numpy.ndarray
        Denoised image, float32.
    """
    params = params or DenoiseParams()
    work = np.asarray(image, dtype=np.float32)
    if work.ndim != 2:
        raise ValueError(f"denoise expects a 2D image, got {work.shape}")

    if params.method == "gaussian":
        out = ndimage.gaussian_filter(work, sigma=params.sigma)
    elif params.method == "bilateral":
        out = fast_bilateral_2d(
            work,
            sigma_color=params.sigma * float(work.std() + _EPS),
            sigma_spatial=params.sigma,
            backend=params.backend,
        )
    elif params.method == "tv":
        out = fast_tv_chambolle_2d(
            work,
            weight=float(params.weight),
            n_iter=int(params.n_iter),
            backend=params.backend,
        )
    else:  # nlm
        sigma_est = _estimate_noise(work)
        h = params.h if params.h is not None else max(0.8 * sigma_est, _EPS)
        out = restoration.denoise_nl_means(
            work,
            h=h,
            sigma=sigma_est,
            patch_size=params.patch_size,
            patch_distance=params.patch_distance,
            fast_mode=True,
            preserve_range=True,
        )
    logger.debug("denoise: method=%s", params.method)
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Camera-level corrections: dark/bias, hot/dead pixels, vignetting
# ---------------------------------------------------------------------------


class DarkCorrectionParams(BaseModel):
    """Parameters of dark_correct."""

    offset: float | None = Field(
        None,
        description="Explicit dark/bias offset; None estimates it from the border",
    )
    border_px: int = Field(
        8, ge=1, description="Border width used for the robust offset estimate"
    )
    estimate_mode: Literal["border_median", "frame_min"] = Field(
        "border_median", description="Offset estimator used when offset is None"
    )
    clip_min: float | None = Field(
        0.0, description="Clip the corrected image at this lower bound; None disables"
    )


def _frames_of(image: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr[None, ...], True
    if arr.ndim == 3:
        return arr, False
    raise ValueError(f"expected a 2-D image or a (t, y, x) stack, got {arr.shape}")


def _estimate_frame_offset(frame: np.ndarray, params: DarkCorrectionParams) -> float:
    h, w = frame.shape
    bw = min(int(params.border_px), max(1, min(h, w) // 2))
    if params.estimate_mode == "frame_min":
        return float(np.min(frame))
    border = np.concatenate(
        [
            frame[:bw, :].ravel(),
            frame[-bw:, :].ravel(),
            frame[:, :bw].ravel(),
            frame[:, -bw:].ravel(),
        ]
    )
    return float(np.median(border))


def dark_correct(
    image: np.ndarray,
    params: DarkCorrectionParams | None = None,
    dark: np.ndarray | None = None,
) -> np.ndarray:
    """Subtract a camera dark/bias frame or a per-frame estimated offset.

    The correction is image - dark - offset. If dark is supplied it may be a
    2-D frame or the same (t, y, x) stack; otherwise the offset is taken from
    params.offset or estimated per frame from the image border (camera
    overscan/border is normally free of sample signal).
    """
    params = params or DarkCorrectionParams()
    frames, single = _frames_of(np.asarray(image))
    work = frames.astype(np.float32, copy=True)
    if dark is not None:
        dark_arr = np.asarray(dark, dtype=np.float32)
        if dark_arr.ndim == 2:
            work -= dark_arr[None, ...]
        elif dark_arr.ndim == 3:
            if dark_arr.shape[0] != work.shape[0]:
                raise ValueError(
                    f"dark stack has {dark_arr.shape[0]} frames, image has {work.shape[0]}"
                )
            work -= dark_arr
        else:
            raise ValueError(f"dark must be 2-D or (t, y, x), got {dark_arr.shape}")
    if params.offset is not None:
        work -= np.float32(params.offset)
    elif dark is None:
        offsets = np.array(
            [_estimate_frame_offset(frame, params) for frame in work],
            dtype=np.float32,
        )
        work -= offsets[:, None, None]
    if params.clip_min is not None:
        np.maximum(work, np.float32(params.clip_min), out=work)
    return work[0] if single else work


class HotPixelParams(BaseModel):
    """Parameters of hot_pixel_correct."""

    kernel_size: int = Field(
        3, ge=3, description="Odd local-median kernel size (px)"
    )
    threshold: float = Field(
        5.0, gt=0.0, description="Detection threshold; units depend on mode"
    )
    mode: Literal["sigma", "absolute"] = Field(
        "sigma",
        description="sigma uses robust residual sigma; absolute uses raw intensity units",
    )
    polarity: Literal["both", "hot", "dead"] = Field(
        "both", description="Correct positive hot pixels, negative dead pixels, or both"
    )


def _correct_hot_pixels_frame(frame: np.ndarray, params: HotPixelParams) -> np.ndarray:
    k = int(params.kernel_size)
    if k % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {k}")
    local = ndimage.median_filter(frame, size=k, mode="reflect")
    residual = frame - local
    if params.mode == "sigma":
        med = float(np.median(residual))
        mad = float(np.median(np.abs(residual - med)))
        sigma = max(1.4826 * mad, _EPS)
        threshold = float(params.threshold) * sigma
    else:
        threshold = float(params.threshold)
    out = frame.copy()
    bad = np.zeros(frame.shape, dtype=bool)
    if params.polarity in ("both", "hot"):
        bad |= residual > threshold
    if params.polarity in ("both", "dead"):
        bad |= residual < -threshold
    out[bad] = local[bad]
    return out


def hot_pixel_correct(
    image: np.ndarray, params: HotPixelParams | None = None
) -> np.ndarray:
    """Replace hot/dead pixels by their local median.

    Pixels whose residual to a local median deviates by more than threshold
    robust sigmas (or absolute units in absolute mode) are treated as camera
    defects. Works on a 2-D image or a (t, y, x) stack, frame by frame.
    """
    params = params or HotPixelParams()
    frames, single = _frames_of(np.asarray(image))
    work = frames.astype(np.float32, copy=False)
    out = np.stack([_correct_hot_pixels_frame(f, params) for f in work])
    return out[0] if single else out


class VignettingParams(BaseModel):
    """Parameters of vignetting_correct."""

    smooth_sigma: float = Field(
        20.0, gt=0.0, description="Gaussian smoothing of the estimated gain surface (px)"
    )
    percentile: float = Field(
        50.0, ge=0.0, le=100.0, description="Temporal percentile used for stack gain estimation"
    )
    gain_floor: float = Field(
        0.05, gt=0.0, lt=1.0, description="Minimum gain to avoid amplifying dark corners"
    )
    estimate: Literal["stack", "single_smooth"] = Field(
        "stack",
        description="stack estimates a gain from the temporal percentile; single_smooth smooths the frame itself",
    )


def _normalize_gain(gain: np.ndarray, floor: float) -> np.ndarray:
    g = np.asarray(gain, dtype=np.float32)
    if g.ndim != 2:
        raise ValueError(f"gain must be 2-D, got {g.shape}")
    g = np.maximum(g, np.float32(floor))
    mean = float(g.mean())
    if mean <= _EPS:
        raise ValueError("gain surface has zero mean")
    return (g / mean).astype(np.float32, copy=False)


def vignetting_correct(
    image: np.ndarray,
    params: VignettingParams | None = None,
    gain: np.ndarray | None = None,
) -> np.ndarray:
    """Correct multiplicative vignetting with a smooth gain surface.

    With gain supplied, the image is divided by it after normalizing the
    surface to unit mean and clamping to gain_floor. Without gain, a gain is
    estimated from the stack temporal percentile (estimate=stack) or from a
    single smoothed frame (estimate=single_smooth). The latter is only an
    approximation because the sample itself is not flat.
    """
    params = params or VignettingParams()
    frames, single = _frames_of(np.asarray(image))
    work = frames.astype(np.float32, copy=False)
    if gain is None:
        if params.estimate == "stack":
            if single:
                raise ValueError(
                    "vignetting estimation from one frame is ambiguous; pass gain= "
                    "or set estimate=single_smooth"
                )
            profile = np.percentile(work, params.percentile, axis=0)
        elif params.estimate == "single_smooth":
            profile = ndimage.gaussian_filter(work[0], sigma=params.smooth_sigma)
        else:
            raise ValueError(f"unknown vignetting estimate mode {params.estimate!r}")
        profile = ndimage.gaussian_filter(profile, sigma=params.smooth_sigma)
        g = _normalize_gain(profile, params.gain_floor)
    else:
        g = _normalize_gain(np.asarray(gain, dtype=np.float32), params.gain_floor)
    out = work / g[None, ...]
    return out.astype(np.float32, copy=False)[0] if single else out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# General 2D / stack image-processing & grayscale morphology operators
# ---------------------------------------------------------------------------


def _resolve_ops(backend: Literal["auto", "numpy", "torch"] = "auto") -> Ops:
    """Resolve an :class:`Ops` backend from ``auto``/``numpy``/``torch``."""
    if backend == "torch":
        if not HAS_TORCH:
            raise ImportError(
                "torch backend requested but PyTorch is not installed; install "
                "momia3[gpu] or use backend='auto'/'numpy'"
            )
        return Ops(prefer_torch=True)
    if backend == "numpy":
        return Ops(prefer_torch=False)
    return Ops(prefer_torch=True)


def _apply_2d_or_stack(
    image: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Apply a 2D float32 transform to either one plane or each plane of a 3D stack."""
    frames, single = _frames_of(np.asarray(image))
    work = frames.astype(np.float32, copy=False)
    if single:
        return np.asarray(fn(work[0]), dtype=np.float32)
    return np.stack([np.asarray(fn(plane), dtype=np.float32) for plane in work])


def _morphology_footprint(
    shape: Literal["disk", "square", "diamond", "star"],
    radius: int,
    *,
    decomposed: bool = False,
) -> np.ndarray | list[tuple[np.ndarray, int]]:
    """Construct a 2D structuring element using ``skimage.morphology``.

    When ``decomposed=True`` and ``radius >= 3``, returns a sequence
    decomposition for ``disk``/``diamond`` (~3.5x faster on CPU).
    """
    r = max(1, int(radius))
    if shape == "disk":
        if decomposed and r >= 3:
            try:
                return morphology.disk(r, decomposition="sequence")
            except TypeError:  # pragma: no cover - older skimage
                pass
        return morphology.disk(r)
    if shape == "diamond":
        if decomposed and r >= 3:
            try:
                return morphology.diamond(r, decomposition="sequence")
            except TypeError:  # pragma: no cover
                pass
        return morphology.diamond(r)
    if shape == "star":
        return morphology.star(r)
    if hasattr(morphology, "footprint_rectangle"):
        return morphology.footprint_rectangle((2 * r + 1, 2 * r + 1))
    return morphology.square(2 * r + 1)  # pragma: no cover


class GaussianBlurParams(BaseModel):
    """Parameters of gaussian_blur."""

    sigma: float = Field(1.5, ge=0.0, le=50.0, description="Gaussian sigma (px)")
    sigma_x: float = Field(0.0, ge=0.0, le=50.0, description="Horizontal sigma override (0 = isotropic)")
    truncate: float = Field(4.0, gt=0.5, le=10.0, description="Kernel truncation in sigmas")
    mode: Literal["reflect", "nearest", "mirror", "wrap", "constant"] = Field(
        "reflect", description="Boundary extension mode"
    )
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (auto uses PyTorch when installed)"
    )


def gaussian_blur(
    image: np.ndarray, params: GaussianBlurParams | None = None
) -> np.ndarray:
    """Smooth a 2D image or (t, y, x) stack with a Gaussian kernel."""
    params = params or GaussianBlurParams()
    sy = float(params.sigma)
    sx = float(params.sigma_x) if params.sigma_x > 0 else sy
    ops = _resolve_ops(params.backend)
    return _apply_2d_or_stack(
        image,
        lambda p: ops.gaussian_filter(
            p, sigma=(sy, sx), truncate=float(params.truncate), mode=params.mode
        ),
    )


class MaskedGaussianParams(BaseModel):
    """Parameters of masked_gaussian."""

    sigma: float = Field(2.0, gt=0.0, le=50.0, description="Normalized Gaussian sigma inside mask (px)")
    truncate: float = Field(4.0, gt=0.5, le=10.0, description="Kernel truncation in sigmas")
    outside_mode: Literal["zero", "nan"] = Field(
        "zero", description="Fill value outside the valid mask"
    )
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (auto uses PyTorch when installed)"
    )


def masked_gaussian(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    params: MaskedGaussianParams | None = None,
) -> np.ndarray:
    """Normalized convolution Gaussian smoothing restricted to valid mask pixels."""
    params = params or MaskedGaussianParams()
    ops = _resolve_ops(params.backend)
    sigma = float(params.sigma)
    trunc = float(params.truncate)
    plane = np.asarray(image, dtype=np.float32)
    if plane.ndim != 2:
        raise ValueError(f"masked_gaussian expects a 2D image, got {plane.shape}")
    if mask is None:
        return ops.gaussian_filter(plane, sigma=sigma, truncate=trunc, mode="constant")
    m = np.asarray(mask) != 0
    if m.shape != plane.shape:
        raise ValueError(f"mask shape {m.shape} does not match image {plane.shape}")
    valid = m & np.isfinite(plane)
    sig = ops.gaussian_filter(np.where(valid, plane, 0.0), sigma=sigma, truncate=trunc, mode="constant")
    wt = ops.gaussian_filter(valid.astype(np.float32), sigma=sigma, truncate=trunc, mode="constant")
    fill = np.nan if params.outside_mode == "nan" else 0.0
    out = np.full(plane.shape, fill, dtype=np.float32)
    np.divide(sig, wt, out=out, where=valid & (wt > 1e-6))
    return out


class MedianFilterParams(BaseModel):
    """Parameters of median_filter."""

    radius: int = Field(1, ge=1, le=25, description="Filter footprint radius (px)")
    shape: Literal["square", "disk", "diamond"] = Field(
        "square", description="Structuring footprint shape"
    )
    mode: Literal["nearest", "reflect", "mirror", "wrap", "constant"] = Field(
        "nearest", description="Boundary extension mode"
    )
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (auto uses PyTorch when installed)"
    )


def median_filter(
    image: np.ndarray, params: MedianFilterParams | None = None
) -> np.ndarray:
    """Apply a 2D spatial median filter for salt-and-pepper / hot-pixel suppression."""
    params = params or MedianFilterParams()
    r = int(params.radius)
    ops = _resolve_ops(params.backend)
    if params.shape == "square" and not ops.use_torch:
        size = 2 * r + 1
        return _apply_2d_or_stack(
            image, lambda p: ndimage.median_filter(p, size=size, mode=params.mode)
        )
    fp = _morphology_footprint(params.shape, r)
    return _apply_2d_or_stack(
        image, lambda p: ops.median_filter(p, footprint=fp, mode=params.mode)
    )


class LoGFilterParams(BaseModel):
    """Parameters of log_filter (Laplacian of Gaussian)."""

    sigma: float = Field(1.5, gt=0.0, le=50.0, description="Gaussian scale sigma (px)")
    invert: bool = Field(
        True, description="Negate response so bright blobs yield positive peaks"
    )
    mode: Literal["reflect", "nearest", "mirror", "wrap", "constant"] = Field(
        "reflect", description="Boundary extension mode"
    )
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (auto uses PyTorch when installed)"
    )


def log_filter(image: np.ndarray, params: LoGFilterParams | None = None) -> np.ndarray:
    """Laplacian-of-Gaussian blob and ridge detector."""
    params = params or LoGFilterParams()
    sign = np.float32(-1.0 if params.invert else 1.0)
    ops = _resolve_ops(params.backend)
    return _apply_2d_or_stack(
        image,
        lambda p: sign * ops.gaussian_laplace(p, sigma=float(params.sigma), mode=params.mode),
    )


class MultiLoGParams(BaseModel):
    """Parameters of multi_log (multi-scale LoG speckle detector)."""

    sigma_min: float = Field(0.8, gt=0.1, le=20.0, description="Minimum speckle scale sigma (px)")
    sigma_max: float = Field(2.4, gt=0.2, le=40.0, description="Maximum speckle scale sigma (px)")
    sigma_step: float = Field(0.4, gt=0.05, le=10.0, description="Scale increment between LoG levels (px)")
    scale_normalize: bool = Field(
        True, description="Multiply each scale by sigma^2 (Lindeberg scale invariance)"
    )
    reduce: Literal["max", "abs_max", "mean"] = Field(
        "max", description="Response aggregation across scales"
    )
    invert: bool = Field(
        True, description="Negate LoG so bright speckles produce positive peaks"
    )
    clip_negative: bool = Field(
        True, description="Clamp negative sidelobes to zero"
    )
    mode: Literal["mirror", "reflect", "nearest", "wrap", "constant"] = Field(
        "mirror", description="Boundary extension mode"
    )
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (auto uses PyTorch when installed)"
    )


def multi_log(image: np.ndarray, params: MultiLoGParams | None = None) -> np.ndarray:
    """Scale-normalized Multi-Scale Laplacian of Gaussian for speckle enhancement."""
    params = params or MultiLoGParams()
    s_min = float(params.sigma_min)
    s_max = max(float(params.sigma_max), s_min)
    step = max(float(params.sigma_step), 0.05)
    sigmas = np.arange(s_min, s_max + 1e-6, step)
    ops = _resolve_ops(params.backend)
    return _apply_2d_or_stack(
        image,
        lambda p: ops.multi_log(
            p,
            sigmas,
            scale_normalize=params.scale_normalize,
            reduce=params.reduce,
            invert=params.invert,
            clip_negative=params.clip_negative,
            mode=params.mode,
        ),
    )


class DoGFilterParams(BaseModel):
    """Parameters of dog_filter (Difference of Gaussians)."""

    low_sigma: float = Field(1.0, ge=0.0, le=50.0, description="Narrow Gaussian sigma (px)")
    high_sigma: float = Field(3.0, gt=0.0, le=100.0, description="Wide Gaussian sigma (px)")
    clip_negative: bool = Field(False, description="Clamp negative responses to zero")
    mode: Literal["nearest", "reflect", "mirror", "wrap"] = Field(
        "nearest", description="Boundary extension mode"
    )
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (auto uses PyTorch when installed)"
    )


def dog_filter(image: np.ndarray, params: DoGFilterParams | None = None) -> np.ndarray:
    """Difference-of-Gaussians band-pass filter."""
    params = params or DoGFilterParams()
    ops = _resolve_ops(params.backend)
    return _apply_2d_or_stack(
        image,
        lambda p: ops.dog_filter(
            p,
            low_sigma=float(params.low_sigma),
            high_sigma=float(params.high_sigma),
            clip_negative=params.clip_negative,
            mode=params.mode,
        ),
    )


_CONVOLVE_PRESETS: dict[str, list[list[float]]] = {
    "sharpen": [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]],
    "laplacian_4": [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
    "laplacian_8": [[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]],
    "box_3": [[1.0 / 9.0] * 3 for _ in range(3)],
    "box_5": [[1.0 / 25.0] * 5 for _ in range(5)],
    "gaussian_5": [
        [1.0, 4.0, 6.0, 4.0, 1.0],
        [4.0, 16.0, 24.0, 16.0, 4.0],
        [6.0, 24.0, 36.0, 24.0, 6.0],
        [4.0, 16.0, 24.0, 16.0, 4.0],
        [1.0, 4.0, 6.0, 4.0, 1.0],
    ],
    "emboss": [[-2.0, -1.0, 0.0], [-1.0, 1.0, 1.0], [0.0, 1.0, 2.0]],
    "sobel_x": [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
    "sobel_y": [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
}


class ConvolveParams(BaseModel):
    """Parameters of convolve."""

    kernel_preset: Literal[
        "sharpen",
        "laplacian_4",
        "laplacian_8",
        "box_3",
        "box_5",
        "gaussian_5",
        "emboss",
        "sobel_x",
        "sobel_y",
        "custom",
    ] = Field("sharpen", description="Built-in convolution kernel preset or 'custom'")
    kernel_json: str = Field(
        "[[0, -1, 0], [-1, 5, -1], [0, -1, 0]]",
        description="2D JSON array used when kernel_preset='custom'",
    )
    normalize_kernel: bool = Field(
        False, description="Normalize kernel entries by sum when non-zero"
    )
    mode: Literal["reflect", "nearest", "mirror", "wrap", "constant"] = Field(
        "reflect", description="Boundary extension mode"
    )
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (auto uses PyTorch when installed)"
    )


def _resolve_convolve_kernel(params: ConvolveParams) -> np.ndarray:
    if params.kernel_preset == "custom":
        raw = json.loads(params.kernel_json)
        kernel = np.asarray(raw, dtype=np.float32)
    else:
        kernel = np.asarray(_CONVOLVE_PRESETS[params.kernel_preset], dtype=np.float32)
        if params.kernel_preset == "gaussian_5":
            kernel = kernel / 256.0
    if kernel.ndim != 2 or kernel.size == 0:
        raise ValueError(f"convolve expects a non-empty 2D kernel, got shape {kernel.shape}")
    if not np.all(np.isfinite(kernel)):
        raise ValueError("convolve kernel contains non-finite values")
    if params.normalize_kernel:
        total = float(kernel.sum())
        if abs(total) > _EPS:
            kernel = kernel / total
    return kernel


def convolve(image: np.ndarray, params: ConvolveParams | None = None) -> np.ndarray:
    """Convolve a 2D image or (t, y, x) stack with a preset or custom 2D kernel."""
    params = params or ConvolveParams()
    kernel = _resolve_convolve_kernel(params)
    ops = _resolve_ops(params.backend)
    return _apply_2d_or_stack(
        image, lambda p: ops.convolve_any(p, kernel, mode=params.mode)
    )


class UnsharpMaskParams(BaseModel):
    """Parameters of unsharp_mask."""

    radius: float = Field(1.5, gt=0.0, le=25.0, description="Blur radius for high-frequency extraction (px)")
    amount: float = Field(1.0, ge=0.0, le=10.0, description="Sharpening boost weight")
    backend: Literal["auto", "numpy", "torch"] = Field(
        "auto", description="Compute backend (auto uses PyTorch when installed)"
    )


def unsharp_mask(
    image: np.ndarray, params: UnsharpMaskParams | None = None
) -> np.ndarray:
    """Sharpen edges and intracellular features with unsharp masking."""
    params = params or UnsharpMaskParams()
    ops = _resolve_ops(params.backend)
    return _apply_2d_or_stack(
        image,
        lambda p: ops.unsharp_mask(p, radius=float(params.radius), amount=float(params.amount)),
    )


class EdgeFilterParams(BaseModel):
    """Parameters of edge_filter."""

    method: Literal["sobel", "scharr", "prewitt", "roberts", "laplace", "farid", "canny"] = Field(
        "sobel", description="Gradient/edge operator (including Canny)"
    )
    ksize: int = Field(3, ge=3, le=15, description="Kernel size for laplace")
    absolute: bool = Field(True, description="Return absolute magnitude for signed operators")
    sigma: float = Field(1.5, ge=0.0, le=20.0, description="Gaussian smoothing sigma for Canny")
    low_threshold: float | None = Field(
        None, ge=0.0, description="Optional Canny lower hysteresis threshold"
    )
    high_threshold: float | None = Field(
        None, ge=0.0, description="Optional Canny upper hysteresis threshold"
    )
    backend: Literal["auto", "numpy", "torch", "cv2", "skimage"] = Field(
        "auto", description="Compute backend (auto prefers torch/cv2/skimage)"
    )


def edge_filter(
    image: np.ndarray, params: EdgeFilterParams | None = None
) -> np.ndarray:
    """Compute 2D edge magnitude using gradient, Laplace, or Canny operators."""
    params = params or EdgeFilterParams()
    if params.method == "canny":
        be = "auto" if params.backend in ("auto", "numpy", "torch") else params.backend
        return _apply_2d_or_stack(
            image,
            lambda p: fast_canny_2d(
                p,
                sigma=float(params.sigma),
                low_threshold=params.low_threshold,
                high_threshold=params.high_threshold,
                backend=be,
            ),
        )
    ops_be = "auto" if params.backend in ("cv2", "skimage") else params.backend
    ops = _resolve_ops(ops_be)
    return _apply_2d_or_stack(
        image,
        lambda p: ops.edge_filter(
            p, method=params.method, ksize=int(params.ksize), absolute=params.absolute
        ),
    )


class RidgeFilterParams(BaseModel):
    """Parameters of ridge_filter."""

    method: Literal["frangi", "meijering", "sato", "hessian"] = Field(
        "frangi", description="Vessel/neurite/rod ridgeness filter"
    )
    sigma_min: float = Field(1.0, gt=0.1, le=20.0, description="Minimum scale sigma (px)")
    sigma_max: float = Field(4.0, gt=0.2, le=40.0, description="Maximum scale sigma (px)")
    sigma_step: float = Field(1.0, gt=0.1, le=10.0, description="Scale step (px)")
    black_ridges: bool = Field(
        True, description="Detect dark ridges (True for phase bacteria; False for fluorescence)"
    )
    backend: Literal["auto", "numba", "skimage"] = Field(
        "auto", description="Compute backend (auto uses closed-form 2D Numba Hessian)"
    )


_RIDGE_DISPATCH: dict[str, Callable[..., np.ndarray]] = {
    "frangi": filters.frangi,
    "meijering": filters.meijering,
    "sato": filters.sato,
    "hessian": filters.hessian,
}


def ridge_filter(
    image: np.ndarray, params: RidgeFilterParams | None = None
) -> np.ndarray:
    """Enhance tubular/rod cell structures with Hessian ridgeness filters."""
    params = params or RidgeFilterParams()
    s_min = float(params.sigma_min)
    s_max = max(float(params.sigma_max), s_min)
    sigmas = np.arange(s_min, s_max + 1e-6, max(float(params.sigma_step), 0.1))
    return _apply_2d_or_stack(
        image,
        lambda p: fast_ridge_2d(
            p,
            method=params.method,
            sigmas=sigmas,
            black_ridges=params.black_ridges,
            backend=params.backend,
        ),
    )


class ContrastEnhanceParams(BaseModel):
    """Parameters of contrast_enhance."""

    method: Literal["clahe", "equalize_hist", "gamma", "log", "sigmoid", "rescale"] = Field(
        "clahe", description="Contrast adjustment method"
    )
    clip_limit: float = Field(0.02, gt=0.0, le=1.0, description="CLAHE clip limit")
    kernel_size: int = Field(0, ge=0, le=256, description="CLAHE tile size (0 = auto)")
    gamma: float = Field(1.0, gt=0.0, le=10.0, description="Gamma exponent or log gain")
    gain: float = Field(10.0, gt=0.0, le=50.0, description="Sigmoid contrast gain")
    cutoff: float = Field(0.5, ge=0.0, le=1.0, description="Sigmoid cutoff in [0, 1]")
    backend: Literal["auto", "cv2", "skimage"] = Field(
        "auto", description="Compute backend for CLAHE (auto prefers cv2 when installed)"
    )


def contrast_enhance(
    image: np.ndarray, params: ContrastEnhanceParams | None = None
) -> np.ndarray:
    """Enhance image contrast with CLAHE, histogram equalization, or tone curves."""
    params = params or ContrastEnhanceParams()

    def _run(plane: np.ndarray) -> np.ndarray:
        lo, hi = float(plane.min()), float(plane.max())
        if hi - lo <= _EPS:
            return np.zeros_like(plane, dtype=np.float32)
        unit = (plane - lo) / (hi - lo)
        if params.method == "clahe":
            ksize = int(params.kernel_size) if params.kernel_size > 0 else None
            return fast_clahe_2d(
                unit,
                kernel_size=ksize,
                clip_limit=float(params.clip_limit),
                backend=params.backend,
            )
        if params.method == "equalize_hist":
            return exposure.equalize_hist(unit)
        if params.method == "gamma":
            return exposure.adjust_gamma(unit, gamma=float(params.gamma))
        if params.method == "log":
            return exposure.adjust_log(unit, gain=float(params.gamma))
        if params.method == "sigmoid":
            return exposure.adjust_sigmoid(
                unit, cutoff=float(params.cutoff), gain=float(params.gain)
            )
        return exposure.rescale_intensity(plane, in_range="image", out_range=(0.0, 1.0))

    return _apply_2d_or_stack(image, _run)


class InvertIntensityParams(BaseModel):
    """Parameters of invert_intensity."""

    mode: Literal["range", "max"] = Field(
        "range", description="range: (min+max)-I preserves range; max: max-I shifts min to 0"
    )


def invert_intensity(
    image: np.ndarray, params: InvertIntensityParams | None = None
) -> np.ndarray:
    """Flip image polarity (e.g., dark phase cells <-> bright objects)."""
    params = params or InvertIntensityParams()

    def _run(plane: np.ndarray) -> np.ndarray:
        if params.mode == "max":
            return float(plane.max()) - plane
        return float(plane.max() + plane.min()) - plane

    return _apply_2d_or_stack(image, _run)


class GrayMorphParams(BaseModel):
    """Parameters of morph_filter (grayscale mathematical morphology)."""

    operation: Literal[
        "erosion",
        "dilation",
        "opening",
        "closing",
        "white_tophat",
        "black_tophat",
        "gradient",
        "reconstruction_dilate",
        "reconstruction_erode",
    ] = Field("opening", description="Grayscale morphological operation")
    shape: Literal["disk", "square", "diamond", "star"] = Field(
        "disk", description="Structuring element shape"
    )
    radius: int = Field(2, ge=1, le=25, description="Structuring element radius (px)")
    backend: Literal["auto", "numpy", "torch", "cv2", "skimage"] = Field(
        "auto", description="Compute backend (auto uses Torch/cv2/decomposed skimage)"
    )


def morph_filter(
    image: np.ndarray, params: GrayMorphParams | None = None
) -> np.ndarray:
    """Apply grayscale morphology (erosion, dilation, opening, closing, top-hat, gradient, reconstruction)."""
    params = params or GrayMorphParams()
    op = params.operation
    r = int(params.radius)

    # Optional OpenCV C++/SIMD path for standard 2D morphological operations
    cv2_supported = op in (
        "erosion",
        "dilation",
        "opening",
        "closing",
        "white_tophat",
        "black_tophat",
        "gradient",
    )
    if (params.backend == "cv2" or (params.backend == "auto" and not HAS_TORCH and has_cv2())) and cv2_supported:
        from ._fast_kernels import _get_cv2

        cv2 = _get_cv2()
        fp_arr = np.asarray(_morphology_footprint(params.shape, r, decomposed=False), dtype=np.uint8)
        cv_op_map = {
            "erosion": cv2.MORPH_ERODE,
            "dilation": cv2.MORPH_DILATE,
            "opening": cv2.MORPH_OPEN,
            "closing": cv2.MORPH_CLOSE,
            "white_tophat": cv2.MORPH_TOPHAT,
            "black_tophat": cv2.MORPH_BLACKHAT,
            "gradient": cv2.MORPH_GRADIENT,
        }
        return _apply_2d_or_stack(
            image, lambda p: cv2.morphologyEx(p, cv_op_map[op], fp_arr)
        )

    # Torch path when requested or auto + torch available
    if params.backend == "torch" or (params.backend == "auto" and HAS_TORCH):
        fp = _morphology_footprint(params.shape, r, decomposed=False)
        ops = _resolve_ops("torch" if params.backend == "torch" else "auto")
        return _apply_2d_or_stack(image, lambda p: ops.grey_morphology(p, op, fp))

    # Fast CPU path: sequence-decomposed disk/diamond is ~3.5x faster than dense footprint
    use_decomp = (
        params.backend != "skimage"
        and op not in ("reconstruction_dilate", "reconstruction_erode")
    )
    fp = _morphology_footprint(params.shape, r, decomposed=use_decomp)
    if isinstance(fp, (list, tuple)):
        dispatch = {
            "erosion": morphology.erosion,
            "dilation": morphology.dilation,
            "opening": morphology.opening,
            "closing": morphology.closing,
            "white_tophat": morphology.white_tophat,
            "black_tophat": morphology.black_tophat,
        }
        if op in dispatch:
            return _apply_2d_or_stack(image, lambda p: dispatch[op](p, fp))
        if op == "gradient":
            return _apply_2d_or_stack(
                image, lambda p: morphology.dilation(p, fp) - morphology.erosion(p, fp)
            )

    ops = _resolve_ops("numpy")
    return _apply_2d_or_stack(
        image, lambda p: ops.grey_morphology(p, op, np.asarray(fp, dtype=bool))
    )


class ImageMathParams(BaseModel):
    """Parameters of ``image_math`` (two-image tensor arithmetic)."""

    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide",
        "absdiff",
        "min",
        "max",
        "weighted_sum",
        "norm_diff",
    ] = Field("subtract", description="Binary arithmetic operation (+, -, *, /, absdiff, min, max, weighted_sum, norm_diff)")
    weight_a: float = Field(1.0, description="Multiplier for image_a in weighted_sum")
    weight_b: float = Field(1.0, description="Multiplier for image_b in weighted_sum")
    eps: float = Field(1e-6, gt=0.0, description="Denominator floor to guard division by zero")
    clip_min: float | None = Field(None, description="Optional lower output clamp")
    clip_max: float | None = Field(None, description="Optional upper output clamp")


def _clamp_optional(arr: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    if lo is not None or hi is not None:
        arr = np.clip(arr, -np.inf if lo is None else float(lo), np.inf if hi is None else float(hi))
    return np.asarray(arr, dtype=np.float32)


def image_math(
    image_a: np.ndarray,
    image_b: np.ndarray | None = None,
    params: ImageMathParams | None = None,
) -> np.ndarray:
    """Elementwise arithmetic (+, -, *, /, absdiff, min, max, weighted_sum, norm_diff) on two images."""
    params = params or ImageMathParams()
    a = np.asarray(image_a, dtype=np.float32)
    if a.ndim not in (2, 3):
        raise ValueError(f"image_math expects 2D or 3D image_a, got {a.shape}")
    if image_b is None:
        return _clamp_optional(a.copy(), params.clip_min, params.clip_max)

    b = np.asarray(image_b, dtype=np.float32)
    if b.shape != a.shape:
        if not (a.ndim == 3 and b.ndim == 2 and a.shape[1:] == b.shape):
            raise ValueError(f"image_b shape {b.shape} is incompatible with image_a shape {a.shape}")
        b = np.broadcast_to(b, a.shape)

    op = params.operation
    eps = float(params.eps)
    if op == "add":
        out = a + b
    elif op == "subtract":
        out = a - b
    elif op == "multiply":
        out = a * b
    elif op == "divide":
        safe_b = np.where(np.abs(b) >= eps, b, np.where(b < 0, -eps, eps))
        out = a / safe_b
    elif op == "absdiff":
        out = np.abs(a - b)
    elif op == "min":
        out = np.minimum(a, b)
    elif op == "max":
        out = np.maximum(a, b)
    elif op == "weighted_sum":
        out = float(params.weight_a) * a + float(params.weight_b) * b
    else:  # norm_diff
        out = (a - b) / (np.abs(a) + np.abs(b) + eps)
    return _clamp_optional(out, params.clip_min, params.clip_max)


# ---------------------------------------------------------------------------
# Deconvolution (Accelerated FFT Richardson-Lucy + Deconwolf CLI bridge)
# ---------------------------------------------------------------------------


class DeconvolveParams(BaseModel):
    """Parameters of :func:`deconvolve` (Richardson-Lucy & Deconwolf)."""

    method: Literal["richardson_lucy", "deconwolf"] = Field(
        "richardson_lucy",
        description="Deconvolution engine: built-in accelerated FFT Richardson-Lucy or Deconwolf ('dw') CLI",
    )
    num_iter: int = Field(15, ge=1, le=200, description="Number of deconvolution iterations")
    psf_type: Literal["gaussian", "airy"] = Field(
        "gaussian", description="Built-in PSF model when no external PSF is supplied"
    )
    psf_size: int = Field(15, ge=3, le=129, description="PSF kernel size in pixels (odd)")
    psf_sigma: float = Field(1.5, gt=0.1, le=20.0, description="Gaussian PSF sigma (px)")
    pixel_size_nm: float = Field(65.0, gt=1.0, le=2000.0, description="Pixel size in nm (for Airy PSF)")
    wavelength_nm: float = Field(520.0, gt=200.0, le=1200.0, description="Emission wavelength in nm (for Airy PSF)")
    na: float = Field(1.4, gt=0.1, le=1.7, description="Objective numerical aperture (for Airy PSF)")
    psf_path: str | None = Field(
        None, description="Optional path to an external 2D/3D PSF TIFF file"
    )
    accelerated: bool = Field(
        True, description="Enable Biggs-Andrews vector extrapolation in Richardson-Lucy"
    )
    tile_size: int = Field(
        0, ge=0, le=8192, description="Deconwolf tile size in pixels (0 = no tiling)"
    )
    use_gpu: bool = Field(False, description="Enable GPU/OpenCL in Deconwolf ('--gpu')")
    fallback_to_rl: bool = Field(
        True, description="Fall back to built-in FFT Richardson-Lucy if Deconwolf ('dw') is not installed"
    )
    backend: Literal["auto", "numba", "torch", "skimage"] = Field(
        "auto", description="Compute backend for Richardson-Lucy"
    )


def deconvolve(
    image: np.ndarray,
    params: DeconvolveParams | None = None,
    *,
    psf: np.ndarray | None = None,
) -> np.ndarray:
    """Deconvolve a 2D image or (t/z, y, x) stack with Richardson-Lucy or Deconwolf."""
    params = params or DeconvolveParams()
    if psf is not None:
        psf_arr = np.asarray(psf, dtype=np.float32)
    elif params.psf_path:
        import tifffile

        psf_arr = np.asarray(tifffile.imread(params.psf_path), dtype=np.float32)
    else:
        psf_arr = make_psf_2d(
            kind=params.psf_type,
            size=int(params.psf_size),
            sigma=float(params.psf_sigma),
            pixel_size_nm=float(params.pixel_size_nm),
            wavelength_nm=float(params.wavelength_nm),
            na=float(params.na),
        )

    if params.method == "deconwolf":
        return deconvolve_deconwolf(
            image,
            psf_arr,
            num_iter=int(params.num_iter),
            tile_size=int(params.tile_size),
            use_gpu=bool(params.use_gpu),
            fallback_to_rl=bool(params.fallback_to_rl),
        )

    psf_2d = psf_arr if psf_arr.ndim == 2 else psf_arr[psf_arr.shape[0] // 2]
    return _apply_2d_or_stack(
        image,
        lambda p: fast_deconvolve_rl_2d(
            p,
            psf_2d,
            num_iter=int(params.num_iter),
            accelerated=bool(params.accelerated),
            backend=params.backend,
        ),
    )


class ScalarMathParams(BaseModel):
    """Parameters of ``scalar_math`` (single-image affine & elementwise math)."""

    operation: Literal[
        "affine",
        "add",
        "subtract",
        "multiply",
        "divide",
        "abs",
        "square",
        "sqrt",
        "log1p",
        "power",
        "clip",
    ] = Field("affine", description="Elementwise scalar/math transform")
    scale: float = Field(1.0, description="Multiplier (or divisor for divide)")
    offset: float = Field(0.0, description="Scalar offset added (or subtracted)")
    exponent: float = Field(1.0, description="Exponent for power operation")
    clip_min: float | None = Field(None, description="Optional lower output clamp")
    clip_max: float | None = Field(None, description="Optional upper output clamp")


def scalar_math(
    image: np.ndarray, params: ScalarMathParams | None = None
) -> np.ndarray:
    """Apply scalar arithmetic or elementwise math transforms to a 2D image or stack."""
    params = params or ScalarMathParams()
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(f"scalar_math expects 2D or 3D image, got {arr.shape}")

    op = params.operation
    scale = float(params.scale)
    offset = float(params.offset)
    if op == "affine":
        out = arr * scale + offset
    elif op == "add":
        out = arr + offset
    elif op == "subtract":
        out = arr - offset
    elif op == "multiply":
        out = arr * scale
    elif op == "divide":
        if abs(scale) < 1e-12:
            raise ValueError("scalar_math divide requires non-zero scale")
        out = arr / scale
    elif op == "abs":
        out = np.abs(arr)
    elif op == "square":
        out = arr * arr
    elif op == "sqrt":
        out = np.sqrt(np.maximum(arr, 0.0))
    elif op == "log1p":
        out = np.log1p(np.maximum(arr, 0.0))
    elif op == "power":
        out = np.power(np.maximum(arr, 0.0), float(params.exponent))
    else:  # clip
        out = arr
    return _clamp_optional(out, params.clip_min, params.clip_max)


# ---------------------------------------------------------------------------
# Deconvolution (Accelerated FFT Richardson-Lucy + Deconwolf CLI bridge)
# ---------------------------------------------------------------------------


class DeconvolveParams(BaseModel):
    """Parameters of :func:`deconvolve` (Richardson-Lucy & Deconwolf)."""

    method: Literal["richardson_lucy", "deconwolf"] = Field(
        "richardson_lucy",
        description="Deconvolution engine: built-in accelerated FFT Richardson-Lucy or Deconwolf ('dw') CLI",
    )
    num_iter: int = Field(15, ge=1, le=200, description="Number of deconvolution iterations")
    psf_type: Literal["gaussian", "airy"] = Field(
        "gaussian", description="Built-in PSF model when no external PSF is supplied"
    )
    psf_size: int = Field(15, ge=3, le=129, description="PSF kernel size in pixels (odd)")
    psf_sigma: float = Field(1.5, gt=0.1, le=20.0, description="Gaussian PSF sigma (px)")
    pixel_size_nm: float = Field(65.0, gt=1.0, le=2000.0, description="Pixel size in nm (for Airy PSF)")
    wavelength_nm: float = Field(520.0, gt=200.0, le=1200.0, description="Emission wavelength in nm (for Airy PSF)")
    na: float = Field(1.4, gt=0.1, le=1.7, description="Objective numerical aperture (for Airy PSF)")
    psf_path: str | None = Field(
        None, description="Optional path to an external 2D/3D PSF TIFF file"
    )
    accelerated: bool = Field(
        True, description="Enable Biggs-Andrews vector extrapolation in Richardson-Lucy"
    )
    tile_size: int = Field(
        0, ge=0, le=8192, description="Deconwolf tile size in pixels (0 = no tiling)"
    )
    use_gpu: bool = Field(False, description="Enable GPU/OpenCL in Deconwolf ('--gpu')")
    fallback_to_rl: bool = Field(
        True, description="Fall back to built-in FFT Richardson-Lucy if Deconwolf ('dw') is not installed"
    )
    backend: Literal["auto", "numba", "torch", "skimage"] = Field(
        "auto", description="Compute backend for Richardson-Lucy"
    )


def deconvolve(
    image: np.ndarray,
    params: DeconvolveParams | None = None,
    *,
    psf: np.ndarray | None = None,
) -> np.ndarray:
    """Deconvolve a 2D image or (t/z, y, x) stack with Richardson-Lucy or Deconwolf."""
    params = params or DeconvolveParams()
    if psf is not None:
        psf_arr = np.asarray(psf, dtype=np.float32)
    elif params.psf_path:
        import tifffile

        psf_arr = np.asarray(tifffile.imread(params.psf_path), dtype=np.float32)
    else:
        psf_arr = make_psf_2d(
            kind=params.psf_type,
            size=int(params.psf_size),
            sigma=float(params.psf_sigma),
            pixel_size_nm=float(params.pixel_size_nm),
            wavelength_nm=float(params.wavelength_nm),
            na=float(params.na),
        )

    if params.method == "deconwolf":
        return deconvolve_deconwolf(
            image,
            psf_arr,
            num_iter=int(params.num_iter),
            tile_size=int(params.tile_size),
            use_gpu=bool(params.use_gpu),
            fallback_to_rl=bool(params.fallback_to_rl),
        )

    psf_2d = psf_arr if psf_arr.ndim == 2 else psf_arr[psf_arr.shape[0] // 2]
    return _apply_2d_or_stack(
        image,
        lambda p: fast_deconvolve_rl_2d(
            p,
            psf_2d,
            num_iter=int(params.num_iter),
            accelerated=bool(params.accelerated),
            backend=params.backend,
        ),
    )
