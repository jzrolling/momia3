"""numpy/torch dual backend dispatch (ARCHITECTURE.md §3.3).

Rules from the spec:

- Whole-image operations (filtering, convolution, FFT phase correlation)
  run on torch on the selected device when torch is installed, and fall
  back to numpy/scipy otherwise. Both paths agree within a tolerance of
  1e-4 (enforced by the test suite).
- The module imports and works without torch: ``HAS_TORCH`` flags
  availability and every torch code path is guarded.

Boundary-condition note: the scipy paths use ``mode="mirror"`` (reflect
*excluding* the edge pixel), which is exactly torch's ``F.pad(...,
mode="reflect")`` semantics — that is what makes the two backends agree.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

try:  # optional GPU backend (§3.3: torch is the only GPU backend)
    import torch
    import torch.nn.functional as _F

    HAS_TORCH: bool = True
except ImportError:  # pragma: no cover - depends on environment
    torch = None  # type: ignore[assignment]
    _F = None  # type: ignore[assignment]
    HAS_TORCH = False

__all__ = ["HAS_TORCH", "get_device", "to_xp", "Ops"]

_EPS = 1e-12


def get_device() -> Any:
    """Best available torch device: cuda → mps → cpu.

    Returns
    -------
    torch.device or str
        A :class:`torch.device` when torch is installed; the string
        ``"cpu"`` otherwise (callers must not assume torch semantics
        without checking :data:`HAS_TORCH`).
    """
    if HAS_TORCH:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return "cpu"


def to_xp(arr: Any, device: Any = None) -> Any:
    """Convert between numpy arrays and torch tensors.

    numpy → torch uses :func:`torch.from_numpy` (zero-copy on CPU) followed
    by an optional device transfer; torch → numpy detaches and moves back
    to CPU (zero-copy for CPU tensors). Without torch installed, numpy
    input is returned unchanged.

    Parameters
    ----------
    arr : numpy.ndarray or torch.Tensor
        Input array.
    device : torch.device or str, optional
        Target device for numpy → torch conversion; ``None`` keeps CPU.

    Returns
    -------
    torch.Tensor or numpy.ndarray
    """
    if HAS_TORCH and isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    if HAS_TORCH:
        tensor = torch.from_numpy(np.ascontiguousarray(arr))
        return tensor.to(device) if device is not None else tensor
    logger.debug("torch unavailable; to_xp returning numpy input")
    return np.asarray(arr)


def _gaussian_kernel1d(
    sigma: float, truncate: float, order: int = 0
) -> np.ndarray:
    """Normalized 1D Gaussian (or 2nd-derivative) kernel matching ``scipy.ndimage``."""
    s = float(sigma)
    radius = int(float(truncate) * s + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g0 = np.exp(-0.5 * (x / s) ** 2)
    g0 /= g0.sum()
    if order == 0:
        return g0
    if order == 2:
        return g0 * ((x / s) ** 2 - 1.0) / (s * s)
    raise ValueError(f"unsupported Gaussian order: {order}")


def _pad_2d(
    t: Any,
    pt: int,
    pb: int,
    pl: int,
    pr: int,
    mode: str = "mirror",
) -> Any:
    """Pad a 4D ``(1, 1, H, W)`` torch tensor using scipy boundary semantics."""
    if pt == 0 and pb == 0 and pl == 0 and pr == 0:
        return t
    if mode == "mirror":
        h, w = int(t.shape[-2]), int(t.shape[-1])
        if pt < h and pb < h and pl < w and pr < w:
            return _F.pad(t, (pl, pr, pt, pb), mode="reflect")
        idx_y = np.pad(np.arange(h), (pt, pb), mode="reflect")
        idx_x = np.pad(np.arange(w), (pl, pr), mode="reflect")
        return t[:, :, idx_y, :][:, :, :, idx_x]
    if mode == "reflect":
        # scipy "reflect" (dcba|abcd|dcba) repeats the edge pixel across boundary.
        h, w = int(t.shape[-2]), int(t.shape[-1])
        idx_y = np.pad(np.arange(h), (pt, pb), mode="symmetric")
        idx_x = np.pad(np.arange(w), (pl, pr), mode="symmetric")
        return t[:, :, idx_y, :][:, :, :, idx_x]
    if mode == "nearest":
        return _F.pad(t, (pl, pr, pt, pb), mode="replicate")
    if mode == "wrap":
        h, w = int(t.shape[-2]), int(t.shape[-1])
        if pt <= h and pb <= h and pl <= w and pr <= w:
            return _F.pad(t, (pl, pr, pt, pb), mode="circular")
        idx_y = np.pad(np.arange(h), (pt, pb), mode="wrap")
        idx_x = np.pad(np.arange(w), (pl, pr), mode="wrap")
        return t[:, :, idx_y, :][:, :, :, idx_x]
    if mode == "constant":
        return _F.pad(t, (pl, pr, pt, pb), mode="constant", value=0.0)
    raise ValueError(f"unsupported boundary mode: {mode!r}")


class Ops:
    """Unified entry point for device-accelerated whole-image ops (§3.3).

    Parameters
    ----------
    device : torch.device or str, optional
        Compute device; defaults to :func:`get_device`.
    prefer_torch : bool
        When True (default) and torch is installed, ops run on torch;
        otherwise they run on numpy/scipy. Exposed mainly so tests can
        force both backends and compare.

    Notes
    -----
    All ops are 2D whole-image operations and return float32 arrays.
    """

    def __init__(self, device: Any = None, *, prefer_torch: bool = True) -> None:
        self.device = device if device is not None else get_device()
        self.use_torch: bool = bool(prefer_torch and HAS_TORCH)
        if prefer_torch and not HAS_TORCH:
            logger.debug("torch not installed; Ops using numpy/scipy fallback")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _check_2d(name: str, arr: np.ndarray) -> None:
        if arr.ndim != 2:
            raise ValueError(f"{name} expects a 2D image, got shape {arr.shape}")

    def _tensor(self, arr: np.ndarray) -> Any:
        return torch.as_tensor(
            np.ascontiguousarray(arr, dtype=np.float32), device=self.device
        )

    @staticmethod
    def _numpy(tensor: Any) -> np.ndarray:
        return tensor.detach().cpu().numpy().astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # gaussian filter & LoG / multi-scale LoG
    # ------------------------------------------------------------------
    def _separable_conv(
        self, t: Any, ky: np.ndarray, kx: np.ndarray, mode: str = "mirror"
    ) -> Any:
        py = len(ky) // 2
        px = len(kx) // 2
        ky_t = torch.as_tensor(ky[::-1].copy(), dtype=torch.float32, device=self.device).view(1, 1, -1, 1)
        kx_t = torch.as_tensor(kx[::-1].copy(), dtype=torch.float32, device=self.device).view(1, 1, 1, -1)
        out = _pad_2d(t, 0, 0, px, px, mode=mode)
        out = _F.conv2d(out, kx_t)
        out = _pad_2d(out, py, py, 0, 0, mode=mode)
        return _F.conv2d(out, ky_t)

    def gaussian_filter(
        self,
        arr: np.ndarray,
        sigma: float | tuple[float, float],
        truncate: float = 4.0,
        mode: str = "mirror",
    ) -> np.ndarray:
        """2D gaussian blur (isotropic or ``(sigma_y, sigma_x)``), scipy-compatible within 1e-4."""
        arr = np.asarray(arr)
        self._check_2d("gaussian_filter", arr)
        if isinstance(sigma, (tuple, list)):
            sy, sx = float(sigma[0]), float(sigma[1])
        else:
            sy = sx = float(sigma)
        if sy < 0 or sx < 0 or (sy == 0 and sx == 0):
            if sy == 0 and sx == 0:
                return arr.astype(np.float32, copy=True)
            raise ValueError(f"sigma must be positive, got {sigma}")
        if self.use_torch:
            t = self._tensor(arr).reshape(1, 1, *arr.shape)
            ky = _gaussian_kernel1d(sy, truncate) if sy > 0 else np.array([1.0])
            kx = _gaussian_kernel1d(sx, truncate) if sx > 0 else np.array([1.0])
            out = self._separable_conv(t, ky, kx, mode=mode)
            return self._numpy(out.reshape(arr.shape))
        sig_arg: float | tuple[float, float] = (sy, sx) if sy != sx else sy
        blurred = ndimage.gaussian_filter(
            arr.astype(np.float32, copy=False),
            sigma=sig_arg,
            mode=mode,
            truncate=truncate,
        )
        return blurred.astype(np.float32, copy=False)

    def gaussian_laplace(
        self,
        arr: np.ndarray,
        sigma: float,
        truncate: float = 4.0,
        mode: str = "mirror",
    ) -> np.ndarray:
        """2D Laplacian of Gaussian (LoG), matching ``scipy.ndimage.gaussian_laplace``."""
        arr = np.asarray(arr)
        self._check_2d("gaussian_laplace", arr)
        s = float(sigma)
        if s <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        if self.use_torch:
            t = self._tensor(arr).reshape(1, 1, *arr.shape)
            g0 = _gaussian_kernel1d(s, truncate, order=0)
            g2 = _gaussian_kernel1d(s, truncate, order=2)
            out = self._separable_conv(t, g0, g2, mode=mode) + self._separable_conv(
                t, g2, g0, mode=mode
            )
            return self._numpy(out.reshape(arr.shape))
        return ndimage.gaussian_laplace(
            arr.astype(np.float32, copy=False),
            sigma=s,
            mode=mode,
            truncate=truncate,
        ).astype(np.float32, copy=False)

    def multi_log(
        self,
        arr: np.ndarray,
        sigmas: list[float] | np.ndarray,
        *,
        scale_normalize: bool = True,
        reduce: str = "max",
        invert: bool = True,
        clip_negative: bool = True,
        truncate: float = 4.0,
        mode: str = "mirror",
    ) -> np.ndarray:
        """Scale-normalized multi-scale LoG response for speckle detection."""
        arr = np.asarray(arr)
        self._check_2d("multi_log", arr)
        scales = [float(s) for s in sigmas if float(s) > 0]
        if not scales:
            raise ValueError("multi_log requires at least one positive sigma")
        sign = -1.0 if invert else 1.0
        if self.use_torch:
            t = self._tensor(arr).reshape(1, 1, *arr.shape)
            resps = []
            for s in scales:
                g0 = _gaussian_kernel1d(s, truncate, order=0)
                g2 = _gaussian_kernel1d(s, truncate, order=2)
                r = self._separable_conv(t, g0, g2, mode=mode) + self._separable_conv(
                    t, g2, g0, mode=mode
                )
                factor = sign * (s * s if scale_normalize else 1.0)
                resps.append((r * factor).squeeze(0).squeeze(0))
            stack = torch.stack(resps, dim=0)
            if reduce == "mean":
                out = stack.mean(dim=0)
            elif reduce == "abs_max":
                idx = torch.argmax(stack.abs(), dim=0, keepdim=True)
                out = torch.gather(stack, 0, idx).squeeze(0)
            else:
                out = stack.max(dim=0).values
            if clip_negative:
                out = torch.clamp(out, min=0.0)
            return self._numpy(out)

        work = arr.astype(np.float32, copy=False)
        planes = []
        for s in scales:
            r = ndimage.gaussian_laplace(work, sigma=s, mode=mode, truncate=truncate)
            factor = np.float32(sign * (s * s if scale_normalize else 1.0))
            planes.append((r * factor).astype(np.float32, copy=False))
        stack_np = np.stack(planes, axis=0)
        if reduce == "mean":
            out_np = stack_np.mean(axis=0)
        elif reduce == "abs_max":
            idx = np.argmax(np.abs(stack_np), axis=0)
            out_np = np.take_along_axis(stack_np, idx[None, ...], axis=0)[0]
        else:
            out_np = stack_np.max(axis=0)
        if clip_negative:
            out_np = np.maximum(out_np, 0.0)
        return out_np.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # convolution (odd conv2d + arbitrary convolve_any)
    # ------------------------------------------------------------------
    def _conv2d_raw(
        self, arr: np.ndarray, kernel: np.ndarray, mode: str = "mirror"
    ) -> np.ndarray:
        kh, kw = kernel.shape
        if self.use_torch:
            ph_top = (kh - 1) // 2
            ph_bot = kh // 2
            pw_left = (kw - 1) // 2
            pw_right = kw // 2
            # For even sizes scipy centers origin via integer division kh//2; flip & match.
            k = torch.as_tensor(
                np.ascontiguousarray(kernel[::-1, ::-1], dtype=np.float32),
                device=self.device,
            )
            t = self._tensor(arr).reshape(1, 1, *arr.shape)
            t = _pad_2d(t, ph_top, ph_bot, pw_left, pw_right, mode=mode)
            t = _F.conv2d(t, k.view(1, 1, kh, kw))
            return self._numpy(t.reshape(arr.shape))
        convolved = ndimage.convolve(
            arr.astype(np.float32, copy=False),
            kernel.astype(np.float32, copy=False),
            mode=mode,
        )
        return convolved.astype(np.float32, copy=False)

    def conv2d(
        self, arr: np.ndarray, kernel: np.ndarray, mode: str = "mirror"
    ) -> np.ndarray:
        """True 2D convolution with odd kernel dimensions."""
        arr = np.asarray(arr)
        kernel = np.asarray(kernel)
        self._check_2d("conv2d", arr)
        self._check_2d("conv2d kernel", kernel)
        kh, kw = kernel.shape
        if kh % 2 == 0 or kw % 2 == 0:
            raise ValueError(f"kernel sides must be odd, got {kernel.shape}")
        return self._conv2d_raw(arr, kernel, mode=mode)

    def convolve_any(
        self, arr: np.ndarray, kernel: np.ndarray, mode: str = "mirror"
    ) -> np.ndarray:
        """True 2D convolution supporting arbitrary (odd or even) kernel sizes."""
        arr = np.asarray(arr)
        kernel = np.asarray(kernel)
        self._check_2d("convolve_any", arr)
        self._check_2d("convolve_any kernel", kernel)
        if kernel.size == 0:
            raise ValueError("convolve_any kernel must not be empty")
        return self._conv2d_raw(arr, kernel, mode=mode)

    # ------------------------------------------------------------------
    # median, DoG, unsharp, edges & grayscale morphology
    # ------------------------------------------------------------------
    def median_filter(
        self,
        arr: np.ndarray,
        footprint: np.ndarray,
        mode: str = "nearest",
    ) -> np.ndarray:
        """2D spatial median filter matching ``scipy.ndimage.median_filter``."""
        arr = np.asarray(arr)
        fp = np.asarray(footprint, dtype=bool)
        self._check_2d("median_filter", arr)
        self._check_2d("median_filter footprint", fp)
        if self.use_torch:
            kh, kw = fp.shape
            pt, pb = (kh - 1) // 2, kh // 2
            pl, pr = (kw - 1) // 2, kw // 2
            h, w = arr.shape
            t = _pad_2d(
                self._tensor(arr).reshape(1, 1, h, w),
                pt, pb, pl, pr, mode=mode,
            )
            patches = _F.unfold(t, kernel_size=(kh, kw))  # (1, kh*kw, H*W)
            mask = torch.as_tensor(fp.reshape(-1), dtype=torch.bool, device=self.device)
            selected = patches[0, mask, :]  # (M, H*W)
            med = selected.median(dim=0).values.reshape(h, w)
            return self._numpy(med)
        return ndimage.median_filter(
            arr.astype(np.float32, copy=False), footprint=fp, mode=mode
        ).astype(np.float32, copy=False)

    def _grey_morph_step(
        self, t: Any, fp: np.ndarray, is_dilation: bool
    ) -> Any:
        kh, kw = fp.shape
        pt, pb = (kh - 1) // 2, kh // 2
        pl, pr = (kw - 1) // 2, kw // 2
        h, w = int(t.shape[-2]), int(t.shape[-1])
        # Zero-shift dilation == cross-correlation; erosion flips footprint across origin.
        fp_eff = fp if is_dilation else fp[::-1, ::-1].copy()
        mask = torch.as_tensor(fp_eff.reshape(-1), dtype=torch.bool, device=self.device)
        padded = _pad_2d(t, pt, pb, pl, pr, mode="reflect")
        patches = _F.unfold(padded, kernel_size=(kh, kw))[0, mask, :]
        res = patches.max(dim=0).values if is_dilation else patches.min(dim=0).values
        return res.reshape(1, 1, h, w)

    def grey_morphology(
        self,
        arr: np.ndarray,
        operation: str,
        footprint: np.ndarray,
    ) -> np.ndarray:
        """2D grayscale morphology (erosion, dilation, opening, closing, top-hat, gradient)."""
        arr = np.asarray(arr)
        fp = np.asarray(footprint, dtype=bool)
        self._check_2d("grey_morphology", arr)
        self._check_2d("grey_morphology footprint", fp)
        if self.use_torch and operation in (
            "erosion",
            "dilation",
            "opening",
            "closing",
            "white_tophat",
            "black_tophat",
            "gradient",
        ):
            t = self._tensor(arr).reshape(1, 1, *arr.shape)
            if operation == "erosion":
                out = self._grey_morph_step(t, fp, False)
            elif operation == "dilation":
                out = self._grey_morph_step(t, fp, True)
            elif operation == "opening":
                out = self._grey_morph_step(self._grey_morph_step(t, fp, False), fp, True)
            elif operation == "closing":
                out = self._grey_morph_step(self._grey_morph_step(t, fp, True), fp, False)
            elif operation == "white_tophat":
                out = t - self._grey_morph_step(self._grey_morph_step(t, fp, False), fp, True)
            elif operation == "black_tophat":
                out = self._grey_morph_step(self._grey_morph_step(t, fp, True), fp, False) - t
            else:  # gradient
                out = self._grey_morph_step(t, fp, True) - self._grey_morph_step(t, fp, False)
            return self._numpy(out.reshape(arr.shape))

        from skimage import morphology

        work = arr.astype(np.float32, copy=False)
        dispatch = {
            "erosion": morphology.erosion,
            "dilation": morphology.dilation,
            "opening": morphology.opening,
            "closing": morphology.closing,
            "white_tophat": morphology.white_tophat,
            "black_tophat": morphology.black_tophat,
        }
        if operation in dispatch:
            return dispatch[operation](work, fp).astype(np.float32, copy=False)
        if operation == "gradient":
            return (morphology.dilation(work, fp) - morphology.erosion(work, fp)).astype(
                np.float32, copy=False
            )
        if operation == "reconstruction_dilate":
            seed = morphology.erosion(work, fp)
            return morphology.reconstruction(seed, work, method="dilation", footprint=fp).astype(
                np.float32, copy=False
            )
        if operation == "reconstruction_erode":
            seed = morphology.dilation(work, fp)
            return morphology.reconstruction(seed, work, method="erosion", footprint=fp).astype(
                np.float32, copy=False
            )
        raise ValueError(f"unknown morphology operation: {operation!r}")

    def dog_filter(
        self,
        arr: np.ndarray,
        low_sigma: float,
        high_sigma: float,
        clip_negative: bool = False,
        mode: str = "nearest",
    ) -> np.ndarray:
        """Difference-of-Gaussians filter using either torch or scipy/skimage."""
        arr = np.asarray(arr)
        self._check_2d("dog_filter", arr)
        low = float(low_sigma)
        high = max(float(high_sigma), low + 1e-3)
        if self.use_torch:
            g_low = arr.astype(np.float32, copy=False) if low <= 0 else self.gaussian_filter(arr, low, mode=mode)
            g_high = self.gaussian_filter(arr, high, mode=mode)
            out = g_low - g_high
            return np.maximum(out, 0.0).astype(np.float32, copy=False) if clip_negative else out.astype(np.float32, copy=False)
        from skimage import filters

        out = filters.difference_of_gaussians(arr.astype(np.float32, copy=False), low, high, mode=mode)
        if clip_negative:
            out = np.maximum(out, 0.0)
        return out.astype(np.float32, copy=False)

    def unsharp_mask(
        self, arr: np.ndarray, radius: float = 1.5, amount: float = 1.0
    ) -> np.ndarray:
        """Unsharp mask sharpening on torch or skimage."""
        arr = np.asarray(arr)
        self._check_2d("unsharp_mask", arr)
        if self.use_torch:
            t = self._tensor(arr).reshape(1, 1, *arr.shape)
            ky = _gaussian_kernel1d(float(radius), 4.0)
            blurred = self._separable_conv(t, ky, ky, mode="reflect")
            out = t + float(amount) * (t - blurred)
            return self._numpy(out.reshape(arr.shape))
        from skimage import filters

        return filters.unsharp_mask(
            arr.astype(np.float32, copy=False),
            radius=float(radius),
            amount=float(amount),
            preserve_range=True,
        ).astype(np.float32, copy=False)

    def edge_filter(
        self,
        arr: np.ndarray,
        method: str = "sobel",
        ksize: int = 3,
        absolute: bool = True,
    ) -> np.ndarray:
        """Gradient magnitude / Laplace edge detection on torch or skimage."""
        arr = np.asarray(arr)
        self._check_2d("edge_filter", arr)
        if self.use_torch and method in ("sobel", "scharr", "prewitt", "laplace"):
            if method == "laplace":
                if int(ksize) == 3:
                    k = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
                    out = self.conv2d(arr, k, mode="reflect")
                    return np.abs(out) if absolute else out
            else:
                if method == "sobel":
                    ky = np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], dtype=np.float32) / 4.0
                elif method == "scharr":
                    ky = np.array([[3.0, 10.0, 3.0], [0.0, 0.0, 0.0], [-3.0, -10.0, -3.0]], dtype=np.float32) / 16.0
                else:  # prewitt
                    ky = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0]], dtype=np.float32) / 3.0
                kx = ky.T
                t = self._tensor(arr).reshape(1, 1, *arr.shape)
                p = _pad_2d(t, 1, 1, 1, 1, mode="reflect")
                w_yx = torch.as_tensor(np.stack([ky, kx]), dtype=torch.float32, device=self.device).unsqueeze(1)
                grads = _F.conv2d(p, w_yx)
                mag = torch.sqrt(grads[0, 0] ** 2 + grads[0, 1] ** 2 + _EPS) / np.sqrt(2.0)
                return self._numpy(mag)

        from skimage import filters

        work = arr.astype(np.float32, copy=False)
        if method == "laplace":
            out = filters.laplace(work, ksize=int(ksize))
            return np.abs(out).astype(np.float32, copy=False) if absolute else out.astype(np.float32, copy=False)
        dispatch = {
            "sobel": filters.sobel,
            "scharr": filters.scharr,
            "prewitt": filters.prewitt,
            "roberts": filters.roberts,
            "farid": filters.farid,
        }
        return dispatch[method](work).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # FFT phase correlation + fourier shift
    # ------------------------------------------------------------------
    def fft_shift_phase_corr(
        self, ref: np.ndarray, mov: np.ndarray
    ) -> tuple[float, float]:
        """Integer-pixel translation of ``mov`` relative to ``ref``.

        Uses Fourier phase correlation of the normalized cross-power
        spectrum ``F(ref) * conj(F(mov))`` (same convention as
        ``skimage.registration.phase_cross_correlation``): the returned
        ``(dy, dx)`` is the *correction* such that ``shift(mov, (dy, dx))``
        aligns with ``ref`` (numpy ``np.roll`` convention). Subpixel
        refinement is left to the preprocess ops (Phase 3).

        Parameters
        ----------
        ref, mov : numpy.ndarray
            2D images of identical shape.

        Returns
        -------
        tuple of float
            ``(dy, dx)`` translation in pixels.
        """
        ref = np.asarray(ref)
        mov = np.asarray(mov)
        self._check_2d("fft_shift_phase_corr", ref)
        self._check_2d("fft_shift_phase_corr", mov)
        if ref.shape != mov.shape:
            raise ValueError(f"shape mismatch: ref {ref.shape} vs mov {mov.shape}")
        if self.use_torch:
            f_ref = torch.fft.fft2(self._tensor(ref))
            f_mov = torch.fft.fft2(self._tensor(mov))
            cross = f_ref * torch.conj(f_mov)
            cross = cross / torch.clamp(torch.abs(cross), min=_EPS)
            corr = torch.fft.ifft2(cross).real
            peak = int(torch.argmax(corr.flatten()).item())
        else:
            f_ref = np.fft.fft2(ref.astype(np.float32, copy=False))
            f_mov = np.fft.fft2(mov.astype(np.float32, copy=False))
            cross = f_ref * np.conj(f_mov)
            cross /= np.maximum(np.abs(cross), _EPS)
            corr = np.fft.ifft2(cross).real
            peak = int(np.argmax(corr))
        height, width = ref.shape
        dy, dx = divmod(peak, width)
        if dy > height // 2:
            dy -= height
        if dx > width // 2:
            dx -= width
        return float(dy), float(dx)

    def fourier_shift(
        self, arr: np.ndarray, shift: tuple[float, float]
    ) -> np.ndarray:
        """Translate a 2D image by ``(dy, dx)`` via the Fourier shift theorem.

        Supports subpixel shifts; wraps around at the borders (like
        ``np.roll``). Used by drift correction (§4.1): one reference-channel
        shift, applied to all channels.

        Parameters
        ----------
        arr : numpy.ndarray
            2D image.
        shift : tuple of float
            ``(dy, dx)`` in pixels.

        Returns
        -------
        numpy.ndarray
            Shifted image, float32, same shape.
        """
        arr = np.asarray(arr)
        self._check_2d("fourier_shift", arr)
        dy, dx = float(shift[0]), float(shift[1])
        height, width = arr.shape
        if self.use_torch:
            fy = torch.fft.fftfreq(height, device=self.device).view(-1, 1)
            fx = torch.fft.fftfreq(width, device=self.device).view(1, -1)
            phase = torch.exp(-2j * np.pi * (fy * dy + fx * dx))
            shifted = torch.fft.ifft2(torch.fft.fft2(self._tensor(arr)) * phase)
            return self._numpy(shifted.real)
        fy = np.fft.fftfreq(height).reshape(-1, 1)
        fx = np.fft.fftfreq(width).reshape(1, -1)
        phase = np.exp(-2j * np.pi * (fy * dy + fx * dx))
        shifted = np.fft.ifft2(np.fft.fft2(arr.astype(np.float32)) * phase)
        return shifted.real.astype(np.float32, copy=False)
