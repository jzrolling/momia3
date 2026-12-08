"""BaSiC illumination correction backed by the vendored BaSiCpy_torch.

The package is resident at momia3.vendor.basicpy_torch, but imported lazily:
momia3 core and this module import without torch. The function names keep the
one-shot fit/apply API of the original BaSiC wrapper used by the lab.

Reference: Peng, T. et al. "BaSiC: a background and shading correction method
for optical microscopy images." Nature Communications 8, 14836 (2017),
DOI 10.1038/s41467-017-01613-0. Upstream: https://github.com/peng-lab/BaSiCPy
(MIT). The vendored PyTorch adaptation and its provenance are documented in
momia3/vendor/basicpy_torch/README.md.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

import numpy as np
from pydantic import BaseModel, Field

__all__ = [
    "BasicPyParams",
    "basicpy_fit",
    "basicpy_fit_channels",
    "basicpy_transform",
    "basicpy_apply_2d",
    "basicpy_apply_multichannel",
    "basicpy_correct",
]


class BasicPyParams(BaseModel):
    """Parameters passed to the vendored BaSiCpy_torch BaSiC model."""

    get_darkfield: bool = Field(
        False, description="Estimate a darkfield component in addition to the flatfield"
    )
    smoothness_flatfield: float = Field(
        1.0, ge=0.0, description="Smoothness weight of the flatfield surface"
    )
    smoothness_darkfield: float = Field(
        1.0, ge=0.0, description="Smoothness weight of the darkfield surface"
    )
    sparse_cost_darkfield: float = Field(
        0.01, ge=0.0, description="Sparse L1 weight of the darkfield"
    )
    fitting_mode: Literal["ladmap", "approximate"] = Field(
        "ladmap", description="BaSiC fitting algorithm"
    )
    max_iterations: int = Field(
        500, ge=1, description="Maximum iterations of the inner optimizer"
    )
    working_size: int | None = Field(
        128, ge=16, description="Working resolution used while fitting; None keeps full size"
    )
    device: Literal["auto", "cpu", "cuda", "mps", "tpu"] = Field(
        "cpu", description="Torch device; cpu is fastest for small stacks on MPS machines"
    )


def _import_basicpy() -> Any:
    try:
        from momia3.vendor.basicpy_torch import BaSiC
    except ImportError as exc:  # pragma: no cover - depends on optional torch
        raise ImportError(
            "BaSiCpy_torch requires torch; install the momia3 gpu/inference extra "
            "or run this operator in an environment with torch"
        ) from exc
    return BaSiC


def _check_stack(stack: np.ndarray) -> np.ndarray:
    arr = np.asarray(stack)
    if arr.ndim != 3:
        raise ValueError(f"BaSiC expects a (t, y, x) stack, got {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("BaSiC requires at least two frames to fit a shading model")
    return arr.astype(np.float32, copy=False)


def basicpy_fit(stack: np.ndarray, params: BasicPyParams | None = None) -> Any:
    """Fit a BaSiCpy_torch model on a (t, y, x) stack and return the model."""
    params = params or BasicPyParams()
    arr = _check_stack(stack)
    BaSiC = _import_basicpy()
    model = BaSiC(**params.model_dump(exclude_none=True))
    model.fit(arr)
    return model


def basicpy_transform(stack: np.ndarray, model: Any) -> np.ndarray:
    """Apply a fitted BaSiCpy_torch model to a (t, y, x) or (y, x) image."""
    arr = np.asarray(stack)
    if arr.ndim not in (2, 3):
        raise ValueError(f"BaSiC transform expects 2-D or (t, y, x), got {arr.shape}")
    out = model.transform(arr.astype(np.float32, copy=False))
    return np.asarray(out, dtype=np.float32)


def basicpy_correct(stack: np.ndarray, params: BasicPyParams | None = None) -> np.ndarray:
    """Fit and apply BaSiC on the same (t, y, x) stack."""
    params = params or BasicPyParams()
    arr = _check_stack(stack)
    return basicpy_transform(arr, basicpy_fit(arr, params))


def basicpy_fit_channels(
    stacks_by_channel: Mapping[int, np.ndarray],
    *,
    n_channels: int,
    params: BasicPyParams | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit BaSiC on selected channels and emit a full ``(C, H, W)`` tensor.

    Channels absent from ``stacks_by_channel`` are initialized to ``1.0`` in
    ``flatfield`` (and ``0.0`` in ``darkfield`` when enabled) so the resulting
    ``(C, H, W)`` tensor can normalize an entire multichannel FOV in one pass.
    """
    params = params or BasicPyParams()
    total_c = int(n_channels)
    if total_c < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}")
    if not stacks_by_channel:
        raise ValueError("stacks_by_channel must contain at least one channel stack")

    first_stack = np.asarray(next(iter(stacks_by_channel.values())))
    if first_stack.ndim != 3:
        raise ValueError(f"Expected (N, H, W) stack, got {first_stack.shape}")
    hw = first_stack.shape[1:]

    flatfield = np.ones((total_c, *hw), dtype=np.float32)
    darkfield = (
        np.zeros((total_c, *hw), dtype=np.float32) if params.get_darkfield else None
    )

    for ch_idx, stack in stacks_by_channel.items():
        idx = int(ch_idx)
        if not 0 <= idx < total_c:
            raise IndexError(f"channel index {idx} out of range for n_channels={total_c}")
        arr = _check_stack(stack)
        if arr.shape[1:] != hw:
            raise ValueError(
                f"Channel {idx} stack spatial shape {arr.shape[1:]} != {hw}"
            )
        model = basicpy_fit(arr, params)
        flatfield[idx] = np.asarray(model.flatfield, dtype=np.float32)
        if darkfield is not None and getattr(model, "darkfield", None) is not None:
            darkfield[idx] = np.asarray(model.darkfield, dtype=np.float32)

    return flatfield, darkfield


def basicpy_apply_multichannel(
    image: np.ndarray,
    flatfield: np.ndarray,
    darkfield: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a ``(C, H, W)`` BaSiC tensor to a ``(C, H, W)`` or ``(T, C, H, W)`` array."""
    arr = np.asarray(image, dtype=np.float32)
    flat = np.asarray(flatfield, dtype=np.float32)
    if flat.ndim != 3:
        raise ValueError(f"flatfield must have shape (C, H, W), got {flat.shape}")
    safe_flat = np.where(np.abs(flat) < 1e-6, np.float32(1.0), flat)

    if arr.ndim == 3:
        if arr.shape != flat.shape:
            raise ValueError(f"Image shape {arr.shape} != flatfield {flat.shape}")
        if darkfield is not None:
            arr = arr - np.asarray(darkfield, dtype=np.float32)
        return (arr / safe_flat).astype(np.float32, copy=False)
    if arr.ndim == 4:
        if arr.shape[1:] != flat.shape:
            raise ValueError(f"Image shape {arr.shape} incompatible with flatfield {flat.shape}")
        if darkfield is not None:
            arr = arr - np.asarray(darkfield, dtype=np.float32)[None, ...]
        return (arr / safe_flat[None, ...]).astype(np.float32, copy=False)
    raise ValueError(f"Expected (C, H, W) or (T, C, H, W) image, got {arr.shape}")


def basicpy_apply_2d(
    image: np.ndarray,
    flatfield: np.ndarray,
    darkfield: np.ndarray | None = None,
    *,
    channel: str | int | None = None,
    meta_channels: tuple[str, ...] | list[str] = (),
    bounds_yxyx: tuple[int, int, int, int] | list[int] | None = None,
) -> np.ndarray:
    """Apply a 2-D or ``(C, H, W)`` BaSiC calibration to a 2-D frame or ROI crop."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"basicpy_apply_2d expects a 2-D image, got {arr.shape}")

    flat = np.asarray(flatfield, dtype=np.float32)
    dark = np.asarray(darkfield, dtype=np.float32) if darkfield is not None else None
    channels_list = [str(c) for c in meta_channels]

    if flat.ndim == 3:
        sel = 0
        if channel is not None and str(channel) != "":
            ch_str = str(channel)
            if ch_str in channels_list:
                sel = channels_list.index(ch_str)
            elif isinstance(channel, int) or ch_str.isdigit():
                sel = int(ch_str)
            elif channels_list:
                return arr
        if not (0 <= sel < flat.shape[0]):
            return arr
        flat_2d = flat[sel]
        if dark is not None and dark.ndim == 3:
            dark_2d = dark[sel] if sel < dark.shape[0] else None
        else:
            dark_2d = dark
    elif flat.ndim == 2:
        if channels_list and channel is not None and str(channel) != "":
            ch_str = str(channel)
            if ch_str not in channels_list and not ch_str.isdigit():
                return arr
        flat_2d = flat
        dark_2d = dark if (dark is not None and dark.ndim == 2) else None
    else:
        raise ValueError(f"flatfield must be 2-D or 3-D (C, H, W), got {flat.shape}")

    if bounds_yxyx is not None and flat_2d.shape != arr.shape:
        y0, y1, x0, x1 = [int(v) for v in bounds_yxyx]
        if (
            0 <= y0 < y1 <= flat_2d.shape[0]
            and 0 <= x0 < x1 <= flat_2d.shape[1]
            and (y1 - y0, x1 - x0) == arr.shape
        ):
            flat_2d = flat_2d[y0:y1, x0:x1]
            if dark_2d is not None and dark_2d.shape[0] >= y1 and dark_2d.shape[1] >= x1:
                dark_2d = dark_2d[y0:y1, x0:x1]

    if flat_2d.shape != arr.shape:
        raise ValueError(
            f"BaSiC flatfield shape {flat_2d.shape} does not match image shape {arr.shape}"
        )

    out = arr - dark_2d if dark_2d is not None else arr
    safe_flat = np.where(np.abs(flat_2d) < 1e-6, np.float32(1.0), flat_2d)
    return (out / safe_flat).astype(np.float32, copy=False)
