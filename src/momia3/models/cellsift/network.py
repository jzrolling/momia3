"""CellSift v5 network architecture and pure NumPy/SciPy preprocessing.

Key design guarantees:

- **Zero top-level ``torch`` or ``cv2`` imports**: preprocessing utilities
  (:func:`robust_normalize`, :func:`add_edge_channel`, :class:`Bouncer`) rely
  solely on ``numpy`` and ``scipy.ndimage``.
- **Bit-exact OpenCV parity**: :func:`rgb_to_gray_u8` uses OpenCV's 15-bit
  fixed-point RGB-to-gray coefficients and :func:`add_edge_channel` applies the
  exact ``3x3`` mirror-padded Laplacian (``ksize=1``), matching original
  CellSift v5 training/inference inputs pixel-for-pixel without requiring
  ``opencv-python``.
- **Clean 4-channel inference**: fixes legacy ``funnel_optimized.py`` bugs
  (3-channel ImageNet normalize applied to 4-channel tensors and ``squeeze()``
  collapsing single-sample batches to 0-D scalars).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

_LAPLACIAN_KERNEL = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
_ELLIPSE_3X3 = np.array(
    [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
    dtype=bool,
)
_CONN8 = np.ones((3, 3), dtype=int)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

__all__ = [
    "Bouncer",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "add_edge_channel",
    "build_cellsift_v5_model",
    "load_cellsift_checkpoint",
    "normalize_4channel_tensor",
    "preprocess_patches_torch",
    "resolve_device",
    "rgb_to_gray_u8",
    "robust_normalize",
]


def robust_normalize(
    img: np.ndarray,
    lower_percentile: float = 0.05,
    upper_percentile: float = 99.5,
) -> np.ndarray:
    """Percentile-clip and linearly stretch a 2D channel array into ``uint8 [0, 255]``."""
    arr = np.asarray(img)
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    # Bit-exact fast path for uint8/uint16 microscopy frames via histogram + float64 LUT
    if arr.dtype == np.uint16 or arr.dtype == np.uint8:
        max_v = 65536 if arr.dtype == np.uint16 else 256
        hist = np.bincount(arr.ravel(), minlength=max_v)
        cdf = np.cumsum(hist)
        n = int(cdf[-1])
        qs: list[float] = []
        for q in (lower_percentile, upper_percentile):
            pos = (float(q) / 100.0) * (n - 1)
            i0 = int(np.floor(pos))
            i1 = int(np.ceil(pos))
            v0 = int(np.searchsorted(cdf, i0 + 1))
            v1 = int(np.searchsorted(cdf, i1 + 1))
            qs.append(v0 + (pos - i0) * (v1 - v0))
        p_low, p_high = qs[0], qs[1]
        if p_high - p_low < 1e-6:
            return np.zeros(arr.shape, dtype=np.uint8)
        x = np.arange(max_v, dtype=np.float64)
        lut = ((np.clip(x, p_low, p_high) - p_low) / (p_high - p_low) * 255.0).astype(np.uint8)
        return lut[arr]

    img_float = np.asarray(arr, dtype=np.float64)
    p_low, p_high = np.percentile(img_float, (lower_percentile, upper_percentile))
    if p_high - p_low < 1e-6:
        return np.zeros(img_float.shape, dtype=np.uint8)
    img_clipped = np.clip(img_float, p_low, p_high)
    img_norm = (img_clipped - p_low) / (p_high - p_low) * 255.0
    return img_norm.astype(np.uint8)


def rgb_to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    """Convert ``(H, W, 3)`` uint8 RGB to uint8 grayscale matching ``cv2.COLOR_RGB2GRAY``."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB uint8 array, got shape {arr.shape}")
    r = arr[..., 0].astype(np.int32)
    g = arr[..., 1].astype(np.int32)
    b = arr[..., 2].astype(np.int32)
    # Exact OpenCV 15-bit fixed-point luminance weights (sum = 32768)
    return ((9798 * r + 19235 * g + 3735 * b + 16384) >> 15).astype(np.uint8)


def add_edge_channel(rgb_image: np.ndarray) -> np.ndarray:
    """Append the 3x3 Laplacian edge channel to an ``(H, W, 3)`` uint8 RGB patch.

    Channel order: ``[R=NileRed, G=Bright, B=DAPI, Edge=Laplacian]``.
    Matches ``cv2.Laplacian(gray, cv2.CV_64F, ksize=1)`` followed by
    ``np.uint8(np.absolute(laplacian))`` pixel-for-pixel.
    """
    rgb = np.asarray(rgb_image, dtype=np.uint8)
    gray = rgb_to_gray_u8(rgb).astype(np.int32)
    # numpy mode='reflect' matches scipy.ndimage mode='mirror' / cv2 BORDER_REFLECT_101
    pad = np.pad(gray, 1, mode="reflect")
    lap = pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:] - (gray << 2)
    laplacian_8u = np.abs(lap).astype(np.uint8)
    out = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    out[..., :3] = rgb
    out[..., 3] = laplacian_8u
    return out


def _otsu_threshold_u8(img_u8: np.ndarray) -> int:
    """Compute OpenCV-compatible uint8 Otsu threshold (foreground is ``img > t``)."""
    hist = np.bincount(img_u8.ravel(), minlength=256).astype(np.float64)
    total = float(img_u8.size)
    if total == 0:
        return 0
    sum_all = float(np.dot(np.arange(256, dtype=np.float64), hist))
    w_b = 0.0
    sum_b = 0.0
    best_var = -1.0
    best_t = 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0.0:
            continue
        w_f = total - w_b
        if w_f == 0.0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var = var
            best_t = t
    return best_t


class Bouncer:
    """Gate 1 traditional CV quality pre-filter (pure NumPy/SciPy port).

    Five-layer filter:
    0. Raw DAPI 99th-percentile intensity gate (bit-depth aware);
    1. Robust normalization (0.05-99.5%);
    2. Dual-mask (Otsu AND absolute threshold) + 8-connected area filter + 3x3 opening;
    3. DAPI intensity standard deviation gate;
    4. Brightfield Difference-of-Gaussians (DoG) edge strength inside mask.
    """

    def __init__(
        self,
        std_threshold: float = 5.0,
        min_area: int = 100,
        absolute_threshold: int = 25,
        dog_sigma1: float = 1.0,
        dog_sigma2: float = 5.0,
    ) -> None:
        self.std_threshold = float(std_threshold)
        self.min_area = int(min_area)
        self.absolute_threshold = int(absolute_threshold)
        self.dog_sigma1 = float(dog_sigma1)
        self.dog_sigma2 = float(dog_sigma2)

    @staticmethod
    def get_hard_threshold(img: np.ndarray) -> int:
        if img.dtype == np.uint8:
            return 30
        if img.dtype == np.uint16:
            return 1000
        return 30 if float(np.max(img)) <= 255.0 else 1000

    def check_raw_intensity_gate(
        self, img_dapi: np.ndarray, hard_threshold: int | None = None
    ) -> bool:
        if hard_threshold is None:
            hard_threshold = self.get_hard_threshold(img_dapi)
        return float(np.percentile(img_dapi, 99)) >= hard_threshold

    def create_robust_mask(self, img_dapi_norm: np.ndarray) -> np.ndarray:
        otsu_t = _otsu_threshold_u8(img_dapi_norm)
        mask_raw = (img_dapi_norm > otsu_t) & (img_dapi_norm > self.absolute_threshold)
        labels, n_comp = ndimage.label(mask_raw, structure=_CONN8)
        if n_comp == 0:
            return np.zeros(img_dapi_norm.shape, dtype=bool)
        sizes = np.bincount(labels.ravel())
        keep = sizes >= self.min_area
        keep[0] = False
        mask_filtered = keep[labels]
        return np.asarray(
            ndimage.binary_opening(mask_filtered, structure=_ELLIPSE_3X3), dtype=bool
        )

    def compute_dog(self, img: np.ndarray) -> np.ndarray:
        img_float = np.asarray(img, dtype=np.float64)
        g1 = ndimage.gaussian_filter(img_float, sigma=self.dog_sigma1, mode="mirror")
        g2 = ndimage.gaussian_filter(img_float, sigma=self.dog_sigma2, mode="mirror")
        return g1 - g2

    def evaluate(
        self,
        patch_dapi: np.ndarray,
        patch_bright: np.ndarray,
        patch_size: int = 224,
    ) -> tuple[bool, float]:
        """Return ``(passed, dog_edge_strength)`` for a single patch."""
        if patch_dapi.size == 0 or patch_bright.size == 0:
            return False, 0.0
        if not self.check_raw_intensity_gate(patch_dapi):
            return False, 0.0

        patch_dapi_norm = robust_normalize(patch_dapi, 0.05, 99.5)
        mask_clean = self.create_robust_mask(patch_dapi_norm)
        if int(np.count_nonzero(mask_clean)) < (patch_size * patch_size * 0.05):
            return False, 0.0

        if float(np.std(patch_dapi)) < self.std_threshold:
            return False, 0.0

        dog_map = self.compute_dog(patch_bright)
        cell_edges = np.abs(dog_map)[mask_clean]
        if cell_edges.size == 0:
            return False, 0.0
        edge_strength = float(np.mean(cell_edges))
        return (edge_strength > 0.0), (edge_strength if edge_strength > 0.0 else 0.0)


# ---------------------------------------------------------------------------
# Lazy PyTorch model utilities (torch imported only when called)
# ---------------------------------------------------------------------------


def resolve_device(device: str | None = None) -> Any:
    """Resolve a ``torch.device`` (``cuda`` -> ``mps`` -> ``cpu`` when ``None``)."""
    import torch

    if device is None or str(device).strip().lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(str(device))


def build_cellsift_v5_model(*, pretrained: bool = False) -> Any:
    """Construct the CellSift v5 4-channel ResNet18 ``QualityClassifier``.

    State-dict keys match ``cellsift_v5_trained.pth`` (``features.*`` and
    ``classifier.*``).
    """
    import torch
    import torch.nn as nn
    from torchvision import models

    class QualityClassifier(nn.Module):
        def __init__(self, use_pretrained: bool = False) -> None:
            super().__init__()
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if use_pretrained else None
            resnet = models.resnet18(weights=weights)
            if use_pretrained:
                pretrained_conv1 = resnet.conv1
                resnet.conv1 = nn.Conv2d(
                    4, 64, kernel_size=7, stride=2, padding=3, bias=False
                )
                with torch.no_grad():
                    resnet.conv1.weight[:, :3] = pretrained_conv1.weight
                    resnet.conv1.weight[:, 3:4] = pretrained_conv1.weight.mean(
                        dim=1, keepdim=True
                    )
            else:
                resnet.conv1 = nn.Conv2d(
                    4, 64, kernel_size=7, stride=2, padding=3, bias=False
                )
            self.features = nn.Sequential(*list(resnet.children())[:-1])
            self.classifier = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.features(x)
            feat = feat.reshape(feat.size(0), -1)
            return self.classifier(feat)

    return QualityClassifier(use_pretrained=pretrained)


def normalize_4channel_tensor(tensor: Any) -> Any:
    """Normalize ``(B, 4, H, W)`` or ``(4, H, W)`` float tensor in ``[0, 1]`` range.

    Channels 0..2 (R, G, B) use ImageNet mean/std; channel 3 (Edge) stays in ``[0, 1]``.
    """
    import torch

    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device)
    out = tensor.clone()
    if out.dim() == 4:
        out[:, :3] = (out[:, :3] - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
        if float(out[:, 3:4].max().item()) > 1.0:
            out[:, 3:4] = out[:, 3:4] / 255.0
        out[:, 3:4] = torch.clamp(out[:, 3:4], 0.0, 1.0)
        return out
    if out.dim() == 3:
        out[:3] = (out[:3] - mean.view(3, 1, 1)) / std.view(3, 1, 1)
        if float(out[3:4].max().item()) > 1.0:
            out[3:4] = out[3:4] / 255.0
        out[3:4] = torch.clamp(out[3:4], 0.0, 1.0)
        return out
    raise ValueError(f"Expected 3D or 4D tensor, got {out.dim()}D with shape {tuple(out.shape)}")


def _to_device_float_plane(arr: np.ndarray, device: Any) -> Any:
    """Upload a 2D numpy image plane to ``device`` preserving full precision."""
    import torch

    contiguous = np.ascontiguousarray(arr)
    if contiguous.dtype == np.uint8:
        return torch.from_numpy(contiguous).to(device, non_blocking=(device.type == "cuda")).to(torch.float32)
    if contiguous.dtype == np.uint16:
        try:
            return (
                torch.from_numpy(contiguous)
                .to(device, non_blocking=(device.type == "cuda"))
                .to(torch.float32)
            )
        except (TypeError, RuntimeError):
            return torch.from_numpy(contiguous.astype(np.float32)).to(
                device, non_blocking=(device.type == "cuda")
            )
    if contiguous.dtype == np.float64:
        return torch.from_numpy(contiguous).to(device, non_blocking=(device.type == "cuda"))
    return torch.from_numpy(contiguous.astype(np.float32, copy=False)).to(
        device, non_blocking=(device.type == "cuda")
    )


def _robust_normalize_patches_torch(
    patches: Any,
    *,
    lower_percentile: float = 0.05,
    upper_percentile: float = 99.5,
) -> Any:
    """Vectorized per-patch percentile normalization ``(N, ps, ps) -> uint8 (N, ps, ps)``.

    Matches :func:`robust_normalize` linearly interpolated quantiles and uint8
    truncation semantics while executing entirely on ``patches.device``.
    """
    import math
    import torch

    n_patches, ps_h, ps_w = int(patches.shape[0]), int(patches.shape[1]), int(patches.shape[2])
    m = ps_h * ps_w
    if n_patches == 0 or m == 0:
        return torch.zeros((n_patches, ps_h, ps_w), dtype=torch.uint8, device=patches.device)

    flat = patches.reshape(n_patches, m)
    pos_lo = (float(lower_percentile) / 100.0) * (m - 1)
    i0 = int(math.floor(pos_lo))
    i1 = int(math.ceil(pos_lo))
    f_lo = pos_lo - i0

    pos_hi = (float(upper_percentile) / 100.0) * (m - 1)
    j0 = int(math.floor(pos_hi))
    j1 = int(math.ceil(pos_hi))
    f_hi = pos_hi - j0

    k_lo = i1 + 1
    k_hi = m - j0
    if k_lo <= m // 4 and k_hi <= m // 4:
        lo_vals, _ = torch.topk(flat, k=k_lo, dim=1, largest=False, sorted=True)
        v_lo0 = lo_vals[:, i0].to(torch.float64)
        v_lo1 = lo_vals[:, i1].to(torch.float64)
        hi_vals, _ = torch.topk(flat, k=k_hi, dim=1, largest=True, sorted=True)
        v_hi0 = hi_vals[:, (m - 1) - j0].to(torch.float64)
        v_hi1 = hi_vals[:, (m - 1) - j1].to(torch.float64)
    else:
        sorted_vals, _ = torch.sort(flat, dim=1)
        v_lo0 = sorted_vals[:, i0].to(torch.float64)
        v_lo1 = sorted_vals[:, i1].to(torch.float64)
        v_hi0 = sorted_vals[:, j0].to(torch.float64)
        v_hi1 = sorted_vals[:, j1].to(torch.float64)

    p_low = (v_lo0 + f_lo * (v_lo1 - v_lo0)).unsqueeze(1)
    p_high = (v_hi0 + f_hi * (v_hi1 - v_hi0)).unsqueeze(1)
    span = p_high - p_low
    valid = span >= 1e-6
    safe_span = torch.where(valid, span, torch.ones_like(span))

    flat64 = flat.to(torch.float64)
    clipped = torch.minimum(torch.maximum(flat64, p_low), p_high)
    norm = (clipped - p_low) / safe_span * 255.0
    norm = torch.where(valid, norm, torch.zeros_like(norm))
    return norm.to(torch.uint8).reshape(n_patches, ps_h, ps_w)


def preprocess_patches_torch(
    bright: np.ndarray,
    nilered: np.ndarray | None,
    dapi: np.ndarray | None,
    coords: list[tuple[int, int]],
    *,
    patch_size: int = 224,
    device: Any = None,
    lower_percentile: float = 0.05,
    upper_percentile: float = 99.5,
) -> Any:
    """Vectorized GPU/torch patch extraction, normalization, RGB2GRAY, and Laplacian.

    Returns a normalized ``(N, 4, patch_size, patch_size)`` ``float32`` tensor on
    ``device`` ready for direct ResNet18 inference, with bit-exact parity to the
    NumPy/SciPy CPU path (:func:`robust_normalize` + :func:`add_edge_channel` +
    :func:`normalize_4channel_tensor`).
    """
    import torch
    import torch.nn.functional as F

    dev = resolve_device(None) if device is None else device
    ps = int(patch_size)
    n_patches = len(coords)
    if n_patches == 0:
        return torch.empty((0, 4, ps, ps), dtype=torch.float32, device=dev)

    xs = torch.tensor([int(c[0]) for c in coords], dtype=torch.long, device=dev)
    ys = torch.tensor([int(c[1]) for c in coords], dtype=torch.long, device=dev)
    offs = torch.arange(ps, dtype=torch.long, device=dev)
    y_idx = ys[:, None, None] + offs[None, :, None]
    x_idx = xs[:, None, None] + offs[None, None, :]

    g_plane = _to_device_float_plane(bright, dev)
    g_u8 = _robust_normalize_patches_torch(
        g_plane[y_idx, x_idx],
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
    )
    del g_plane

    if nilered is not None:
        r_plane = _to_device_float_plane(nilered, dev)
        r_u8 = _robust_normalize_patches_torch(
            r_plane[y_idx, x_idx],
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )
        del r_plane
    else:
        r_u8 = torch.zeros((n_patches, ps, ps), dtype=torch.uint8, device=dev)

    if dapi is not None:
        b_plane = _to_device_float_plane(dapi, dev)
        b_u8 = _robust_normalize_patches_torch(
            b_plane[y_idx, x_idx],
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )
        del b_plane
    else:
        b_u8 = torch.zeros((n_patches, ps, ps), dtype=torch.uint8, device=dev)

    # Exact OpenCV 15-bit fixed-point RGB2GRAY
    gray_i32 = (
        9798 * r_u8.to(torch.int32)
        + 19235 * g_u8.to(torch.int32)
        + 3735 * b_u8.to(torch.int32)
        + 16384
    ) >> 15

    # Exact 3x3 reflect-padded 4-neighbor Laplacian with modulo-256 uint8 wrap
    g_f = gray_i32.to(torch.float32).unsqueeze(1)
    pad = F.pad(g_f, (1, 1, 1, 1), mode="reflect")
    lap = (
        pad[:, :, :-2, 1:-1]
        + pad[:, :, 2:, 1:-1]
        + pad[:, :, 1:-1, :-2]
        + pad[:, :, 1:-1, 2:]
        - 4.0 * g_f
    )
    edge_u8 = (lap.abs().to(torch.int32) & 255).to(torch.uint8).squeeze(1)

    x = torch.stack([r_u8, g_u8, b_u8, edge_u8], dim=1).to(torch.float32).div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    x[:, :3] = (x[:, :3] - mean) / std
    return x


def load_cellsift_checkpoint(
    model_path: str, device: Any
) -> tuple[Any, dict[str, Any]]:
    """Load a CellSift v5 checkpoint onto ``device`` in eval mode."""
    import torch

    model = build_cellsift_v5_model(pretrained=False).to(device)
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # Compatibility with older PyTorch versions lacking weights_only kwarg
        checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        info = {
            "epoch": checkpoint.get("epoch", "unknown"),
            "val_loss": checkpoint.get("val_loss", "unknown"),
            "val_acc": checkpoint.get("val_acc", "unknown"),
        }
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
        info = {"epoch": "unknown", "val_loss": "unknown", "val_acc": "unknown"}
    else:
        raise ValueError(f"Unsupported CellSift checkpoint format in {model_path}")

    model.load_state_dict(state_dict)
    model.eval()
    return model, info
