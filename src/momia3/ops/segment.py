"""Segmentation operators (ARCHITECTURE.md §4.2).

Traditional threshold segmentation (ported from ``momia2/segment/mask.py``
as pure functions with explicit pydantic parameters instead of
``configparser``), AI-segmenter protocol/registry and the Omnipose backend parameter model (implemented in momia3.models.omnipose_lite), probability-map
post-processing (ported from ``momia2/segment/_helper.py``), normalized
per-instance distance maps, weighted-window patch stitching (ported
from momia2's ``Patchifier`` as pure functions), and distance-transform
declumping for crowded fields (:func:`declump`).

Probability-map convention: ``prob`` has shape ``(c, y, x)`` with channel
0 = background, 1 = edge, 2 = cell interior (seed), matching the momia2
3-class U-Net output layout.
"""

from __future__ import annotations

from .maskqc import mask_qc

import logging
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol, Union, runtime_checkable

import numpy as np
from numba import njit
from pydantic import BaseModel, Field
from scipy import ndimage
from skimage import feature, filters, measure, morphology, segmentation

from ._fast_kernels import (
    fast_convex_hull_object,
    fast_find_boundaries,
    fast_hysteresis_threshold,
    fast_threshold_li,
    has_cv2,
)

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:
    """Backend-independent instance reconstruction output.

    ``foreground`` is the predicted foreground before instance cleanup, while
    ``labels`` contains the final sequential instance IDs. ``distance`` is
    populated by distance-based backends and is ``None`` for three-class
    probability maps. Omnipose can additionally return raw ``flow`` and
    ``boundary`` arrays. ``qc`` contains JSON-safe scalar diagnostics.
    """

    labels: np.ndarray
    foreground: np.ndarray
    distance: np.ndarray | None = None
    qc: dict[str, str | int | float | bool] = field(default_factory=dict)
    flow: np.ndarray | None = None
    boundary: np.ndarray | None = None

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels)
        foreground = np.asarray(self.foreground)
        if labels.ndim != 2:
            raise ValueError(f"labels must be 2D, got {labels.shape}")
        if foreground.shape != labels.shape:
            raise ValueError(
                f"foreground shape {foreground.shape} does not match labels {labels.shape}"
            )
        self.labels = labels.astype(np.uint32, copy=False)
        self.foreground = foreground.astype(bool, copy=False)
        if self.distance is not None:
            distance = np.asarray(self.distance)
            if distance.shape != labels.shape:
                raise ValueError(
                    f"distance shape {distance.shape} does not match labels {labels.shape}"
                )
            self.distance = distance.astype(np.float32, copy=False)
        if self.flow is not None:
            flow = np.asarray(self.flow)
            if flow.shape != (2, *labels.shape):
                raise ValueError(
                    f"flow shape {flow.shape} does not match labels {labels.shape}"
                )
            self.flow = flow.astype(np.float32, copy=False)
        if self.boundary is not None:
            boundary = np.asarray(self.boundary)
            if boundary.shape != labels.shape:
                raise ValueError(
                    f"boundary shape {boundary.shape} does not match labels {labels.shape}"
                )
            self.boundary = boundary.astype(np.float32, copy=False)
        self.qc = dict(self.qc)


def _remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    """``remove_small_objects`` with momia2's ``min_size`` semantics.

    skimage >= 0.26 deprecated ``min_size`` in favor of ``max_size`` with
    off-by-one semantics (objects with size ``<= max_size`` are removed).
    """
    if min_size <= 1:
        return mask
    return morphology.remove_small_objects(mask, max_size=min_size - 1)

__all__ = [
    "ThresholdParams",
    "OmniposeParams",
    "ProbToLabelsParams",
    "DeclumpParams",
    "BinaryMorphParams",
    "LabelMorphParams",
    "InvertMaskParams",
    "CombineMasksParams",
    "SegmentationResult",
    "Segmenter",
    "SEGMENTERS",
    "PatchGrid",
    "threshold_segment",
    "cleanup_labels",
    "watershed_instances",
    "prob_to_result",
    "prob_to_labels",
    "compute_dist",
    "declump_result",
    "declump",
    "binary_morphology",
    "label_morphology",
    "invert_mask",
    "combine_masks",
    "register_segmenter",
    "get_segmenter",
    "build_patch_grid",
    "patchify",
    "unpatchify",
    "mask_qc",
    "MaskToLabelsParams",
    "mask_to_labels",
    "ReconstructParams",
    "reconstruct",
]


# ---------------------------------------------------------------------------
# Threshold segmentation (ported from momia2/segment/mask.py)
# ---------------------------------------------------------------------------


class ThresholdParams(BaseModel):
    """Parameters of :func:`threshold_segment`.

    Defaults reproduce momia2's ``mask_composite`` configuration
    (``sauvola_window_size=9``, ``sauvola_k=0.05``, ``min_size=10``,
    ``overlap_threshold=0.5``, dilation on, opening off).
    """

    method: Literal[
        "isodata",
        "otsu",
        "li",
        "triangle",
        "yen",
        "sauvola",
        "niblack",
        "local",
        "multiotsu",
        "hysteresis",
        "manual",
        "percentile",
        "composite",
    ] = Field(
        "composite",
        description="Thresholding algorithm (global, local, hysteresis, manual, percentile, composite)",
    )
    dark_foreground: bool = Field(
        True, description="Cells darker than background (phase contrast)"
    )
    block_size: int = Field(15, ge=3, description="Window for method='local'")
    local_offset: float = Field(
        0.0, description="Offset subtracted from the local threshold (method='local')"
    )
    sauvola_window: int = Field(9, ge=3, description="Sauvola/Niblack window size (px)")
    sauvola_k: float = Field(0.05, gt=0, description="Sauvola/Niblack sensitivity k")
    threshold_value: float = Field(
        0.5, description="Fixed intensity cutoff for method='manual'"
    )
    percentile: float = Field(
        90.0,
        ge=0.0,
        le=100.0,
        description="Percentile cutoff for method='percentile' (lower tail if dark_foreground)",
    )
    hysteresis_low: float | None = Field(
        None,
        description="Lower hysteresis threshold (None = auto from Otsu * 0.6)",
    )
    hysteresis_high: float | None = Field(
        None,
        description="Upper hysteresis threshold (None = auto from Otsu)",
    )
    multiotsu_classes: int = Field(
        3, ge=2, le=5, description="Number of intensity classes for method='multiotsu'"
    )
    multiotsu_class_index: int = Field(
        0,
        ge=0,
        le=3,
        description="Threshold index (0..classes-2) chosen from multiotsu cutoffs",
    )
    min_size: int = Field(
        10, ge=0, description="Minimum object size kept in final mask (px)"
    )
    opening: bool = Field(
        False, description="Binary opening to delink neighbors (composite)"
    )
    dilation: bool = Field(
        True, description="Final binary dilation by 1 px (composite)"
    )
    overlap_threshold: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Minimum overlap fraction with the global mask (composite)",
    )


class OmniposeParams(BaseModel):
    """Parameters of the Omnipose segmentation backend (segment.omnipose).

    The Omnipose network outputs flow/dist/boundary channels and is handled by
    the label-producing adapter in momia3.models.omnipose_lite.segmenter; it
    does not go through prob_to_labels.
    """

    weights_path: str | None = Field(
        None,
        description="Omnipose checkpoint; None resolves MOMIA3_OMNIPOSE_WEIGHTS "
        "or ~/.cellpose/models/<model_name>",
    )
    model_name: str = Field(
        "bact_phase_omnitorch_0",
        description="Omnipose pretrained model name or alias (e.g. bact_phase_omnitorch_0, bact_fluor_omnitorch_0)",
    )
    auto_download: bool = Field(
        True,
        description="Automatically download missing Omnipose weights into ~/.cellpose/models",
    )
    device: str | None = Field(
        None, description="torch device (cuda/mps/cpu); None picks the best available"
    )
    half: bool = Field(
        True, description="CUDA bf16 autocast (fp16 overflows in CPnet)"
    )
    niter: int = Field(200, ge=1, description="Euler integration iterations")
    rescale: float = Field(
        1.0, gt=0, description="Input scale; diam_mean / actual cell diameter"
    )
    resample: bool = Field(
        True, description="Restore network outputs to native size before dynamics"
    )
    mask_threshold: float = Field(
        0.0, description="Cell-mask threshold on the distance channel"
    )
    flow_threshold: float = Field(
        0.0, ge=0, description="Reject masks above this flow error; 0 disables QC"
    )
    return_flow: bool = Field(False, description="Return the raw two-channel network flow")
    return_boundary: bool = Field(False, description="Return the raw network boundary")
    diam_threshold: float = Field(
        12.0, gt=0, description="Mask-reconstruction diameter threshold (px)"
    )
    min_size: int = Field(15, ge=0, description="Minimum instance size (px)")
    max_size: int | None = Field(
        None, ge=1, description="Maximum instance size (px); None disables"
    )
    hole_size: int = Field(3, ge=0, description="Fill holes up to this size (px)")


def _binarize(image: np.ndarray, threshold: np.ndarray | float, dark: bool) -> np.ndarray:
    """Apply a scalar or per-pixel threshold honoring polarity."""
    if dark:
        return image < threshold
    return image > threshold


def _mask_isodata(image: np.ndarray, dark: bool) -> np.ndarray:
    """Global isodata threshold (momia2 ``mask_isodata``)."""
    return _binarize(image, filters.threshold_isodata(image), dark)


def _mask_sauvola(image: np.ndarray, dark: bool, window: int, k: float) -> np.ndarray:
    """Local Sauvola threshold (momia2 ``mask_sauvola``)."""
    window = max(3, window | 1)  # sauvola requires an odd window
    return _binarize(image, filters.threshold_sauvola(image, window_size=window, k=k), dark)


def _mask_local(image: np.ndarray, dark: bool, block_size: int, offset: float) -> np.ndarray:
    """Local adaptive threshold (momia2 ``mask_local`` + explicit offset)."""
    block_size = max(3, block_size | 1)
    th = filters.threshold_local(image, block_size=block_size, offset=offset)
    return _binarize(image, th, dark)


def _mask_composite(image: np.ndarray, params: ThresholdParams) -> np.ndarray:
    """Composite local+global mask (momia2 ``mask_composite``, vectorized).

    Union of the Sauvola (local) and isodata (global) masks, small-object
    removal, then regionprops overlap filtering: connected components whose
    overlap fraction with the global mask is below
    ``params.overlap_threshold`` are discarded (momia2 computed the same
    quantity as ``mean_intensity`` of the binary global mask per region).
    """
    local_mask = _mask_sauvola(
        image, params.dark_foreground, params.sauvola_window, params.sauvola_k
    )
    global_mask = _mask_isodata(image, params.dark_foreground)
    init = _remove_small(local_mask | global_mask, params.min_size)
    if params.opening:
        init = morphology.opening(init)

    labels = measure.label(init)
    n = int(labels.max())
    if n == 0:
        logger.warning("composite mask is empty after small-object removal")
        return np.zeros(image.shape, dtype=bool)
    index = np.arange(1, n + 1)
    overlap = ndimage.sum_labels(global_mask.astype(np.float64), labels, index=index)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:].astype(np.float64)
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = (overlap / np.maximum(sizes, 1.0)) >= params.overlap_threshold
    binary = keep[labels]
    if params.dilation:
        binary = morphology.dilation(binary)
    return binary


def threshold_segment(
    image: np.ndarray, params: ThresholdParams | None = None
) -> np.ndarray:
    """Binarize a 2D image into a boolean foreground mask.

    Parameters
    ----------
    image : numpy.ndarray
        2D grayscale image (dark rods on bright background by default).
    params : ThresholdParams, optional
        Algorithm and thresholds.

    Returns
    -------
    numpy.ndarray
        Boolean mask, ``True`` on foreground (cells).
    """
    params = params or ThresholdParams()
    work = np.asarray(image, dtype=np.float32)
    if work.ndim != 2:
        raise ValueError(f"threshold_segment expects a 2D image, got {work.shape}")
    if params.method == "isodata":
        mask = _mask_isodata(work, params.dark_foreground)
    elif params.method == "otsu":
        mask = _binarize(work, float(filters.threshold_otsu(work)), params.dark_foreground)
    elif params.method == "li":
        mask = _binarize(work, fast_threshold_li(work), params.dark_foreground)
    elif params.method == "triangle":
        mask = _binarize(work, float(filters.threshold_triangle(work)), params.dark_foreground)
    elif params.method == "yen":
        mask = _binarize(work, float(filters.threshold_yen(work)), params.dark_foreground)
    elif params.method == "sauvola":
        mask = _mask_sauvola(
            work, params.dark_foreground, params.sauvola_window, params.sauvola_k
        )
    elif params.method == "niblack":
        window = max(3, int(params.sauvola_window) | 1)
        th = filters.threshold_niblack(work, window_size=window, k=float(params.sauvola_k))
        mask = _binarize(work, th, params.dark_foreground)
    elif params.method == "local":
        mask = _mask_local(
            work, params.dark_foreground, params.block_size, params.local_offset
        )
    elif params.method == "multiotsu":
        thresholds = filters.threshold_multiotsu(work, classes=int(params.multiotsu_classes))
        idx = min(int(params.multiotsu_class_index), len(thresholds) - 1)
        mask = _binarize(work, float(thresholds[idx]), params.dark_foreground)
    elif params.method == "hysteresis":
        signal_img = -work if params.dark_foreground else work
        if params.hysteresis_high is not None and params.hysteresis_low is not None:
            lo = -float(params.hysteresis_high) if params.dark_foreground else float(params.hysteresis_low)
            hi = -float(params.hysteresis_low) if params.dark_foreground else float(params.hysteresis_high)
        else:
            otsu = float(filters.threshold_otsu(signal_img))
            s_min = float(signal_img.min())
            hi = otsu
            lo = s_min + 0.6 * (otsu - s_min)
        mask = fast_hysteresis_threshold(signal_img, lo, hi)
    elif params.method == "manual":
        mask = _binarize(work, float(params.threshold_value), params.dark_foreground)
    elif params.method == "percentile":
        q = float(100.0 - params.percentile) if params.dark_foreground else float(params.percentile)
        th = float(np.percentile(work, q))
        mask = _binarize(work, th, params.dark_foreground)
    else:
        mask = _mask_composite(work, params)
    if params.min_size > 1:
        mask = _remove_small(mask, params.min_size)
    logger.debug("threshold_segment: method=%s", params.method)
    return np.asarray(mask, dtype=bool)


# ---------------------------------------------------------------------------
# Shared instance reconstruction and cleanup
# ---------------------------------------------------------------------------


@njit(cache=True)
def _fill_small_holes_compiled(mask: np.ndarray, hole_size: float) -> np.ndarray:
    h, w = mask.shape
    visited = mask.copy()
    stack_y = np.empty(h * w, dtype=np.int32)
    stack_x = np.empty(h * w, dtype=np.int32)
    component_y = np.empty(h * w, dtype=np.int32)
    component_x = np.empty(h * w, dtype=np.int32)
    top = 0
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y, x]:
                visited[y, x] = True
                stack_y[top] = y
                stack_x[top] = x
                top += 1
    for x in range(w):
        for y in (0, h - 1):
            if not visited[y, x]:
                visited[y, x] = True
                stack_y[top] = y
                stack_x[top] = x
                top += 1
    while top:
        top -= 1
        y = stack_y[top]
        x = stack_x[top]
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy = y + dy
            xx = x + dx
            if 0 <= yy < h and 0 <= xx < w and not visited[yy, xx]:
                visited[yy, xx] = True
                stack_y[top] = yy
                stack_x[top] = xx
                top += 1
    filled = mask.copy()
    for y in range(h):
        for x in range(w):
            if visited[y, x]:
                continue
            top = 0
            count = 0
            visited[y, x] = True
            stack_y[top] = y
            stack_x[top] = x
            top += 1
            while top:
                top -= 1
                yy = stack_y[top]
                xx = stack_x[top]
                component_y[count] = yy
                component_x[count] = xx
                count += 1
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    yyy = yy + dy
                    xxx = xx + dx
                    if 0 <= yyy < h and 0 <= xxx < w and not visited[yyy, xxx]:
                        visited[yyy, xxx] = True
                        stack_y[top] = yyy
                        stack_x[top] = xxx
                        top += 1
            if count < hole_size:
                for index in range(count):
                    filled[component_y[index], component_x[index]] = True
    return filled


def _fill_small_holes(mask: np.ndarray, hole_size: float) -> np.ndarray:
    """Fill enclosed background components smaller than ``hole_size`` pixels."""
    return _fill_small_holes_compiled(np.asarray(mask, dtype=bool), float(hole_size))


def cleanup_labels(
    labels: np.ndarray,
    min_size: int = 0,
    max_size: int | None = None,
    hole_size: float = 0.0,
) -> np.ndarray:
    """Filter, fill and sequentially renumber a 2D instance-label image.

    ``hole_size`` is a percentage of each instance's area, matching Omnipose;
    zero disables hole filling. Size limits are expressed in pixels.
    """
    if min_size < 0:
        raise ValueError("min_size must be >= 0")
    if max_size is not None and max_size < 1:
        raise ValueError("max_size must be >= 1 or None")
    if hole_size < 0:
        raise ValueError("hole_size must be >= 0")
    source = np.asarray(labels)
    if source.ndim != 2:
        raise ValueError(f"cleanup_labels expects a 2D label image, got {source.shape}")
    if np.any(source < 0):
        raise ValueError("cleanup_labels expects non-negative labels")
    source = source.astype(np.uint32, copy=False)
    out = np.zeros(source.shape, dtype=np.uint32)
    n_input = int(source.max()) if source.size else 0
    if n_input == 0:
        return out

    areas = np.bincount(source.ravel(), minlength=n_input + 1)
    if hole_size == 0 or float(areas.max()) * hole_size < 100.0:
        keep = (areas >= min_size) & (areas > 0)
        keep[0] = False
        if max_size is not None:
            keep &= areas <= max_size
        mapping = np.cumsum(keep, dtype=np.uint32)
        mapping[~keep] = 0
        return mapping[source]
    slices = ndimage.find_objects(source)
    next_id = 0
    for label_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        area = int(areas[label_id])
        if area < min_size or (max_size is not None and area > max_size):
            continue
        mask = source[sl] == label_id
        fill = area * hole_size / 100.0
        if fill >= 1.0:
            mask = _fill_small_holes(mask, fill)
        next_id += 1
        out[sl][mask] = next_id
    return out


def watershed_instances(
    foreground: np.ndarray,
    markers: np.ndarray,
    elevation: np.ndarray,
    *,
    compactness: float = 0.0,
    watershed_line: bool = False,
    min_size: int = 0,
    max_size: int | None = None,
) -> np.ndarray:
    """Shared marker-controlled watershed followed by instance cleanup."""
    foreground = np.asarray(foreground, dtype=bool)
    markers = np.asarray(markers)
    elevation = np.asarray(elevation, dtype=np.float32)
    if foreground.ndim != 2:
        raise ValueError(f"foreground must be 2D, got {foreground.shape}")
    if markers.shape != foreground.shape or elevation.shape != foreground.shape:
        raise ValueError(
            "foreground, markers and elevation must have identical shapes; got "
            f"{foreground.shape}, {markers.shape}, {elevation.shape}"
        )
    if int(markers.max()) == 0:
        return np.zeros(foreground.shape, dtype=np.uint32)
    labels = segmentation.watershed(
        elevation,
        markers=markers,
        mask=foreground,
        compactness=compactness,
        watershed_line=watershed_line,
    )
    return cleanup_labels(labels, min_size=min_size, max_size=max_size)


# ---------------------------------------------------------------------------
# Probability-map post-processing (ported from momia2/segment/_helper.py)
# ---------------------------------------------------------------------------


class ProbToLabelsParams(BaseModel):
    """Parameters of :func:`prob_to_labels`.

    ``seed_thresholds`` generalizes momia2's single ``seed_min`` to a
    ladder: strict (high) seeds are placed first, then components from
    lower thresholds that do not overlap existing markers are added, which
    recovers dim cells without merging touching ones.
    """

    bg_channel: int = Field(0, ge=0, description="Background probability channel")
    edge_channel: int = Field(1, ge=0, description="Edge probability channel")
    seed_channel: int = Field(2, ge=0, description="Cell-interior (seed) channel")
    fg_threshold: float = Field(
        0.4,
        gt=0,
        lt=1,
        description="Foreground where background prob < fg_threshold",
    )
    fg_erosion_radius: int = Field(
        1, ge=0, description="Foreground erosion radius (px), 0 disables"
    )
    seed_thresholds: tuple[float, ...] = Field(
        (0.5, 0.3), description="Seed-probability threshold ladder"
    )
    edge_max: float = Field(
        0.75, gt=0, lt=1, description="Seeds excluded where edge prob >= edge_max"
    )
    min_seed_size: int = Field(20, ge=0, description="Minimum seed component size (px)")
    seed_opening_radius: int = Field(
        1, ge=0, description="Seed binary-opening radius (px), 0 disables"
    )
    min_cell_size: int = Field(10, ge=0, description="Minimum final instance size (px)")
    compactness: float = Field(
        0.0, ge=0.0, description="Watershed compactness (0 = pure watershed)"
    )
    watershed_line: bool = Field(
        False, description="Separate instances by 1-px watershed lines"
    )


def _extract_seeds(prob: np.ndarray, params: ProbToLabelsParams) -> np.ndarray:
    """Labeled seed markers from the threshold ladder."""
    seed_prob = prob[params.seed_channel]
    edge_prob = prob[params.edge_channel]
    markers = np.zeros(seed_prob.shape, dtype=np.int32)
    next_id = 0
    for threshold in sorted(params.seed_thresholds, reverse=True):
        seed = (seed_prob > threshold) & (edge_prob < params.edge_max)
        if params.seed_opening_radius > 0:
            seed = morphology.opening(seed, morphology.disk(params.seed_opening_radius))
        seed = _remove_small(seed, params.min_seed_size)
        components = measure.label(seed)
        for comp in range(1, int(components.max()) + 1):
            comp_mask = components == comp
            # Ladder rule: only add components not overlapping placed markers.
            if np.any(markers[comp_mask] > 0):
                continue
            next_id += 1
            markers[comp_mask] = next_id
    return markers


def prob_to_result(
    prob: np.ndarray, params: ProbToLabelsParams | None = None
) -> SegmentationResult:
    """Reconstruct instances from a three-class probability map.

    Foreground comes from the background channel, hierarchical interior seeds
    exclude high-edge pixels, and shared watershed reconstruction grows the
    seeds on ``1 - interior_probability`` inside the foreground mask.
    """
    params = params or ProbToLabelsParams()
    prob = np.asarray(prob, dtype=np.float32)
    if prob.ndim != 3:
        raise ValueError(f"prob_to_result expects (c, y, x), got {prob.shape}")
    n_channels = prob.shape[0]
    for name, ch in (
        ("bg_channel", params.bg_channel),
        ("edge_channel", params.edge_channel),
        ("seed_channel", params.seed_channel),
    ):
        if ch >= n_channels:
            raise ValueError(f"{name}={ch} out of range for {n_channels} channels")

    foreground = prob[params.bg_channel] < params.fg_threshold
    if params.fg_erosion_radius > 0:
        foreground = morphology.erosion(
            foreground, morphology.disk(params.fg_erosion_radius)
        )
    markers = _extract_seeds(prob, params)
    n_seeds = int(markers.max())
    qc = {
        "backend": "probability",
        "n_seeds": n_seeds,
        "foreground_pixels": int(foreground.sum()),
    }
    if n_seeds == 0:
        logger.warning("prob_to_result: no seeds found; returning empty labels")
        return SegmentationResult(
            labels=np.zeros(prob.shape[1:], dtype=np.uint32),
            foreground=foreground,
            qc={**qc, "n_instances": 0},
        )

    labels = watershed_instances(
        foreground,
        markers,
        1.0 - prob[params.seed_channel],
        compactness=params.compactness,
        watershed_line=params.watershed_line,
        min_size=params.min_cell_size,
    )
    logger.debug("prob_to_result: %d instance(s)", int(labels.max()))
    return SegmentationResult(
        labels=labels,
        foreground=foreground,
        qc={**qc, "n_instances": int(labels.max())},
    )


def prob_to_labels(
    prob: np.ndarray, params: ProbToLabelsParams | None = None
) -> np.ndarray:
    """Return only the labels of :func:`prob_to_result` for compatibility."""
    return prob_to_result(prob, params).labels


# ---------------------------------------------------------------------------
# Normalized distance map (ported from momia2 compute_dist, vectorized)
# ---------------------------------------------------------------------------


def compute_dist(labels: np.ndarray, max_value: float = 7.0) -> np.ndarray:
    """Normalized per-instance Euclidean distance transform.

    Port of momia2's ``compute_dist`` (momia2/segment/_helper.py),
    replacing the per-instance spline/contour logic and full-image loops
    with a bounding-box-cropped :func:`scipy.ndimage.distance_transform_edt`
    per label: distances are computed inside each instance only (instance
    borders act as zeros), then the whole map is scaled to
    ``[0, max_value]`` by its global maximum (momia2's
    ``normalize_image(min_perc=0, max_perc=100, min_v=0, max_v=7)``).

    Parameters
    ----------
    labels : numpy.ndarray
        2D instance label image; 0 is background.
    max_value : float
        Upper bound of the normalized output range.

    Returns
    -------
    numpy.ndarray
        Normalized distance map, float32, same shape as ``labels``.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"compute_dist expects a 2D label image, got {labels.shape}")
    out = np.zeros(labels.shape, dtype=np.float32)
    slices = ndimage.find_objects(labels)
    for label_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        crop = labels[sl] == label_id
        dist = ndimage.distance_transform_edt(crop)
        region = out[sl]
        region[crop] = np.maximum(region[crop], dist[crop].astype(np.float32))
    peak = float(out.max())
    if peak > 0:
        out *= np.float32(max_value / peak)
    return out


# ---------------------------------------------------------------------------
# Declumping (EDT + peak_local_max + marker watershed)
# ---------------------------------------------------------------------------


class DeclumpParams(BaseModel):
    """Parameters of :func:`declump`.

    Defaults target bacterial rods: ``threshold_abs=2`` px suppresses
    shallow distance ridges on mask boundary noise, ``min_distance=5`` px
    enforces one seed per cell body, and 1-px watershed lines keep the
    split instances disjoint for downstream outline/midline extraction.
    When a precomputed ``dist`` is passed (e.g. the ``[0, 7]`` normalized
    map of :func:`compute_dist`), ``threshold_abs`` is expressed in that
    map's units and should be rescaled accordingly.
    """

    min_distance: int = Field(
        5, ge=1, description="Minimum spacing between seed peaks (px)"
    )
    threshold_abs: float = Field(
        2.0,
        ge=0.0,
        description="Minimum distance-map value eligible as a seed peak",
    )
    smooth_sigma: float = Field(
        1.0,
        ge=0.0,
        description=(
            "Gaussian sigma (px) applied to the distance map before peak "
            "detection; suppresses pixel-level local maxima along the EDT "
            "ridge of elongated cells (0 disables). The watershed itself "
            "always runs on the unsmoothed map."
        ),
    )
    h_maxima: float | None = Field(
        1.0,
        ge=0.0,
        description=(
            "Optional h-maxima prominence (distance-map units) applied "
            "before peak detection: local maxima standing less than h above "
            "their surroundings are suppressed, which removes secondary "
            "ridge bumps on elongated cells that smoothing and min_distance "
            "alone cannot (None disables)."
        ),
    )
    footprint_radius: int | None = Field(
        None,
        ge=1,
        description=(
            "Optional disk radius used as the peak_local_max footprint "
            "(overrides min_distance when set)"
        ),
    )
    exclude_border: bool = Field(
        False, description="Exclude seed peaks touching the image border"
    )
    min_cell_size: int = Field(
        10, ge=0, description="Minimum final instance size (px)"
    )
    compactness: float = Field(
        0.0, ge=0.0, description="Watershed compactness (0 = pure watershed)"
    )
    watershed_line: bool = Field(
        True, description="Separate instances by 1-px watershed lines"
    )


def declump_result(
    mask: np.ndarray,
    dist: np.ndarray | None = None,
    *,
    params: DeclumpParams | None = None,
) -> SegmentationResult:
    """Split merged foreground blobs using distance-peak watershed.

    A caller-provided distance map is used unchanged; otherwise the Euclidean
    distance transform of the foreground is computed. If no seed survives,
    connected components provide the fallback instead of dropping the blob.
    """
    params = params or DeclumpParams()
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"declump_result expects a 2D mask/label image, got {mask.shape}")
    foreground = mask > 0
    if dist is None:
        distance = ndimage.distance_transform_edt(foreground).astype(np.float32)
    else:
        distance = np.asarray(dist, dtype=np.float32)
        if distance.shape != foreground.shape:
            raise ValueError(
                f"declump_result: dist shape {distance.shape} does not match "
                f"mask {foreground.shape}"
            )

    qc = {
        "backend": "distance",
        "n_peaks": 0,
        "foreground_pixels": int(foreground.sum()),
    }
    if not bool(foreground.any()):
        logger.warning("declump_result: empty foreground; returning empty labels")
        return SegmentationResult(
            labels=np.zeros(mask.shape, dtype=np.uint32),
            foreground=foreground,
            distance=distance,
            qc={**qc, "reconstruction": "empty", "n_instances": 0},
        )

    footprint = (
        morphology.disk(params.footprint_radius)
        if params.footprint_radius is not None
        else None
    )
    peak_map = (
        ndimage.gaussian_filter(distance, params.smooth_sigma)
        if params.smooth_sigma > 0
        else distance
    )
    if params.h_maxima is not None and params.h_maxima > 0:
        prominent = morphology.h_maxima(peak_map, params.h_maxima)
        peak_map = np.where(prominent, peak_map, 0.0)
    coords = feature.peak_local_max(
        peak_map,
        min_distance=None if footprint is not None else params.min_distance,
        threshold_abs=params.threshold_abs,
        exclude_border=params.exclude_border,
        footprint=footprint,
    )
    qc["n_peaks"] = int(coords.shape[0])

    if coords.shape[0] == 0:
        logger.warning(
            "declump_result: no seed peaks (threshold_abs=%s); falling back to "
            "connected components",
            params.threshold_abs,
        )
        labels = measure.label(foreground)
        reconstruction = "connected_components"
    else:
        seed_mask = np.zeros(foreground.shape, dtype=bool)
        seed_mask[coords[:, 0], coords[:, 1]] = True
        seed_mask = morphology.dilation(seed_mask)
        markers = measure.label(seed_mask)
        labels = watershed_instances(
            foreground,
            markers,
            -distance,
            compactness=params.compactness,
            watershed_line=params.watershed_line,
        )
        reconstruction = "watershed"

    labels = cleanup_labels(labels, min_size=params.min_cell_size)
    logger.debug("declump_result: %d instance(s)", int(labels.max()))
    return SegmentationResult(
        labels=labels,
        foreground=foreground,
        distance=distance,
        qc={
            **qc,
            "reconstruction": reconstruction,
            "n_instances": int(labels.max()),
        },
    )


def declump(
    mask: np.ndarray,
    dist: np.ndarray | None = None,
    *,
    params: DeclumpParams | None = None,
) -> np.ndarray:
    """Return only the labels of :func:`declump_result` for compatibility."""
    return declump_result(mask, dist, params=params).labels


# ---------------------------------------------------------------------------
# AI segmenter protocol and registry
# ---------------------------------------------------------------------------


@runtime_checkable
class Segmenter(Protocol):
    """Protocol for backends producing a common :class:`SegmentationResult`.

    Probability-map models call :func:`prob_to_result`; Omnipose instead uses
    its flow-field reconstruction and exposes the same result type.
    """

    def predict(
        self, image: np.ndarray, params: BaseModel | None = None
    ) -> SegmentationResult:
        """Reconstruct instance labels and diagnostics from a 2D image."""
        ...


SEGMENTERS: dict[str, Union[Segmenter, Callable[..., np.ndarray]]] = {}
"""Registry of named AI segmentation backends; populated by ``momia3.models``."""


def register_segmenter(
    name: str, segmenter: Union[Segmenter, Callable[..., np.ndarray]]
) -> None:
    """Register an AI segmentation backend under ``name``.

    Raises
    ------
    KeyError
        If ``name`` is already registered.
    """
    if name in SEGMENTERS:
        raise KeyError(f"segmenter {name!r} already registered")
    SEGMENTERS[name] = segmenter
    logger.debug("registered segmenter %r", name)


def get_segmenter(name: str) -> Union[Segmenter, Callable[..., np.ndarray]]:
    """Look up a registered segmenter by name.

    Raises
    ------
    KeyError
        If ``name`` is not registered.
    """
    try:
        return SEGMENTERS[name]
    except KeyError:
        raise KeyError(
            f"segmenter {name!r} not registered; available: {sorted(SEGMENTERS)}"
        ) from None


# ---------------------------------------------------------------------------
# Patchify / unpatchify (ported from momia2 Patchifier, pure functions)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchGrid:
    """Immutable patch-stitching geometry.

    Attributes
    ----------
    image_shape : tuple of int
        Original ``(h, w)`` image shape.
    patch_size : int
        Square patch side (px).
    overlap : int
        Overlap between adjacent patches (px).
    stride : int
        Patch stride (``patch_size - overlap``).
    padded_shape : tuple of int
        Padded canvas shape covering the patch grid.
    coords : tuple of tuple of int
        Top-left ``(y, x)`` of every patch on the padded canvas.
    window : numpy.ndarray
        2D Hann weighting window, floored at 1e-3 so every covered pixel
        carries non-zero weight (deviation from momia2, whose Hann window
        is exactly 0 on the first/last row and column, zeroing border
        pixels in weighted mode).
    """

    image_shape: tuple[int, int]
    patch_size: int
    overlap: int
    stride: int
    padded_shape: tuple[int, int]
    coords: tuple[tuple[int, int], ...]
    window: np.ndarray = field(compare=False)


def _hann_window(size: int, floor: float = 1e-3) -> np.ndarray:
    """Floored 2D Hann window (see :class:`PatchGrid`)."""
    hann_1d = np.hanning(size).astype(np.float32)
    window = np.outer(hann_1d, hann_1d)
    return np.clip(window, np.float32(floor), np.float32(1.0))


def build_patch_grid(
    image_shape: tuple[int, int], patch_size: int, overlap: int
) -> PatchGrid:
    """Compute the deterministic patch grid for an image shape.

    Ports momia2 ``Patchifier._generate_patch_coords``: coordinates step by
    ``stride`` and the last coordinate is clamped to the far edge so the
    grid always covers the padded canvas.

    Parameters
    ----------
    image_shape : tuple of int
        ``(h, w)`` of the unpadded image.
    patch_size : int
        Square patch side (px).
    overlap : int
        Overlap between adjacent patches (px), ``0 <= overlap < patch_size``.

    Returns
    -------
    PatchGrid
        Grid geometry shared by :func:`patchify` and :func:`unpatchify`.
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    if h < 1 or w < 1:
        raise ValueError(f"image_shape must be positive, got {image_shape}")
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}")
    if not 0 <= overlap < patch_size:
        raise ValueError(f"overlap must be in [0, patch_size), got {overlap}")
    stride = patch_size - overlap
    padded_h, padded_w = max(h, patch_size), max(w, patch_size)

    def _axis_coords(length: int) -> list[int]:
        starts = list(range(0, length - patch_size + 1, stride))
        if not starts:
            starts = [0]
        if starts[-1] + patch_size < length:
            starts.append(length - patch_size)
        return sorted(set(starts))

    ys = _axis_coords(padded_h)
    xs = _axis_coords(padded_w)
    coords = tuple((y, x) for y in ys for x in xs)
    return PatchGrid(
        image_shape=(h, w),
        patch_size=patch_size,
        overlap=overlap,
        stride=stride,
        padded_shape=(padded_h, padded_w),
        coords=coords,
        window=_hann_window(patch_size),
    )


def patchify(
    image: np.ndarray, patch_size: int, overlap: int
) -> tuple[np.ndarray, PatchGrid]:
    """Split an image into overlapping patches.

    Parameters
    ----------
    image : numpy.ndarray
        Image of shape ``(h, w)`` or ``(h, w, c)``.
    patch_size : int
        Square patch side (px).
    overlap : int
        Overlap between adjacent patches (px).

    Returns
    -------
    patches : numpy.ndarray
        ``(n, patch_size, patch_size)`` or ``(n, patch_size, patch_size, c)``
        patches in row-major grid order (deterministic; momia2's random
        rotation augmentation is intentionally not ported).
    grid : PatchGrid
        Geometry needed by :func:`unpatchify`.
    """
    image = np.asarray(image)
    if image.ndim not in (2, 3):
        raise ValueError(f"patchify expects (h, w) or (h, w, c), got {image.shape}")
    grid = build_patch_grid(image.shape[:2], patch_size, overlap)
    pad_h = grid.padded_shape[0] - grid.image_shape[0]
    pad_w = grid.padded_shape[1] - grid.image_shape[1]
    pad_width: list[tuple[int, int]] = [(0, pad_h), (0, pad_w)]
    if image.ndim == 3:
        pad_width.append((0, 0))
    padded = np.pad(image, pad_width, mode="symmetric")
    size = grid.patch_size
    patches = np.stack(
        [padded[y : y + size, x : x + size] for y, x in grid.coords], axis=0
    )
    return patches, grid


def unpatchify(
    patches: np.ndarray, grid: PatchGrid, mode: str = "weighted"
) -> np.ndarray:
    """Stitch patches back into an image.

    Parameters
    ----------
    patches : numpy.ndarray
        ``(n, patch_size, patch_size[, c])`` patches in :func:`patchify`
        order.
    grid : PatchGrid
        Geometry returned by :func:`patchify` (or :func:`build_patch_grid`).
    mode : {"weighted", "mean", "max", "min"}
        Merge mode; ``"weighted"`` uses the grid's floored Hann window.

    Returns
    -------
    numpy.ndarray
        Stitched image cropped back to ``grid.image_shape``.
    """
    if mode not in ("weighted", "mean", "max", "min"):
        raise ValueError(f"mode must be weighted/mean/max/min, got {mode!r}")
    patches = np.asarray(patches)
    if patches.ndim not in (3, 4):
        raise ValueError(
            f"unpatchify expects (n, h, w) or (n, h, w, c), got {patches.shape}"
        )
    if patches.shape[0] != len(grid.coords):
        raise ValueError(
            f"got {patches.shape[0]} patches but grid has {len(grid.coords)} coords"
        )
    size = grid.patch_size
    if patches.shape[1] != size or patches.shape[2] != size:
        raise ValueError(
            f"patch shape {patches.shape[1:3]} does not match patch_size {size}"
        )
    has_channels = patches.ndim == 4
    ph, pw = grid.padded_shape
    canvas_shape = (ph, pw, patches.shape[3]) if has_channels else (ph, pw)
    canvas = np.zeros(canvas_shape, dtype=np.float32)
    weight_map = np.zeros(canvas_shape, dtype=np.float32)
    window = grid.window[:, :, None] if has_channels else grid.window

    for i, (y, x) in enumerate(grid.coords):
        region = np.s_[y : y + size, x : x + size]
        patch = patches[i].astype(np.float32, copy=False)
        if mode == "weighted":
            canvas[region] += patch * window
            weight_map[region] += window
        elif mode == "mean":
            canvas[region] += patch
            weight_map[region] += 1.0
        elif mode == "max":
            if i == 0:
                canvas.fill(-np.inf)
            canvas[region] = np.maximum(canvas[region], patch)
        else:  # min
            if i == 0:
                canvas.fill(np.inf)
            canvas[region] = np.minimum(canvas[region], patch)

    if mode in ("weighted", "mean"):
        weight_map = np.where(weight_map < 1e-6, 1.0, weight_map)
        canvas = canvas / weight_map

    h, w = grid.image_shape
    if has_channels:
        return canvas[:h, :w, :]
    return canvas[:h, :w]


# ---------------------------------------------------------------------------
# Binary mask & instance label morphology
# ---------------------------------------------------------------------------


class BinaryMorphParams(BaseModel):
    """Parameters of binary_morphology."""

    operation: Literal[
        "erosion",
        "dilation",
        "opening",
        "closing",
        "fill_holes",
        "remove_small_objects",
        "remove_small_holes",
        "clear_border",
        "convex_hull",
        "skeletonize",
        "thin",
    ] = Field("opening", description="Binary mask morphological operation")
    shape: Literal["disk", "square", "diamond"] = Field(
        "disk", description="Structuring element shape"
    )
    radius: int = Field(1, ge=1, le=25, description="Structuring element radius (px)")
    min_size: int = Field(
        30, ge=0, description="Pixel threshold for remove_small_objects / remove_small_holes"
    )
    buffer_size: int = Field(
        0, ge=0, description="Border margin (px) for clear_border"
    )
    max_num_iter: int = Field(
        0, ge=0, description="Iteration cap for thin (0 = run until convergence)"
    )
    backend: Literal["auto", "numpy", "torch", "cv2", "skimage"] = Field(
        "auto", description="Compute backend (auto uses Torch/cv2/fast Numba)"
    )


def binary_morphology(
    mask: np.ndarray, params: BinaryMorphParams | None = None
) -> np.ndarray:
    """Apply morphological operations to a 2D boolean foreground mask."""
    from .preprocess import _morphology_footprint, _resolve_ops

    params = params or BinaryMorphParams()
    work = np.asarray(mask) != 0
    if work.ndim != 2:
        raise ValueError(f"binary_morphology expects a 2D mask, got {work.shape}")

    op = params.operation
    if op in ("erosion", "dilation", "opening", "closing"):
        if params.backend == "cv2" or (params.backend == "auto" and has_cv2()):
            from ._fast_kernels import _get_cv2

            cv2 = _get_cv2()
            fp_u8 = np.asarray(_morphology_footprint(params.shape, int(params.radius)), dtype=np.uint8)
            cv_map = {
                "erosion": cv2.MORPH_ERODE,
                "dilation": cv2.MORPH_DILATE,
                "opening": cv2.MORPH_OPEN,
                "closing": cv2.MORPH_CLOSE,
            }
            return cv2.morphologyEx(work.astype(np.uint8), cv_map[op], fp_u8) > 0

        ops_be = "auto" if params.backend in ("auto", "skimage") else params.backend
        ops = _resolve_ops(ops_be)
        if ops.use_torch and params.backend != "skimage":
            fp = _morphology_footprint(params.shape, int(params.radius), decomposed=False)
            return ops.grey_morphology(work.astype(np.float32), op, fp) > 0.5
        fp = _morphology_footprint(
            params.shape, int(params.radius), decomposed=(params.backend != "skimage")
        )
        fn = {
            "erosion": morphology.erosion,
            "dilation": morphology.dilation,
            "opening": morphology.opening,
            "closing": morphology.closing,
        }[op]
        return np.asarray(fn(work, fp), dtype=bool)
    if op == "fill_holes":
        return np.asarray(ndimage.binary_fill_holes(work), dtype=bool)
    if op == "remove_small_objects":
        return np.asarray(_remove_small(work, int(params.min_size)), dtype=bool)
    if op == "remove_small_holes":
        thresh = int(params.min_size)
        if thresh <= 0:
            return work
        try:
            return np.asarray(morphology.remove_small_holes(work, max_size=thresh), dtype=bool)
        except TypeError:  # pragma: no cover - skimage < 0.26
            return np.asarray(morphology.remove_small_holes(work, area_threshold=thresh), dtype=bool)
    if op == "clear_border":
        return np.asarray(
            segmentation.clear_border(work, buffer_size=int(params.buffer_size)), dtype=bool
        )
    if op == "convex_hull":
        if params.backend == "skimage":
            return np.asarray(morphology.convex_hull_object(work), dtype=bool)
        return fast_convex_hull_object(work)
    if op == "skeletonize":
        return np.asarray(morphology.skeletonize(work), dtype=bool)
    iters = int(params.max_num_iter) if int(params.max_num_iter) > 0 else None
    return np.asarray(morphology.thin(work, max_num_iter=iters), dtype=bool)


class LabelMorphParams(BaseModel):
    """Parameters of label_morphology."""

    operation: Literal[
        "expand_labels",
        "erode_labels",
        "clear_border",
        "relabel_sequential",
        "find_boundaries",
        "join_segmentations",
    ] = Field("expand_labels", description="Instance label morphological operation")
    distance: int = Field(2, ge=1, le=50, description="Expansion/erosion distance (px)")
    buffer_size: int = Field(0, ge=0, description="Border margin (px) for clear_border")
    boundary_mode: Literal["inner", "outer", "thick"] = Field(
        "inner", description="Boundary mode for operation='find_boundaries'"
    )
    connectivity: Literal[1, 2] = Field(
        1, description="Neighborhood connectivity (1=4-connected, 2=8-connected)"
    )


def label_morphology(
    labels: np.ndarray,
    params: LabelMorphParams | None = None,
    *,
    labels_b: np.ndarray | None = None,
) -> np.ndarray:
    """Apply morphological operations to a 2D integer instance-label image."""
    params = params or LabelMorphParams()
    lbl = np.asarray(labels)
    if lbl.ndim != 2:
        raise ValueError(f"label_morphology expects a 2D labels image, got {lbl.shape}")
    if not np.issubdtype(lbl.dtype, np.integer):
        lbl = lbl.astype(np.int32)

    op = params.operation
    if op == "expand_labels":
        return np.asarray(segmentation.expand_labels(lbl, distance=int(params.distance)), dtype=lbl.dtype)
    if op == "erode_labels":
        if not np.any(lbl):
            return lbl.copy()
        boundaries = (lbl == 0) | fast_find_boundaries(lbl, mode="inner", connectivity=1)
        dist = ndimage.distance_transform_edt(~boundaries)
        return np.where(dist > float(params.distance), lbl, 0).astype(lbl.dtype, copy=False)
    if op == "clear_border":
        return np.asarray(
            segmentation.clear_border(lbl, buffer_size=int(params.buffer_size)), dtype=lbl.dtype
        )
    if op == "find_boundaries":
        bd = fast_find_boundaries(
            lbl, mode=params.boundary_mode, connectivity=int(params.connectivity)
        )
        return np.where(bd, lbl if params.boundary_mode == "inner" else 1, 0).astype(
            lbl.dtype, copy=False
        )
    if op == "join_segmentations":
        if labels_b is None:
            raise ValueError("label_morphology(operation='join_segmentations') requires labels_b")
        other = np.asarray(labels_b)
        if other.shape != lbl.shape:
            raise ValueError(f"labels_b shape {other.shape} != labels shape {lbl.shape}")
        joined = segmentation.join_segmentations(lbl, other)
        return np.asarray(joined, dtype=lbl.dtype)
    relabeled, _, _ = segmentation.relabel_sequential(lbl)
    return np.asarray(relabeled, dtype=lbl.dtype)


class LabelsToMaskParams(BaseModel):
    """Parameters of :func:`labels_to_mask`."""

    include_ids: list[int] | None = Field(
        None,
        description="Optional whitelist of instance label IDs to keep (None = all > 0)",
    )
    exclude_ids: list[int] | None = Field(
        None,
        description="Optional blacklist of instance label IDs to exclude",
    )
    boundaries_only: bool = Field(
        False,
        description="If True, return only the 1-px inner boundaries of foreground instances",
    )
    connectivity: Literal[1, 2] = Field(
        1, description="Boundary connectivity when boundaries_only=True"
    )


def labels_to_mask(
    labels: np.ndarray, params: LabelsToMaskParams | None = None
) -> np.ndarray:
    """Convert a 2D integer instance-label image into a 2D boolean foreground mask."""
    params = params or LabelsToMaskParams()
    lbl = np.asarray(labels)
    if lbl.ndim != 2:
        raise ValueError(f"labels_to_mask expects a 2D labels image, got {lbl.shape}")
    if params.include_ids is not None:
        keep_ids = np.asarray(params.include_ids, dtype=lbl.dtype)
        work = np.where(np.isin(lbl, keep_ids), lbl, 0)
    else:
        work = lbl
    if params.exclude_ids:
        drop_ids = np.asarray(params.exclude_ids, dtype=lbl.dtype)
        work = np.where(np.isin(work, drop_ids), 0, work)
    if params.boundaries_only:
        return fast_find_boundaries(work, mode="inner", connectivity=int(params.connectivity))
    return np.asarray(work > 0, dtype=bool)


class InvertMaskParams(BaseModel):
    """Parameters of invert_mask."""


def invert_mask(
    mask: np.ndarray, params: InvertMaskParams | None = None
) -> np.ndarray:
    """Invert a 2D boolean mask."""
    del params
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"invert_mask expects a 2D mask, got {arr.shape}")
    return ~(arr != 0)


class CombineMasksParams(BaseModel):
    """Parameters of combine_masks."""

    operation: Literal["or", "and", "xor", "subtract", "b_sub_a"] = Field(
        "or", description="Boolean combination of two masks"
    )
    min_size: int = Field(0, ge=0, description="Optional minimum object size cleanup (px)")


def combine_masks(
    mask_a: np.ndarray,
    mask_b: np.ndarray | None = None,
    params: CombineMasksParams | None = None,
) -> np.ndarray:
    """Combine two 2D boolean masks with a selectable set operation."""
    params = params or CombineMasksParams()
    a = np.asarray(mask_a) != 0
    if a.ndim != 2:
        raise ValueError(f"combine_masks expects 2D masks, got {a.shape}")
    if mask_b is None:
        out = a.copy()
    else:
        b = np.asarray(mask_b) != 0
        if b.shape != a.shape:
            raise ValueError(f"mask_b shape {b.shape} does not match mask_a {a.shape}")
        if params.operation == "or":
            out = a | b
        elif params.operation == "and":
            out = a & b
        elif params.operation == "xor":
            out = a ^ b
        elif params.operation == "subtract":
            out = a & ~b
        else:
            out = b & ~a
    if int(params.min_size) > 1:
        out = np.asarray(_remove_small(out, int(params.min_size)), dtype=bool)
    return out


class MaskToLabelsParams(BaseModel):
    """Parameters of ``mask_to_labels`` (connected-component labeling)."""

    connectivity: Literal[1, 2] = Field(
        2, description="Pixel connectivity (1 = 4-connected, 2 = 8-connected)"
    )
    min_size: int = Field(
        0, ge=0, description="Minimum connected component size in pixels (0 keeps all)"
    )
    max_size: int | None = Field(
        None, ge=1, description="Optional maximum connected component size in pixels"
    )
    fill_holes: bool = Field(
        False, description="Fill interior background holes inside foreground components"
    )
    hole_size: float = Field(
        0.0, ge=0.0, description="Fill holes smaller than hole_size % of instance area"
    )


def mask_to_labels(
    mask: np.ndarray, params: MaskToLabelsParams | None = None
) -> np.ndarray:
    """Label connected components of a 2D binary mask into sequential ``int32`` instance IDs."""
    params = params or MaskToLabelsParams()
    arr = np.asarray(mask) != 0
    if arr.ndim != 2:
        raise ValueError(f"mask_to_labels expects a 2D mask, got {arr.shape}")
    if params.fill_holes and float(params.hole_size) == 0.0:
        arr = ndimage.binary_fill_holes(arr)
    lbl = measure.label(arr, connectivity=int(params.connectivity))
    if int(params.min_size) > 0 or params.max_size is not None or float(params.hole_size) > 0.0:
        lbl = cleanup_labels(
            lbl,
            min_size=int(params.min_size),
            max_size=params.max_size,
            hole_size=float(params.hole_size),
        )
    return np.asarray(lbl, dtype=np.int32)


class ReconstructParams(BaseModel):
    """Parameters of CPU ``reconstruct_instances`` (post-inference step)."""

    mask_threshold: float = Field(
        0.0, description="Foreground threshold on distance/probability map"
    )
    prob_threshold: float = Field(
        0.5, ge=0.0, le=1.0, description="Cell interior threshold when reconstructing from prob"
    )
    dist_smooth_sigma: float = Field(
        0.8, ge=0.0, description="Gaussian smoothing sigma on distance surface before seed extraction"
    )
    peak_min_distance: int = Field(
        3, ge=1, description="Minimum distance between instance seeds (px)"
    )
    min_size: int = Field(15, ge=0, description="Minimum instance size (px)")
    max_size: int | None = Field(None, ge=1, description="Maximum instance size (px)")
    hole_size: float = Field(3.0, ge=0.0, description="Hole limit as % of instance area")


def reconstruct(
    dist: np.ndarray | None = None,
    prob: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    params: ReconstructParams | None = None,
) -> np.ndarray:
    """Reconstruct ``int32`` instance labels on CPU from saved inference fields or mask.

    Supports three lightweight inputs without re-running GPU inference:
    1. ``dist`` (2D Omnipose distance/EDT field): thresholds ``dist > mask_threshold``
       and runs seeded distance watershed (`declump`).
    2. ``prob`` (``(3, y, x)`` probability map): delegates to ``prob_to_labels``.
    3. ``mask`` (2D binary foreground): delegates to ``declump``.
    """
    params = params or ReconstructParams()
    if dist is not None:
        d = np.asarray(dist, dtype=np.float32)
        if d.ndim != 2:
            raise ValueError(f"dist must be 2D, got {d.shape}")
        fg = d > float(params.mask_threshold)
        if not np.any(fg):
            return np.zeros(d.shape, dtype=np.int32)
        lbl = declump(
            fg,
            dist=np.maximum(d, 0.0),
            params=DeclumpParams(
                dist_smooth_sigma=params.dist_smooth_sigma,
                peak_min_distance=params.peak_min_distance,
                min_size=params.min_size,
                max_size=params.max_size,
                hole_size=params.hole_size,
            ),
        )
        return np.asarray(lbl, dtype=np.int32)

    if prob is not None:
        p = np.asarray(prob, dtype=np.float32)
        lbl = prob_to_labels(
            p,
            ProbToLabelsParams(
                cell_threshold=params.prob_threshold,
                min_size=params.min_size,
                max_size=params.max_size,
                hole_size=params.hole_size,
            ),
        )
        return np.asarray(lbl, dtype=np.int32)

    if mask is not None:
        m = np.asarray(mask) != 0
        if not np.any(m):
            return np.zeros(m.shape, dtype=np.int32)
        lbl = declump(
            m,
            params=DeclumpParams(
                dist_smooth_sigma=params.dist_smooth_sigma,
                peak_min_distance=params.peak_min_distance,
                min_size=params.min_size,
                max_size=params.max_size,
                hole_size=params.hole_size,
            ),
        )
        return np.asarray(lbl, dtype=np.int32)

    raise ValueError("reconstruct_instances requires at least one of dist, prob, or mask")


# ---------------------------------------------------------------------------
# Unified AI Segmentation Family Node (Omnipose + Probability U-Net / DINO-Omni)
# ---------------------------------------------------------------------------


class AISegmentParams(BaseModel):
    """Unified parameters for :func:`ai_segment` (Omnipose & Probability U-Net/DINO-Omni)."""

    backend: Literal["omnipose", "probability"] = Field(
        "omnipose",
        description="AI segmentation engine: 'omnipose' (bact_phase/fluor) or 'probability' (U-Net / AttResUNet / DINO-Omni .pt checkpoint)",
    )
    model_name: str = Field(
        "bact_phase_omnitorch_0",
        description="Omnipose pretrained model name or alias (used when backend='omnipose')",
    )
    weights_path: str | None = Field(
        None,
        description="Explicit checkpoint path (required for backend='probability'; optional override for 'omnipose')",
    )
    auto_download: bool = Field(
        True,
        description="Automatically download missing Omnipose weights into ~/.cellpose/models",
    )
    device: str | None = Field(
        None, description="Torch device ('cuda', 'mps', 'cpu'); None auto-selects best available"
    )
    half: bool = Field(True, description="Use CUDA bf16 autocast when available")
    rescale: float = Field(1.0, gt=0.0, description="Omnipose input rescale factor")
    mask_threshold: float = Field(
        0.0, description="Foreground threshold (Omnipose distance cutoff; or prob threshold when > 0)"
    )
    prob_threshold: float = Field(
        0.5, ge=0.0, le=1.0, description="Cell probability cutoff when backend='probability'"
    )
    flow_threshold: float = Field(0.0, ge=0.0, description="Omnipose flow error QC threshold (0 disables)")
    min_size: int = Field(15, ge=0, description="Minimum instance size (px)")
    max_size: int | None = Field(None, ge=1, description="Maximum instance size (px)")
    hole_size: int = Field(3, ge=0, description="Fill interior holes up to this size (px)")


def ai_segment(
    image: np.ndarray, params: AISegmentParams | None = None
) -> np.ndarray:
    """Run unified AI instance segmentation (Omnipose or Probability U-Net/DINO-Omni).

    Torch and model backbones are imported lazily so ``momia3.ops.segment`` stays
    strictly torch-free until invoked.
    """
    params = params or AISegmentParams()
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"ai_segment expects a 2D image, got {arr.shape}")

    if params.backend == "probability":
        if not params.weights_path:
            raise ValueError(
                "ai_segment(backend='probability') requires weights_path pointing to a .pt checkpoint"
            )
        from ..models.probability.inference import ProbabilitySegmenter

        seg = ProbabilitySegmenter(
            checkpoint=params.weights_path,
            params=ProbToLabelsParams(
                cell_threshold=float(params.prob_threshold),
                min_size=int(params.min_size),
                max_size=params.max_size,
                hole_size=int(params.hole_size),
            ),
            device=params.device,
            bf16=bool(params.half),
        )
        return np.asarray(seg.predict_labels(arr), dtype=np.int32)

    from ..models.omnipose_lite.segmenter import OmniposeSegmenter

    omni_params = OmniposeParams(
        weights_path=params.weights_path,
        model_name=params.model_name,
        auto_download=params.auto_download,
        device=params.device,
        half=params.half,
        rescale=params.rescale,
        mask_threshold=params.mask_threshold,
        flow_threshold=params.flow_threshold,
        min_size=params.min_size,
        max_size=params.max_size,
        hole_size=params.hole_size,
    )
    res = OmniposeSegmenter(omni_params).predict(arr)
    return np.asarray(res.labels, dtype=np.int32)
