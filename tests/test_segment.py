"""Tests for momia3.ops.segment (§4.2)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from momia3.ops import segment as seg
from tests.synth import generate_timelapse


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return inter / union if union else 1.0


def _clean_frame(seed: int = 3, shape: tuple[int, int] = (160, 160)) -> dict:
    return generate_timelapse(
        n_frames=2,
        shape=shape,
        n_initial=4,
        drift_px_per_frame=0.0,
        noise_sigma=0.005,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# threshold_segment
# ---------------------------------------------------------------------------


# Per-method parameters tuned for the synthetic phase-contrast frames
# (momia2 likewise used per-method config entries).
_METHOD_PARAMS: dict[str, dict] = {
    "isodata": {},
    "sauvola": {"sauvola_window": 25, "sauvola_k": 0.1},
    "local": {"block_size": 41, "local_offset": 0.02},
    "composite": {},
}


@pytest.mark.parametrize("method", ["isodata", "sauvola", "local", "composite"])
def test_threshold_segment_foreground_iou(method: str) -> None:
    data = _clean_frame()
    image = data["images"][0]
    gt = data["labels"][0] > 0
    mask = seg.threshold_segment(
        image, seg.ThresholdParams(method=method, **_METHOD_PARAMS[method])
    )
    assert mask.dtype == bool
    assert mask.shape == image.shape
    assert _iou(mask, gt) >= 0.85, method


def test_threshold_segment_composite_overlap_filter() -> None:
    """Components with low global-mask overlap are removed (momia2 port)."""
    data = _clean_frame(seed=11)
    image = data["images"][0]
    gt = data["labels"][0] > 0
    mask = seg.threshold_segment(
        image,
        seg.ThresholdParams(method="composite", overlap_threshold=0.5, dilation=True),
    )
    assert _iou(mask, gt) >= 0.85
    # No tiny specks survive the composite pipeline.
    n_small = int(
        (np.bincount(seg.measure.label(mask).ravel())[1:] < 10).sum()
    )
    assert n_small == 0


def test_threshold_segment_bright_foreground() -> None:
    rng = np.random.default_rng(5)
    image = rng.normal(0.2, 0.01, (96, 96)).astype(np.float32)
    image[30:60, 30:60] = 0.8
    mask = seg.threshold_segment(
        image, seg.ThresholdParams(method="isodata", dark_foreground=False)
    )
    assert mask[45, 45]
    assert not mask[5, 5]


@pytest.mark.parametrize("method", ["isodata", "sauvola", "local", "composite"])
def test_threshold_segment_min_size_applies_to_all_methods(method: str) -> None:
    image = np.ones((80, 80), dtype=np.float32)
    image[14:22, 10:60] = 0.1  # 8x50 = 400 px rod
    image[60:64, 60:64] = 0.1  # 16 px speck

    kwargs: dict = {}
    if method == "local":
        kwargs = {"block_size": 41, "local_offset": 0.05}
    elif method == "sauvola":
        kwargs = {"sauvola_window": 25, "sauvola_k": 0.1}

    m_small = seg.threshold_segment(
        image, seg.ThresholdParams(method=method, dark_foreground=True, min_size=10, **kwargs)
    )
    m_filtered = seg.threshold_segment(
        image, seg.ThresholdParams(method=method, dark_foreground=True, min_size=50, **kwargs)
    )
    assert m_small[61, 61]
    assert not m_filtered[61, 61]
    assert m_filtered[18, 35]
    assert int(m_filtered.sum()) < int(m_small.sum())


# ---------------------------------------------------------------------------
# prob_to_labels
# ---------------------------------------------------------------------------


def _synthetic_prob(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """3-class prob map (bg, edge, interior) from ground-truth labels."""
    rng = np.random.default_rng(seed)
    fg = labels > 0
    seeds = np.zeros_like(fg)
    for label_id in range(1, int(labels.max()) + 1):
        cell = labels == label_id
        seeds |= ndimage.binary_erosion(cell, iterations=2)
    boundary = ndimage.binary_dilation(fg, iterations=1) ^ ndimage.binary_erosion(
        fg, iterations=1
    )
    prob = np.zeros((3,) + labels.shape, dtype=np.float32)
    prob[0] = np.where(fg, 0.10, 0.90)  # background prob: low inside cells
    prob[1] = np.where(boundary, 0.85, 0.05)  # edge prob
    prob[2] = np.where(seeds, 0.90, 0.05)  # interior/seed prob
    prob += rng.normal(0.0, 0.02, prob.shape).astype(np.float32)
    return np.clip(prob, 0.0, 1.0)


def test_prob_to_labels_recovers_instances() -> None:
    # Seed 8: cells are pairwise non-overlapping (one touching pair), so the
    # eroded per-cell cores are single components and recovery is unambiguous.
    data = _clean_frame(seed=8)
    gt = data["labels"][0]
    prob = _synthetic_prob(gt)

    labels = seg.prob_to_labels(
        prob,
        seg.ProbToLabelsParams(
            fg_threshold=0.4,
            fg_erosion_radius=0,
            seed_thresholds=(0.5, 0.3),
            min_seed_size=5,
            seed_opening_radius=0,
            min_cell_size=20,
        ),
    )

    assert labels.dtype == np.uint32
    n_gt = int(gt.max())
    n_out = int(labels.max())
    assert n_out == n_gt
    # Greedy 1:1 matching by IoU.
    ious = []
    for label_id in range(1, n_gt + 1):
        cell = gt == label_id
        best = max(
            (_iou(cell, labels == out_id) for out_id in range(1, n_out + 1)),
            default=0.0,
        )
        ious.append(best)
    assert float(np.mean(ious)) >= 0.9
    assert min(ious) >= 0.8


def test_prob_to_labels_empty_when_no_seeds() -> None:
    prob = np.zeros((3, 32, 32), dtype=np.float32)
    prob[0] = 0.9  # all background
    labels = seg.prob_to_labels(prob)
    assert labels.max() == 0


def test_prob_to_result_matches_labels_and_exposes_qc() -> None:
    gt = _clean_frame(seed=8)["labels"][0]
    prob = _synthetic_prob(gt)
    params = seg.ProbToLabelsParams(
        fg_erosion_radius=0,
        min_seed_size=5,
        seed_opening_radius=0,
        min_cell_size=20,
    )
    result = seg.prob_to_result(prob, params)
    np.testing.assert_array_equal(result.labels, seg.prob_to_labels(prob, params))
    assert result.foreground.shape == gt.shape
    assert result.distance is None
    assert result.qc["backend"] == "probability"
    assert result.qc["n_instances"] == int(gt.max())
    assert result.qc["n_seeds"] >= result.qc["n_instances"]


def test_cleanup_labels_shared_by_reconstruction_backends() -> None:
    labels = np.zeros((24, 24), dtype=np.uint32)
    labels[2:7, 2:7] = 4
    labels[12:19, 12:19] = 9
    labels[15, 15] = 0

    cleaned = seg.cleanup_labels(labels, min_size=10, hole_size=5)
    assert cleaned.dtype == np.uint32
    assert int(cleaned.max()) == 2
    assert cleaned[15, 15] == 2
    assert np.array_equal(np.unique(cleaned), [0, 1, 2])

    filtered = seg.cleanup_labels(labels, min_size=0, max_size=30)
    assert int(filtered.max()) == 1
    assert int((filtered > 0).sum()) == 25


def test_cleanup_labels_hole_threshold_and_exterior() -> None:
    labels = np.zeros((12, 12), dtype=np.uint32)
    labels[1:11, 1:11] = 1
    labels[5:7, 5:7] = 0
    retained = seg.cleanup_labels(labels, hole_size=3)
    filled = seg.cleanup_labels(labels, hole_size=5)
    assert int((retained[5:7, 5:7] == 0).sum()) == 4
    assert np.all(filled[5:7, 5:7] == 1)
    assert int((filled > 0).sum()) == 100
    assert int(filled[0, 0]) == 0


# ---------------------------------------------------------------------------
# compute_dist
# ---------------------------------------------------------------------------


def test_compute_dist_normalized_per_instance() -> None:
    labels = np.zeros((40, 40), dtype=np.uint32)
    labels[5:15, 5:15] = 1
    labels[25:35, 25:38] = 2
    dist = seg.compute_dist(labels, max_value=7.0)
    assert dist.dtype == np.float32
    assert dist.max() == pytest.approx(7.0)
    assert dist[0, 0] == 0.0
    # Peak of each instance is its interior center; border pixels ~ small.
    assert dist[5, 10] < dist[10, 10]
    # Distance does not bleed across instances.
    assert dist[24, 31] == 0.0


# ---------------------------------------------------------------------------
# declump
# ---------------------------------------------------------------------------


def _capsule(shape: tuple[int, int], cy: float, cx: float, ang: float,
             length: float, half_width: float) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    wy, wx = np.cos(ang), np.sin(ang)
    along = (yy - cy) * wy + (xx - cx) * wx
    perp = -(yy - cy) * wx + (xx - cx) * wy
    return (np.abs(along) < length / 2) & (np.abs(perp) <= half_width)


def _crowded_field(seed: int, shape: int = 210, n_anchors: int = 9) -> np.ndarray:
    """Crowded-field ground truth: clusters of 1-4 touching rods.

    Junctions are tip-to-tip contacts with 0.5-1.5 px shaft overlap and a
    29-52 deg kink — the physical signature of post-division cells that
    distance-based declumping exploits (a neck). Plain connected-component
    labeling merges each cluster into one blob.
    """
    rng = np.random.default_rng(seed)
    gt = np.zeros((shape, shape), np.uint32)
    grid = int(np.ceil(np.sqrt(n_anchors)))
    step = shape / (grid + 0.4)
    lid = 0
    for i in range(n_anchors):
        gy, gx = divmod(i, grid)
        cy = step * (gy + 0.75) + rng.uniform(-7, 7)
        cx = step * (gx + 0.75) + rng.uniform(-7, 7)
        ang = rng.uniform(0, np.pi)
        n = int(rng.choice([1, 2, 2, 3, 3, 4]))
        prev_len = 0.0
        for k in range(n):
            length = rng.uniform(20, 27)
            hw = rng.uniform(3.2, 4.0)
            if k > 0:
                ang = ang + rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 0.9)
                dist = (prev_len + length) / 2 - rng.uniform(0.5, 1.5)
                cy = cy + np.cos(ang) * dist + rng.uniform(-0.8, 0.8)
                cx = cx + np.sin(ang) * dist + rng.uniform(-0.8, 0.8)
            lid += 1
            m = _capsule(gt.shape, cy, cx, ang, length, hw)
            if m.any():
                gt[m] = lid
            prev_len = length
    return gt


def _match_recall(gt: np.ndarray, out: np.ndarray, thresh: float = 0.5) -> float:
    """Greedy 1:1 IoU matching; fraction of GT cells matched at >= thresh."""
    n_gt, n_out = int(gt.max()), int(out.max())
    pairs = []
    for g in range(1, n_gt + 1):
        cell = gt == g
        for o in range(1, n_out + 1):
            v = _iou(cell, out == o)
            if v > 0:
                pairs.append((v, g, o))
    pairs.sort(reverse=True)
    used_g: set[int] = set()
    used_o: set[int] = set()
    matched = 0
    for v, g, o in pairs:
        if v < thresh:
            break
        if g not in used_g and o not in used_o:
            used_g.add(g)
            used_o.add(o)
            matched += 1
    return matched / n_gt


_DECLUMP_SEEDS = (3, 5, 7, 11, 13, 17, 19, 23)


def test_declump_crowded_field_recall() -> None:
    """Crowded-field contract: recall <0.6 with plain labeling -> >=0.9.

    Aggregate over an 8-seed suite of touching-cluster fields. Per-seed
    guard >=0.8; the regime boundary (collinear contacts without a neck,
    fat multi-way junctions) is documented in benchmarks/robustness_report.md.
    """
    params = seg.DeclumpParams(
        min_distance=5, threshold_abs=2.0, smooth_sigma=1.5,
        h_maxima=0.5, min_cell_size=20,
    )
    plain_recalls, declump_recalls = [], []
    for seed in _DECLUMP_SEEDS:
        gt = _crowded_field(seed)
        plain = seg.measure.label(gt > 0)
        out = seg.declump(gt > 0, params=params)
        assert out.dtype == np.uint32
        plain_recalls.append(_match_recall(gt, plain))
        declump_recalls.append(_match_recall(gt, out))
    assert float(np.mean(plain_recalls)) < 0.6
    assert float(np.mean(declump_recalls)) >= 0.9
    assert min(declump_recalls) >= 0.8


def test_declump_empty_mask() -> None:
    out = seg.declump(np.zeros((48, 48), dtype=bool))
    assert out.dtype == np.uint32
    assert out.shape == (48, 48)
    assert out.max() == 0


def test_declump_label_input_and_component_fallback() -> None:
    # Two well-separated capsules as a label image: declumping must not
    # merge, lose, or over-split them.
    labels_in = np.zeros((80, 80), dtype=np.uint32)
    labels_in[_capsule(labels_in.shape, 25, 25, 0.3, 24, 3.6)] = 7
    labels_in[_capsule(labels_in.shape, 55, 55, 1.2, 24, 3.6)] = 9

    out = seg.declump(labels_in)
    assert out.dtype == np.uint32
    assert int(out.max()) == 2
    for src in (7, 9):
        cell = labels_in == src
        best = max(_iou(cell, out == o) for o in (1, 2))
        assert best >= 0.9

    # Absurdly high seed threshold: no peaks survive, so the op falls back
    # to connected components instead of dropping cells.
    merged = np.zeros((60, 60), dtype=bool)
    merged[_capsule(merged.shape, 20, 20, 0.0, 20, 3.5)] = True
    merged[_capsule(merged.shape, 32, 20, 0.9, 20, 3.5)] = True
    fallback = seg.declump(merged, params=seg.DeclumpParams(threshold_abs=1e6))
    assert int(fallback.max()) == 1  # one connected blob, kept whole
    assert fallback[merged].min() == 1


def test_declump_accepts_precomputed_dist() -> None:
    gt = _crowded_field(11)
    # Provided distance maps are used as-is (thresholds in the map's own
    # units): a 0.9x scaled EDT must split the clusters just as well.
    dist = ndimage.distance_transform_edt(gt > 0) * 0.9
    out = seg.declump(gt > 0, dist, params=seg.DeclumpParams(
        min_distance=5, threshold_abs=1.8, smooth_sigma=1.5,
        h_maxima=0.45, min_cell_size=20,
    ))
    assert _match_recall(gt, out) >= 0.85
    with pytest.raises(ValueError, match="does not match"):
        seg.declump(gt > 0, dist[:-2, :-2])


def test_declump_result_preserves_distance_and_fallback_qc() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 12:28] = _capsule(mask.shape, 20, 20, 0.2, 24, 3.5)[10:30, 12:28]
    params = seg.DeclumpParams(threshold_abs=1e6, min_cell_size=5)
    result = seg.declump_result(mask, params=params)

    np.testing.assert_array_equal(result.labels, seg.declump(mask, params=params))
    assert result.distance is not None
    assert result.distance.shape == mask.shape
    assert result.qc["backend"] == "distance"
    assert result.qc["reconstruction"] == "connected_components"
    assert result.qc["n_peaks"] == 0
    assert result.qc["n_instances"] == 1


# ---------------------------------------------------------------------------
# patchify / unpatchify
# ---------------------------------------------------------------------------


def test_patchify_unpatchify_roundtrip() -> None:
    rng = np.random.default_rng(1)
    image = rng.random((100, 120)).astype(np.float32)

    patches, grid = seg.patchify(image, patch_size=32, overlap=8)
    assert patches.ndim == 3
    assert patches.shape[1:] == (32, 32)
    assert len(grid.coords) == patches.shape[0]

    out_weighted = seg.unpatchify(patches, grid, mode="weighted")
    np.testing.assert_allclose(out_weighted, image, atol=1e-5)
    out_mean = seg.unpatchify(patches, grid, mode="mean")
    np.testing.assert_allclose(out_mean, image, atol=1e-5)

    # Non-overlapping grid: exact identity in mean mode.
    patches0, grid0 = seg.patchify(image, patch_size=32, overlap=0)
    out0 = seg.unpatchify(patches0, grid0, mode="mean")
    np.testing.assert_array_equal(out0, image)


def test_patchify_multichannel_and_modes() -> None:
    rng = np.random.default_rng(2)
    image = rng.random((64, 80, 3)).astype(np.float32)
    patches, grid = seg.patchify(image, patch_size=24, overlap=8)
    assert patches.shape[-1] == 3
    out = seg.unpatchify(patches, grid, mode="weighted")
    assert out.shape == image.shape
    np.testing.assert_allclose(out, image, atol=1e-5)
    out_max = seg.unpatchify(patches, grid, mode="max")
    assert out_max.shape == image.shape
    np.testing.assert_allclose(out_max, image, atol=1e-6)


def test_patchify_rejects_bad_geometry() -> None:
    with pytest.raises(ValueError, match="overlap"):
        seg.patchify(np.zeros((32, 32)), patch_size=16, overlap=16)


def test_binary_and_label_morphology() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:25, 10:25] = True
    mask[15:18, 15:18] = False  # internal hole
    mask[2, 2] = True  # single small speck

    filled = seg.binary_morphology(mask, seg.BinaryMorphParams(operation="fill_holes"))
    assert filled[16, 16]

    cleaned = seg.binary_morphology(
        filled, seg.BinaryMorphParams(operation="remove_small_objects", min_size=10)
    )
    assert not cleaned[2, 2]
    assert cleaned[12, 12]

    for op in (
        "erosion",
        "dilation",
        "opening",
        "closing",
        "remove_small_holes",
        "clear_border",
        "convex_hull",
        "skeletonize",
        "thin",
    ):
        out = seg.binary_morphology(cleaned, seg.BinaryMorphParams(operation=op, radius=1, min_size=12))
        assert out.dtype == bool and out.shape == mask.shape

    inv = seg.invert_mask(cleaned)
    np.testing.assert_array_equal(inv, ~cleaned)

    labels = np.zeros((40, 40), dtype=np.int32)
    labels[10:20, 10:20] = 3
    labels[10:20, 20:30] = 7

    expanded = seg.label_morphology(labels, seg.LabelMorphParams(operation="expand_labels", distance=2))
    assert np.count_nonzero(expanded) > np.count_nonzero(labels)

    eroded = seg.label_morphology(labels, seg.LabelMorphParams(operation="erode_labels", distance=2))
    assert 0 < np.count_nonzero(eroded) < np.count_nonzero(labels)
    assert eroded[15, 19] == 0  # boundary between touching instances 3 and 7 is eroded

    relabeled = seg.label_morphology(labels, seg.LabelMorphParams(operation="relabel_sequential"))
    assert set(np.unique(relabeled).tolist()) == {0, 1, 2}


def test_combine_masks_modes_and_min_size() -> None:
    a = np.zeros((32, 32), dtype=bool)
    b = np.zeros((32, 32), dtype=bool)
    a[4:16, 4:16] = True
    b[10:22, 10:22] = True
    b[1:2, 1:2] = True  # tiny 1-px noise

    u = seg.combine_masks(a, b, seg.CombineMasksParams(operation="or", min_size=5))
    assert u.dtype == bool
    assert not u[1, 1]
    assert u[6, 6] and u[12, 12] and u[18, 18]

    inter = seg.combine_masks(a, b, seg.CombineMasksParams(operation="and"))
    assert inter[12, 12] and not inter[6, 6] and not inter[18, 18]

    sub = seg.combine_masks(a, b, seg.CombineMasksParams(operation="subtract"))
    assert sub[6, 6] and not sub[12, 12]

    b_sub = seg.combine_masks(a, b, seg.CombineMasksParams(operation="b_sub_a", min_size=5))
    assert b_sub[18, 18] and not b_sub[12, 12] and not b_sub[1, 1]

    xor = seg.combine_masks(a, b, seg.CombineMasksParams(operation="xor", min_size=5))
    assert xor[6, 6] and xor[18, 18] and not xor[12, 12]


