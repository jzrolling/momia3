"""Tests for P3 #2 domain ops: PICASSO, global channel drift, Spot-vs-Donut, Hungarian FISH, and AI segment."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from momia3.ops.fish import (
    BarcodeDecodeParams,
    SpotDonutParams,
    decode_barcodes_hungarian,
    link_spots_hungarian,
    spot_vs_donut,
)
from momia3.ops.multichannel import (
    GlobalDriftParams,
    PicassoParams,
    apply_picasso_matrix,
    drift_corr_global,
    masked_mosaic_picasso,
)
from momia3.ops.segment import AISegmentParams, ai_segment
from momia3.pipeline.dag import build_dag_catalog
from momia3.pipeline.registry import get as get_op


def test_masked_mosaic_picasso_recovers_bleedthrough():
    rng = np.random.default_rng(123)
    h, w = 128, 128
    # Two statistically independent cellular fluorophores across a foreground mask
    mask = np.zeros((h, w), dtype=bool)
    mask[10:118, 10:118] = True
    ch0_true = np.zeros((h, w), dtype=np.float32)
    ch1_true = np.zeros((h, w), dtype=np.float32)
    ch0_true[mask] = rng.exponential(scale=0.5, size=int(mask.sum())).astype(np.float32)
    ch1_true[mask] = rng.exponential(scale=0.5, size=int(mask.sum())).astype(np.float32)

    # Inject 30% bleed-through from ch0 into ch1
    bleed = 0.30
    ch0_obs = ch0_true + rng.normal(0.02, 0.005, size=(h, w)).astype(np.float32)
    ch1_obs = ch1_true + bleed * ch0_true + rng.normal(0.02, 0.005, size=(h, w)).astype(np.float32)
    stack = np.stack([np.clip(ch0_obs, 0, None), np.clip(ch1_obs, 0, None)], axis=0)

    corr_before = abs(float(np.corrcoef(stack[0][mask], stack[1][mask])[0, 1]))
    for metric in ("mi", "correlation"):
        unmixed, mat = masked_mosaic_picasso(
            stack,
            mask=mask,
            params=PicassoParams(n_iter=8, metric=metric, bg_percentile=0.0),
        )
        assert mat.shape == (2, 2)
        assert np.isclose(mat[0, 0], 1.0) and np.isclose(mat[1, 1], 1.0)
        # mat[0, 1] should recover -0.30 bleed-through
        assert -0.40 < float(mat[0, 1]) < -0.20

        # Verify exact compatibility with Project.read_frame einsum convention
        replayed = apply_picasso_matrix(stack, mat)
        np.testing.assert_allclose(unmixed, replayed, atol=1e-5)

        corr_after = abs(float(np.corrcoef(unmixed[0][mask], unmixed[1][mask])[0, 1]))
        assert corr_after < corr_before * 0.35


def test_drift_corr_global_recovers_subpixel_shifts():
    rng = np.random.default_rng(7)
    base = np.zeros((128, 128), dtype=np.float32)
    for _ in range(25):
        y, x = rng.integers(15, 113, size=2)
        base[y - 2 : y + 3, x - 2 : x + 3] = rng.uniform(0.5, 1.0)
    ref = ndimage.gaussian_filter(base, sigma=1.5).astype(np.float32)

    # Known shifts of channels relative to ref:
    # ch1 is shifted by (-2.4, +1.7), so aligning ch1 back to ref needs (+2.4, -1.7)
    ch1 = ndimage.shift(ref, shift=(-2.4, 1.7), order=3, mode="nearest").astype(np.float32)
    ch2 = ndimage.shift(ref, shift=(1.3, -2.8), order=3, mode="nearest").astype(np.float32)

    for mode in ("global_ls", "star"):
        aligned, shifts = drift_corr_global(
            {"Phase": ref, "GFP": ch1, "RFP": ch2},
            params=GlobalDriftParams(reference_channel="Phase", mode=mode, upsample_factor=20),
        )
        assert shifts["Phase"] == (0.0, 0.0)
        assert abs(shifts["GFP"][0] - 2.4) < 0.15
        assert abs(shifts["GFP"][1] - (-1.7)) < 0.15
        assert abs(shifts["RFP"][0] - (-1.3)) < 0.15
        assert abs(shifts["RFP"][1] - 2.8) < 0.15
        # Aligned interior correlates >0.99 with reference
        sl = (slice(10, -10), slice(10, -10))
        assert float(np.corrcoef(ref[sl].ravel(), aligned["GFP"][sl].ravel())[0, 1]) > 0.99
        assert float(np.corrcoef(ref[sl].ravel(), aligned["RFP"][sl].ravel())[0, 1]) > 0.99


def test_spot_vs_donut_photometry_and_qc():
    rng = np.random.default_rng(9)
    img = rng.normal(100.0, 4.0, size=(80, 80)).astype(np.float32)
    # Two strong puncta at (25, 25) and (55, 55); one dim noise point at (25, 55)
    yy, xx = np.mgrid[:80, :80]
    img += 220.0 * np.exp(-((yy - 25.0) ** 2 + (xx - 25.0) ** 2) / (2 * 1.2**2))
    img += 180.0 * np.exp(-((yy - 55.0) ** 2 + (xx - 55.0) ** 2) / (2 * 1.2**2))

    labels = np.zeros((80, 80), dtype=np.int32)
    labels[18:32, 18:32] = 1
    labels[48:62, 48:62] = 2

    spots = np.array([[25.0, 25.0], [55.0, 55.0], [25.0, 55.0]], dtype=np.float64)
    tbl = spot_vs_donut(img, spots, labels=labels, params=SpotDonutParams(min_snr=5.0, min_ratio=1.5))
    assert tbl.num_rows == 3
    assert tbl["cell_label"].to_pylist() == [1, 2, 0]
    passed = tbl["passed_qc"].to_pylist()
    assert passed == [True, True, False]
    assert tbl["local_snr"].to_pylist()[0] > 10.0
    assert tbl["net_intensity"].to_pylist()[0] > 100.0


def test_hungarian_spot_linking_and_barcode_decoding():
    anchors = np.array([[10.0, 10.0], [30.0, 30.0], [50.0, 50.0]])
    r0_pts = anchors + np.array([[0.2, -0.1], [-0.3, 0.2], [0.1, 0.1]])
    r1_pts = np.array([[30.4, 29.8], [10.1, 10.3], [70.0, 70.0]])  # anchor 2 absent; outlier at (70,70)
    r2_pts = np.array([[50.2, 49.7], [10.0, 9.8]])  # anchor 1 absent

    intens, matched = link_spots_hungarian(
        anchors,
        [r0_pts, r1_pts, r2_pts],
        [
            np.array([10.0, 12.0, 11.0]),
            np.array([15.0, 14.0, 99.0]),
            np.array([13.0, 0.0]),
        ],
        max_distance_px=2.0,
    )
    assert matched[0].tolist() == [0, 1, 1]
    assert matched[1].tolist() == [1, 0, -1]
    assert matched[2].tolist() == [2, -1, 0]

    codebook = {
        "geneA": [1.0, 1.0, 0.0],
        "geneB": [1.0, 0.0, 1.0],
        "geneC": [0.0, 1.0, 1.0],
    }
    # Spot 0 -> [10, 14, 0] (geneA); Spot 1 -> [12, 15, 0] (geneA); Spot 2 -> [11, 0, 13] (geneB)
    decoded = decode_barcodes_hungarian(
        intens, codebook, params=BarcodeDecodeParams(max_cosine_distance=0.2, min_margin=0.1)
    )
    assert decoded["barcode_name"].to_pylist() == ["geneA", "geneA", "geneB"]
    assert all(decoded["passed_qc"].to_pylist())


def test_registrations_and_ai_segment_validation():
    # Registry check for all 5 new ops
    for name in (
        "calibrate.picasso",
        "calibrate.drift_corr_global",
        "characterize.spot_vs_donut",
        "characterize.decode_barcodes",
        "segment.ai_segment",
    ):
        spec = get_op(name)
        assert spec.name == name

    catalog = build_dag_catalog()
    assert "characterize.spot_vs_donut" in catalog
    assert catalog["characterize.spot_vs_donut"].tier == "core"
    assert "segment.ai_segment" in catalog
    assert catalog["segment.ai_segment"].tier == "core"

    # probability backend validates weights_path cleanly without requiring torch
    with pytest.raises(ValueError, match="requires weights_path"):
        ai_segment(np.zeros((32, 32), dtype=np.float32), AISegmentParams(backend="probability"))
