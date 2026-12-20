"""Tests for accelerated kernels, consolidated family ops, deconvolve, labels_to_mask, and UI tiers."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy import ndimage
from skimage import filters, measure, morphology, restoration, segmentation

from momia3.ops._fast_kernels import (
    fast_bilateral_2d,
    fast_blur_effect,
    fast_convex_hull_object,
    fast_find_boundaries,
    fast_hysteresis_threshold,
    fast_ridge_2d,
    fast_shannon_entropy,
    fast_threshold_li,
    fast_tv_chambolle_2d,
)
from momia3.ops.characterize import PunctaParams, find_puncta
from momia3.ops.measure import ImageQCParams, image_qc
from momia3.ops.preprocess import (
    ContrastEnhanceParams,
    DeconvolveParams,
    DenoiseParams,
    EdgeFilterParams,
    GrayMorphParams,
    RidgeFilterParams,
    contrast_enhance,
    deconvolve,
    denoise,
    edge_filter,
    morph_filter,
    ridge_filter,
)
from momia3.ops.segment import (
    BinaryMorphParams,
    LabelMorphParams,
    LabelsToMaskParams,
    ThresholdParams,
    binary_morphology,
    label_morphology,
    labels_to_mask,
    threshold_segment,
)
from momia3.pipeline.dag import build_dag_catalog


def _make_synthetic_cells(h: int = 160, w: int = 160, seed: int = 7):
    rng = np.random.default_rng(seed)
    labels = np.zeros((h, w), dtype=np.int32)
    clean = np.zeros((h, w), dtype=np.float32)
    centers = [(35, 40), (35, 110), (95, 50), (115, 115), (70, 85)]
    for idx, (cy, cx) in enumerate(centers, start=1):
        yy, xx = np.ogrid[:h, :w]
        m = ((yy - cy) / 8.0) ** 2 + ((xx - cx) / 16.0) ** 2 <= 1.0
        labels[m] = idx
        clean[m] = 0.8
    blurred = ndimage.gaussian_filter(clean, sigma=1.4)
    noisy = np.clip(blurred + rng.normal(0.1, 0.04, size=(h, w)).astype(np.float32), 0.0, 1.0)
    return noisy.astype(np.float32), labels > 0, labels


def test_exact_equivalence_convex_hull_and_boundaries_and_hysteresis():
    img, mask, labels = _make_synthetic_cells()

    # Make one concave C-shaped object to truly test convex hull
    mask_c = mask.copy()
    mask_c[32:38, 40:55] = False
    np.testing.assert_array_equal(
        fast_convex_hull_object(mask_c),
        morphology.convex_hull_object(mask_c),
    )

    # Exact 4-connected & 8-connected inner boundary equivalence
    for conn in (1, 2):
        np.testing.assert_array_equal(
            fast_find_boundaries(labels, mode="inner", connectivity=conn),
            segmentation.find_boundaries(labels, mode="inner", connectivity=conn),
        )

    # Exact hysteresis threshold equivalence (connectivity=2 matches skimage 2D default)
    np.testing.assert_array_equal(
        fast_hysteresis_threshold(img, 0.25, 0.55, connectivity=2),
        filters.apply_hysteresis_threshold(img, 0.25, 0.55),
    )


def test_fast_denoise_ridge_li_blur_entropy_accuracy():
    img, _, _ = _make_synthetic_cells()

    # TV Chambolle correlates tightly with skimage
    tv_fast = fast_tv_chambolle_2d(img, weight=0.1, n_iter=40, backend="numba")
    tv_sk = restoration.denoise_tv_chambolle(img, weight=0.1, max_num_iter=40)
    corr_tv = float(np.corrcoef(tv_fast.ravel(), tv_sk.ravel())[0, 1])
    assert corr_tv > 0.99

    # Bilateral correlates tightly with skimage
    bi_fast = fast_bilateral_2d(img, sigma_color=0.1, sigma_spatial=2.0, backend="numba")
    bi_sk = restoration.denoise_bilateral(img, win_size=11, sigma_color=0.1, sigma_spatial=2.0)
    corr_bi = float(np.corrcoef(bi_fast.ravel(), bi_sk.ravel())[0, 1])
    assert corr_bi > 0.99

    # Frangi / Sato / Meijering / Hessian all run cleanly via Numba
    for method in ("frangi", "sato", "meijering", "hessian"):
        out = fast_ridge_2d(img, method=method, sigmas=(1.0, 2.0), black_ridges=False)
        assert out.shape == img.shape
        assert np.isfinite(out).all()
    fr_fast = fast_ridge_2d(img, method="frangi", sigmas=(1.0, 2.0), black_ridges=False)
    fr_sk = filters.frangi(img, sigmas=(1.0, 2.0), black_ridges=False)
    assert float(np.corrcoef(fr_fast.ravel(), fr_sk.ravel())[0, 1]) > 0.98

    # Histogram Li threshold close to skimage
    t_fast = fast_threshold_li(img)
    t_sk = float(filters.threshold_li(img))
    assert abs(t_fast - t_sk) < 0.03

    # Blur effect is in [0, 1] and strictly increases with optical defocus
    blur_sharp = fast_blur_effect(img, h_size=11)
    blur_med = fast_blur_effect(ndimage.gaussian_filter(img, 1.5), h_size=11)
    blur_heavy = fast_blur_effect(ndimage.gaussian_filter(img, 3.5), h_size=11)
    assert 0.0 < blur_sharp < blur_med < blur_heavy <= 1.0

    # Quantized entropy is finite and positive
    ent = fast_shannon_entropy(img, nbins=256)
    assert 0.5 < ent <= 8.0


def test_preprocess_consolidated_ops_and_deconvolve():
    img, _, _ = _make_synthetic_cells()

    out_tv = denoise(img, DenoiseParams(method="tv", weight=0.1, n_iter=20))
    assert out_tv.shape == img.shape and out_tv.dtype == np.float32

    out_bi = denoise(img, DenoiseParams(method="bilateral", sigma=1.5))
    assert out_bi.shape == img.shape

    out_canny = edge_filter(img, EdgeFilterParams(method="canny", sigma=1.2))
    assert out_canny.shape == img.shape and out_canny.max() > 0

    out_ridge = ridge_filter(img, RidgeFilterParams(method="frangi", black_ridges=False))
    assert out_ridge.shape == img.shape

    out_clahe = contrast_enhance(img, ContrastEnhanceParams(method="clahe"))
    assert out_clahe.shape == img.shape

    out_morph = morph_filter(img, GrayMorphParams(operation="opening", shape="disk", radius=4))
    assert out_morph.shape == img.shape

    # Deconvolution: RL sharpens a blurred impulse
    impulse = np.zeros((64, 64), dtype=np.float32)
    impulse[32, 32] = 1.0
    blurred = ndimage.gaussian_filter(impulse, sigma=2.0).astype(np.float32)
    deconv = deconvolve(
        blurred,
        DeconvolveParams(method="richardson_lucy", num_iter=20, psf_type="gaussian", psf_sigma=2.0),
    )
    assert float(deconv[32, 32]) > float(blurred[32, 32]) * 1.5

    # Airy PSF mode works
    deconv_airy = deconvolve(
        blurred,
        DeconvolveParams(method="richardson_lucy", num_iter=5, psf_type="airy"),
    )
    assert deconv_airy.shape == blurred.shape

    # Deconwolf graceful fallback when dw CLI is absent
    deconv_dw_fb = deconvolve(
        blurred,
        DeconvolveParams(method="deconwolf", num_iter=5, fallback_to_rl=True),
    )
    assert deconv_dw_fb.shape == blurred.shape


def test_segment_thresholds_labels_to_mask_and_label_morphology():
    img, mask, labels = _make_synthetic_cells()
    dark_img = 1.0 - img

    all_methods = (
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
    )
    for m in all_methods:
        res = threshold_segment(dark_img, ThresholdParams(method=m, dark_foreground=True, min_size=5))
        assert res.shape == dark_img.shape and res.dtype == bool

    # binary_morphology convex_hull uses fast path
    ch = binary_morphology(mask, BinaryMorphParams(operation="convex_hull"))
    assert ch.dtype == bool and int(ch.sum()) >= int(mask.sum())

    # labels_to_mask full, include, exclude, boundaries_only
    m_all = labels_to_mask(labels)
    np.testing.assert_array_equal(m_all, labels > 0)
    m_inc = labels_to_mask(labels, LabelsToMaskParams(include_ids=[1, 3]))
    np.testing.assert_array_equal(m_inc, (labels == 1) | (labels == 3))
    m_exc = labels_to_mask(labels, LabelsToMaskParams(exclude_ids=[2]))
    np.testing.assert_array_equal(m_exc, (labels > 0) & (labels != 2))
    m_bd = labels_to_mask(labels, LabelsToMaskParams(boundaries_only=True))
    assert m_bd.dtype == bool and 0 < int(m_bd.sum()) < int(m_all.sum())

    # label_morphology find_boundaries & join_segmentations
    bd_lbl = label_morphology(labels, LabelMorphParams(operation="find_boundaries"))
    assert bd_lbl.dtype == labels.dtype and np.array_equal(bd_lbl > 0, m_bd)
    joined = label_morphology(
        labels, LabelMorphParams(operation="join_segmentations"), labels_b=labels
    )
    assert joined.shape == labels.shape and int(joined.max()) >= int(labels.max())


def test_find_puncta_blob_modes_and_image_qc():
    spot_img = np.zeros((96, 96), dtype=np.float32)
    spot_img[30, 30] = 1.0
    spot_img[65, 60] = 1.0
    spot_img = ndimage.gaussian_filter(spot_img, sigma=1.8).astype(np.float32)

    for method in ("log", "blob_log", "blob_dog"):
        pts = find_puncta(
            spot_img,
            params=PunctaParams(method=method, min_sigma=1.0, max_sigma=3.0, num_sigma=4, min_distance=5),
        )
        assert pts.ndim == 2 and pts.shape[1] == 2
        assert len(pts) >= 2

    qc = image_qc(spot_img, ImageQCParams())
    assert set(qc.keys()) == {
        "blur_effect",
        "shannon_entropy",
        "is_low_contrast",
        "dynamic_range",
        "snr_est",
    }
    assert 0.0 <= qc["blur_effect"] <= 1.0


def test_dag_catalog_tiers_and_qt_free_core():
    catalog = build_dag_catalog()
    assert "preprocess.deconvolve" in catalog
    assert "segment.labels_to_mask" in catalog
    assert "measure.image_qc" in catalog

    assert catalog["preprocess.deconvolve"].tier == "core"
    assert catalog["segment.labels_to_mask"].tier == "core"
    assert catalog["measure.image_qc"].tier == "advanced"

    core_ops = [d for d in catalog.values() if d.tier == "core"]
    adv_ops = [d for d in catalog.values() if d.tier == "advanced"]
    # Progressive disclosure keeps default core palette lean compared to full catalog
    assert 25 <= len(core_ops) <= 55
    assert len(adv_ops) >= 25

    # Strict Qt-free core invariant
    code = (
        "import sys; "
        "import momia3.ops._fast_kernels, momia3.ops.preprocess, momia3.ops.segment, "
        "momia3.ops.measure, momia3.pipeline.dag; "
        "bad = [m for m in sys.modules if any(k in m for k in ('qtpy', 'PyQt', 'PySide', 'napari'))]; "
        "assert not bad, f'Qt imported in core: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
