"""Unified bilingual & application-scenario operator search for GUI and Agent Copilot.

Shared by:
- :class:`momia3.gui.workflow_dag.OperatorSearchDialog` (instant GUI DAG node search)
- :func:`momia3.agent.tools._tool_search_ops` (Copilot / MCP ``search_ops``)

Supports English/Chinese terms, generic CV synonyms, and real microbiology
application scenarios (``FISH``, ``BCP``, ``GEMATRIA``, ``timelapse``, ``QC``,
``phase``, ``fluorescence``, ``inshade``, ``colony``, etc.).
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

__all__ = [
    "SCENARIO_TAGS",
    "DOMAIN_SYNONYMS",
    "expand_search_terms",
    "score_op_descriptor",
    "search_dag_catalog",
]

# Application-scenario keywords -> recommended momia3 operators (ordered by relevance)
SCENARIO_TAGS: dict[str, tuple[str, ...]] = {
    "fish": (
        "characterize.find_puncta",
        "characterize.spot_vs_donut",
        "characterize.decode_barcodes",
        "calibrate.picasso",
        "calibrate.drift_corr_global",
        "preprocess.deconvolve",
        "preprocess.background_correct",
    ),
    "smfish": (
        "characterize.find_puncta",
        "characterize.spot_vs_donut",
        "characterize.decode_barcodes",
        "preprocess.deconvolve",
    ),
    "bcp": (
        "segment.threshold_segment",
        "segment.ai_segment",
        "measure.labels_to_cells",
        "characterize.curvature_shape_space",
        "analytics.remove_outliers_batch",
        "analytics.aggregate_by_group",
        "analytics.normalize_batch",
        "analytics.dose_trajectory_dtw",
        "analytics.rank_effect_sizes",
        "analytics.embed_pca_umap",
        "analytics.render_plots",
    ),
    "screening": (
        "analytics.remove_outliers_batch",
        "analytics.aggregate_by_group",
        "analytics.normalize_batch",
        "analytics.dose_trajectory_dtw",
        "analytics.rank_effect_sizes",
        "analytics.embed_pca_umap",
        "analytics.render_plots",
    ),
    "moa": (
        "analytics.normalize_batch",
        "analytics.dose_trajectory_dtw",
        "analytics.rank_effect_sizes",
        "analytics.embed_pca_umap",
        "characterize.curvature_shape_space",
    ),
    "gematria": (
        "outline.extract_outlines",
        "midline.extract_midlines",
        "localization.rod_coordinates",
        "localization.rod_profile",
        "analytics.length_binned_localization",
        "analytics.gematria_nmf",
        "characterize.demographic_maps",
    ),
    "demograph": (
        "midline.extract_midlines",
        "characterize.midline_profile",
        "characterize.demographic_maps",
        "characterize.demographic_projection",
        "analytics.length_binned_localization",
    ),
    "ftsz": (
        "midline.extract_midlines",
        "characterize.midline_profile",
        "analytics.length_binned_localization",
        "characterize.demographic_maps",
        "localization.rod_profile",
    ),
    "septum": (
        "midline.extract_midlines",
        "analytics.length_binned_localization",
        "characterize.midline_profile",
        "characterize.demographic_maps",
    ),
    "timelapse": (
        "characterize.growth_stats",
        "characterize.assign_pole_age",
        "analytics.lineage_conservation",
        "calibrate.drift_corr_global",
    ),
    "lineage": (
        "characterize.growth_stats",
        "characterize.assign_pole_age",
        "analytics.lineage_conservation",
    ),
    "phase": (
        "preprocess.dual_bandpass",
        "preprocess.rolling_ball_background_fft",
        "segment.threshold_segment",
        "segment.declump",
        "segment.ai_segment",
        "outline.extract_outlines",
        "midline.extract_midlines",
    ),
    "fluorescence": (
        "calibrate.apply_basic",
        "calibrate.picasso",
        "calibrate.drift_corr_global",
        "preprocess.deconvolve",
        "measure.intensity_stats",
        "measure.colocalization",
        "characterize.find_puncta",
        "characterize.spot_vs_donut",
    ),
    "fluor": (
        "calibrate.apply_basic",
        "calibrate.picasso",
        "preprocess.deconvolve",
        "measure.intensity_stats",
        "measure.colocalization",
        "characterize.find_puncta",
        "characterize.spot_vs_donut",
    ),
    "coloc": (
        "measure.colocalization",
        "calibrate.picasso",
        "calibrate.drift_corr_global",
    ),
    "qc": (
        "segment.cellsift_filter",
        "measure.image_qc",
        "segment.mask_qc",
        "analytics.remove_outliers_batch",
    ),
    "colony": (
        "characterize.contact_metrics",
        "characterize.orientation_coherence",
        "analytics.lineage_conservation",
    ),
    "cording": (
        "characterize.orientation_coherence",
        "characterize.contact_metrics",
    ),
    # Chinese scenario aliases
    "筛选": (
        "analytics.remove_outliers_batch",
        "analytics.aggregate_by_group",
        "analytics.normalize_batch",
        "analytics.dose_trajectory_dtw",
        "analytics.rank_effect_sizes",
        "analytics.embed_pca_umap",
    ),
    "药敏": (
        "analytics.normalize_batch",
        "analytics.dose_trajectory_dtw",
        "analytics.rank_effect_sizes",
        "analytics.embed_pca_umap",
    ),
    "表型": (
        "measure.labels_to_cells",
        "characterize.curvature_shape_space",
        "analytics.embed_pca_umap",
        "analytics.rank_effect_sizes",
    ),
    "定位": (
        "localization.rod_coordinates",
        "localization.rod_profile",
        "analytics.length_binned_localization",
        "characterize.demographic_maps",
    ),
    "分裂环": (
        "midline.extract_midlines",
        "analytics.length_binned_localization",
        "characterize.midline_profile",
    ),
    "谱系": (
        "characterize.growth_stats",
        "characterize.assign_pole_age",
        "analytics.lineage_conservation",
    ),
    "生长": (
        "characterize.growth_stats",
        "characterize.assign_pole_age",
    ),
    "相差": (
        "preprocess.dual_bandpass",
        "segment.threshold_segment",
        "segment.declump",
        "segment.ai_segment",
    ),
    "荧光": (
        "calibrate.apply_basic",
        "calibrate.picasso",
        "preprocess.deconvolve",
        "measure.intensity_stats",
        "measure.colocalization",
        "characterize.find_puncta",
        "characterize.spot_vs_donut",
    ),
    "共定位": (
        "measure.colocalization",
        "calibrate.picasso",
        "calibrate.drift_corr_global",
    ),
    "菌落": (
        "characterize.contact_metrics",
        "characterize.orientation_coherence",
    ),
}

# Bilingual (English + Chinese) synonym map for generic CV / microscopy terms
DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "centerline": ("midline", "extract_midlines"),
    "skeleton": ("midline", "extract_midlines", "skeletonize"),
    "skeletonize": ("midline", "extract_midlines"),
    "axis": ("midline", "extract_midlines", "rod"),
    "length": ("midline", "extract_midlines", "length_binned"),
    "width": ("midline", "extract_midlines"),
    "pole": ("midline", "assign_pole_age"),
    "中轴": ("midline", "extract_midlines"),
    "中线": ("midline", "extract_midlines"),
    "骨架": ("midline", "extract_midlines", "skeletonize"),
    "长度": ("midline", "extract_midlines", "length_binned"),
    "宽度": ("midline", "extract_midlines"),
    "contour": ("outline", "extract_outlines", "curvature"),
    "boundary": ("outline", "find_boundaries", "extract_outlines"),
    "轮廓": ("outline", "extract_outlines"),
    "边界": ("outline", "find_boundaries"),
    "clump": ("declump", "watershed"),
    "touching": ("declump", "watershed"),
    "split": ("declump", "watershed"),
    "粘连": ("declump", "watershed"),
    "拆分": ("declump", "watershed"),
    "spot": ("puncta", "find_puncta", "spot_vs_donut"),
    "spots": ("puncta", "find_puncta", "spot_vs_donut"),
    "foci": ("puncta", "find_puncta", "spot_vs_donut"),
    "blob": ("find_puncta", "blob_log", "blob_dog"),
    "donut": ("spot_vs_donut",),
    "barcode": ("decode_barcodes",),
    "条码": ("decode_barcodes",),
    "photometry": ("spot_vs_donut", "intensity_stats"),
    "斑点": ("find_puncta", "spot_vs_donut"),
    "荧光点": ("find_puncta", "spot_vs_donut"),
    "测光": ("spot_vs_donut", "intensity_stats"),
    "inshade": ("curvature_shape_space", "curvature_shape_descriptors"),
    "shape": ("curvature_shape_space", "efd_shape_space", "outline"),
    "曲率": ("curvature_shape_space", "curvature_shape_descriptors", "curvature_propagation"),
    "形状": ("curvature_shape_space", "efd_shape_space"),
    "intrinsic": ("intrinsic_fields", "w4_repaired", "geometry"),
    "geodesic": ("mask_position_fields", "intrinsic_fields", "geoecc_sqrt2", "w4_repaired"),
    "eccentricity": ("mask_position_fields", "geoecc_sqrt2"),
    "geoecc": ("mask_position_fields", "geoecc_sqrt2"),
    "reldepth": ("mask_position_fields",),
    "fill": ("mask_position_fields",),
    "midarc": ("mask_position_fields", "canonical_coordinates"),
    "canonical": ("canonical_coordinates", "mask_position_fields"),
    "divergence": ("intrinsic_fields",),
    "w4": ("intrinsic_fields",),
    "w1": ("intrinsic_fields",),
    "内禀": ("intrinsic_fields", "geometry"),
    "内禀几何": ("intrinsic_fields", "mask_position_fields"),
    "几何场": ("intrinsic_fields", "mask_position_fields"),
    "测地": ("mask_position_fields", "intrinsic_fields", "geoecc_sqrt2"),
    "偏心率": ("mask_position_fields", "geoecc_sqrt2"),
    "相对深度": ("mask_position_fields",),
    "填充率": ("mask_position_fields",),
    "曲率传播": ("curvature_propagation", "intrinsic_fields"),
    "规范坐标": ("canonical_coordinates", "mask_position_fields"),
    "弧长中点": ("canonical_coordinates", "mask_position_fields"),
    "几何特征": ("extract_geometry_table", "intrinsic_fields", "mask_position_fields"),
    "deconv": ("deconvolve", "richardson_lucy", "deconwolf"),
    "deconvolution": ("deconvolve",),
    "psf": ("deconvolve",),
    "反卷积": ("deconvolve",),
    "去卷积": ("deconvolve",),
    "flatfield": ("apply_basic", "vignetting_correct", "background"),
    "平场": ("apply_basic", "vignetting_correct"),
    "去背景": ("background_correct", "rolling_ball_background_fft", "wavelet_background"),
    "背景": ("background_correct", "rolling_ball_background_fft"),
    "unmix": ("picasso",),
    "bleedthrough": ("picasso",),
    "crosstalk": ("picasso",),
    "解混": ("picasso",),
    "串色": ("picasso",),
    "drift": ("drift_corr_global", "drift_correct"),
    "align": ("drift_corr_global", "drift_correct"),
    "漂移": ("drift_corr_global", "drift_correct"),
    "配准": ("drift_corr_global", "drift_correct"),
    "binarize": ("threshold_segment",),
    "阈值": ("threshold_segment",),
    "二值化": ("threshold_segment",),
    "分割": ("threshold_segment", "ai_segment", "omnipose", "declump"),
    "去噪": ("denoise", "gaussian_blur", "median_filter"),
    "滤波": ("denoise", "gaussian_blur", "ridge_filter", "edge_filter"),
    "反色": ("invert_intensity", "invert_mask"),
    "连通域": ("mask_to_labels",),
    "掩膜": ("labels_to_mask", "mask_to_labels", "binary_morphology"),
    "质控": ("image_qc", "mask_qc", "cellsift_filter", "cellsift"),
    "清晰度": ("image_qc", "cellsift_filter", "cellsift"),
    "离焦": ("image_qc", "cellsift_filter", "cellsift"),
    "失焦": ("cellsift_filter", "cellsift", "image_qc"),
    "模糊": ("cellsift_filter", "cellsift", "image_qc"),
    "质量筛选": ("cellsift_filter", "cellsift"),
    "cellsift": ("cellsift_filter",),
    "focus": ("cellsift_filter", "image_qc"),
    "defocus": ("cellsift_filter", "image_qc"),
    "blur": ("cellsift_filter", "image_qc"),
    "quality": ("cellsift_filter", "image_qc", "mask_qc"),
    "qc": ("cellsift_filter", "mask_qc", "image_qc"),
    "模型": ("ai_segment", "omnipose_frame", "cellsift_filter"),
    "降维": ("embed_pca_umap",),
    "聚类": ("embed_pca_umap",),
    "批次": ("normalize_batch", "remove_outliers_batch"),
    "归一化": ("normalize_batch", "normalize"),
    "效应量": ("rank_effect_sizes",),
    "剂量": ("dose_trajectory_dtw",),
    "绘图": ("render_plots",),
    "出图": ("render_plots",),
}


def expand_search_terms(query: str) -> tuple[list[str], list[str], dict[str, float]]:
    """Expand a user query into ``(direct_tokens, synonym_tokens, scenario_op_boosts)``."""
    q = (query or "").strip().lower()
    if not q:
        return [], [], {}

    raw_tokens = [t for t in re.split(r"[\s,;/|+]+", q) if t]
    direct: list[str] = []
    expanded: list[str] = []
    scenario_boosts: dict[str, float] = {}

    def _add_scenario(key: str) -> None:
        ops = SCENARIO_TAGS.get(key)
        if not ops:
            return
        for rank, op_name in enumerate(ops):
            # Earlier ops in a scenario list get slightly higher relevance
            boost = max(3.5, 7.0 - 0.35 * rank)
            if boost > scenario_boosts.get(op_name, 0.0):
                scenario_boosts[op_name] = boost

    for tok in raw_tokens:
        direct.append(tok)
        if tok in SCENARIO_TAGS:
            _add_scenario(tok)
        if tok in DOMAIN_SYNONYMS:
            expanded.extend(DOMAIN_SYNONYMS[tok])
        # Match CJK substrings inside longer Chinese queries (e.g. "细菌BCP筛选分析" / "提取细胞中轴")
        for key in SCENARIO_TAGS:
            if key != tok and ((not key.isascii() and key in tok) or (key.isascii() and len(key) >= 3 and key in tok)):
                _add_scenario(key)
        for key, syns in DOMAIN_SYNONYMS.items():
            if not key.isascii() and key in tok and key != tok:
                expanded.extend(syns)

    direct = list(dict.fromkeys(direct))
    expanded = [t for t in dict.fromkeys(expanded) if t not in direct]
    return direct, expanded, scenario_boosts


def score_op_descriptor(
    desc: Any,
    direct_tokens: Sequence[str],
    syn_tokens: Sequence[str],
    scenario_boosts: Mapping[str, float],
) -> float:
    """Compute relevance score (>0 means match) for one ``DagOpDescriptor``."""
    if not direct_tokens and not syn_tokens and not scenario_boosts:
        return 1.5 if getattr(desc, "tier", "core") == "core" else 0.5

    op_low = str(getattr(desc, "op", "")).lower()
    short_low = str(getattr(desc, "short_name", "")).lower()
    group = str(getattr(desc, "group", ""))
    subgroup = str(getattr(desc, "subgroup", ""))
    origin = str(getattr(desc, "origin", ""))
    tier = str(getattr(desc, "tier", "core"))
    description = str(getattr(desc, "description", ""))
    hay = f"{op_low} {short_low} {group} {subgroup} {origin} {tier} {description}".lower()

    score = float(scenario_boosts.get(getattr(desc, "op", ""), 0.0))
    for tok in direct_tokens:
        if tok == op_low or tok == short_low:
            score += 8.0
        elif tok in op_low or tok in short_low:
            score += 5.0
        elif tok in hay:
            score += 3.0
    for syn in syn_tokens:
        if syn in op_low or syn in short_low:
            score += 4.5
        elif syn in hay:
            score += 2.0

    if score <= 0.0:
        return 0.0

    if tier == "core":
        score += 1.5
    if "momia3" in origin.lower():
        score += 0.5
    return score


def search_dag_catalog(
    catalog: Mapping[str, Any],
    query: str = "",
    *,
    category: str = "",
    tier: str = "all",
    include_unavailable: bool = False,
    limit: int | None = None,
) -> list[Any]:
    """Search and rank ``DagOpDescriptor`` items by scenario tags, synonyms, and keywords."""
    direct_tokens, syn_tokens, scenario_boosts = expand_search_terms(query)
    cat = (category or "").strip().lower()
    scored: list[tuple[float, int, str, Any]] = []

    for desc in catalog.values():
        if not include_unavailable and not getattr(desc, "available", True):
            continue
        if tier != "all" and getattr(desc, "tier", "core") != tier:
            continue
        if cat and str(getattr(desc, "category", "")).lower() != cat:
            continue
        s = score_op_descriptor(desc, direct_tokens, syn_tokens, scenario_boosts)
        if s <= 0.0:
            continue
        scored.append((s, 0 if getattr(desc, "tier", "core") == "core" else 1, str(desc.op), desc))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    results = [item[3] for item in scored]
    return results[:limit] if limit is not None else results
