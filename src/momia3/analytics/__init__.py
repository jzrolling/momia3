"""Downstream data analytics, plate mapping, screening statistics, and static reporting."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    # plate_map
    "FILENAME_PRESETS": ("momia3.analytics.plate_map", "FILENAME_PRESETS"),
    "FilenameRule": ("momia3.analytics.plate_map", "FilenameRule"),
    "PlateRangeRule": ("momia3.analytics.plate_map", "PlateRangeRule"),
    "build_plate_map_from_ranges": ("momia3.analytics.plate_map", "build_plate_map_from_ranges"),
    "compile_token_template": ("momia3.analytics.plate_map", "compile_token_template"),
    "load_plate_map": ("momia3.analytics.plate_map", "load_plate_map"),
    "map_fovs_to_plate": ("momia3.analytics.plate_map", "map_fovs_to_plate"),
    "melt_plate_matrix": ("momia3.analytics.plate_map", "melt_plate_matrix"),
    "normalize_well_id": ("momia3.analytics.plate_map", "normalize_well_id"),
    "parse_filename_metadata": ("momia3.analytics.plate_map", "parse_filename_metadata"),
    # plots
    "PLOT_REGISTRY": ("momia3.analytics.plots", "PLOT_REGISTRY"),
    "PlotSpec": ("momia3.analytics.plots", "PlotSpec"),
    "list_plots": ("momia3.analytics.plots", "list_plots"),
    "render_selected_plots": ("momia3.analytics.plots", "render_selected_plots"),
    # screening
    "AggregateGroupParams": ("momia3.analytics.screening", "AggregateGroupParams"),
    "BatchNormParams": ("momia3.analytics.screening", "BatchNormParams"),
    "DoseDTWParams": ("momia3.analytics.screening", "DoseDTWParams"),
    "EffectSizeParams": ("momia3.analytics.screening", "EffectSizeParams"),
    "OutlierBatchParams": ("momia3.analytics.screening", "OutlierBatchParams"),
    "aggregate_by_group": ("momia3.analytics.screening", "aggregate_by_group"),
    "dose_trajectory_dtw": ("momia3.analytics.screening", "dose_trajectory_dtw"),
    "normalize_batch": ("momia3.analytics.screening", "normalize_batch"),
    "rank_effect_sizes": ("momia3.analytics.screening", "rank_effect_sizes"),
    "remove_outliers_batch": ("momia3.analytics.screening", "remove_outliers_batch"),
    # track_b
    "EmbedParams": ("momia3.analytics.track_b", "EmbedParams"),
    "GematriaNmfParams": ("momia3.analytics.track_b", "GematriaNmfParams"),
    "LengthLocalizationParams": ("momia3.analytics.track_b", "LengthLocalizationParams"),
    "LineageConservationParams": ("momia3.analytics.track_b", "LineageConservationParams"),
    "embed_pca_umap": ("momia3.analytics.track_b", "embed_pca_umap"),
    "gematria_nmf": ("momia3.analytics.track_b", "gematria_nmf"),
    "length_binned_localization": ("momia3.analytics.track_b", "length_binned_localization"),
    "lineage_conservation": ("momia3.analytics.track_b", "lineage_conservation"),
    "wilson_ci": ("momia3.analytics.track_b", "wilson_ci"),
}

__all__ = sorted(_LAZY_ATTRS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
