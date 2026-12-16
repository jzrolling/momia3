"""Downstream data analytics and standard static reporting for momia3 (Track B: GEMATRIA & Lineage)."""

from __future__ import annotations

from .plots import PLOT_REGISTRY, PlotSpec, list_plots, render_selected_plots
from .track_b import (
    EmbedParams,
    GematriaNmfParams,
    LengthLocalizationParams,
    LineageConservationParams,
    embed_pca_umap,
    gematria_nmf,
    length_binned_localization,
    lineage_conservation,
    wilson_ci,
)

__all__ = [
    "EmbedParams",
    "GematriaNmfParams",
    "LengthLocalizationParams",
    "LineageConservationParams",
    "PLOT_REGISTRY",
    "PlotSpec",
    "embed_pca_umap",
    "gematria_nmf",
    "length_binned_localization",
    "lineage_conservation",
    "list_plots",
    "render_selected_plots",
    "wilson_ci",
]
