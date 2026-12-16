"""Standardized static plot registry & one-click batch exporter for momia3 Track B."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
import polars as pl

from .track_b import (
    EmbedParams,
    GematriaNmfParams,
    LengthLocalizationParams,
    LineageConservationParams,
    embed_pca_umap,
    gematria_nmf,
    length_binned_localization,
    lineage_conservation,
)

__all__ = ["PLOT_REGISTRY", "PlotSpec", "list_plots", "render_selected_plots"]


@dataclass(frozen=True)
class PlotSpec:
    """Declarative metadata for one selectable standard static figure."""

    plot_id: str
    title: str
    description: str
    default_checked: bool
    renderer: Callable[..., Path | None]


def _get_plt() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Static plot export requires matplotlib; install with `pip install matplotlib`."
        ) from exc
    return plt


def _render_demograph(
    out_path: Path,
    *,
    cells_df: pl.DataFrame | None = None,
    rod_tensors: np.ndarray | Mapping[str, Any] | None = None,
    dpi: int = 180,
    **_kwargs: Any,
) -> Path | None:
    if rod_tensors is None:
        return None
    t_arr = (
        np.asarray(rod_tensors["data"], dtype=np.float32)
        if isinstance(rod_tensors, Mapping)
        else np.asarray(rod_tensors, dtype=np.float32)
    )
    if t_arr.ndim != 3 or t_arr.shape[0] == 0:
        return None
    prof = np.nanmean(t_arr, axis=2)  # (N, L)
    # Sort by cell length if available
    if cells_df is not None and not cells_df.is_empty():
        lcol = next(
            (c for c in ("length_um", "major_axis_length", "area_um2", "area") if c in cells_df.columns),
            None,
        )
        if lcol is not None and cells_df.height >= prof.shape[0]:
            order = np.argsort(cells_df[lcol].cast(pl.Float64).to_numpy()[: prof.shape[0]])
            prof = prof[order]

    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=dpi)
    im = ax.imshow(prof, aspect="auto", cmap="inferno", interpolation="nearest", extent=[0.0, 1.0, prof.shape[0], 0])
    ax.set_xlabel("Normalized Cell Axis (s)")
    ax.set_ylabel("Cells (sorted by length)")
    ax.set_title("Demograph (Length-Sorted Longitudinal Profile)")
    fig.colorbar(im, ax=ax, label="Intensity")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _render_length_localization_ci(
    out_path: Path,
    *,
    cells_df: pl.DataFrame | None = None,
    rod_tensors: np.ndarray | Mapping[str, Any] | None = None,
    localization_df: pl.DataFrame | None = None,
    dpi: int = 180,
    **_kwargs: Any,
) -> Path | None:
    loc = localization_df
    if loc is None:
        if cells_df is None or cells_df.is_empty():
            return None
        loc = length_binned_localization(cells_df, rod_tensors, LengthLocalizationParams())
    if loc.is_empty():
        return None

    x = loc["length_center"].to_numpy()
    sf, s_lo, s_hi = (
        loc["septal_frac"].to_numpy(),
        loc["septal_ci_low"].to_numpy(),
        loc["septal_ci_high"].to_numpy(),
    )
    pf, p_lo, p_hi = (
        loc["polar_frac"].to_numpy(),
        loc["polar_ci_low"].to_numpy(),
        loc["polar_ci_high"].to_numpy(),
    )

    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=dpi)
    ax.plot(x, sf, "-o", color="#2563eb", label="Septal (midcell)")
    ax.fill_between(x, s_lo, s_hi, color="#2563eb", alpha=0.2)
    ax.plot(x, pf, "-s", color="#d97706", label="Polar")
    ax.fill_between(x, p_lo, p_hi, color="#d97706", alpha=0.2)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Cell Length Bin Center")
    ax.set_ylabel("Localized Fraction (Wilson 95% CI)")
    ax.set_title("Length-Binned Subcellular Localization")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _render_gematria_nmf(
    out_path: Path,
    *,
    rod_tensors: np.ndarray | Mapping[str, Any] | None = None,
    nmf_result: Mapping[str, Any] | None = None,
    dpi: int = 180,
    **_kwargs: Any,
) -> Path | None:
    res = nmf_result
    if res is None:
        if rod_tensors is None:
            return None
        res = gematria_nmf(rod_tensors, params=GematriaNmfParams())
    basis = np.asarray(res["basis_maps"], dtype=np.float32)  # (K, L, D)
    evr = res.get("explained_variance_ratio") or []
    k = basis.shape[0]
    if k == 0:
        return None

    plt = _get_plt()
    fig, axes = plt.subplots(1, k, figsize=(2.6 * k + 0.8, 3.0), dpi=dpi, squeeze=False)
    for ci in range(k):
        ax = axes[0, ci]
        ax.imshow(basis[ci].T, aspect="auto", cmap="viridis", origin="lower")
        pct = f" ({100.0 * evr[ci]:.1f}%)" if ci < len(evr) else ""
        ax.set_title(f"Mode {ci}{pct}", fontsize=10)
        ax.set_xlabel("s (length)")
        if ci == 0:
            ax.set_ylabel("d (width)")
    fig.suptitle("GEMATRIA NMF Spatial Allocation Modes", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _render_embedding_scatter(
    out_path: Path,
    *,
    cells_df: pl.DataFrame | None = None,
    dpi: int = 180,
    **_kwargs: Any,
) -> Path | None:
    if cells_df is None or cells_df.is_empty():
        return None
    df = cells_df
    if "umap_1" in df.columns and "umap_2" in df.columns:
        x_col, y_col, title = "umap_1", "umap_2", "UMAP Single-Cell Embedding"
    elif "pca_1" in df.columns and "pca_2" in df.columns:
        x_col, y_col, title = "pca_1", "pca_2", "PCA Single-Cell Embedding"
    else:
        df, _ = embed_pca_umap(df, EmbedParams(method="pca", n_components=2))
        if "pca_1" not in df.columns or "pca_2" not in df.columns:
            return None
        x_col, y_col, title = "pca_1", "pca_2", "PCA Single-Cell Embedding"

    color_col = next(
        (
            c
            for c in ("nmf_dominant_mode", "length_um", "area_um2", "area", "major_axis_length")
            if c in df.columns
        ),
        None,
    )
    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=dpi)
    x = df[x_col].to_numpy()
    y = df[y_col].to_numpy()
    if color_col is not None:
        c = df[color_col].cast(pl.Float64).to_numpy()
        sc = ax.scatter(x, y, c=c, s=16, alpha=0.8, cmap="plasma", edgecolors="none")
        fig.colorbar(sc, ax=ax, label=color_col)
    else:
        ax.scatter(x, y, s=16, alpha=0.8, color="#2563eb", edgecolors="none")
    ax.set_xlabel(x_col.upper())
    ax.set_ylabel(y_col.upper())
    ax.set_title(title)
    ax.grid(alpha=0.2, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _render_lineage_conservation(
    out_path: Path,
    *,
    cells_df: pl.DataFrame | None = None,
    edges_df: pl.DataFrame | None = None,
    lineage_result: Mapping[str, Any] | None = None,
    dpi: int = 180,
    **_kwargs: Any,
) -> Path | None:
    res = lineage_result
    if res is None:
        if cells_df is None or edges_df is None:
            return None
        res = lineage_conservation(cells_df, edges_df, LineageConservationParams())
    pairs = res.get("pairs_table")
    if pairs is None or pairs.is_empty():
        return None

    feat = next(
        (c[2:] for c in pairs.columns if c.startswith("a_") and f"b_{c[2:]}" in pairs.columns),
        None,
    )
    if feat is None:
        return None

    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=dpi)
    for ptype, color, marker in (("mother_daughter", "#2563eb", "o"), ("sister_sister", "#16a34a", "^")):
        sub = pairs.filter(pl.col("pair_type") == ptype)
        if sub.is_empty():
            continue
        ax.scatter(
            sub[f"a_{feat}"].to_numpy(),
            sub[f"b_{feat}"].to_numpy(),
            alpha=0.75,
            s=22,
            color=color,
            marker=marker,
            label=ptype.replace("_", " "),
        )
    ax.set_xlabel(f"Cell A ({feat})")
    ax.set_ylabel(f"Cell B ({feat})")
    ax.set_title(f"Lineage Conservation ({feat})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


PLOT_REGISTRY: dict[str, PlotSpec] = {
    "demograph": PlotSpec(
        plot_id="demograph",
        title="Demograph (Length-Sorted Heatmap)",
        description="Cells sorted by length along Y vs normalized intracellular axis s along X.",
        default_checked=True,
        renderer=_render_demograph,
    ),
    "length_localization_ci": PlotSpec(
        plot_id="length_localization_ci",
        title="Length-Binned Localization (Wilson 95% CI)",
        description="Septal and polar localization fractions across cell length bins with Wilson 95% CI.",
        default_checked=True,
        renderer=_render_length_localization_ci,
    ),
    "gematria_nmf": PlotSpec(
        plot_id="gematria_nmf",
        title="GEMATRIA NMF Spatial Modes",
        description="Non-negative spatial basis maps (K x L x D) and explained energy per mode.",
        default_checked=True,
        renderer=_render_gematria_nmf,
    ),
    "embedding_scatter": PlotSpec(
        plot_id="embedding_scatter",
        title="PCA / UMAP Single-Cell Embedding",
        description="2D PCA or UMAP scatter colored by length, area, or dominant NMF mode.",
        default_checked=True,
        renderer=_render_embedding_scatter,
    ),
    "lineage_conservation": PlotSpec(
        plot_id="lineage_conservation",
        title="Lineage Trait Conservation",
        description="Mother-daughter and sister-sister correlation scatter for cell traits.",
        default_checked=False,
        renderer=_render_lineage_conservation,
    ),
}


def list_plots() -> list[PlotSpec]:
    """Return registered standard static plots in display order."""
    return list(PLOT_REGISTRY.values())


def render_selected_plots(
    plots: Sequence[str],
    *,
    output_dir: str | Path,
    cells_df: pl.DataFrame | None = None,
    edges_df: pl.DataFrame | None = None,
    rod_tensors: np.ndarray | Mapping[str, Any] | None = None,
    nmf_result: Mapping[str, Any] | None = None,
    localization_df: pl.DataFrame | None = None,
    lineage_result: Mapping[str, Any] | None = None,
    fmt: Literal["png", "svg"] = "png",
    dpi: int = 180,
) -> dict[str, str]:
    """Batch-render all selected standard static plots into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "svg" if str(fmt).lower() == "svg" else "png"
    saved: dict[str, str] = {}
    for pid in plots:
        spec = PLOT_REGISTRY.get(str(pid))
        if spec is None:
            raise KeyError(f"Unknown plot_id {pid!r}; available: {sorted(PLOT_REGISTRY)}")
        target = out_dir / f"{pid}.{ext}"
        res_path = spec.renderer(
            target,
            cells_df=cells_df,
            edges_df=edges_df,
            rod_tensors=rod_tensors,
            nmf_result=nmf_result,
            localization_df=localization_df,
            lineage_result=lineage_result,
            dpi=int(dpi),
        )
        if res_path is not None:
            saved[pid] = str(res_path)
    return saved
