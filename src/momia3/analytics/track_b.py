"""Track B downstream analytics: length-binned localization (Wilson CI), GEMATRIA NMF,
lineage conservation, and PCA/UMAP embeddings.

All core math runs on pure Polars + NumPy/SciPy (Qt-free, zero heavy ML deps);
UMAP is lazily imported only when explicitly requested.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import polars as pl
from pydantic import BaseModel, Field

__all__ = [
    "EmbedParams",
    "GematriaNmfParams",
    "LengthLocalizationParams",
    "LineageConservationParams",
    "embed_pca_umap",
    "gematria_nmf",
    "length_binned_localization",
    "lineage_conservation",
    "wilson_ci",
]

_EPS = 1e-12
_ID_SKIP_COLS = frozenset({
    "cell_key",
    "fov_id",
    "frame",
    "label",
    "track_id",
    "parent_track",
    "parent_key",
    "birth_frame",
    "division_frame",
    "clonal_root_id",
    "spatial_colony_id",
    "generation",
})


def _to_pl(table: Any) -> pl.DataFrame:
    if isinstance(table, pl.DataFrame):
        return table
    if isinstance(table, pl.LazyFrame):
        return table.collect()
    return pl.from_arrow(table)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return ``(proportion, ci_low, ci_high)`` using the Wilson 95% score interval."""
    n_i = int(n)
    k_i = int(k)
    if n_i <= 0:
        return 0.0, 0.0, 0.0
    p = float(np.clip(k_i / n_i, 0.0, 1.0))
    z2 = float(z) ** 2
    denom = 1.0 + z2 / n_i
    center = (p + z2 / (2.0 * n_i)) / denom
    half = (float(z) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_i)) / n_i)) / denom
    ci_low = min(p, max(0.0, center - half))
    ci_high = max(p, min(1.0, center + half))
    return p, ci_low, ci_high


class LengthLocalizationParams(BaseModel):
    """Parameters for ``analytics.length_binned_localization``."""

    length_col: str = Field("length_um", description="Column used for cell-length binning")
    n_bins: int = Field(8, ge=2, le=50, description="Number of length bins")
    binning: Literal["quantile", "uniform"] = Field(
        "quantile", description="Quantile (equal-count) or uniform-width length bins"
    )
    septal_half_width: float = Field(
        0.15, gt=0.0, lt=0.4, description="Midcell half-window around s=0.5 for septal detection"
    )
    polar_width: float = Field(
        0.20, gt=0.0, lt=0.4, description="Polar window [0, w] and [1-w, 1] for polar detection"
    )
    peak_ratio_threshold: float = Field(
        1.5, gt=1.0, description="Peak-to-median intensity ratio classifying localized vs diffuse"
    )


def length_binned_localization(
    cells_df: Any,
    rod_tensors: np.ndarray | Mapping[str, Any] | None = None,
    params: LengthLocalizationParams | None = None,
) -> pl.DataFrame:
    """Compute length-binned septal/polar/diffuse localization fractions with Wilson 95% CI.

    Accepts either:
    - ``rod_tensors`` as ``(N, L, D)`` array or ``{"data": ..., "cell_keys": ...}`` dict; or
    - scalar columns on ``cells_df`` (``has_septum`` / ``is_polar``) when tensors are omitted.
    """
    params = params or LengthLocalizationParams()
    df = _to_pl(cells_df)
    if df.is_empty():
        return pl.DataFrame(
            schema={
                "bin_index": pl.Int32,
                "length_min": pl.Float64,
                "length_max": pl.Float64,
                "length_center": pl.Float64,
                "n_cells": pl.Int32,
                "septal_frac": pl.Float64,
                "septal_ci_low": pl.Float64,
                "septal_ci_high": pl.Float64,
                "polar_frac": pl.Float64,
                "polar_ci_low": pl.Float64,
                "polar_ci_high": pl.Float64,
                "diffuse_frac": pl.Float64,
            }
        )

    lcol = params.length_col
    if lcol not in df.columns:
        for fallback in ("length_um", "major_axis_length", "area_um2", "area"):
            if fallback in df.columns:
                lcol = fallback
                break
        else:
            raise ValueError(f"length column {params.length_col!r} not found in cells table")

    # Classify each cell as septal / polar / diffuse
    n_rows = df.height
    is_septal = np.zeros(n_rows, dtype=bool)
    is_polar = np.zeros(n_rows, dtype=bool)

    if rod_tensors is not None:
        if isinstance(rod_tensors, Mapping):
            t_arr = np.asarray(rod_tensors["data"], dtype=np.float32)
            t_keys = rod_tensors.get("cell_keys")
        else:
            t_arr = np.asarray(rod_tensors, dtype=np.float32)
            t_keys = None

        if t_arr.ndim == 3 and t_arr.shape[0] > 0:
            # Map tensor rows to df rows by cell_key if available, else positional
            prof_1d = np.nanmean(t_arr, axis=2)  # (N_t, L)
            n_l = prof_1d.shape[1]
            s_grid = np.linspace(0.0, 1.0, n_l)
            mid_mask = np.abs(s_grid - 0.5) <= float(params.septal_half_width)
            pol_mask = (s_grid <= float(params.polar_width)) | (
                s_grid >= 1.0 - float(params.polar_width)
            )

            med = np.maximum(np.nanmedian(prof_1d, axis=1), _EPS)
            mid_peak = np.nanmax(prof_1d[:, mid_mask], axis=1) / med
            pol_peak = np.nanmax(prof_1d[:, pol_mask], axis=1) / med
            thr = float(params.peak_ratio_threshold)
            t_septal = (mid_peak >= thr) & (mid_peak >= pol_peak)
            t_polar = (pol_peak >= thr) & (~t_septal)

            if t_keys is not None and "cell_key" in df.columns:
                key_to_idx = {int(k): i for i, k in enumerate(np.asarray(t_keys).tolist())}
                for row_i, ck in enumerate(df["cell_key"].to_list()):
                    ti = key_to_idx.get(int(ck))
                    if ti is not None:
                        is_septal[row_i] = bool(t_septal[ti])
                        is_polar[row_i] = bool(t_polar[ti])
            else:
                m = min(n_rows, prof_1d.shape[0])
                is_septal[:m] = t_septal[:m]
                is_polar[:m] = t_polar[:m]
    else:
        if "has_septum" in df.columns:
            is_septal = df["has_septum"].fill_null(False).to_numpy().astype(bool)
        if "is_polar" in df.columns:
            is_polar = df["is_polar"].fill_null(False).to_numpy().astype(bool)

    lengths = df[lcol].cast(pl.Float64).to_numpy()
    valid = np.isfinite(lengths)
    lengths = lengths[valid]
    is_septal = is_septal[valid]
    is_polar = is_polar[valid]
    if lengths.size == 0:
        return pl.DataFrame()

    n_bins = min(int(params.n_bins), max(1, int(np.unique(lengths).size)))
    if params.binning == "quantile":
        edges = np.quantile(lengths, np.linspace(0.0, 1.0, n_bins + 1))
    else:
        edges = np.linspace(float(lengths.min()), float(lengths.max()), n_bins + 1)
    edges = np.unique(edges)
    if edges.size < 2:
        edges = np.array([float(lengths.min()), float(lengths.max()) + 1e-6])

    rows: list[dict[str, Any]] = []
    for bi in range(len(edges) - 1):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        if bi == len(edges) - 2:
            in_bin = (lengths >= lo) & (lengths <= hi)
        else:
            in_bin = (lengths >= lo) & (lengths < hi)
        n_c = int(np.count_nonzero(in_bin))
        if n_c == 0:
            continue
        k_sep = int(np.count_nonzero(is_septal[in_bin]))
        k_pol = int(np.count_nonzero(is_polar[in_bin]))
        k_dif = max(0, n_c - k_sep - k_pol)
        sf, s_lo, s_hi = wilson_ci(k_sep, n_c)
        pf, p_lo, p_hi = wilson_ci(k_pol, n_c)
        rows.append(
            {
                "bin_index": bi,
                "length_min": lo,
                "length_max": hi,
                "length_center": 0.5 * (lo + hi),
                "n_cells": n_c,
                "septal_frac": sf,
                "septal_ci_low": s_lo,
                "septal_ci_high": s_hi,
                "polar_frac": pf,
                "polar_ci_low": p_lo,
                "polar_ci_high": p_hi,
                "diffuse_frac": float(k_dif / n_c),
            }
        )
    return pl.DataFrame(rows)


class GematriaNmfParams(BaseModel):
    """Parameters for ``analytics.gematria_nmf``."""

    n_components: int = Field(4, ge=1, le=32, description="Number of NMF spatial allocation modes")
    max_iter: int = Field(200, ge=10, le=2000, description="Multiplicative-update iterations")
    tol: float = Field(1e-4, gt=0.0, description="Relative Frobenius error convergence tolerance")
    seed: int = Field(42, description="Deterministic RNG seed")


def gematria_nmf(
    tensors: np.ndarray | Mapping[str, Any],
    cell_keys: Sequence[int] | np.ndarray | None = None,
    params: GematriaNmfParams | None = None,
) -> dict[str, Any]:
    """GEMATRIA-style pure-NumPy NMF over standardized ``(N, L, D)`` cell tensors.

    Decomposes non-negative cell coordinate maps ``V ≈ W @ H`` into interpretable
    spatial basis modes ``H`` of shape ``(K, L, D)`` and per-cell allocation weights
    ``W`` of shape ``(N, K)``.
    """
    params = params or GematriaNmfParams()
    if isinstance(tensors, Mapping):
        arr = np.asarray(tensors["data"], dtype=np.float64)
        if cell_keys is None:
            cell_keys = tensors.get("cell_keys")
    else:
        arr = np.asarray(tensors, dtype=np.float64)

    if arr.ndim != 3:
        raise ValueError(f"gematria_nmf expects (N, L, D) tensors, got {arr.shape}")
    n_cells, n_l, n_d = arr.shape
    if n_cells == 0:
        raise ValueError("gematria_nmf received empty tensor stack")

    v = np.maximum(np.nan_to_num(arr.reshape(n_cells, n_l * n_d), nan=0.0), 0.0)
    v_norm = float(np.linalg.norm(v))
    k = min(int(params.n_components), n_cells, n_l * n_d)

    rng = np.random.default_rng(int(params.seed))
    scale = math.sqrt(max(float(v.mean()), _EPS) / max(1, k))
    w = rng.uniform(0.1, 1.0, size=(n_cells, k)) * scale
    h = rng.uniform(0.1, 1.0, size=(k, n_l * n_d)) * scale

    prev_err = float("inf")
    for _ in range(int(params.max_iter)):
        # Lee & Seung multiplicative updates
        h *= (w.T @ v) / np.maximum((w.T @ w) @ h, _EPS)
        w *= (v @ h.T) / np.maximum(w @ (h @ h.T), _EPS)
        err = float(np.linalg.norm(v - w @ h)) / max(v_norm, _EPS)
        if abs(prev_err - err) < float(params.tol):
            prev_err = err
            break
        prev_err = err

    # Normalize each basis map H[c] to unit L2 norm; absorb scale into W
    h_norms = np.linalg.norm(h, axis=1)
    safe_norms = np.where(h_norms > _EPS, h_norms, 1.0)
    h = h / safe_norms[:, None]
    w = w * safe_norms[None, :]

    # Sort components by descending total energy
    energies = np.sum(w**2, axis=0)
    order = np.argsort(-energies)
    w = w[:, order]
    h = h[order, :]
    energies = energies[order]
    total_energy = float(energies.sum())
    explained = (energies / total_energy).tolist() if total_energy > _EPS else [0.0] * k

    dominant = np.argmax(w, axis=1).astype(np.int32)
    keys_arr = (
        np.asarray(cell_keys, dtype=np.uint64)
        if cell_keys is not None
        else np.arange(n_cells, dtype=np.uint64)
    )
    tbl_data: dict[str, Any] = {"cell_key": keys_arr}
    for ci in range(k):
        tbl_data[f"nmf_{ci}"] = w[:, ci].astype(np.float32)
    tbl_data["nmf_dominant_mode"] = dominant

    return {
        "basis_maps": h.reshape(k, n_l, n_d).astype(np.float32),
        "weights": w.astype(np.float32),
        "dominant_mode": dominant,
        "cell_keys": keys_arr,
        "reconstruction_error": float(prev_err),
        "explained_variance_ratio": [round(float(x), 4) for x in explained],
        "weights_table": pl.DataFrame(tbl_data),
    }


class LineageConservationParams(BaseModel):
    """Parameters for ``analytics.lineage_conservation``."""

    feature_cols: list[str] = Field(
        default_factory=lambda: ["length_um", "area_um2", "growth_rate"],
        description="Numeric cell traits to test for mother-daughter and sister-sister conservation",
    )


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or y.size < 3:
        return None
    xs = x - x.mean()
    ys = y - y.mean()
    denom = float(np.linalg.norm(xs) * np.linalg.norm(ys))
    if denom <= _EPS:
        return None
    return float(np.dot(xs, ys) / denom)


def lineage_conservation(
    cells_df: Any,
    edges_df: Any,
    params: LineageConservationParams | None = None,
) -> dict[str, Any]:
    """Quantify mother-daughter & sister-sister trait conservation and division size homeostasis."""
    params = params or LineageConservationParams()
    cells = _to_pl(cells_df)
    edges = _to_pl(edges_df)

    if cells.is_empty() or edges.is_empty() or "cell_key" not in cells.columns:
        return {
            "summary": {"n_divisions": 0, "n_sister_pairs": 0},
            "metrics_table": pl.DataFrame(),
            "pairs_table": pl.DataFrame(),
        }

    avail_cols = [c for c in params.feature_cols if c in cells.columns]
    if not avail_cols:
        for fb in ("length_um", "area_um2", "area", "major_axis_length"):
            if fb in cells.columns:
                avail_cols.append(fb)

    cell_lookup: dict[int, dict[str, float]] = {}
    for row in cells.select(["cell_key", *avail_cols]).iter_rows(named=True):
        ck = int(row["cell_key"])
        cell_lookup[ck] = {
            c: float(row[c]) for c in avail_cols if row[c] is not None and np.isfinite(float(row[c]))
        }

    div_children: dict[int, list[int]] = {}
    for row in edges.iter_rows(named=True):
        kind = str(row.get("edge_type") or row.get("kind") or "")
        if kind not in ("split", "division"):
            continue
        src = row.get("src_cell_key") if "src_cell_key" in row else row.get("parent_key")
        dst = row.get("dst_cell_key") if "dst_cell_key" in row else row.get("child_key")
        if src is not None and dst is not None:
            div_children.setdefault(int(src), []).append(int(dst))

    pair_rows: list[dict[str, Any]] = []
    div_ratios: list[float] = []
    size_col = next((c for c in ("length_um", "area_um2", "area") if c in avail_cols), None)

    for mom, kids in div_children.items():
        m_vals = cell_lookup.get(mom)
        if not m_vals:
            continue
        valid_kids = [k for k in kids if k in cell_lookup]
        if size_col and size_col in m_vals and m_vals[size_col] > _EPS and len(valid_kids) == 2:
            if all(size_col in cell_lookup[k] for k in valid_kids):
                ratio = (cell_lookup[valid_kids[0]][size_col] + cell_lookup[valid_kids[1]][size_col]) / m_vals[size_col]
                div_ratios.append(float(ratio))
        for k in valid_kids:
            rec: dict[str, Any] = {"pair_type": "mother_daughter", "a_key": mom, "b_key": k}
            for c in avail_cols:
                if c in m_vals and c in cell_lookup[k]:
                    rec[f"a_{c}"] = m_vals[c]
                    rec[f"b_{c}"] = cell_lookup[k][c]
            pair_rows.append(rec)
        if len(valid_kids) >= 2:
            k0, k1 = valid_kids[0], valid_kids[1]
            rec = {"pair_type": "sister_sister", "a_key": k0, "b_key": k1}
            for c in avail_cols:
                if c in cell_lookup[k0] and c in cell_lookup[k1]:
                    rec[f"a_{c}"] = cell_lookup[k0][c]
                    rec[f"b_{c}"] = cell_lookup[k1][c]
            pair_rows.append(rec)

    pairs_df = pl.DataFrame(pair_rows) if pair_rows else pl.DataFrame()
    metric_rows: list[dict[str, Any]] = []
    for c in avail_cols:
        ca, cb = f"a_{c}", f"b_{c}"
        if pairs_df.is_empty() or ca not in pairs_df.columns or cb not in pairs_df.columns:
            continue
        for ptype in ("mother_daughter", "sister_sister"):
            sub = pairs_df.filter(
                (pl.col("pair_type") == ptype)
                & pl.col(ca).is_not_null()
                & pl.col(cb).is_not_null()
            )
            r = _safe_pearson(sub[ca].to_numpy(), sub[cb].to_numpy()) if sub.height >= 3 else None
            metric_rows.append(
                {
                    "feature": c,
                    "pair_type": ptype,
                    "n_pairs": int(sub.height),
                    "pearson_r": round(r, 4) if r is not None else None,
                }
            )

    summary = {
        "n_divisions": int(len(div_children)),
        "n_sister_pairs": int(sum(1 for ks in div_children.values() if len(ks) >= 2)),
        "division_ratio_mean": round(float(np.mean(div_ratios)), 4) if div_ratios else None,
        "division_ratio_std": round(float(np.std(div_ratios)), 4) if div_ratios else None,
        "size_column": size_col,
    }
    return {
        "summary": summary,
        "metrics_table": pl.DataFrame(metric_rows) if metric_rows else pl.DataFrame(),
        "pairs_table": pairs_df,
    }


class EmbedParams(BaseModel):
    """Parameters for ``analytics.embed_pca_umap`` (PCA + optional UMAP only)."""

    method: Literal["pca", "umap", "both"] = Field(
        "pca", description="Dimensionality reduction method ('pca', 'umap', or 'both')"
    )
    feature_cols: list[str] | None = Field(
        None, description="Explicit numeric feature columns; None auto-infers scalar measurement columns"
    )
    n_components: int = Field(2, ge=2, le=16, description="Number of embedding components")
    n_neighbors: int = Field(15, ge=2, le=200, description="UMAP neighborhood size")
    min_dist: float = Field(0.1, ge=0.0, le=1.0, description="UMAP min_dist")
    seed: int = Field(42, description="Random seed for UMAP")


def embed_pca_umap(
    cells_df: Any,
    params: EmbedParams | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Compute standardized PCA (pure NumPy) and/or optional UMAP embeddings on ``cells_df``."""
    params = params or EmbedParams()
    df = _to_pl(cells_df)
    if df.is_empty():
        return df, {"method": params.method, "n_cells": 0, "feature_cols": []}

    if params.feature_cols is not None:
        cols = [c for c in params.feature_cols if c in df.columns]
    else:
        cols = [
            c
            for c, dt in zip(df.columns, df.dtypes)
            if c not in _ID_SKIP_COLS
            and not dt.is_nested()
            and dt.is_numeric()
            and not c.startswith(("pca_", "umap_"))
        ]
    if not cols:
        raise ValueError("No numeric feature columns available for PCA/UMAP embedding")

    x = np.column_stack([df[c].cast(pl.Float64).to_numpy() for c in cols])
    # Median imputation per feature + z-score standardization
    for j in range(x.shape[1]):
        col = x[:, j]
        fin = np.isfinite(col)
        med = float(np.median(col[fin])) if np.any(fin) else 0.0
        col[~fin] = med
        std = float(np.std(col))
        x[:, j] = (col - float(np.mean(col))) / (std if std > _EPS else 1.0)

    new_cols: list[pl.Series] = []
    info: dict[str, Any] = {
        "method": params.method,
        "n_cells": int(df.height),
        "feature_cols": list(cols),
    }

    if params.method in ("pca", "both"):
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        k = min(int(params.n_components), s.size)
        scores = u[:, :k] * s[:k]
        total_var = float((s**2).sum())
        evr = ((s[:k] ** 2) / total_var).tolist() if total_var > _EPS else [0.0] * k
        for ci in range(k):
            new_cols.append(pl.Series(f"pca_{ci + 1}", scores[:, ci].astype(np.float32)))
        info["pca_explained_variance_ratio"] = [round(float(v), 4) for v in evr]

    if params.method in ("umap", "both"):
        try:
            import umap  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "UMAP embedding requires optional 'umap-learn'; install with "
                "`pip install umap-learn` or use method='pca'."
            ) from exc
        n_nb = min(int(params.n_neighbors), max(2, df.height - 1))
        reducer = umap.UMAP(
            n_components=min(int(params.n_components), max(2, x.shape[1])),
            n_neighbors=n_nb,
            min_dist=float(params.min_dist),
            random_state=int(params.seed),
        )
        emb = np.asarray(reducer.fit_transform(x), dtype=np.float32)
        for ci in range(emb.shape[1]):
            new_cols.append(pl.Series(f"umap_{ci + 1}", emb[:, ci]))

    return df.with_columns(new_cols), info
