"""High-throughput phenotypic screening & population statistics (P3 #3).

All operators operate on Polars DataFrames (e.g. ``Project.scan_cells(with_fov_meta=True).collect()``)
and remain strictly Qt-free and matplotlib-free:

- :func:`remove_outliers_batch` — group-wise single-cell outlier filtering
  (Robust MAD Z-score, Tukey IQR, or standard Z-score; port of ``momia2``).
- :func:`aggregate_by_group` — well/FOV/condition aggregation
  (``mean``, ``median``, ``std``, ``iqr``, ``cv``, ``skew``, ``count``).
- :func:`normalize_batch` — per-batch/plate normalization including DMSO/control
  Robust MAD Z-score, standard Z-score, log2 fold-change, and pure-NumPy
  Empirical Bayes ComBat (Johnson et al., *Biostatistics* 2007).
- :func:`dose_trajectory_dtw` — Numba-accelerated pairwise Dynamic Time Warping
  distance matrix across compound/condition dose trajectories.
- :func:`rank_effect_sizes` — per-feature Cohen's *d*, Cliff's *delta*,
  Mann-Whitney U *p*-value, and Benjamini-Hochberg FDR *q*-value ranking.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Sequence

import numba
import numpy as np
import polars as pl
from pydantic import BaseModel, Field
from scipy import stats

logger = logging.getLogger(__name__)

__all__ = [
    "OutlierBatchParams",
    "AggregateGroupParams",
    "BatchNormParams",
    "DoseDTWParams",
    "EffectSizeParams",
    "remove_outliers_batch",
    "aggregate_by_group",
    "normalize_batch",
    "dose_trajectory_dtw",
    "rank_effect_sizes",
]

_EPS = 1e-8


# ---------------------------------------------------------------------------
# 1. Batch / Group Outlier Removal (momia2 remove_outliers_batch)
# ---------------------------------------------------------------------------


class OutlierBatchParams(BaseModel):
    """Parameters of :func:`remove_outliers_batch`."""

    feature_cols: list[str] = Field(
        default_factory=list,
        description="Numeric feature columns to screen (empty = auto-select numeric columns)",
    )
    group_col: str | None = Field(
        None, description="Optional grouping column (e.g. 'well', 'fov_id', 'batch_id'); None screens globally"
    )
    method: Literal["mad", "iqr", "zscore"] = Field(
        "mad", description="Outlier criterion: Robust MAD Z-score, Tukey IQR, or standard Z-score"
    )
    threshold: float = Field(
        3.5, gt=0.0, description="Cutoff (MAD/Z-score sigma multiplier, or IQR multiplier e.g. 1.5)"
    )
    drop: bool = Field(
        True, description="If True, remove outlier rows; if False, append boolean 'is_outlier' column"
    )


def _outlier_mask_1d(vals: np.ndarray, method: str, threshold: float) -> np.ndarray:
    finite = np.isfinite(vals)
    bad = ~finite
    if int(finite.sum()) < 4:
        return bad
    clean = vals[finite]
    if method == "iqr":
        q1, q3 = np.percentile(clean, [25.0, 75.0])
        iqr = float(q3 - q1)
        if iqr <= _EPS:
            return bad
        lo, hi = q1 - threshold * iqr, q3 + threshold * iqr
        bad[finite] = (clean < lo) | (clean > hi)
    elif method == "zscore":
        mu = float(clean.mean())
        sd = float(clean.std())
        if sd <= _EPS:
            return bad
        bad[finite] = np.abs((clean - mu) / sd) > threshold
    else:  # mad
        med = float(np.median(clean))
        mad = float(np.median(np.abs(clean - med)))
        sigma = 1.4826 * mad
        if sigma <= _EPS:
            sigma = float(clean.std())
        if sigma <= _EPS:
            return bad
        bad[finite] = np.abs((clean - med) / sigma) > threshold
    return bad


def _resolve_feature_cols(df: pl.DataFrame, feature_cols: Sequence[str], exclude: Sequence[str] = ()) -> list[str]:
    if feature_cols:
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Feature columns not found in DataFrame: {missing}")
        return list(feature_cols)
    skip = set(exclude) | {"fov_id", "frame", "label", "cell_key", "track_id", "parent_track", "parent_key", "well_col", "pos"}
    num_types = (pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64)
    return [c for c, dt in df.schema.items() if c not in skip and dt in num_types]


def remove_outliers_batch(
    df: pl.DataFrame,
    params: OutlierBatchParams | None = None,
) -> pl.DataFrame:
    """Filter or flag single-cell outliers per group/batch across ``params.feature_cols``."""
    params = params or OutlierBatchParams()
    if df.height == 0:
        return df if params.drop else df.with_columns(pl.Series("is_outlier", [], dtype=pl.Boolean))

    feat_cols = _resolve_feature_cols(df, params.feature_cols, exclude=[params.group_col] if params.group_col else ())
    if not feat_cols:
        return df if params.drop else df.with_columns(pl.Series("is_outlier", [False] * df.height, dtype=pl.Boolean))

    n = df.height
    is_out = np.zeros(n, dtype=bool)
    if params.group_col and params.group_col in df.columns:
        groups = df[params.group_col].to_list()
        idx_by_grp: dict[Any, list[int]] = {}
        for idx, g in enumerate(groups):
            idx_by_grp.setdefault(g, []).append(idx)
        group_slices = [np.asarray(idxs, dtype=np.int64) for idxs in idx_by_grp.values()]
    else:
        group_slices = [np.arange(n, dtype=np.int64)]

    for col in feat_cols:
        arr = df[col].cast(pl.Float64, strict=False).to_numpy()
        for idxs in group_slices:
            is_out[idxs] |= _outlier_mask_1d(arr[idxs], params.method, float(params.threshold))

    if params.drop:
        return df.filter(pl.Series(~is_out))
    return df.with_columns(pl.Series("is_outlier", is_out, dtype=pl.Boolean))


# ---------------------------------------------------------------------------
# 2. Well / Condition Aggregation (MEAN / MEDIAN / STD / IQR / CV / SKEW)
# ---------------------------------------------------------------------------


class AggregateGroupParams(BaseModel):
    """Parameters of :func:`aggregate_by_group`."""

    feature_cols: list[str] = Field(
        default_factory=list,
        description="Numeric feature columns to aggregate (empty = auto-select numeric columns)",
    )
    group_cols: list[str] = Field(
        default_factory=lambda: ["well"],
        min_length=1,
        description="Grouping columns (e.g. ['batch_id', 'well', 'compound', 'dose'])",
    )
    stats: list[Literal["mean", "median", "std", "iqr", "cv", "skew"]] = Field(
        default_factory=lambda: ["mean", "median", "iqr", "cv", "skew"],
        description="Summary statistics computed per feature",
    )
    min_cells: int = Field(
        10, ge=1, description="Drop groups with fewer than min_cells cells"
    )


def aggregate_by_group(
    df: pl.DataFrame,
    params: AggregateGroupParams | None = None,
) -> pl.DataFrame:
    """Aggregate single-cell features to well/condition profiles with summary statistics."""
    params = params or AggregateGroupParams()
    missing_grp = [c for c in params.group_cols if c not in df.columns]
    if missing_grp:
        raise ValueError(f"Group columns not found in DataFrame: {missing_grp}")
    feat_cols = _resolve_feature_cols(df, params.feature_cols, exclude=params.group_cols)

    exprs: list[pl.Expr] = [pl.len().alias("n_cells")]
    for col in feat_cols:
        c = pl.col(col).cast(pl.Float64, strict=False)
        if "mean" in params.stats:
            exprs.append(c.mean().alias(f"{col}__mean"))
        if "median" in params.stats:
            exprs.append(c.median().alias(f"{col}__median"))
        if "std" in params.stats:
            exprs.append(c.std().alias(f"{col}__std"))
        if "iqr" in params.stats:
            exprs.append((c.quantile(0.75) - c.quantile(0.25)).alias(f"{col}__iqr"))
        if "cv" in params.stats:
            exprs.append(
                pl.when(c.mean().abs() > _EPS)
                .then(c.std() / c.mean().abs())
                .otherwise(None)
                .alias(f"{col}__cv")
            )
        if "skew" in params.stats:
            exprs.append(c.skew().alias(f"{col}__skew"))

    agg = df.group_by(params.group_cols, maintain_order=True).agg(exprs)
    if params.min_cells > 1:
        agg = agg.filter(pl.col("n_cells") >= int(params.min_cells))
    return agg


# ---------------------------------------------------------------------------
# 3. Batch Normalization (Control Robust MAD Z-score, Z-score, Fold-Change, ComBat)
# ---------------------------------------------------------------------------


class BatchNormParams(BaseModel):
    """Parameters of :func:`normalize_batch`."""

    feature_cols: list[str] = Field(
        default_factory=list,
        description="Numeric feature columns to normalize (empty = auto-select numeric columns)",
    )
    batch_col: str = Field("batch_id", description="Column identifying imaging batch / plate")
    method: Literal["control_mad_z", "zscore", "fold_change", "combat"] = Field(
        "control_mad_z",
        description="Normalization strategy: control Robust MAD Z-score, per-batch Z-score, log2 fold-change, or Empirical Bayes ComBat",
    )
    control_col: str | None = Field(
        None, description="Column identifying control samples (e.g. 'compound'); required for control_mad_z / fold_change"
    )
    control_value: str = Field(
        "DMSO", description="Value in control_col representing negative control wells"
    )
    suffix: str = Field(
        "", description="Optional suffix for normalized columns (empty = overwrite in place)"
    )


def _combat_parametric_eb(X: np.ndarray, batch_labels: np.ndarray) -> np.ndarray:
    """Pure-NumPy parametric Empirical Bayes ComBat (Johnson et al., 2007).

    ``X`` has shape ``(N_samples, N_features)``; returns batch-corrected ``(N, F)``.
    """
    n_samples, n_feat = X.shape
    uniq_batches = list(dict.fromkeys(batch_labels.tolist()))
    if len(uniq_batches) < 2:
        return X.copy()

    # Replace NaNs with column means temporarily
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    work = np.where(np.isfinite(X), X, col_means[None, :]).astype(np.float64)

    grand_mean = work.mean(axis=0)
    var_pooled = work.var(axis=0)
    var_pooled = np.where(var_pooled > _EPS, var_pooled, 1.0)
    sd_pooled = np.sqrt(var_pooled)

    # Standardize across all samples
    Z = (work - grand_mean[None, :]) / sd_pooled[None, :]
    Z_adj = Z.copy()

    for b in uniq_batches:
        idx = np.where(batch_labels == b)[0]
        nb = len(idx)
        if nb < 2:
            continue
        Zb = Z[idx, :]  # (nb, F)
        gamma_hat = Zb.mean(axis=0)  # (F,)
        delta_hat = Zb.var(axis=0, ddof=1)  # (F,)
        delta_hat = np.maximum(delta_hat, 1e-4)

        # Empirical Bayes prior hyperparameters across features
        gamma_bar = float(gamma_hat.mean())
        t2 = float(gamma_hat.var(ddof=1)) if n_feat > 1 else 1.0
        t2 = max(t2, 1e-4)

        m_d = float(delta_hat.mean())
        s2_d = float(delta_hat.var(ddof=1)) if n_feat > 1 else 1.0
        s2_d = max(s2_d, 1e-4)
        lam = (m_d * m_d + 2.0 * s2_d) / s2_d
        theta = (m_d * s2_d + m_d**3) / s2_d

        # Iterative EB posterior updates for gamma* and delta*
        g_star = gamma_hat.copy()
        d_star = delta_hat.copy()
        for _ in range(15):
            g_new = (nb * t2 * gamma_hat + d_star * gamma_bar) / (nb * t2 + d_star)
            resid_ss = np.sum((Zb - g_new[None, :]) ** 2, axis=0)
            d_new = (theta + 0.5 * resid_ss) / (0.5 * nb + lam - 1.0)
            d_new = np.maximum(d_new, 1e-4)
            if max(float(np.max(np.abs(g_new - g_star))), float(np.max(np.abs(d_new - d_star)))) < 1e-4:
                g_star, d_star = g_new, d_new
                break
            g_star, d_star = g_new, d_new

        Z_adj[idx, :] = (Zb - g_star[None, :]) / np.sqrt(d_star[None, :])

    out = Z_adj * sd_pooled[None, :] + grand_mean[None, :]
    out[~np.isfinite(X)] = np.nan
    return out


def normalize_batch(
    df: pl.DataFrame,
    params: BatchNormParams | None = None,
) -> pl.DataFrame:
    """Apply batch/plate normalization to ``params.feature_cols``."""
    params = params or BatchNormParams()
    feat_cols = _resolve_feature_cols(
        df, params.feature_cols, exclude=[c for c in (params.batch_col, params.control_col) if c]
    )
    if not feat_cols:
        return df

    n = df.height
    if n == 0:
        return df

    batches = (
        df[params.batch_col].cast(pl.Utf8).fill_null("__none__").to_numpy()
        if params.batch_col in df.columns
        else np.full(n, "__all__", dtype=object)
    )
    X = np.column_stack(
        [df[c].cast(pl.Float64, strict=False).to_numpy() for c in feat_cols]
    )

    if params.method == "combat":
        X_norm = _combat_parametric_eb(X, batches)
    else:
        if params.method in ("control_mad_z", "fold_change"):
            if not params.control_col or params.control_col not in df.columns:
                raise ValueError(
                    f"normalize_batch(method={params.method!r}) requires a valid control_col"
                )
            ctrl_mask_all = (
                df[params.control_col].cast(pl.Utf8).fill_null("") == str(params.control_value)
            ).to_numpy()
        else:
            ctrl_mask_all = np.ones(n, dtype=bool)

        X_norm = np.full_like(X, np.nan, dtype=np.float64)
        for b in dict.fromkeys(batches.tolist()):
            b_idx = np.where(batches == b)[0]
            ref_idx = b_idx[ctrl_mask_all[b_idx]]
            if ref_idx.size < 2:
                # Fall back to whole batch when control wells are absent in this batch
                ref_idx = b_idx
            for j in range(X.shape[1]):
                ref_vals = X[ref_idx, j]
                ref_vals = ref_vals[np.isfinite(ref_vals)]
                if ref_vals.size == 0:
                    continue
                vals = X[b_idx, j]
                if params.method == "control_mad_z":
                    med = float(np.median(ref_vals))
                    mad = float(np.median(np.abs(ref_vals - med)))
                    scale = 1.4826 * mad
                    if scale <= _EPS:
                        scale = float(ref_vals.std())
                    if scale <= _EPS:
                        scale = 1.0
                    X_norm[b_idx, j] = (vals - med) / scale
                elif params.method == "fold_change":
                    med = float(np.median(ref_vals))
                    denom = max(abs(med), _EPS)
                    X_norm[b_idx, j] = np.log2(np.maximum(vals, _EPS) / denom)
                else:  # zscore
                    mu = float(ref_vals.mean())
                    sd = float(ref_vals.std())
                    X_norm[b_idx, j] = (vals - mu) / (sd if sd > _EPS else 1.0)

    new_cols = [
        pl.Series(f"{c}{params.suffix}", X_norm[:, j].astype(np.float32))
        for j, c in enumerate(feat_cols)
    ]
    return df.with_columns(new_cols)


# ---------------------------------------------------------------------------
# 4. Dose-Trajectory Dynamic Time Warping (Numba-accelerated)
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _dtw_distance_nb(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    na, d = seq_a.shape
    nb = seq_b.shape[0]
    dp = np.full((na + 1, nb + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            dist2 = 0.0
            for k in range(d):
                diff = seq_a[i - 1, k] - seq_b[j - 1, k]
                dist2 += diff * diff
            cost = np.sqrt(dist2)
            m = dp[i - 1, j]
            if dp[i, j - 1] < m:
                m = dp[i, j - 1]
            if dp[i - 1, j - 1] < m:
                m = dp[i - 1, j - 1]
            dp[i, j] = cost + m
    return dp[na, nb] / max(na, nb)


class DoseDTWParams(BaseModel):
    """Parameters of :func:`dose_trajectory_dtw`."""

    feature_cols: list[str] = Field(
        default_factory=list,
        description="Phenotypic coordinates (empty = auto-select numeric columns)",
    )
    entity_col: str = Field("compound", description="Compound / condition identifier column")
    dose_col: str = Field("dose", description="Numeric dose / concentration / time column")
    standardize: bool = Field(True, description="Z-score standardize features before computing DTW")


def dose_trajectory_dtw(
    df: pl.DataFrame,
    params: DoseDTWParams | None = None,
) -> tuple[list[str], np.ndarray]:
    """Compute pairwise normalized DTW distance matrix across entity dose trajectories."""
    params = params or DoseDTWParams()
    missing = [c for c in (params.entity_col, params.dose_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in DataFrame: {missing}")
    feat_cols = _resolve_feature_cols(df, params.feature_cols, exclude=[params.entity_col, params.dose_col])
    if not feat_cols:
        return [], np.zeros((0, 0), dtype=np.float32)

    # Aggregate replicates per (entity, dose) by median
    agg = (
        df.group_by([params.entity_col, params.dose_col], maintain_order=True)
        .agg([pl.col(c).cast(pl.Float64, strict=False).median().alias(c) for c in feat_cols])
        .sort([params.entity_col, params.dose_col])
    )
    if agg.height == 0:
        return [], np.zeros((0, 0), dtype=np.float32)

    X = np.column_stack([agg[c].to_numpy() for c in feat_cols]).astype(np.float64)
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    X = np.where(np.isfinite(X), X, col_means[None, :])
    if params.standardize:
        sd = X.std(axis=0)
        sd = np.where(sd > _EPS, sd, 1.0)
        X = (X - X.mean(axis=0)) / sd

    entities_col = agg[params.entity_col].cast(pl.Utf8).to_list()
    entities = list(dict.fromkeys(entities_col))
    seqs: list[np.ndarray] = []
    for ent in entities:
        idxs = [i for i, e in enumerate(entities_col) if e == ent]
        seqs.append(np.ascontiguousarray(X[idxs], dtype=np.float64))

    m = len(entities)
    dist_mat = np.zeros((m, m), dtype=np.float32)
    for i in range(m):
        for j in range(i + 1, m):
            d = float(_dtw_distance_nb(seqs[i], seqs[j]))
            dist_mat[i, j] = d
            dist_mat[j, i] = d
    return entities, dist_mat


# ---------------------------------------------------------------------------
# 5. Effect Size & Non-Parametric Statistical Ranking (Cohen's d, Cliff's delta, MWU + FDR)
# ---------------------------------------------------------------------------


class EffectSizeParams(BaseModel):
    """Parameters of :func:`rank_effect_sizes`."""

    feature_cols: list[str] = Field(
        default_factory=list,
        description="Numeric feature columns to test (empty = auto-select numeric columns)",
    )
    group_col: str = Field("compound", description="Condition / perturbation column")
    control_value: str = Field("DMSO", description="Reference control label in group_col")
    target_values: list[str] | None = Field(
        None, description="Optional subset of target conditions (None = all non-control groups)"
    )
    sort_by: Literal["cliffs_delta", "cohens_d", "fdr_q"] = Field(
        "cliffs_delta", description="Primary ranking metric"
    )
    max_samples_cliff: int = Field(
        2000,
        ge=50,
        le=20000,
        description="Subsample cap per group for exact O(N log N) Cliff's delta computation",
    )


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Cliff's delta via rank/searchsorted in O((nx + ny) log ny)."""
    if x.size == 0 or y.size == 0:
        return 0.0
    y_sorted = np.sort(y)
    # For each x_i: count(y < x_i) - count(y > x_i)
    n_less = np.searchsorted(y_sorted, x, side="left")
    n_le = np.searchsorted(y_sorted, x, side="right")
    n_greater = y_sorted.size - n_le
    return float(np.sum(n_less - n_greater) / (x.size * y.size))


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    m = pvals.size
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return out


def rank_effect_sizes(
    df: pl.DataFrame,
    params: EffectSizeParams | None = None,
) -> pl.DataFrame:
    """Rank features across target conditions vs control using Cohen's d, Cliff's delta, and MWU FDR."""
    params = params or EffectSizeParams()
    if params.group_col not in df.columns:
        raise ValueError(f"Group column {params.group_col!r} not found in DataFrame")
    feat_cols = _resolve_feature_cols(df, params.feature_cols, exclude=[params.group_col])

    grp_series = df[params.group_col].cast(pl.Utf8)
    ctrl_df = df.filter(grp_series == str(params.control_value))
    if ctrl_df.height == 0:
        raise ValueError(
            f"Control value {params.control_value!r} not found in column {params.group_col!r}"
        )

    all_groups = [
        g for g in dict.fromkeys(grp_series.drop_nulls().to_list()) if g != str(params.control_value)
    ]
    targets = (
        [str(t) for t in params.target_values if str(t) in all_groups]
        if params.target_values
        else all_groups
    )

    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    for tgt in targets:
        tgt_df = df.filter(grp_series == tgt)
        if tgt_df.height == 0:
            continue
        for feat in feat_cols:
            x = tgt_df[feat].cast(pl.Float64, strict=False).to_numpy()
            y = ctrl_df[feat].cast(pl.Float64, strict=False).to_numpy()
            x = x[np.isfinite(x)]
            y = y[np.isfinite(y)]
            if x.size < 2 or y.size < 2:
                continue

            # Cohen's d (pooled SD)
            nx, ny = x.size, y.size
            vx, vy = float(x.var(ddof=1)), float(y.var(ddof=1))
            pooled_sd = float(np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / max(nx + ny - 2, 1)))
            cohens_d = float((x.mean() - y.mean()) / pooled_sd) if pooled_sd > _EPS else 0.0

            # Cliff's delta
            xs = rng.choice(x, size=params.max_samples_cliff, replace=False) if nx > params.max_samples_cliff else x
            ys = rng.choice(y, size=params.max_samples_cliff, replace=False) if ny > params.max_samples_cliff else y
            cdelta = _cliffs_delta(xs, ys)

            # Mann-Whitney U two-sided p-value
            try:
                mwu = stats.mannwhitneyu(x, y, alternative="two-sided")
                pval = float(mwu.pvalue)
            except Exception:
                pval = 1.0

            med_t, med_c = float(np.median(x)), float(np.median(y))
            log2_fc = float(np.log2(max(med_t, _EPS) / max(med_c, _EPS))) if (med_t > 0 and med_c > 0) else float("nan")

            rows.append(
                {
                    "group": tgt,
                    "control": str(params.control_value),
                    "feature": feat,
                    "n_target": int(nx),
                    "n_control": int(ny),
                    "median_target": med_t,
                    "median_control": med_c,
                    "median_diff": med_t - med_c,
                    "log2_fold_change": log2_fc,
                    "cohens_d": cohens_d,
                    "cliffs_delta": cdelta,
                    "mwu_p": pval,
                }
            )

    if not rows:
        return pl.DataFrame(
            {
                "group": pl.Series([], dtype=pl.Utf8),
                "control": pl.Series([], dtype=pl.Utf8),
                "feature": pl.Series([], dtype=pl.Utf8),
                "cohens_d": pl.Series([], dtype=pl.Float64),
                "cliffs_delta": pl.Series([], dtype=pl.Float64),
                "mwu_p": pl.Series([], dtype=pl.Float64),
                "fdr_q": pl.Series([], dtype=pl.Float64),
            }
        )

    res = pl.DataFrame(rows)
    qvals = _bh_fdr(res["mwu_p"].to_numpy())
    res = res.with_columns(pl.Series("fdr_q", qvals))

    if params.sort_by == "fdr_q":
        res = res.sort("fdr_q", descending=False)
    elif params.sort_by == "cohens_d":
        res = res.with_columns(pl.col("cohens_d").abs().alias("__sort")).sort("__sort", descending=True).drop("__sort")
    else:
        res = res.with_columns(pl.col("cliffs_delta").abs().alias("__sort")).sort("__sort", descending=True).drop("__sort")
    return res
