"""Robust MAD Z-score & outlier flagging external plugin for cell tables."""

from __future__ import annotations

import numpy as np
import polars as pl


def run(inputs, params, _ctx):
    tbl = inputs["cells"]
    df = tbl if isinstance(tbl, pl.DataFrame) else pl.from_arrow(tbl)
    cols = [c.strip() for c in str(params.columns).split(",") if c.strip() and c.strip() in df.columns]
    if not cols or df.is_empty():
        return {"cells": df.with_columns(pl.lit(False).alias("is_qc_outlier"))}

    grp = str(params.group_by or "").strip()
    has_grp = bool(grp and grp in df.columns)

    exprs = []
    z_names = []
    for col in cols:
        z_col = f"{col}_mad_z"
        z_names.append(z_col)
        if has_grp:
            med = pl.col(col).cast(pl.Float64).median().over(grp)
            mad = (pl.col(col).cast(pl.Float64) - med).abs().median().over(grp) * 1.4826
        else:
            med = pl.col(col).cast(pl.Float64).median()
            mad = (pl.col(col).cast(pl.Float64) - med).abs().median() * 1.4826
        safe_mad = pl.when(mad > 1e-9).then(mad).otherwise(1.0)
        exprs.append(((pl.col(col).cast(pl.Float64) - med) / safe_mad).cast(pl.Float32).alias(z_col))

    out = df.with_columns(exprs)
    thresh = float(params.z_thresh)
    outlier_expr = pl.lit(False)
    for zc in z_names:
        outlier_expr = outlier_expr | (pl.col(zc).abs() > thresh)
    out = out.with_columns(outlier_expr.alias("is_qc_outlier"))
    return {"cells": out}
