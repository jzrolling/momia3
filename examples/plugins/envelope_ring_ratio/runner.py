"""Cell envelope vs. cytoplasmic core partitioning external plugin."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy import ndimage as ndi
from skimage.morphology import disk, erosion


def run(inputs, params, _ctx):
    lbl = np.asarray(inputs["labels"], dtype=np.int32)
    img = np.asarray(inputs["intensity"], dtype=np.float32)
    if lbl.shape != img.shape:
        raise ValueError(f"Shape mismatch: labels {lbl.shape} vs intensity {img.shape}")

    fg = lbl > 0
    core_mask = erosion(fg, footprint=disk(int(params.erode_px)))
    # Keep boundaries between touching cells out of core
    same_h = np.ones_like(fg)
    same_v = np.ones_like(fg)
    same_h[:, :-1] = lbl[:, :-1] == lbl[:, 1:]
    same_v[:-1, :] = lbl[:-1, :] == lbl[1:, :]
    interior_fg = fg & same_h & same_v
    core_mask = core_mask & interior_fg
    ring_mask = fg & (~core_mask)

    uids = np.unique(lbl)
    uids = uids[uids > 0]
    if uids.size == 0:
        return {
            "cells": pl.DataFrame(
                schema={
                    "label": pl.Int32,
                    "ring_px": pl.Int32,
                    "core_px": pl.Int32,
                    "envelope_mean": pl.Float32,
                    "core_mean": pl.Float32,
                    "halo_core_ratio": pl.Float32,
                    "envelope_enrichment_log2": pl.Float32,
                }
            )
        }

    ring_lbl = np.where(ring_mask, lbl, 0)
    core_lbl = np.where(core_mask, lbl, 0)

    ring_px = ndi.sum_labels(ring_mask.astype(np.float64), ring_lbl, index=uids)
    core_px = ndi.sum_labels(core_mask.astype(np.float64), core_lbl, index=uids)
    ring_sum = ndi.sum_labels(img, ring_lbl, index=uids)
    core_sum = ndi.sum_labels(img, core_lbl, index=uids)

    env_mean = np.where(ring_px > 0, ring_sum / np.maximum(ring_px, 1.0), np.nan)
    core_mean = np.where(core_px > 0, core_sum / np.maximum(core_px, 1.0), np.nan)
    eps = float(params.eps)
    ratio = env_mean / np.maximum(np.abs(core_mean), eps)
    log2_enr = np.log2(np.maximum(ratio, eps))

    df = pl.DataFrame(
        {
            "label": uids.astype(np.int32),
            "ring_px": ring_px.astype(np.int32),
            "core_px": core_px.astype(np.int32),
            "envelope_mean": env_mean.astype(np.float32),
            "core_mean": core_mean.astype(np.float32),
            "halo_core_ratio": ratio.astype(np.float32),
            "envelope_enrichment_log2": log2_enr.astype(np.float32),
        }
    )
    return {"cells": df}
