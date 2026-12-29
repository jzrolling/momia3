"""Registry bindings for CellSift v5 quality assessment & filtering operators.

Imported by :func:`momia3.pipeline.registry._register_builtins` and
:func:`momia3.pipeline.dag.ensure_ops_loaded`. Keeps top-level imports strictly
torch-free; PyTorch is loaded lazily only when the runner executes.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from momia3.ops import cellsift as cellsift_ops
from momia3.pipeline.registry import StepContext, register

__all__ = [
    "run_cellsift_filter",
]


@register(
    "segment.cellsift_filter",
    version="0.1.0",
    params_model=cellsift_ops.CellSiftParams,
    inputs={
        "image": "array",
        "labels": "array?",
        "nilered": "array?",
        "dapi": "array?",
    },
    outputs={
        "labels": "array",
        "qc_table": "table",
        "score_map": "array",
        "summary": "json",
    },
    shard="frame",
    description=(
        "CellSift v5 4-channel ResNet18 microscopy quality assessment and instance "
        "filtering (RGB + Laplacian edge). Outputs filtered labels, per-cell/patch "
        "QC table, dense defect score heatmap, and FOV summary metrics."
    ),
    func=cellsift_ops.cellsift_filter,
    persistence="heavy",
    provides_columns=("cellsift_score", "cellsift_tier", "cellsift_accepted"),
    channel_role="phase",
    tier="core",
)
def run_cellsift_filter(
    inputs: dict[str, Any],
    params: cellsift_ops.CellSiftParams,
    ctx: StepContext,
) -> dict[str, Any]:
    """Runner of ``segment.cellsift_filter`` (frame/DAG quality filter)."""
    pre = (
        ctx.metadata.get("precomputed_cellsift")
        if (ctx is not None and isinstance(ctx.metadata, dict))
        else None
    )
    if isinstance(pre, Mapping) and "score_map" in pre:
        score_map = np.asarray(pre["score_map"], dtype=np.float32)
        pass_mask = np.asarray(pre["pass_mask"], dtype=bool)
        summary = dict(pre.get("summary") or {})
        patches = pre.get("patches")
        labels_in = inputs.get("labels")
        if labels_in is None:
            return {
                "labels": pass_mask.astype(np.uint32),
                "qc_table": patches,
                "score_map": score_map,
                "summary": summary,
                "patches": patches,
            }
        from momia3.models.cellsift.scorer import filter_labels_with_scores

        filtered_labels, cells_qc, cell_summary = filter_labels_with_scores(
            labels_in,
            score_map,
            filter_mode=params.filter_mode,
            threshold_high=params.threshold_high,
            threshold_low=params.threshold_low,
            cell_assign_mode=params.cell_assign_mode,
        )
        summary.update(cell_summary)
        return {
            "labels": filtered_labels,
            "qc_table": cells_qc,
            "score_map": score_map,
            "summary": summary,
            "patches": patches,
        }

    res = cellsift_ops.cellsift_filter(
        image=inputs["image"],
        labels=inputs.get("labels"),
        nilered=inputs.get("nilered"),
        dapi=inputs.get("dapi"),
        params=params,
    )
    return {
        "labels": res.labels,
        "qc_table": res.qc_table,
        "score_map": res.score_map,
        "summary": res.summary,
        "patches": res.patches,
    }
