"""Pure-function CellSift v5 quality assessment & instance filtering operators.

This module stays strictly torch-free at import time: PyTorch and the v5
ResNet18 network are imported lazily inside :mod:`momia3.models.cellsift` only
when inference is actually executed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field, model_validator

__all__ = [
    "CellSiftParams",
    "CellSiftResult",
    "cellsift_filter",
    "cellsift_score",
]


class CellSiftParams(BaseModel):
    """Parameters of CellSift v5 microscopy quality assessment & filtering."""

    weights_path: str | None = Field(
        None,
        description=(
            "Explicit CellSift v5 .pth checkpoint path; None resolves "
            "MOMIA3_CELLSIFT_WEIGHTS or ~/.momia3/models/cellsift_v5_trained.pth"
        ),
    )
    patch_size: int = Field(
        224,
        ge=64,
        le=1024,
        description="Square patch tile size (v5 checkpoint was trained at 224)",
    )
    cover_edges: bool = Field(
        True,
        description=(
            "Add flush bottom/right edge patches when image size is not an exact "
            "multiple of patch_size so border cells are scored"
        ),
    )
    enable_bouncer: bool = Field(
        False,
        description=(
            "Enable Gate 1 traditional CV pre-filter (requires DAPI channel; "
            "disabled by default in v4/v5 to avoid rejecting dim-signal regions)"
        ),
    )
    threshold_high: float = Field(
        0.30,
        ge=0.0,
        le=1.0,
        description="Upper defect-score cutoff for HIGH quality (score < threshold_high)",
    )
    threshold_low: float = Field(
        0.60,
        ge=0.0,
        le=1.0,
        description="Lower defect-score cutoff for LOW quality (score >= threshold_low)",
    )
    filter_mode: Literal["keep_high", "keep_high_mid", "score_only"] = Field(
        "keep_high_mid",
        description=(
            "Filtering policy: 'keep_high' (score < threshold_high), "
            "'keep_high_mid' (score < threshold_low), or 'score_only' (retain all labels)"
        ),
    )
    cell_assign_mode: Literal["centroid", "overlap_mean"] = Field(
        "centroid",
        description=(
            "How patch defect scores map onto segmented cell instances: "
            "'centroid' (score at cell centroid) or 'overlap_mean' (pixel-averaged score)"
        ),
    )
    batch_size: int = Field(
        128,
        ge=1,
        le=512,
        description="Inference batch size for ResNet18 patch scoring",
    )
    device: str | None = Field(
        None,
        description="Torch device ('cuda', 'mps', 'cpu', or 'auto'); None auto-selects best available",
    )
    half: bool = Field(
        True,
        description="Enable CUDA FP16 autocast during GPU inference",
    )

    @model_validator(mode="after")
    def _validate_thresholds(self) -> "CellSiftParams":
        if self.threshold_high > self.threshold_low:
            raise ValueError(
                f"threshold_high ({self.threshold_high}) must be <= threshold_low ({self.threshold_low})"
            )
        return self


@dataclass
class CellSiftResult:
    """Structured output of CellSift v5 patch scoring and optional label filtering."""

    labels: np.ndarray
    pass_mask: np.ndarray
    score_map: np.ndarray
    patches: pl.DataFrame
    cells_qc: pl.DataFrame | None
    qc_table: pl.DataFrame
    summary: dict[str, Any]


def cellsift_score(
    image: np.ndarray,
    *,
    nilered: np.ndarray | None = None,
    dapi: np.ndarray | None = None,
    params: CellSiftParams | None = None,
    _infer_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> CellSiftResult:
    """Score a 2D microscopy field with CellSift v5 (no label filtering).

    Parameters
    ----------
    image : np.ndarray
        2D brightfield / phase-contrast reference channel (mapped to G channel).
    nilered : np.ndarray, optional
        2D membrane / AF594 fluorescence channel (mapped to R channel; zero-filled if omitted).
    dapi : np.ndarray, optional
        2D nucleoid / DAPI fluorescence channel (mapped to B channel; zero-filled if omitted).
    params : CellSiftParams, optional
        Quality assessment parameters.
    """
    cfg = params or CellSiftParams()
    from ..models.cellsift.scorer import CellSiftScorer

    scorer = CellSiftScorer(
        weights_path=cfg.weights_path,
        device=cfg.device,
        infer_fn=_infer_fn,
    )
    scored = scorer.score_frame(
        bright=image,
        nilered=nilered,
        dapi=dapi,
        patch_size=cfg.patch_size,
        cover_edges=cfg.cover_edges,
        enable_bouncer=cfg.enable_bouncer,
        threshold_high=cfg.threshold_high,
        threshold_low=cfg.threshold_low,
        filter_mode=cfg.filter_mode,
        batch_size=cfg.batch_size,
        half=cfg.half,
    )
    pass_mask = scored["pass_mask"]
    return CellSiftResult(
        labels=pass_mask.astype(np.uint32),
        pass_mask=pass_mask,
        score_map=scored["score_map"],
        patches=scored["patches"],
        cells_qc=None,
        qc_table=scored["patches"],
        summary=scored["summary"],
    )


def cellsift_filter(
    image: np.ndarray,
    *,
    labels: np.ndarray | None = None,
    nilered: np.ndarray | None = None,
    dapi: np.ndarray | None = None,
    params: CellSiftParams | None = None,
    _infer_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> CellSiftResult:
    """Run CellSift v5 quality scoring and optionally filter segmented ``labels``.

    When ``labels`` is supplied, each segmented cell instance is scored from the
    dense patch ``score_map`` and dropped if rejected by ``params.filter_mode``;
    ``result.qc_table`` contains per-cell quality scores and decisions.
    When ``labels`` is ``None``, ``result.labels`` is the binary patch pass mask
    (``uint32`` 0/1) and ``result.qc_table`` contains per-patch quality records.
    """
    cfg = params or CellSiftParams()
    base = cellsift_score(
        image,
        nilered=nilered,
        dapi=dapi,
        params=cfg,
        _infer_fn=_infer_fn,
    )
    if labels is None:
        return base

    from ..models.cellsift.scorer import filter_labels_with_scores

    filtered_labels, cells_qc, cell_summary = filter_labels_with_scores(
        labels,
        base.score_map,
        filter_mode=cfg.filter_mode,
        threshold_high=cfg.threshold_high,
        threshold_low=cfg.threshold_low,
        cell_assign_mode=cfg.cell_assign_mode,
    )
    merged_summary = dict(base.summary)
    merged_summary.update(cell_summary)
    return CellSiftResult(
        labels=filtered_labels,
        pass_mask=base.pass_mask,
        score_map=base.score_map,
        patches=base.patches,
        cells_qc=cells_qc,
        qc_table=cells_qc,
        summary=merged_summary,
    )
