"""CellSift v5 patch scoring, process-level model caching, and label filtering.

All PyTorch imports remain strictly lazy inside :meth:`CellSiftScorer._ensure_model`
and :meth:`CellSiftScorer.predict_rgba_batches`, allowing full headless unit
testing via dependency-injected ``infer_fn`` without requiring ``torch``.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import polars as pl

from .network import (
    Bouncer,
    add_edge_channel,
    load_cellsift_checkpoint,
    normalize_4channel_tensor,
    preprocess_patches_torch,
    resolve_device,
    robust_normalize,
)
from .weights import resolve_cellsift_weights

logger = logging.getLogger(__name__)

FilterMode = Literal["keep_high", "keep_high_mid", "score_only"]
CellAssignMode = Literal["centroid", "overlap_mean"]

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}

__all__ = [
    "CellAssignMode",
    "CellSiftScorer",
    "FilterMode",
    "build_patch_grid",
    "classify_quality_tier",
    "clear_model_cache",
    "filter_labels_with_scores",
    "is_score_accepted",
]


def clear_model_cache() -> None:
    """Evict all cached CellSift PyTorch models from process memory."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _get_cached_model(
    weights_path: str | Path | None, device: str | None
) -> tuple[Any, Any, str, dict[str, Any]]:
    resolved_path = resolve_cellsift_weights(weights_path)
    dev = resolve_device(device)
    key = (resolved_path, str(dev))
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            model, info = cached
            return model, dev, resolved_path, info
    # Load outside lock to avoid blocking unrelated threads, then double-check
    model, info = load_cellsift_checkpoint(resolved_path, dev)
    with _CACHE_LOCK:
        existing = _MODEL_CACHE.get(key)
        if existing is not None:
            return existing[0], dev, resolved_path, existing[1]
        _MODEL_CACHE[key] = (model, info)
    logger.info("Loaded CellSift v5 weights from %s onto %s", resolved_path, dev)
    return model, dev, resolved_path, info


def build_patch_grid(
    height: int,
    width: int,
    patch_size: int = 224,
    *,
    cover_edges: bool = True,
) -> list[tuple[int, int, int, int]]:
    """Generate ``(row, col, x, y)`` patch coordinates covering an image frame.

    When ``cover_edges=True`` and ``height`` or ``width`` is not an exact
    multiple of ``patch_size``, flush bottom/right tiles (anchored at
    ``height - patch_size`` / ``width - patch_size``) are appended so border
    cells are never left unscored.
    """
    ps = int(patch_size)
    if ps <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if height < ps or width < ps:
        raise ValueError(
            f"Image ({height}x{width}) is smaller than patch_size={ps}; pad first."
        )

    ys = list(range(0, height - ps + 1, ps))
    xs = list(range(0, width - ps + 1, ps))
    if cover_edges:
        last_y = height - ps
        if ys[-1] != last_y:
            ys.append(last_y)
        last_x = width - ps
        if xs[-1] != last_x:
            xs.append(last_x)

    grid: list[tuple[int, int, int, int]] = []
    for r_idx, y in enumerate(ys):
        for c_idx, x in enumerate(xs):
            grid.append((r_idx, c_idx, int(x), int(y)))
    return grid


def classify_quality_tier(
    score: float,
    *,
    threshold_high: float = 0.30,
    threshold_low: float = 0.60,
) -> str:
    """Map continuous defect score ``[0, 1]`` (lower=better) to ``HIGH/MID/LOW``."""
    if not np.isfinite(score):
        return "UNSCORED"
    if score < threshold_high:
        return "HIGH"
    if score < threshold_low:
        return "MID"
    return "LOW"


def is_score_accepted(
    score: float,
    *,
    filter_mode: FilterMode = "keep_high_mid",
    threshold_high: float = 0.30,
    threshold_low: float = 0.60,
) -> bool:
    """Evaluate acceptance decision for a defect score under ``filter_mode``."""
    if filter_mode == "score_only":
        return True
    if not np.isfinite(score):
        return False
    if filter_mode == "keep_high":
        return score < threshold_high
    return score < threshold_low


def _pad_to_min_size(arr: np.ndarray, min_h: int, min_w: int) -> np.ndarray:
    h, w = arr.shape
    pad_h = max(0, min_h - h)
    pad_w = max(0, min_w - w)
    if pad_h == 0 and pad_w == 0:
        return arr
    mode = "reflect" if (h > 1 and w > 1) else "edge"
    return np.pad(arr, ((0, pad_h), (0, pad_w)), mode=mode)


class CellSiftScorer:
    """High-level CellSift v5 inference engine with process-wide weight caching."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        device: str | None = None,
        bouncer_params: dict[str, Any] | None = None,
        infer_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.weights_path = None if weights_path is None else str(weights_path)
        self.device_spec = device
        self.bouncer_params = dict(bouncer_params or {})
        self._infer_fn = infer_fn
        self._model: Any = None
        self._device: Any = None
        self._resolved_path: str | None = None
        self._checkpoint_info: dict[str, Any] = {}

    def _ensure_model(self) -> tuple[Any, Any]:
        if self._model is None:
            model, dev, resolved, info = _get_cached_model(
                self.weights_path, self.device_spec
            )
            self._model = model
            self._device = dev
            self._resolved_path = resolved
            self._checkpoint_info = info
        return self._model, self._device

    def predict_rgba_batches(
        self,
        rgba_patches: list[np.ndarray] | np.ndarray,
        *,
        batch_size: int = 128,
        half: bool = True,
    ) -> np.ndarray:
        """Predict defect scores in ``[0, 1]`` for ``N`` RGBA ``(H, W, 4)`` uint8 patches."""
        if isinstance(rgba_patches, np.ndarray):
            arr = rgba_patches
            if arr.ndim == 3:
                arr = arr[np.newaxis, ...]
        else:
            if len(rgba_patches) == 0:
                return np.empty(0, dtype=np.float32)
            arr = np.stack(rgba_patches, axis=0)

        n_samples = int(arr.shape[0])
        if n_samples == 0:
            return np.empty(0, dtype=np.float32)

        if self._infer_fn is not None:
            scores = np.asarray(self._infer_fn(arr), dtype=np.float32).reshape(-1)
            if scores.shape[0] != n_samples:
                raise ValueError(
                    f"infer_fn returned {scores.shape[0]} scores for {n_samples} patches"
                )
            return scores

        import torch

        model, device = self._ensure_model()
        bs = max(1, int(batch_size))
        use_amp = bool(half) and device.type == "cuda"
        chunks: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, n_samples, bs):
                batch_np = arr[start : start + bs]
                # (B, H, W, 4) uint8 -> (B, 4, H, W) float32 in [0, 1]
                x = (
                    torch.from_numpy(np.ascontiguousarray(batch_np))
                    .permute(0, 3, 1, 2)
                    .float()
                    .div_(255.0)
                    .to(device, non_blocking=(device.type == "cuda"))
                )
                x = normalize_4channel_tensor(x)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = model(x)
                else:
                    out = model(x)
                # Always reshape(-1) so batch_size==1 never collapses to 0-D scalar
                chunks.append(out.float().reshape(-1).detach().cpu().numpy())

        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    def predict_normalized_tensor(
        self,
        x_tensor: Any,
        *,
        batch_size: int = 128,
        half: bool = True,
    ) -> np.ndarray:
        """Predict defect scores from an already-normalized ``(N, 4, H, W)`` tensor on device."""
        n_samples = int(x_tensor.shape[0])
        if n_samples == 0:
            return np.empty(0, dtype=np.float32)

        import torch

        model, device = self._ensure_model()
        bs = max(1, int(batch_size))
        use_amp = bool(half) and device.type == "cuda"
        chunks: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, n_samples, bs):
                xb = x_tensor[start : start + bs]
                if xb.device != device:
                    xb = xb.to(device, non_blocking=(device.type == "cuda"))
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = model(xb)
                else:
                    out = model(xb)
                chunks.append(out.float().reshape(-1).detach().cpu().numpy())

        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    def score_frame(
        self,
        bright: np.ndarray,
        nilered: np.ndarray | None = None,
        dapi: np.ndarray | None = None,
        *,
        patch_size: int = 224,
        cover_edges: bool = True,
        enable_bouncer: bool = False,
        threshold_high: float = 0.30,
        threshold_low: float = 0.60,
        filter_mode: FilterMode = "keep_high_mid",
        batch_size: int = 128,
        half: bool = True,
    ) -> dict[str, Any]:
        """Score a 2D microscopy field across a grid of ``patch_size`` tiles.

        Missing ``nilered`` (R) or ``dapi`` (B) channels are zero-filled to take
        advantage of CellSift v5's ``RandomChannelDropout`` robustness while
        recording ``missing_channels`` in the returned summary.
        """
        img_bright = np.asarray(bright)
        if img_bright.ndim != 2:
            raise ValueError(f"bright must be 2D, got shape {img_bright.shape}")
        orig_h, orig_w = int(img_bright.shape[0]), int(img_bright.shape[1])

        missing_channels: list[str] = []
        if nilered is None:
            img_nilered = np.zeros((orig_h, orig_w), dtype=img_bright.dtype)
            missing_channels.append("nilered")
        else:
            img_nilered = np.asarray(nilered)
            if img_nilered.shape != (orig_h, orig_w):
                raise ValueError(
                    f"nilered shape {img_nilered.shape} does not match bright {(orig_h, orig_w)}"
                )

        if dapi is None:
            img_dapi = np.zeros((orig_h, orig_w), dtype=img_bright.dtype)
            missing_channels.append("dapi")
        else:
            img_dapi = np.asarray(dapi)
            if img_dapi.shape != (orig_h, orig_w):
                raise ValueError(
                    f"dapi shape {img_dapi.shape} does not match bright {(orig_h, orig_w)}"
                )

        ps = int(patch_size)
        padded_roi = (orig_h < ps) or (orig_w < ps)
        work_bright = _pad_to_min_size(img_bright, ps, ps) if padded_roi else img_bright
        work_nilered = _pad_to_min_size(img_nilered, ps, ps) if padded_roi else img_nilered
        work_dapi = _pad_to_min_size(img_dapi, ps, ps) if padded_roi else img_dapi
        work_h, work_w = work_bright.shape

        grid = build_patch_grid(work_h, work_w, ps, cover_edges=cover_edges)
        use_bouncer = bool(enable_bouncer) and (dapi is not None)
        bouncer = Bouncer(**self.bouncer_params) if use_bouncer else None

        expert_indices: list[int] = []
        expert_coords: list[tuple[int, int]] = []
        gate1_statuses: list[str] = []
        gate1_edges: list[float] = []

        if bouncer is not None:
            for idx, (_r, _c, x, y) in enumerate(grid):
                pb = work_bright[y : y + ps, x : x + ps]
                pd = work_dapi[y : y + ps, x : x + ps]
                passed, edge_val = bouncer.evaluate(pd, pb, patch_size=ps)
                gate1_statuses.append("Pass" if passed else "Fail")
                gate1_edges.append(float(edge_val))
                if passed:
                    expert_indices.append(idx)
                    expert_coords.append((x, y))
        else:
            n_grid = len(grid)
            gate1_statuses = ["Skip"] * n_grid
            gate1_edges = [0.0] * n_grid
            expert_indices = list(range(n_grid))
            expert_coords = [(x, y) for (_r, _c, x, y) in grid]

        preprocess_backend = "cpu_numpy"
        can_use_gpu_direct = (
            self._infer_fn is None
            and type(self).predict_rgba_batches is _ORIG_PREDICT_RGBA_BATCHES
        )
        if not expert_coords:
            expert_scores = np.empty(0, dtype=np.float32)
        elif can_use_gpu_direct:
            _model, dev = self._ensure_model()
            if dev.type == "cuda":
                preprocess_backend = "gpu_torch"
                x_gpu = preprocess_patches_torch(
                    work_bright,
                    work_nilered if nilered is not None else None,
                    work_dapi if dapi is not None else None,
                    expert_coords,
                    patch_size=ps,
                    device=dev,
                )
                expert_scores = self.predict_normalized_tensor(
                    x_gpu, batch_size=batch_size, half=half
                )
                del x_gpu
            else:
                rgba_for_expert: list[np.ndarray] = []
                zeros_u8 = np.zeros((ps, ps), dtype=np.uint8)
                for x, y in expert_coords:
                    pb = work_bright[y : y + ps, x : x + ps]
                    norm_r = (
                        robust_normalize(work_nilered[y : y + ps, x : x + ps], 0.05, 99.5)
                        if nilered is not None
                        else zeros_u8
                    )
                    norm_g = robust_normalize(pb, 0.05, 99.5)
                    norm_b = (
                        robust_normalize(work_dapi[y : y + ps, x : x + ps], 0.05, 99.5)
                        if dapi is not None
                        else zeros_u8
                    )
                    rgb = np.stack([norm_r, norm_g, norm_b], axis=2)
                    rgba_for_expert.append(add_edge_channel(rgb))
                expert_scores = self.predict_rgba_batches(
                    rgba_for_expert, batch_size=batch_size, half=half
                )
        else:
            rgba_for_expert = []
            zeros_u8 = np.zeros((ps, ps), dtype=np.uint8)
            for x, y in expert_coords:
                pb = work_bright[y : y + ps, x : x + ps]
                norm_r = (
                    robust_normalize(work_nilered[y : y + ps, x : x + ps], 0.05, 99.5)
                    if nilered is not None
                    else zeros_u8
                )
                norm_g = robust_normalize(pb, 0.05, 99.5)
                norm_b = (
                    robust_normalize(work_dapi[y : y + ps, x : x + ps], 0.05, 99.5)
                    if dapi is not None
                    else zeros_u8
                )
                rgb = np.stack([norm_r, norm_g, norm_b], axis=2)
                rgba_for_expert.append(add_edge_channel(rgb))
            expert_scores = self.predict_rgba_batches(
                rgba_for_expert, batch_size=batch_size, half=half
            )

        # Assemble per-patch table & dense pixel-level score map
        patch_scores = np.ones(len(grid), dtype=np.float32)
        if expert_indices:
            patch_scores[np.asarray(expert_indices, dtype=np.intp)] = expert_scores

        score_sum = np.zeros((work_h, work_w), dtype=np.float32)
        score_cnt = np.zeros((work_h, work_w), dtype=np.uint8)

        records: list[dict[str, Any]] = []
        n_high = 0
        n_mid = 0
        n_low = 0
        n_accepted = 0
        n_g1_pass = 0
        n_g1_fail = 0

        for idx, (r_idx, c_idx, x, y) in enumerate(grid):
            g1_st = gate1_statuses[idx]
            if g1_st == "Pass":
                n_g1_pass += 1
            elif g1_st == "Fail":
                n_g1_fail += 1

            sc = float(patch_scores[idx])
            tier = classify_quality_tier(
                sc, threshold_high=threshold_high, threshold_low=threshold_low
            )
            if tier == "HIGH":
                n_high += 1
            elif tier == "MID":
                n_mid += 1
            else:
                n_low += 1

            acc = is_score_accepted(
                sc,
                filter_mode=filter_mode,
                threshold_high=threshold_high,
                threshold_low=threshold_low,
            )
            if g1_st == "Fail" and filter_mode != "score_only":
                acc = False
            if acc:
                n_accepted += 1

            score_sum[y : y + ps, x : x + ps] += sc
            score_cnt[y : y + ps, x : x + ps] += 1

            records.append(
                {
                    "patch_id": idx,
                    "row": r_idx,
                    "col": c_idx,
                    "x": x,
                    "y": y,
                    "patch_size": ps,
                    "gate1_status": g1_st,
                    "gate1_dog_edge": gate1_edges[idx],
                    "cellsift_score": sc,
                    "cellsift_tier": tier,
                    "cellsift_accepted": acc,
                }
            )

        all_covered = bool(cover_edges)
        if all_covered:
            # Every pixel has score_cnt >= 1; only edge-overlap strips need division
            np.divide(score_sum, score_cnt, out=score_sum, where=score_cnt > 1)
            score_map = score_sum[:orig_h, :orig_w]
            if filter_mode == "score_only":
                pass_mask = np.ones((orig_h, orig_w), dtype=bool)
            elif n_accepted == 0:
                pass_mask = np.zeros((orig_h, orig_w), dtype=bool)
            elif filter_mode == "keep_high":
                pass_mask = score_map < threshold_high
            else:
                pass_mask = score_map < threshold_low
        else:
            np.divide(score_sum, score_cnt, out=score_sum, where=score_cnt > 1)
            score_sum[score_cnt == 0] = np.nan
            score_map = score_sum[:orig_h, :orig_w]
            if filter_mode == "score_only":
                pass_mask = np.isfinite(score_map)
            elif n_accepted == 0:
                pass_mask = np.zeros((orig_h, orig_w), dtype=bool)
            elif filter_mode == "keep_high":
                pass_mask = np.isfinite(score_map) & (score_map < threshold_high)
            else:
                pass_mask = np.isfinite(score_map) & (score_map < threshold_low)

        patches_df = pl.DataFrame(
            records,
            schema={
                "patch_id": pl.Int32,
                "row": pl.Int32,
                "col": pl.Int32,
                "x": pl.Int32,
                "y": pl.Int32,
                "patch_size": pl.Int32,
                "gate1_status": pl.Utf8,
                "gate1_dog_edge": pl.Float32,
                "cellsift_score": pl.Float32,
                "cellsift_tier": pl.Utf8,
                "cellsift_accepted": pl.Boolean,
            },
        )

        n_patches = len(grid)
        summary: dict[str, Any] = {
            "n_patches": n_patches,
            "gate1_enabled": use_bouncer,
            "gate1_passed": n_g1_pass,
            "gate1_failed": n_g1_fail,
            "n_high": n_high,
            "n_mid": n_mid,
            "n_low": n_low,
            "n_accepted": n_accepted,
            "frac_high": float(n_high / max(1, n_patches)),
            "frac_pass": float(n_accepted / max(1, n_patches)),
            "mean_score": float(np.mean(patch_scores)) if n_patches else float("nan"),
            "median_score": float(np.median(patch_scores)) if n_patches else float("nan"),
            "missing_channels": missing_channels,
            "padded_roi": padded_roi,
            "cover_edges": bool(cover_edges),
            "preprocess_backend": preprocess_backend,
            "device": str(self._device) if self._device is not None else ("mock" if self._infer_fn is not None else str(self.device_spec or "auto")),
            "weights_path": self._resolved_path or self.weights_path or "",
        }
        return {
            "patches": patches_df,
            "score_map": score_map,
            "pass_mask": pass_mask,
            "summary": summary,
        }


_ORIG_PREDICT_RGBA_BATCHES = CellSiftScorer.predict_rgba_batches


def filter_labels_with_scores(
    labels: np.ndarray,
    score_map: np.ndarray,
    *,
    filter_mode: FilterMode = "keep_high_mid",
    threshold_high: float = 0.30,
    threshold_low: float = 0.60,
    cell_assign_mode: CellAssignMode = "centroid",
) -> tuple[np.ndarray, pl.DataFrame, dict[str, Any]]:
    """Map dense patch ``score_map`` onto segmented ``labels`` and filter low-quality cells.

    Returns ``(filtered_labels, cells_qc_df, cell_summary)``.
    """
    lbl = np.asarray(labels)
    if lbl.ndim != 2:
        raise ValueError(f"labels must be 2D, got shape {lbl.shape}")
    if not np.issubdtype(lbl.dtype, np.integer):
        raise ValueError(f"labels must be an integer dtype, got {lbl.dtype}")
    smap = np.asarray(score_map, dtype=np.float32)
    if smap.shape != lbl.shape:
        raise ValueError(
            f"score_map shape {smap.shape} does not match labels shape {lbl.shape}"
        )

    max_id = int(lbl.max()) if lbl.size else 0
    empty_schema = {
        "label": pl.Int32,
        "centroid_y": pl.Float32,
        "centroid_x": pl.Float32,
        "area_px": pl.Int32,
        "cellsift_score": pl.Float32,
        "cellsift_tier": pl.Utf8,
        "cellsift_accepted": pl.Boolean,
    }
    if max_id == 0:
        return (
            lbl.copy(),
            pl.DataFrame(schema=empty_schema),
            {
                "n_cells_raw": 0,
                "n_cells_kept": 0,
                "n_cells_dropped": 0,
                "cell_keep_frac": 1.0,
            },
        )

    flat_lbl = lbl.ravel()
    nz_idx = np.flatnonzero(flat_lbl)
    if nz_idx.size == 0:
        return (
            lbl.copy(),
            pl.DataFrame(schema=empty_schema),
            {
                "n_cells_raw": 0,
                "n_cells_kept": 0,
                "n_cells_dropped": 0,
                "cell_keep_frac": 1.0,
            },
        )
    nz_lbl = flat_lbl[nz_idx]
    counts = np.bincount(nz_lbl, minlength=max_id + 1)
    present_ids = np.flatnonzero(counts[1:]) + 1
    n_cells = int(present_ids.size)
    areas = counts[present_ids].astype(np.int32)

    h, w = lbl.shape
    ys_nz, xs_nz = np.divmod(nz_idx, w)
    sum_y = np.bincount(nz_lbl, weights=ys_nz.astype(np.float64), minlength=max_id + 1)
    sum_x = np.bincount(nz_lbl, weights=xs_nz.astype(np.float64), minlength=max_id + 1)
    cy = (sum_y[present_ids] / counts[present_ids]).astype(np.float32)
    cx = (sum_x[present_ids] / counts[present_ids]).astype(np.float32)

    if cell_assign_mode == "centroid":
        iy = np.clip(np.rint(cy).astype(np.intp), 0, h - 1)
        ix = np.clip(np.rint(cx).astype(np.intp), 0, w - 1)
        cell_scores = smap[iy, ix].astype(np.float32)
    elif cell_assign_mode == "overlap_mean":
        finite = np.isfinite(smap)
        valid_lbl = np.where(finite, lbl, 0).ravel()
        valid_cnt = np.bincount(valid_lbl, minlength=max_id + 1)
        valid_sum = np.bincount(
            valid_lbl,
            weights=np.where(finite, smap, 0.0).ravel(),
            minlength=max_id + 1,
        )
        vc = valid_cnt[present_ids]
        vs = valid_sum[present_ids]
        cell_scores = np.where(vc > 0, vs / np.maximum(vc, 1), np.nan).astype(np.float32)
    else:
        raise ValueError(f"Unsupported cell_assign_mode: {cell_assign_mode!r}")

    tiers: list[str] = []
    accepted: list[bool] = []
    for sc in cell_scores.tolist():
        tiers.append(
            classify_quality_tier(
                sc, threshold_high=threshold_high, threshold_low=threshold_low
            )
        )
        accepted.append(
            is_score_accepted(
                sc,
                filter_mode=filter_mode,
                threshold_high=threshold_high,
                threshold_low=threshold_low,
            )
        )

    acc_arr = np.asarray(accepted, dtype=bool)
    if filter_mode == "score_only":
        filtered = lbl.copy()
        n_kept = n_cells
    else:
        lut = np.zeros(max_id + 1, dtype=lbl.dtype)
        kept_ids = present_ids[acc_arr]
        lut[kept_ids] = kept_ids.astype(lbl.dtype)
        filtered = lut[lbl]
        n_kept = int(kept_ids.size)

    cells_qc_df = pl.DataFrame(
        {
            "label": present_ids.astype(np.int32),
            "centroid_y": cy,
            "centroid_x": cx,
            "area_px": areas,
            "cellsift_score": cell_scores,
            "cellsift_tier": tiers,
            "cellsift_accepted": accepted,
        },
        schema=empty_schema,
    )

    cell_summary = {
        "n_cells_raw": n_cells,
        "n_cells_kept": n_kept,
        "n_cells_dropped": n_cells - n_kept,
        "cell_keep_frac": float(n_kept / max(1, n_cells)),
    }
    return filtered, cells_qc_df, cell_summary
