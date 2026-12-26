"""Headless micro-benchmark for 500-2000+ cell single-cell interactive preview.

Compares legacy full-frame scan / full-buffer drag rebuild against the
optimized ``LabelBBoxCache`` + incremental local updates + lightweight draft
drag + local-bbox differential Undo/Redo + B-assist polygon rasterization.

Usage::

    python benchmarks/bench_cell_preview.py --counts 500 2000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from momia3.ops.label_edit import (
    LabelBBoxCache,
    LabelEditHistory,
    LabelPatch,
    delete_label,
    label_contour_points,
    merge_labels,
    pick_label_at,
    rasterize_polygon_to_label,
    split_label_by_line,
    union_bboxes,
)
from momia3.roi_geometry import ROIBuffer, synthetic_rois


def make_dense_label_frame(
    shape: tuple[int, int] = (2048, 2048),
    n_cells: int = 2000,
) -> tuple[np.ndarray, dict[int, tuple[int, int]]]:
    """Generate a synthetic 2D label image with ``n_cells`` rod-like instances."""
    h, w = shape
    labels = np.zeros((h, w), dtype=np.int32)
    cols = int(np.ceil(np.sqrt(n_cells)))
    rows = int(np.ceil(n_cells / cols))
    sy = h / (rows + 1)
    sx = w / (cols + 1)
    cid = 1
    centers: dict[int, tuple[int, int]] = {}
    for r in range(rows):
        for c in range(cols):
            if cid > n_cells:
                break
            cy = int((r + 1) * sy)
            cx = int((c + 1) * sx)
            y0, y1 = max(2, cy - 6), min(h - 2, cy + 7)
            x0, x1 = max(2, cx - 14), min(w - 2, cx + 15)
            labels[y0:y1, x0:x1] = cid
            centers[cid] = (cy, cx)
            cid += 1
    return labels, centers


def _summary_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(arr.mean()), 4),
    }


def _single_roi_draft_segments(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-move computation executed by optimized ROIOverlayController._drag_to."""
    loop = np.vstack([pts, pts[:1]])
    segs = np.stack([loop[:-1], loop[1:]], axis=1).astype(np.float32, copy=False)
    return segs, pts.astype(np.float32, copy=False)


def benchmark_scale(
    n_cells: int,
    *,
    shape: tuple[int, int] = (2048, 2048),
    n_ops: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Run before/after micro-benchmarks at ``n_cells`` on ``shape``."""
    lbl_base, centers = make_dense_label_frame(shape=shape, n_cells=n_cells)
    rng = np.random.default_rng(seed)
    sample_ids = [int(v) for v in rng.choice(list(centers.keys()), size=min(n_ops, n_cells), replace=False)]

    # One-time frame cache build cost
    t0 = time.perf_counter()
    cache_base = LabelBBoxCache(lbl_base)
    cache_build_ms = (time.perf_counter() - t0) * 1000.0

    # 1. Pick (O(1))
    t_pick: list[float] = []
    for cid in sample_ids:
        cy, cx = centers[cid]
        t0 = time.perf_counter()
        _ = pick_label_at(lbl_base, cy, cx)
        t_pick.append((time.perf_counter() - t0) * 1000.0)

    # 2. Hover / Selection contour extraction (before vs after)
    t_contour_old: list[float] = []
    t_contour_new: list[float] = []
    for cid in sample_ids:
        t0 = time.perf_counter()
        _ = label_contour_points(lbl_base, cid, cache=None)
        t_contour_old.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = label_contour_points(lbl_base, cid, cache=cache_base)
        t_contour_new.append((time.perf_counter() - t0) * 1000.0)

    # 3. Delete (before vs after)
    lbl_del_old = lbl_base.copy()
    t_del_old: list[float] = []
    for cid in sample_ids:
        t0 = time.perf_counter()
        delete_label(lbl_del_old, cid, cache=None)
        t_del_old.append((time.perf_counter() - t0) * 1000.0)

    lbl_del_new = lbl_base.copy()
    cache_del = LabelBBoxCache(lbl_del_new)
    t_del_new: list[float] = []
    for cid in sample_ids:
        t0 = time.perf_counter()
        delete_label(lbl_del_new, cid, cache=cache_del)
        t_del_new.append((time.perf_counter() - t0) * 1000.0)

    # 4. Merge (before vs after)
    n_pairs = len(sample_ids) // 2
    lbl_mrg_old = lbl_base.copy()
    t_mrg_old: list[float] = []
    for i in range(0, n_pairs * 2, 2):
        t0 = time.perf_counter()
        merge_labels(lbl_mrg_old, [sample_ids[i], sample_ids[i + 1]], cache=None)
        t_mrg_old.append((time.perf_counter() - t0) * 1000.0)

    lbl_mrg_new = lbl_base.copy()
    cache_mrg = LabelBBoxCache(lbl_mrg_new)
    t_mrg_new: list[float] = []
    for i in range(0, n_pairs * 2, 2):
        t0 = time.perf_counter()
        merge_labels(lbl_mrg_new, [sample_ids[i], sample_ids[i + 1]], cache=cache_mrg)
        t_mrg_new.append((time.perf_counter() - t0) * 1000.0)

    # 5. Split by line (before vs after)
    split_ids = sample_ids[: min(20, len(sample_ids))]
    lbl_spl_old = lbl_base.copy()
    t_spl_old: list[float] = []
    for cid in split_ids:
        cy, cx = centers[cid]
        t0 = time.perf_counter()
        split_label_by_line(lbl_spl_old, cid, (cy - 10, cx), (cy + 10, cx), cache=None)
        t_spl_old.append((time.perf_counter() - t0) * 1000.0)

    lbl_spl_new = lbl_base.copy()
    cache_spl = LabelBBoxCache(lbl_spl_new)
    hist = LabelEditHistory(max_entries=50)
    t_spl_new: list[float] = []
    for cid in split_ids:
        cy, cx = centers[cid]
        t0 = time.perf_counter()
        bb = cache_spl.bbox(cid, pad=2)
        assert bb is not None
        y0, y1, x0, x1 = bb
        before = lbl_spl_new[y0:y1, x0:x1].copy()
        nid = split_label_by_line(lbl_spl_new, cid, (cy - 10, cx), (cy + 10, cx), cache=cache_spl)
        if nid is not None:
            hist.record(
                LabelPatch(
                    bbox=bb,
                    before=before,
                    after=lbl_spl_new[y0:y1, x0:x1].copy(),
                    description="split",
                    affected_ids=(cid, nid),
                )
            )
        t_spl_new.append((time.perf_counter() - t0) * 1000.0)

    # 6. Local-bbox differential Undo + Redo
    t_undo: list[float] = []
    t_redo: list[float] = []
    while hist.can_undo:
        t0 = time.perf_counter()
        hist.undo(lbl_spl_new, cache=cache_spl)
        t_undo.append((time.perf_counter() - t0) * 1000.0)
    while hist.can_redo:
        t0 = time.perf_counter()
        hist.redo(lbl_spl_new, cache=cache_spl)
        t_redo.append((time.perf_counter() - t0) * 1000.0)

    # 7. B-assist polygon rasterize writeback
    lbl_rast = lbl_base.copy()
    cache_rast = LabelBBoxCache(lbl_rast)
    t_rast: list[float] = []
    for cid in split_ids:
        cy, cx = centers[cid]
        poly_yx = np.array(
            [[cy - 5, cx - 12], [cy - 5, cx + 12], [cy + 5, cx + 12], [cy + 5, cx - 12]],
            dtype=np.float32,
        )
        t0 = time.perf_counter()
        rasterize_polygon_to_label(lbl_rast, cid, poly_yx, coords_order="yx", cache=cache_rast)
        t_rast.append((time.perf_counter() - t0) * 1000.0)

    # 8. ROI vertex drag per mouse-move (full ROIBuffer.build vs single-ROI draft update)
    recs = synthetic_rois(float(shape[1]), float(shape[0]), count=n_cells, seed=7)
    buf = ROIBuffer()
    t_drag_old: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        buf.build(recs)
        t_drag_old.append((time.perf_counter() - t0) * 1000.0)

    sample_poly = next(r.points for r in recs if r.kind == "polygon").copy()
    t_drag_new: list[float] = []
    for step in range(60):
        moved = sample_poly.copy()
        moved[0] += (0.5 * step, -0.25 * step)
        t0 = time.perf_counter()
        _single_roi_draft_segments(moved)
        t_drag_new.append((time.perf_counter() - t0) * 1000.0)

    # 9. ROIBuffer fill mask filtering overhead
    mask_10pct = np.zeros(len(buf), dtype=bool)
    mask_10pct[: max(1, len(buf) // 10)] = True
    t_fill_filter: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        face_keep = mask_10pct[buf.fill_face_owners]
        _ = buf.fill_faces[face_keep]
        t_fill_filter.append((time.perf_counter() - t0) * 1000.0)

    def _pair(before_ms: list[float], after_ms: list[float]) -> dict[str, Any]:
        b = _summary_ms(before_ms)
        a = _summary_ms(after_ms)
        return {
            "before": b,
            "after": a,
            "speedup_p50": round(b["p50_ms"] / max(a["p50_ms"], 1e-6), 1),
        }

    return {
        "shape": list(shape),
        "n_cells": int(n_cells),
        "cache_build_once_ms": round(cache_build_ms, 3),
        "pick_label_at": _summary_ms(t_pick),
        "hover_contour": _pair(t_contour_old, t_contour_new),
        "delete_label": _pair(t_del_old, t_del_new),
        "merge_labels": _pair(t_mrg_old, t_mrg_new),
        "split_label_by_line": _pair(t_spl_old, t_spl_new),
        "roi_drag_per_move": _pair(t_drag_old, t_drag_new),
        "undo_local_diff": _summary_ms(t_undo),
        "redo_local_diff": _summary_ms(t_redo),
        "rasterize_writeback": _summary_ms(t_rast),
        "fill_mask_filter": _summary_ms(t_fill_filter),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark single-cell interactive preview at 500-2000+ cells")
    parser.add_argument("--counts", type=int, nargs="+", default=[500, 2000])
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    results = [benchmark_scale(n, shape=(args.size, args.size)) for n in args.counts]
    for r in results:
        print(f"\n=== {r['shape'][0]}x{r['shape'][1]} · N={r['n_cells']} cells (cache build once: {r['cache_build_once_ms']:.2f} ms) ===")
        for key in ("hover_contour", "delete_label", "merge_labels", "split_label_by_line", "roi_drag_per_move"):
            item = r[key]
            b, a = item["before"], item["after"]
            print(
                f"  {key:20s} | before p50={b['p50_ms']:7.3f}ms p95={b['p95_ms']:7.3f}ms"
                f" -> after p50={a['p50_ms']:6.3f}ms p95={a['p95_ms']:6.3f}ms ({item['speedup_p50']:6.1f}x)"
            )
        for key in ("pick_label_at", "undo_local_diff", "redo_local_diff", "rasterize_writeback", "fill_mask_filter"):
            m = r[key]
            print(f"  {key:20s} | p50={m['p50_ms']:6.3f}ms p95={m['p95_ms']:6.3f}ms")

    if args.output is not None:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
