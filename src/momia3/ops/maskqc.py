"""Mask QC for instance label images and stacks."""

from __future__ import annotations

import numpy as np

__all__ = ["mask_qc"]


def mask_qc(labels, min_area=10.0, max_area=None, border_width=1, max_listed=20):
    """Return a JSON-friendly QC report for a 2-D label image or 3-D stack."""
    if min_area < 0:
        raise ValueError("min_area must be >= 0")
    if max_area is not None and max_area < min_area:
        raise ValueError("max_area must be >= min_area")
    if border_width < 1:
        raise ValueError("border_width must be >= 1")
    arr = np.asarray(labels)
    if arr.ndim == 2:
        stack = arr[None, ...]
    elif arr.ndim == 3:
        stack = arr
    else:
        raise ValueError(f"labels must be 2-D or 3-D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"labels must be an integer dtype, got {arr.dtype}")

    frames = []
    issues = []
    total_cells = 0
    for t in range(stack.shape[0]):
        frame = stack[t]
        h, w = frame.shape
        flat = frame.ravel()
        ids, counts = np.unique(flat[flat > 0], return_counts=True)
        n_cells = int(ids.size)
        total_cells += n_cells
        max_id = int(ids.max()) if n_cells else 0
        missing = []
        if n_cells:
            present = set(int(x) for x in ids.tolist())
            missing = [i for i in range(1, max_id + 1) if i not in present]
        bw = min(int(border_width), h, w)
        border_band = np.concatenate(
            [
                frame[:bw, :].ravel(),
                frame[-bw:, :].ravel(),
                frame[:, :bw].ravel(),
                frame[:, -bw:].ravel(),
            ]
        )
        border_ids = np.unique(border_band[border_band > 0])
        small = ids[counts < min_area] if n_cells else np.array([], dtype=ids.dtype)
        large = (
            ids[counts > max_area]
            if (max_area is not None and n_cells)
            else np.array([], dtype=ids.dtype)
        )
        frame_issues = []
        if n_cells == 0:
            frame_issues.append("empty_frame")
        if missing:
            frame_issues.append("non_contiguous_label_ids")
        if small.size:
            frame_issues.append("small_objects")
        if large.size:
            frame_issues.append("large_objects")
        if border_ids.size:
            frame_issues.append("border_touching_objects")
        issues.extend(f"frame_{t}:{issue}" for issue in frame_issues)
        frames.append(
            {
                "frame": int(t),
                "n_cells": n_cells,
                "empty": bool(n_cells == 0),
                "max_label_id": max_id,
                "missing_label_count": int(len(missing)),
                "missing_label_ids": missing[:max_listed],
                "border_object_count": int(border_ids.size),
                "border_label_ids": sorted(int(x) for x in border_ids.tolist())[:max_listed],
                "small_object_count": int(small.size),
                "small_label_ids": sorted(int(x) for x in small.tolist())[:max_listed],
                "large_object_count": int(large.size),
                "large_label_ids": sorted(int(x) for x in large.tolist())[:max_listed],
                "area_mean": float(counts.mean()) if n_cells else 0.0,
                "area_median": float(np.median(counts)) if n_cells else 0.0,
                "area_min": int(counts.min()) if n_cells else 0,
                "area_max": int(counts.max()) if n_cells else 0,
                "issues": frame_issues,
            }
        )
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_frames": int(stack.shape[0]),
        "total_cells": int(total_cells),
        "min_area": float(min_area),
        "max_area": None if max_area is None else float(max_area),
        "ok": not issues,
        "issues": issues,
        "frames": frames,
    }


def segmentation_gate(
    labels: np.ndarray,
    image: np.ndarray | None = None,
    *,
    pixel_microns: float = 0.065,
    min_area_um2: float = 0.12,
    max_area_mult: float = 2.8,
    min_solidity: float = 0.78,
    top_k: int = 5,
) -> dict[str, Any]:
    """Non-GT physics/morphology gate on a 2D instance-label frame.

    Flags fragmentation (area < ``min_area_um2``), under-segmented clumps
    (``solidity < min_solidity`` or area > ``max_area_mult * median``), and
    optional low-contrast false positives when ``image`` is supplied.
    Returns ``status``, ``metrics``, ``worst_cells``, and ``hint``.
    """
    from skimage import measure as ski_measure

    lbl = np.asarray(labels)
    if lbl.ndim == 3:
        lbl = lbl[0]
    if lbl.ndim != 2:
        raise ValueError(f"segmentation_gate expects 2D labels, got {lbl.shape}")

    px2 = float(pixel_microns) ** 2
    props = ski_measure.regionprops(lbl.astype(np.int32, copy=False))
    n_cells = len(props)
    if n_cells == 0:
        return {
            "gate": "segmentation",
            "status": "fail",
            "metrics": {"n_cells": 0, "frac_small": 0.0, "frac_clumped": 0.0},
            "worst_cells": [],
            "hint": "Zero cells detected: check threshold polarity or contrast.",
        }

    areas_um2 = np.array([float(p.area) * px2 for p in props], dtype=np.float64)
    med_area = float(np.median(areas_um2))
    flagged: list[dict[str, Any]] = []
    n_small = 0
    n_clumped = 0

    for p, area_um2 in zip(props, areas_um2):
        sol = float(p.solidity)
        reasons: list[str] = []
        severity = 0.0
        if area_um2 < float(min_area_um2):
            n_small += 1
            reasons.append("small_fragment")
            severity += (float(min_area_um2) - area_um2) / max(float(min_area_um2), 1e-6)
        if sol < float(min_solidity):
            n_clumped += 1
            reasons.append("low_solidity_clump")
            severity += (float(min_solidity) - sol) * 4.0
        elif med_area > 0 and area_um2 > float(max_area_mult) * med_area:
            n_clumped += 1
            reasons.append("oversized_clump")
            severity += (area_um2 / med_area) - float(max_area_mult)
        if reasons:
            y0, x0, y1, x1 = (int(v) for v in p.bbox)
            flagged.append(
                {
                    "label": int(p.label),
                    "bbox_yxyx": [y0, y1, x0, x1],
                    "area_um2": round(area_um2, 4),
                    "solidity": round(sol, 3),
                    "reasons": reasons,
                    "severity": round(severity, 3),
                }
            )

    if image is not None:
        img = np.asarray(image, dtype=np.float32)
        if img.ndim == 2 and img.shape == lbl.shape:
            fg_med = float(np.median(img[lbl > 0])) if np.any(lbl > 0) else 0.0
            bg_med = float(np.median(img[lbl == 0])) if np.any(lbl == 0) else 0.0
            contrast = abs(fg_med - bg_med) / max(float(np.std(img)), 1e-6)
        else:
            contrast = None
    else:
        contrast = None

    flagged.sort(key=lambda r: -r["severity"])
    frac_small = n_small / n_cells
    frac_clumped = n_clumped / n_cells
    status = "pass"
    hints: list[str] = []
    if frac_small > 0.30 or frac_clumped > 0.30:
        status = "fail"
    elif frac_small > 0.12 or frac_clumped > 0.12:
        status = "warn"
    if frac_small > 0.12:
        hints.append("Increase min_size or smoothing to suppress debris.")
    if frac_clumped > 0.12:
        hints.append("Apply segment.declump or tune flow/mask threshold to split clumps.")
    if contrast is not None and contrast < 0.5:
        status = "warn" if status == "pass" else status
        hints.append("Low foreground/background contrast; verify polarity or normalization.")

    return {
        "gate": "segmentation",
        "status": status,
        "metrics": {
            "n_cells": n_cells,
            "area_median_um2": round(med_area, 4),
            "frac_small": round(frac_small, 4),
            "frac_clumped": round(frac_clumped, 4),
            "contrast_snr": round(contrast, 3) if contrast is not None else None,
        },
        "worst_cells": flagged[: max(1, int(top_k))],
        "hint": " ".join(hints) or "Segmentation looks clean.",
    }


def lineage_gate(
    cells_table: Any,
    edges_table: Any,
    *,
    max_jump_frac: float = 0.45,
    max_div_err: float = 0.25,
    top_k: int = 5,
) -> dict[str, Any]:
    """Non-GT temporal & division conservation gate on ``cells`` + ``edges`` tables."""
    import polars as pl

    cells = pl.from_arrow(cells_table) if not isinstance(cells_table, pl.DataFrame) else cells_table
    edges = pl.from_arrow(edges_table) if not isinstance(edges_table, pl.DataFrame) else edges_table

    if cells.height == 0 or edges.height == 0:
        return {
            "gate": "lineage",
            "status": "pass",
            "metrics": {"n_edges": int(edges.height), "n_anomalies": 0},
            "worst_events": [],
            "hint": "No lineage edges to validate.",
        }

    area_col = "area_um2" if "area_um2" in cells.columns else "area_px" if "area_px" in cells.columns else None
    if area_col is None or "cell_key" not in cells.columns:
        return {
            "gate": "lineage",
            "status": "pass",
            "metrics": {"n_edges": int(edges.height), "n_anomalies": 0},
            "worst_events": [],
            "hint": "Missing area/cell_key columns for conservation check.",
        }

    area_map = {int(r["cell_key"]): float(r[area_col]) for r in cells.select(["cell_key", area_col]).iter_rows(named=True) if r[area_col] is not None}
    anomalies: list[dict[str, Any]] = []
    div_children: dict[int, list[int]] = {}
    n_jumps = 0

    for row in edges.iter_rows(named=True):
        kind = str(row.get("edge_type") or row.get("kind") or "continue")
        src = row.get("src_cell_key") or row.get("parent_key")
        dst = row.get("dst_cell_key") or row.get("child_key")
        if src is None or dst is None:
            continue
        src_i, dst_i = int(src), int(dst)
        if kind in ("split", "division"):
            div_children.setdefault(src_i, []).append(dst_i)
            continue
        if kind == "continue" and src_i in area_map and dst_i in area_map and area_map[src_i] > 0:
            rel = abs(area_map[dst_i] - area_map[src_i]) / area_map[src_i]
            if rel > float(max_jump_frac):
                n_jumps += 1
                anomalies.append(
                    {
                        "kind": "area_jump",
                        "src_cell_key": src_i,
                        "dst_cell_key": dst_i,
                        "rel_error": round(rel, 3),
                    }
                )

    n_div_bad = 0
    for mom, kids in div_children.items():
        if mom not in area_map or area_map[mom] <= 0 or any(k not in area_map for k in kids):
            continue
        kid_sum = sum(area_map[k] for k in kids)
        rel = abs(kid_sum - area_map[mom]) / area_map[mom]
        if rel > float(max_div_err):
            n_div_bad += 1
            anomalies.append(
                {
                    "kind": "division_conservation",
                    "src_cell_key": mom,
                    "dst_cell_keys": kids,
                    "rel_error": round(rel, 3),
                }
            )

    anomalies.sort(key=lambda r: -r["rel_error"])
    n_edges = int(edges.height)
    frac_bad = len(anomalies) / max(1, n_edges)
    status = "fail" if frac_bad > 0.25 else "warn" if frac_bad > 0.08 else "pass"
    return {
        "gate": "lineage",
        "status": status,
        "metrics": {
            "n_edges": n_edges,
            "n_area_jumps": n_jumps,
            "n_division_errors": n_div_bad,
            "frac_anomalies": round(frac_bad, 4),
        },
        "worst_events": anomalies[: max(1, int(top_k))],
        "hint": (
            "Review flagged jump/division frames with cell editor (manual_fix)."
            if anomalies
            else "Lineage mass conservation looks clean."
        ),
    }
