"""Fast O(1) pixel-hit & local-bbox label editing primitives (Qt-free).

Supports the A-primary / B-assist cell editing workflow:
- O(1) mouse hit-testing (`pick_label_at`) on 2D/3D label arrays
- Local bounding-box slice edits (`delete_label`, `merge_labels`, `split_label_by_line`)
- Selective boundary contour extraction (`label_contour_points`) for B-assist
  vector highlight via ``ROIVispyOverlay`` without vectorizing thousands of cells.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from skimage import draw as ski_draw
from skimage import measure as ski_measure

__all__ = [
    "delete_label",
    "label_bbox",
    "label_contour_points",
    "merge_labels",
    "pick_label_at",
    "split_label_by_line",
]


def pick_label_at(labels: np.ndarray, y: float, x: float) -> int:
    """Return the instance label ID at pixel ``(y, x)``, or ``0`` if background/OOB."""
    arr = np.asarray(labels)
    if arr.ndim != 2 or arr.size == 0:
        return 0
    yi = int(round(float(y)))
    xi = int(round(float(x)))
    if not (0 <= yi < arr.shape[0] and 0 <= xi < arr.shape[1]):
        return 0
    return int(arr[yi, xi])


def label_bbox(
    labels: np.ndarray, cell_id: int, *, pad: int = 2
) -> tuple[int, int, int, int] | None:
    """Return padded ``(y0, y1, x0, x1)`` bounding box of ``cell_id``, or ``None``."""
    arr = np.asarray(labels)
    ys, xs = np.where(arr == int(cell_id))
    if ys.size == 0:
        return None
    p = max(0, int(pad))
    y0 = max(0, int(ys.min()) - p)
    y1 = min(arr.shape[0], int(ys.max()) + 1 + p)
    x0 = max(0, int(xs.min()) - p)
    x1 = min(arr.shape[1], int(xs.max()) + 1 + p)
    return y0, y1, x0, x1


def delete_label(labels: np.ndarray, cell_id: int) -> bool:
    """Erase ``cell_id`` in place inside its local bounding box."""
    cid = int(cell_id)
    if cid <= 0:
        return False
    bb = label_bbox(labels, cid, pad=0)
    if bb is None:
        return False
    y0, y1, x0, x1 = bb
    sub = labels[y0:y1, x0:x1]
    sub[sub == cid] = 0
    return True


def merge_labels(labels: np.ndarray, cell_ids: Sequence[int]) -> int | None:
    """Merge ``cell_ids[1:]`` into ``cell_ids[0]`` in place; returns target ID or ``None``."""
    ids = [int(c) for c in cell_ids if int(c) > 0]
    if len(ids) < 2:
        return None
    target = ids[0]
    for other in ids[1:]:
        if other == target:
            continue
        bb = label_bbox(labels, other, pad=0)
        if bb is None:
            continue
        y0, y1, x0, x1 = bb
        sub = labels[y0:y1, x0:x1]
        sub[sub == other] = target
    return target


def split_label_by_line(
    labels: np.ndarray,
    cell_id: int,
    p0_yx: tuple[float, float],
    p1_yx: tuple[float, float],
) -> int | None:
    """Split ``cell_id`` in place along segment ``p0_yx -> p1_yx`` inside its local bbox.

    Returns the newly assigned instance ID, or ``None`` if the cut did not split
    the instance into at least two components.
    """
    cid = int(cell_id)
    if cid <= 0:
        return None
    bb = label_bbox(labels, cid, pad=2)
    if bb is None:
        return None
    y0, y1, x0, x1 = bb
    sub = labels[y0:y1, x0:x1]
    mask = (sub == cid).copy()

    r0 = int(np.clip(round(float(p0_yx[0]) - y0), 0, mask.shape[0] - 1))
    c0 = int(np.clip(round(float(p0_yx[1]) - x0), 0, mask.shape[1] - 1))
    r1 = int(np.clip(round(float(p1_yx[0]) - y0), 0, mask.shape[0] - 1))
    c1 = int(np.clip(round(float(p1_yx[1]) - x0), 0, mask.shape[1] - 1))
    rr, cc = ski_draw.line(r0, c0, r1, c1)
    # 4-connected cut requires thickness >= 1 with diagonal neighbors suppressed cleanly
    cut = np.zeros_like(mask, dtype=bool)
    cut[rr, cc] = True
    # Zero cut pixels inside cell mask and label 4-connected components
    remaining = mask & ~cut
    cc_lbl = ski_measure.label(remaining, connectivity=1)
    unique_ids, counts = np.unique(cc_lbl, return_counts=True)
    fg_pairs = sorted(
        [(int(u), int(cnt)) for u, cnt in zip(unique_ids, counts) if u > 0],
        key=lambda x: -x[1],
    )
    if len(fg_pairs) < 2:
        return None

    new_id = int(labels.max()) + 1
    primary_cc = fg_pairs[0][0]
    secondary_cc = fg_pairs[1][0]
    # Clear original cell pixels inside bbox, then write primary & split pieces
    sub[mask] = 0
    sub[cc_lbl == primary_cc] = cid
    sub[cc_lbl == secondary_cc] = new_id
    # Assign any tiny remaining fragments to new_id if > 2 pieces
    for extra_cc, _ in fg_pairs[2:]:
        sub[cc_lbl == extra_cc] = new_id
    return new_id


def label_contour_points(
    labels: np.ndarray, cell_id: int
) -> np.ndarray | None:
    """Extract primary outer boundary ``(N, 2)`` ``(y, x)`` for B-assist vector highlight."""
    cid = int(cell_id)
    if cid <= 0:
        return None
    bb = label_bbox(labels, cid, pad=2)
    if bb is None:
        return None
    y0, y1, x0, x1 = bb
    mask = (labels[y0:y1, x0:x1] == cid).astype(np.float32)
    contours = ski_measure.find_contours(mask, level=0.5)
    if not contours:
        return None
    longest = max(contours, key=len)
    pts = np.asarray(longest, dtype=np.float32)
    pts[:, 0] += float(y0)
    pts[:, 1] += float(x0)
    return pts
