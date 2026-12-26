"""Fast O(1) pixel-hit, cached local-bbox label editing, differential Undo/Redo,
and B-assist polygon rasterization primitives (Qt-free).

Supports the A-primary / B-assist single-cell interactive editing workflow:
- O(1) mouse hit-testing (:func:`pick_label_at`) on 2D label arrays
- Frame-level :class:`LabelBBoxCache` built in a single C-level
  ``scipy.ndimage.find_objects`` pass and maintained incrementally on local
  edits, eliminating full-frame scans on hover, click, delete, merge, and split
- Local bounding-box slice edits (:func:`delete_label`, :func:`merge_labels`,
  :func:`split_label_by_line`) and B-assist contour rasterization writeback
  (:func:`rasterize_polygon_to_label`)
- Local-bbox differential Undo/Redo (:class:`LabelPatch`, :class:`LabelEditHistory`)
- Selective boundary contour extraction (:func:`label_contour_points`) for
  lightweight hover/selection/B-assist vector highlight via ``ROIVispyOverlay``
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import numpy as np
from scipy import ndimage
from skimage import draw as ski_draw
from skimage import measure as ski_measure

__all__ = [
    "LabelBBoxCache",
    "LabelEditHistory",
    "LabelPatch",
    "delete_label",
    "label_bbox",
    "label_contour_points",
    "merge_labels",
    "pick_label_at",
    "rasterize_polygon_to_label",
    "split_label_by_line",
    "union_bboxes",
]


def _clip_bbox(
    bbox: tuple[int, int, int, int],
    shape: tuple[int, int],
    pad: int = 0,
) -> tuple[int, int, int, int]:
    y0, y1, x0, x1 = bbox
    p = max(0, int(pad))
    h, w = int(shape[0]), int(shape[1])
    return (
        max(0, int(y0) - p),
        min(h, int(y1) + p),
        max(0, int(x0) - p),
        min(w, int(x1) + p),
    )


def union_bboxes(
    bboxes: Iterable[tuple[int, int, int, int] | None],
    *,
    shape: tuple[int, int] | None = None,
    pad: int = 0,
) -> tuple[int, int, int, int] | None:
    """Return the enclosing ``(y0, y1, x0, x1)`` bounding box of ``bboxes``."""
    valid = [b for b in bboxes if b is not None]
    if not valid:
        return None
    y0 = min(b[0] for b in valid)
    y1 = max(b[1] for b in valid)
    x0 = min(b[2] for b in valid)
    x1 = max(b[3] for b in valid)
    if shape is not None:
        return _clip_bbox((y0, y1, x0, x1), shape, pad=pad)
    p = max(0, int(pad))
    return (max(0, y0 - p), y1 + p, max(0, x0 - p), x1 + p)


class LabelBBoxCache:
    """Per-frame tight bounding-box index + ``max_id`` tracker for 2D labels.

    Replaces repeated O(H*W) ``np.where(labels == cid)`` and ``labels.max()``
    scans with O(1) dictionary lookups and strictly local incremental updates.
    """

    def __init__(self, labels: np.ndarray | None = None) -> None:
        self._bboxes: dict[int, tuple[int, int, int, int]] = {}
        self.max_id: int = 0
        self.shape: tuple[int, int] = (0, 0)
        if labels is not None:
            self.rebuild(labels)

    def rebuild(self, labels: np.ndarray) -> "LabelBBoxCache":
        """Build tight bounding boxes for all positive IDs in one C pass."""
        arr = np.asarray(labels)
        self._bboxes.clear()
        if arr.ndim != 2 or arr.size == 0:
            self.shape = (0, 0)
            self.max_id = 0
            return self
        self.shape = (int(arr.shape[0]), int(arr.shape[1]))
        if not np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.int32, copy=False)
        slices = ndimage.find_objects(arr)
        self.max_id = len(slices)
        for cid, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            self._bboxes[cid] = (
                int(sl[0].start),
                int(sl[0].stop),
                int(sl[1].start),
                int(sl[1].stop),
            )
        return self

    def __len__(self) -> int:
        return len(self._bboxes)

    def __contains__(self, cell_id: object) -> bool:
        try:
            return int(cell_id) in self._bboxes  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False

    def cell_ids(self) -> list[int]:
        return sorted(self._bboxes.keys())

    def bbox(
        self, cell_id: int, *, pad: int = 0
    ) -> tuple[int, int, int, int] | None:
        """O(1) padded bounding-box lookup for ``cell_id``."""
        raw = self._bboxes.get(int(cell_id))
        if raw is None:
            return None
        if pad <= 0:
            return raw
        return _clip_bbox(raw, self.shape, pad=pad)

    def set_bbox(
        self, cell_id: int, bbox: tuple[int, int, int, int] | None
    ) -> None:
        cid = int(cell_id)
        if cid <= 0:
            return
        if bbox is None:
            self._bboxes.pop(cid, None)
            return
        self._bboxes[cid] = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        if cid > self.max_id:
            self.max_id = cid

    def remove(self, cell_id: int) -> None:
        self._bboxes.pop(int(cell_id), None)

    def allocate_id(self) -> int:
        """Allocate a fresh unused instance ID in O(1) without scanning ``labels.max()``."""
        self.max_id += 1
        return self.max_id

    def update_after_merge(self, target_id: int, other_ids: Sequence[int]) -> None:
        """O(k) bbox union when ``other_ids`` are merged into ``target_id``."""
        tid = int(target_id)
        boxes = [self._bboxes.get(tid)]
        for oid in other_ids:
            o = int(oid)
            if o == tid:
                continue
            b = self._bboxes.pop(o, None)
            if b is not None:
                boxes.append(b)
        merged = union_bboxes(boxes)
        if merged is not None:
            self.set_bbox(tid, merged)

    def update_from_local_region(
        self,
        labels: np.ndarray,
        region_bbox: tuple[int, int, int, int],
        affected_ids: Sequence[int] | None = None,
    ) -> None:
        """Incrementally recompute tight bboxes only for ``affected_ids`` locally.

        If ``affected_ids`` is ``None``, inspects the positive IDs present inside
        ``region_bbox``. For any ID whose prior bbox extended beyond
        ``region_bbox``, scans only ``union(old_bbox, region_bbox)`` — never the
        full frame.
        """
        arr = np.asarray(labels)
        if arr.ndim != 2 or arr.size == 0:
            return
        self.shape = (int(arr.shape[0]), int(arr.shape[1]))
        ry0, ry1, rx0, rx1 = _clip_bbox(region_bbox, self.shape, pad=0)
        if ry1 <= ry0 or rx1 <= rx0:
            return

        if affected_ids is None:
            sub = arr[ry0:ry1, rx0:rx1]
            ids = [int(v) for v in np.unique(sub) if int(v) > 0]
        else:
            ids = sorted({int(v) for v in affected_ids if int(v) > 0})

        for cid in ids:
            old = self._bboxes.get(cid)
            search = (
                union_bboxes((old, (ry0, ry1, rx0, rx1)), shape=self.shape)
                if old is not None
                else (ry0, ry1, rx0, rx1)
            )
            assert search is not None
            sy0, sy1, sx0, sx1 = search
            ys, xs = np.where(arr[sy0:sy1, sx0:sx1] == cid)
            if ys.size == 0:
                self._bboxes.pop(cid, None)
            else:
                self.set_bbox(
                    cid,
                    (
                        sy0 + int(ys.min()),
                        sy0 + int(ys.max()) + 1,
                        sx0 + int(xs.min()),
                        sx0 + int(xs.max()) + 1,
                    ),
                )


@dataclass(frozen=True)
class LabelPatch:
    """Differential local-bbox patch for memory-efficient Undo/Redo."""

    bbox: tuple[int, int, int, int]
    before: np.ndarray
    after: np.ndarray
    description: str
    selected_before: tuple[int, ...] = ()
    selected_after: tuple[int, ...] = ()
    affected_ids: tuple[int, ...] = ()


class LabelEditHistory:
    """Bounded Undo/Redo stack storing only tight local-bbox label diffs."""

    def __init__(self, max_entries: int = 50) -> None:
        self.max_entries = max(1, int(max_entries))
        self._undo: deque[LabelPatch] = deque(maxlen=self.max_entries)
        self._redo: list[LabelPatch] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def __len__(self) -> int:
        return len(self._undo)

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def record(self, patch: LabelPatch) -> None:
        """Push a new committed local-bbox edit and invalidate the redo branch."""
        self._undo.append(patch)
        self._redo.clear()

    def undo(
        self,
        labels: np.ndarray,
        *,
        cache: LabelBBoxCache | None = None,
    ) -> LabelPatch | None:
        """Revert the latest local patch in place and incrementally update ``cache``."""
        if not self._undo:
            return None
        patch = self._undo.pop()
        y0, y1, x0, x1 = patch.bbox
        labels[y0:y1, x0:x1] = patch.before
        if cache is not None:
            ids = patch.affected_ids or _patch_affected_ids(patch.before, patch.after)
            cache.update_from_local_region(labels, patch.bbox, ids)
        self._redo.append(patch)
        return patch

    def redo(
        self,
        labels: np.ndarray,
        *,
        cache: LabelBBoxCache | None = None,
    ) -> LabelPatch | None:
        """Re-apply the most recently undone local patch in place."""
        if not self._redo:
            return None
        patch = self._redo.pop()
        y0, y1, x0, x1 = patch.bbox
        labels[y0:y1, x0:x1] = patch.after
        if cache is not None:
            ids = patch.affected_ids or _patch_affected_ids(patch.before, patch.after)
            cache.update_from_local_region(labels, patch.bbox, ids)
        self._undo.append(patch)
        return patch


def _patch_affected_ids(before: np.ndarray, after: np.ndarray) -> tuple[int, ...]:
    diff = before != after
    ids = set(int(v) for v in np.unique(before[diff]) if int(v) > 0)
    ids.update(int(v) for v in np.unique(after[diff]) if int(v) > 0)
    return tuple(sorted(ids))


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
    labels: np.ndarray,
    cell_id: int,
    *,
    pad: int = 2,
    cache: LabelBBoxCache | None = None,
) -> tuple[int, int, int, int] | None:
    """Return padded ``(y0, y1, x0, x1)`` bounding box of ``cell_id``, or ``None``.

    When ``cache`` is supplied, performs an O(1) lookup without scanning ``labels``.
    """
    cid = int(cell_id)
    if cid <= 0:
        return None
    if cache is not None:
        return cache.bbox(cid, pad=pad)
    arr = np.asarray(labels)
    ys, xs = np.where(arr == cid)
    if ys.size == 0:
        return None
    p = max(0, int(pad))
    y0 = max(0, int(ys.min()) - p)
    y1 = min(arr.shape[0], int(ys.max()) + 1 + p)
    x0 = max(0, int(xs.min()) - p)
    x1 = min(arr.shape[1], int(xs.max()) + 1 + p)
    return y0, y1, x0, x1


def delete_label(
    labels: np.ndarray,
    cell_id: int,
    *,
    cache: LabelBBoxCache | None = None,
) -> bool:
    """Erase ``cell_id`` in place inside its local bounding box."""
    cid = int(cell_id)
    if cid <= 0:
        return False
    bb = label_bbox(labels, cid, pad=0, cache=cache)
    if bb is None:
        return False
    y0, y1, x0, x1 = bb
    sub = labels[y0:y1, x0:x1]
    sub[sub == cid] = 0
    if cache is not None:
        cache.remove(cid)
    return True


def merge_labels(
    labels: np.ndarray,
    cell_ids: Sequence[int],
    *,
    cache: LabelBBoxCache | None = None,
) -> int | None:
    """Merge ``cell_ids[1:]`` into ``cell_ids[0]`` in place; returns target ID or ``None``."""
    ids = [int(c) for c in cell_ids if int(c) > 0]
    if len(ids) < 2:
        return None
    target = ids[0]
    merged_others: list[int] = []
    for other in ids[1:]:
        if other == target:
            continue
        bb = label_bbox(labels, other, pad=0, cache=cache)
        if bb is None:
            continue
        y0, y1, x0, x1 = bb
        sub = labels[y0:y1, x0:x1]
        sub[sub == other] = target
        merged_others.append(other)
    if not merged_others:
        return None
    if cache is not None:
        cache.update_after_merge(target, merged_others)
    return target


def split_label_by_line(
    labels: np.ndarray,
    cell_id: int,
    p0_yx: tuple[float, float],
    p1_yx: tuple[float, float],
    *,
    cache: LabelBBoxCache | None = None,
) -> int | None:
    """Split ``cell_id`` in place along segment ``p0_yx -> p1_yx`` inside its local bbox.

    Returns the newly assigned instance ID, or ``None`` if the cut did not split
    the instance into at least two components.
    """
    cid = int(cell_id)
    if cid <= 0:
        return None
    bb = label_bbox(labels, cid, pad=2, cache=cache)
    if bb is None:
        return None
    y0, y1, x0, x1 = bb
    sub = labels[y0:y1, x0:x1]
    mask = (sub == cid).copy()
    if not np.any(mask):
        return None

    r0 = int(np.clip(round(float(p0_yx[0]) - y0), 0, mask.shape[0] - 1))
    c0 = int(np.clip(round(float(p0_yx[1]) - x0), 0, mask.shape[1] - 1))
    r1 = int(np.clip(round(float(p1_yx[0]) - y0), 0, mask.shape[0] - 1))
    c1 = int(np.clip(round(float(p1_yx[1]) - x0), 0, mask.shape[1] - 1))
    rr, cc = ski_draw.line(r0, c0, r1, c1)
    cut = np.zeros_like(mask, dtype=bool)
    cut[rr, cc] = True
    remaining = mask & ~cut
    cc_lbl = ski_measure.label(remaining, connectivity=1)
    unique_ids, counts = np.unique(cc_lbl, return_counts=True)
    fg_pairs = sorted(
        [(int(u), int(cnt)) for u, cnt in zip(unique_ids, counts) if u > 0],
        key=lambda x: -x[1],
    )
    if len(fg_pairs) < 2:
        return None

    new_id = cache.allocate_id() if cache is not None else (int(labels.max()) + 1)
    primary_cc = fg_pairs[0][0]
    secondary_cc = fg_pairs[1][0]
    sub[mask] = 0
    sub[cc_lbl == primary_cc] = cid
    sub[cc_lbl == secondary_cc] = new_id
    for extra_cc, _ in fg_pairs[2:]:
        sub[cc_lbl == extra_cc] = new_id

    if cache is not None:
        for upd_id in (cid, new_id):
            ys, xs = np.where(sub == upd_id)
            if ys.size == 0:
                cache.remove(upd_id)
            else:
                cache.set_bbox(
                    upd_id,
                    (
                        y0 + int(ys.min()),
                        y0 + int(ys.max()) + 1,
                        x0 + int(xs.min()),
                        x0 + int(xs.max()) + 1,
                    ),
                )
    return new_id


def rasterize_polygon_to_label(
    labels: np.ndarray,
    cell_id: int,
    polygon: np.ndarray,
    *,
    coords_order: Literal["yx", "xy"] = "yx",
    cache: LabelBBoxCache | None = None,
    allow_overwrite: bool = False,
) -> tuple[int, int, int, int] | None:
    """Locally rasterize an edited B-assist polygon contour back into ``labels``.

    Clears previous pixels of ``cell_id`` and fills the rasterized polygon interior
    strictly inside ``union(old_bbox, poly_bbox)`` without scanning the full frame.

    Parameters
    ----------
    labels : 2D numpy.ndarray
        Mutable integer label image updated in place.
    cell_id : int
        Target positive instance label ID.
    polygon : (N, 2) numpy.ndarray
        Polygon vertices in ``(y, x)`` order (default) or ``(x, y)`` when
        ``coords_order="xy"``.
    cache : LabelBBoxCache, optional
        Incremental bounding-box cache kept synchronized locally.
    allow_overwrite : bool, default False
        If False, keeps pixels belonging to other non-zero cells untouched.

    Returns
    -------
    tuple[int, int, int, int] or None
        Tight local ``(y0, y1, x0, x1)`` region that changed, or ``None`` if
        the polygon was invalid or produced no pixel difference.
    """
    cid = int(cell_id)
    if cid <= 0 or labels.ndim != 2 or labels.size == 0:
        return None
    pts = np.asarray(polygon, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        return None
    if coords_order == "xy":
        poly_r = pts[:, 1]
        poly_c = pts[:, 0]
    else:
        poly_r = pts[:, 0]
        poly_c = pts[:, 1]

    h, w = int(labels.shape[0]), int(labels.shape[1])
    py0 = max(0, int(np.floor(float(poly_r.min()))) - 1)
    py1 = min(h, int(np.ceil(float(poly_r.max()))) + 2)
    px0 = max(0, int(np.floor(float(poly_c.min()))) - 1)
    px1 = min(w, int(np.ceil(float(poly_c.max()))) + 2)
    poly_bb = (py0, py1, px0, px1) if (py1 > py0 and px1 > px0) else None
    old_bb = label_bbox(labels, cid, pad=0, cache=cache)
    region = union_bboxes((old_bb, poly_bb), shape=(h, w), pad=1)
    if region is None:
        return None
    y0, y1, x0, x1 = region
    if y1 <= y0 or x1 <= x0:
        return None

    sub = labels[y0:y1, x0:x1]
    before = sub.copy()

    # Rasterize polygon strictly in local crop coordinates
    rr, cc = ski_draw.polygon(poly_r - y0, poly_c - x0, shape=sub.shape)
    new_mask = np.zeros(sub.shape, dtype=bool)
    if rr.size > 0:
        new_mask[rr, cc] = True

    old_mask = sub == cid
    sub[old_mask] = 0
    if allow_overwrite:
        overwritten = sub[new_mask]
        overwritten_ids = [int(v) for v in np.unique(overwritten) if int(v) > 0 and int(v) != cid]
        sub[new_mask] = cid
    else:
        overwritten_ids = []
        write_mask = new_mask & (sub == 0)
        sub[write_mask] = cid

    if np.array_equal(before, sub):
        return None

    if cache is not None:
        cache.update_from_local_region(labels, region, [cid, *overwritten_ids])
    return region


def label_contour_points(
    labels: np.ndarray,
    cell_id: int,
    *,
    cache: LabelBBoxCache | None = None,
) -> np.ndarray | None:
    """Extract primary outer boundary ``(N, 2)`` ``(y, x)`` for B-assist vector highlight."""
    cid = int(cell_id)
    if cid <= 0:
        return None
    bb = label_bbox(labels, cid, pad=2, cache=cache)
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
