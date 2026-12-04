"""Modern global-MILP Colony & Cell Tracking (decoupled, optionally coupled).

Replaces brittle frame-by-frame greedy linking with a clean two-layer design:

1. **Shared Global MILP Lineage Solver** (:func:`solve_lineage_milp`) backed by
   SciPy's built-in HiGHS solver (:func:`scipy.optimize.milp`). Solves
   ``continue``, ``division``/``split``, ``merge`` (for colonies), ``gap``,
   ``appear``, and ``disappear`` jointly across the full time-lapse (or
   overlapping windows) under exact flow conservation.
2. **Independent Colony Tracking** (:func:`track_colonies`) operating on binary
   or instance masks — explicitly allowing physical microcolony collision/merging
   and estimating per-edge translation + radial expansion ``(dx, dy, radial_scale)``.
3. **Independent or Colony-Guided Cell Tracking** (:func:`track_cells_global`)
   combining optional colony-motion advection, pole-aware rod-division geometry
   (V-snapping tolerant), 1-step k-NN neighborhood topology consistency, and a
   pluggable :class:`EdgeScorer` protocol (ready for future abstract-geometry
   GNN/Transformer scorers).
4. **Table Reconciliation** (:func:`reconcile_cells_tracking`) backfilling
   ``track_id``, ``parent_track``, ``generation``, ``cell_age``, ``birth_frame``,
   ``division_frame``, ``clonal_root_id``, and optional ``spatial_colony_id``
   directly onto ``cells`` tables.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import polars as pl
import pyarrow as pa
from pydantic import BaseModel, Field
from scipy import ndimage as ndi
from scipy import optimize, sparse
from scipy.spatial import cKDTree
from skimage import measure, morphology

from momia3 import keys as _keys
from momia3 import schema as _schema
from momia3.ops.track import overlap_matrix

logger = logging.getLogger(__name__)

__all__ = [
    "ColonyTrackParams",
    "ColonyTrackResult",
    "GlobalCellTrackParams",
    "GlobalCellTrackResult",
    "Hypothesis",
    "EdgeScorer",
    "GeometryGraphScorer",
    "solve_lineage_milp",
    "extract_colony_masks",
    "track_colonies",
    "track_cells_global",
    "reconcile_cells_tracking",
    "assign_parent_objects",
]


# ---------------------------------------------------------------------------
# 1. Shared Global MILP Lineage Solver (HiGHS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Hypothesis:
    """One binary decision variable in the lineage MILP."""

    event: str  # "continue" | "division" | "split" | "merge" | "gap" | "appear" | "disappear"
    sources: tuple[int, ...]  # node indices consumed on outgoing side
    targets: tuple[int, ...]  # node indices consumed on incoming side
    cost: float
    confidence: float = 1.0
    meta: tuple[tuple[str, float], ...] = ()


def solve_lineage_milp(
    n_nodes: int,
    hypotheses: Sequence[Hypothesis],
) -> list[Hypothesis]:
    """Solve global flow-conserving lineage assignment via SciPy HiGHS MILP.

    Every node ``u in 0..n_nodes-1`` must have:
    - exactly 1 selected hypothesis consuming its incoming slot (``u in targets``)
    - exactly 1 selected hypothesis consuming its outgoing slot (``u in sources``)

    Parameters
    ----------
    n_nodes : int
        Total number of object instances across all frames in the window.
    hypotheses : sequence of Hypothesis
        Candidate transitions including ``appear`` and ``disappear`` slack edges
        for every node so feasibility is guaranteed.

    Returns
    -------
    list of Hypothesis
        Globally optimal subset of hypotheses.
    """
    if n_nodes == 0 or not hypotheses:
        return []

    n_vars = len(hypotheses)
    costs = np.fromiter((h.cost for h in hypotheses), dtype=np.float64, count=n_vars)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for var_idx, hyp in enumerate(hypotheses):
        for t_node in hyp.targets:
            rows.append(t_node)  # incoming constraint for t_node
            cols.append(var_idx)
            vals.append(1.0)
        for s_node in hyp.sources:
            rows.append(n_nodes + s_node)  # outgoing constraint for s_node
            cols.append(var_idx)
            vals.append(1.0)

    a_mat = sparse.csc_matrix(
        (vals, (rows, cols)),
        shape=(2 * n_nodes, n_vars),
        dtype=np.float64,
    )
    ones = np.ones(2 * n_nodes, dtype=np.float64)
    constraint = optimize.LinearConstraint(a_mat, lb=ones, ub=ones)
    integrality = np.ones(n_vars, dtype=np.int8)
    bounds = optimize.Bounds(lb=0.0, ub=1.0)

    res = optimize.milp(
        c=costs,
        integrality=integrality,
        bounds=bounds,
        constraints=constraint,
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"Global lineage MILP failed to converge: {res.message}")

    chosen = [hypotheses[i] for i in np.flatnonzero(res.x > 0.5)]
    return chosen


# ---------------------------------------------------------------------------
# 2. Independent Colony Tracking (supports physical merge & radial expansion)
# ---------------------------------------------------------------------------


class ColonyTrackParams(BaseModel):
    """Parameters for :func:`track_colonies`."""

    dilation_radius_px: int = Field(
        2, ge=0, description="Binary dilation radius (px) to group touching cells into colonies"
    )
    min_colony_area_px: int = Field(
        20, ge=1, description="Minimum spatial colony area (px) to keep"
    )
    max_centroid_dist_px: float = Field(
        80.0, gt=0.0, description="Maximum centroid displacement gate between frames (px)"
    )
    allow_merge: bool = Field(
        True, description="Allow 2 -> 1 physical microcolony collision/merging"
    )
    allow_split: bool = Field(
        True, description="Allow 1 -> 2 colony splitting/fragmentation"
    )
    gap_close: int = Field(
        2, ge=0, le=5, description="Max skipped frames bridged by a 'gap' edge"
    )
    appear_cost: float = Field(1.2, gt=0.0, description="Penalty for colony appearing after t=0")
    disappear_cost: float = Field(1.2, gt=0.0, description="Penalty for colony disappearing before t=T-1")
    merge_penalty: float = Field(0.25, ge=0.0, description="Base cost offset for 2 -> 1 merge")
    split_penalty: float = Field(0.45, ge=0.0, description="Base cost offset for 1 -> 2 split")
    gap_penalty: float = Field(0.35, ge=0.0, description="Per-skipped-frame cost offset for gap")


@dataclass
class ColonyTrackResult:
    """Output of :func:`track_colonies`."""

    colonies: pl.DataFrame
    colony_edges: pl.DataFrame
    colony_masks: np.ndarray  # (T, H, W) uint32 spatial colony labels per frame


def extract_colony_masks(
    masks_or_labels: np.ndarray,
    *,
    dilation_radius_px: int = 2,
    min_colony_area_px: int = 20,
) -> np.ndarray:
    """Convert a ``(T, H, W)`` binary or instance-label stack into spatial colony masks."""
    stack = np.asarray(masks_or_labels)
    if stack.ndim != 3:
        raise ValueError(f"expected (T, H, W) stack, got shape {stack.shape}")
    out = np.zeros(stack.shape, dtype=np.uint32)
    selem = morphology.disk(int(dilation_radius_px)) if dilation_radius_px > 0 else None
    for t in range(stack.shape[0]):
        fg = stack[t] > 0
        if not fg.any():
            continue
        grown = morphology.dilation(fg, selem) if selem is not None else fg
        cc = measure.label(grown, connectivity=2)
        if min_colony_area_px > 1:
            counts = np.bincount(cc.ravel())
            keep = counts >= int(min_colony_area_px)
            keep[0] = False
            cc = np.where(keep[cc], cc, 0)
        # Relabel consecutively 1..K and intersect back with original foreground?
        # Keep dilated footprint so tightly adjacent cells share one spatial colony ID.
        cc_clean, _, _ = _relabel_sequential(cc)
        out[t] = cc_clean.astype(np.uint32, copy=False)
    return out


def _relabel_sequential(labels: np.ndarray) -> tuple[np.ndarray, dict[int, int], int]:
    uniq = np.unique(labels)
    uniq = uniq[uniq > 0]
    if uniq.size == 0:
        return np.zeros_like(labels, dtype=np.uint32), {}, 0
    mapping = np.zeros(int(uniq.max()) + 1, dtype=np.uint32)
    lut: dict[int, int] = {}
    for new_id, old_id in enumerate(uniq, start=1):
        mapping[int(old_id)] = new_id
        lut[int(old_id)] = new_id
    return mapping[labels], lut, int(uniq.size)


def track_colonies(
    masks_or_labels: np.ndarray,
    params: ColonyTrackParams | None = None,
    *,
    pixel_microns: float = 0.065,
    fov_id: int = 0,
) -> ColonyTrackResult:
    """Track spatial microcolonies independently via Global MILP (allowing merges).

    Parameters
    ----------
    masks_or_labels : numpy.ndarray
        ``(T, H, W)`` binary mask or single-cell instance label stack.
    params : ColonyTrackParams, optional
        Colony extraction and MILP tracking parameters.
    pixel_microns : float, default 0.065
        Physical pixel size (µm/px) for ``area_um2``.
    fov_id : int, default 0
        FOV identifier embedded in ``colony_key`` and ``fov_id``.

    Returns
    -------
    ColonyTrackResult
        Schema-validated ``colonies`` and ``colony_edges`` Polars DataFrames plus
        the ``(T, H, W)`` ``uint32`` spatial ``colony_masks``.
    """
    cfg = params or ColonyTrackParams()
    src = np.asarray(masks_or_labels)
    if src.ndim != 3:
        raise ValueError(f"expected (T, H, W) stack, got shape {src.shape}")

    n_frames, height, width = src.shape
    is_instance_stack = int(src.max()) > 1 if src.size > 0 else False
    colony_masks = extract_colony_masks(
        src,
        dilation_radius_px=cfg.dilation_radius_px,
        min_colony_area_px=cfg.min_colony_area_px,
    )

    # Extract per-frame colony nodes
    nodes: list[dict[str, Any]] = []
    frame_nodes: list[list[int]] = [[] for _ in range(n_frames)]
    label_to_node: dict[tuple[int, int], int] = {}

    for t in range(n_frames):
        cmask = colony_masks[t]
        if not cmask.any():
            continue
        props = measure.regionprops(cmask)
        for p in props:
            cid = int(p.label)
            y0, x0, y1, x1 = p.bbox
            touching = y0 == 0 or x0 == 0 or y1 == height or x1 == width
            area_px = float(p.area)
            if is_instance_stack:
                sub_src = src[t, y0:y1, x0:x1]
                sub_col = cmask[y0:y1, x0:x1] == cid
                uniq_cells = np.unique(sub_src[sub_col])
                n_cells = int(np.count_nonzero(uniq_cells > 0))
            else:
                n_cells = 0
            idx = len(nodes)
            nodes.append(
                {
                    "node_idx": idx,
                    "colony_key": _keys.encode_key(int(fov_id), t, cid),
                    "fov_id": int(fov_id),
                    "frame": t,
                    "colony_label": cid,
                    "area_px": area_px,
                    "area_um2": area_px * float(pixel_microns) ** 2,
                    "perimeter_px": float(p.perimeter),
                    "centroid_y": float(p.centroid[0]),
                    "centroid_x": float(p.centroid[1]),
                    "equiv_radius_px": float(np.sqrt(area_px / np.pi)),
                    "n_cells": n_cells,
                    "bbox": {"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1)},
                    "touching_edge": bool(touching),
                    "include": True,
                }
            )
            frame_nodes[t].append(idx)
            label_to_node[(t, cid)] = idx

    if not nodes:
        return ColonyTrackResult(
            colonies=pl.from_arrow(_schema.empty_colonies_table()),
            colony_edges=pl.from_arrow(_schema.empty_colony_edges_table()),
            colony_masks=colony_masks,
        )

    hypotheses: list[Hypothesis] = []
    # Slack edges (appear / disappear)
    for nd in nodes:
        idx = nd["node_idx"]
        t = nd["frame"]
        edge_discount = 0.5 if nd["touching_edge"] else 1.0
        app_c = 0.0 if t == 0 else cfg.appear_cost * edge_discount
        dis_c = 0.0 if t == n_frames - 1 else cfg.disappear_cost * edge_discount
        hypotheses.append(Hypothesis("appear", (), (idx,), cost=app_c, confidence=1.0))
        hypotheses.append(Hypothesis("disappear", (idx,), (), cost=dis_c, confidence=1.0))

    # Candidate continue, merge, split between consecutive frames
    for t in range(n_frames - 1):
        src_ids = frame_nodes[t]
        dst_ids = frame_nodes[t + 1]
        if not src_ids or not dst_ids:
            continue
        ov = overlap_matrix(colony_masks[t], colony_masks[t + 1])
        ov_map: dict[tuple[int, int], int] = {}
        for r, c, v in zip(ov.row, ov.col, ov.data):
            u = label_to_node.get((t, int(r)))
            w = label_to_node.get((t + 1, int(c)))
            if u is not None and w is not None:
                ov_map[(u, w)] = int(v)

        # Continue candidates
        src_by_dst: dict[int, list[tuple[int, int]]] = {}
        dst_by_src: dict[int, list[tuple[int, int]]] = {}
        for u in src_ids:
            nu = nodes[u]
            for w in dst_ids:
                nw = nodes[w]
                inter = ov_map.get((u, w), 0)
                dx = nw["centroid_x"] - nu["centroid_x"]
                dy = nw["centroid_y"] - nu["centroid_y"]
                dist = float(np.hypot(dx, dy))
                if inter == 0 and dist > cfg.max_centroid_dist_px:
                    continue
                union = nu["area_px"] + nw["area_px"] - inter
                iou = inter / max(union, 1.0)
                ov_u = inter / max(nu["area_px"], 1.0)
                ov_w = inter / max(nw["area_px"], 1.0)
                area_ratio = min(nu["area_px"], nw["area_px"]) / max(
                    nu["area_px"], nw["area_px"], 1.0
                )
                dist_norm = min(dist / cfg.max_centroid_dist_px, 1.5)
                # Lower cost = better match
                cost = (
                    0.50 * (1.0 - max(ov_u, ov_w))
                    + 0.25 * (1.0 - iou)
                    + 0.20 * dist_norm
                    + 0.05 * (1.0 - area_ratio)
                )
                r_scale = float(
                    np.clip(
                        nw["equiv_radius_px"] / max(nu["equiv_radius_px"], 1e-3),
                        0.75,
                        1.6,
                    )
                )
                conf = float(np.clip(1.0 - cost, 0.05, 1.0))
                hypotheses.append(
                    Hypothesis(
                        "continue",
                        (u,),
                        (w,),
                        cost=cost,
                        confidence=conf,
                        meta=(("dx", dx), ("dy", dy), ("radial_scale", r_scale)),
                    )
                )
                if inter > 0 or dist <= cfg.max_centroid_dist_px * 0.75:
                    src_by_dst.setdefault(w, []).append((u, inter))
                    dst_by_src.setdefault(u, []).append((w, inter))

        # Merge candidates (2 -> 1): two expanding colonies physically collide into w
        if cfg.allow_merge:
            for w, parents in src_by_dst.items():
                if len(parents) < 2:
                    continue
                nw = nodes[w]
                # Keep top 5 overlapping parents to bound combinatorics
                parents_sorted = sorted(parents, key=lambda x: -x[1])[:5]
                for i in range(len(parents_sorted)):
                    for j in range(i + 1, len(parents_sorted)):
                        u1, inter1 = parents_sorted[i]
                        u2, inter2 = parents_sorted[j]
                        n1, n2 = nodes[u1], nodes[u2]
                        ov1 = inter1 / max(n1["area_px"], 1.0)
                        ov2 = inter2 / max(n2["area_px"], 1.0)
                        if min(ov1, ov2) < 0.15:
                            continue
                        sum_a = n1["area_px"] + n2["area_px"]
                        area_err = abs(nw["area_px"] - sum_a) / max(sum_a, 1.0)
                        cost = (
                            cfg.merge_penalty
                            + 0.4 * (1.0 - 0.5 * (ov1 + ov2))
                            + 0.4 * min(area_err, 1.0)
                        )
                        # Motion relative to combined weighted centroid
                        cx_p = (
                            n1["centroid_x"] * n1["area_px"]
                            + n2["centroid_x"] * n2["area_px"]
                        ) / max(sum_a, 1.0)
                        cy_p = (
                            n1["centroid_y"] * n1["area_px"]
                            + n2["centroid_y"] * n2["area_px"]
                        ) / max(sum_a, 1.0)
                        dx = nw["centroid_x"] - cx_p
                        dy = nw["centroid_y"] - cy_p
                        r_scale = float(
                            np.clip(
                                nw["equiv_radius_px"]
                                / max(np.sqrt(sum_a / np.pi), 1e-3),
                                0.8,
                                1.5,
                            )
                        )
                        hypotheses.append(
                            Hypothesis(
                                "merge",
                                (min(u1, u2), max(u1, u2)),
                                (w,),
                                cost=cost,
                                confidence=float(np.clip(1.0 - cost, 0.05, 1.0)),
                                meta=(("dx", dx), ("dy", dy), ("radial_scale", r_scale)),
                            )
                        )

        # Split candidates (1 -> 2)
        if cfg.allow_split:
            for u, children in dst_by_src.items():
                if len(children) < 2:
                    continue
                nu = nodes[u]
                children_sorted = sorted(children, key=lambda x: -x[1])[:5]
                for i in range(len(children_sorted)):
                    for j in range(i + 1, len(children_sorted)):
                        w1, inter1 = children_sorted[i]
                        w2, inter2 = children_sorted[j]
                        n1, n2 = nodes[w1], nodes[w2]
                        ov1 = inter1 / max(n1["area_px"], 1.0)
                        ov2 = inter2 / max(n2["area_px"], 1.0)
                        if min(ov1, ov2) < 0.15:
                            continue
                        sum_a = n1["area_px"] + n2["area_px"]
                        area_err = abs(sum_a - nu["area_px"]) / max(nu["area_px"], 1.0)
                        cost = (
                            cfg.split_penalty
                            + 0.4 * (1.0 - 0.5 * (ov1 + ov2))
                            + 0.4 * min(area_err, 1.0)
                        )
                        hypotheses.append(
                            Hypothesis(
                                "split",
                                (u,),
                                (min(w1, w2), max(w1, w2)),
                                cost=cost,
                                confidence=float(np.clip(1.0 - cost, 0.05, 1.0)),
                                meta=(("dx", 0.0), ("dy", 0.0), ("radial_scale", 1.0)),
                            )
                        )

    # Gap-closing edges across 2..gap_close+1 frames
    for dt in range(2, cfg.gap_close + 2):
        for t in range(n_frames - dt):
            for u in frame_nodes[t]:
                nu = nodes[u]
                for w in frame_nodes[t + dt]:
                    nw = nodes[w]
                    dx = nw["centroid_x"] - nu["centroid_x"]
                    dy = nw["centroid_y"] - nu["centroid_y"]
                    dist = float(np.hypot(dx, dy))
                    if dist > cfg.max_centroid_dist_px * dt:
                        continue
                    cost = cfg.gap_penalty * (dt - 1) + 0.5 * (
                        dist / (cfg.max_centroid_dist_px * dt)
                    )
                    r_scale = float(
                        np.clip(
                            nw["equiv_radius_px"] / max(nu["equiv_radius_px"], 1e-3),
                            0.8,
                            1.6,
                        )
                    )
                    hypotheses.append(
                        Hypothesis(
                            "gap",
                            (u,),
                            (w,),
                            cost=cost,
                            confidence=float(np.clip(1.0 - cost, 0.05, 1.0)),
                            meta=(("dx", dx), ("dy", dy), ("radial_scale", r_scale)),
                        )
                    )

    chosen = solve_lineage_milp(len(nodes), hypotheses)

    # Assign persistent colony_track_id in chronological order
    track_of: dict[int, int] = {}
    next_tid = 1
    incoming_by_target: dict[int, Hypothesis] = {}
    for hyp in chosen:
        for t_node in hyp.targets:
            incoming_by_target[t_node] = hyp

    for t in range(n_frames):
        for idx in frame_nodes[t]:
            hyp = incoming_by_target.get(idx)
            if hyp is None or hyp.event == "appear":
                track_of[idx] = next_tid
                next_tid += 1
            elif hyp.event in {"continue", "gap"}:
                track_of[idx] = track_of[hyp.sources[0]]
            elif hyp.event == "merge":
                # Inherit track ID from the larger merging parent colony
                p1, p2 = hyp.sources
                dominant = p1 if nodes[p1]["area_px"] >= nodes[p2]["area_px"] else p2
                track_of[idx] = track_of[dominant]
            elif hyp.event == "split":
                # Larger daughter inherits parent track ID; smaller spawns a new track ID
                parent_tid = track_of[hyp.sources[0]]
                d1, d2 = hyp.targets
                larger = d1 if nodes[d1]["area_px"] >= nodes[d2]["area_px"] else d2
                if idx == larger:
                    track_of[idx] = parent_tid
                else:
                    track_of[idx] = next_tid
                    next_tid += 1

    colony_rows = []
    for nd in nodes:
        colony_rows.append(
            {
                "colony_key": nd["colony_key"],
                "fov_id": nd["fov_id"],
                "frame": nd["frame"],
                "colony_label": nd["colony_label"],
                "colony_track_id": int(track_of[nd["node_idx"]]),
                "area_px": nd["area_px"],
                "area_um2": nd["area_um2"],
                "perimeter_px": nd["perimeter_px"],
                "centroid_x": nd["centroid_x"],
                "centroid_y": nd["centroid_y"],
                "equiv_radius_px": nd["equiv_radius_px"],
                "n_cells": nd["n_cells"],
                "bbox": nd["bbox"],
                "touching_edge": nd["touching_edge"],
                "include": nd["include"],
            }
        )

    edge_rows = []
    for hyp in chosen:
        meta_d = dict(hyp.meta)
        dx = float(meta_d.get("dx", 0.0))
        dy = float(meta_d.get("dy", 0.0))
        r_scale = float(meta_d.get("radial_scale", 1.0))
        if hyp.event == "appear":
            w = hyp.targets[0]
            edge_rows.append(
                {
                    "parent_key": _keys.ROOT_KEY,
                    "child_key": nodes[w]["colony_key"],
                    "event": "appear",
                    "confidence": float(hyp.confidence),
                    "dx": 0.0,
                    "dy": 0.0,
                    "radial_scale": 1.0,
                }
            )
        elif hyp.event == "disappear":
            u = hyp.sources[0]
            # Only record premature disappearance before final frame
            if nodes[u]["frame"] < n_frames - 1:
                edge_rows.append(
                    {
                        "parent_key": nodes[u]["colony_key"],
                        "child_key": _keys.ROOT_KEY,
                        "event": "disappear",
                        "confidence": float(hyp.confidence),
                        "dx": 0.0,
                        "dy": 0.0,
                        "radial_scale": 1.0,
                    }
                )
        else:
            for u in hyp.sources:
                for w in hyp.targets:
                    edge_rows.append(
                        {
                            "parent_key": nodes[u]["colony_key"],
                            "child_key": nodes[w]["colony_key"],
                            "event": hyp.event,
                            "confidence": float(hyp.confidence),
                            "dx": dx,
                            "dy": dy,
                            "radial_scale": r_scale,
                        }
                    )

    colonies_tbl = _schema.validate_colonies(
        pl.from_dicts(colony_rows).to_arrow()
    )
    if edge_rows:
        edges_tbl = _schema.validate_colony_edges(pl.from_dicts(edge_rows).to_arrow())
    else:
        edges_tbl = _schema.empty_colony_edges_table()

    return ColonyTrackResult(
        colonies=pl.from_arrow(colonies_tbl),
        colony_edges=pl.from_arrow(edges_tbl),
        colony_masks=colony_masks,
    )


# ---------------------------------------------------------------------------
# 3. Pluggable Edge Scorer + Modern Global MILP Cell Tracking
# ---------------------------------------------------------------------------


class GlobalCellTrackParams(BaseModel):
    """Parameters for :func:`track_cells_global`."""

    max_distance_px: float = Field(
        28.0, gt=0.0, description="Max advected centroid displacement gate (px)"
    )
    max_division_dist_px: float = Field(
        32.0, gt=0.0, description="Max mother-to-daughter centroid distance gate (px)"
    )
    w_overlap: float = Field(0.45, ge=0.0)
    w_distance: float = Field(0.30, ge=0.0)
    w_area: float = Field(0.10, ge=0.0)
    w_neighbor: float = Field(
        0.15, ge=0.0, description="Weight of 1-step k-NN neighborhood topology consistency"
    )
    knn_neighbors: int = Field(5, ge=1, le=15, description="k for local neighborhood graph")
    div_area_tol: float = Field(
        0.45, ge=0.0, le=1.5, description="Tolerance on |A_d1+A_d2 - A_m| / A_m"
    )
    div_hinge_gate_px: float = Field(
        18.0, gt=0.0, description="Max distance between daughters' inner poles (V-snapping tolerant)"
    )
    gap_close: int = Field(2, ge=0, le=5, description="Max skipped frames for gap edges")
    appear_cost: float = Field(1.15, gt=0.0)
    disappear_cost: float = Field(1.15, gt=0.0)
    division_penalty: float = Field(0.18, ge=0.0)
    gap_penalty: float = Field(0.35, ge=0.0)


@dataclass
class GlobalCellTrackResult:
    """Output of :func:`track_cells_global`."""

    edges: pl.DataFrame
    tracks: pl.DataFrame
    cells: pl.DataFrame


class EdgeScorer(Protocol):
    """Pluggable abstract-geometry edge scorer protocol (rule-based or GNN/Transformer)."""

    def score_frame_pair(
        self,
        src_nodes: list[dict[str, Any]],
        dst_nodes: list[dict[str, Any]],
        ov_map: Mapping[tuple[int, int], int],
        params: GlobalCellTrackParams,
    ) -> list[Hypothesis]: ...


def _infer_poles(node: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pole1_xy, pole2_xy)`` using explicit poles if present, else major axis."""
    p1x, p1y = node.get("pole1_x"), node.get("pole1_y")
    p2x, p2y = node.get("pole2_x"), node.get("pole2_y")
    if p1x is not None and p1y is not None and p2x is not None and p2y is not None:
        if np.isfinite(p1x) and np.isfinite(p1y) and np.isfinite(p2x) and np.isfinite(p2y):
            return np.array([float(p1x), float(p1y)]), np.array([float(p2x), float(p2y)])
    cx = float(node["adv_x"])
    cy = float(node["adv_y"])
    half_len = 0.5 * float(node.get("major_axis_length") or (2.0 * np.sqrt(node["area"] / np.pi)))
    ang = float(node.get("orientation") or 0.0)
    # skimage orientation: angle from vertical axis (-pi/2..pi/2); dx = sin(ang), dy = cos(ang)
    dx = half_len * np.sin(ang)
    dy = half_len * np.cos(ang)
    return np.array([cx - dx, cy - dy]), np.array([cx + dx, cy + dy])


class GeometryGraphScorer:
    """Zero-DL abstract geometry + pole-aware + k-NN topology edge scorer."""

    def score_frame_pair(
        self,
        src_nodes: list[dict[str, Any]],
        dst_nodes: list[dict[str, Any]],
        ov_map: Mapping[tuple[int, int], int],
        params: GlobalCellTrackParams,
    ) -> list[Hypothesis]:
        if not src_nodes or not dst_nodes:
            return []

        src_pts = np.array([[n["adv_x"], n["adv_y"]] for n in src_nodes], dtype=np.float64)
        dst_pts = np.array([[n["cx"], n["cy"]] for n in dst_nodes], dtype=np.float64)
        dst_tree = cKDTree(dst_pts)

        # Build k-NN local neighborhood graphs per frame
        k_s = min(params.knn_neighbors + 1, len(src_nodes))
        k_d = min(params.knn_neighbors + 1, len(dst_nodes))
        src_knn = (
            cKDTree(src_pts).query(src_pts, k=k_s)[1]
            if len(src_nodes) > 1
            else np.zeros((len(src_nodes), 1), dtype=int)
        )
        dst_knn = (
            dst_tree.query(dst_pts, k=k_d)[1]
            if len(dst_nodes) > 1
            else np.zeros((len(dst_nodes), 1), dtype=int)
        )
        if src_knn.ndim == 1:
            src_knn = src_knn[:, np.newaxis]
        if dst_knn.ndim == 1:
            dst_knn = dst_knn[:, np.newaxis]

        # Pass 1: unary continue costs + best tentative match per src node
        unary_pairs: list[tuple[int, int, float]] = []
        best_match: dict[int, int] = {}
        best_cost: dict[int, float] = {}
        cands_by_src: dict[int, list[int]] = {}

        for li, nu in enumerate(src_nodes):
            u_idx = nu["node_idx"]
            near_dst = dst_tree.query_ball_point(src_pts[li], r=params.max_distance_px)
            # Also include any overlapping target even if centroid moved further
            ov_targets = {
                lj
                for lj, nw in enumerate(dst_nodes)
                if ov_map.get((u_idx, nw["node_idx"]), 0) > 0
            }
            cand_ljs = sorted(set(near_dst) | ov_targets)
            cands_by_src[li] = cand_ljs
            for lj in cand_ljs:
                nw = dst_nodes[lj]
                w_idx = nw["node_idx"]
                inter = ov_map.get((u_idx, w_idx), 0)
                dist = float(np.hypot(dst_pts[lj, 0] - src_pts[li, 0], dst_pts[lj, 1] - src_pts[li, 1]))
                if inter == 0 and dist > params.max_distance_px:
                    continue
                union = nu["area"] + nw["area"] - inter
                iou = inter / max(union, 1.0)
                ov_frac = inter / max(min(nu["area"], nw["area"]), 1.0)
                ov_term = 1.0 - 0.5 * (iou + ov_frac)
                dist_term = min(dist / params.max_distance_px, 1.5)
                area_ratio = min(nu["area"], nw["area"]) / max(nu["area"], nw["area"], 1.0)
                area_term = 1.0 - area_ratio
                u_cost = (
                    params.w_overlap * ov_term
                    + params.w_distance * dist_term
                    + params.w_area * area_term
                )
                unary_pairs.append((li, lj, u_cost))
                if li not in best_cost or u_cost < best_cost[li]:
                    best_cost[li] = u_cost
                    best_match[li] = lj

        # Pass 2: 1-step neighborhood topology consistency
        hyps: list[Hypothesis] = []
        dst_neighbor_sets = [set(int(x) for x in row[1:]) for row in dst_knn]
        for li, lj, u_cost in unary_pairs:
            nbrs_u = [int(x) for x in src_knn[li][1:] if int(x) != li]
            if nbrs_u and params.w_neighbor > 0.0:
                matched_nbrs = 0
                for nb in nbrs_u:
                    mapped = best_match.get(nb)
                    if mapped is not None and mapped in dst_neighbor_sets[lj]:
                        matched_nbrs += 1
                topo_consistency = matched_nbrs / len(nbrs_u)
                cost = u_cost + params.w_neighbor * (1.0 - topo_consistency)
            else:
                cost = u_cost
            conf = float(np.clip(1.0 - cost, 0.05, 1.0))
            hyps.append(
                Hypothesis(
                    "continue",
                    (src_nodes[li]["node_idx"],),
                    (dst_nodes[lj]["node_idx"],),
                    cost=cost,
                    confidence=conf,
                )
            )

        # Pass 3: Pole-aware division candidates (1 -> 2, V-snapping tolerant)
        for li, nu in enumerate(src_nodes):
            u_idx = nu["node_idx"]
            near_dst = dst_tree.query_ball_point(src_pts[li], r=params.max_division_dist_px)
            ov_targets = {
                lj
                for lj, nw in enumerate(dst_nodes)
                if ov_map.get((u_idx, nw["node_idx"]), 0) > 0
            }
            cand_ljs = sorted(set(near_dst) | ov_targets)
            if len(cand_ljs) < 2:
                continue
            # Keep closest 6 candidates to keep pairs tiny
            cand_ljs.sort(
                key=lambda lj: float(
                    np.hypot(dst_pts[lj, 0] - src_pts[li, 0], dst_pts[lj, 1] - src_pts[li, 1])
                )
            )
            cand_ljs = cand_ljs[:6]
            m_p1, m_p2 = _infer_poles(nu)
            m_mid = src_pts[li]
            m_area = max(nu["area"], 1.0)

            for a in range(len(cand_ljs)):
                for b in range(a + 1, len(cand_ljs)):
                    j1, j2 = cand_ljs[a], cand_ljs[b]
                    n1, n2 = dst_nodes[j1], dst_nodes[j2]
                    sum_area = n1["area"] + n2["area"]
                    # Allow modest growth (mother grows ~10-20% before dividing)
                    area_err = abs(sum_area - m_area) / m_area
                    if area_err > params.div_area_tol:
                        continue
                    # Midpoint of daughters should stay near advected mother centroid
                    d_mid = 0.5 * (dst_pts[j1] + dst_pts[j2])
                    mid_dist = float(np.linalg.norm(d_mid - m_mid))
                    if mid_dist > params.max_division_dist_px:
                        continue

                    # Pole-aware hinge & outer-pole matching (handles V-snapping!)
                    d1_p1, d1_p2 = _infer_poles(n1)
                    d2_p1, d2_p2 = _infer_poles(n2)
                    # Closest pair of poles between d1 and d2 is the new septal hinge
                    pole_pairs = [
                        (d1_p1, d1_p2, d2_p1, d2_p2),
                        (d1_p1, d1_p2, d2_p2, d2_p1),
                        (d1_p2, d1_p1, d2_p1, d2_p2),
                        (d1_p2, d1_p1, d2_p2, d2_p1),
                    ]
                    best_hinge = float("inf")
                    best_outer = float("inf")
                    for in1, out1, in2, out2 in pole_pairs:
                        h_dist = float(np.linalg.norm(in1 - in2))
                        if h_dist < best_hinge:
                            best_hinge = h_dist
                            o1 = float(np.linalg.norm(out1 - m_p1) + np.linalg.norm(out2 - m_p2))
                            o2 = float(np.linalg.norm(out1 - m_p2) + np.linalg.norm(out2 - m_p1))
                            best_outer = 0.5 * min(o1, o2)

                    if best_hinge > params.div_hinge_gate_px:
                        continue

                    inter1 = ov_map.get((u_idx, n1["node_idx"]), 0)
                    inter2 = ov_map.get((u_idx, n2["node_idx"]), 0)
                    ov_mean = 0.5 * (
                        inter1 / max(n1["area"], 1.0) + inter2 / max(n2["area"], 1.0)
                    )
                    pole_term = 0.5 * (
                        min(best_hinge / params.div_hinge_gate_px, 1.0)
                        + min(best_outer / params.max_division_dist_px, 1.0)
                    )
                    mid_term = min(mid_dist / params.max_division_dist_px, 1.0)
                    cost = (
                        params.division_penalty
                        + 0.30 * (1.0 - ov_mean)
                        + 0.30 * pole_term
                        + 0.25 * min(area_err / max(params.div_area_tol, 1e-3), 1.0)
                        + 0.15 * mid_term
                    )
                    w1, w2 = n1["node_idx"], n2["node_idx"]
                    hyps.append(
                        Hypothesis(
                            "division",
                            (u_idx,),
                            (min(w1, w2), max(w1, w2)),
                            cost=cost,
                            confidence=float(np.clip(1.0 - cost, 0.05, 1.0)),
                        )
                    )
        return hyps


def _build_colony_advection_lookup(
    colony_prior: ColonyTrackResult | None,
) -> tuple[dict[tuple[int, int], tuple[float, float, float, float, float]], np.ndarray | None, dict[tuple[int, int], int]]:
    """Precompute ``(frame, colony_label) -> (cx, cy, dx, dy, radial_scale)`` and track IDs."""
    if colony_prior is None or colony_prior.colonies.height == 0:
        return {}, None, {}
    col_df = colony_prior.colonies
    edge_df = colony_prior.colony_edges

    key_to_info: dict[int, tuple[int, int, float, float, int]] = {}
    label_to_track: dict[tuple[int, int], int] = {}
    for row in col_df.select(
        ["colony_key", "frame", "colony_label", "centroid_x", "centroid_y", "colony_track_id"]
    ).iter_rows():
        ck, t, clbl, cx, cy, ctid = (
            int(row[0]),
            int(row[1]),
            int(row[2]),
            float(row[3]),
            float(row[4]),
            int(row[5]),
        )
        key_to_info[ck] = (t, clbl, cx, cy, ctid)
        label_to_track[(t, clbl)] = ctid

    motion: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
    if edge_df.height > 0:
        for row in edge_df.select(
            ["parent_key", "event", "dx", "dy", "radial_scale"]
        ).iter_rows():
            pk, ev, dx, dy, rs = int(row[0]), str(row[1]), float(row[2]), float(row[3]), float(row[4])
            if ev not in {"continue", "merge"} or pk not in key_to_info:
                continue
            t, clbl, cx, cy, _ = key_to_info[pk]
            motion[(t, clbl)] = (cx, cy, dx, dy, rs)
    return motion, colony_prior.colony_masks, label_to_track


def track_cells_global(
    label_stack: np.ndarray,
    cells_table: pl.DataFrame | pa.Table | None = None,
    params: GlobalCellTrackParams | None = None,
    *,
    fov_id: int = 0,
    colony_prior: ColonyTrackResult | None = None,
    scorer: EdgeScorer | None = None,
) -> GlobalCellTrackResult:
    """Track single cells globally via HiGHS MILP, independently or with optional colony prior.

    Parameters
    ----------
    label_stack : numpy.ndarray
        ``(T, H, W)`` uint32/uint16 instance segmentation stack for one FOV.
    cells_table : polars.DataFrame or pyarrow.Table, optional
        Canonical cells table (supplies poles/midlines/features and receives
        reconciled tracking columns). If omitted, minimal nodes are built
        directly from ``label_stack``.
    params : GlobalCellTrackParams, optional
        Tracking weights and gating parameters.
    fov_id : int, default 0
        FOV identifier.
    colony_prior : ColonyTrackResult, optional
        Optional output of :func:`track_colonies`. When provided, cells are
        advected forward by their parent colony's translation + radial expansion
        field before scoring, and ``spatial_colony_id`` is attached to ``cells``.
    scorer : EdgeScorer, optional
        Pluggable edge scorer (defaults to :class:`GeometryGraphScorer`).

    Returns
    -------
    GlobalCellTrackResult
        Canonical ``edges``, ``tracks``, and reconciled ``cells`` Polars DataFrames.
    """
    cfg = params or GlobalCellTrackParams()
    edge_scorer = scorer or GeometryGraphScorer()
    stack = np.asarray(label_stack)
    if stack.ndim != 3:
        raise ValueError(f"expected (T, H, W) label stack, got shape {stack.shape}")
    n_frames, height, width = stack.shape

    motion_lut, col_masks, col_label_to_tid = _build_colony_advection_lookup(colony_prior)

    # Index optional cells_table metadata by (frame, label)
    cells_df = (
        pl.from_arrow(cells_table)
        if isinstance(cells_table, pa.Table)
        else (cells_table.clone() if isinstance(cells_table, pl.DataFrame) else None)
    )
    cell_meta_by_fl: dict[tuple[int, int], dict[str, Any]] = {}
    if cells_df is not None and cells_df.height > 0:
        sub = cells_df.filter(pl.col("fov_id") == int(fov_id))
        want_cols = [
            c
            for c in (
                "frame",
                "label",
                "include",
                "pole1_x",
                "pole1_y",
                "pole2_x",
                "pole2_y",
                "major_axis_length",
                "length_um",
            )
            if c in sub.columns
        ]
        for row in sub.select(want_cols).iter_rows(named=True):
            cell_meta_by_fl[(int(row["frame"]), int(row["label"]))] = row

    # Build cell nodes per frame
    nodes: list[dict[str, Any]] = []
    frame_nodes: list[list[int]] = [[] for _ in range(n_frames)]
    fl_to_node: dict[tuple[int, int], int] = {}
    spatial_colony_map: dict[int, int] = {}

    for t in range(n_frames):
        lab = stack[t]
        if not lab.any():
            continue
        for p in measure.regionprops(lab):
            lbl = int(p.label)
            meta = cell_meta_by_fl.get((t, lbl), {})
            if meta.get("include") is False:
                continue
            y0, x0, y1, x1 = p.bbox
            touching = y0 == 0 or x0 == 0 or y1 == height or x1 == width
            cy, cx = float(p.centroid[0]), float(p.centroid[1])
            adv_x, adv_y = cx, cy

            ckey = _keys.encode_key(int(fov_id), t, lbl)
            if col_masks is not None and t < col_masks.shape[0]:
                ry = int(np.clip(round(cy), 0, height - 1))
                rx = int(np.clip(round(cx), 0, width - 1))
                clbl = int(col_masks[t, ry, rx])
                if clbl == 0 and p.coords.shape[0] > 0:
                    clbl = int(col_masks[t, int(p.coords[0, 0]), int(p.coords[0, 1])])
                if clbl > 0:
                    spatial_colony_map[ckey] = int(col_label_to_tid.get((t, clbl), clbl))
                    if (t, clbl) in motion_lut:
                        ccx, ccy, cdx, cdy, crs = motion_lut[(t, clbl)]
                        adv_x = ccx + cdx + crs * (cx - ccx)
                        adv_y = ccy + cdy + crs * (cy - ccy)

            idx = len(nodes)
            nodes.append(
                {
                    "node_idx": idx,
                    "cell_key": ckey,
                    "fov_id": int(fov_id),
                    "frame": t,
                    "label": lbl,
                    "cx": cx,
                    "cy": cy,
                    "adv_x": adv_x,
                    "adv_y": adv_y,
                    "area": float(p.area),
                    "major_axis_length": float(
                        meta.get("major_axis_length") or p.axis_major_length
                    ),
                    "orientation": float(p.orientation),
                    "pole1_x": meta.get("pole1_x"),
                    "pole1_y": meta.get("pole1_y"),
                    "pole2_x": meta.get("pole2_x"),
                    "pole2_y": meta.get("pole2_y"),
                    "touching_edge": bool(touching),
                }
            )
            frame_nodes[t].append(idx)
            fl_to_node[(t, lbl)] = idx

    if not nodes:
        empty_cells = (
            cells_df if cells_df is not None else pl.from_arrow(_schema.empty_cells_table())
        )
        return GlobalCellTrackResult(
            edges=pl.from_arrow(_schema.empty_edges_table()),
            tracks=pl.from_arrow(_schema.empty_tracks_table()),
            cells=empty_cells,
        )

    hypotheses: list[Hypothesis] = []
    # Slack edges
    for nd in nodes:
        idx = nd["node_idx"]
        t = nd["frame"]
        disc = 0.5 if nd["touching_edge"] else 1.0
        app_c = 0.0 if t == 0 else cfg.appear_cost * disc
        dis_c = 0.0 if t == n_frames - 1 else cfg.disappear_cost * disc
        hypotheses.append(Hypothesis("appear", (), (idx,), cost=app_c, confidence=1.0))
        hypotheses.append(Hypothesis("disappear", (idx,), (), cost=dis_c, confidence=1.0))

    # Consecutive frame hypotheses from pluggable EdgeScorer
    for t in range(n_frames - 1):
        src_list = [nodes[i] for i in frame_nodes[t]]
        dst_list = [nodes[i] for i in frame_nodes[t + 1]]
        if not src_list or not dst_list:
            continue
        ov = overlap_matrix(stack[t], stack[t + 1])
        ov_map: dict[tuple[int, int], int] = {}
        for r, c, v in zip(ov.row, ov.col, ov.data):
            u = fl_to_node.get((t, int(r)))
            w = fl_to_node.get((t + 1, int(c)))
            if u is not None and w is not None:
                ov_map[(u, w)] = int(v)
        hypotheses.extend(edge_scorer.score_frame_pair(src_list, dst_list, ov_map, cfg))

    # Gap-closing edges (t -> t+2 .. t+gap_close+1)
    for dt in range(2, cfg.gap_close + 2):
        for t in range(n_frames - dt):
            src_ids = frame_nodes[t]
            dst_ids = frame_nodes[t + dt]
            if not src_ids or not dst_ids:
                continue
            dst_pts = np.array([[nodes[j]["cx"], nodes[j]["cy"]] for j in dst_ids])
            tree = cKDTree(dst_pts)
            gate = cfg.max_distance_px * (1.0 + 0.5 * (dt - 1))
            for u in src_ids:
                nu = nodes[u]
                hits = tree.query_ball_point([nu["adv_x"], nu["adv_y"]], r=gate)
                for h_i in hits:
                    w = dst_ids[h_i]
                    nw = nodes[w]
                    dist = float(np.hypot(nw["cx"] - nu["adv_x"], nw["cy"] - nu["adv_y"]))
                    area_ratio = min(nu["area"], nw["area"]) / max(nu["area"], nw["area"], 1.0)
                    cost = (
                        cfg.gap_penalty * (dt - 1)
                        + 0.4 * (dist / gate)
                        + 0.2 * (1.0 - area_ratio)
                    )
                    hypotheses.append(
                        Hypothesis(
                            "gap",
                            (u,),
                            (w,),
                            cost=cost,
                            confidence=float(np.clip(1.0 - cost, 0.05, 1.0)),
                        )
                    )

    chosen = solve_lineage_milp(len(nodes), hypotheses)

    # Assemble canonical edges & tracks tables
    edges_df, tracks_df, key_to_tid = _materialize_cell_tables(
        nodes, frame_nodes, chosen, n_frames=n_frames, fov_id=int(fov_id)
    )

    if cells_df is None:
        # Build minimal cells table from nodes so reconciliation always returns a valid table
        empty = pl.from_arrow(_schema.empty_cells_table())
        c_rows = []
        for nd in nodes:
            row = {col: None for col in empty.columns}
            row.update(
                {
                    "cell_key": nd["cell_key"],
                    "fov_id": nd["fov_id"],
                    "frame": nd["frame"],
                    "label": nd["label"],
                    "track_id": 0,
                    "parent_track": 0,
                    "touching_edge": nd["touching_edge"],
                    "include": True,
                    "area": nd["area"],
                }
            )
            c_rows.append(row)
        cells_df = pl.from_dicts(c_rows, schema=empty.schema)

    reconciled = reconcile_cells_tracking(
        cells_df,
        edges_df,
        tracks_df,
        spatial_colony_map=spatial_colony_map if spatial_colony_map else None,
        key_to_track_id=key_to_tid,
    )
    return GlobalCellTrackResult(edges=edges_df, tracks=tracks_df, cells=reconciled)


def _materialize_cell_tables(
    nodes: list[dict[str, Any]],
    frame_nodes: list[list[int]],
    chosen: list[Hypothesis],
    *,
    n_frames: int,
    fov_id: int,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[int, int]]:
    incoming: dict[int, Hypothesis] = {}
    outgoing: dict[int, Hypothesis] = {}
    for hyp in chosen:
        for t_node in hyp.targets:
            incoming[t_node] = hyp
        for s_node in hyp.sources:
            outgoing[s_node] = hyp

    track_of: dict[int, int] = {}
    parent_track_of: dict[int, int] = {}
    next_tid = 1
    for t in range(n_frames):
        for idx in frame_nodes[t]:
            hyp = incoming.get(idx)
            if hyp is None or hyp.event == "appear":
                track_of[idx] = next_tid
                parent_track_of[next_tid] = 0
                next_tid += 1
            elif hyp.event in {"continue", "gap"}:
                track_of[idx] = track_of[hyp.sources[0]]
            elif hyp.event == "division":
                parent_tid = track_of[hyp.sources[0]]
                track_of[idx] = next_tid
                parent_track_of[next_tid] = parent_tid
                next_tid += 1

    edge_rows: list[dict[str, Any]] = []
    for hyp in chosen:
        if hyp.event == "appear":
            w = hyp.targets[0]
            edge_rows.append(
                {
                    "parent_key": _keys.ROOT_KEY,
                    "child_key": nodes[w]["cell_key"],
                    "event": "appear",
                    "confidence": float(hyp.confidence),
                }
            )
        elif hyp.event == "disappear":
            u = hyp.sources[0]
            if nodes[u]["frame"] < n_frames - 1:
                edge_rows.append(
                    {
                        "parent_key": nodes[u]["cell_key"],
                        "child_key": _keys.ROOT_KEY,
                        "event": "disappear",
                        "confidence": float(hyp.confidence),
                    }
                )
        else:
            for u in hyp.sources:
                for w in hyp.targets:
                    edge_rows.append(
                        {
                            "parent_key": nodes[u]["cell_key"],
                            "child_key": nodes[w]["cell_key"],
                            "event": hyp.event,
                            "confidence": float(hyp.confidence),
                        }
                    )

    # Summarize per-track lifecycle
    members_by_tid: dict[int, list[int]] = {}
    for idx, tid in track_of.items():
        members_by_tid.setdefault(tid, []).append(idx)

    track_rows: list[dict[str, Any]] = []
    for tid in sorted(members_by_tid):
        m_ids = sorted(members_by_tid[tid], key=lambda i: nodes[i]["frame"])
        birth_f = nodes[m_ids[0]]["frame"]
        last_node = nodes[m_ids[-1]]
        last_f = last_node["frame"]
        out_hyp = outgoing.get(m_ids[-1])
        div_frame: int | None = None
        if out_hyp is not None and out_hyp.event == "division":
            fate = "divide"
            div_frame = last_f + 1
        elif last_f == n_frames - 1:
            fate = "incomplete"
        elif last_node["touching_edge"]:
            fate = "edge"
        else:
            fate = "disappear"
        track_rows.append(
            {
                "track_id": int(tid),
                "fov_id": int(fov_id),
                "birth_frame": int(birth_f),
                "last_frame": int(last_f),
                "division_frame": div_frame,
                "parent_track": int(parent_track_of.get(tid, 0)),
                "n_frames": int(len(m_ids)),
                "fate": fate,
            }
        )

    edges_tbl = (
        _schema.validate_edges(pl.from_dicts(edge_rows).to_arrow())
        if edge_rows
        else _schema.empty_edges_table()
    )
    tracks_tbl = (
        _schema.validate_tracks(pl.from_dicts(track_rows).to_arrow())
        if track_rows
        else _schema.empty_tracks_table()
    )
    key_to_tid = {nodes[idx]["cell_key"]: int(tid) for idx, tid in track_of.items()}
    return pl.from_arrow(edges_tbl), pl.from_arrow(tracks_tbl), key_to_tid


# ---------------------------------------------------------------------------
# 4. Reconcile Tracking Results Back Into cells Table
# ---------------------------------------------------------------------------


def _safe_to_arrow(df: pl.DataFrame) -> pa.Table:
    """Convert a Polars DataFrame to Arrow, guarding against Polars null-struct export quirks."""
    try:
        return df.to_arrow()
    except pa.ArrowInvalid:
        # Rebuild any all-null Struct columns cleanly so child array lengths match df.height
        fix_exprs = []
        for col, dtype in df.schema.items():
            if isinstance(dtype, pl.Struct) and df[col].null_count() == df.height:
                fix_exprs.append(pl.lit(None, dtype=dtype).alias(col))
        if fix_exprs:
            return df.with_columns(fix_exprs).to_arrow()
        raise


def reconcile_cells_tracking(
    cells: pl.DataFrame | pa.Table,
    edges: pl.DataFrame | pa.Table,
    tracks: pl.DataFrame | pa.Table,
    *,
    spatial_colony_map: Mapping[int, int] | None = None,
    key_to_track_id: Mapping[int, int] | None = None,
) -> pl.DataFrame:
    """Backfill lineage & colony identities onto a canonical ``cells`` table.

    Updates canonical ``track_id`` and ``parent_track``, and attaches:
    - ``generation`` (uint16): 0 for founders, ``parent_generation + 1`` on division
    - ``cell_age`` (int32): ``frame - birth_frame``
    - ``birth_frame`` (uint32), ``division_frame`` (nullable uint32)
    - ``clonal_root_id`` (uint32): root ancestor ``track_id`` of the clonal lineage tree
    - ``spatial_colony_id`` (nullable uint32): enclosing spatial colony track ID
      when ``spatial_colony_map`` is provided (else ``None``).
    """
    cells_df = pl.from_arrow(cells) if isinstance(cells, pa.Table) else cells.clone()
    edges_df = pl.from_arrow(edges) if isinstance(edges, pa.Table) else edges
    tracks_df = pl.from_arrow(tracks) if isinstance(tracks, pa.Table) else tracks

    if cells_df.height == 0:
        return cells_df

    # Build parent lookup & set of tracked keys from edges
    parent_of_key: dict[int, tuple[int, str]] = {}
    tracked_keys: set[int] = set()
    if edges_df.height > 0:
        for row in edges_df.select(["parent_key", "child_key", "event"]).iter_rows():
            pk, ck, ev = int(row[0]), int(row[1]), str(row[2])
            if pk != _keys.ROOT_KEY:
                tracked_keys.add(pk)
            if ck != _keys.ROOT_KEY:
                tracked_keys.add(ck)
                parent_of_key[ck] = (pk, ev)

    # Map (fov_id, track_id) -> (parent_track, birth_frame, division_frame)
    track_info: dict[tuple[int, int], tuple[int, int, int | None]] = {}
    tids_by_fov: dict[int, list[int]] = {}
    if tracks_df.height > 0:
        for row in tracks_df.select(
            ["fov_id", "track_id", "parent_track", "birth_frame", "division_frame"]
        ).iter_rows():
            fid = int(row[0])
            tid = int(row[1])
            pt = int(row[2]) if row[2] is not None else 0
            bf = int(row[3])
            df_val = None if row[4] is None else int(row[4])
            track_info[(fid, tid)] = (pt, bf, df_val)
            tids_by_fov.setdefault(fid, []).append(tid)
    for fid in tids_by_fov:
        tids_by_fov[fid].sort()

    # Compute generation and clonal_root_id per (fov_id, track_id)
    gen_of_tid: dict[tuple[int, int], int] = {}
    root_of_tid: dict[tuple[int, int], int] = {}

    def _resolve_lineage(fid: int, tid: int) -> tuple[int, int]:
        key = (fid, tid)
        if key in gen_of_tid:
            return gen_of_tid[key], root_of_tid[key]
        pt = track_info.get(key, (0, 0, None))[0]
        if pt == 0 or pt == tid or (fid, pt) not in track_info:
            gen_of_tid[key] = 0
            root_of_tid[key] = tid
        else:
            pg, pr = _resolve_lineage(fid, pt)
            gen_of_tid[key] = pg + 1
            root_of_tid[key] = pr
        return gen_of_tid[key], root_of_tid[key]

    for fid, tid in track_info:
        _resolve_lineage(fid, tid)

    # Resolve cell_key -> track_id
    if key_to_track_id is not None:
        key_to_tid: dict[int, int] = {int(k): int(v) for k, v in key_to_track_id.items()}
    else:
        key_to_tid = {}
        tid_iters = {fid: iter(tids) for fid, tids in tids_by_fov.items()}
        sorted_keys = cells_df.select(["fov_id", "frame", "cell_key"]).sort(
            ["fov_id", "frame", "cell_key"]
        )
        for fid_raw, _frame, ckey_raw in sorted_keys.iter_rows():
            fid = int(fid_raw)
            ckey = int(ckey_raw)
            if ckey not in tracked_keys:
                key_to_tid[ckey] = 0
                continue
            inc = parent_of_key.get(ckey)
            if inc is None or inc[1] in {"appear", "division"}:
                it = tid_iters.get(fid)
                key_to_tid[ckey] = next(it, 0) if it is not None else 0
            elif inc[1] in {"continue", "gap"}:
                key_to_tid[ckey] = key_to_tid.get(inc[0], 0)
            else:
                key_to_tid[ckey] = key_to_tid.get(inc[0], 0)

    # Build aligned columns matching original cells_df row order
    c_fovs = [int(f) for f in cells_df["fov_id"].to_list()]
    c_keys = [int(k) for k in cells_df["cell_key"].to_list()]
    c_frames = [int(f) for f in cells_df["frame"].to_list()]
    tids: list[int] = []
    ptids: list[int] = []
    gens: list[int | None] = []
    ages: list[int | None] = []
    births: list[int | None] = []
    divs: list[int | None] = []
    roots: list[int | None] = []
    scols: list[int | None] = []

    for fid, ckey, frm in zip(c_fovs, c_keys, c_frames):
        tid = key_to_tid.get(ckey, 0)
        tids.append(tid)
        tkey = (fid, tid)
        if tid > 0 and tkey in track_info:
            pt, bf, dv = track_info[tkey]
            ptids.append(pt)
            gens.append(gen_of_tid.get(tkey, 0))
            ages.append(frm - bf)
            births.append(bf)
            divs.append(dv)
            roots.append(root_of_tid.get(tkey, tid))
        else:
            ptids.append(0)
            gens.append(None)
            ages.append(None)
            births.append(None)
            divs.append(None)
            roots.append(None)
        scols.append(
            int(spatial_colony_map[ckey])
            if (spatial_colony_map is not None and ckey in spatial_colony_map)
            else None
        )

    updated = cells_df.with_columns(
        [
            pl.Series("track_id", tids, dtype=pl.UInt32),
            pl.Series("parent_track", ptids, dtype=pl.UInt32),
            pl.Series("generation", gens, dtype=pl.UInt16),
            pl.Series("cell_age", ages, dtype=pl.Int32),
            pl.Series("birth_frame", births, dtype=pl.UInt32),
            pl.Series("division_frame", divs, dtype=pl.UInt32),
            pl.Series("clonal_root_id", roots, dtype=pl.UInt32),
            pl.Series("spatial_colony_id", scols, dtype=pl.UInt32),
        ]
    )
    return pl.from_arrow(_schema.validate_cells(_safe_to_arrow(updated)))


# ---------------------------------------------------------------------------
# 5. Hierarchical / Multi-Compartment Object Assignment
# ---------------------------------------------------------------------------


def assign_parent_objects(
    child_cells: pl.DataFrame | pa.Table,
    child_labels: np.ndarray,
    parent_labels: np.ndarray,
    *,
    fov_id: int = 0,
    child_class: str = "cell",
    min_overlap_frac: float = 0.5,
) -> pl.DataFrame:
    """Assign enclosing parent ``cell_key`` and ``object_class`` onto ``child_cells``.

    Supports arbitrary multi-compartment hierarchies such as:
    - Chain -> Cell (*S. pneumoniae*)
    - Host Cell -> Nucleus -> IB -> IBAG (*WuChaoLab*)

    For each child object in ``(fov_id, frame, label)``, finds the parent label
    with maximum pixel overlap in ``parent_labels``; if ``overlap / child_area
    >= min_overlap_frac``, sets ``parent_key = encode_key(fov_id, frame, parent_label)``
    (else ``None``). Sets ``object_class = child_class``.
    """
    df = (
        pl.from_arrow(child_cells)
        if isinstance(child_cells, pa.Table)
        else child_cells.clone()
    )
    c_stack = np.asarray(child_labels)
    p_stack = np.asarray(parent_labels)
    if c_stack.ndim == 2:
        c_stack = c_stack[np.newaxis, ...]
    if p_stack.ndim == 2:
        p_stack = p_stack[np.newaxis, ...]
    if c_stack.shape != p_stack.shape:
        raise ValueError(
            f"child_labels shape {c_stack.shape} != parent_labels shape {p_stack.shape}"
        )
    if df.height == 0:
        return df.with_columns(
            [
                pl.Series("parent_key", [], dtype=pl.UInt64),
                pl.Series("object_class", [], dtype=pl.Utf8),
            ]
        )

    # Map (frame, child_label) -> parent_cell_key via fast overlap_matrix
    best_parent: dict[tuple[int, int], int] = {}
    for t in range(c_stack.shape[0]):
        c_lab = c_stack[t]
        p_lab = p_stack[t]
        if not c_lab.any() or not p_lab.any():
            continue
        c_areas = np.bincount(c_lab.ravel().astype(np.int64))
        ov = overlap_matrix(c_lab, p_lab)
        best_ov: dict[int, tuple[int, int]] = {}
        for r, c, v in zip(ov.row, ov.col, ov.data):
            ri, ci, vi = int(r), int(c), int(v)
            if ri == 0 or ci == 0:
                continue
            prev = best_ov.get(ri)
            if prev is None or vi > prev[0]:
                best_ov[ri] = (vi, ci)
        for ri, (vi, ci) in best_ov.items():
            area = int(c_areas[ri]) if ri < c_areas.size else 0
            if area > 0 and (vi / area) >= float(min_overlap_frac):
                best_parent[(t, ri)] = _keys.encode_key(int(fov_id), t, ci)

    fids = [int(x) for x in df["fov_id"].to_list()]
    frames = [int(x) for x in df["frame"].to_list()]
    labels = [int(x) for x in df["label"].to_list()]
    existing_pk = (
        df["parent_key"].to_list() if "parent_key" in df.columns else [None] * df.height
    )
    existing_cls = (
        df["object_class"].to_list() if "object_class" in df.columns else [None] * df.height
    )

    pkeys: list[int | None] = []
    oclasses: list[str | None] = []
    for idx, (fid, frm, lbl) in enumerate(zip(fids, frames, labels)):
        if fid == int(fov_id):
            pkeys.append(best_parent.get((frm, lbl)))
            oclasses.append(str(child_class))
        else:
            pkeys.append(existing_pk[idx])
            oclasses.append(existing_cls[idx])

    updated = df.with_columns(
        [
            pl.Series("parent_key", pkeys, dtype=pl.UInt64),
            pl.Series("object_class", oclasses, dtype=pl.Utf8),
        ]
    )
    return pl.from_arrow(_schema.validate_cells(_safe_to_arrow(updated)))
