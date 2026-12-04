"""Unit tests for P1 global MILP cell & colony tracking and reconciliation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from skimage.draw import disk, ellipse

from momia3 import Project
from momia3.ops import track as track_ops
from momia3.ops.track_global import (
    ColonyTrackParams,
    EdgeScorer,
    GlobalCellTrackParams,
    Hypothesis,
    reconcile_cells_tracking,
    solve_lineage_milp,
    track_cells_global,
    track_colonies,
)
from momia3.pipeline import engine as pipeline_engine
from momia3.storage.zarr_store import ExperimentStore


# ---------------------------------------------------------------------------
# Synthetic mask helpers
# ---------------------------------------------------------------------------


def _draw_rod(
    canvas: np.ndarray,
    cy: float,
    cx: float,
    half_len: float,
    half_wid: float,
    angle_rad: float,
    label: int,
) -> None:
    """Paint a rotated elliptical bacterial rod onto a 2D label canvas."""
    rr, cc = ellipse(
        cy,
        cx,
        r_radius=half_wid,
        c_radius=half_len,
        shape=canvas.shape,
        rotation=-angle_rad,
    )
    canvas[rr, cc] = label


def _draw_disk(
    canvas: np.ndarray,
    cy: float,
    cx: float,
    radius: float,
    label: int,
) -> None:
    rr, cc = disk((cy, cx), radius, shape=canvas.shape)
    canvas[rr, cc] = label


# ---------------------------------------------------------------------------
# 1. Global MILP solver
# ---------------------------------------------------------------------------


def test_solve_lineage_milp_flow_conservation_and_optimality() -> None:
    """MILP selects globally optimal division over appear+disappear slack."""
    # Node 0 (frame 0) -> divides into nodes 1 & 2 (frame 1)
    hyps = [
        Hypothesis("appear", (), (0,), cost=0.0),
        Hypothesis("disappear", (0,), (), cost=2.0),
        Hypothesis("appear", (), (1,), cost=2.0),
        Hypothesis("disappear", (1,), (), cost=0.0),
        Hypothesis("appear", (), (2,), cost=2.0),
        Hypothesis("disappear", (2,), (), cost=0.0),
        # Continue is cheap for one daughter, leaving the other to appear (cost 0.1 + 2.0 = 2.1)
        Hypothesis("continue", (0,), (1,), cost=0.1),
        Hypothesis("continue", (0,), (2,), cost=0.2),
        # Division covers both daughters at total cost 0.45 (< 2.1)
        Hypothesis("division", (0,), (1, 2), cost=0.45),
    ]
    chosen = solve_lineage_milp(3, hyps)
    events = {(h.event, h.sources, h.targets) for h in chosen}
    assert ("division", (0,), (1, 2)) in events
    assert ("appear", (), (0,)) in events
    assert ("disappear", (1,), ()) in events
    assert ("disappear", (2,), ()) in events

    # Flow conservation check: every node has exactly 1 incoming & 1 outgoing
    for nid in range(3):
        inc = sum(1 for h in chosen if nid in h.targets)
        out = sum(1 for h in chosen if nid in h.sources)
        assert inc == 1
        assert out == 1


# ---------------------------------------------------------------------------
# 2. Standalone Colony Tracking (binary + instance masks, expansion, 2->1 merge)
# ---------------------------------------------------------------------------


def test_track_colonies_standalone_binary_expansion_and_merge() -> None:
    """Standalone colony tracking on binary masks detects expansion and 2->1 merge."""
    T, H, W = 6, 160, 160
    binary = np.zeros((T, H, W), dtype=bool)

    # Two colonies grow toward each other and physically collide/merge at t=3
    radii = [8, 11, 14, 18, 22, 26]
    for t, r in enumerate(radii):
        if t < 3:
            _draw_disk(binary[t], 80, 62, r, True)
            _draw_disk(binary[t], 80, 98, r, True)
        else:
            # Overlapping disks merge into a single connected component
            _draw_disk(binary[t], 80, 62, r, True)
            _draw_disk(binary[t], 80, 98, r, True)

    res = track_colonies(
        binary,
        ColonyTrackParams(dilation_radius_px=0, min_colony_area_px=20),
        fov_id=0,
    )
    assert res.colony_masks.shape == (T, H, W)
    assert res.colonies.height > 0
    assert res.colony_edges.height > 0

    events = res.colony_edges["event"].to_list()
    assert "merge" in events, f"Expected merge event, got {events}"

    # Verify positive radial expansion on continue edges
    cont = res.colony_edges.filter(pl.col("event") == "continue")
    assert cont.height > 0
    assert float(cont["radial_scale"].mean()) > 1.05

    # Verify persistent colony_track_id before merge (2 tracks) -> 1 track after merge
    t0_ids = set(res.colonies.filter(pl.col("frame") == 0)["colony_track_id"].to_list())
    t5_ids = set(res.colonies.filter(pl.col("frame") == 5)["colony_track_id"].to_list())
    assert len(t0_ids) == 2
    assert len(t5_ids) == 1
    # Merged colony inherits one of the two parent track IDs
    assert t5_ids.issubset(t0_ids)


def test_track_colonies_on_instance_masks_with_gap() -> None:
    """Colony tracker handles instance label stacks and 1-frame flicker gap."""
    T, H, W = 5, 100, 100
    labels = np.zeros((T, H, W), dtype=np.uint32)
    for t in (0, 1, 3, 4):  # frame 2 intentionally blank (flicker)
        _draw_rod(labels[t], 50 + t, 50 + t, 6, 3, 0.0, 1)
        _draw_rod(labels[t], 50 + t, 58 + t, 6, 3, 0.0, 2)

    res = track_colonies(
        labels,
        ColonyTrackParams(dilation_radius_px=4, gap_close=2, min_colony_area_px=15),
    )
    assert "gap" in res.colony_edges["event"].to_list()
    unique_tids = set(res.colonies["colony_track_id"].to_list())
    assert len(unique_tids) == 1


# ---------------------------------------------------------------------------
# 3. Standalone Global Cell Tracking (division, V-snapping, gap, reconciliation)
# ---------------------------------------------------------------------------


def test_track_cells_global_standalone_division_and_v_snapping() -> None:
    """Standalone cell tracker detects V-snapping division and reconciles lineage."""
    T, H, W = 5, 120, 120
    stack = np.zeros((T, H, W), dtype=np.uint32)

    # Frame 0..2: single horizontal rod growing along x
    _draw_rod(stack[0], 60, 60, 10, 3.5, 0.0, 1)
    _draw_rod(stack[1], 60, 60, 12, 3.5, 0.0, 1)
    _draw_rod(stack[2], 60, 60, 14, 3.5, 0.0, 1)

    # Frame 3..4: V-snapping division! Daughters hinged at (60, 60) rotated +-35 deg
    ang = np.deg2rad(35.0)
    d1_cy, d1_cx = 60 - 7 * np.sin(ang), 60 - 7 * np.cos(ang)
    d2_cy, d2_cx = 60 - 7 * np.sin(ang), 60 + 7 * np.cos(ang)
    _draw_rod(stack[3], d1_cy, d1_cx, 7.5, 3.5, -ang, 1)
    _draw_rod(stack[3], d2_cy, d2_cx, 7.5, 3.5, +ang, 2)
    _draw_rod(stack[4], d1_cy - 0.5, d1_cx - 0.5, 8.0, 3.5, -ang, 1)
    _draw_rod(stack[4], d2_cy - 0.5, d2_cx + 0.5, 8.0, 3.5, +ang, 2)

    res = track_cells_global(stack, params=GlobalCellTrackParams())
    div_edges = res.edges.filter(pl.col("event") == "division")
    assert div_edges.height == 2, f"Expected 2 division edges (1->2), got {res.edges}"

    # Verify tracks table
    assert res.tracks.height == 3
    mother = res.tracks.filter(pl.col("parent_track") == 0)
    daughters = res.tracks.filter(pl.col("parent_track") != 0)
    assert mother.height == 1
    assert daughters.height == 2
    assert mother["fate"][0] == "divide"
    assert mother["division_frame"][0] == 3
    mother_tid = int(mother["track_id"][0])
    assert set(daughters["parent_track"].to_list()) == {mother_tid}

    # Verify reconciled cells table
    assert "generation" in res.cells.columns
    assert "cell_age" in res.cells.columns
    assert "clonal_root_id" in res.cells.columns
    assert "spatial_colony_id" in res.cells.columns

    # No colony prior -> spatial_colony_id is all null
    assert res.cells["spatial_colony_id"].null_count() == res.cells.height

    # Founder has generation=0, daughters have generation=1 and clonal_root_id=mother_tid
    f0 = res.cells.filter(pl.col("frame") == 0)
    f4 = res.cells.filter(pl.col("frame") == 4)
    assert f0["generation"].to_list() == [0]
    assert f0["cell_age"].to_list() == [0]
    assert sorted(f4["generation"].to_list()) == [1, 1]
    assert set(f4["clonal_root_id"].to_list()) == {mother_tid}
    assert sorted(f4["cell_age"].to_list()) == [1, 1]


def test_track_cells_global_gap_closing() -> None:
    """1-frame segmentation dropout is bridged via MILP gap-closing."""
    T, H, W = 5, 100, 100
    stack = np.zeros((T, H, W), dtype=np.uint32)
    for t in (0, 1, 3, 4):  # frame 2 missing
        _draw_rod(stack[t], 50, 40 + 2 * t, 8, 3.5, 0.0, 1)

    res = track_cells_global(stack, params=GlobalCellTrackParams(gap_close=2))
    assert "gap" in res.edges["event"].to_list()
    assert res.tracks.height == 1
    assert set(res.cells["track_id"].to_list()) == {1}


def test_track_cells_global_respects_include_false() -> None:
    """Cells marked include=False are excluded from tracking without drifting track IDs."""
    T, H, W = 3, 100, 100
    stack = np.zeros((T, H, W), dtype=np.uint32)
    for t in range(T):
        _draw_rod(stack[t], 30, 30 + t, 7, 3, 0.0, 1)
        _draw_rod(stack[t], 70, 70 + t, 7, 3, 0.0, 2)

    # First run to get canonical cells table, then mark label=1 as include=False
    base = track_cells_global(stack)
    masked_cells = base.cells.with_columns(
        pl.when(pl.col("label") == 1).then(False).otherwise(True).alias("include")
    )
    res = track_cells_global(stack, cells_table=masked_cells)
    assert res.tracks.height == 1
    inc_rows = res.cells.filter(pl.col("include"))
    exc_rows = res.cells.filter(~pl.col("include"))
    assert set(inc_rows["track_id"].to_list()) == {1}
    assert set(exc_rows["track_id"].to_list()) == {0}
    assert exc_rows["generation"].null_count() == exc_rows.height


# ---------------------------------------------------------------------------
# 4. Coupled Colony -> Cell Tracking (advection + spatial_colony_id)
# ---------------------------------------------------------------------------


def test_coupled_colony_to_cell_tracking_advection_and_spatial_colony_id() -> None:
    """Coupled colony prior advects translating colony cells and sets spatial_colony_id."""
    T, H, W = 4, 160, 160
    stack = np.zeros((T, H, W), dtype=np.uint32)

    # Colony translates by dx=+14 px/frame (larger than tight cell gate of 10 px!)
    # With colony prior, advection removes the +14 px bulk shift so cells link cleanly.
    offsets = [(0, -10), (0, 10), (-10, 0), (10, 0)]
    for t in range(T):
        cx0 = 40 + 14 * t
        cy0 = 80
        for lbl, (dy, dx) in enumerate(offsets, start=1):
            _draw_rod(stack[t], cy0 + dy, cx0 + dx, 5, 3, 0.0, lbl)

    col_res = track_colonies(
        stack,
        ColonyTrackParams(dilation_radius_px=8, max_distance_px=40.0, min_colony_area_px=20),
    )
    assert col_res.colonies.height == T
    assert len(set(col_res.colonies["colony_track_id"].to_list())) == 1

    # Tight cell max_distance_px=10.0 fails without colony advection, succeeds with it
    tight_params = GlobalCellTrackParams(max_distance_px=10.0, gap_close=0)
    res_uncoupled = track_cells_global(stack, params=tight_params, colony_prior=None)
    res_coupled = track_cells_global(stack, params=tight_params, colony_prior=col_res)

    assert res_coupled.tracks.height == 4
    assert res_uncoupled.tracks.height > 4  # broken tracks without advection
    assert res_coupled.cells["spatial_colony_id"].null_count() == 0
    assert set(res_coupled.cells["spatial_colony_id"].to_list()) == {1}


# ---------------------------------------------------------------------------
# 5. Pluggable EdgeScorer protocol
# ---------------------------------------------------------------------------


class _ConstantContinueScorer:
    """Minimal custom EdgeScorer linking identical labels across frames."""

    def score_frame_pair(
        self,
        src_nodes: list[dict],
        dst_nodes: list[dict],
        overlap_map: dict[tuple[int, int], int],
        params: GlobalCellTrackParams,
    ) -> list[Hypothesis]:
        del overlap_map, params
        hyps: list[Hypothesis] = []
        dst_by_lbl = {n["label"]: n["node_idx"] for n in dst_nodes}
        for nu in src_nodes:
            w = dst_by_lbl.get(nu["label"])
            if w is not None:
                hyps.append(
                    Hypothesis("continue", (nu["node_idx"],), (w,), cost=0.05, confidence=0.95)
                )
        return hyps


def test_custom_edge_scorer_injection() -> None:
    """Custom EdgeScorer protocol integrates seamlessly with track_cells_global."""
    scorer: EdgeScorer = _ConstantContinueScorer()
    T, H, W = 3, 80, 80
    stack = np.zeros((T, H, W), dtype=np.uint32)
    # Cell jumps 40 px per frame (beyond default gate), but custom scorer matches by label
    for t in range(T):
        _draw_rod(stack[t], 40, 10 + 30 * t, 5, 3, 0.0, 7)

    res = track_cells_global(stack, scorer=scorer)
    assert res.tracks.height == 1
    assert res.edges.filter(pl.col("event") == "continue").height == 2


# ---------------------------------------------------------------------------
# 6. Project colony tables roundtrip
# ---------------------------------------------------------------------------


def test_project_colony_tables_roundtrip(tmp_path: Path) -> None:
    """Project persists and scans colonies & colony_edges parquet shards."""
    proj = Project.create(tmp_path / "demo.momia", pixel_microns=0.065)
    stack = np.zeros((3, 80, 80), dtype=np.uint32)
    for t in range(3):
        _draw_disk(stack[t], 40, 40 + 2 * t, 8 + t, 1)

    res = track_colonies(stack, ColonyTrackParams(min_colony_area_px=10), fov_id=0)
    proj.write_colonies(res.colonies, partition_key="fov_0000")
    proj.write_colony_edges(res.colony_edges, partition_key="fov_0000")

    loaded_col = proj.scan_colonies().collect()
    loaded_edges = proj.scan_colony_edges().collect()
    assert loaded_col.height == res.colonies.height
    assert loaded_edges.height == res.colony_edges.height

    summary = proj.summary()
    assert summary["table_shards"]["colonies"] == 1
    assert summary["table_shards"]["colony_edges"] == 1


# ---------------------------------------------------------------------------
# 7. Pipeline steps: track.colonies, track.cells_global, track.reconcile
# ---------------------------------------------------------------------------


def test_pipeline_steps_decoupled_and_coupled(tmp_path: Path) -> None:
    """Registered pipeline steps run standalone and coupled via pipeline.engine."""
    # 1) Coupled pipeline: io.import_synth -> segment.threshold -> measure.cells
    #                      -> track.colonies -> track.cells_global
    coupled_pipe = {
        "name": "p1_coupled",
        "workspace": str(tmp_path / "ws_coupled"),
        "steps": [
            {
                "id": "src",
                "op": "io.import_synth",
                "params": {"n_frames": 4, "seed": 0},
            },
            {
                "id": "seg",
                "op": "segment.threshold",
                "inputs": {"experiment": "src.experiment"},
            },
            {
                "id": "meas",
                "op": "measure.cells",
                "inputs": {"experiment": "seg.experiment"},
            },
            {
                "id": "col",
                "op": "track.colonies",
                "params": {"min_colony_area_px": 15},
                "inputs": {"experiment": "seg.experiment"},
            },
            {
                "id": "cell_trk",
                "op": "track.cells_global",
                "inputs": {
                    "experiment": "seg.experiment",
                    "cells": "meas.cells",
                    "colonies": "col.colonies",
                    "colony_edges": "col.colony_edges",
                },
            },
        ],
    }
    assert pipeline_engine.validate(coupled_pipe) == []
    res_coupled = pipeline_engine.run(coupled_pipe)
    cells_out = pl.from_arrow(res_coupled.outputs["cell_trk"]["cells"])
    assert cells_out.height > 0
    assert (cells_out["track_id"] > 0).all()
    assert cells_out["spatial_colony_id"].null_count() == 0

    # 2) Standalone cell tracking (no track.colonies step) + track.reconcile
    standalone_pipe = {
        "name": "p1_standalone",
        "workspace": str(tmp_path / "ws_standalone"),
        "steps": [
            {
                "id": "src",
                "op": "io.import_synth",
                "params": {"n_frames": 4, "seed": 0},
            },
            {
                "id": "seg",
                "op": "segment.threshold",
                "inputs": {"experiment": "src.experiment"},
            },
            {
                "id": "meas",
                "op": "measure.cells",
                "inputs": {"experiment": "seg.experiment"},
            },
            {
                "id": "cell_trk",
                "op": "track.cells_global",
                "inputs": {
                    "experiment": "seg.experiment",
                    "cells": "meas.cells",
                },
            },
            {
                "id": "rec",
                "op": "track.reconcile",
                "inputs": {
                    "cells": "meas.cells",
                    "edges": "cell_trk.edges",
                    "tracks": "cell_trk.tracks",
                },
            },
        ],
    }
    assert pipeline_engine.validate(standalone_pipe) == []
    res_standalone = pipeline_engine.run(standalone_pipe)
    rec_cells = pl.from_arrow(res_standalone.outputs["rec"]["cells"])
    assert rec_cells.height == cells_out.height
    assert (rec_cells["track_id"] > 0).all()
    assert rec_cells["spatial_colony_id"].null_count() == rec_cells.height


# ---------------------------------------------------------------------------
# 8. Hierarchical / Multi-Compartment Object Support (P1 completion)
# ---------------------------------------------------------------------------


def test_hierarchical_multi_compartment_assignment() -> None:
    """assign_parent_objects links Host Cell -> Nucleus -> IB cleanly."""
    from momia3 import keys as _keys
    from momia3 import schema as _schema
    from momia3.ops.measure import labels_to_cells
    from momia3.ops.track_global import assign_parent_objects

    # Schema factory & validation support optional hierarchy columns
    empty_h = _schema.empty_cells_table(include_hierarchy=True)
    assert "parent_key" in empty_h.column_names
    assert "object_class" in empty_h.column_names

    H, W = 120, 120
    host_lab = np.zeros((1, H, W), dtype=np.uint32)
    nuc_lab = np.zeros((1, H, W), dtype=np.uint32)
    ib_lab = np.zeros((1, H, W), dtype=np.uint32)

    # Host cell 1 at (60, 60) radius 35; Nucleus 1 inside host; IB 1 inside nucleus; IB 2 outside
    _draw_disk(host_lab[0], 60, 60, 35, 1)
    _draw_disk(nuc_lab[0], 60, 60, 18, 1)
    _draw_disk(ib_lab[0], 58, 58, 5, 1)
    _draw_disk(ib_lab[0], 10, 10, 4, 2)  # outside host/nucleus

    nuc_cells = pl.from_arrow(labels_to_cells(nuc_lab[0], fov_id=0, frame=0))
    ib_cells = pl.from_arrow(labels_to_cells(ib_lab[0], fov_id=0, frame=0))

    nuc_assigned = assign_parent_objects(
        nuc_cells, nuc_lab, host_lab, fov_id=0, child_class="nucleus"
    )
    ib_assigned = assign_parent_objects(
        ib_cells, ib_lab, nuc_lab, fov_id=0, child_class="ib"
    )

    expected_host_key = _keys.encode_key(0, 0, 1)
    expected_nuc_key = _keys.encode_key(0, 0, 1)

    assert nuc_assigned["object_class"].to_list() == ["nucleus"]
    assert nuc_assigned["parent_key"].to_list() == [expected_host_key]

    ib_by_lbl = {
        int(r["label"]): (r["parent_key"], r["object_class"])
        for r in ib_assigned.select(["label", "parent_key", "object_class"]).iter_rows(named=True)
    }
    assert ib_by_lbl[1] == (expected_nuc_key, "ib")
    assert ib_by_lbl[2] == (None, "ib")
