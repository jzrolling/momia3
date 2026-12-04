"""Tests for P0: Project pipeline integration, CLI subcommands, and GUI save-back."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from skimage.draw import ellipse
from typer.testing import CliRunner

from momia3 import Project
from momia3.pipeline import cli as pipeline_cli
from momia3.pipeline import engine as pipeline_engine


def _make_raw_tiff_dir(base: Path) -> Path:
    """Create a read-only raw folder with two small synthetic timelapse TIFFs."""
    raw_dir = base / "raw_data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(("wellA1_fov0.tif", "wellB1_fov1.tif")):
        T, H, W = 3, 96, 96
        stack = np.full((T, H, W), 40, dtype=np.uint16)
        for t in range(T):
            rr, cc = ellipse(48, 36 + 4 * t, 4, 10, shape=(H, W))
            stack[t, rr, cc] = 220 + idx * 10
        tifffile.imwrite(raw_dir / name, stack, imagej=True, metadata={"axes": "TYX"})
    return raw_dir


# ---------------------------------------------------------------------------
# 1. Project-native Pipeline Execution
# ---------------------------------------------------------------------------


def test_project_pipeline_end_to_end(tmp_path: Path) -> None:
    """Project-native pipeline streams raw TIFFs -> calibrations -> labels -> tables."""
    raw_dir = _make_raw_tiff_dir(tmp_path)
    proj_dir = tmp_path / "exp.momia3"
    proj = Project.create(proj_dir, name="P0 Demo", pixel_microns=0.065)
    proj.register_raw_root("raw0", raw_dir)
    proj.register_fovs(raw_dir, root_name="raw0", batch_id="batch1")

    # Save a flatfield calibration so on-the-fly replay is exercised
    proj.save_basic_calibration(
        "batch1",
        flatfield=np.ones((96, 96), dtype=np.float32),
        channels=proj.channels or ["ch0"],
        used_fov_ids=[0, 1],
    )

    pipe = {
        "name": "p0_project_pipeline",
        "project": str(proj_dir),
        "steps": [
            {
                "id": "seg",
                "op": "project.segment_threshold",
                "params": {"method": "isodata", "invert": True, "min_size": 10},
            },
            {
                "id": "meas",
                "op": "measure.cells",
                "params": {"include_intensity": False},
                "inputs": {"experiment": "seg.experiment"},
            },
            {
                "id": "col",
                "op": "track.colonies",
                "params": {"min_colony_area_px": 10},
                "inputs": {"experiment": "seg.experiment"},
            },
            {
                "id": "trk",
                "op": "track.cells_global",
                "inputs": {
                    "experiment": "seg.experiment",
                    "cells": "meas.cells",
                    "colonies": "col.colonies",
                    "colony_edges": "col.colony_edges",
                },
            },
            {
                "id": "save",
                "op": "project.persist_tables",
                "inputs": {
                    "cells": "trk.cells",
                    "edges": "trk.edges",
                    "tracks": "trk.tracks",
                    "colonies": "col.colonies",
                    "colony_edges": "col.colony_edges",
                },
            },
        ],
    }

    assert pipeline_engine.validate(pipe) == []
    res = pipeline_engine.run(pipe)
    assert res.workspace == proj_dir.resolve()
    assert res.stats["computed"] == 5

    # Reload Project and verify compressed labels + partitioned tables
    reloaded = Project.open(proj_dir, read_only=True)
    assert len(reloaded.labeled_fov_ids) == 2
    assert reloaded.get_labels(0).shape == (3, 96, 96)
    cells = reloaded.scan_cells().collect()
    colonies = reloaded.scan_colonies().collect()
    assert cells.height > 0
    assert colonies.height > 0
    assert (cells["track_id"] > 0).all()
    assert cells["spatial_colony_id"].null_count() == 0

    summary = reloaded.summary()
    assert summary["table_shards"]["cells"] == 2
    assert summary["table_shards"]["colonies"] == 2


# ---------------------------------------------------------------------------
# 2. CLI `momia3 project` Subcommands
# ---------------------------------------------------------------------------


def test_cli_project_create_info_verify_run(tmp_path: Path) -> None:
    """CLI `momia3 project create / info / verify / run` works end-to-end."""
    runner = CliRunner()
    raw_dir = _make_raw_tiff_dir(tmp_path)
    proj_dir = tmp_path / "cli_exp.momia3"

    # 1) create
    r_create = runner.invoke(
        pipeline_cli.app,
        [
            "project",
            "create",
            str(proj_dir),
            "--name",
            "CLI Demo",
            "--raw-dir",
            str(raw_dir),
        ],
    )
    assert r_create.exit_code == 0, r_create.output
    assert "FOVs registered: 2" in r_create.output

    # 2) info --json
    r_info = runner.invoke(
        pipeline_cli.app, ["project", "info", str(proj_dir), "--json"]
    )
    assert r_info.exit_code == 0, r_info.output
    info = json.loads(r_info.output)
    assert info["name"] == "CLI Demo"
    assert info["n_fovs"] == 2

    # 3) verify (pass)
    r_verify = runner.invoke(pipeline_cli.app, ["project", "verify", str(proj_dir)])
    assert r_verify.exit_code == 0, r_verify.output
    assert "OK: 2 FOV(s) verified" in r_verify.output

    # 4) run pipeline JSON directly against project
    pipe_path = tmp_path / "pipe.json"
    pipe_path.write_text(
        json.dumps(
            {
                "name": "cli_seg",
                "steps": [
                    {
                        "id": "seg",
                        "op": "project.segment_threshold",
                        "params": {"method": "isodata", "invert": True, "min_size": 10},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r_run = runner.invoke(
        pipeline_cli.app,
        ["project", "run", str(proj_dir), str(pipe_path), "--workers", "1"],
    )
    assert r_run.exit_code == 0, r_run.output
    assert Project.open(proj_dir, read_only=True).n_labeled_fovs if hasattr(Project, "n_labeled_fovs") else len(Project.open(proj_dir, read_only=True).labeled_fov_ids) == 2


# ---------------------------------------------------------------------------
# 3. GUI ProjectSidebar Save-Back
# ---------------------------------------------------------------------------


def test_gui_project_sidebar_save_back(tmp_path: Path) -> None:
    """ProjectSidebar saves labels and pipeline JSON back into the active Project."""
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication

    from momia3.gui.project import ProjectSidebar

    app = QApplication.instance() or QApplication([])
    del app

    raw_dir = _make_raw_tiff_dir(tmp_path)
    proj_dir = tmp_path / "gui_save.momia3"
    proj = Project.create(proj_dir, name="GUI SaveBack")
    proj.register_raw_root("raw0", raw_dir)
    proj.register_fovs(raw_dir, root_name="raw0")

    sidebar = ProjectSidebar(proj_dir)
    assert sidebar.active_project is not None
    assert sidebar.save_labels_button.isVisibleTo(sidebar)

    # Save edited 2D labels back for FOV 0
    edited = np.zeros((96, 96), dtype=np.uint16)
    edited[20:40, 20:40] = 1
    saved_fov = sidebar.save_labels_to_project(edited, fov_id=0)
    assert saved_fov == 0
    assert 0 in Project.open(proj_dir, read_only=True).labeled_fov_ids

    # Save pipeline JSON back into Project
    out_json = sidebar.save_pipeline_to_project("my_dag", {"name": "my_dag", "steps": []})
    assert out_json.is_file()
    assert "my_dag" in Project.open(proj_dir, read_only=True).list_pipelines()
    sidebar.close()
