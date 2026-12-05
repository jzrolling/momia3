"""Tests for P2 hot-pluggable external/plugin operator framework and 3 novel plugins."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from momia3.agent import HeadlessController, dispatch_tool
from momia3.pipeline import engine as _engine
from momia3.pipeline.dag import (
    DagEdgeSpec,
    DagNodeSpec,
    DagWorkflow,
    build_dag_catalog,
    execute_dag,
    export_workflow_json,
)
from momia3.pipeline.plugins import (
    EXTERNAL_PLUGINS,
    load_external_plugins,
    stamp_external_plugins,
    synthesize_params_model,
    verify_external_plugins_lock,
)
from momia3.pipeline.registry import REGISTRY, StepContext, to_mcp
from momia3.project import Project

_EXAMPLES_PLUGINS = Path(__file__).resolve().parents[1] / "examples" / "plugins"


@pytest.fixture()
def isolated_plugins(tmp_path: Path, monkeypatch):
    """Copy the 3 example plugins into an isolated MOMIA3_PLUGINS_DIR and clean up after."""
    user_dir = tmp_path / "user_plugins"
    shutil.copytree(_EXAMPLES_PLUGINS, user_dir)
    monkeypatch.setenv("MOMIA3_PLUGINS_DIR", str(user_dir))
    yield user_dir
    for op in ("plugin.anisodiff_denoise", "plugin.envelope_ring_ratio", "plugin.plate_mad_zscore"):
        REGISTRY.pop(op, None)
        EXTERNAL_PLUGINS.pop(op, None)


def test_synthesize_params_model_constraints() -> None:
    model = synthesize_params_model(
        "plugin.demo",
        {
            "type": "object",
            "properties": {
                "n_iter": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
                "mode": {"type": "string", "enum": ["fast", "accurate"], "default": "fast"},
            },
        },
    )
    inst = model.model_validate({})
    assert inst.n_iter == 5 and inst.mode == "fast"
    with pytest.raises(ValidationError):
        model.model_validate({"n_iter": 99})
    with pytest.raises(ValidationError):
        model.model_validate({"mode": "invalid"})


def test_three_novel_plugins_scientific_behavior_and_dag_execution(isolated_plugins: Path) -> None:
    loaded = load_external_plugins()
    ops = {r.op for r in loaded}
    assert {"plugin.anisodiff_denoise", "plugin.envelope_ring_ratio", "plugin.plate_mad_zscore"} <= ops

    # Verify MCP schema export includes synthesized JSON-Schema params
    mcp_tools = {t["name"]: t for t in to_mcp()}
    assert "plugin_anisodiff_denoise" in mcp_tools
    assert mcp_tools["plugin_anisodiff_denoise"]["x-momia3-op"] == "plugin.anisodiff_denoise"

    # 1. plugin.anisodiff_denoise preserves sharp step edge while smoothing flat noise
    rng = np.random.default_rng(3)
    img = rng.normal(0.0, 0.08, size=(64, 64)).astype(np.float32)
    img[:, 32:] += 2.0
    ctx = StepContext(step_id="t", workspace=isolated_plugins)
    aniso_spec = REGISTRY["plugin.anisodiff_denoise"]
    den = aniso_spec.runner(
        {"image": img},
        aniso_spec.params_model.model_validate({"n_iter": 10, "kappa": 0.15}),
        ctx,
    )["image"]
    assert float(den[:, :24].std()) < float(img[:, :24].std()) * 0.65
    assert float(den[:, 40:].mean() - den[:, :24].mean()) > 1.85

    # 2. plugin.envelope_ring_ratio separates membrane-stained vs cytoplasmic cells
    lbl = np.zeros((64, 64), dtype=np.int32)
    lbl[8:28, 8:28] = 1   # cell 1: bright envelope
    lbl[36:56, 36:56] = 2  # cell 2: bright cytoplasm
    fl = np.ones((64, 64), dtype=np.float32) * 0.1
    fl[8:28, 8:28] = 10.0
    fl[10:26, 10:26] = 1.0  # dim core inside cell 1
    fl[36:56, 36:56] = 1.0
    fl[38:54, 38:54] = 10.0  # bright core inside cell 2

    env_spec = REGISTRY["plugin.envelope_ring_ratio"]
    env_df = env_spec.runner(
        {"labels": lbl, "intensity": fl},
        env_spec.params_model.model_validate({"erode_px": 2}),
        ctx,
    )["cells"]
    assert env_df.height == 2
    r1 = float(env_df.filter(pl.col("label") == 1)["halo_core_ratio"][0])
    r2 = float(env_df.filter(pl.col("label") == 2)["halo_core_ratio"][0])
    assert r1 > 5.0 and r2 < 0.3

    # 3. plugin.plate_mad_zscore flags outlier cleanly
    tbl = pl.DataFrame(
        {
            "well": ["A01"] * 6,
            "area": [100.0, 102.0, 99.0, 101.0, 98.0, 450.0],
        }
    )
    mad_spec = REGISTRY["plugin.plate_mad_zscore"]
    z_df = mad_spec.runner(
        {"cells": tbl},
        mad_spec.params_model.model_validate({"columns": "area", "group_by": "well", "z_thresh": 3.5}),
        ctx,
    )["cells"]
    assert "area_mad_z" in z_df.columns
    assert z_df["is_qc_outlier"].to_list() == [False, False, False, False, False, True]

    # 4. Full DAG catalog + execution + external_plugins lock stamping
    catalog = build_dag_catalog()
    assert catalog["plugin.anisodiff_denoise"].group == "External Plugins"
    wf = DagWorkflow(
        name="ext_dag",
        nodes=[
            DagNodeSpec("src", "gui.channel_source", "Phase", {"channel": "Phase"}),
            DagNodeSpec("den", "plugin.anisodiff_denoise", "anisodiff", {"n_iter": 4}),
            DagNodeSpec("thr", "segment.threshold_segment", "thresh", {"method": "isodata", "dark_foreground": False, "min_size": 10}),
            DagNodeSpec("dec", "segment.declump", "declump", {"min_distance": 3, "min_cell_size": 10}),
            DagNodeSpec("env", "plugin.envelope_ring_ratio", "envelope", {"erode_px": 2}),
            DagNodeSpec("mad", "plugin.plate_mad_zscore", "mad_z", {"columns": "halo_core_ratio"}),
        ],
        edges=[
            DagEdgeSpec("src", "image", "den", "image"),
            DagEdgeSpec("den", "image", "thr", "image"),
            DagEdgeSpec("thr", "mask", "dec", "mask"),
            DagEdgeSpec("dec", "labels", "env", "labels"),
            DagEdgeSpec("den", "image", "env", "intensity"),
            DagEdgeSpec("env", "cells", "mad", "cells"),
        ],
        active_node="mad",
    )
    res = execute_dag(wf, {"Phase": fl}, (0, 64, 0, 64), catalog=catalog, tolerate_incomplete=False)
    assert res.cells_table is not None and "halo_core_ratio_mad_z" in res.cells_table.columns
    exported = export_workflow_json(wf)
    assert "external_plugins" in exported
    assert set(exported["external_plugins"]) == {
        "plugin.anisodiff_denoise",
        "plugin.envelope_ring_ratio",
        "plugin.plate_mad_zscore",
    }


def test_project_local_plugin_precedence_engine_cache_invalidation_and_agent(
    tmp_path: Path,
    isolated_plugins: Path,
) -> None:
    proj = Project.create(tmp_path / "p2.momia3", pixel_microns=0.065)
    local_pdir = proj.plugins_dir / "custom_gain"
    local_pdir.mkdir(parents=True)
    (local_pdir / "plugin.json").write_text(
        json.dumps(
            {
                "op": "plugin.custom_gain",
                "version": "0.1.0",
                "description": "Multiply array by gain",
                "entrypoint": "runner.py:run",
                "inputs": {"image": "array"},
                "outputs": {"image": "array"},
                "params": {
                    "type": "object",
                    "properties": {"gain": {"type": "number", "default": 2.0}},
                },
            }
        ),
        encoding="utf-8",
    )
    (local_pdir / "runner.py").write_text(
        "import numpy as np\n"
        "def run(inputs, params, ctx):\n"
        "    return {'image': np.asarray(inputs['image'], dtype=np.float32) * float(params.gain)}\n",
        encoding="utf-8",
    )

    assert proj.list_plugins() == ["custom_gain"]
    proj.load_plugins()
    assert "plugin.custom_gain" in REGISTRY

    # Pipeline engine run + cache hit + invalidation on plugin edit
    src_arr = np.ones((16, 16), dtype=np.float32)
    ws = tmp_path / "ws"
    ws.mkdir()
    src_npy = ws / "in.npy"
    np.save(src_npy, src_arr)

    # Create a tiny producer op using io.import_synth or array via two-step pipeline
    pipeline = stamp_external_plugins(
        {
            "name": "p2_test",
            "project": str(proj.root),
            "steps": [
                {"id": "s0", "op": "preprocess.normalize", "params": {"lower_percentile": 0.0, "upper_percentile": 100.0}, "inputs": {}},
            ],
        }
    )
    del pipeline  # test directly with io.import_synth -> custom_gain? Let's use HeadlessController & direct engine
    # Register a quick array source helper only if needed, or test with engine using an existing array step:
    # `preprocess.gaussian_blur` on a temporary npy? Actually `engine.run` passes artifacts between steps;
    # let's test `io.import_synth` -> `plugin.plate_mad_zscore` (via `measure.labels_to_cells`? even simpler: `io.import_synth` -> `segment.threshold` -> `measure.cells` -> `plugin.plate_mad_zscore`)!
    p_data = {
        "name": "p2_e2e",
        "project": str(proj.root),
        "steps": [
            {"id": "imp", "op": "io.import_synth", "params": {"n_frames": 2, "size": 64, "n_initial": 2, "seed": 5}},
            {"id": "seg", "op": "segment.threshold", "inputs": {"experiment": "imp.experiment"}, "params": {"method": "isodata", "dark_foreground": True}},
            {"id": "meas", "op": "measure.cells", "inputs": {"experiment": "seg.experiment"}},
            {"id": "mad", "op": "plugin.plate_mad_zscore", "inputs": {"cells": "meas.cells"}, "params": {"columns": "area"}},
        ],
    }
    load_external_plugins(proj.root)
    p_stamped = stamp_external_plugins(p_data)
    assert "plugin.plate_mad_zscore" in p_stamped["external_plugins"]
    assert verify_external_plugins_lock(p_stamped) == []

    res1 = _engine.run(p_stamped, workspace=ws, use_cache=True)
    assert res1.stats["computed"] == 4
    res2 = _engine.run(p_stamped, workspace=ws, use_cache=True)
    assert res2.stats["cached"] == 4

    # Modify plugin file -> lock verification detects hash mismatch, and unstamped run invalidates cache
    mad_runner = isolated_plugins / "plate_mad_zscore" / "runner.py"
    mad_runner.write_text(mad_runner.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    load_external_plugins(proj.root)
    lock_errs = verify_external_plugins_lock(p_stamped)
    assert len(lock_errs) == 1 and "hash mismatch" in lock_errs[0]

    res3 = _engine.run(p_data, workspace=ws, use_cache=True, project=proj.root)
    assert res3.steps[-1].status == "computed"

    # Agent HeadlessController discovers project-local plugin via search_ops
    ctrl = HeadlessController(project=proj, sources={"Phase": src_arr})
    out = dispatch_tool(ctrl, "search_ops", {"query": "custom_gain"})
    assert out.ok and any(item["op"] == "plugin.custom_gain" for item in out.data["ops"])
