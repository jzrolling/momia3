"""Headless tests for ``momia3.pipeline.dag`` and ``momia3.agent`` Step 1 core."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from momia3.agent import (
    HeadlessController,
    PixelBudgetPolicy,
    build_node_l0_context,
    build_roi_l0_context,
    compute_cells_qc_flags,
    dispatch_tool,
    get_tools_for_toolsets,
    prune_conversation_images,
    register_context_provider,
    render_detail_crop,
    render_node_diptych,
    render_roi_per_channel,
    to_gemini_tools,
    to_openai_tools,
)
from momia3.agent.context import CONTEXT_PROVIDERS
from momia3.pipeline.dag import (
    DagEdgeSpec,
    DagNodeSpec,
    DagWorkflow,
    build_dag_catalog,
    build_dag_template,
    execute_dag,
    export_workflow_json,
    load_workflow_json,
    render_micro_thumbnail_rgb,
    validate_dag,
)
from momia3.project import Project


def _synthetic_bacterial_sources(shape: tuple[int, int] = (160, 180)) -> dict[str, np.ndarray]:
    """Generate synthetic phase-contrast (dark fg) + fluorescence (bright fg) frames."""
    rng = np.random.default_rng(42)
    h, w = shape
    phase = rng.normal(1.0, 0.02, size=(h, w)).astype(np.float32)
    fl = rng.normal(0.05, 0.01, size=(h, w)).astype(np.float32)

    # Several rod-like bacteria + one big merged clump at (110, 120)
    rods = [
        (28, 44, 30, 56),
        (60, 74, 42, 72),
        (40, 54, 96, 124),
        (96, 126, 102, 138),  # big clump (>2.4x median area)
    ]
    for y0, y1, x0, x1 in rods:
        phase[y0:y1, x0:x1] -= 0.45
        fl[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2] += 0.8

    return {"Phase": phase, "FITC": fl}


def test_pipeline_dag_has_zero_qt_or_napari_imports() -> None:
    code = (
        "import sys; "
        "import momia3.pipeline.dag as d; "
        "import momia3.agent as a; "
        "bad = [m for m in ('qtpy', 'PyQt6', 'PySide6', 'napari') if m in sys.modules]; "
        "assert not bad, f'GUI modules imported: {bad}'; "
        "assert len(d.build_dag_catalog()) >= 20; "
        "assert len(a.get_tools_for_toolsets()) == 10"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_headless_dag_execution_and_numpy_pil_thumbnails() -> None:
    sources = _synthetic_bacterial_sources()
    catalog = build_dag_catalog()
    wf = build_dag_template("Dual-Channel Blobs", ["Phase", "FITC"])
    assert validate_dag(wf, catalog) == []

    res = execute_dag(wf, sources, bounds=(0, 160, 0, 180), catalog=catalog, tolerate_incomplete=False)
    assert not res.cancelled
    assert res.cells_table is not None and res.cells_table.height >= 3
    for nid, out in res.node_outputs.items():
        assert out.thumbnail is None  # Qt-free core leaves QImage field unset
        assert out.thumbnail_rgb is not None
        assert out.thumbnail_rgb.ndim == 3 and out.thumbnail_rgb.shape[2] == 3
        assert out.thumbnail_rgb.dtype == np.uint8

    # Vector outlines/midlines RGB rendering uses NumPy + Pillow cleanly
    pts = [np.array([[10.0, 10.0], [10.0, 40.0], [22.0, 40.0], [22.0, 10.0]])]
    rgb_out = render_micro_thumbnail_rgb("outlines", pts)
    rgb_mid = render_micro_thumbnail_rgb("midlines", pts)
    assert int(rgb_out.max()) > 50 and int(rgb_mid.max()) > 50

    payload = export_workflow_json(wf)
    reloaded = load_workflow_json(payload)
    assert [n.id for n in reloaded.nodes] == [n.id for n in wf.nodes]


def test_snapshots_per_channel_diptych_and_detail_crop() -> None:
    sources = _synthetic_bacterial_sources()
    budget = PixelBudgetPolicy(max_grid_width=768, max_single_edge=512, vision_pack_mode="grid")
    packet = render_roi_per_channel(sources, (0, 160, 0, 180), pixel_microns=0.065, budget=budget)
    assert len(packet.attachments) == 1
    att = packet.attachments[0]
    assert att.kind == "roi_channels"
    assert att.width <= 768
    decoded = Image.open(io.BytesIO(att.to_png_bytes()))
    assert decoded.size == (att.width, att.height)

    by_name = {c.name: c for c in packet.channels}
    assert by_name["Phase"].polarity_hint == "dark_foreground"
    assert by_name["FITC"].polarity_hint == "bright_foreground"

    # Separate mode respects max_images_per_turn
    sep = render_roi_per_channel(sources, (0, 160, 0, 180), pack_mode="separate", budget=PixelBudgetPolicy(max_images_per_turn=1))
    assert len(sep.attachments) == 1

    # Diptych & detail crop
    wf = build_dag_template("Phase Bacteria", ["Phase"])
    res = execute_dag(wf, sources, (0, 160, 0, 180), tolerate_incomplete=False)
    diptych = render_node_diptych("declump", wf, res, sources, (0, 160, 0, 180), pixel_microns=0.065)
    assert diptych.kind == "node_diptych"
    assert diptych.width <= 768
    assert diptych.metadata["upstream_id"] == "thresh"

    crop = render_detail_crop(
        sources["Phase"],
        (111.0, 120.0),
        overlay_kind="labels",
        overlay_data=res.node_outputs["declump"].data,
        pixel_microns=0.065,
    )
    assert crop.kind == "detail_crop"
    assert crop.width == 256


def test_qc_telemetry_l0_context_and_visual_window_pruning() -> None:
    lbl = np.zeros((100, 100), dtype=np.int32)
    lbl[10:15, 10:15] = 1   # 25 px
    lbl[25:30, 25:30] = 2   # 25 px
    lbl[40:45, 40:45] = 3   # 25 px
    lbl[55:80, 55:80] = 4   # 625 px (>2.4x median -> clump!)
    qc = compute_cells_qc_flags(label_stack=lbl)
    assert qc.n_objects == 4
    assert qc.large_clump_count == 1
    assert qc.largest_anomaly_yx is not None
    assert 60.0 <= qc.largest_anomaly_yx[0] <= 75.0
    assert any("CLUMPS" in w for w in qc.warnings)

    # Pluggable ContextProvider extension seam
    try:
        register_context_provider("test_ext", lambda state: {"plate_id": state.get("plate", "P1")})
        sources = _synthetic_bacterial_sources()
        wf = build_dag_template("Phase Bacteria", ["Phase"])
        res = execute_dag(wf, sources, (0, 160, 0, 180))
        l0 = build_node_l0_context(
            "declump",
            wf,
            build_dag_catalog(),
            res,
            max_hops=1,
            state_for_providers={"plate": "96W_01"},
        )
        assert l0["node"]["id"] == "declump"
        assert [u["id"] for u in l0["upstream"]] == ["thresh"]
        assert [d["id"] for d in l0["downstream"]] == ["measure"]
        assert l0["extensions"]["test_ext"]["plate_id"] == "96W_01"
    finally:
        CONTEXT_PROVIDERS.pop("test_ext", None)

    # Sliding window pruning
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "turn 1"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}, "caption": "old diptych"},
            ],
        },
        {"role": "assistant", "content": "tuned sigma"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "turn 2"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}, "caption": "latest diptych"},
            ],
        },
    ]
    pruned = prune_conversation_images(msgs, keep_recent_turns=1)
    assert pruned[0]["content"][1]["type"] == "text"
    assert "old diptych" in pruned[0]["content"][1]["text"]
    assert pruned[2]["content"][1]["type"] == "image_url"


def test_headless_controller_tools_upstream_fix_and_project_compile(tmp_path: Path) -> None:
    sources = _synthetic_bacterial_sources()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    stack = np.stack([sources["Phase"], sources["FITC"]], axis=0)
    tif_path = raw_dir / "fov0.tif"
    tifffile.imwrite(tif_path, stack, metadata={"axes": "CYX"})

    proj_dir = tmp_path / "exp.momia3"
    proj = Project.create(proj_dir, pixel_microns=0.065)
    proj.register_fovs([tif_path])

    ctrl = HeadlessController(project=proj, auto_confirm=False)
    assert len(get_tools_for_toolsets(["workspace", "image_dag"])) == 10
    assert len(to_openai_tools()) == 10
    assert len(to_gemini_tools()) == 10

    # 1. inspect_project
    out_proj = dispatch_tool(ctrl, "inspect_project", {})
    assert out_proj.ok and out_proj.data["n_fovs"] == 1
    ch0 = out_proj.data["channels"][0]

    # 2. perceive_roi
    out_roi = dispatch_tool(ctrl, "perceive_roi", {"pack_mode": "grid"})
    assert out_roi.ok and len(out_roi.attachments) == 1

    # 3. search_ops (L1)
    out_ops = dispatch_tool(ctrl, "search_ops", {"query": "gaussian", "limit": 5})
    assert out_ops.ok and any(item["op"] == "preprocess.gaussian_blur" for item in out_ops.data["ops"])

    # 4. select_starter_framework
    out_start = dispatch_tool(
        ctrl,
        "select_starter_framework",
        {"template_name": "Phase Bacteria", "primary_channel": ch0, "dark_foreground": True},
    )
    assert out_start.ok and out_start.workflow_mutated

    # 5. inspect_node focused on measure -> patch upstream thresh -> flagged as [Upstream Fix]
    out_insp = dispatch_tool(ctrl, "inspect_node", {"node_id": "measure", "zoom_crop": True, "hops": 2})
    assert out_insp.ok and len(out_insp.attachments) >= 1
    assert any(u["id"] == "thresh" for u in out_insp.data["upstream"])

    ctrl.set_focus_node_id("measure")
    out_patch = dispatch_tool(ctrl, "patch_node_params", {"node_id": "thresh", "params": {"local_offset": 0.05}})
    assert out_patch.ok and out_patch.workflow_mutated
    assert out_patch.upstream_fix_nodes == ["thresh"]
    assert out_patch.data["upstream_fix"] is True

    # 6. Validation self-correction hint on bad param
    bad_patch = dispatch_tool(ctrl, "patch_node_params", {"node_id": "blur", "params": {"sigma": -5.0}})
    assert not bad_patch.ok and "Constraints:" in (bad_patch.error or "")

    # 7. edit_workflow_graph rejects incompatible edge cleanly without mutating workflow
    wf_before = ctrl.get_workflow()
    bad_graph = dispatch_tool(
        ctrl,
        "edit_workflow_graph",
        {
            "add_edges": [
                {"src_node": "src_phase", "src_port": "image", "dst_node": "declump", "dst_port": "mask"}
            ]
        },
    )
    assert not bad_graph.ok and "Incompatible port types" in (bad_graph.error or "")
    assert len(ctrl.get_workflow().edges) == len(wf_before.edges)

    # 8. Undo restores previous params
    assert ctrl.undo() is True
    assert ctrl.get_workflow().node_map()["thresh"].params["local_offset"] == 0.06

    # 9. compile_project_pipeline blocks without confirmation, succeeds once confirmed
    denied = dispatch_tool(ctrl, "compile_project_pipeline", {"name": "phase_v1"})
    assert not denied.ok and denied.confirmation_required

    ctrl.auto_confirm = True
    compiled = dispatch_tool(ctrl, "compile_project_pipeline", {"name": "phase_v1"})
    assert compiled.ok
    saved_file = Path(compiled.data["saved_path"])
    assert saved_file.is_file()
    loaded_json = json.loads(saved_file.read_text(encoding="utf-8"))
    assert len(loaded_json["steps"]) == len(ctrl.get_workflow().nodes)


def test_compile_project_pipeline_without_project_fails_and_qc_flags_noise() -> None:
    sources = _synthetic_bacterial_sources(shape=(128, 128))
    mem_ctrl = HeadlessController(sources=sources, pixel_microns=0.05, auto_confirm=True)
    res = dispatch_tool(mem_ctrl, "compile_project_pipeline", {"name": "unsaved"})
    assert not res.ok
    assert "NOT saved" in (res.error or "")
    assert res.data["saved_path"] is None
    assert len(res.data["pipeline_preview"]["steps"]) >= 1

    # Simulate unnormalized local-threshold noise fragmentation (~50% foreground, 94 small fragments + 3 larger blobs)
    noisy_lbl = np.zeros((100, 100), dtype=np.int32)
    lid = 0
    for r in range(0, 100, 10):
        for c in range(0, 100, 10):
            if r == 0 and c in (10, 30, 50):
                continue
            lid += 1
            if r == 0 and c in (0, 20, 40):
                noisy_lbl[r : r + 10, c : c + 13] = lid  # 130 px (> 2.4x 49 px)
            else:
                noisy_lbl[r : r + 7, c : c + 7] = lid    # 49 px = 0.1225 um^2 at 0.05 um/px; ~50% fg
    qc = compute_cells_qc_flags(label_stack=noisy_lbl, pixel_microns=0.05)
    assert any("OVER_SEGMENTED_NOISE" in w for w in qc.warnings)
    assert any("FRAGMENTATION" in w for w in qc.warnings)
    assert not any(w.startswith("CLUMPS:") for w in qc.warnings)
    qc_dict = qc.to_dict()
    assert "area_um2" in qc_dict and qc_dict["area_um2"]["p50"] < 0.45
