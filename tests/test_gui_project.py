import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtWidgets import QApplication

from momia3.gui.project import ProjectSidebar

_APP = QApplication.instance() or QApplication([])


def test_project_sidebar_lists_supported_images_and_folders(tmp_path: Path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "image.tif").write_bytes(b"")
    (tmp_path / "demo.ome.zarr").mkdir()
    (tmp_path / "demo.ome.zarr" / "zarr.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    sidebar = ProjectSidebar(tmp_path)
    names = [sidebar.tree.topLevelItem(i).text(0) for i in range(sidebar.tree.topLevelItemCount())]
    assert "nested" in names
    assert "demo.ome.zarr" in names
    assert "notes.txt" not in names
    image_item = sidebar.tree.topLevelItem(names.index("demo.ome.zarr"))
    selected = []
    sidebar.image_selected.connect(selected.append)
    sidebar._on_clicked(image_item, 0)
    assert selected and selected[0].endswith("demo.ome.zarr")


def test_add_loose_images_uses_same_tree(tmp_path: Path):
    image = tmp_path / "single.tif"
    image.write_bytes(b"")
    sidebar = ProjectSidebar(tmp_path)
    sidebar.add_images([image])
    names = [sidebar.tree.topLevelItem(i).text(0) for i in range(sidebar.tree.topLevelItemCount())]
    assert "Loose images" in names
    loose = sidebar.tree.topLevelItem(names.index("Loose images"))
    assert loose.childCount() == 1
    selected = []
    sidebar.image_selected.connect(selected.append)
    sidebar._on_clicked(loose.child(0), 0)
    assert selected == [str(image)]


def test_project_path_label_stays_short(tmp_path: Path):
    project = tmp_path / "a" / "very" / "deep" / "workspace"
    project.mkdir(parents=True)
    sidebar = ProjectSidebar(project)
    assert sidebar.path_label.text() == "workspace"
    assert sidebar.path_label.toolTip() == str(project)


def test_viewer_panel_scene_selector_toggles_cleanly():
    from momia3.gui.shell import MainShell

    shell = MainShell()
    try:
        vp = shell._viewer_panel
        vp.set_source_info("single.tif", axes="TYX", scenes=("Series 0",), scene_index=0)
        assert vp._scene_combo.isVisible() is False

        vp.set_source_info("multi.ome.tif", axes="TYX", scenes=("FOV_A", "FOV_B"), scene_index=1)
        assert vp._scene_combo.isVisibleTo(vp)
        assert vp._scene_combo.count() == 2
        assert vp._scene_combo.currentText() == "FOV_B"
        assert vp._stage_map_button.isVisibleTo(vp)
        assert vp._stage_map_button.text() == "Map (2)"
    finally:
        shell.close()


def test_stage_map_widget_spatial_and_grid_with_async_thumbnails(tmp_path: Path):
    import numpy as np
    import tifffile
    from qtpy.QtCore import QThreadPool

    from momia3.gui.stage_map import StageMapWidget, has_spatial_coordinates
    from momia3.io import inspect_scenes

    path = tmp_path / "positions.ome.tif"
    with tifffile.TiffWriter(path, ome=True) as tif:
        for idx, (px, py) in enumerate(((0.0, 0.0), (150.0, 0.0), (0.0, 110.0), (150.0, 110.0))):
            arr = np.zeros((1, 64, 64), dtype=np.uint16)
            arr[0, 12:52, 12:52] = (idx + 1) * 500
            tif.write(
                arr,
                photometric="minisblack",
                metadata={
                    "Name": f"Pos_{idx}",
                    "axes": "TYX",
                    "Plane": {
                        "PositionX": [px],
                        "PositionXUnit": ["µm"],
                        "PositionY": [py],
                        "PositionYUnit": ["µm"],
                    },
                },
            )

    metas = inspect_scenes(path)
    assert has_spatial_coordinates(metas)

    widget = StageMapWidget()
    try:
        widget.resize(640, 200)
        widget.show()
        widget.set_dataset(path, metas, active_index=0)
        QThreadPool.globalInstance().waitForDone(5000)
        _APP.processEvents()

        assert widget.effective_mode() == "spatial"
        assert len(widget._tiles) == 4
        # Thumbnails populated cleanly in background workers
        assert all(t.thumbnail is not None and not t.thumbnail.isNull() for t in widget._tiles.values())
        # Spatial positions reflect real XY geometry (tile 1 to the right of tile 0; tile 2 below tile 0)
        assert widget._tiles[1].pos().x() > widget._tiles[0].pos().x()
        assert widget._tiles[2].pos().y() > widget._tiles[0].pos().y()

        # Clicking a tile updates active border and emits scene_selected
        chosen = []
        widget.scene_selected.connect(chosen.append)
        widget._on_tile_clicked(2)
        assert chosen == [2]
        assert widget._tiles[2].is_active and not widget._tiles[0].is_active

        # Switching to Grid mode keeps cached thumbnails without re-decoding
        widget.set_layout_mode("grid")
        assert widget.effective_mode() == "grid"
        assert widget._tiles[2].thumbnail is not None
    finally:
        widget.dispose()
        widget.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_hyperview_preserve_display_reuses_layers_on_fov_switch(tmp_path: Path):
    import dask.array as da
    import numpy as np

    from momia3.gui.hyperview import HyperViewWidget
    from momia3.io import ChannelData, LoadedImage
    from tests.test_gui_workflow_dag import _FakeViewer

    viewer = _FakeViewer()
    # Minimal object exposing HyperViewWidget.load_image with a mock viewer
    hv = HyperViewWidget.__new__(HyperViewWidget)
    hv.viewer = viewer
    hv.layers = []
    hv.loaded = None

    def _loaded(scale_val: float) -> LoadedImage:
        ch_p = ChannelData(da.from_array(np.full((2, 16, 16), scale_val, dtype=np.float32), chunks=(1, 16, 16)), "Phase", "gray", (0.0, 100.0))
        ch_g = ChannelData(da.from_array(np.full((2, 16, 16), scale_val * 2, dtype=np.float32), chunks=(1, 16, 16)), "GFP", "green", (0.0, 200.0))
        return LoadedImage(path=tmp_path / "m.ome.tif", axes="TYX", channels=[ch_p, ch_g], source="ome-tiff")

    reused0 = hv.load_image(_loaded(10.0), preserve_display=False)
    assert reused0 is False
    layer_p, layer_g = hv.layers[0], hv.layers[1]
    layer_g.colormap = "magenta"
    layer_g.contrast_limits = (5.0, 42.0)

    reused1 = hv.load_image(_loaded(50.0), preserve_display=True)
    assert reused1 is True
    assert hv.layers[0] is layer_p and hv.layers[1] is layer_g
    # User's custom LUT and contrast window survived FOV switching
    assert layer_g.colormap.name == "magenta"
    assert tuple(layer_g.contrast_limits) == (5.0, 42.0)
    assert float(layer_g.data[0, 0, 0].compute()) == 100.0


def test_project_sidebar_momia3_project_mode_and_calibration_toggle(tmp_path: Path):
    import numpy as np
    import tifffile

    from momia3 import Project

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    img = np.full((2, 32, 32), 120, dtype=np.uint16)
    tifffile.imwrite(str(raw_dir / "A01.tif"), img, metadata={"axes": "CYX"})
    tifffile.imwrite(str(raw_dir / "A02.tif"), img, metadata={"axes": "CYX"})

    proj_dir = tmp_path / "screen.momia3"
    proj = Project.create(proj_dir, name="screen_test", raw_roots={"RAW_ROOT": raw_dir})
    proj.register_fovs(
        raw_dir,
        batch_id="Batch01",
        metadata_fn=lambda p, _sm: {"well": p.stem},
    )
    lab = np.zeros((32, 32), dtype=np.uint16)
    lab[5:15, 5:15] = 1
    proj.write_labels(0, lab)
    proj.save_basic_calibration("Batch01", flatfield=np.ones((2, 32, 32), dtype=np.float32))
    proj.save_pipeline("seg", {"name": "seg", "steps": []})

    sidebar = ProjectSidebar(proj_dir)
    assert sidebar.active_project is not None
    assert sidebar.active_project.name == "screen_test"
    assert "2 FOVs" in sidebar.path_label.text()
    assert sidebar.calibrated_checkbox.isChecked() is True
    assert sidebar.init_project_button.isVisible() is False

    top_labels = [sidebar.tree.topLevelItem(i).text(0) for i in range(sidebar.tree.topLevelItemCount())]
    assert any(t.startswith("FOVs (2)") for t in top_labels)
    assert any(t.startswith("Calibrations (1)") for t in top_labels)
    assert any(t.startswith("Pipelines (1)") for t in top_labels)

    fovs_root = sidebar.tree.topLevelItem(0)
    batch_node = fovs_root.child(0)
    assert batch_node.text(0) == "Batch01"
    fov0_item = batch_node.child(0)
    assert "[seg]" in fov0_item.text(0)

    emitted = []
    sidebar.fov_selected.connect(lambda p, fid, cal: emitted.append((p.name, fid, cal)))
    sidebar._on_clicked(fov0_item, 0)
    assert emitted == [("screen_test", 0, True)]

    # Toggling calibrated view re-emits for the active FOV
    sidebar.calibrated_checkbox.setChecked(False)
    assert emitted[-1] == ("screen_test", 0, False)


def test_project_sidebar_init_project_from_plain_folder_and_add_images(tmp_path: Path):
    import numpy as np
    import tifffile

    from momia3 import Project

    raw_dir = tmp_path / "experiment_raw"
    raw_dir.mkdir()
    img = np.zeros((1, 24, 24), dtype=np.uint16)
    tifffile.imwrite(str(raw_dir / "fov_0.tif"), img, metadata={"axes": "CYX"})

    sidebar = ProjectSidebar(raw_dir)
    assert sidebar.active_project is None
    assert sidebar.init_project_button.isVisible() is True or not sidebar.init_project_button.isHidden()

    created = sidebar.init_project_from_folder(tmp_path / "experiment_raw.momia3", batch_id="B0")
    assert Project.is_project(created.root)
    assert sidebar.active_project is not None
    assert sidebar.active_project.fovs.height == 1

    # Adding another image while in Project mode registers it into fovs.parquet
    extra = raw_dir / "fov_1.tif"
    tifffile.imwrite(str(extra), img, metadata={"axes": "CYX"})
    sidebar.add_images([extra])
    assert sidebar.active_project.fovs.height == 2


def test_project_sidebar_fit_basic_dialog_and_calibration_run(tmp_path: Path, monkeypatch):
    """Option 1: ProjectSidebar exposes Fit BaSiC button, FitBasicDialog params, and refreshes tree."""
    import numpy as np
    import tifffile

    from momia3 import Project
    from momia3.gui.project import FitBasicDialog
    from momia3.ops import basic_correction as bc

    raw_dir = tmp_path / "basic_fit_raw"
    raw_dir.mkdir()
    rng = np.random.default_rng(7)
    for i in range(3):
        stack = rng.integers(80, 160, size=(2, 24, 24), dtype=np.uint16)
        tifffile.imwrite(str(raw_dir / f"fov_{i}.tif"), stack, metadata={"axes": "CYX"})

    proj_dir = tmp_path / "fit_basic.momia3"
    proj = Project.create(
        proj_dir,
        name="fit_basic_proj",
        raw_roots={"RAW_ROOT": raw_dir},
    )
    proj.register_fovs(raw_dir, batch_id="B0")

    sidebar = ProjectSidebar(proj_dir)
    assert sidebar.fit_basic_button.isVisible() or not sidebar.fit_basic_button.isHidden()
    assert sidebar.calibrated_checkbox.isChecked() is False

    # Inspect FitBasicDialog serialization
    dlg = FitBasicDialog(sidebar.active_project)
    ch_names = list(dlg.channel_checks.keys())
    assert len(ch_names) == 2
    dlg.channel_checks[ch_names[0]].setChecked(False)  # only ch_names[1] calibrated -> ch_names[0] filled with 1.0
    dlg.max_fovs_spin.setValue(2)
    dlg.strategy_combo.setCurrentText("uniform")
    params = dlg.to_params()
    assert params["channels"] == [ch_names[1]]
    assert params["max_fovs"] == 2
    assert params["sample_strategy"] == "uniform"

    # Mock basicpy_fit (torch-free CI safe) and run via sidebar
    from types import SimpleNamespace

    def _fake_fit(stack, params=None):
        _, h, w = stack.shape
        return SimpleNamespace(
            flatfield=np.full((h, w), 2.5, dtype=np.float32),
            darkfield=np.zeros((h, w), dtype=np.float32),
        )

    monkeypatch.setattr(bc, "basicpy_fit", _fake_fit)

    updated_events = []
    sidebar.calibration_updated.connect(lambda p: updated_events.append(p.name))
    out = sidebar.run_basic_calibration(params)

    assert out["summary"]["n_fitted"] == 1
    assert "B0" in out["summary"]["batches"]
    assert updated_events == ["fit_basic_proj"]
    assert sidebar.calibrated_checkbox.isChecked() is True
    assert sidebar.active_project.has_calibration("basic", "B0")
    cal = sidebar.active_project.load_basic_calibration("B0")
    flat = cal["flatfield"]
    assert flat.shape == (2, 24, 24)
    assert np.allclose(flat[0], 1.0)
    assert np.allclose(flat[1], 2.5)

    top_labels = [sidebar.tree.topLevelItem(i).text(0) for i in range(sidebar.tree.topLevelItemCount())]
    assert any(t.startswith("Calibrations (1)") for t in top_labels)


def test_multilayer_labels_int16_fields_reconstruct_cell_editor_and_qc_gates(tmp_path: Path):
    """Verify inference/reconstruct split, int16+scale fields, multi-labels, contracts, A/B edit & QC gates."""
    import numpy as np
    import polars as pl
    import tifffile
    from scipy import ndimage as ndi

    from momia3 import Project
    from momia3.gui.dag_engine import DagEdgeSpec, DagNodeSpec, DagWorkflow, build_dag_catalog
    from momia3.gui.roi_manager import ROISession
    from momia3.ops.label_edit import (
        delete_label,
        label_contour_points,
        merge_labels,
        pick_label_at,
        split_label_by_line,
    )
    from momia3.ops.maskqc import lineage_gate, segmentation_gate
    from momia3.pipeline.dag import check_column_contracts
    from momia3.pipeline.registry import REGISTRY, StepContext
    from momia3.pipeline.steps import ReconstructStoreParams

    raw_dir = tmp_path / "raw_multi"
    raw_dir.mkdir()
    img = np.full((1, 48, 48), 50, dtype=np.uint16)
    tifffile.imwrite(str(raw_dir / "fov0.tif"), img, metadata={"axes": "CYX"})

    proj = Project.create(tmp_path / "multi.momia3", name="multi_test", raw_roots={"RAW_ROOT": raw_dir})
    proj.register_fovs(raw_dir)

    # 1. int16 + scale field persistence & dequantization accuracy
    mask = np.zeros((48, 48), dtype=bool)
    mask[8:20, 8:28] = True
    mask[28:40, 20:42] = True
    dist_true = ndi.distance_transform_edt(mask).astype(np.float32)
    proj.write_field_frame(0, 0, "omnipose", "dist", dist_true, quantize=True)
    dist_read = proj.get_field_frame(0, 0, "omnipose", "dist")
    assert dist_read.shape == (48, 48)
    assert np.allclose(dist_read, dist_true, atol=1e-3)
    assert proj.list_fields(0) == {"omnipose": ["dist"]}

    # 2. CPU reconstruct_store -> writes named labels layer 'omnipose'
    REGISTRY["segment.reconstruct_store"].runner(
        {"experiment": proj.derived_zarr_path},
        ReconstructStoreParams(model_tag="omnipose", field_name="dist", labels_layer="omnipose", min_size=10),
        StepContext(step_id="rec", workspace=proj.root),
    )
    assert "omnipose" in proj.list_labels_layers(0)
    lbl_omni = proj.get_labels(0, t=0, layer="omnipose")
    assert int(lbl_omni.max()) == 2

    # 3. Multi-layer coexistence & manual_fix priority
    lbl_thresh = np.zeros((48, 48), dtype=np.uint16)
    lbl_thresh[8:20, 8:28] = 1
    proj.write_labels(0, lbl_thresh, layer="default")
    assert proj.resolve_labels_layer(0) == "default"

    lbl_manual = lbl_omni.copy()
    proj.write_labels(0, lbl_manual, layer="manual_fix")
    assert set(proj.list_labels_layers(0)) == {"default", "omnipose", "manual_fix"}
    assert proj.resolve_labels_layer(0) == "manual_fix"

    # 4. A-primary O(1) hit-test & local split/merge/delete + B-assist contour projection
    picked = pick_label_at(lbl_manual, 14, 18)
    assert picked > 0
    new_id = split_label_by_line(lbl_manual, picked, (6, 18), (22, 18))
    assert new_id is not None and new_id > 2
    pts = label_contour_points(lbl_manual, picked)
    assert pts is not None and len(pts) >= 4
    sess = ROISession()
    added = sess.sync_cell_contours({picked: pts})
    assert added == [f"cell:{picked}"]
    merged = merge_labels(lbl_manual, [picked, new_id])
    assert merged == picked
    assert delete_label(lbl_manual, picked) is True
    assert pick_label_at(lbl_manual, 14, 18) == 0

    # 5. Two-Gate QC (segmentation_gate + lineage_gate)
    qc_seg = segmentation_gate(lbl_omni, pixel_microns=0.065)
    assert qc_seg["gate"] == "segmentation" and qc_seg["metrics"]["n_cells"] == 2
    cells_df = pl.DataFrame({"cell_key": [1, 2, 3], "area_um2": [1.0, 2.0, 0.9]})
    edges_df = pl.DataFrame({"edge_type": ["continue", "split", "split"], "src_cell_key": [1, 1, 1], "dst_cell_key": [2, 2, 3]})
    qc_lin = lineage_gate(cells_df, edges_df)
    assert qc_lin["gate"] == "lineage" and qc_lin["status"] in ("warn", "fail")

    # 6. CellProfiler-style column contract warnings
    cat = build_dag_catalog()
    assert cat["segment.reconstruct"].available
    assert cat["characterize.curvature_shape_space"].requires_columns == ("outline",)
    wf_bad = DagWorkflow(
        nodes=[
            DagNodeSpec("meas", "gui.multi_measure", "Measure", {}, 0, 0),
            DagNodeSpec("curv", "characterize.curvature_shape_space", "Curv", {}, 200, 0),
        ],
        edges=[DagEdgeSpec("meas", "cells", "curv", "cells")],
    )
    warns = check_column_contracts(wf_bad, cat)
    assert len(warns) == 1 and "outline" in warns[0]


def test_dag_workflow_runs_via_momia3_project_run_cli(tmp_path: Path):
    """End-to-end: DagWorkflow JSON runs across all Project FOVs via `momia3 project run`."""
    import numpy as np
    import tifffile
    from typer.testing import CliRunner

    from momia3 import Project
    from momia3.gui.dag_engine import DagEdgeSpec, DagNodeSpec, DagWorkflow, export_workflow_json
    from momia3.pipeline.cli import app

    raw_dir = tmp_path / "raw_dag_proj"
    raw_dir.mkdir()
    for i in range(2):
        img = np.full((1, 40, 40), 180, dtype=np.uint16)
        img[0, 10:22, 10:28] = 50
        tifffile.imwrite(str(raw_dir / f"fov_{i}.tif"), img, metadata={"axes": "CYX"})

    proj = Project.create(tmp_path / "dag_batch.momia3", name="dag_batch_proj", raw_roots={"RAW_ROOT": raw_dir})
    proj.register_fovs(raw_dir)
    ch0 = proj.channels[0]

    wf = DagWorkflow(
        name="phase_seg_measure",
        nodes=[
            DagNodeSpec("src", "gui.channel_source", f"Ch: {ch0}", {"channel": ch0}, 0, 0),
            DagNodeSpec("norm", "preprocess.normalize", "Normalize", {}, 150, 0),
            DagNodeSpec("thr", "segment.threshold_segment", "Threshold", {"method": "isodata", "dark_foreground": True, "min_size": 10}, 300, 0),
            DagNodeSpec("m2l", "segment.mask_to_labels", "Mask2Labels", {"connectivity": 2, "min_size": 10}, 450, 0),
            DagNodeSpec("meas", "gui.multi_measure", "Measure", {"pixel_microns": 0.065}, 600, 0),
        ],
        edges=[
            DagEdgeSpec("src", "image", "norm", "image"),
            DagEdgeSpec("norm", "image", "thr", "image"),
            DagEdgeSpec("thr", "mask", "m2l", "mask"),
            DagEdgeSpec("m2l", "labels", "meas", "labels"),
            DagEdgeSpec("src", "image", "meas", "ch_1"),
        ],
        active_node="meas",
    )
    pipe_path = proj.save_pipeline("phase_seg", export_workflow_json(wf))

    runner = CliRunner()
    res = runner.invoke(app, ["project", "run", str(proj.root), str(pipe_path), "--workers", "1"])
    assert res.exit_code == 0, res.output
    proj_reloaded = Project.open(proj.root, read_only=True)
    assert proj_reloaded.labeled_fov_ids == (0, 1)
    df = proj_reloaded.scan_cells().collect()
    assert df.height >= 2
    assert set(df["fov_id"].to_list()) == {0, 1}




