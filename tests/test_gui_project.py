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


