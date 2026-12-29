"""Offscreen Qt tests for Task C PlateViewerDialog (96/384-well) and 4-level drill-down."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest
import tifffile

qtpy = pytest.importorskip("qtpy")
from qtpy.QtWidgets import QApplication, QMessageBox, QToolButton

from momia3.gui.plate_viewer import (
    PLATE_METRICS,
    PlateViewerDialog,
    infer_plate_dimensions,
    metric_to_rgb,
)
from momia3.models.cellsift import scorer as cs_scorer
from momia3.project import Project


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["momia3-plate-test"])
    return app


def _write_triplet(out_dir: Path, stem: str, *, shape: tuple[int, int] = (224, 224)) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = shape
    bright = np.full((h, w), 14000, dtype=np.uint16)
    bright[60:120, 60:120] = 6000
    af594 = np.full((h, w), 500, dtype=np.uint16)
    af594[60:120, 60:120] = 4200
    dapi = np.full((h, w), 400, dtype=np.uint16)
    dapi[65:115, 65:115] = 3600
    tifffile.imwrite(str(out_dir / f"{stem}_C00(Bright)_M0000_ORG.tif"), bright)
    tifffile.imwrite(str(out_dir / f"{stem}_C01(AF594)_M0000_ORG.tif"), af594)
    tifffile.imwrite(str(out_dir / f"{stem}_C02(DAPI)_M0000_ORG.tif"), dapi)


def test_infer_plate_dimensions_and_metric_colors():
    df96 = pl.DataFrame({"well_row": ["A", "H"], "well_col": [1, 12]})
    assert infer_plate_dimensions(df96) == (8, 12, "96-well")
    assert infer_plate_dimensions(df96, plate_format="384-well") == (16, 24, "384-well")

    df384_row = pl.DataFrame({"well_row": ["A", "P"], "well_col": [1, 12]})
    assert infer_plate_dimensions(df384_row) == (16, 24, "384-well")

    df384_col = pl.DataFrame({"well_row": ["A", "B"], "well_col": [1, 24]})
    assert infer_plate_dimensions(df384_col) == (16, 24, "384-well")

    # cellsift_mean_score: lower is better (0.05 -> green dominant, 0.95 -> red dominant)
    g_rgb = metric_to_rgb(0.05, "cellsift_mean_score", 0.0, 1.0)
    r_rgb = metric_to_rgb(0.95, "cellsift_mean_score", 0.0, 1.0)
    assert g_rgb[1] > g_rgb[0]
    assert r_rgb[0] > r_rgb[1]

    # cellsift_high_frac: higher is better (0.95 -> green, 0.05 -> red)
    hi_g = metric_to_rgb(0.95, "cellsift_high_frac", 0.0, 1.0)
    hi_r = metric_to_rgb(0.05, "cellsift_high_frac", 0.0, 1.0)
    assert hi_g[1] > hi_g[0]
    assert hi_r[0] > hi_r[1]

    # None/NaN -> neutral pending slate
    assert metric_to_rgb(None, "cellsift_mean_score", 0.0, 1.0) == metric_to_rgb(
        float("nan"), "cellsift_mean_score", 0.0, 1.0
    )


def test_plate_viewer_multiplate_switch_96_and_384_wells(tmp_path: Path, qapp):
    raw_root = tmp_path / "raw_multi"
    # Plate #4 (normal) and Plate #5 (contains files misnamed 'plate4'!) -> zero collision!
    p4_dir = raw_root / "#4" / "2024-01-22" / "20240118_HT_differetial_plate4_row1-4"
    p5_dir = raw_root / "#5" / "2024-01-22" / "20240118_HT_differetial_plate4_row5-8"
    _write_triplet(p4_dir, "20240118_HT_differetial_plate4_row1-4_S0001(P1-A1)")
    _write_triplet(p4_dir, "20240118_HT_differetial_plate4_row1-4_S0002(P2-A1)")
    _write_triplet(p5_dir, "20240118_HT_differetial_plate4_row5-8_S0001(P1-B3)")
    _write_triplet(p5_dir, "20240118_HT_differetial_plate4_row5-8_S0002(P2-B3)")

    proj = Project.create(
        tmp_path / "multi_plate.momia3",
        pixel_microns=0.065,
        raw_roots={"RAW_ROOT": raw_root},
    )
    fovs, _ = proj.register_multichannel_fovs(raw_root, batch_id="all")
    assert fovs.height == 4
    assert sorted(p["plate_id"] for p in proj.list_plates()) == ["plate4", "plate5"]

    # Populate realistic CellSift metrics so well ordering & best-FOV selection are deterministic
    proj.update_fov_metrics(
        [
            {"fov_id": 0, "qc_status": "done", "cellsift_mean_score": 0.65, "cellsift_high_frac": 0.2, "cellsift_pass_frac": 0.4, "cellsift_n_cells_raw": 120, "cellsift_n_cells_kept": 30},
            {"fov_id": 1, "qc_status": "done", "cellsift_mean_score": 0.18, "cellsift_high_frac": 0.8, "cellsift_pass_frac": 0.9, "cellsift_n_cells_raw": 100, "cellsift_n_cells_kept": 85},
            {"fov_id": 2, "qc_status": "done", "cellsift_mean_score": 0.40, "cellsift_high_frac": 0.5, "cellsift_pass_frac": 0.7, "cellsift_n_cells_raw": 90, "cellsift_n_cells_kept": 60},
            {"fov_id": 3, "qc_status": "done", "cellsift_mean_score": 0.22, "cellsift_high_frac": 0.7, "cellsift_pass_frac": 0.8, "cellsift_n_cells_raw": 110, "cellsift_n_cells_kept": 80},
        ]
    )

    dlg = PlateViewerDialog(proj)
    try:
        assert dlg.isModal() is False
        assert dlg.plate_ids() == ["plate4", "plate5"]
        assert dlg._plate_dims == (8, 12, "96-well")
        assert dlg.plate_combo.count() == 2

        # Switch through all 5 coloring metrics cleanly
        for mkey in PLATE_METRICS:
            dlg.set_metric(mkey)
            qapp.processEvents()
            assert dlg._active_metric == mkey

        # Switch to plate5, verify well C06 (row5-8 + B3 -> C06) & double-click picks best FOV (fid=3, score 0.22)
        loaded_fids: list[int] = []
        dlg.fov_load_requested.connect(loaded_fids.append)
        dlg.select_plate("plate5")
        rows = dlg.select_well("C06", load_best=True)
        assert len(rows) == 2
        assert dlg.fov_table.rowCount() == 2
        assert loaded_fids == [3]

        # Test 384-well auto-detection (well P24)
        proj384 = Project.create(tmp_path / "plate384.momia3", pixel_microns=0.065)
        tif_p = tmp_path / "Plate99_P24_s01.tif"
        tifffile.imwrite(str(tif_p), np.zeros((64, 64), dtype=np.uint16))
        proj384.register_fovs([tif_p])
        proj384.update_fov_metrics(
            [{"fov_id": 0, "plate_id": "plate99", "plate_format": "384-well", "well_id": "P24", "well": "P24", "well_row": "P", "well_col": 24, "qc_status": "done", "cellsift_mean_score": 0.25}]
        )
        dlg.set_project(proj384)
        qapp.processEvents()
        assert dlg._plate_dims == (16, 24, "384-well")
        assert "384-well" in dlg.format_badge.text()
    finally:
        dlg.close()
        qapp.processEvents()


def test_mainshell_plate_map_four_level_drilldown_and_empty_warning(
    tmp_path: Path, qapp, monkeypatch
):
    from momia3.gui.shell import MainShell

    info_messages: list[tuple] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: info_messages.append(a[1:]))
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError(f"Unexpected warning: {a[1:]}")),
    )

    class _FakeLayer:
        def __init__(self, name: str, data: np.ndarray, kind: str = "Image") -> None:
            self.name = name
            self.data = data
            self.visible = True
            self._kind = kind

    class _FakeLayerList(list):
        def __contains__(self, item):
            return any(ly.name == item for ly in self) if isinstance(item, str) else super().__contains__(item)

        def __getitem__(self, key):
            if isinstance(key, str):
                for ly in self:
                    if ly.name == key:
                        return ly
                raise KeyError(key)
            return super().__getitem__(key)

        def remove(self, item):
            super().remove(self[item] if isinstance(item, str) else item)

    class _FakeViewer:
        def __init__(self) -> None:
            self.layers = _FakeLayerList()
            self.dims = type("_Dims", (), {"current_step": (0, 0)})()
            self.camera = type("_Cam", (), {"center": (0.0, 0.0), "zoom": 1.0})()
            self.mouse_drag_callbacks: list = []

        def add_labels(self, data, *, name: str = "Labels", **_kw):
            ly = _FakeLayer(name, data, kind="Labels")
            self.layers.append(ly)
            return ly

        def add_shapes(self, data, *, name: str = "Shapes", **_kw):
            ly = _FakeLayer(name, data, kind="Shapes")
            self.layers.append(ly)
            return ly

    class _FakeHyperView:
        def __init__(self) -> None:
            self.viewer = _FakeViewer()
            self.layers: list[_FakeLayer] = []

        def width(self) -> int:
            return 800

        def height(self) -> int:
            return 600

        def load_image(self, loaded, **_kw) -> bool:
            self.layers = [_FakeLayer(ch.name, np.asarray(ch.data)) for ch in loaded.channels]
            self.viewer.layers[:] = list(self.layers)
            return False

    # Mock CellSift scorer for 4th level (Patch Heatmap)
    monkeypatch.setattr(
        cs_scorer.CellSiftScorer,
        "predict_rgba_batches",
        lambda self, rgba, **kw: np.full(np.asarray(rgba).shape[0], 0.22, dtype=np.float32),
    )

    shell = MainShell()
    fake_hv = _FakeHyperView()
    monkeypatch.setattr(shell._viewer_panel, "_hyperview", fake_hv)
    monkeypatch.setattr(shell._viewer_panel, "ensure_hyperview", lambda: fake_hv)
    monkeypatch.setattr(shell, "_ensure_hyperview", lambda: None)

    try:
        # Prominent Plate Map toolbar button exists
        assert shell.findChild(QToolButton, "PlateMapButton") is not None

        # Without project -> friendly QMessageBox.information, returns None
        assert shell.open_plate_viewer() is None
        assert len(info_messages) == 1

        # Build a multi-plate project with saved derived.zarr labels
        raw_root = tmp_path / "raw_drill"
        p7_dir = raw_root / "#7" / "2024-01-22" / "20240118_HT_differetial_plate7_row1-4"
        _write_triplet(p7_dir, "20240118_HT_differetial_plate7_row1-4_S0001(P1-B3)")
        _write_triplet(p7_dir, "20240118_HT_differetial_plate7_row1-4_S0002(P2-B3)")

        proj = Project.create(
            tmp_path / "drill.momia3",
            pixel_microns=0.065,
            raw_roots={"RAW_ROOT": raw_root},
        )
        proj.register_multichannel_fovs(raw_root / "#7", batch_id="plate7")
        lbl_arr = np.zeros((1, 224, 224), dtype=np.uint16)
        lbl_arr[0, 60:120, 60:120] = 1
        proj.write_labels(1, lbl_arr, layer="default")
        proj.update_fov_metrics(
            [
                {"fov_id": 0, "qc_status": "done", "cellsift_mean_score": 0.70, "cellsift_n_cells_kept": 0},
                {"fov_id": 1, "qc_status": "done", "cellsift_mean_score": 0.20, "cellsift_n_cells_kept": 1},
            ]
        )

        shell._dataset_panel.project.open_project(proj.root)
        p_dlg = shell.open_plate_viewer()
        qapp.processEvents()
        assert p_dlg is not None
        assert p_dlg.plate_ids() == ["plate7"]

        # Level 2 -> 3: double-click well C02 loads best FOV (fov_id=1) with 3 channels + derived.zarr labels!
        p_dlg.select_well("C02", load_best=True)
        qapp.processEvents()
        assert shell._active_fov_id == 1
        assert [ly.name for ly in fake_hv.layers] == ["Bright", "AF594", "DAPI"]
        assert "Labels (Project)" in fake_hv.viewer.layers
        assert int(np.asarray(fake_hv.viewer.layers["Labels (Project)"].data).max()) == 1

        # Level 3 -> 4: click "Inspect Patch Heatmap" opens CellSiftPatchInspector for that FOV!
        p_dlg.inspect_patch_button.click()
        qapp.processEvents()
        assert shell._cellsift_inspector is not None
        assert set(shell._cellsift_inspector._last_quad.keys()) == {"Bright", "AF594", "DAPI", "Edge"}
    finally:
        shell.close()
        qapp.processEvents()


def test_lazy_plate_well_tree_search_and_prominent_entries(tmp_path: Path, qapp, monkeypatch):
    """Verify O(N_plates) lazy tree expansion (plate -> well -> FOV), fast search filter,
    prominent Plate Map buttons (topbar + sidebar), and auto-FOV load on Patch Heatmap click.
    """
    from qtpy.QtWidgets import QPushButton

    from momia3.gui.shell import MainShell

    raw_root = tmp_path / "raw_lazy"
    raw_root.mkdir()
    sample_tif = raw_root / "sample_bright.tif"
    arr = np.full((224, 224), 12000, dtype=np.uint16)
    arr[40:100, 40:100] = 4500
    tifffile.imwrite(str(sample_tif), arr)

    proj = Project.create(
        tmp_path / "large_screen.momia3",
        name="large_screen",
        pixel_microns=0.065,
        raw_roots={"RAW_ROOT": raw_root},
    )
    # Register 240 FOVs across 3 plates x 20 wells x 4 sites (> 200 lazy threshold) directly into fovs.parquet
    rows = []
    fid = 0
    for p_idx in (1, 2, 7):
        for w_idx in range(20):
            w_row = chr(ord("A") + (w_idx // 5))
            w_col = (w_idx % 5) + 1
            wid = f"{w_row}{w_col:02d}"
            for site in range(1, 5):
                rows.append(
                    {
                        "fov_id": fid,
                        "source_uri": "${RAW_ROOT}/sample_bright.tif",
                        "scene_index": 0,
                        "scene_name": f"plate{p_idx}_{wid}_P{site}",
                        "pixel_microns": 0.065,
                        "time_interval_s": None,
                        "n_frames": 1,
                        "height": 224,
                        "width": 224,
                        "batch_id": f"plate{p_idx}",
                        "well": wid,
                        "stage_x_um": None,
                        "stage_y_um": None,
                        "stage_z_um": None,
                        "file_size": int(sample_tif.stat().st_size),
                        "include": True,
                        "plate_id": f"plate{p_idx}",
                        "plate_dir": f"#{p_idx}",
                        "plate_format": "96-well",
                        "well_id": wid,
                        "well_row": w_row,
                        "well_col": w_col,
                        "qc_status": "done",
                        "cellsift_n_cells_kept": 12 if fid >= 2 else 0,
                        "cellsift_mean_score": 0.25,
                    }
                )
                fid += 1
    pl.DataFrame(rows).write_parquet(proj.tables_dir / "fovs.parquet")

    # Guard: labeled_fov_ids MUST NOT be called during open_project for large lazy projects!
    monkeypatch.setattr(
        Project,
        "labeled_fov_ids",
        property(lambda self: (_ for _ in ()).throw(AssertionError("labeled_fov_ids must not run on large tree open"))),
    )
    monkeypatch.setattr(
        cs_scorer.CellSiftScorer,
        "predict_rgba_batches",
        lambda self, rgba, **kw: np.full(np.asarray(rgba).shape[0], 0.20, dtype=np.float32),
    )

    class _FakeLayer:
        def __init__(self, name: str, data: np.ndarray) -> None:
            self.name = name
            self.data = data
            self.visible = True

    class _FakeViewer:
        def __init__(self) -> None:
            self.layers: list[_FakeLayer] = []
            self.dims = type("_Dims", (), {"current_step": (0, 0)})()
            self.mouse_drag_callbacks: list = []

    class _FakeHV:
        def __init__(self) -> None:
            self.viewer = _FakeViewer()
            self.layers: list[_FakeLayer] = []

        def load_image(self, loaded, **_kw) -> bool:
            self.layers = [_FakeLayer(ch.name, np.asarray(ch.data)) for ch in loaded.channels]
            self.viewer.layers[:] = list(self.layers)
            return False

    shell = MainShell()
    fake_hv = _FakeHV()
    # Keep _viewer_panel._hyperview as None during open_project (matches headless launch before showEvent)
    monkeypatch.setattr(shell._viewer_panel, "ensure_hyperview", lambda: fake_hv)
    try:
        sb = shell._dataset_panel.project
        sb.open_project(proj.root)
        qapp.processEvents()

        # 1. Prominent Plate Map buttons in BOTH top toolbar and left sidebar with plate count
        top_pm = shell.findChild(QToolButton, "PlateMapButton")
        side_pm = sb.findChild(QPushButton, "ProjectPlateMapButton")
        assert top_pm is not None and "3 plates" in top_pm.text()
        assert top_pm.property("hasPlates") is True
        assert side_pm is not None and "3 plates" in side_pm.text()
        assert shell._inspector.analyze_patch_heatmap_btn.text() == "Open Patch Heatmap"
        assert shell._inspector.results_panel.patch_heatmap_button.text() == "Open Patch Heatmap"

        # 2. Lazy tree renders ONLY 3 plate items upfront (NOT 240 FOVs!)
        fovs_root = sb.tree.topLevelItem(0)
        assert fovs_root is not None
        assert "240" in fovs_root.text(0)
        assert fovs_root.childCount() == 3
        plate_texts = [fovs_root.child(i).text(0) for i in range(3)]
        assert plate_texts[0].startswith("plate1 ")
        assert plate_texts[2].startswith("plate7 ")

        # 3. Expand plate7 -> lazily creates 20 well nodes; expand B03 -> lazily creates 4 FOV leaves with [seg]
        p7 = fovs_root.child(2)
        p7.setExpanded(True)
        qapp.processEvents()
        assert p7.childCount() == 20
        b03 = next(p7.child(i) for i in range(p7.childCount()) if p7.child(i).text(0).startswith("B03 "))
        b03.setExpanded(True)
        qapp.processEvents()
        assert b03.childCount() == 4
        assert "[seg]" in b03.child(0).text(0)

        # 4. Search box filters instantaneously across all 240 FOVs and restores tree on clear
        sb.search_input.setText("plate7_B03")
        sb._apply_project_search()
        m_root = sb.tree.topLevelItem(0)
        assert m_root is not None and m_root.childCount() == 4
        sb.search_input.setText("")
        sb._apply_project_search()
        assert sb.tree.topLevelItem(0).childCount() == 3

        # 5. Clicking Open Patch Heatmap before loading any FOV auto-loads first valid FOV (fid=2, kept>0)!
        assert shell._pending_initial_project_fov == 2
        shell._viewer_panel._hyperview = fake_hv
        monkeypatch.setattr(shell, "_ensure_hyperview", lambda: None)
        dlg = shell.open_cellsift_patch_inspector()
        qapp.processEvents()
        assert shell._active_fov_id == 2
        assert dlg is not None
        assert dlg.isVisible()
    finally:
        shell.close()
        qapp.processEvents()
