"""Offscreen Qt tests for CellSiftPatchInspector and GUI multi-channel FOV loading."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest
import tifffile

qtpy = pytest.importorskip("qtpy")
from qtpy.QtWidgets import QApplication

from momia3.gui.cellsift_inspector import (
    CellSiftPatchInspector,
    crop_patch_quad,
    hit_test_patch,
    render_patch_heatmap_rgb,
)
from momia3.models.cellsift import scorer as cs_scorer
from momia3.models.cellsift.network import add_edge_channel, robust_normalize
from momia3.project import Project


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["momia3-test"])
    return app


def _make_sample_patches_df(h: int = 300, w: int = 500, ps: int = 224) -> pl.DataFrame:
    # 2x3 grid covering edges (x in [0, 224, 276], y in [0, 76])
    rows = [
        {"patch_id": 0, "row": 0, "col": 0, "x": 0, "y": 0, "patch_size": ps, "gate1_status": "Pass", "gate1_dog_edge": 12.5, "cellsift_score": 0.12, "cellsift_tier": "HIGH", "cellsift_accepted": True},
        {"patch_id": 1, "row": 0, "col": 1, "x": 224, "y": 0, "patch_size": ps, "gate1_status": "Pass", "gate1_dog_edge": 7.1, "cellsift_score": 0.45, "cellsift_tier": "MID", "cellsift_accepted": True},
        {"patch_id": 2, "row": 0, "col": 2, "x": w - ps, "y": 0, "patch_size": ps, "gate1_status": "Fail", "gate1_dog_edge": 0.0, "cellsift_score": 0.88, "cellsift_tier": "LOW", "cellsift_accepted": False},
        {"patch_id": 3, "row": 1, "col": 0, "x": 0, "y": h - ps, "patch_size": ps, "gate1_status": "Skip", "gate1_dog_edge": 0.0, "cellsift_score": 0.20, "cellsift_tier": "HIGH", "cellsift_accepted": True},
    ]
    return pl.DataFrame(rows)


def test_render_patch_heatmap_and_hit_test():
    h, w = 300, 500
    bright = np.full((h, w), 12000, dtype=np.uint16)
    bright[40:260, 40:460] = 16000
    patches = _make_sample_patches_df(h, w, 224)

    # Zero alpha keeps base grayscale unchanged
    rgb_zero = render_patch_heatmap_rgb(bright, patches, alpha=0.0, show_grid=False)
    assert rgb_zero.shape == (h, w, 3) and rgb_zero.dtype == np.uint8
    assert np.array_equal(rgb_zero[..., 0], rgb_zero[..., 1])

    # Colored overlay: HIGH -> green dominant, MID -> yellow (R,G > B), LOW -> red dominant
    rgb = render_patch_heatmap_rgb(
        bright,
        patches,
        alpha=0.55,
        show_grid=True,
        selected_patch_id=0,
        hovered_patch_id=1,
    )
    assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8
    # Interior of patch 0 (HIGH, non-overlapping top strip y=20, x=100): G > R and G > B
    px_hi = rgb[20, 100].astype(int)
    assert px_hi[1] > px_hi[0] and px_hi[1] > px_hi[2]
    # Interior of patch 1 (MID, y=20, x=240): yellow (R > B and G > B)
    px_mid = rgb[20, 240].astype(int)
    assert px_mid[0] > px_mid[2] and px_mid[1] > px_mid[2]
    # Interior of patch 2 (LOW, right non-overlapping strip y=20, x=480): R > G and R > B
    px_lo = rgb[20, 480].astype(int)
    assert px_lo[0] > px_lo[1] and px_lo[0] > px_lo[2]

    # Hit test inside non-overlapping and overlapping edge tiles
    hit0 = hit_test_patch(patches, 50.0, 20.0)
    assert hit0 is not None and hit0["patch_id"] == 0
    hit2 = hit_test_patch(patches, 480.0, 20.0)
    assert hit2 is not None and hit2["patch_id"] == 2
    assert hit_test_patch(patches, 999.0, 999.0) is None


def test_crop_patch_quad_multichannel_and_single_channel_degradation():
    rng = np.random.default_rng(42)
    bright = rng.integers(1000, 15000, size=(300, 300), dtype=np.uint16)
    af594 = rng.integers(200, 5000, size=(300, 300), dtype=np.uint16)
    dapi = rng.integers(200, 4000, size=(300, 300), dtype=np.uint16)

    # Full 3-channel mode -> 4-tile quad (Bright, AF594, DAPI, Edge)
    quad4 = crop_patch_quad(bright, x=32, y=16, patch_size=224, nilered=af594, dapi=dapi)
    assert list(quad4.keys()) == ["Bright", "AF594", "DAPI", "Edge"]
    for tile in quad4.values():
        assert tile.shape == (224, 224) and tile.dtype == np.uint8

    # Edge tile matches add_edge_channel(RGB) pixel-for-pixel
    expected_rgb = np.stack([quad4["AF594"], quad4["Bright"], quad4["DAPI"]], axis=-1)
    assert np.array_equal(quad4["Edge"], add_edge_channel(expected_rgb)[..., 3])

    # Single-channel mode -> graceful degradation to Bright + Edge only
    quad2 = crop_patch_quad(bright, x=32, y=16, patch_size=224, nilered=None, dapi=None)
    assert list(quad2.keys()) == ["Bright", "Edge"]
    assert quad2["Bright"].shape == (224, 224) and quad2["Edge"].shape == (224, 224)
    zeros = np.zeros((224, 224), dtype=np.uint8)
    expected_single = add_edge_channel(np.stack([zeros, quad2["Bright"], zeros], axis=-1))[..., 3]
    assert np.array_equal(quad2["Edge"], expected_single)


def test_cellsift_patch_inspector_widget_interactions(qapp):
    rng = np.random.default_rng(7)
    h, w = 300, 500
    bright = rng.integers(1000, 15000, size=(h, w), dtype=np.uint16)
    af594 = rng.integers(200, 4500, size=(h, w), dtype=np.uint16)
    dapi = rng.integers(200, 3500, size=(h, w), dtype=np.uint16)
    patches = _make_sample_patches_df(h, w, 224)

    dlg = CellSiftPatchInspector()
    try:
        assert dlg.isModal() is False
        dlg.set_data(
            bright=bright,
            patches_df=patches,
            nilered=af594,
            dapi=dapi,
            summary={"n_high": 2, "n_mid": 1, "n_low": 1, "mean_score": 0.412},
            title="FOV #0 (C02)",
        )
        qapp.processEvents()

        # 3-channel mode keeps AF594 & DAPI tiles visible
        assert not dlg.tile_af594.isHidden()
        assert not dlg.tile_dapi.isHidden()
        assert set(dlg._last_quad.keys()) == {"Bright", "AF594", "DAPI", "Edge"}
        assert "FOV #0" in dlg.windowTitle()

        # Select patch 2 (LOW, Gate-1 Fail) and check details + locate signal
        located: list[tuple[int, int, int, int]] = []
        dlg.locate_patch_requested.connect(lambda y0, y1, x0, x1: located.append((y0, y1, x0, x1)))
        rec = dlg.select_patch_by_id(2)
        assert rec is not None
        assert dlg.tier_badge.text() == "LOW"
        assert dlg._meta_vals["tier"].text().startswith("LOW")
        assert "0.8800" in dlg._meta_vals["score"].text()
        assert "Fail" in dlg._meta_vals["gate1"].text()
        assert f"y=[0:224], x=[{w - 224}:{w}]" in dlg._meta_vals["coords"].text()
        assert dlg.locate_button.isEnabled()

        dlg.locate_button.click()
        assert located == [(0, 224, w - 224, w)]

        # Display controls (opacity slider & score/grid checkboxes) redraw cleanly
        dlg.opacity_slider.setValue(70)
        assert dlg.opacity_value_label.text() == "70%"
        dlg.show_scores_check.setChecked(False)
        dlg.show_grid_check.setChecked(False)
        qapp.processEvents()

        # Single-channel degradation hides AF594 & DAPI tiles and keeps Bright + Edge
        dlg.set_data(
            bright=bright,
            patches_df=patches,
            nilered=None,
            dapi=None,
            title="BrightOnly",
        )
        qapp.processEvents()
        assert dlg.tile_af594.isHidden()
        assert dlg.tile_dapi.isHidden()
        assert not dlg.tile_bright.isHidden()
        assert not dlg.tile_edge.isHidden()
        assert set(dlg._last_quad.keys()) == {"Bright", "Edge"}
        assert "Single-Channel" in dlg.channel_mode_label.text()
    finally:
        dlg.close()
        qapp.processEvents()


def test_mainshell_multichannel_fov_loading_and_open_patch_heatmap(
    tmp_path: Path, qapp, monkeypatch
):
    from qtpy.QtWidgets import QMessageBox
    from momia3.gui.shell import MainShell

    def _fail_msgbox(*args, **kwargs):
        raise AssertionError(f"Unexpected QMessageBox in headless test: {args[1:]}")

    monkeypatch.setattr(QMessageBox, "warning", _fail_msgbox)
    monkeypatch.setattr(QMessageBox, "information", _fail_msgbox)

    # Build a synthetic multi-file 3-channel virtual project (Bright + AF594 + DAPI)
    raw_root = tmp_path / "raw_p7"
    sub_dir = raw_root / "#7" / "2024-01-22" / "20240118_HT_differetial_plate7_row1-4"
    sub_dir.mkdir(parents=True)
    stem = "20240118_HT_differetial_plate7_row1-4_S0001(P1-B3)"
    h, w = 224, 448
    bright = np.full((h, w), 14000, dtype=np.uint16)
    bright[80:130, 80:130] = 6000
    bright[80:130, 300:350] = 6000
    af594 = np.full((h, w), 500, dtype=np.uint16)
    af594[80:130, 80:130] = 4200
    dapi = np.full((h, w), 400, dtype=np.uint16)
    dapi[85:125, 85:125] = 3500

    tifffile.imwrite(str(sub_dir / f"{stem}_C00(Bright)_M0000_ORG.tif"), bright)
    tifffile.imwrite(str(sub_dir / f"{stem}_C01(AF594)_M0000_ORG.tif"), af594)
    tifffile.imwrite(str(sub_dir / f"{stem}_C02(DAPI)_M0000_ORG.tif"), dapi)

    proj = Project.create(
        tmp_path / "gui_mc.momia3",
        pixel_microns=0.065,
        raw_roots={"RAW_ROOT": raw_root},
    )
    fovs, _ = proj.register_multichannel_fovs(
        raw_root / "#7",
        channel_roles={"Bright": "brightfield", "AF594": "fluorescence", "DAPI": "fluorescence"},
        batch_id="plate7",
    )
    assert fovs.height == 1

    # Mock CellSiftScorer.predict_rgba_batches so test runs identically without GPU/weights
    calls = {"n": 0}

    def fake_predict(self, rgba_patches, *, batch_size=128, half=True):
        del batch_size, half
        calls["n"] += 1
        n = np.asarray(rgba_patches).shape[0]
        return np.array([0.15 if i == 0 else 0.82 for i in range(n)], dtype=np.float32)

    monkeypatch.setattr(cs_scorer.CellSiftScorer, "predict_rgba_batches", fake_predict)

    class _FakeLayer:
        def __init__(self, name: str, data: np.ndarray, kind: str = "Image") -> None:
            self.name = name
            self.data = data
            self.visible = True
            self._kind = kind

    class _FakeLayerList(list):
        def __contains__(self, item):
            if isinstance(item, str):
                return any(ly.name == item for ly in self)
            return super().__contains__(item)

        def __getitem__(self, key):
            if isinstance(key, str):
                for ly in self:
                    if ly.name == key:
                        return ly
                raise KeyError(key)
            return super().__getitem__(key)

        def remove(self, item):
            if isinstance(item, str):
                super().remove(self[item])
            else:
                super().remove(item)

    class _FakeViewer:
        def __init__(self) -> None:
            self.layers = _FakeLayerList()
            self.dims = type("_Dims", (), {"current_step": (0, 0)})()
            self.camera = type("_Cam", (), {"center": (0.0, 0.0), "zoom": 1.0})()
            self.mouse_drag_callbacks: list = []

        def add_shapes(self, data, *, name: str = "Shapes", **_kw):
            ly = _FakeLayer(name, data, kind="Shapes")
            self.layers.append(ly)
            return ly

        def add_labels(self, data, *, name: str = "Labels", **_kw):
            ly = _FakeLayer(name, data, kind="Labels")
            self.layers.append(ly)
            return ly

    class _FakeHyperView:
        def __init__(self) -> None:
            self.viewer = _FakeViewer()
            self.layers: list[_FakeLayer] = []
            self.last_loaded = None

        def width(self) -> int:
            return 800

        def height(self) -> int:
            return 600

        def load_image(self, loaded, **_kw) -> bool:
            self.last_loaded = loaded
            self.layers = [
                _FakeLayer(ch.name, np.asarray(ch.data)) for ch in loaded.channels
            ]
            self.viewer.layers[:] = list(self.layers)
            return False

    shell = MainShell()
    fake_hv = _FakeHyperView()
    monkeypatch.setattr(shell._viewer_panel, "_hyperview", fake_hv)
    monkeypatch.setattr(shell._viewer_panel, "ensure_hyperview", lambda: fake_hv)
    monkeypatch.setattr(shell, "_ensure_hyperview", lambda: None)
    try:
        shell._dataset_panel.project.open_project(proj.root)
        shell._load_project_fov(proj, 0)
        qapp.processEvents()

        # Verify ALL 3 channels from channel_uris loaded into the viewer (not just Bright!)
        assert fake_hv.last_loaded is not None
        assert fake_hv.last_loaded.source == "virtual_multichannel"
        loaded_channels = [ly.name for ly in fake_hv.layers]
        assert loaded_channels == ["Bright", "AF594", "DAPI"]

        # Verify Open Patch Heatmap entry buttons exist in Results & Analyze
        from qtpy.QtWidgets import QPushButton

        assert shell._inspector.results_panel.patch_heatmap_button is not None
        assert shell.findChild(QPushButton, "AnalyzeOpenPatchHeatmapButton") is not None

        # Open Patch Inspector -> auto-scores active 3-channel FOV and displays 4-channel quad
        dlg = shell.open_cellsift_patch_inspector()
        qapp.processEvents()
        assert dlg is not None
        assert calls["n"] == 1
        assert dlg._patches_df is not None and dlg._patches_df.height == 2
        assert set(dlg._last_quad.keys()) == {"Bright", "AF594", "DAPI", "Edge"}
        assert not dlg.tile_af594.isHidden() and not dlg.tile_dapi.isHidden()

        # Second open on same FOV reuses cached patches -> 0 extra inference calls!
        dlg2 = shell.open_cellsift_patch_inspector()
        assert dlg2 is dlg
        assert calls["n"] == 1

        # Clicking "Locate & Zoom in Main Canvas" draws focus box & centers Napari camera
        dlg.select_patch_by_id(1)
        dlg.locate_button.click()
        qapp.processEvents()
        layer_names = [ly.name for ly in fake_hv.viewer.layers]
        assert "CellSift Patch Focus" in layer_names
        assert fake_hv.viewer.camera.center == pytest.approx((112.0, 336.0))

        # NodeParamInspector displays Open Patch Heatmap button specifically for segment.cellsift_filter
        from momia3.gui.node_inspector import NodeParamInspector
        from momia3.pipeline.dag import DagNodeSpec, build_dag_catalog

        cat = build_dag_catalog()
        ni = NodeParamInspector(shell.tokens)
        cs_node = DagNodeSpec("cs", "segment.cellsift_filter", "CellSift", {})
        ni.set_node(cs_node, cat["segment.cellsift_filter"])
        assert not ni.patch_heatmap_btn.isHidden()

        blur_node = DagNodeSpec("b", "preprocess.gaussian_blur", "Blur", {})
        ni.set_node(blur_node, cat["preprocess.gaussian_blur"])
        assert ni.patch_heatmap_btn.isHidden()
        ni.close()
    finally:
        shell.close()
        qapp.processEvents()


def test_live_thresholds_channel_mapping_and_explicit_patch_export(
    tmp_path: Path, qapp
):
    rng = np.random.default_rng(99)
    h, w = 224, 672
    bright = rng.integers(1000, 15000, size=(h, w), dtype=np.uint16)
    af594 = rng.integers(200, 4500, size=(h, w), dtype=np.uint16)
    dapi = rng.integers(200, 3500, size=(h, w), dtype=np.uint16)

    # 3 patches with continuous scores: 0.25, 0.45, 0.75
    patches = pl.DataFrame(
        [
            {"patch_id": 0, "row": 0, "col": 0, "x": 0, "y": 0, "patch_size": 224, "gate1_status": "Skip", "gate1_dog_edge": 0.0, "cellsift_score": 0.25, "cellsift_tier": "HIGH", "cellsift_accepted": True},
            {"patch_id": 1, "row": 0, "col": 1, "x": 224, "y": 0, "patch_size": 224, "gate1_status": "Skip", "gate1_dog_edge": 0.0, "cellsift_score": 0.45, "cellsift_tier": "MID", "cellsift_accepted": True},
            {"patch_id": 2, "row": 0, "col": 2, "x": 448, "y": 0, "patch_size": 224, "gate1_status": "Skip", "gate1_dog_edge": 0.0, "cellsift_score": 0.75, "cellsift_tier": "LOW", "cellsift_accepted": False},
        ]
    )

    dlg = CellSiftPatchInspector()
    try:
        # >3 channels (5 channels) mapped to 3 semantic roles -> preserves 2 extra channels
        dlg.set_data(
            bright=bright,
            patches_df=patches,
            nilered=af594,
            dapi=dapi,
            threshold_high=0.30,
            threshold_low=0.60,
            available_channels=["Phase", "FM464", "Hoechst", "GFP", "Cy5"],
            channel_map={"bright": "Phase", "nilered": "FM464", "dapi": "Hoechst"},
            title="5ch-FOV",
        )
        qapp.processEvents()
        assert dlg._patches_df["cellsift_tier"].to_list() == ["HIGH", "MID", "LOW"]
        assert "2 extra ch (GFP, Cy5)" in dlg.channel_status_banner.text()
        assert "Pass 2/3" in dlg.pass_rate_badge.text()

        # Live threshold adjustment (in-memory only!): raise HIGH to 0.20 & LOW to 0.40 -> [MID, LOW, LOW]
        applied: list[tuple[float, float]] = []
        dlg.apply_thresholds_requested.connect(lambda hi, lo: applied.append((hi, lo)))
        dlg.set_thresholds(0.20, 0.40)
        qapp.processEvents()
        assert dlg._patches_df["cellsift_tier"].to_list() == ["MID", "LOW", "LOW"]
        assert "Pass 1/3" in dlg.pass_rate_badge.text()
        assert "0.20" in dlg._legend_labels["HIGH"].text()

        # Apply Thresholds to Workflow button emits exact updated thresholds
        dlg.apply_thresholds_button.click()
        assert applied == [(pytest.approx(0.20), pytest.approx(0.40))]

        # <3 channels mapping: set DAPI -> None triggers prominent zero-fill banner & rescore signal
        rescored: list[dict] = []
        dlg.channel_mapping_rescore_requested.connect(rescored.append)
        dlg.dapi_channel_combo.setCurrentIndex(0)  # None (Zero-fill)
        qapp.processEvents()
        assert "Missing DNA/DAPI" in dlg.channel_status_banner.text()
        dlg.rescore_channels_button.click()
        assert rescored == [{"bright": "Phase", "nilered": "FM464", "dapi": None}]

        # Explicit Patch Export (nothing written automatically before calling export_patches!)
        export_dir = tmp_path / "exported_patches"
        assert not export_dir.exists()
        # Reset thresholds so patch 0 is HIGH (0.25 < 0.30)
        dlg.set_thresholds(0.30, 0.60)
        res_exp = dlg.export_patches(export_dir, tiers=("HIGH",), selected_only=False)
        assert res_exp["n_exported"] == 1
        csv_path = Path(res_exp["csv_path"])
        assert csv_path.is_file()
        exp_df = pl.read_csv(csv_path)
        assert exp_df.height == 1 and int(exp_df["patch_id"][0]) == 0
        for col in ("bright_file", "af594_file", "dapi_file", "edge_file", "rgb_file"):
            assert (export_dir / str(exp_df[col][0])).is_file()
    finally:
        dlg.close()
        qapp.processEvents()
