import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
from napari.components import LayerList
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import QThreadPool
from qtpy.QtWidgets import QApplication

from momia3.gui.hyperview import demo_volume
from momia3.gui.icons import line_icon
from momia3.gui.magic_wand import (
    CATEGORY_SPECS,
    MagicWandPanel,
    PipelineBuilderDialog,
    PipelineComposer,
    _NonRotatingShapes,
    build_preset_chain,
    build_wand_catalog,
    execute_wand_chain,
    export_wand_pipeline,
    validate_wand_chain,
)
from momia3.gui.results import ResultsPanel


class _DummySignal:
    def __init__(self) -> None:
        self._callbacks = []

    def connect(self, cb) -> None:
        self._callbacks.append(cb)

    def emit(self, *args, **kwargs) -> None:
        for cb in list(self._callbacks):
            cb(*args, **kwargs)


class _DummyDims:
    def __init__(self, step=(0, 0, 0, 0)) -> None:
        self.current_step = tuple(step)
        self.events = type("Events", (), {"current_step": _DummySignal()})()


class _FakeViewer:
    """Headless layer-model-only viewer stub (avoids OpenGL context in tests)."""

    def __init__(self, step=(0, 0, 0, 0)) -> None:
        self.layers = LayerList()
        self.dims = _DummyDims(step)

    def add_layer(self, layer):
        self.layers.append(layer)
        return layer

    def add_image(self, data, **kwargs):
        layer = Image(data, **kwargs)
        self.layers.append(layer)
        return layer

    def add_labels(self, data, **kwargs):
        layer = Labels(data, **kwargs)
        self.layers.append(layer)
        return layer

    def add_shapes(self, data, **kwargs):
        layer = Shapes(data, **kwargs)
        self.layers.append(layer)
        return layer

    def add_points(self, data, **kwargs):
        layer = Points(data, **kwargs)
        self.layers.append(layer)
        return layer


def test_category_icons_render():
    QApplication.instance() or QApplication([])
    for _cid, _label, icon_kind, color in CATEGORY_SPECS:
        icon = line_icon(icon_kind, color, 16)
        assert not icon.isNull()
    assert not line_icon("op-timelapse").isNull()
    assert not line_icon("grip").isNull()


def test_magic_wand_roi_has_no_rotation_handle():
    QApplication.instance() or QApplication([])
    layer = _NonRotatingShapes(
        data=[np.array([[10, 10], [10, 50], [50, 50], [50, 10]], dtype=float)],
        ndim=2,
    )
    layer.selected_data = {0}
    box = layer.interaction_box(0)
    assert box is not None
    assert np.array_equal(box[7], box[9])


def test_catalog_boundaries_and_presets():
    catalog = build_wand_catalog()
    assert len(catalog) >= 42
    for expected in (
        "preprocess.gaussian_blur",
        "preprocess.median_filter",
        "preprocess.log_filter",
        "preprocess.multi_log",
        "preprocess.dog_filter",
        "preprocess.convolve",
        "preprocess.unsharp_mask",
        "preprocess.edge_filter",
        "preprocess.ridge_filter",
        "preprocess.contrast_enhance",
        "preprocess.invert_intensity",
        "preprocess.morph_filter",
        "segment.binary_morphology",
        "segment.label_morphology",
        "segment.invert_mask",
    ):
        assert expected in catalog
    assert catalog["preprocess.vignetting_correct"].category == "calibration"
    assert catalog["preprocess.vignetting_correct"].default_overrides == {"estimate": "single_smooth"}
    assert catalog["preprocess.log_filter"].category == "enhance"
    assert catalog["segment.binary_morphology"].category == "segment"
    assert "preprocess.shrink_img_local_min" not in catalog
    assert "preprocess.bleach_correct" not in catalog

    vol = demo_volume()
    assert vol.shape == (8, 2, 1, 320, 400)

    # New preprocessing + binary/label morphology chain runs end-to-end.
    morph_chain = [
        {"op": "preprocess.gaussian_blur", "params": {"sigma": 1.0}, "visible": False},
        {"op": "preprocess.contrast_enhance", "params": {"method": "clahe"}, "visible": False},
        {"op": "segment.threshold_segment", "params": {"method": "local", "dark_foreground": True, "block_size": 25, "local_offset": 0.05}, "visible": False},
        {"op": "segment.binary_morphology", "params": {"operation": "opening", "radius": 1}, "visible": False},
        {"op": "segment.declump", "params": {"min_distance": 5, "min_cell_size": 20}, "visible": False},
        {"op": "segment.label_morphology", "params": {"operation": "expand_labels", "distance": 1}, "visible": True},
    ]
    res_morph = execute_wand_chain(vol[0, 0, 0], (80, 240, 120, 280), morph_chain, halo=16)
    assert res_morph.n_instances is not None and res_morph.n_instances >= 5

    # Phase Bacteria preset segments synthetic bacteria cleanly.
    phase_chain = build_preset_chain("Phase Bacteria", catalog)
    res_phase = execute_wand_chain(vol[0, 0, 0], (80, 240, 120, 280), phase_chain, halo=16)
    assert res_phase.cells_table is not None and res_phase.cells_table.height >= 6

    # Fluorescent Cells preset segments fluorescence channel cleanly.
    fl_chain = build_preset_chain("Fluorescent Cells", catalog)
    res_fl = execute_wand_chain(vol[0, 1, 0], (80, 240, 120, 280), fl_chain, halo=16)
    assert res_fl.cells_table is not None and res_fl.cells_table.height >= 6

    # Detect Puncta preset detects polar foci.
    p_chain = build_preset_chain("Detect Puncta", catalog)
    res_p = execute_wand_chain(vol[0, 1, 0], (80, 240, 120, 280), p_chain, halo=16)
    assert res_p.n_points is not None and res_p.n_points >= 1


def test_validate_chain_accepts_typed_pipeline_and_flags_mismatches():
    catalog = build_wand_catalog()
    valid_chain = [
        {"op": "preprocess.vignetting_correct", "params": {"estimate": "single_smooth"}},
        {"op": "preprocess.denoise", "params": {"method": "gaussian", "sigma": 1.0}},
        {"op": "segment.threshold_segment", "params": {"method": "isodata", "dark_foreground": False}},
        {"op": "segment.declump", "params": {}},
        {"op": "segment.cleanup_labels", "params": {}},
        {"op": "segment.mask_qc", "params": {}},
        {"op": "measure.intensity_stats", "params": {}},
        {"op": "characterize.orientation_coherence", "params": {}},
        {"op": "characterize.midline_profile", "params": {}},
        {"op": "characterize.find_puncta", "params": {}},
    ]
    checks = validate_wand_chain(valid_chain, catalog)
    assert all(c.valid for c in checks)

    bad_chain = [
        {"op": "segment.threshold_segment", "params": {}},
        {"op": "preprocess.denoise", "params": {}},
    ]
    bad_checks = validate_wand_chain(bad_chain, catalog)
    assert bad_checks[0].valid is True
    assert bad_checks[1].valid is False
    assert "expects image" in bad_checks[1].reason


def test_builder_dialog_drag_drop_and_results_panel(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    catalog = build_wand_catalog()
    dlg = PipelineBuilderDialog(build_preset_chain("Phase Bacteria", catalog), catalog)
    dlg._select_category("measure")
    assert dlg.palette_list.count() >= 5
    dlg._select_category("all")

    n_before = len(dlg._chain)
    dlg._on_op_dropped("preprocess.background_correct", 1)
    assert len(dlg._chain) == n_before + 1
    assert dlg._chain[1]["op"] == "preprocess.background_correct"
    dlg._on_row_moved(1, 0)
    assert dlg._chain[0]["op"] == "preprocess.background_correct"
    dlg.close()

    vol = demo_volume()
    res = execute_wand_chain(vol[0, 0, 0], (80, 240, 120, 280), build_preset_chain("Phase Bacteria", catalog))
    rp = ResultsPanel()
    rp.update_from_run(
        cells_df=res.cells_table,
        metrics=res.metrics,
        scope="ROI",
        source_name="Phase",
        n_instances=res.n_instances,
        n_points=res.n_points,
    )
    assert rp.cells_table.rowCount() >= 6
    assert rp.metrics_table.rowCount() >= 4
    csv_path = rp.export_csv(tmp_path / "cells.csv")
    assert csv_path.exists() and csv_path.stat().st_size > 0
    rp.close()
    app.processEvents()


def test_composer_quick_tune_distance_transform_and_undo():
    app = QApplication.instance() or QApplication([])
    viewer = _FakeViewer(step=(0, 0, 0, 0))
    vol = demo_volume()
    viewer.add_image(vol[:, 0], name="Phase")

    panel = PipelineComposer(viewer)
    assert MagicWandPanel is PipelineComposer
    panel.activate()

    # Quick Tune modifies underlying chain parameters cleanly.
    panel.smooth_spin.setValue(1.5)
    assert panel._find_step("preprocess.denoise")["params"]["sigma"] == 1.5
    panel.sens_spin.setValue(-0.08)
    assert abs(panel._find_step("segment.threshold_segment")["params"]["local_offset"] - 0.08) < 1e-6
    panel.min_size_spin.setValue(40)
    assert panel._find_step("segment.declump")["params"]["min_cell_size"] == 40
    panel.split_check.setChecked(False)
    assert panel._find_step("segment.declump") is None
    assert panel._find_step("segment.cleanup_labels") is not None
    panel.split_check.setChecked(True)
    assert panel._find_step("segment.declump") is not None

    # ROI preview defaults to Contour, and switches cleanly to Distance transform.
    panel._roi_layer.data = [np.array([[90, 130], [90, 250], [230, 250], [230, 130]], dtype=float)]
    panel._run_preview()
    assert QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert isinstance(panel._preview_layers[4], Labels)
    assert panel._preview_layers[4].contour == 2

    panel.overlay_combo.setCurrentText("Distance transform")
    app.processEvents()
    assert isinstance(panel._preview_layers[4], Image)
    assert panel._preview_layers[4].blending == "translucent_no_depth"

    panel.overlay_combo.setCurrentText("Contour")
    app.processEvents()
    assert isinstance(panel._preview_layers[4], Labels)

    # Full-frame Apply + contextual Undo / Clear visibility.
    assert panel.undo_apply_button.isHidden()
    assert panel.clear_apply_button.isHidden()
    panel._apply_to_frame()
    assert QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert list(panel._result_layers.keys()) == [4]
    assert isinstance(panel._result_layers[4], Labels)
    assert not panel.undo_apply_button.isHidden()
    assert not panel.clear_apply_button.isHidden()

    panel._clear_applied()
    assert not panel._result_layers
    assert panel.clear_apply_button.isHidden()
    assert not panel.undo_apply_button.isHidden()

    panel._undo_apply()
    assert 4 in panel._result_layers
    panel._undo_apply()
    assert not panel._result_layers
    assert panel.undo_apply_button.isHidden()

    # Guard against unintended full-frame computation when ROI is deselected or toggled off.
    from qtpy.QtCore import Qt

    assert panel.apply_button.focusPolicy() == Qt.NoFocus
    assert panel.apply_button.autoDefault() is False
    panel.set_roi_mode_enabled(True)
    panel._roi_layer.data = [np.array([[90, 130], [90, 250], [230, 250], [230, 130]], dtype=float)]
    panel._run_preview()
    assert QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    # Clearing ROI polygon or turning Magic Wand off clears previews without triggering full-frame.
    panel._roi_layer.data = []
    panel._on_roi_data()
    assert panel._pending_apply_request_id is None
    assert panel._current_applied is None
    assert not panel._preview_layers
    panel.set_roi_mode_enabled(False)
    assert panel._pending_apply_request_id is None
    assert panel._current_applied is None

    panel.close()
    app.processEvents()
