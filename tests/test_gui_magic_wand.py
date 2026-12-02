import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
from napari.components import LayerList
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import QThreadPool
from qtpy.QtWidgets import QApplication

from momia3.gui.magic_wand import (
    MagicWandPanel,
    _NonRotatingShapes,
    build_wand_catalog,
    execute_wand_chain,
    export_wand_pipeline,
    validate_wand_chain,
)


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


def test_catalog_boundaries_exclude_stack_and_prob_ops_and_keep_optional_ops():
    catalog = build_wand_catalog()
    assert "preprocess.denoise" in catalog
    assert "segment.threshold_segment" in catalog
    assert "segment.declump" in catalog
    assert "characterize.find_puncta" in catalog
    assert "outline.extract_outlines" in catalog
    assert "midline.extract_midlines" in catalog
    assert "preprocess.dark_correct" in catalog
    assert "preprocess.vignetting_correct" in catalog

    # 3D stack ops & multi-channel prob ops must be excluded from 2D Magic Wand.
    assert "preprocess.bleach_correct" not in catalog
    assert "preprocess.illumination_correct" not in catalog
    assert "preprocess.illumination_basicpy" not in catalog
    assert "segment.prob_to_labels" not in catalog
    assert "segment.omnipose_frame" in catalog
    assert catalog["segment.omnipose_frame"].heavy is True
    assert catalog["segment.omnipose_frame"].requires_torch is True


def test_validate_chain_accepts_typed_pipeline_and_flags_mismatches():
    catalog = build_wand_catalog()
    valid_chain = [
        {"op": "preprocess.denoise", "params": {"method": "gaussian", "sigma": 1.0}},
        {"op": "segment.threshold_segment", "params": {"method": "isodata", "dark_foreground": False}},
        {"op": "segment.declump", "params": {}},
        {"op": "segment.cleanup_labels", "params": {}},
        {"op": "outline.extract_outlines", "params": {}},
        {"op": "midline.extract_midlines", "params": {}},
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

    first_labels = [{"op": "segment.cleanup_labels", "params": {}}]
    assert validate_wand_chain(first_labels, catalog)[0].valid is False


def test_execute_wand_chain_with_halo_and_vector_overlays():
    yy, xx = np.mgrid[0:128, 0:128]
    # Bright horizontal rod inside ROI [32:96, 32:96] plus another outside.
    rod1 = np.exp(-(((yy - 64) ** 2) / 10.0 + ((xx - 64) ** 2) / 140.0))
    rod2 = np.exp(-(((yy - 16) ** 2) / 10.0 + ((xx - 16) ** 2) / 100.0))
    frame = ((rod1 + rod2) * 20000 + 500).astype(np.uint16)

    chain = [
        {"op": "preprocess.denoise", "params": {"method": "gaussian", "sigma": 1.0}},
        {"op": "segment.threshold_segment", "params": {"method": "isodata", "dark_foreground": False}},
        {"op": "segment.declump", "params": {"min_distance": 6}},
        {"op": "outline.extract_outlines", "params": {}},
        {"op": "midline.extract_midlines", "params": {}},
        {"op": "characterize.find_puncta", "params": {"threshold_rel": 0.1}},
    ]
    result = execute_wand_chain(frame, (32, 96, 32, 96), chain, halo=16)
    assert len(result.outputs) == 6
    assert result.outputs[0].data.shape == (64, 64)
    assert result.outputs[1].data.shape == (64, 64)
    assert result.outputs[2].data.shape == (64, 64)
    assert result.n_instances >= 1
    assert result.mask_pixels > 0

    # Outlines & midlines are in global (y, x) coordinates inside the ROI.
    outlines = result.outputs[3].data
    midlines = result.outputs[4].data
    puncta = result.outputs[5].data
    assert len(outlines) >= 1
    assert len(midlines) >= 1
    assert all(poly[:, 0].mean() >= 32 and poly[:, 0].mean() < 96 for poly in outlines)
    assert np.all((puncta[:, 0] >= 32) & (puncta[:, 0] < 96))
    assert np.all((puncta[:, 1] >= 32) & (puncta[:, 1] < 96))

    exported = export_wand_pipeline(chain)
    assert exported == [{"op": c["op"], "params": c["params"]} for c in chain]


def test_magic_wand_panel_reuses_layers_and_slices_nd_dims():
    app = QApplication.instance() or QApplication([])
    viewer = _FakeViewer(step=(1, 2, 0, 0))
    vol = np.zeros((3, 4, 64, 64), dtype=np.uint16)
    vol[1, 2, 20:44, 20:44] = 30000
    viewer.add_image(vol, name="phase")

    panel = MagicWandPanel(viewer)
    panel.activate()
    assert panel._selected_frame(viewer.layers["phase"]).shape == (64, 64)
    assert int(panel._selected_frame(viewer.layers["phase"])[32, 32]) == 30000

    # Simulate drawn ROI rectangle and run two sync passes; layers should be reused.
    panel._roi_layer.data = [np.array([[16, 16], [16, 48], [48, 48], [48, 16]], dtype=float)]
    res1 = execute_wand_chain(panel._selected_frame(viewer.layers["phase"]), (16, 48, 16, 48), panel._chain)
    panel._sync_output_layers(res1, panel._preview_layers, "wand:", apply_visibility=True)
    layer_ids_1 = {idx: id(layer) for idx, layer in panel._preview_layers.items()}
    assert isinstance(panel._preview_layers[2], Labels)

    res2 = execute_wand_chain(panel._selected_frame(viewer.layers["phase"]), (18, 50, 18, 50), panel._chain)
    panel._sync_output_layers(res2, panel._preview_layers, "wand:", apply_visibility=True)
    layer_ids_2 = {idx: id(layer) for idx, layer in panel._preview_layers.items()}
    assert layer_ids_1 == layer_ids_2
    assert tuple(panel._preview_layers[2].translate) == (18, 18)

    # Switching overlay mode updates contour/opacity without recreating layers.
    panel.overlay_combo.setCurrentText("Contour")
    assert panel._preview_layers[2].contour == 2
    assert id(panel._preview_layers[2]) == layer_ids_1[2]
    assert panel._preview_layers[1].blending == "translucent_no_depth"
    assert panel._preview_layers[2].blending == "translucent_no_depth"
    assert viewer.layers.index(panel._preview_layers[1]) < viewer.layers.index(panel._preview_layers[2])
    assert viewer.layers.index(panel._preview_layers[2]) < viewer.layers.index(panel._roi_layer)

    # Adding an image->image preprocess op onto a segmented chain inserts before segmentation.
    bg_idx = panel.op_combo.findData("preprocess.background_correct")
    assert bg_idx >= 0
    panel.op_combo.setCurrentIndex(bg_idx)
    panel._add_selected_op()
    assert [n["op"] for n in panel._chain] == [
        "preprocess.denoise",
        "preprocess.background_correct",
        "segment.threshold_segment",
    ]
    assert all(c.valid for c in validate_wand_chain(panel._chain))

    # Export emits clean pipeline steps.
    exported = []
    panel.pipeline_exported.connect(exported.append)
    panel._export_pipeline()
    assert len(exported) == 1 and len(exported[0]) == len(panel._chain)
    panel.close()
    app.processEvents()


def test_magic_wand_async_preview_and_apply_frame():
    app = QApplication.instance() or QApplication([])
    viewer = _FakeViewer(step=(0, 0))
    frame = np.zeros((64, 64), dtype=np.uint16)
    frame[20:44, 24:40] = 25000
    viewer.add_image(frame, name="phase")

    panel = MagicWandPanel(viewer)
    panel.activate()
    assert not panel.undo_apply_button.isEnabled()
    assert not panel.clear_apply_button.isEnabled()

    panel._roi_layer.data = [np.array([[10, 10], [10, 54], [54, 54], [54, 10]], dtype=float)]
    panel._run_preview()
    assert QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert 2 in panel._preview_layers
    assert panel._preview_layers[2].visible is True
    assert "ROI" in panel.status.text()

    # First Apply frame -> hides ROI preview, enables Undo & Clear.
    panel._apply_to_frame()
    assert QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    assert 2 in panel._result_layers
    assert tuple(panel._result_layers[2].data.shape) == (64, 64)
    assert "full frame" in panel.status.text()
    assert panel._preview_layers[2].visible is False
    assert panel.undo_apply_button.isEnabled()
    assert panel.clear_apply_button.isEnabled()
    first_pixels = int(np.count_nonzero(panel._result_layers[2].data))

    # Tweak sigma and Apply frame again -> pushes first result onto undo stack.
    panel._chain[0]["params"]["sigma"] = 3.0
    panel._apply_to_frame()
    assert QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()

    # Undo restores first full-frame result.
    panel._undo_apply()
    assert int(np.count_nonzero(panel._result_layers[2].data)) == first_pixels
    assert panel.clear_apply_button.isEnabled()

    # Clear removes full-frame layers and restores ROI preview; Undo restores it back.
    panel._clear_applied()
    assert not panel._result_layers
    assert panel._preview_layers[2].visible is True
    assert not panel.clear_apply_button.isEnabled()
    assert panel.undo_apply_button.isEnabled()

    panel._undo_apply()
    assert 2 in panel._result_layers
    assert int(np.count_nonzero(panel._result_layers[2].data)) == first_pixels

    # Undo again reverts back to clean state (no applied layers).
    panel._undo_apply()
    assert not panel._result_layers
    assert panel._preview_layers[2].visible is True
    assert not panel.undo_apply_button.isEnabled()
    assert not panel.clear_apply_button.isEnabled()

    panel.close()
    app.processEvents()

