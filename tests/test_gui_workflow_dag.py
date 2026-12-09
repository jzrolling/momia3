import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
from pathlib import Path

import numpy as np
from napari.components import LayerList
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import QThreadPool, Qt
from qtpy.QtWidgets import QApplication, QSplitter

from momia3.gui.dag_engine import (
    BoundedDagCache,
    DagEdgeSpec,
    DagNodeSpec,
    DagWorkflow,
    build_dag_catalog,
    build_dag_template,
    execute_dag,
    export_workflow_json,
    load_workflow_json,
    render_micro_thumbnail,
)
from momia3.gui.hyperview import CHANNELS, demo_volume
from momia3.gui.node_inspector import NodeParamInspector, WorkflowJsonDialog
from momia3.gui.shell import MainShell
from momia3.gui.workflow_dag import DAG_PREVIEW_LAYER, DagNodeItem, DagWireItem, WorkflowDagPanel
from momia3.pipeline import validate


_APP = None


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


def _app():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _channel_names() -> list[str]:
    return [c[0] for c in CHANNELS]


def test_bounded_dag_cache_eviction():
    cache = BoundedDagCache(max_bytes=64 * 1024)
    too_big = np.zeros((200, 200), dtype=np.float32)  # 160 KB > 64 KB cap -> skipped
    cache.put("too_big", "s0", too_big)
    assert cache.total_bytes == 0

    b1 = np.ones((100, 100), dtype=np.float32)  # 40 KB
    b2 = np.ones((100, 100), dtype=np.float32)  # 40 KB -> evicts k1
    cache.put("k1", "s1", b1)
    cache.put("k2", "s2", b2)
    assert cache.get("k1", "s1") is None
    assert cache.get("k2", "s2") is not None
    assert cache.get("k2", "wrong_sig") is None
    assert cache.total_bytes <= 64 * 1024


def test_dual_channel_dag_execution_memory_and_json_roundtrip():
    _app()
    vol = demo_volume()
    names = _channel_names()
    sources = {name: vol[0, idx, 0] for idx, name in enumerate(names)}
    catalog = build_dag_catalog()
    wf = build_dag_template("Dual-Channel Blobs", names)

    # Full-frame run with focused node retains focused buffer and releases off-focus intermediates
    res = execute_dag(
        wf,
        sources,
        bounds=(0, 320, 0, 400),
        catalog=catalog,
        focused_node_id="combine",
        is_full_frame=True,
    )
    assert not res.cancelled
    assert res.cells_table is not None and not res.cells_table.is_empty()
    assert res.cells_table.height > 0
    assert res.node_outputs["combine"].data is not None
    off_focus_ids = [n.id for n in wf.nodes if n.id != "combine" and n.op != "gui.multi_measure"]
    assert off_focus_ids
    for nid in off_focus_ids:
        assert res.node_outputs[nid].data is None  # eagerly evicted off-focus buffer
        assert res.node_outputs[nid].thumbnail is not None

    # Early cancellation stops before executing nodes
    cancelled = execute_dag(
        wf,
        sources,
        bounds=(40, 200, 40, 240),
        catalog=catalog,
        cancel_check=lambda: True,
    )
    assert cancelled.cancelled is True

    # JSON roundtrip + pipeline.engine validation of executable steps
    payload = export_workflow_json(wf)
    assert "steps" in payload and "layout" in payload
    reloaded = load_workflow_json(payload)
    assert [n.id for n in reloaded.nodes] == [n.id for n in wf.nodes]
    assert len(reloaded.edges) == len(wf.edges)

    # Validate non-GUI pipeline steps against momia3.pipeline engine
    from momia3.pipeline import describe as pipeline_describe

    for step in payload["steps"]:
        if not step["op"].startswith("gui."):
            assert pipeline_describe(step["op"])["name"] == step["op"]

    # Validate linear pipeline subset through momia3.pipeline.validate
    simple_wf = build_dag_template("Phase Bacteria", names)
    simple_payload = export_workflow_json(simple_wf)
    pipe_steps = []
    for step in simple_payload["steps"]:
        if step["op"] == "gui.channel_source":
            pipe_steps.append({"id": step["id"], "op": "io.import_synth", "params": {}})
        elif step["op"].startswith("gui."):
            continue
        else:
            s = dict(step)
            s["inputs"] = {
                k: (f"{v.split('.')[0]}.truth_labels" if str(v).startswith("src_") else v)
                for k, v in (step.get("inputs") or {}).items()
            }
            pipe_steps.append(s)
    errors = validate({"steps": pipe_steps})
    assert errors == [], errors


def test_workflow_dag_panel_single_node_inspector_and_json_dialog():
    _app()
    vol = demo_volume()
    viewer = _FakeViewer()
    viewer.add_image(vol[:, 0, 0], name="Phase")
    viewer.add_image(vol[:, 1, 0], name="Fluorescence")

    dag = WorkflowDagPanel(viewer)
    inspector = NodeParamInspector()
    dag.node_selected.connect(
        lambda node, desc: inspector.set_node(node, desc, channels=dag.available_channels())
    )
    inspector.params_changed.connect(dag.update_node_params)
    inspector.bypass_toggled.connect(lambda nid, b: dag.toggle_node_bypass(nid, b))

    try:
        # Empty state when nothing selected
        inspector.set_node(None, None)
        assert inspector.title_label.text() == "No node selected"

        # Clicking convolve node loads single-operator param UI with 3x3 matrix editor
        conv_node = DagNodeSpec(
            id="conv1",
            op="preprocess.convolve",
            title="Convolve",
            params={"kernel_preset": "custom", "kernel_json": "[[0,-1,0],[-1,5,-1],[0,-1,0]]"},
            x=180.0,
            y=60.0,
        )
        wf = DagWorkflow(
            nodes=[
                DagNodeSpec(id="ch1", op="gui.channel_source", title="Ch: Phase", params={"channel": "Phase"}),
                conv_node,
            ],
            edges=[DagEdgeSpec("ch1", "image", "conv1", "image")],
            active_node="conv1",
        )
        dag.set_workflow(wf)
        assert inspector._node is not None and inspector._node.id == "conv1"
        assert inspector._matrix_editor is not None
        assert inspector._matrix_editor._cells[1][1].value() == 5.0

        # Mutating matrix emits params_changed -> updates node params cleanly
        inspector._matrix_editor._cells[1][1].setValue(9.0)
        assert "9.0" in dag.workflow.node_map()["conv1"].params["kernel_json"]

        # Hidden JSON dialog apply works seamlessly
        dlg = WorkflowJsonDialog(dag.workflow)
        assert dlg.editor.toPlainText().strip().startswith("{")
        dlg.close()

        dag.run_workflow(full_frame=False)
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()
        assert dag._last_result is not None
        assert any(layer.name.startswith(DAG_PREVIEW_LAYER) for layer in viewer.layers)
    finally:
        dag.dispose()
        dag.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_dag_wire_spline_stays_smooth_when_close():
    _app()
    from qtpy.QtCore import QPointF

    wire = DagWireItem(DagEdgeSpec("a", "image", "b", "image"))
    # Closely spaced forward nodes (18px apart) must keep cubic control points monotonic
    wire.update_endpoints(QPointF(100.0, 50.0), QPointF(118.0, 62.0))
    path = wire.path()
    assert path.elementCount() == 4
    c1 = path.elementAt(1)
    c2 = path.elementAt(2)
    assert 100.0 <= c1.x <= c2.x <= 118.0

    # Nearly touching sockets (< 12px) keep tangent bounded instead of forming a 72px loop
    wire.update_endpoints(QPointF(100.0, 50.0), QPointF(104.0, 54.0))
    path2 = wire.path()
    assert path2.elementAt(1).x <= 104.0 and path2.elementAt(2).x >= 100.0

    # Backward connection cleanly sweeps without collapsing handles
    wire.update_endpoints(QPointF(200.0, 80.0), QPointF(80.0, 80.0))
    assert wire.path().elementCount() == 4


def test_main_shell_workflow_mode_50_50_split_and_popout():
    _app()
    shell = MainShell()
    try:
        # Inject headless viewer stub to avoid OpenGL context creation under QT offscreen
        vol = demo_volume()
        fake_viewer = _FakeViewer()
        fake_viewer.add_image(vol[:, 0, 0], name="Phase")
        fake_viewer.add_image(vol[:, 1, 0], name="Fluorescence")
        fake_hv = type("_FakeHyperView", (), {"viewer": fake_viewer, "layers": list(fake_viewer.layers)})()
        shell._viewer_panel._hyperview = fake_hv
        shell._viewer_panel.ensure_hyperview = lambda: fake_hv

        # Startup remains minimalist Simple mode
        assert shell._workflow_mode is False
        assert shell._viewer_panel._dag_host.isVisible() is False

        # Switching to Workflow mode creates 50/50 bottom DAG + single-node inspector
        shell.show()
        shell.resize(1200, 760)
        shell.set_workflow_mode(True)
        QApplication.processEvents()
        assert shell._workflow_mode is True
        assert shell._workflow_dag is not None
        assert shell._node_inspector is not None
        assert shell._viewer_panel._dag_host.isVisibleTo(shell._viewer_panel)
        assert shell._inspector._analyze_stack.currentIndex() == 1

        # Bottom ComfyUI dock sits cleanly at 50% / 50% vertical split
        splitter = shell._viewer_panel.findChild(QSplitter, "CenterStageSplitter")
        assert splitter is not None
        shell._viewer_panel.apply_even_split()
        QApplication.processEvents()
        top_h, bottom_h = splitter.sizes()
        assert top_h > 0 and bottom_h > 0
        assert abs(top_h - bottom_h) <= 2

        # Popping out DAG opens floating full window and clears Napari dock back to 100%
        shell._workflow_dag.popout_btn.click()
        QApplication.processEvents()
        assert shell._workflow_popped_out is True
        assert shell._dag_popout is not None and shell._dag_popout.isVisible()
        assert shell._viewer_panel._dag_host.isVisible() is False
        assert "Dock back" in shell._workflow_dag.popout_btn.text()

        # Fit-to-view shrinks wide workflows in small docks and caps max scale on huge windows
        gv = shell._workflow_dag.graph_view
        shell._workflow_dag.fit_btn.click()
        assert 0.25 <= gv.transform().m11() <= 1.25

        # Docking back restores DAG into bottom 50/50 dock
        shell._workflow_dag.popout_btn.click()
        QApplication.processEvents()
        assert shell._workflow_popped_out is False
        assert shell._viewer_panel._dag_host.isVisibleTo(shell._viewer_panel)
        assert "Pop out" in shell._workflow_dag.popout_btn.text()

        # Narrow dock viewport triggers adaptive scale < 1.0 when DAG is wider than viewport
        gv.resize(520, 260)
        gv.fit_workflow()
        assert 0.25 <= gv.transform().m11() < 1.0

        # Turning Magic Wand off or clearing ROI must clear previews cleanly and never run full frame
        shell._workflow_dag.run_workflow(full_frame=False, allow_fallback=True)
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()
        assert any(layer.name.startswith(DAG_PREVIEW_LAYER) for layer in fake_viewer.layers)
        shell._on_magic_wand_toggled(False)
        QApplication.processEvents()
        assert not any(layer.name.startswith(DAG_PREVIEW_LAYER) for layer in fake_viewer.layers)
        prev_req = shell._workflow_dag._request_id
        shell._workflow_dag.run_workflow(full_frame=False, allow_fallback=False)
        assert shell._workflow_dag._request_id == prev_req + 1
        assert "Draw ROI box" in shell._workflow_dag.status_label.text()

        # Re-enabling Magic Wand ROI and running DAG keeps Magic Wand ROI on top and active
        shell._on_magic_wand_toggled(True)
        roi_layer = fake_viewer.layers["Magic Wand ROI"]
        roi_layer.data = [np.array([[60, 80], [60, 260], [220, 260], [220, 80]], dtype=float)]
        shell._workflow_dag.run_workflow(full_frame=False, allow_fallback=False)
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()
        assert fake_viewer.layers[-1] is roi_layer
        assert fake_viewer.layers.selection.active is roi_layer

        # Switching back restores clean Simple mode without deleting tabs/columns
        shell.set_workflow_mode(False)
        QApplication.processEvents()
        assert shell._inspector._analyze_stack.currentIndex() == 0
        assert shell._viewer_panel._dag_host.isVisible() is False
    finally:
        # Prevent MainShell.closeEvent from calling fake_viewer.close() unnecessarily
        shell._viewer_panel._hyperview = None
        shell.close()
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()


def test_aspect_preserving_thumbnail_and_node_card_size():
    _app()
    from momia3.gui.dag_engine import DagNodeOutput

    tall = np.zeros((200, 60), dtype=np.float32)
    q_tall = render_micro_thumbnail("image", tall)
    assert q_tall.height() > q_tall.width()
    ratio_tall = q_tall.width() / q_tall.height()
    assert abs(ratio_tall - (60.0 / 200.0)) < 0.05

    wide = np.zeros((60, 200), dtype=np.float32)
    q_wide = render_micro_thumbnail("mask", wide)
    assert q_wide.width() > q_wide.height()
    ratio_wide = q_wide.width() / q_wide.height()
    assert abs(ratio_wide - (200.0 / 60.0)) < 0.15

    node_item = DagNodeItem(DagNodeSpec("n1", "preprocess.gaussian_blur", "gaussian_blur"), None)
    node_item.update_output(DagNodeOutput("n1", "preprocess.gaussian_blur", "image", None, q_tall, 1.0, "200x60"))
    dw_tall, dh_tall = node_item._thumb_draw_size
    assert dh_tall > dw_tall
    assert node_item.node_h > 104.0

    node_item.update_output(DagNodeOutput("n1", "preprocess.gaussian_blur", "mask", None, q_wide, 1.0, "60x200"))
    dw_wide, dh_wide = node_item._thumb_draw_size
    assert dw_wide > dh_wide


def test_dag_workspace_wheel_pans_instead_of_zooming_and_toolbar_zoom_works():
    _app()
    from qtpy.QtCore import QPoint, QPointF, Qt
    from qtpy.QtGui import QWheelEvent

    vol = demo_volume()
    viewer = _FakeViewer()
    viewer.add_image(vol[:, 0, 0], name="Phase")
    viewer.add_image(vol[:, 1, 0], name="Fluorescence")
    dag = WorkflowDagPanel(viewer)
    try:
        dag.resize(700, 320)
        dag.show()
        QApplication.processEvents()

        gv = dag.graph_view
        gv.reset_zoom()
        assert gv.transform().m11() == 1.0
        assert dag.zoom_reset_btn.text() == "100%"

        # Plain wheel event (trackpad horizontal/vertical swipe) must NOT change zoom scale
        ev_plain = QWheelEvent(
            QPointF(200, 120),
            QPointF(200, 120),
            QPoint(0, 0),
            QPoint(-120, 60),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.NoScrollPhase,
            False,
        )
        gv.wheelEvent(ev_plain)
        assert gv.transform().m11() == 1.0

        # Toolbar +/-/100% buttons and Ctrl+Wheel zoom smoothly and update label
        dag.zoom_in_btn.click()
        zoomed_in = gv.transform().m11()
        assert zoomed_in > 1.05
        assert dag.zoom_reset_btn.text() != "100%"

        dag.zoom_out_btn.click()
        assert gv.transform().m11() < zoomed_in

        ev_ctrl = QWheelEvent(
            QPointF(200, 120),
            QPointF(200, 120),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.NoButton,
            Qt.ControlModifier,
            Qt.NoScrollPhase,
            False,
        )
        before_ctrl = gv.transform().m11()
        gv.wheelEvent(ev_ctrl)
        assert gv.transform().m11() > before_ctrl

        dag.zoom_reset_btn.click()
        assert gv.transform().m11() == 1.0
        assert dag.zoom_reset_btn.text() == "100%"
    finally:
        dag.dispose()
        dag.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_atomic_operator_taxonomy_and_grouped_browser():
    _app()
    from momia3.gui.dag_engine import OP_GROUP_ORDER
    from momia3.gui.workflow_dag import OperatorSearchDialog

    catalog = build_dag_catalog()
    # Grouped by atomic function rather than .py module
    assert catalog["preprocess.gaussian_blur"].group == "Basic & Primary Filters"
    assert catalog["preprocess.log_filter"].group == "Basic & Primary Filters"
    assert "scipy" in catalog["preprocess.log_filter"].origin
    assert catalog["preprocess.morph_filter"].group == "Morphology"
    assert catalog["segment.binary_morphology"].group == "Morphology"
    assert catalog["segment.combine_masks"].group == "Morphology"

    dlg = OperatorSearchDialog(catalog)
    try:
        assert dlg.group_list.count() >= len(OP_GROUP_ORDER)
        dlg.select_group("Morphology")
        assert dlg.tree_widget.topLevelItemCount() == 3  # Grayscale, Binary, Instance

        # Searching switches cleanly to matching across all groups including origin tags
        dlg.search.setText("log_filter")
        QApplication.processEvents()
        assert dlg.tree_widget.topLevelItemCount() >= 1
        cur = dlg.tree_widget.currentItem()
        assert cur is not None and cur.data(0, Qt.UserRole) == "preprocess.log_filter"
        assert "Basic & Primary Filters" in dlg.detail_desc.text()

        chosen = []
        dlg.op_chosen.connect(chosen.append)
        dlg.add_btn.click()
        assert chosen == ["preprocess.log_filter"]
    finally:
        dlg.close()


def test_unwired_node_preserves_previews_and_run_roi_beats_debounce():
    _app()
    vol = demo_volume()
    viewer = _FakeViewer()
    viewer.add_image(vol[:, 0, 0], name="Phase")
    viewer.add_image(vol[:, 1, 0], name="Fluorescence")

    dag = WorkflowDagPanel(viewer)
    try:
        dag.show()
        wf = build_dag_template("Phase Bacteria", ["Phase"])
        dag.set_workflow(wf)
        dag.run_workflow(full_frame=False, allow_fallback=True)
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()

        # Existing pipeline nodes have valid previews before adding a new node
        assert dag._last_result is not None
        assert dag.graph_view.node_items["blur"].thumbnail is not None
        assert dag.graph_view.node_items["thresh"].thumbnail is not None

        # Simulate adding an unwired median_filter node (with pending debounce armed)
        med = DagNodeSpec(
            id="med1",
            op="preprocess.median_filter",
            title="median_filter",
            params=dict(dag.catalog["preprocess.median_filter"].default_params),
            x=220.0,
            y=200.0,
        )
        dag.workflow.nodes.append(med)
        dag.workflow.active_node = "med1"
        dag.graph_view.load_workflow(dag.workflow)
        # Thumbnails on previously rendered nodes must survive _rebuild_scene() immediately
        assert dag.graph_view.node_items["blur"].thumbnail is not None
        assert dag.graph_view.node_items["thresh"].thumbnail is not None

        # Schedule a debounce run (no Magic Wand ROI box yet) then immediately click Run ROI
        dag._schedule_run()
        assert dag._debounce.isActive()
        dag.run_workflow(full_frame=False, allow_fallback=True)
        # Run ROI must disarm the stale debounce timer so it doesn't clobber the explicit run
        assert not dag._debounce.isActive()
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()

        # Upstream valid branch still ran & kept previews, while med1 reports unwired
        assert dag._last_result is not None
        assert dag._last_result.node_outputs["med1"].summary == "unwired"
        assert dag.graph_view.node_items["blur"].thumbnail is not None
        assert dag.graph_view.node_items["thresh"].thumbnail is not None
        assert dag.graph_view.node_items["med1"].summary_text == "unwired"

        # Now wire src_phase -> med1 and draw a Magic Wand ROI rectangle -> med1 computes cleanly
        dag.workflow.edges.append(DagEdgeSpec("src_phase", "image", "med1", "image"))
        dag.graph_view.load_workflow(dag.workflow)
        roi = Shapes(np.array([[[20.0, 20.0], [20.0, 140.0], [120.0, 140.0], [120.0, 20.0]]]), shape_type="rectangle", name="Magic Wand ROI")
        viewer.layers.append(roi)
        dag._hook_roi_layer()
        dag.run_workflow(full_frame=False, allow_fallback=False)
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()
        assert dag._last_result.node_outputs["med1"].data is not None
        assert dag.graph_view.node_items["med1"].thumbnail is not None
        assert any(layer.name.startswith(DAG_PREVIEW_LAYER) for layer in viewer.layers)

        # Disconnecting an input wire keeps existing QGraphicsObject node items alive (no use-after-free)
        med_item_before = dag.graph_view.node_items["med1"]
        sock_pos = med_item_before.socket_scene_pos("image", False)
        dag.graph_view._start_wire_drag("med1", "image", "image", False, sock_pos)
        assert dag.graph_view.node_items["med1"] is med_item_before
        assert not any(w.edge.dst_node == "med1" for w in dag.graph_view.wire_items)

        # Workers disable C++ QRunnable autoDelete so Python refs stay safe
        from momia3.gui.dag_engine import DagWorker
        from momia3.gui.magic_wand import _WandWorker, build_wand_catalog

        dw = DagWorker(1, dag.workflow, {"Phase": vol[0, 0, 0]}, (0, 32, 0, 32), catalog=dag.catalog, cache=None, context_key="t", focused_node_id=None, is_full_frame=False, cancel_check=lambda: False)
        ww = _WandWorker(1, vol[0, 0, 0], (0, 32, 0, 32), [], 4, build_wand_catalog(), False)
        assert dw.autoDelete() is False
        assert ww.autoDelete() is False
    finally:
        dag.dispose()
        dag.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_workflow_floating_cache_json_icon_and_channel_settings_compositor():
    _app()
    from momia3.gui.hyperview import HyperViewChannelPanel

    vol = demo_volume()
    viewer = _FakeViewer()
    l_phase = viewer.add_image(vol[:, 0, 0], name="Phase", colormap="gray")
    l_fluor = viewer.add_image(vol[:, 1, 0], name="Fluorescence", colormap="green")

    dag = WorkflowDagPanel(viewer)
    try:
        dag.resize(900, 320)
        dag.show()
        QApplication.processEvents()

        # Cache badge floats in bottom-right of canvas viewport without blocking input
        assert dag.cache_label is dag.graph_view.cache_badge
        assert dag.cache_label.parent() is dag.graph_view.viewport()
        assert dag.cache_label.testAttribute(Qt.WA_TransparentForMouseEvents)
        vp = dag.graph_view.viewport().rect()
        assert dag.cache_label.geometry().right() >= vp.width() - 32
        assert dag.cache_label.geometry().bottom() >= vp.height() - 32

        # JSON control is an icon-only button
        assert dag.json_btn.text() == ""
        assert not dag.json_btn.icon().isNull()

        # Refactored Channel Settings compositor & card controls
        ch_panel = HyperViewChannelPanel(viewer, compact=True)
        ch_panel.bind_layers([l_phase, l_fluor])
        assert len(ch_panel.rows) == 2
        assert set(ch_panel.overlay_buttons.keys()) == {"composite", "additive", "blend", "print"}

        # Composite mode sets brightfield base translucent and fluorescence additive above
        ch_panel.set_overlay_mode("composite")
        assert l_phase.blending == "translucent_no_depth"
        assert l_fluor.blending == "additive"
        assert l_phase.visible and l_fluor.visible

        # Inverted Print mode maps brightfield/fluor to inverted print LUTs + minimum blend
        ch_panel.set_overlay_mode("print")
        assert l_phase.blending == "minimum"
        assert l_fluor.blending == "minimum"
        assert l_phase.colormap.name == "gray_r"
        assert l_fluor.colormap.name == "I Forest"

        # Switching back to composite restores forward pseudocolors + additive merge
        ch_panel.set_overlay_mode("composite")
        assert l_phase.colormap.name == "gray"
        assert l_fluor.colormap.name == "green"
        assert l_fluor.blending == "additive"

        # Palette preset assigns distinct colorblind-safe pseudocolors cleanly
        ch_panel.apply_palette("okabe")
        assert l_phase.colormap.name == "gray"
        assert l_fluor.colormap.name == "cyan"

        # Dual-handle contrast range bar updates layer.contrast_limits
        ch_panel.rows[1].contrast_slider.range_changed.emit(2000.0, 25000.0)
        assert tuple(round(x, 1) for x in l_fluor.contrast_limits) == (2000.0, 25000.0)

        # Channel panel adapts height cleanly for 1..5 channels and scrolls past 5
        h_two = ch_panel.scroll.maximumHeight()
        extra_layers = [
            viewer.add_image(vol[:, 1, 0], name=f"Ch{i}", colormap="cyan")
            for i in range(3, 6)
        ]
        ch_panel.bind_layers([l_phase, l_fluor, *extra_layers])
        h_five = ch_panel.scroll.maximumHeight()
        assert h_five > h_two
        assert ch_panel.scroll.verticalScrollBarPolicy() == Qt.ScrollBarAlwaysOff

        extra_sixth = viewer.add_image(vol[:, 1, 0], name="Ch6", colormap="magenta")
        ch_panel.bind_layers([l_phase, l_fluor, *extra_layers, extra_sixth])
        assert ch_panel.scroll.maximumHeight() == h_five
        assert ch_panel.scroll.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded

        ch_panel.close()
    finally:
        dag.dispose()
        dag.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_dag_outlines_to_midlines_and_cache_preserve_wire_dicts():
    """extract_outlines -> extract_midlines -> fill_cells_midline keeps canonical dicts in cache/wires."""
    _app()
    from skimage.draw import ellipse

    img = np.full((120, 120), 100.0, dtype=np.float32)
    rr, cc = ellipse(60, 60, 5, 16, shape=img.shape)
    img[rr, cc] = 20.0
    sources = {"Phase": img}
    catalog = build_dag_catalog()

    wf = DagWorkflow(
        name="outlines_midlines",
        nodes=[
            DagNodeSpec("src", "gui.channel_source", "Phase", {"channel": "Phase", "z_project": "slice"}),
            DagNodeSpec(
                "thresh",
                "segment.threshold_segment",
                "thresh",
                {"method": "isodata", "dark_foreground": True, "min_size": 15},
            ),
            DagNodeSpec("declump", "segment.declump", "declump", {"min_distance": 4, "min_cell_size": 15}),
            DagNodeSpec("outlines", "outline.extract_outlines", "outlines", {}),
            DagNodeSpec("midlines", "midline.extract_midlines", "midlines", {}),
            DagNodeSpec("meas", "gui.multi_measure", "measure", {"pixel_microns": 0.065}),
            DagNodeSpec("fill_m", "midline.fill_cells_midline", "fill_midline", {}),
        ],
        edges=[
            DagEdgeSpec("src", "image", "thresh", "image"),
            DagEdgeSpec("thresh", "mask", "declump", "mask"),
            DagEdgeSpec("declump", "labels", "outlines", "labels"),
            DagEdgeSpec("src", "image", "outlines", "intensity"),
            DagEdgeSpec("declump", "labels", "midlines", "labels"),
            DagEdgeSpec("outlines", "outlines", "midlines", "outlines"),
            DagEdgeSpec("declump", "labels", "meas", "labels"),
            DagEdgeSpec("meas", "cells", "fill_m", "cells"),
            DagEdgeSpec("midlines", "midlines", "fill_m", "midlines"),
        ],
        active_node="midlines",
    )

    cache = BoundedDagCache()
    # Pass 1 (uncached): must produce outlines shapes, midline branches, and filled cells
    res1 = execute_dag(
        wf,
        sources,
        bounds=(10, 110, 10, 110),
        catalog=catalog,
        cache=cache,
        tolerate_incomplete=False,
    )
    out_out = res1.node_outputs["outlines"]
    mid_out = res1.node_outputs["midlines"]
    assert isinstance(out_out.data, list) and len(out_out.data) >= 1
    assert isinstance(mid_out.data, list) and len(mid_out.data) >= 1
    assert "outlines" in out_out.summary and not mid_out.summary.startswith("err:")
    assert res1.node_outputs["fill_m"].cells_table is not None
    assert res1.node_outputs["fill_m"].cells_table["length_um"].null_count() == 0

    # Thumbnails for outlines & midlines should render visible vector strokes (not flat dark blank)
    qimg_out = out_out.thumbnail
    qimg_mid = mid_out.thumbnail
    assert qimg_out is not None and qimg_mid is not None
    ptr_out = np.frombuffer(bytes(qimg_out.constBits().asarray(qimg_out.sizeInBytes())), dtype=np.uint8)
    ptr_mid = np.frombuffer(bytes(qimg_mid.constBits().asarray(qimg_mid.sizeInBytes())), dtype=np.uint8)
    assert int(ptr_out.max()) > 40
    assert int(ptr_mid.max()) > 40

    # Pass 2 (cache hit): wire values from BoundedDagCache must still work downstream
    res2 = execute_dag(
        wf,
        sources,
        bounds=(10, 110, 10, 110),
        catalog=catalog,
        cache=cache,
        tolerate_incomplete=False,
    )
    assert res2.node_outputs["outlines"].cached is True
    assert res2.node_outputs["midlines"].cached is True
    assert isinstance(res2.node_outputs["outlines"].data, list) and len(res2.node_outputs["outlines"].data) >= 1
    assert isinstance(res2.node_outputs["midlines"].data, list) and len(res2.node_outputs["midlines"].data) >= 1


def test_apply_frame_then_select_declump_overlays_multilabel_on_canvas():
    """After Apply Frame while another node is focused, clicking declump overlays full-frame Labels."""
    _app()
    vol = demo_volume()
    viewer = _FakeViewer()
    viewer.add_image(vol[:, 0, 0], name="Phase")
    viewer.add_image(vol[:, 1, 0], name="Fluorescence")

    dag = WorkflowDagPanel(viewer)
    try:
        # Focus downstream multi_measure node before clicking Apply Frame
        dag.workflow.active_node = "measure"
        dag.graph_view.load_workflow(dag.workflow)

        dag.run_workflow(full_frame=True)
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()
        assert dag._last_result is not None
        assert dag._last_was_full_frame is True
        # Off-focus declump was evicted during full-frame run
        assert dag._last_result.node_outputs["declump"].data is None

        # User clicks declump node -> must re-resolve in full-frame scope (via cache) & overlay Labels
        dag.graph_view._on_node_clicked("declump")
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()

        assert dag.workflow.active_node == "declump"
        assert dag._last_was_full_frame is True
        declump_out = dag._last_result.node_outputs["declump"]
        assert declump_out.data is not None
        assert declump_out.data.shape == vol.shape[-2:]
        assert dag._preview_layer is not None
        assert dag._preview_layer.name == f"{DAG_PREVIEW_LAYER}:declump"
        assert tuple(dag._preview_layer.translate) == (0, 0)
        assert dag._preview_layer.data.shape == vol.shape[-2:]
    finally:
        dag.dispose()
        dag.close()
        QThreadPool.globalInstance().waitForDone(5000)


def test_calibrate_apply_basic_in_dag_catalog_and_roi_execution(tmp_path: Path):
    """Option 2: calibrate.apply_basic appears in catalog and applies Project BaSiC profiles on ROIs."""
    import tifffile

    from momia3 import Project

    _app()
    cat = build_dag_catalog()
    assert "calibrate.apply_basic" in cat
    desc = cat["calibrate.apply_basic"]
    assert desc.available is True
    assert desc.category == "calibration"
    assert desc.group == "Calibration & Illumination"
    assert desc.subgroup == "Sensor Calibration"
    assert any(p.name == "image" for p in desc.inputs)
    assert any(p.name == "image" for p in desc.outputs)

    # Create a Project with a known flatfield (Phase=2.0 on right half, GFP=4.0 everywhere)
    raw_dir = tmp_path / "raw_basic_dag"
    raw_dir.mkdir()
    raw_arr = np.full((2, 32, 32), 200, dtype=np.uint16)
    tifffile.imwrite(str(raw_dir / "fov0.tif"), raw_arr, metadata={"axes": "CYX"})

    proj_dir = tmp_path / "basic_dag.momia3"
    proj = Project.create(
        proj_dir,
        name="basic_dag_test",
        raw_roots={"RAW_ROOT": raw_dir},
        channels=["Phase", "GFP"],
    )
    proj.register_fovs(raw_dir, batch_id="B1")
    flat = np.ones((2, 32, 32), dtype=np.float32)
    flat[0, :, 16:] = 2.0
    flat[1, :, :] = 4.0
    proj.save_basic_calibration("B1", flatfield=flat)

    # Execute DAG with upstream gui.channel_source selecting "Phase" -> inferred_channel="Phase"
    wf = DagWorkflow(
        nodes=[
            DagNodeSpec("src", "gui.channel_source", "Ch: Phase", {"channel": "Phase"}, 0, 0),
            DagNodeSpec("basic", "calibrate.apply_basic", "Apply BaSiC", {"channel": ""}, 200, 0),
        ],
        edges=[
            DagEdgeSpec("src", "image", "basic", "image"),
        ],
        active_node="basic",
    )
    sources = {"Phase": raw_arr[0].astype(np.float32), "GFP": raw_arr[1].astype(np.float32)}
    res = execute_dag(
        wf,
        sources,
        bounds=(8, 24, 16, 28),
        catalog=cat,
        project_path=proj.root,
        fov_id=0,
        batch_id="B1",
    )
    out = res.node_outputs["basic"].data
    assert out is not None
    assert out.shape == (16, 12)
    # Pixel region x in [16, 28) has Phase flatfield=2.0 -> 200 / 2.0 = 100.0
    assert np.allclose(out, 100.0, atol=1e-3)

    # Missing calibration falls back cleanly in 'identity' mode
    res_id = execute_dag(
        DagWorkflow(
            nodes=[
                DagNodeSpec("src", "gui.channel_source", "Ch: Phase", {"channel": "Phase"}, 0, 0),
                DagNodeSpec(
                    "basic",
                    "calibrate.apply_basic",
                    "Apply BaSiC",
                    {"channel": "Phase", "batch_id": "MissingBatch", "fallback": "identity"},
                    200,
                    0,
                ),
            ],
            edges=[DagEdgeSpec("src", "image", "basic", "image")],
            active_node="basic",
        ),
        sources,
        bounds=(0, 16, 0, 16),
        catalog=cat,
        project_path=proj.root,
        fov_id=0,
    )
    assert np.allclose(res_id.node_outputs["basic"].data, 200.0)


def test_math_mask_to_labels_and_curvature_inshade_nodes():
    """Verify issues #1, #2, #4: arithmetic ops, mask_to_labels, and curvature/InShaDe nodes."""
    _app()
    cat = build_dag_catalog()

    # #1: Basic image arithmetic & scalar math (+, -, *, /, affine, sqrt)
    for op_name in ("preprocess.image_math", "preprocess.scalar_math", "preprocess.invert_intensity"):
        assert op_name in cat and cat[op_name].available

    # #2: Explicit mask -> labels connected component labeling
    assert "segment.mask_to_labels" in cat
    assert cat["segment.mask_to_labels"].available
    assert cat["segment.mask_to_labels"].group == "Morphology"

    # #4: Curvature / InShaDe replacements visible in catalog & searchable by 'inshade'
    for cur_op in (
        "characterize.curvature_shape_space",
        "characterize.efd_shape_space",
        "outline.curvature_shape_descriptors",
    ):
        assert cur_op in cat
        assert cat[cur_op].available is True

    from momia3.gui.workflow_dag import OperatorSearchDialog

    dlg = OperatorSearchDialog(cat)
    try:
        dlg.search.setText("inshade")
        QApplication.processEvents()
        found_ops = []
        for i in range(dlg.tree_widget.topLevelItemCount()):
            hdr = dlg.tree_widget.topLevelItem(i)
            for j in range(hdr.childCount()):
                found_ops.append(hdr.child(j).data(0, Qt.UserRole))
        assert "characterize.curvature_shape_space" in found_ops
        assert "outline.curvature_shape_descriptors" in found_ops
    finally:
        dlg.close()

    # Execute DAG combining image_math + scalar_math + mask_to_labels + curvature_shape_space
    h, w = 48, 48
    img_a = np.full((h, w), 100.0, dtype=np.float32)
    img_b = np.full((h, w), 40.0, dtype=np.float32)
    # Create two synthetic separated bacteria-like foreground regions in mask_src
    img_a[8:18, 8:20] = 200.0
    img_a[28:38, 24:40] = 200.0

    wf = DagWorkflow(
        nodes=[
            DagNodeSpec("sa", "gui.channel_source", "Ch: A", {"channel": "A"}, 0, 0),
            DagNodeSpec("sb", "gui.channel_source", "Ch: B", {"channel": "B"}, 0, 120),
            DagNodeSpec("diff", "preprocess.image_math", "Diff", {"operation": "subtract"}, 160, 0),
            DagNodeSpec("scaled", "preprocess.scalar_math", "Scale", {"operation": "affine", "scale": 2.0, "offset": 10.0}, 320, 0),
            DagNodeSpec("thr", "segment.threshold_segment", "Thr", {"method": "isodata", "dark_foreground": False, "min_size": 10}, 480, 0),
            DagNodeSpec("m2l", "segment.mask_to_labels", "Mask2Labels", {"connectivity": 2, "min_size": 10}, 640, 0),
            DagNodeSpec("meas", "gui.multi_measure", "Measure", {"pixel_microns": 0.065}, 800, 0),
            DagNodeSpec("outl", "outline.extract_outlines", "Outlines", {}, 800, 120),
            DagNodeSpec("desc", "outline.curvature_shape_descriptors", "InShaDe Desc", {"n_harmonics": 8}, 960, 180),
            DagNodeSpec("geom", "outline.fill_cells_geometry", "FillGeom", {}, 960, 0),
            DagNodeSpec("curv", "characterize.curvature_shape_space", "Curvature", {"n_components": 2}, 1120, 0),
        ],
        edges=[
            DagEdgeSpec("sa", "image", "diff", "image_a"),
            DagEdgeSpec("sb", "image", "diff", "image_b"),
            DagEdgeSpec("diff", "image", "scaled", "image"),
            DagEdgeSpec("scaled", "image", "thr", "image"),
            DagEdgeSpec("thr", "mask", "m2l", "mask"),
            DagEdgeSpec("m2l", "labels", "meas", "labels"),
            DagEdgeSpec("sa", "image", "meas", "ch_1"),
            DagEdgeSpec("m2l", "labels", "outl", "labels"),
            DagEdgeSpec("sa", "image", "outl", "intensity"),
            DagEdgeSpec("outl", "outlines", "desc", "outlines"),
            DagEdgeSpec("meas", "cells", "geom", "cells"),
            DagEdgeSpec("outl", "outlines", "geom", "outlines"),
            DagEdgeSpec("geom", "cells", "curv", "cells"),
        ],
        active_node="curv",
    )
    res = execute_dag(wf, {"A": img_a, "B": img_b}, bounds=(0, h, 0, w), catalog=cat)
    assert np.allclose(res.node_outputs["diff"].data[0, 0], 60.0)
    assert np.allclose(res.node_outputs["scaled"].data[0, 0], 130.0)
    lbl_out = res.node_outputs["m2l"].data
    assert lbl_out is not None and int(lbl_out.max()) == 2
    desc_out = res.node_outputs["desc"].data
    assert desc_out is not None and desc_out["n_cells"] == 2
    curv_tbl = res.node_outputs["curv"].data
    assert curv_tbl is not None and curv_tbl.height == 2
    assert "bending_energy" in curv_tbl.columns


