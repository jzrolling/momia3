"""Automated tests for Task 2: Single-Cell Interactive Preview (A-primary / B-assist).

Covers:
- Headless ``LabelBBoxCache``, local edits, ``rasterize_polygon_to_label``, and
  local-bbox differential ``LabelEditHistory`` Undo/Redo
- ``ROIVispyOverlay`` high-contrast tokens and ``update(buffer, mask)`` fill face filtering
- ``ROIManagerWindow.sync_cell_contours()`` crash fix, deferred drag rebuild,
  zoom-adaptive ``_hit()`` tolerance, and B-assist ``Write to Labels`` commit
- ``MainShell`` 3D ``dims.current_step`` slicing, ``world_to_data`` / ``data_to_world``
  Magic Wand ``translate`` handling, persistent overlay without ROI Manager,
  live split draft line, ``event.handled`` anti-pan, multi ``labels/<name>``
  switching, ghost-contour cleanup, and rapid Undo/Redo shortcuts.
"""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import QApplication

from momia3.gui.roi_manager import ROI, ROIManagerWindow, ROIOverlayController, ROISession, ROISet
from momia3.gui.roi_overlay import DRAFT_COLOR, HOVER_COLOR, ROIVispyOverlay
from momia3.gui.shell import MainShell
from momia3.gui.theme import CLASSIC, GRAPHITE, OBSIDIAN, get_theme_tokens
from momia3.ops.label_edit import (
    LabelBBoxCache,
    LabelEditHistory,
    LabelPatch,
    delete_label,
    label_bbox,
    label_contour_points,
    merge_labels,
    pick_label_at,
    rasterize_polygon_to_label,
    split_label_by_line,
)
from momia3.roi_geometry import ROIBuffer, ROIRecord


_APP = None


def _app():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


# ---------------------------------------------------------------------------
# Lightweight fake napari/vispy harness for deterministic offscreen GUI tests
# ---------------------------------------------------------------------------


class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: list = []

    def connect(self, cb) -> None:
        self._cbs.append(cb)

    def emit(self, value=None) -> None:
        ev = SimpleNamespace(value=value)
        for cb in list(self._cbs):
            cb(ev)


class _FakeVisual:
    def __init__(self) -> None:
        self.visible = False
        self.order = 0
        self.data_calls: list[dict] = []
        self.last_data: dict = {}

    def set_data(self, **kwargs) -> None:
        self.last_data = kwargs
        self.data_calls.append(kwargs)

    def set_gl_state(self, **kwargs) -> None:
        pass


class _FakeOverlay:
    """Drop-in headless double for ROIVispyOverlay recording all updates."""

    def __init__(self, tokens=None) -> None:
        pal = getattr(tokens, "palette", None)
        self.roi_color = getattr(pal, "overlay_roi", "#22d3ee")
        self.selection_color = getattr(pal, "overlay_selection", "#ff9f1c")
        self.hover_color = getattr(pal, "overlay_hover", HOVER_COLOR)
        self.draft_color = getattr(pal, "overlay_draft", DRAFT_COLOR)
        self.fill = _FakeVisual()
        self.line = _FakeVisual()
        self.dots = _FakeVisual()
        self.selection = _FakeVisual()
        self.hover = _FakeVisual()
        self.handles = _FakeVisual()
        self.draft = _FakeVisual()
        self.draft_points = _FakeVisual()
        self.update_calls = 0
        self.selection_segments = np.empty((0, 2, 2), dtype=np.float32)
        self.hover_segments = np.empty((0, 2, 2), dtype=np.float32)
        self.draft_segments = np.empty((0, 2, 2), dtype=np.float32)
        self.draft_pts = np.empty((0, 2), dtype=np.float32)
        self.handle_pts = np.empty((0, 2), dtype=np.float32)

    def apply_tokens(self, tokens) -> None:
        pal = getattr(tokens, "palette", None)
        if pal is not None:
            self.selection_color = pal.overlay_selection
            self.hover_color = pal.overlay_hover
            self.draft_color = pal.overlay_draft

    def update(self, buffer: ROIBuffer, mask: np.ndarray | None = None) -> None:
        self.update_calls += 1

    def set_selection(self, segments: np.ndarray) -> None:
        self.selection_segments = np.asarray(segments, dtype=np.float32)
        self.selection.visible = len(self.selection_segments) > 0

    def set_hover(self, segments: np.ndarray) -> None:
        self.hover_segments = np.asarray(segments, dtype=np.float32)
        self.hover.visible = len(self.hover_segments) > 0

    def set_handles(self, points: np.ndarray) -> None:
        self.handle_pts = np.asarray(points, dtype=np.float32)
        self.handles.visible = len(self.handle_pts) > 0

    def set_draft(self, segments: np.ndarray, points: np.ndarray) -> None:
        self.draft_segments = np.asarray(segments, dtype=np.float32)
        self.draft_pts = np.asarray(points, dtype=np.float32)
        self.draft.visible = len(self.draft_segments) > 0
        self.draft_points.visible = len(self.draft_pts) > 0

    def clear_draft(self) -> None:
        self.draft_segments = np.empty((0, 2, 2), dtype=np.float32)
        self.draft_pts = np.empty((0, 2), dtype=np.float32)
        self.draft.visible = False
        self.draft_points.visible = False


class Labels:
    """Mock napari Labels layer with exact ``world_to_data`` / ``data_to_world`` and ``refresh()``."""

    def __init__(
        self,
        data: np.ndarray,
        name: str = "Labels",
        translate: tuple[float, ...] | None = None,
        scale: tuple[float, ...] | None = None,
        visible: bool = True,
    ) -> None:
        self.data = data
        self.name = name
        self.ndim = data.ndim
        self.translate = np.asarray(translate if translate is not None else (0.0,) * self.ndim, dtype=np.float64)
        self.scale = np.asarray(scale if scale is not None else (1.0,) * self.ndim, dtype=np.float64)
        self.visible = visible
        self.refresh_count = 0

    def world_to_data(self, coords):
        arr = np.asarray(coords, dtype=np.float64)
        return (arr - self.translate) / self.scale

    def data_to_world(self, coords):
        arr = np.asarray(coords, dtype=np.float64)
        return arr * self.scale + self.translate

    def refresh(self) -> None:
        self.refresh_count += 1


class _FakeLayerSelection:
    def __init__(self) -> None:
        self._active = None
        self.events = SimpleNamespace(active=_FakeSignal())

    @property
    def active(self):
        return self._active

    @active.setter
    def active(self, layer) -> None:
        self._active = layer
        self.events.active.emit(layer)


class _FakeLayerList(list):
    def __init__(self, items=()) -> None:
        super().__init__(items)
        self.selection = _FakeLayerSelection()
        self.events = SimpleNamespace(removed=_FakeSignal())

    def __contains__(self, item) -> bool:
        if isinstance(item, str):
            return any(getattr(lyr, "name", None) == item for lyr in self)
        return super().__contains__(item)

    def __getitem__(self, key):
        if isinstance(key, str):
            for lyr in self:
                if getattr(lyr, "name", None) == key:
                    return lyr
            raise KeyError(key)
        return super().__getitem__(key)

    def remove(self, item) -> None:
        target = self[item] if isinstance(item, str) else item
        super().remove(target)
        if self.selection.active is target:
            self.selection.active = None
        self.events.removed.emit(target)


class _FakeDims:
    def __init__(self, step=(0, 0, 0)) -> None:
        self._step = tuple(step)
        self.events = SimpleNamespace(current_step=_FakeSignal())

    @property
    def current_step(self):
        return self._step

    @current_step.setter
    def current_step(self, val) -> None:
        self._step = tuple(val)
        self.events.current_step.emit(self._step)


class _FakeViewer:
    def __init__(self, layers=(), step=(0, 0, 0), zoom: float = 1.0) -> None:
        self.layers = _FakeLayerList(layers)
        self.dims = _FakeDims(step)
        self.camera = SimpleNamespace(zoom=zoom)
        self.mouse_move_callbacks: list = []
        self.mouse_drag_callbacks: list = []
        self.window = SimpleNamespace(_qt_viewer=SimpleNamespace(canvas=SimpleNamespace(view=None)))

    def add_labels(self, data: np.ndarray, name: str = "Labels", opacity: float = 0.45):
        lyr = Labels(data, name=name)
        self.layers.append(lyr)
        return lyr


class _FakeMouseEvent:
    def __init__(self, position, button: int = 1, ev_type: str = "mouse_press", modifiers=()) -> None:
        self.position = tuple(position)
        self.button = button
        self.type = ev_type
        self.modifiers = tuple(modifiers)
        self.handled = False


# ---------------------------------------------------------------------------
# 1. Headless LabelBBoxCache, local edits, rasterize writeback, and Undo/Redo
# ---------------------------------------------------------------------------


def _assert_cache_matches_labels(labels: np.ndarray, cache: LabelBBoxCache) -> None:
    present = {int(v) for v in np.unique(labels) if int(v) > 0}
    assert set(cache.cell_ids()) == present
    for cid in present:
        assert cache.bbox(cid, pad=0) == label_bbox(labels, cid, pad=0, cache=None)


def test_label_bbox_cache_edits_and_exact_incremental_consistency():
    labels = np.zeros((100, 120), dtype=np.int32)
    labels[10:25, 10:40] = 1  # horizontal rod
    labels[10:25, 45:75] = 2  # neighbor rod
    labels[60:80, 30:55] = 3  # third cell

    cache = LabelBBoxCache(labels)
    _assert_cache_matches_labels(labels, cache)
    assert cache.max_id == 3

    # Contour extraction parity
    c_cached = label_contour_points(labels, 1, cache=cache)
    c_uncached = label_contour_points(labels, 1, cache=None)
    assert c_cached is not None and c_uncached is not None
    assert np.allclose(c_cached, c_uncached)

    # Split cell 1 vertically at x=25 -> new ID = 4 (no labels.max() scan)
    new_id = split_label_by_line(labels, 1, (8.0, 25.0), (28.0, 25.0), cache=cache)
    assert new_id == 4
    _assert_cache_matches_labels(labels, cache)

    # Merge 1 and 4 back into 1 -> cache removes 4 and unions bboxes
    target = merge_labels(labels, [1, 4], cache=cache)
    assert target == 1
    assert 4 not in cache
    _assert_cache_matches_labels(labels, cache)

    # Delete cell 2 -> cache removes 2
    assert delete_label(labels, 2, cache=cache) is True
    assert 2 not in cache
    _assert_cache_matches_labels(labels, cache)

    # Rasterize B-assist polygon writeback (preserve neighbor cell 3 when allow_overwrite=False)
    poly_xy = np.array([[28.0, 58.0], [70.0, 58.0], [70.0, 82.0], [28.0, 82.0]], dtype=np.float32)
    before_cell3_px = int((labels == 3).sum())
    changed = rasterize_polygon_to_label(
        labels, 1, poly_xy, coords_order="xy", cache=cache, allow_overwrite=False
    )
    assert changed is not None
    # Neighbor cell 3 is preserved untouched
    assert int((labels == 3).sum()) == before_cell3_px
    # Cell 1 moved to the new polygon outside cell 3
    assert int((labels == 1).sum()) > 0
    _assert_cache_matches_labels(labels, cache)

    # Rasterize with allow_overwrite=True trims overlapping neighbor and keeps cache exact
    changed_ov = rasterize_polygon_to_label(
        labels, 1, poly_xy, coords_order="xy", cache=cache, allow_overwrite=True
    )
    assert changed_ov is not None
    assert int((labels == 3).sum()) < before_cell3_px
    _assert_cache_matches_labels(labels, cache)


def test_label_edit_history_rapid_undo_redo_exact_roundtrip():
    labels = np.zeros((120, 140), dtype=np.int32)
    for i in range(6):
        y0 = 10 + (i // 3) * 50
        x0 = 10 + (i % 3) * 40
        labels[y0 : y0 + 20, x0 : x0 + 28] = i + 1

    orig = labels.copy()
    cache = LabelBBoxCache(labels)
    hist = LabelEditHistory(max_entries=50)

    # Step 1: Split cell 1
    bb1 = cache.bbox(1, pad=2)
    assert bb1 is not None
    b1 = labels[bb1[0] : bb1[1], bb1[2] : bb1[3]].copy()
    nid = split_label_by_line(labels, 1, (8.0, 24.0), (32.0, 24.0), cache=cache)
    assert nid is not None
    hist.record(LabelPatch(bb1, b1, labels[bb1[0] : bb1[1], bb1[2] : bb1[3]].copy(), "split", (1,), (1, nid), (1, nid)))
    snap1 = labels.copy()

    # Step 2: Merge cell 2 and 3
    bb2 = (10, 30, 50, 118)
    b2 = labels[bb2[0] : bb2[1], bb2[2] : bb2[3]].copy()
    assert merge_labels(labels, [2, 3], cache=cache) == 2
    hist.record(LabelPatch(bb2, b2, labels[bb2[0] : bb2[1], bb2[2] : bb2[3]].copy(), "merge", (2, 3), (2,), (2, 3)))
    snap2 = labels.copy()

    # Step 3: Delete cell 5
    bb3 = cache.bbox(5, pad=0)
    assert bb3 is not None
    b3 = labels[bb3[0] : bb3[1], bb3[2] : bb3[3]].copy()
    assert delete_label(labels, 5, cache=cache)
    hist.record(LabelPatch(bb3, b3, labels[bb3[0] : bb3[1], bb3[2] : bb3[3]].copy(), "delete", (5,), (), (5,)))
    snap3 = labels.copy()

    # Step 4: Rasterize cell 6 to shifted box
    bb4 = (55, 95, 85, 130)
    b4 = labels[bb4[0] : bb4[1], bb4[2] : bb4[3]].copy()
    poly_yx = np.array([[62, 92], [62, 122], [84, 122], [84, 92]], dtype=np.float32)
    assert rasterize_polygon_to_label(labels, 6, poly_yx, cache=cache) is not None
    hist.record(LabelPatch(bb4, b4, labels[bb4[0] : bb4[1], bb4[2] : bb4[3]].copy(), "rasterize", (6,), (6,), (6,)))
    snap4 = labels.copy()

    # Rapid 4x Undo back to pixel-exact original
    for expected in (snap3, snap2, snap1, orig):
        assert hist.undo(labels, cache=cache) is not None
        assert np.array_equal(labels, expected)
        _assert_cache_matches_labels(labels, cache)
    assert hist.undo(labels, cache=cache) is None

    # Rapid 4x Redo forward to final state
    for expected in (snap1, snap2, snap3, snap4):
        assert hist.redo(labels, cache=cache) is not None
        assert np.array_equal(labels, expected)
        _assert_cache_matches_labels(labels, cache)
    assert hist.redo(labels, cache=cache) is None


def test_label_edit_headless_core_invariant_subprocess():
    code = (
        "import sys; import momia3.ops.label_edit; "
        "banned = ('qtpy', 'PyQt', 'PySide', 'napari', 'vispy', 'matplotlib'); "
        "bad = [m for m in sys.modules if any(k in m for k in banned)]; "
        "assert not bad, f'Forbidden GUI/plotting imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Direct AST check ensures label_edit.py itself never imports GUI, plotting, or torch
    import ast
    from pathlib import Path
    import momia3.ops.label_edit as label_edit_mod

    forbidden_roots = {"qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6", "napari", "vispy", "torch", "matplotlib"}
    tree = ast.parse(Path(label_edit_mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots


# ---------------------------------------------------------------------------
# 2. ROIVispyOverlay fill-face mask filtering & high-contrast theme tokens
# ---------------------------------------------------------------------------


def test_roi_overlay_update_filters_fill_faces_by_mask_and_high_contrast_tokens():
    # Verify theme tokens use high-contrast non-white hover & draft colors
    for pal in (OBSIDIAN, GRAPHITE, CLASSIC):
        assert pal.overlay_hover.lower() != "#ffffff"
        assert pal.overlay_draft.lower() != "#ffffff"
        assert pal.overlay_selection.lower() != "#ffffff"

    # Build a ROIBuffer with 2 boxes (closed 5-vertex fan -> 5 triangles per box = 10 total)
    recs = [
        ROIRecord("r0", "rectangle", np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)),
        ROIRecord("r1", "rectangle", np.array([[30, 30], [40, 30], [40, 40], [30, 40]], dtype=np.float32)),
    ]
    buf = ROIBuffer().build(recs)
    r1_faces = buf.fill_faces[buf.fill_face_owners == 1]
    assert len(buf.fill_faces) > len(r1_faces) > 0

    # Construct ROIVispyOverlay bypassing Vispy GL by binding fake visuals directly
    ov = object.__new__(ROIVispyOverlay)
    ov.roi_color = OBSIDIAN.overlay_roi
    ov.dot_color = OBSIDIAN.overlay_selection
    ov.selection_color = OBSIDIAN.overlay_selection
    ov.hover_color = OBSIDIAN.overlay_hover
    ov.draft_color = OBSIDIAN.overlay_draft
    ov.handle_edge_color = OBSIDIAN.overlay_handle_edge
    ov.fill = _FakeVisual()
    ov.line = _FakeVisual()
    ov.dots = _FakeVisual()
    ov.selection = _FakeVisual()
    ov.hover = _FakeVisual()
    ov.handles = _FakeVisual()
    ov.draft = _FakeVisual()
    ov.draft_points = _FakeVisual()

    # Mask keeping only ROI 1 -> fill receives ONLY ROI 1's faces (exact match!)
    ov.update(buf, mask=np.array([False, True]))
    assert ov.fill.visible is True
    assert np.array_equal(ov.fill.last_data["faces"], r1_faces)
    assert len(ov.fill.last_data["face_colors"]) == len(r1_faces)

    # Mask hiding all ROIs -> fill becomes invisible
    ov.update(buf, mask=np.array([False, False]))
    assert ov.fill.visible is False

    # apply_tokens updates hover/draft/selection colors cleanly
    ov.apply_tokens(get_theme_tokens("graphite"))
    assert ov.hover_color == GRAPHITE.overlay_hover
    assert ov.draft_color == GRAPHITE.overlay_draft


# ---------------------------------------------------------------------------
# 3. ROIManagerWindow crash fix, deferred drag rebuild, & zoom-adaptive _hit
# ---------------------------------------------------------------------------


def _attach_fake_roi_controller(window: ROIManagerWindow, viewer: _FakeViewer) -> tuple[ROIOverlayController, _FakeOverlay]:
    ctrl = object.__new__(ROIOverlayController)
    ctrl.viewer = viewer
    ctrl.session = window.session
    ctrl.manager = window
    fake_ov = _FakeOverlay(tokens=window.tokens)
    ctrl.overlay = fake_ov
    ctrl.buffer = ROIBuffer()
    ctrl.id_to_index = {}
    ctrl.selected = set()
    ctrl.hover_id = None
    ctrl._drag = None
    ctrl._add_mode = None
    ctrl._add_points = []
    ctrl._add_last_click = 0.0
    ctrl._add_last_xy = None
    ctrl._add_continuous_active = False
    ctrl._on_move_cb = ctrl._on_mouse_move
    ctrl._on_drag_cb = ctrl._on_mouse_drag
    viewer.mouse_move_callbacks.append(ctrl._on_move_cb)
    viewer.mouse_drag_callbacks.append(ctrl._on_drag_cb)
    ctrl.refresh()
    window.controller = ctrl
    return ctrl, fake_ov


def test_roi_manager_sync_cell_contours_no_crash_deferred_drag_and_adaptive_hit():
    _app()
    session = ROISession(
        ROISet(
            {
                "manual-1": ROI(
                    "manual-1",
                    "manual-1",
                    "box",
                    {"x": 100.0, "y": 100.0, "w": 20.0, "h": 20.0},
                    state="manual",
                )
            }
        )
    )
    viewer = _FakeViewer(zoom=0.25)  # zoomed out 4x -> _tolerance() == 32.0
    win = ROIManagerWindow(session, tokens=get_theme_tokens("obsidian"))
    try:
        ctrl, fake_ov = _attach_fake_roi_controller(win, viewer)

        # 1. Previously crashed with AttributeError: refresh_table / sync_overlay
        poly_yx = np.array([[20.0, 20.0], [20.0, 50.0], [40.0, 50.0], [40.0, 20.0]], dtype=np.float32)
        added = win.sync_cell_contours({7: poly_yx}, label="selected_cell")
        assert added == ["cell:7"]
        assert "cell:7" in session.current.rois
        assert "manual-1" in session.current.rois
        assert win.table.rowCount() == 2
        assert "cell:7" in ctrl.selected

        # 2. Zoom-adaptive _hit(): 10 px outside box edge hits when zoom=0.25 (old tol=1.5 failed!)
        assert ctrl._tolerance() >= 10.0
        assert ctrl._hit(100.0 - 10.0, 110.0) == "manual-1"

        # 3. Deferred drag rebuild: 25 calls to _drag_to() trigger ZERO ROIBuffer.build() calls!
        build_count = 0
        orig_build = ctrl.buffer.build

        def _counted_build(records):
            nonlocal build_count
            build_count += 1
            return orig_build(records)

        ctrl.buffer.build = _counted_build  # type: ignore[method-assign]
        edited_events: list[tuple[int, np.ndarray]] = []
        win.cell_roi_edited.connect(lambda cid, pts: edited_events.append((cid, pts)))

        ctrl.select_ids({"cell:7"})
        roi_before = session.current.rois["cell:7"].clone()
        ctrl._drag = {"mode": "handle", "roi": roi_before, "handle": 0, "moved": False}
        for step in range(1, 26):
            ctrl._drag_to(20.0 - step * 0.5, 20.0 - step * 0.5)
        assert build_count == 0, "ROIBuffer must NOT rebuild on intermediate mouse-move drag frames"
        assert fake_ov.draft.visible is True

        # Releasing commits ONCE and emits cell_roi_edited
        ctrl._finish_drag()
        assert build_count == 1
        assert fake_ov.draft.visible is False
        assert len(edited_events) == 1 and edited_events[0][0] == 7

        # 4. Committing emits cell_rois_committed for B-assist Labels writeback
        committed: list[dict] = []
        win.cell_rois_committed.connect(committed.append)
        win._update()
        assert len(committed) == 1 and 7 in committed[0]

        # 5. Clearing contours removes cell:7 cleanly without touching manual-1
        win.sync_cell_contours({})
        assert "cell:7" not in session.current.rois
        assert "manual-1" in session.current.rois
        assert "cell:7" not in ctrl.selected
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 4. MainShell 3D dims, world_to_data translate, overlay, Undo/Redo, & ghosts
# ---------------------------------------------------------------------------


def _attach_fake_hyperview(shell: MainShell, viewer: _FakeViewer) -> _FakeOverlay:
    shell._viewer_panel._hyperview = SimpleNamespace(viewer=viewer, layers=viewer.layers)
    fake_ov = _FakeOverlay(tokens=shell.tokens)
    shell._cell_overlay = fake_ov
    viewer.mouse_drag_callbacks.append(shell._on_canvas_mouse_drag)
    viewer.mouse_move_callbacks.append(shell._on_canvas_mouse_move)
    viewer.dims.events.current_step.connect(shell._on_dims_step_changed)
    viewer.layers.selection.events.active.connect(shell._on_active_layer_changed)
    viewer.layers.events.removed.connect(shell._on_layer_removed)
    shell._cell_mouse_hooked = True
    shell._viewer_events_hooked = True
    return fake_ov


def test_shell_3d_dims_translate_overlay_handled_undo_redo_and_ghost_cleanup():
    _app()
    shell = MainShell()
    try:
        # 3D stack (T=3, H=80, W=100) with Magic Wand-like translate=(0, 50, 100)
        vol = np.zeros((3, 80, 100), dtype=np.int32)
        vol[0, 10:30, 10:35] = 1
        vol[2, 20:40, 20:60] = 5  # cell on frame t=2
        vol[2, 50:70, 20:50] = 6  # second cell on frame t=2

        lyr_a = Labels(vol, name="wand:0 labels", translate=(0.0, 50.0, 100.0))
        lyr_b = Labels(np.zeros((80, 100), dtype=np.int32), name="Labels (Alt)")
        lyr_b.data[10:25, 10:25] = 9

        viewer = _FakeViewer(layers=[lyr_a, lyr_b], step=(2, 0, 0))
        viewer.layers.selection.active = lyr_a
        fake_ov = _attach_fake_hyperview(shell, viewer)
        shell.set_cell_edit_mode(True)

        # 1. Active layer follows viewer.layers.selection.active & 3D step=2 + world_to_data translate!
        assert shell._active_labels_layer() is lyr_a
        # World (y=80, x=140) -> data (y=30, x=40) on frame t=2 -> hits cell #5!
        cid = shell.hover_cell_at(80.0, 140.0)
        assert cid == 5
        assert fake_ov.hover.visible is True
        # Contour vertices in world coordinates must include translate offset (+100 in x, +50 in y)
        assert float(fake_ov.hover_segments[..., 0].min()) >= 118.0
        assert float(fake_ov.hover_segments[..., 1].min()) >= 68.0

        # 2. Clicking cell #5 via mouse drag selects it, shows persistent selection WITHOUT ROI Manager,
        #    and sets event.handled = True to block canvas panning!
        press_ev = _FakeMouseEvent(position=(2.0, 80.0, 140.0), button=1, ev_type="mouse_press")
        gen = shell._on_canvas_mouse_drag(viewer, press_ev)
        next(gen)
        assert press_ev.handled is True
        assert shell._selected_cell_ids == [5]
        assert fake_ov.selection.visible is True
        assert shell._roi_window is None
        press_ev.type = "mouse_release"
        with pytest.raises(StopIteration):
            next(gen)

        # 3. Split draw mode renders live draft cut line, sets event.handled = True, splits cell #5 on t=2
        shell.start_cell_split_mode()
        sp_ev = _FakeMouseEvent(position=(2.0, 65.0, 140.0), button=1, ev_type="mouse_press")
        gen_s = shell._on_canvas_mouse_drag(viewer, sp_ev)
        next(gen_s)
        assert sp_ev.handled is True
        assert fake_ov.draft.visible is True
        sp_ev.type = "mouse_move"
        sp_ev.position = (2.0, 95.0, 140.0)
        next(gen_s)
        assert sp_ev.handled is True
        assert len(fake_ov.draft_segments) == 1
        sp_ev.type = "mouse_release"
        with pytest.raises(StopIteration):
            next(gen_s)
        assert fake_ov.draft.visible is False
        assert len(shell._selected_cell_ids) == 2
        new_id = shell._selected_cell_ids[1]
        assert new_id > 6
        assert int((vol[2] == new_id).sum()) > 0
        # Frame t=0 was never touched!
        assert int((vol[0] == 1).sum()) == 20 * 25
        # Layer refresh() was used rather than full data replacement
        assert lyr_a.refresh_count >= 1

        # 4. Ctrl+Z Undo & Ctrl+Y Redo via keyPressEvent
        before_undo_vol2 = vol[2].copy()
        ev_undo = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Z, Qt.ControlModifier)
        shell.keyPressEvent(ev_undo)
        assert ev_undo.isAccepted()
        assert int((vol[2] == new_id).sum()) == 0
        assert shell._selected_cell_ids == [5]

        ev_redo = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Y, Qt.ControlModifier)
        shell.keyPressEvent(ev_redo)
        assert ev_redo.isAccepted()
        assert np.array_equal(vol[2], before_undo_vol2)

        # 5. B-assist polygon writeback in world coords rasterizes into translated t=2 slice + is undoable!
        shell.undo_cell_edit()  # back to intact cell #5
        shifted_world_xy = np.array(
            [[125.0, 72.0], [155.0, 72.0], [155.0, 88.0], [125.0, 88.0]], dtype=np.float32
        )
        n_upd = shell.apply_cell_rois_to_labels({5: shifted_world_xy})
        assert n_upd == 1
        assert int(vol[2, 25, 35]) == 5
        assert int(vol[2, 20, 20]) == 0  # old corner outside new polygon cleared
        assert shell.undo_cell_edit() is True
        assert int(vol[2, 20, 20]) == 5  # restored!

        # 6. Background drag does NOT consume event.handled (allows normal canvas pan)
        bg_ev = _FakeMouseEvent(position=(2.0, 52.0, 102.0), button=1, ev_type="mouse_press")
        gen_bg = shell._on_canvas_mouse_drag(viewer, bg_ev)
        next(gen_bg)
        assert bg_ev.handled is False
        bg_ev.type = "mouse_move"
        bg_ev.position = (2.0, 62.0, 112.0)
        next(gen_bg)
        assert bg_ev.handled is False
        bg_ev.type = "mouse_release"
        with pytest.raises(StopIteration):
            next(gen_bg)
        # Dragging on background kept selection intact (did not accidentally deselect)
        assert shell._selected_cell_ids == [5]

        # 7. Switching time frame (dims.current_step) clears selection/hover/B-assist contours (ZERO ghosts!)
        viewer.dims.current_step = (0, 0, 0)
        assert shell._selected_cell_ids == []
        assert shell._hover_cell_id == 0
        assert fake_ov.selection.visible is False
        assert fake_ov.hover.visible is False
        assert not [rid for rid in shell._ensure_roi_session().current.rois if rid.startswith("cell:")]

        # 8. Switching active Labels layer clears previous selection & picks from new active layer!
        shell.pick_cell_at(70.0, 120.0)  # hits cell #1 on t=0 of lyr_a
        assert shell._selected_cell_ids == [1]
        viewer.layers.selection.active = lyr_b
        assert shell._selected_cell_ids == []
        assert fake_ov.selection.visible is False
        assert shell.pick_cell_at(15.0, 15.0) == 9
    finally:
        shell.close()


def test_shell_multi_project_labels_layer_selector_clears_ghosts():
    _app()
    shell = MainShell()
    try:
        lbl_default = np.zeros((1, 40, 40), dtype=np.int32)
        lbl_default[0, 5:15, 5:15] = 1
        lbl_manual = np.zeros((1, 40, 40), dtype=np.int32)
        lbl_manual[0, 20:35, 20:35] = 2

        class _FakeProject:
            def has_labels(self, fov_id: int) -> bool:
                return True

            def list_labels_layers(self, fov_id: int) -> list[str]:
                return ["default", "manual_fix"]

            def resolve_labels_layer(self, fov_id: int, preferred: str | None = None) -> str:
                return preferred if preferred in ("default", "manual_fix") else "manual_fix"

            def get_labels(self, fov_id: int, layer: str | None = None) -> np.ndarray:
                return lbl_default.copy() if layer == "default" else lbl_manual.copy()

        viewer = _FakeViewer()
        fake_ov = _attach_fake_hyperview(shell, viewer)
        proj = _FakeProject()
        shell._dataset_panel.project.active_project = proj
        shell._dataset_panel.project.active_fov_id = 0

        shell._overlay_project_labels(proj, 0)
        combo = shell._viewer_panel._labels_layer_combo
        assert combo.count() == 2
        assert combo.currentData() == "manual_fix"

        # Select cell #2 in manual_fix
        assert shell.pick_cell_at(25.0, 25.0) == 2
        assert shell._selected_cell_ids == [2]
        assert fake_ov.selection.visible is True

        # Switch to labels/default -> selection & overlay clear cleanly, cell #1 is now active!
        combo.setCurrentIndex(combo.findData("default"))
        assert shell._active_project_labels_name == "default"
        assert shell._selected_cell_ids == []
        assert fake_ov.selection.visible is False
        assert shell.pick_cell_at(10.0, 10.0) == 1
    finally:
        shell.close()


# ---------------------------------------------------------------------------
# 5. Real-Napari regressions (Bugs #1, #2, #3 reproduced on desktop Windows)
# ---------------------------------------------------------------------------


def test_real_napari_labels_contours_left_click_and_roi_manager_non_empty():
    """Regression for Bugs #1 & #3: real napari.layers.Labels.data_to_world only accepts
    a single 1D point; vectorized _data_to_world must preserve all N contour vertices so
    left-click highlight, hover highlight, ROI Manager table, and B-assist writeback work.
    """
    from napari.layers import Labels as NapariLabels

    _app()
    shell = MainShell()
    try:
        arr = np.zeros((160, 200), dtype=np.int32)
        arr[30:55, 40:90] = 3
        arr[90:120, 100:150] = 7

        # Real napari Labels layer with non-zero Magic Wand translate
        real_layer = NapariLabels(arr, name="wand result: 3 declump", translate=(10.0, 20.0))
        viewer = _FakeViewer(layers=[real_layer], step=(0, 0, 0, 0))
        fake_ov = _attach_fake_hyperview(shell, viewer)
        shell.set_cell_edit_mode(True)

        # 1. Left-click at world (y=40+10=50, x=60+20=80) -> hits real cell #3
        press_ev = _FakeMouseEvent(position=(0.0, 0.0, 50.0, 80.0), button=1, ev_type="mouse_press")
        gen = shell._on_canvas_mouse_drag(viewer, press_ev)
        next(gen)
        assert press_ev.handled is True
        assert shell._selected_cell_ids == [3]
        assert fake_ov.selection.visible is True
        # Full contour MUST have many segments (> 20), NOT truncated to 2 vertices!
        assert len(fake_ov.selection_segments) > 20
        # World X coordinates must reflect translate_x=+20 (40+20=60 .. 90+20=110)
        assert float(fake_ov.selection_segments[..., 0].min()) == pytest.approx(59.5, abs=1.5)
        assert float(fake_ov.selection_segments[..., 0].max()) == pytest.approx(110.5, abs=1.5)
        press_ev.type = "mouse_release"
        with pytest.raises(StopIteration):
            next(gen)

        # 2. ROISession must contain cell:3 with full polygon (>= 20 vertices), NOT 0 ROIs!
        session = shell._ensure_roi_session()
        assert "cell:3" in session.current.rois
        pts_3 = np.asarray(session.current.rois["cell:3"].geometry["points"])
        assert len(pts_3) > 20

        # 3. Right-click on cell #7 -> context menu selects cell #7 & ROI Manager shows 1 non-empty ROI
        menu = shell.show_cell_context_menu(y=115.0, x=145.0)  # world -> data (105, 125) -> cell #7
        assert shell._selected_cell_ids == [7]
        assert "cell:7" in session.current.rois
        assert any("Refine Contour in ROI Manager" in a.text() and a.isEnabled() for a in menu.actions())

        # Open ROI Manager window (with fake controller) -> table has Cell #7 & Write to Labels enabled!
        win = ROIManagerWindow(session, shell.tokens, parent=shell)
        try:
            ctrl, _ = _attach_fake_roi_controller(win, viewer)
            shell._roi_window = win
            shell._sync_selected_cells_to_roi(arr, layer=real_layer, slice_idx=())
            assert win.table.rowCount() == 1
            assert "Cell #7" in win.table.item(0, 1).text()
            assert win.apply_labels_button.isEnabled() is True
            assert "cell:7" in ctrl.selected

            # 4. B-assist writeback on real napari Labels preserves all polygon vertices & updates mask!
            shifted_world_xy = np.array(
                [[125.0, 105.0], [160.0, 105.0], [160.0, 125.0], [125.0, 125.0]],
                dtype=np.float32,
            )
            n_upd = shell.apply_cell_rois_to_labels({7: shifted_world_xy})
            assert n_upd == 1
            # Data pixel (110, 120) corresponds to world (120, 140), inside shifted_world_xy
            assert int(arr[110, 120]) == 7
            # Old corner data (90, 100) -> world (100, 120), outside shifted_world_xy -> cleared to 0
            assert int(arr[90, 100]) == 0
        finally:
            win.close()
            shell._roi_window = None
    finally:
        shell.close()


def test_canvas_event_filter_shortcuts_and_hover_to_split_S_key():
    """Regression for Bug #2: canvas eventFilter intercepts S / M / Del / Ctrl+Z / Ctrl+Y / Esc
    before QtViewer.keyPressEvent swallows them, AND pressing S while hovering (without prior
    left-click) auto-selects the hovered cell and arms split mode.
    """
    from qtpy.QtCore import QEvent
    from qtpy.QtWidgets import QLineEdit, QWidget

    _app()
    shell = MainShell()
    try:
        arr = np.zeros((100, 120), dtype=np.int32)
        arr[20:45, 20:70] = 4
        lyr = Labels(arr, name="Labels")
        viewer = _FakeViewer(layers=[lyr], step=(0, 0))
        canvas_widget = QWidget(shell)
        viewer.window = SimpleNamespace(
            _qt_viewer=SimpleNamespace(canvas=SimpleNamespace(view=None, native=canvas_widget)),
            _qt_window=None,
        )
        _attach_fake_hyperview(shell, viewer)
        shell._hook_viewer_shortcuts(viewer)
        shell.set_cell_edit_mode(True)

        # Hover cell #4 WITHOUT left-clicking it first
        assert shell._selected_cell_ids == []
        assert shell.hover_cell_at(30.0, 45.0) == 4

        # Send S KeyPress to canvas_widget (as happens on real Windows PyQt after clicking canvas)
        ev_s = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_S, Qt.NoModifier)
        consumed = shell.eventFilter(canvas_widget, ev_s)
        assert consumed is True
        assert ev_s.isAccepted()
        assert shell._selected_cell_ids == [4]
        assert shell._split_draw_mode is True

        # Esc cancels split mode first without losing selection; second Esc clears selection
        ev_esc1 = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        assert shell.eventFilter(canvas_widget, ev_esc1) is True
        assert shell._split_draw_mode is False
        assert shell._selected_cell_ids == [4]

        # ShortcutOverride claims Ctrl+Z so Labels paintbrush undo doesn't shadow LabelEditHistory
        ev_ovr = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Z, Qt.ControlModifier)
        assert shell.eventFilter(canvas_widget, ev_ovr) is True
        assert ev_ovr.isAccepted()

        # Delete via canvas eventFilter, then Ctrl+Z undo & Ctrl+Y redo via canvas eventFilter
        ev_del = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Delete, Qt.NoModifier)
        assert shell.eventFilter(canvas_widget, ev_del) is True
        assert int((arr == 4).sum()) == 0

        ev_undo = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Z, Qt.ControlModifier)
        assert shell.eventFilter(canvas_widget, ev_undo) is True
        assert int((arr == 4).sum()) > 0

        ev_redo = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Y, Qt.ControlModifier)
        assert shell.eventFilter(canvas_widget, ev_redo) is True
        assert int((arr == 4).sum()) == 0

        # Must NOT steal key presses when a text input (e.g. Copilot / search box) has focus
        edit = QLineEdit(shell)
        edit.show()
        edit.setFocus()
        QApplication.processEvents()
        if QApplication.focusWidget() is edit:
            ev_s_txt = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_S, Qt.NoModifier)
            assert shell.eventFilter(canvas_widget, ev_s_txt) is False
    finally:
        shell.close()


def test_roi_vispy_overlay_disables_depth_test_on_all_visuals():
    """All VisPy visuals in ROIVispyOverlay must disable depth_test so napari layers never hide them."""
    # Test with real VisPy visuals on a headless ViewBox scene node (no GL draw required)
    class _StubView:
        def __init__(self):
            from vispy.scene import Node

            self.scene = Node()
            self.update_count = 0
            self.canvas = SimpleNamespace(update=self._on_update)

        def _on_update(self):
            self.update_count += 1

    view = _StubView()
    ov = ROIVispyOverlay(view, tokens=get_theme_tokens("obsidian"))
    for vis in (ov.fill, ov.line, ov.dots, ov.selection, ov.hover, ov.handles, ov.draft, ov.draft_points):
        subvisuals = getattr(vis, "_subvisuals", [vis])
        for sv in subvisuals:
            state = getattr(sv, "_gl_state", None) or getattr(getattr(sv, "_vshare", None), "gl_state", {})
            assert state.get("depth_test") is False, f"{vis} did not disable depth_test"

    segs = np.array([[[10.0, 10.0], [20.0, 10.0]], [[20.0, 10.0], [20.0, 20.0]]], dtype=np.float32)
    ov.set_selection(segs)
    assert ov.selection.visible is True
    assert view.update_count >= 1
