"""Spatial Stage Map & Multi-FOV Contact Sheet Navigator for momia3.

Displays all scenes / FOVs in multi-position or stage-coordinate datasets as
lightweight lazily-decoded thumbnails. Supports both:

- **Spatial stage layout** when OME/bioio/Zarr stage coordinates ``(x_um, y_um)``
  are present, showing the macroscopic acquisition geometry without full stitching.
- **Contact-sheet grid layout** when stage coordinates are absent or toggled.

Clicking any tile switches the active FOV in-place on the Napari canvas while
preserving LUTs, blending modes, and contrast adjustments.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from qtpy.QtCore import QEvent, QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal
from qtpy.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen
from qtpy.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..io import SceneMeta, scene_thumbnail
from .theme import Tokens, build_stylesheet

__all__ = [
    "StageMapWidget",
    "StageTileItem",
    "has_spatial_coordinates",
]

TILE_W = 104.0
TILE_H = 88.0


def has_spatial_coordinates(metas: tuple[SceneMeta, ...] | list[SceneMeta]) -> bool:
    """Return True when at least two scenes carry distinct ``(x_um, y_um)`` positions."""
    pts = [(m.x_um, m.y_um) for m in metas if m.x_um is not None and m.y_um is not None]
    if len(pts) < 2:
        return False
    xs = [p[0] for p in pts if p[0] is not None]
    ys = [p[1] for p in pts if p[1] is not None]
    return (max(xs) - min(xs) > 1e-3) or (max(ys) - min(ys) > 1e-3)


def _gray_to_qimage(arr: np.ndarray) -> QImage:
    work = np.asarray(arr, dtype=np.uint8)
    if work.ndim != 2 or work.size == 0:
        return QImage()
    h, w = work.shape
    rgb = np.repeat(work[..., np.newaxis], 3, axis=2)
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
    return qimg.copy()


class _ThumbSignals(QObject):
    finished = Signal(int, int, object, str)


class _ThumbnailWorker(QRunnable):
    """Background worker fetching a coarse strided thumbnail for one FOV."""

    def __init__(
        self,
        gen_id: int,
        path: Path,
        scene_index: int,
        channel: int,
        max_size: int = 88,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.gen_id = int(gen_id)
        self.path = Path(path)
        self.scene_index = int(scene_index)
        self.channel = int(channel)
        self.max_size = int(max_size)
        self.signals = _ThumbSignals()

    def run(self) -> None:
        try:
            arr = scene_thumbnail(
                self.path,
                scene=self.scene_index,
                channel=self.channel,
                max_size=self.max_size,
            )
            qimg = _gray_to_qimage(arr)
            self.signals.finished.emit(self.gen_id, self.scene_index, qimg, "")
        except Exception as exc:
            self.signals.finished.emit(self.gen_id, self.scene_index, None, str(exc))


class StageTileItem(QGraphicsObject):
    """Interactive FOV / stage-position card in the Stage Map canvas."""

    clicked = Signal(int)

    def __init__(self, meta: SceneMeta, width: float = TILE_W, height: float = TILE_H) -> None:
        super().__init__()
        self.meta = meta
        self.tile_w = float(width)
        self.tile_h = float(height)
        self.is_active = False
        self.hovered = False
        self.thumbnail: QImage | None = None
        self.status_badge: str = ""
        self.status_color: str | None = None

        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        tip = f"#{meta.index} · {meta.name}"
        if meta.well:
            tip += f" · Well {meta.well}"
        if meta.x_um is not None and meta.y_um is not None:
            tip += f"\nStage: ({meta.x_um:.1f}, {meta.y_um:.1f}) µm"
        self.setToolTip(tip)

    def boundingRect(self) -> QRectF:
        return QRectF(-2.0, -2.0, self.tile_w + 4.0, self.tile_h + 4.0)

    def set_thumbnail(self, image: QImage | None) -> None:
        self.thumbnail = image
        self.update()

    def set_active(self, active: bool) -> None:
        if self.is_active != bool(active):
            self.is_active = bool(active)
            self.setZValue(3.0 if self.is_active else 1.0)
            self.update()

    def set_status(self, text: str, color: str | None = None) -> None:
        self.status_badge = text
        self.status_color = color
        self.update()

    def hoverEnterEvent(self, event) -> None:
        self.hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self.hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.meta.index)
            event.accept()
            return
        super().mousePressEvent(event)

    def paint(self, painter: QPainter, _option: Any, _widget: Any = None) -> None:
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(0.0, 0.0, self.tile_w, self.tile_h)
        bg = QColor("#1f242d")
        border = QColor(
            self.status_color
            if (self.status_color and not self.is_active)
            else ("#38bdf8" if self.is_active else ("#60a5fa" if self.hovered else "#323846"))
        )
        painter.setBrush(bg)
        painter.setPen(QPen(border, 2.0 if self.is_active else 1.1))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        # Thumbnail viewport
        thumb_rect = QRectF(5.0, 5.0, self.tile_w - 10.0, self.tile_h - 24.0)
        painter.setBrush(QColor("#111318"))
        painter.setPen(QPen(QColor("#282e39"), 0.8))
        painter.drawRoundedRect(thumb_rect, 4.0, 4.0)
        if self.thumbnail is not None and not self.thumbnail.isNull():
            iw = max(1, self.thumbnail.width())
            ih = max(1, self.thumbnail.height())
            scale = min(thumb_rect.width() / iw, thumb_rect.height() / ih)
            dw, dh = iw * scale, ih * scale
            dx = thumb_rect.x() + (thumb_rect.width() - dw) * 0.5
            dy = thumb_rect.y() + (thumb_rect.height() - dh) * 0.5
            painter.drawImage(QRectF(dx, dy, dw, dh), self.thumbnail)
        else:
            painter.setPen(QColor("#6b7280"))
            f_ph = QFont()
            f_ph.setPointSize(8)
            painter.setFont(f_ph)
            painter.drawText(thumb_rect, Qt.AlignCenter, f"FOV {self.meta.index}")

        # Footer label
        footer = QRectF(6.0, self.tile_h - 18.0, self.tile_w - 12.0, 15.0)
        painter.setPen(QColor("#e5e7eb" if self.is_active else "#cbd5e1"))
        f = QFont()
        f.setPointSize(8)
        f.setBold(self.is_active)
        painter.setFont(f)
        label = self.meta.well or self.meta.name
        if len(label) > 13:
            label = label[:12] + "…"
        painter.drawText(footer, Qt.AlignVCenter | Qt.AlignLeft, label)

        if self.status_badge:
            painter.setPen(QColor(self.status_color or "#34d399"))
            painter.drawText(footer, Qt.AlignVCenter | Qt.AlignRight, self.status_badge)


class _StageGraphicsView(QGraphicsView):
    """Smooth pan/zoom graphics view for stage tiles."""

    zoom_changed = Signal(float)

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(QColor("#14171d")))
        self.setFrameShape(QFrame.NoFrame)
        self._panning = False
        self._pan_start = None
        self.spatial_mode = False

    def zoom_by(self, factor: float) -> None:
        if factor <= 0:
            return
        cur = self.transform().m11()
        target = max(0.2, min(2.5, cur * float(factor)))
        applied = target / max(1e-6, cur)
        if abs(applied - 1.0) > 1e-4:
            self.scale(applied, applied)
        self.zoom_changed.emit(float(self.transform().m11()))

    def fit_tiles(self, rect: QRectF) -> None:
        vp = self.viewport().rect()
        if vp.width() < 20 or vp.height() < 20 or rect.isNull():
            return
        bounds = rect.adjusted(-16.0, -14.0, 16.0, 14.0)
        self.scene().setSceneRect(bounds.adjusted(-180.0, -120.0, 180.0, 120.0))
        self.resetTransform()
        self.fitInView(bounds, Qt.KeepAspectRatio)
        scale = self.transform().m11()
        if scale > 1.25 and scale > 0:
            f = 1.25 / scale
            self.scale(f, f)
        self.centerOn(bounds.center())
        self.zoom_changed.emit(float(self.transform().m11()))

    def viewportEvent(self, event) -> bool:
        if event.type() == QEvent.NativeGesture:
            zoom_kind = getattr(Qt, "ZoomNativeGesture", None)
            if zoom_kind is not None and hasattr(event, "gestureType") and event.gestureType() == zoom_kind:
                self.zoom_by(1.0 + float(event.value()))
                event.accept()
                return True
        return super().viewportEvent(event)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
            dy = event.angleDelta().y() or event.pixelDelta().y()
            if dy != 0:
                self.zoom_by(1.12 if dy > 0 else 1.0 / 1.12)
            event.accept()
            return
        pixel = event.pixelDelta()
        if not pixel.isNull():
            dx, dy = float(pixel.x()), float(pixel.y())
        else:
            ang = event.angleDelta()
            dx, dy = float(ang.x()) * 0.45, float(ang.y()) * 0.45
        if dx:
            self.horizontalScrollBar().setValue(int(round(self.horizontalScrollBar().value() - dx)))
        if dy:
            self.verticalScrollBar().setValue(int(round(self.verticalScrollBar().value() - dy)))
        event.accept()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton
            and (bool(event.modifiers() & Qt.AltModifier) or self.itemAt(event.pos()) is None)
        ):
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning and self._pan_start is not None:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class StageMapWidget(QWidget):
    """Compact multi-FOV / stage-coordinate navigator panel."""

    scene_selected = Signal(int)

    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("StageMapWidget")
        self.setStyleSheet(build_stylesheet(self.tokens))

        self._path: Path | None = None
        self._channel = 0
        self._metas: tuple[SceneMeta, ...] = ()
        self._active_scene = 0
        self._layout_mode: Literal["auto", "spatial", "grid"] = "auto"
        self._gen_id = 0
        self._disposed = False
        self._workers: dict[tuple[int, int], _ThumbnailWorker] = {}
        self._thumb_cache: OrderedDict[tuple[str, int, int], QImage] = OrderedDict()
        self._tiles: dict[int, StageTileItem] = {}
        self._status_cache: dict[int, tuple[str, str | None]] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(self.tokens.space(0.8), self.tokens.space(0.35), self.tokens.space(0.8), self.tokens.space(0.35))
        root.setSpacing(self.tokens.space(0.35))

        bar = QHBoxLayout()
        bar.setSpacing(4)
        self.title_label = QLabel("STAGE / FOV NAVIGATOR")
        self.title_label.setProperty("role", "section")
        bar.addWidget(self.title_label)

        self.summary_label = QLabel("")
        self.summary_label.setProperty("role", "dim")
        bar.addWidget(self.summary_label)
        bar.addStretch(1)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self.mode_buttons: dict[str, QToolButton] = {}
        for mode_id, lbl, tip in (
            ("auto", "Auto", "Use stage coordinates when available, else grid"),
            ("spatial", "Stage XY", "Place FOVs at physical stage (X, Y) coordinates"),
            ("grid", "Grid", "Arrange FOVs in a compact contact-sheet grid"),
        ):
            btn = QToolButton()
            btn.setObjectName("OverlayPill")
            btn.setText(lbl)
            btn.setCheckable(True)
            btn.setChecked(mode_id == self._layout_mode)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, m=mode_id: self.set_layout_mode(m))  # type: ignore[arg-type]
            self._mode_group.addButton(btn)
            self.mode_buttons[mode_id] = btn
            bar.addWidget(btn)

        self.fit_btn = QToolButton()
        self.fit_btn.setObjectName("OverlayPill")
        self.fit_btn.setText("Fit")
        self.fit_btn.setToolTip("Fit all FOV tiles in view")
        self.fit_btn.clicked.connect(self.fit_stage)
        bar.addWidget(self.fit_btn)

        root.addLayout(bar)

        self._scene = QGraphicsScene(self)
        self.view = _StageGraphicsView(self._scene, self)
        self.view.setMinimumHeight(self.tokens.px(116))
        root.addWidget(self.view, 1)

    def set_dataset(
        self,
        path: str | Path,
        metas: tuple[SceneMeta, ...] | list[SceneMeta],
        active_index: int = 0,
        *,
        channel: int = 0,
    ) -> None:
        self._path = Path(path)
        self._channel = int(channel)
        self._metas = tuple(metas)
        self._active_scene = int(active_index)
        self._status_cache.clear()
        self._rebuild_tiles()
        self._schedule_thumbnails()
        QTimer.singleShot(0, self.fit_stage)

    def set_active_scene(self, scene_index: int) -> None:
        self._active_scene = int(scene_index)
        for idx, tile in self._tiles.items():
            tile.set_active(idx == self._active_scene)

    def set_scene_status(self, scene_index: int, text: str, color: str | None = None) -> None:
        self._status_cache[int(scene_index)] = (text, color)
        tile = self._tiles.get(int(scene_index))
        if tile is not None:
            tile.set_status(text, color)

    def set_layout_mode(self, mode: Literal["auto", "spatial", "grid"]) -> None:
        if mode not in ("auto", "spatial", "grid"):
            mode = "auto"
        self._layout_mode = mode
        if mode in self.mode_buttons:
            self.mode_buttons[mode].setChecked(True)
        self._rebuild_tiles()
        QTimer.singleShot(0, self.fit_stage)

    def effective_mode(self) -> Literal["spatial", "grid"]:
        if self._layout_mode == "spatial":
            return "spatial" if has_spatial_coordinates(self._metas) else "grid"
        if self._layout_mode == "grid":
            return "grid"
        return "spatial" if has_spatial_coordinates(self._metas) else "grid"

    def fit_stage(self) -> None:
        if not self._tiles:
            return
        rect = QRectF()
        for tile in self._tiles.values():
            r = tile.sceneBoundingRect()
            rect = r if rect.isNull() else rect.united(r)
        self.view.fit_tiles(rect)

    def _compute_positions(self) -> dict[int, tuple[float, float]]:
        metas = self._metas
        n = len(metas)
        if n == 0:
            return {}
        eff = self.effective_mode()
        self.view.spatial_mode = eff == "spatial"

        if eff == "spatial":
            valid = [m for m in metas if m.x_um is not None and m.y_um is not None]
            xs = sorted({float(m.x_um) for m in valid if m.x_um is not None})
            ys = sorted({float(m.y_um) for m in valid if m.y_um is not None})
            diffs_x = [b - a for a, b in zip(xs, xs[1:]) if b - a > 1e-3]
            diffs_y = [b - a for a, b in zip(ys, ys[1:]) if b - a > 1e-3]
            step_x = min(diffs_x) if diffs_x else max(1.0, (xs[-1] - xs[0]) if len(xs) > 1 else 1.0)
            step_y = min(diffs_y) if diffs_y else max(1.0, (ys[-1] - ys[0]) if len(ys) > 1 else 1.0)
            step = min(step_x, step_y)
            px_per_um = (TILE_W + 14.0) / max(1e-3, step)
            span_x = (max(xs) - min(xs)) * px_per_um
            span_y = (max(ys) - min(ys)) * px_per_um
            max_canvas = 2200.0
            if max(span_x, span_y) > max_canvas:
                px_per_um *= max_canvas / max(span_x, span_y)
            x0, y0 = min(xs), min(ys)
            out: dict[int, tuple[float, float]] = {}
            missing_row = 0
            max_y_px = max(0.0, (max(ys) - y0) * px_per_um + TILE_H + 16.0)
            for m in metas:
                if m.x_um is not None and m.y_um is not None:
                    out[m.index] = ((float(m.x_um) - x0) * px_per_um, (float(m.y_um) - y0) * px_per_um)
                else:
                    out[m.index] = (missing_row * (TILE_W + 12.0), max_y_px)
                    missing_row += 1
            return out

        cols = min(10, max(4, math.ceil(math.sqrt(n) * 1.6)))
        return {
            m.index: ((i % cols) * (TILE_W + 10.0), (i // cols) * (TILE_H + 10.0))
            for i, m in enumerate(metas)
        }

    def _rebuild_tiles(self) -> None:
        self._scene.clear()
        self._tiles.clear()
        pos_map = self._compute_positions()
        eff = self.effective_mode()
        self.summary_label.setText(
            f"{len(self._metas)} FOVs · {'Stage XY' if eff == 'spatial' else 'Grid'}"
            if self._metas
            else ""
        )

        path_key = str(self._path) if self._path is not None else ""
        for meta in self._metas:
            tile = StageTileItem(meta)
            px, py = pos_map.get(meta.index, (0.0, 0.0))
            tile.setPos(px, py)
            tile.set_active(meta.index == self._active_scene)
            cached = self._thumb_cache.get((path_key, meta.index, self._channel))
            if cached is not None:
                tile.set_thumbnail(cached)
            if meta.index in self._status_cache:
                st_txt, st_col = self._status_cache[meta.index]
                tile.set_status(st_txt, st_col)
            tile.clicked.connect(self._on_tile_clicked)
            self._scene.addItem(tile)
            self._tiles[meta.index] = tile

    def _on_tile_clicked(self, scene_index: int) -> None:
        self.set_active_scene(scene_index)
        self.scene_selected.emit(int(scene_index))

    def _schedule_thumbnails(self) -> None:
        self._gen_id += 1
        gen = self._gen_id
        self._workers.clear()
        if self._path is None or not self._metas:
            return
        path_key = str(self._path)
        for meta in self._metas:
            if (path_key, meta.index, self._channel) in self._thumb_cache:
                continue
            w = _ThumbnailWorker(gen, self._path, meta.index, self._channel)
            self._workers[(gen, meta.index)] = w
            w.signals.finished.connect(self._on_thumbnail_ready)
            QThreadPool.globalInstance().start(w)

    def _on_thumbnail_ready(
        self,
        gen_id: int,
        scene_index: int,
        qimg: QImage | None,
        _error: str,
    ) -> None:
        self._workers.pop((gen_id, scene_index), None)
        if self._disposed or gen_id != self._gen_id or qimg is None:
            return
        if self._path is not None:
            key = (str(self._path), scene_index, self._channel)
            self._thumb_cache[key] = qimg
            self._thumb_cache.move_to_end(key)
            while len(self._thumb_cache) > 256:
                self._thumb_cache.popitem(last=False)
        tile = self._tiles.get(scene_index)
        if tile is not None:
            tile.set_thumbnail(qimg)

    def dispose(self) -> None:
        self._disposed = True
        self._gen_id += 1
        self._workers.clear()
