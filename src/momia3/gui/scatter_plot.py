"""High-performance interactive 2D scatter plot with Box/Lasso linked brushing.

Designed for 5,000–20,000+ single cells with zero external plotting dependencies
beyond core NumPy / Numba / Qt:

- **Layer 1 (Offscreen RGBA raster cache)**: ``rasterize_scatter_rgba`` renders
  all points into a ``QImage`` backing store in ~2–5 ms only when data, axes,
  color mapping, viewport bounds, or selection/QC state changes.
- **Layer 2 (Vector QPainter overlay)**: live Box rubberband, freehand Lasso
  polygon, coordinate axes/ticks, and colorbar/category legend paint directly
  over the cached ``QImage`` with zero point-cloud re-rendering during drag.
- **Theme-aware**: dynamically consumes ``momia3.gui.theme.Tokens`` across
  Obsidian, Graphite, Classic, and any future light/dark palette.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np
import polars as pl
from qtpy.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from qtpy.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..analytics.gallery import (
    CONTINUOUS_LUT_STOPS,
    ScatterColorResult,
    ScatterSpatialIndex,
    discover_scatter_columns,
    ensure_cell_gallery_table,
    map_scatter_colors,
    rasterize_scatter_rgba,
)
from .theme import Tokens, build_stylesheet

__all__ = ["ScatterCanvas", "ScatterPlotWidget"]

InteractionMode = Literal["point", "box", "lasso", "pan"]

_MARGIN_LEFT = 54
_MARGIN_RIGHT = 18
_MARGIN_TOP = 16
_MARGIN_BOTTOM = 42


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int] = (56, 189, 248)) -> tuple[int, int, int]:
    c = QColor(hex_color)
    if not c.isValid():
        return fallback
    return (int(c.red()), int(c.green()), int(c.blue()))


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    span = vmax - vmin
    if not math.isfinite(span) or span <= 1e-12:
        return [vmin] if math.isfinite(vmin) else [0.0]
    raw_step = span / max(2, count)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.5:
        step = 1.0 * mag
    elif norm <= 3.0:
        step = 2.0 * mag
    elif norm <= 7.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.ceil(vmin / step) * step
    ticks: list[float] = []
    val = start
    guard = 0
    while val <= vmax + step * 1e-6 and guard < 20:
        ticks.append(0.0 if abs(val) < step * 1e-9 else val)
        val += step
        guard += 1
    return ticks or [vmin, vmax]


def _fmt_tick(val: float) -> str:
    if not math.isfinite(val):
        return ""
    av = abs(val)
    if av == 0.0:
        return "0"
    if av >= 1e4 or av < 1e-2:
        return f"{val:.2g}"
    return f"{val:.2f}".rstrip("0").rstrip(".")


class ScatterCanvas(QWidget):
    """Dual-layer cached raster + vector-overlay interactive scatter canvas."""

    selection_committed = Signal(list, str)  # (cell_uids, op: replace|add|subtract|toggle)
    cell_double_clicked = Signal(int)  # cell_uid
    cursor_moved = Signal(str)

    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("ScatterCanvas")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setContextMenuPolicy(Qt.NoContextMenu)
        self.setMinimumSize(self.tokens.px(260), self.tokens.px(220))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._index: ScatterSpatialIndex | None = None
        self._rgba: np.ndarray = np.empty((0, 4), dtype=np.uint8)
        self._color_meta: ScatterColorResult | None = None
        self._visible_mask: np.ndarray = np.empty((0,), dtype=bool)
        self._selected_mask: np.ndarray = np.empty((0,), dtype=bool)
        self._x_label: str = ""
        self._y_label: str = ""
        self._clip_outliers: bool = True

        self._data_bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
        self._view_bounds: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
        self._mode: InteractionMode = "box"

        # Cached Layer-1 raster image + numpy buffer ownership
        self._cached_rgba: np.ndarray | None = None
        self._cached_qimage: QImage | None = None
        self._cache_dirty: bool = True
        self._raster_build_count: int = 0

        # Active Layer-2 interactive drag state (zero raster rebuilds during drag)
        self._drag_kind: str | None = None  # "box" | "lasso" | "pan"
        self._drag_start_px: QPointF | None = None
        self._drag_cur_px: QPointF | None = None
        self._lasso_pts_px: list[QPointF] = []
        self._pan_start_bounds: tuple[float, float, float, float] | None = None
        self._pan_preview_offset: QPointF | None = None
        self._space_pan: bool = False

    @property
    def raster_build_count(self) -> int:
        return self._raster_build_count

    @property
    def view_bounds(self) -> tuple[float, float, float, float]:
        return self._view_bounds

    def set_tokens(self, tokens: Tokens) -> None:
        self.tokens = tokens
        self._cache_dirty = True
        self.update()

    def set_mode(self, mode: InteractionMode) -> None:
        if mode not in ("point", "box", "lasso", "pan"):
            mode = "box"
        self._mode = mode
        if self._space_pan or mode == "pan":
            self.setCursor(Qt.OpenHandCursor)
        elif mode in ("box", "lasso"):
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def set_clip_outliers(self, clip: bool) -> None:
        self._clip_outliers = bool(clip)
        if self._index is not None:
            self._data_bounds = self._index.data_bounds(pad_frac=0.08, clip_outliers=self._clip_outliers)
            self._view_bounds = self._data_bounds
            self._cache_dirty = True
            self.update()

    def effective_selected_mask(self) -> np.ndarray:
        """Selection mask strictly intersected with ``visible_mask`` (no ghost rings on hidden points)."""
        if self._selected_mask.size == 0 or self._visible_mask.size == 0:
            return np.empty((0,), dtype=bool)
        if self._selected_mask.shape != self._visible_mask.shape:
            return self._selected_mask
        return self._selected_mask & self._visible_mask

    def set_data(
        self,
        index: ScatterSpatialIndex | None,
        color_result: ScatterColorResult | None,
        *,
        visible_mask: np.ndarray | None = None,
        selected_mask: np.ndarray | None = None,
        x_label: str = "",
        y_label: str = "",
        reset_bounds: bool = True,
    ) -> None:
        self._index = index
        self._color_meta = color_result
        self._rgba = color_result.rgba if color_result is not None else np.empty((0, 4), dtype=np.uint8)
        n = index.size if index is not None else 0
        self._visible_mask = (
            np.asarray(visible_mask, dtype=bool)
            if visible_mask is not None and len(visible_mask) == n
            else np.ones(n, dtype=bool)
        )
        self._selected_mask = (
            np.asarray(selected_mask, dtype=bool)
            if selected_mask is not None and len(selected_mask) == n
            else np.zeros(n, dtype=bool)
        )
        self._x_label = x_label
        self._y_label = y_label
        if index is not None:
            self._data_bounds = index.data_bounds(pad_frac=0.08, clip_outliers=self._clip_outliers)
            if reset_bounds:
                self._view_bounds = self._data_bounds
        else:
            self._data_bounds = (0.0, 1.0, 0.0, 1.0)
            self._view_bounds = (0.0, 1.0, 0.0, 1.0)
        self._pan_preview_offset = None
        self._cache_dirty = True
        self.update()

    def set_selected_mask(self, selected_mask: np.ndarray) -> None:
        self._selected_mask = np.asarray(selected_mask, dtype=bool)
        self._cache_dirty = True
        self.update()

    def set_visible_mask(self, visible_mask: np.ndarray) -> None:
        self._visible_mask = np.asarray(visible_mask, dtype=bool)
        self._cache_dirty = True
        self.update()

    def set_color_result(self, color_result: ScatterColorResult) -> None:
        self._color_meta = color_result
        self._rgba = color_result.rgba
        self._cache_dirty = True
        self.update()

    def reset_view(self) -> None:
        if self._index is not None:
            self._data_bounds = self._index.data_bounds(pad_frac=0.08, clip_outliers=self._clip_outliers)
        self._view_bounds = self._data_bounds
        self._pan_preview_offset = None
        self._cache_dirty = True
        self.update()

    # ------------------------------------------------------------------
    # Coordinate transforms between plot pixel rect and data coordinates
    # ------------------------------------------------------------------
    def plot_rect(self) -> QRectF:
        w = max(40, self.width() - _MARGIN_LEFT - _MARGIN_RIGHT)
        h = max(40, self.height() - _MARGIN_TOP - _MARGIN_BOTTOM)
        return QRectF(float(_MARGIN_LEFT), float(_MARGIN_TOP), float(w), float(h))

    def pixel_to_data(self, px: float, py: float) -> tuple[float, float]:
        rect = self.plot_rect()
        xmin, xmax, ymin, ymax = self._view_bounds
        fx = (float(px) - rect.left()) / max(1.0, rect.width())
        fy = 1.0 - (float(py) - rect.top()) / max(1.0, rect.height())
        return (xmin + fx * (xmax - xmin), ymin + fy * (ymax - ymin))

    def data_to_pixel(self, dx: float, dy: float) -> tuple[float, float]:
        rect = self.plot_rect()
        xmin, xmax, ymin, ymax = self._view_bounds
        fx = (float(dx) - xmin) / max(1e-9, xmax - xmin)
        fy = (float(dy) - ymin) / max(1e-9, ymax - ymin)
        return (rect.left() + fx * rect.width(), rect.top() + (1.0 - fy) * rect.height())

    # ------------------------------------------------------------------
    # Layer 1 raster backing-store builder
    # ------------------------------------------------------------------
    def _ensure_raster_cache(self, rect: QRectF) -> QImage | None:
        w = max(1, int(round(rect.width())))
        h = max(1, int(round(rect.height())))
        if (
            not self._cache_dirty
            and self._cached_qimage is not None
            and self._cached_qimage.width() == w
            and self._cached_qimage.height() == h
        ):
            return self._cached_qimage

        self._cache_dirty = False
        if self._index is None or self._index.size == 0:
            self._cached_rgba = None
            self._cached_qimage = None
            return None

        n = self._index.size
        radius = 3 if n <= 1500 else (2 if n <= 12000 else 1)
        effective_sel = self.effective_selected_mask()
        has_sel = bool(np.any(effective_sel))
        ring_rgb = _hex_to_rgb(getattr(self.tokens.palette, "overlay_selection", "#ff9f1c"), (255, 159, 28))

        buf = rasterize_scatter_rgba(
            self._index.x,
            self._index.y,
            self._rgba,
            self._view_bounds,
            w,
            h,
            radius=radius,
            visible_mask=self._visible_mask,
            selected_mask=effective_sel,
            dim_unselected=has_sel,
            selected_ring_rgba=(ring_rgb[0], ring_rgb[1], ring_rgb[2], 255),
        )
        self._cached_rgba = buf
        fmt = getattr(QImage, "Format_RGBA8888", QImage.Format.Format_RGBA8888)
        self._cached_qimage = QImage(buf.data, w, h, w * 4, fmt)
        self._raster_build_count += 1
        return self._cached_qimage

    # ------------------------------------------------------------------
    # Paint event (Layer 1 cached QImage + Layer 2 crisp vector overlay)
    # ------------------------------------------------------------------
    def resizeEvent(self, event: Any) -> None:
        self._cache_dirty = True
        super().resizeEvent(event)

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        p = self.tokens.palette
        rect = self.plot_rect()

        # Widget background + plot frame
        painter.fillRect(self.rect(), QColor(p.surface))
        painter.setBrush(QColor(p.viewer_bg))
        painter.setPen(QPen(QColor(p.border), 1.0))
        painter.drawRoundedRect(rect, 4.0, 4.0)

        # Grid lines & axes ticks
        xmin, xmax, ymin, ymax = self._view_bounds
        xticks = _nice_ticks(xmin, xmax, 5)
        yticks = _nice_ticks(ymin, ymax, 5)

        grid_color = QColor(p.border)
        grid_color.setAlpha(90)
        grid_pen = QPen(grid_color, 1.0, Qt.DashLine)
        tick_font = QFont(self.font())
        tick_font.setPixelSize(max(9, round(self.tokens.size("xs"))))
        painter.setFont(tick_font)

        for tx in xticks:
            px, _ = self.data_to_pixel(tx, ymin)
            if rect.left() + 1 <= px <= rect.right() - 1:
                painter.setPen(grid_pen)
                painter.drawLine(QPointF(px, rect.top() + 1), QPointF(px, rect.bottom() - 1))
                painter.setPen(QColor(p.text_dim))
                painter.drawText(
                    QRectF(px - 28, rect.bottom() + 3, 56, 14),
                    Qt.AlignHCenter | Qt.AlignTop,
                    _fmt_tick(tx),
                )

        for ty in yticks:
            _, py = self.data_to_pixel(xmin, ty)
            if rect.top() + 1 <= py <= rect.bottom() - 1:
                painter.setPen(grid_pen)
                painter.drawLine(QPointF(rect.left() + 1, py), QPointF(rect.right() - 1, py))
                painter.setPen(QColor(p.text_dim))
                painter.drawText(
                    QRectF(2, py - 7, rect.left() - 7, 14),
                    Qt.AlignRight | Qt.AlignVCenter,
                    _fmt_tick(ty),
                )

        # Axis labels
        lbl_font = QFont(self.font())
        lbl_font.setPixelSize(max(10, round(self.tokens.size("sm"))))
        lbl_font.setBold(True)
        painter.setFont(lbl_font)
        painter.setPen(QColor(p.text))
        if self._x_label:
            painter.drawText(
                QRectF(rect.left(), self.height() - 19, rect.width(), 16),
                Qt.AlignCenter,
                self._x_label,
            )
        if self._y_label:
            painter.save()
            painter.translate(13, rect.center().y())
            painter.rotate(-90)
            painter.drawText(QRectF(-rect.height() * 0.5, -8, rect.height(), 16), Qt.AlignCenter, self._y_label)
            painter.restore()

        # Layer 1: Blit cached rasterized point cloud (shifted live during >40k pan drags)
        qimg = self._ensure_raster_cache(rect)
        if qimg is not None and not qimg.isNull():
            painter.save()
            painter.setClipRect(rect)
            origin = rect.topLeft()
            if self._pan_preview_offset is not None:
                origin = origin + self._pan_preview_offset
            painter.drawImage(origin, qimg)
            painter.restore()
        elif self._index is None or self._index.size == 0:
            painter.setPen(QColor(p.text_dim))
            painter.drawText(rect, Qt.AlignCenter, "No cells loaded.\nRun segmentation/measurement or load Project cells.")

        # Colorbar / categorical legend overlay (top-right corner inside plot)
        self._paint_legend(painter, rect)

        # Layer 2: Live rubberband Box or Lasso path during mouse drag
        if self._drag_kind == "box" and self._drag_start_px is not None and self._drag_cur_px is not None:
            box_rect = QRectF(self._drag_start_px, self._drag_cur_px).normalized().intersected(rect)
            sel_col = QColor(p.overlay_selection)
            fill = QColor(sel_col)
            fill.setAlpha(42)
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(sel_col, 1.8, Qt.DashLine))
            painter.drawRect(box_rect)
        elif self._drag_kind == "lasso" and len(self._lasso_pts_px) >= 2:
            sel_col = QColor(p.overlay_selection)
            fill = QColor(sel_col)
            fill.setAlpha(42)
            path = QPainterPath()
            path.addPolygon(QPolygonF(self._lasso_pts_px))
            path.closeSubpath()
            painter.save()
            painter.setClipRect(rect)
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(sel_col, 1.8))
            painter.drawPath(path)
            painter.restore()

    def _paint_legend(self, painter: QPainter, rect: QRectF) -> None:
        meta = self._color_meta
        if meta is None or not meta.column:
            return
        p = self.tokens.palette
        f = QFont(self.font())
        f.setPixelSize(max(9, round(self.tokens.size("xs"))))
        painter.setFont(f)

        bg = QColor(p.surface)
        bg.setAlpha(208)
        border = QColor(p.border)

        if meta.is_categorical and meta.legend_items:
            items = meta.legend_items[:8]
            row_h = 14
            box_w = 112
            box_h = 18 + len(items) * row_h + 4
            if rect.width() < box_w + 30 or rect.height() < box_h + 20:
                return
            leg_rect = QRectF(rect.right() - box_w - 8, rect.top() + 8, box_w, box_h)
            painter.setBrush(bg)
            painter.setPen(QPen(border, 1.0))
            painter.drawRoundedRect(leg_rect, 4.0, 4.0)
            painter.setPen(QColor(p.text_dim))
            painter.drawText(
                QRectF(leg_rect.left() + 6, leg_rect.top() + 2, box_w - 12, 13),
                Qt.AlignLeft | Qt.AlignVCenter,
                meta.column[:16],
            )
            for idx, (label, rgb) in enumerate(items):
                y = leg_rect.top() + 18 + idx * row_h
                painter.setBrush(QColor(rgb[0], rgb[1], rgb[2]))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(QRectF(leg_rect.left() + 7, y + 3, 7, 7))
                painter.setPen(QColor(p.text))
                txt = label if len(label) <= 13 else label[:12] + "…"
                painter.drawText(QRectF(leg_rect.left() + 18, y, box_w - 22, row_h), Qt.AlignLeft | Qt.AlignVCenter, txt)
        elif not meta.is_categorical:
            box_w = 118
            box_h = 36
            if rect.width() < box_w + 30 or rect.height() < box_h + 20:
                return
            leg_rect = QRectF(rect.right() - box_w - 8, rect.top() + 8, box_w, box_h)
            painter.setBrush(bg)
            painter.setPen(QPen(border, 1.0))
            painter.drawRoundedRect(leg_rect, 4.0, 4.0)
            painter.setPen(QColor(p.text_dim))
            painter.drawText(
                QRectF(leg_rect.left() + 6, leg_rect.top() + 2, box_w - 12, 12),
                Qt.AlignLeft | Qt.AlignVCenter,
                meta.column[:18],
            )
            bar_rect = QRectF(leg_rect.left() + 6, leg_rect.top() + 15, box_w - 12, 7)
            grad = QLinearGradient(bar_rect.left(), 0, bar_rect.right(), 0)
            n_stops = CONTINUOUS_LUT_STOPS.shape[0]
            for i in range(n_stops):
                r, g, b = CONTINUOUS_LUT_STOPS[i]
                grad.setColorAt(i / max(1, n_stops - 1), QColor(int(r), int(g), int(b)))
            painter.setBrush(QBrush(grad))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(bar_rect, 2.0, 2.0)
            painter.setPen(QColor(p.text_dim))
            painter.drawText(QRectF(bar_rect.left(), bar_rect.bottom() + 1, 52, 12), Qt.AlignLeft, _fmt_tick(meta.vmin))
            painter.drawText(QRectF(bar_rect.right() - 52, bar_rect.bottom() + 1, 52, 12), Qt.AlignRight, _fmt_tick(meta.vmax))

    # ------------------------------------------------------------------
    # Mouse & wheel interaction (Pick / Box / Lasso / Pan / Zoom)
    # ------------------------------------------------------------------
    @staticmethod
    def _event_pos(event: Any) -> QPointF:
        if hasattr(event, "position"):
            return QPointF(event.position())
        return QPointF(event.pos())

    @staticmethod
    def _selection_op(modifiers: Any, *, default_op: str = "replace") -> str:
        if bool(modifiers & Qt.ShiftModifier):
            return "add"
        if bool(modifiers & Qt.AltModifier):
            return "subtract"
        if bool(modifiers & Qt.ControlModifier):
            return "toggle"
        return default_op

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_pan = True
            if self._drag_kind is None:
                self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: Any) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_pan = False
            if self._drag_kind is None:
                self.set_mode(self._mode)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event: Any) -> None:
        if self._space_pan:
            self._space_pan = False
            if self._drag_kind is None:
                self.set_mode(self._mode)
        super().focusOutEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        pos = self._event_pos(event)
        rect = self.plot_rect()
        btn = event.button()
        self.setFocus(Qt.MouseFocusReason)

        # Right-drag, Middle-drag, Pan mode, or Space+Left-drag always pans smoothly
        wants_pan = (
            btn in (Qt.RightButton, Qt.MiddleButton)
            or (btn == Qt.LeftButton and (self._mode == "pan" or self._space_pan))
        )
        if wants_pan:
            if not rect.contains(pos):
                super().mousePressEvent(event)
                return
            self._drag_kind = "pan"
            self._drag_start_px = pos
            self._pan_start_bounds = self._view_bounds
            self._pan_preview_offset = None
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        # Allow starting Box/Lasso brush drags slightly outside the plot frame to catch edge points
        if not rect.contains(pos):
            if btn == Qt.LeftButton and self._mode in ("box", "lasso") and rect.adjusted(-18.0, -18.0, 18.0, 18.0).contains(pos):
                pos = QPointF(
                    max(rect.left(), min(rect.right(), pos.x())),
                    max(rect.top(), min(rect.bottom(), pos.y())),
                )
            else:
                super().mousePressEvent(event)
                return

        if btn != Qt.LeftButton:
            super().mousePressEvent(event)
            return

        if self._mode == "point":
            self._pick_at(pos, event.modifiers())
            event.accept()
            return

        if self._mode == "box":
            self._drag_kind = "box"
            self._drag_start_px = pos
            self._drag_cur_px = pos
            self.update()
            event.accept()
            return

        if self._mode == "lasso":
            self._drag_kind = "lasso"
            self._lasso_pts_px = [pos]
            self.update()
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        pos = self._event_pos(event)
        rect = self.plot_rect()
        if rect.contains(pos):
            dx, dy = self.pixel_to_data(pos.x(), pos.y())
            self.cursor_moved.emit(f"x={_fmt_tick(dx)}, y={_fmt_tick(dy)}")

        if self._drag_kind == "pan" and self._drag_start_px is not None and self._pan_start_bounds is not None:
            xmin, xmax, ymin, ymax = self._pan_start_bounds
            dx_px = pos.x() - self._drag_start_px.x()
            dy_px = pos.y() - self._drag_start_px.y()
            ddx = dx_px / max(1.0, rect.width()) * (xmax - xmin)
            ddy = dy_px / max(1.0, rect.height()) * (ymax - ymin)
            self._view_bounds = (xmin - ddx, xmax - ddx, ymin + ddy, ymax + ddy)
            if self._index is not None and self._index.size > 40_000 and self._cached_qimage is not None:
                self._pan_preview_offset = QPointF(dx_px, dy_px)
            else:
                self._pan_preview_offset = None
                self._cache_dirty = True
            self.update()
            event.accept()
            return

        if self._drag_kind == "box":
            self._drag_cur_px = pos
            self.update()  # Only repaints vector rubberband over cached QImage!
            event.accept()
            return

        if self._drag_kind == "lasso":
            if not self._lasso_pts_px or math.hypot(
                pos.x() - self._lasso_pts_px[-1].x(),
                pos.y() - self._lasso_pts_px[-1].y(),
            ) >= 3.0:
                self._lasso_pts_px.append(pos)
                self.update()  # Only repaints vector lasso over cached QImage!
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        pos = self._event_pos(event)
        kind = self._drag_kind
        self._drag_kind = None

        if kind == "pan":
            self._pan_start_bounds = None
            self._pan_preview_offset = None
            self._cache_dirty = True
            self.set_mode(self._mode)
            self.update()
            event.accept()
            return

        if kind == "box" and self._drag_start_px is not None:
            start = self._drag_start_px
            self._drag_start_px = None
            self._drag_cur_px = None
            dist = math.hypot(pos.x() - start.x(), pos.y() - start.y())
            if dist < 4.0:
                # Treat tiny box drag as a point click
                self._pick_at(pos, event.modifiers())
            elif self._index is not None:
                x0, y0 = self.pixel_to_data(start.x(), start.y())
                x1, y1 = self.pixel_to_data(pos.x(), pos.y())
                hits = self._index.query_box(x0, y0, x1, y1, visible_mask=self._visible_mask)
                op = self._selection_op(event.modifiers())
                self.selection_committed.emit([int(u) for u in hits.tolist()], op)
            self.update()
            event.accept()
            return

        if kind == "lasso":
            pts_px = list(self._lasso_pts_px)
            self._lasso_pts_px.clear()
            if len(pts_px) < 3:
                self._pick_at(pos, event.modifiers())
            elif self._index is not None:
                poly_data = np.array(
                    [self.pixel_to_data(pt.x(), pt.y()) for pt in pts_px],
                    dtype=np.float64,
                )
                hits = self._index.query_lasso(poly_data, visible_mask=self._visible_mask)
                op = self._selection_op(event.modifiers())
                self.selection_committed.emit([int(u) for u in hits.tolist()], op)
            self.update()
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        pos = self._event_pos(event)
        if not self.plot_rect().contains(pos):
            super().mouseDoubleClickEvent(event)
            return
        if event.button() == Qt.LeftButton and self._index is not None:
            uid = self._hit_single(pos)
            if uid is not None:
                self.cell_double_clicked.emit(uid)
                event.accept()
                return
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: Any) -> None:
        pos = self._event_pos(event)
        rect = self.plot_rect()
        if not rect.contains(pos):
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta == 0:
            return
        factor = 0.85 if delta > 0 else 1.0 / 0.85
        cx, cy = self.pixel_to_data(pos.x(), pos.y())
        xmin, xmax, ymin, ymax = self._view_bounds
        new_xmin = cx - (cx - xmin) * factor
        new_xmax = cx + (xmax - cx) * factor
        new_ymin = cy - (cy - ymin) * factor
        new_ymax = cy + (ymax - cy) * factor
        if new_xmax - new_xmin > 1e-9 and new_ymax - new_ymin > 1e-9:
            self._view_bounds = (new_xmin, new_xmax, new_ymin, new_ymax)
            self._cache_dirty = True
            self.update()
        event.accept()

    def _hit_single(self, pos: QPointF) -> int | None:
        if self._index is None or self._index.size == 0:
            return None
        qx, qy = self.pixel_to_data(pos.x(), pos.y())
        xmin, xmax, ymin, ymax = self._view_bounds
        rect = self.plot_rect()
        # ~10 px hit radius converted to viewport fraction
        rf = max(0.015, 10.0 / max(100.0, min(rect.width(), rect.height())))
        return self._index.pick_nearest(
            qx,
            qy,
            view_x_span=xmax - xmin,
            view_y_span=ymax - ymin,
            radius_frac=rf,
            visible_mask=self._visible_mask,
        )

    def _pick_at(self, pos: QPointF, modifiers: Any) -> None:
        uid = self._hit_single(pos)
        op = self._selection_op(modifiers, default_op="replace")
        if uid is None:
            if op == "replace":
                self.selection_committed.emit([], "replace")
            return
        self.selection_committed.emit([int(uid)], op)


class ScatterPlotWidget(QWidget):
    """Full interactive scatter-plot control bar + 20k-cell canvas."""

    selection_changed = Signal(list)  # list[int] cell_uids
    cell_activated = Signal(int)  # cell_uid (double-click)
    axes_changed = Signal(str, str)
    hide_excluded_changed = Signal(bool)

    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("ScatterPlotWidget")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(build_stylesheet(self.tokens))

        self._df: pl.DataFrame | None = None
        self._col_info: dict[str, Any] = {}
        self._index: ScatterSpatialIndex | None = None
        self._uid_to_row: dict[int, int] = {}
        self._selected_uids: list[int] = []
        self._hide_excluded: bool = False
        self._clip_outliers: bool = True
        self._updating_controls: bool = False

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(
            self.tokens.space(0.8),
            self.tokens.space(0.8),
            self.tokens.space(0.8),
            self.tokens.space(0.8),
        )
        root.setSpacing(self.tokens.space(0.6))

        # Row 1: X / Y / Color selectors
        axis_row = QHBoxLayout()
        axis_row.setSpacing(self.tokens.space(0.5))

        lbl_x = QLabel("X")
        lbl_x.setProperty("role", "dim")
        axis_row.addWidget(lbl_x)
        self.x_combo = QComboBox()
        self.x_combo.setObjectName("ScatterXCombo")
        self.x_combo.setMinimumWidth(self.tokens.px(90))
        self.x_combo.currentTextChanged.connect(self._on_axes_ui_changed)
        axis_row.addWidget(self.x_combo, 1)

        lbl_y = QLabel("Y")
        lbl_y.setProperty("role", "dim")
        axis_row.addWidget(lbl_y)
        self.y_combo = QComboBox()
        self.y_combo.setObjectName("ScatterYCombo")
        self.y_combo.setMinimumWidth(self.tokens.px(90))
        self.y_combo.currentTextChanged.connect(self._on_axes_ui_changed)
        axis_row.addWidget(self.y_combo, 1)

        lbl_c = QLabel("Color")
        lbl_c.setProperty("role", "dim")
        axis_row.addWidget(lbl_c)
        self.color_combo = QComboBox()
        self.color_combo.setObjectName("ScatterColorCombo")
        self.color_combo.setMinimumWidth(self.tokens.px(95))
        self.color_combo.currentIndexChanged.connect(self._on_color_ui_changed)
        axis_row.addWidget(self.color_combo, 1)

        root.addLayout(axis_row)

        # Row 2: Brushing tool buttons + Hide excluded + Clear / Reset + Status chip
        tool_row = QHBoxLayout()
        tool_row.setSpacing(self.tokens.space(0.4))

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self.mode_buttons: dict[str, QToolButton] = {}
        for mode_id, label, tip in (
            ("point", "Pick", "Click a cell (Shift/Ctrl to multi-select)"),
            ("box", "Box", "Drag rectangle to brush cells (Shift=Add, Alt=Subtract)"),
            ("lasso", "Lasso", "Draw freehand polygon to brush cells"),
            ("pan", "Pan", "Pan viewport (wheel to zoom)"),
        ):
            btn = QToolButton()
            btn.setObjectName("OverlayPill")
            btn.setText(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setChecked(mode_id == "box")
            btn.setFocusPolicy(Qt.NoFocus)
            btn.clicked.connect(lambda _c=False, m=mode_id: self.set_interaction_mode(m))  # type: ignore[arg-type]
            self._mode_group.addButton(btn)
            self.mode_buttons[mode_id] = btn
            tool_row.addWidget(btn)

        self.hide_excluded_check = QCheckBox("Hide excluded")
        self.hide_excluded_check.setObjectName("ScatterHideExcludedCheck")
        self.hide_excluded_check.setToolTip("Hide artifact / exclude cells from scatter plot and brushing")
        self.hide_excluded_check.setFocusPolicy(Qt.NoFocus)
        self.hide_excluded_check.toggled.connect(self.set_hide_excluded)
        tool_row.addWidget(self.hide_excluded_check)

        self.clip_outliers_check = QCheckBox("Clip outliers")
        self.clip_outliers_check.setObjectName("ScatterClipOutliersCheck")
        self.clip_outliers_check.setChecked(True)
        self.clip_outliers_check.setToolTip("Use robust [p0.1, p99.9] + 8% viewport bounds (uncheck to view full range)")
        self.clip_outliers_check.setFocusPolicy(Qt.NoFocus)
        self.clip_outliers_check.toggled.connect(self.set_clip_outliers)
        tool_row.addWidget(self.clip_outliers_check)

        tool_row.addStretch(1)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setProperty("variant", "ghost")
        self.clear_btn.setToolTip("Clear current selection")
        self.clear_btn.setFocusPolicy(Qt.NoFocus)
        self.clear_btn.clicked.connect(self._clear_selection_clicked)
        tool_row.addWidget(self.clear_btn)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setProperty("variant", "ghost")
        self.reset_btn.setToolTip("Reset scatter zoom & pan")
        self.reset_btn.setFocusPolicy(Qt.NoFocus)
        self.reset_btn.clicked.connect(self.reset_view)
        tool_row.addWidget(self.reset_btn)

        root.addLayout(tool_row)

        # Canvas
        self.canvas = ScatterCanvas(self.tokens, self)
        self.canvas.set_mode("box")
        self.canvas.selection_committed.connect(self._on_canvas_selection)
        self.canvas.cell_double_clicked.connect(self.cell_activated.emit)
        self.canvas.cursor_moved.connect(self._on_cursor_moved)
        root.addWidget(self.canvas, 1)

        # Footer status strip
        foot = QHBoxLayout()
        foot.setSpacing(self.tokens.space(0.6))
        self.count_label = QLabel("0 cells")
        self.count_label.setProperty("role", "chip")
        foot.addWidget(self.count_label)
        self.selection_label = QLabel("0 selected")
        self.selection_label.setProperty("role", "dim")
        foot.addWidget(self.selection_label)
        foot.addStretch(1)
        self.pan_hint_label = QLabel("Wheel: Zoom · Right-drag / Space+Drag: Pan")
        self.pan_hint_label.setProperty("role", "dim")
        foot.addWidget(self.pan_hint_label)
        self.coords_label = QLabel("")
        self.coords_label.setProperty("role", "dim")
        foot.addWidget(self.coords_label)
        root.addLayout(foot)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_tokens(self, tokens: Tokens) -> None:
        self.tokens = tokens
        self.setStyleSheet(build_stylesheet(tokens))
        self.canvas.set_tokens(tokens)

    def set_interaction_mode(self, mode: InteractionMode) -> None:
        if mode in self.mode_buttons:
            self.mode_buttons[mode].setChecked(True)
        self.canvas.set_mode(mode)

    def set_hide_excluded(self, hide: bool) -> None:
        target = bool(hide)
        if self.hide_excluded_check.isChecked() != target:
            self.hide_excluded_check.blockSignals(True)
            self.hide_excluded_check.setChecked(target)
            self.hide_excluded_check.blockSignals(False)
        if self._hide_excluded == target:
            return
        self._hide_excluded = target
        if self._df is not None:
            self.canvas.set_visible_mask(self._compute_visible_mask())
            self._refresh_counts()
        self.hide_excluded_changed.emit(target)

    def set_clip_outliers(self, clip: bool) -> None:
        target = bool(clip)
        if self.clip_outliers_check.isChecked() != target:
            self.clip_outliers_check.blockSignals(True)
            self.clip_outliers_check.setChecked(target)
            self.clip_outliers_check.blockSignals(False)
        self._clip_outliers = target
        self.canvas.set_clip_outliers(target)

    def reset_view(self) -> None:
        self.canvas.reset_view()

    def selected_uids(self) -> list[int]:
        return list(self._selected_uids)

    def set_selected_uids(self, uids: Sequence[int]) -> None:
        """Programmatically sync selection without re-emitting ``selection_changed``."""
        seen: set[int] = set()
        clean: list[int] = []
        for u in uids:
            ui = int(u)
            if ui in self._uid_to_row and ui not in seen:
                seen.add(ui)
                clean.append(ui)
        self._selected_uids = clean
        self.canvas.set_selected_mask(self._compute_selected_mask())
        self._refresh_counts()

    def set_axes(self, x_col: str, y_col: str) -> None:
        self._updating_controls = True
        try:
            ix = self.x_combo.findText(x_col)
            iy = self.y_combo.findText(y_col)
            if ix >= 0:
                self.x_combo.setCurrentIndex(ix)
            if iy >= 0:
                self.y_combo.setCurrentIndex(iy)
        finally:
            self._updating_controls = False
        self._rebuild_plot(reset_bounds=True)
        self.axes_changed.emit(self.x_combo.currentText(), self.y_combo.currentText())

    def set_color_column(self, color_col: str | None) -> None:
        self._updating_controls = True
        try:
            idx = self.color_combo.findData(color_col or "")
            if idx >= 0:
                self.color_combo.setCurrentIndex(idx)
        finally:
            self._updating_controls = False
        self._refresh_colors()

    def set_dataframe(
        self,
        df: pl.DataFrame | None,
        *,
        preserve_axes: bool = True,
        preserve_selection: bool = False,
    ) -> None:
        if df is None or df.height == 0:
            self._df = None
            self._col_info = {}
            self._index = None
            self._uid_to_row = {}
            self._selected_uids = []
            self._updating_controls = True
            try:
                self.x_combo.clear()
                self.y_combo.clear()
                self.color_combo.clear()
            finally:
                self._updating_controls = False
            self.canvas.set_data(None, None)
            self._refresh_counts()
            return

        prev_x = self.x_combo.currentText() if preserve_axes else ""
        prev_y = self.y_combo.currentText() if preserve_axes else ""
        prev_c = str(self.color_combo.currentData() or "") if preserve_axes else ""
        prev_sel = list(self._selected_uids) if preserve_selection else []

        norm = ensure_cell_gallery_table(df)
        self._df = norm
        self._col_info = discover_scatter_columns(norm)
        uids_arr = norm["cell_uid"].to_numpy()
        self._uid_to_row = {int(u): idx for idx, u in enumerate(uids_arr.tolist())}

        num_cols: list[str] = self._col_info["numeric_cols"]
        color_cols: list[str] = self._col_info["color_cols"]

        self._updating_controls = True
        try:
            self.x_combo.clear()
            self.y_combo.clear()
            self.x_combo.addItems(num_cols)
            self.y_combo.addItems(num_cols)

            chosen_x = prev_x if prev_x in num_cols else (self._col_info["default_x"] or "")
            chosen_y = prev_y if prev_y in num_cols else (self._col_info["default_y"] or "")
            if chosen_x:
                self.x_combo.setCurrentText(chosen_x)
            if chosen_y:
                self.y_combo.setCurrentText(chosen_y)

            self.color_combo.clear()
            self.color_combo.addItem("(none)", "")
            for c in color_cols:
                self.color_combo.addItem(c, c)
            chosen_c = prev_c if (prev_c and prev_c in color_cols) else (self._col_info["default_color"] or "")
            c_idx = self.color_combo.findData(chosen_c)
            if c_idx >= 0:
                self.color_combo.setCurrentIndex(c_idx)
        finally:
            self._updating_controls = False

        self._selected_uids = [u for u in prev_sel if u in self._uid_to_row]
        self._rebuild_plot(reset_bounds=not preserve_selection)

    def update_dataframe(self, df: pl.DataFrame) -> None:
        """Fast in-place refresh after QC flag updates (preserves axes, zoom, and selection)."""
        if self._df is None or df.height != self._df.height:
            self.set_dataframe(df, preserve_axes=True, preserve_selection=True)
            return
        self._df = ensure_cell_gallery_table(df, fast_check=True)
        self._refresh_colors()
        vis = self._compute_visible_mask()
        self.canvas.set_visible_mask(vis)
        self.canvas.set_selected_mask(self._compute_selected_mask())
        self._refresh_counts()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _compute_visible_mask(self) -> np.ndarray:
        if self._df is None or self._df.height == 0:
            return np.empty((0,), dtype=bool)
        if not self._hide_excluded:
            return np.ones(self._df.height, dtype=bool)
        return (self._df["qc_flag"].to_numpy() == "valid").astype(bool, copy=False)

    def _compute_selected_mask(self) -> np.ndarray:
        if self._df is None or self._df.height == 0:
            return np.empty((0,), dtype=bool)
        mask = np.zeros(self._df.height, dtype=bool)
        for uid in self._selected_uids:
            row_i = self._uid_to_row.get(uid)
            if row_i is not None:
                mask[row_i] = True
        return mask

    def _compute_color_result(self) -> ScatterColorResult:
        assert self._df is not None
        color_col = str(self.color_combo.currentData() or "") or None
        accent_rgb = _hex_to_rgb(self.tokens.palette.accent, (56, 189, 248))
        return map_scatter_colors(
            self._df,
            color_col,
            categorical_cols=self._col_info.get("categorical_cols"),
            default_rgb=accent_rgb,
            dim_excluded=True,
        )

    def _rebuild_plot(self, *, reset_bounds: bool = True) -> None:
        if self._df is None or self._df.height == 0:
            self.canvas.set_data(None, None)
            self._refresh_counts()
            return
        x_col = self.x_combo.currentText()
        y_col = self.y_combo.currentText()
        if not x_col or not y_col or x_col not in self._df.columns or y_col not in self._df.columns:
            self.canvas.set_data(None, None)
            self._refresh_counts()
            return

        x_arr = self._df[x_col].cast(pl.Float64, strict=False).to_numpy()
        y_arr = self._df[y_col].cast(pl.Float64, strict=False).to_numpy()
        uids_arr = self._df["cell_uid"].to_numpy()
        self._index = ScatterSpatialIndex(x_arr, y_arr, uids_arr)
        color_res = self._compute_color_result()
        self.canvas.set_data(
            self._index,
            color_res,
            visible_mask=self._compute_visible_mask(),
            selected_mask=self._compute_selected_mask(),
            x_label=x_col,
            y_label=y_col,
            reset_bounds=reset_bounds,
        )
        self._refresh_counts()

    def _refresh_colors(self) -> None:
        if self._df is None or self._df.height == 0:
            return
        self.canvas.set_color_result(self._compute_color_result())

    def _refresh_counts(self) -> None:
        if self._df is None or self._df.height == 0:
            self.count_label.setText("0 cells")
            self.selection_label.setText("0 selected")
            return
        total = self._df.height
        vis_mask = self._compute_visible_mask()
        vis = int(np.count_nonzero(vis_mask))
        if vis < total:
            self.count_label.setText(f"{vis:,} / {total:,} cells")
        else:
            self.count_label.setText(f"{total:,} cells")
        sel_mask = self._compute_selected_mask()
        vis_sel = int(np.count_nonzero(sel_mask & vis_mask))
        hidden_sel = len(self._selected_uids) - vis_sel
        if hidden_sel > 0:
            self.selection_label.setText(f"{vis_sel:,} selected ({hidden_sel:,} hidden)")
        else:
            self.selection_label.setText(f"{vis_sel:,} selected")

    def _on_axes_ui_changed(self, _text: str) -> None:
        if self._updating_controls:
            return
        self._rebuild_plot(reset_bounds=True)
        self.axes_changed.emit(self.x_combo.currentText(), self.y_combo.currentText())

    def _on_color_ui_changed(self, _idx: int) -> None:
        if self._updating_controls:
            return
        self._refresh_colors()

    def _on_canvas_selection(self, hit_uids: list[int], op: str) -> None:
        cur = set(self._selected_uids)
        incoming = [int(u) for u in hit_uids if int(u) in self._uid_to_row]
        if op == "replace":
            new_list = list(dict.fromkeys(incoming))
        elif op == "add":
            new_list = list(self._selected_uids) + [u for u in incoming if u not in cur]
        elif op == "subtract":
            rem = set(incoming)
            new_list = [u for u in self._selected_uids if u not in rem]
        elif op == "toggle":
            new_set = set(cur)
            for u in incoming:
                if u in new_set:
                    new_set.remove(u)
                else:
                    new_set.add(u)
            new_list = [u for u in self._selected_uids if u in new_set] + [
                u for u in incoming if u in new_set and u not in cur
            ]
        else:
            new_list = incoming

        self._selected_uids = new_list
        self.canvas.set_selected_mask(self._compute_selected_mask())
        self._refresh_counts()
        self.selection_changed.emit(list(self._selected_uids))

    def _clear_selection_clicked(self) -> None:
        if not self._selected_uids:
            return
        self._selected_uids = []
        self.canvas.set_selected_mask(self._compute_selected_mask())
        self._refresh_counts()
        self.selection_changed.emit([])

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.canvas.keyPressEvent(event)
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: Any) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.canvas.keyReleaseEvent(event)
            return
        super().keyReleaseEvent(event)

    def _on_cursor_moved(self, text: str) -> None:
        self.coords_label.setText(text)
