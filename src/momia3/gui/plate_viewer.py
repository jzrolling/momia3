"""Non-modal interactive 96/384-well Plate Map Viewer (Task C).

Drives directly from ``Project.well_summary()`` and ``Project.fovs_in_well()``
without rescanning raw disk directories. Supports 4-level interactive drill-down:
``Plate -> Well -> FOV (P1..P12) -> CellSift Patch Heatmap``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import polars as pl
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .theme import Tokens, build_stylesheet

__all__ = [
    "PLATE_METRICS",
    "PlateViewerDialog",
    "infer_plate_dimensions",
    "metric_to_rgb",
]

# Metric key -> (display label, lower_is_better, format_kind, fixed_range | None)
PLATE_METRICS: dict[str, tuple[str, bool, str, tuple[float, float] | None]] = {
    "cellsift_mean_score": ("CellSift Mean Score", True, "score", (0.0, 1.0)),
    "cellsift_high_frac": ("HIGH Patch Fraction", False, "pct", (0.0, 1.0)),
    "cellsift_pass_frac": ("Pass Patch Fraction", False, "pct", (0.0, 1.0)),
    "cellsift_n_cells_kept": ("Cells Kept", False, "count", None),
    "cellsift_n_cells_raw": ("Cells Raw", False, "count", None),
}

_EMPTY_RGB = (26, 32, 44)
_PENDING_RGB = (51, 65, 85)


def infer_plate_dimensions(
    well_df: pl.DataFrame | None,
    plate_format: str | None = None,
) -> tuple[int, int, str]:
    """Infer ``(n_rows, n_cols, format_label)`` as 96-well (8×12) or 384-well (16×24)."""
    fmt = str(plate_format or "").strip().lower()
    is_384 = "384" in fmt
    if well_df is not None and well_df.height > 0:
        if "well_row" in well_df.columns:
            rows = [str(r).strip().upper() for r in well_df["well_row"].to_list() if r]
            if any(len(r) == 1 and r > "H" for r in rows):
                is_384 = True
        if "well_col" in well_df.columns:
            cols = [int(c) for c in well_df["well_col"].to_list() if c is not None]
            if any(c > 12 for c in cols):
                is_384 = True
    if is_384:
        return 16, 24, "384-well"
    return 8, 12, "96-well"


def _lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    u = float(np.clip(t, 0.0, 1.0))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * u)),
        int(round(c0[1] + (c1[1] - c0[1]) * u)),
        int(round(c0[2] + (c1[2] - c0[2]) * u)),
    )


def metric_to_rgb(
    value: float | None,
    metric: str,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> tuple[int, int, int]:
    """Map a well metric value to an RGB tuple matching intuitive QC semantics."""
    if value is None or not math.isfinite(float(value)):
        return _PENDING_RGB

    _, lower_is_better, fmt_kind, fixed_range = PLATE_METRICS.get(
        metric, ("Metric", False, "count", None)
    )
    lo, hi = fixed_range if fixed_range is not None else (float(vmin), float(vmax))
    span = max(hi - lo, 1e-9)
    t = float(np.clip((float(value) - lo) / span, 0.0, 1.0))

    if fmt_kind in ("score", "pct"):
        # Good = Green (#22c55e), Mid = Amber (#facc15), Poor = Red (#ef4444)
        good = (34, 197, 94)
        mid = (250, 204, 21)
        bad = (239, 68, 68)
        quality = (1.0 - t) if lower_is_better else t
        if quality >= 0.5:
            return _lerp_rgb(mid, good, (quality - 0.5) * 2.0)
        return _lerp_rgb(bad, mid, quality * 2.0)

    # Sequential count palette (deep slate-blue -> cyan-teal -> bright emerald-gold)
    c_low = (30, 58, 138)
    c_mid = (14, 165, 233)
    c_hi = (52, 211, 153)
    if t <= 0.5:
        return _lerp_rgb(c_low, c_mid, t * 2.0)
    return _lerp_rgb(c_mid, c_hi, (t - 0.5) * 2.0)


def _format_metric_short(value: float | None, metric: str) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    v = float(value)
    _, _, fmt_kind, _ = PLATE_METRICS.get(metric, ("", False, "count", None))
    if fmt_kind == "score":
        return f"{v:.2f}"
    if fmt_kind == "pct":
        return f"{v * 100.0:.0f}%"
    if v >= 10000:
        return f"{v / 1000.0:.0f}k"
    if v >= 1000:
        return f"{v / 1000.0:.1f}k"
    return f"{int(round(v))}"


class _ColorbarWidget(QWidget):
    """Compact horizontal gradient legend matching the active well-plate metric."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(26)
        self._metric = "cellsift_mean_score"
        self._vmin = 0.0
        self._vmax = 1.0

    def set_scale(self, metric: str, vmin: float, vmax: float) -> None:
        self._metric = metric
        self._vmin = float(vmin)
        self._vmax = float(vmax)
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        label_info = PLATE_METRICS.get(self._metric, ("Metric", False, "count", None))
        lo, hi = label_info[3] if label_info[3] is not None else (self._vmin, self._vmax)

        lo_txt = _format_metric_short(lo, self._metric)
        hi_txt = _format_metric_short(hi, self._metric)
        hint = " (lower = better)" if label_info[1] else " (higher = better)"

        font = QFont()
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(QColor("#cbd5e1"))
        p.drawText(QRectF(4, 0, 52, h), Qt.AlignVCenter | Qt.AlignLeft, lo_txt)

        bar_x = 58
        bar_w = max(80, min(260, w - 260))
        bar_rect = QRectF(bar_x, 7, bar_w, 12)
        grad = QLinearGradient(bar_rect.left(), 0, bar_rect.right(), 0)
        for step in range(9):
            frac = step / 8.0
            val = lo + frac * (hi - lo)
            r, g, b = metric_to_rgb(val, self._metric, lo, hi)
            grad.setColorAt(frac, QColor(r, g, b))
        p.setPen(QPen(QColor("#475569"), 1))
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(bar_rect, 4, 4)

        p.setPen(QColor("#cbd5e1"))
        p.drawText(
            QRectF(bar_x + bar_w + 8, 0, w - (bar_x + bar_w + 12), h),
            Qt.AlignVCenter | Qt.AlignLeft,
            f"{hi_txt}  ·  {label_info[0]}{hint}",
        )


class _PlateGridCanvas(QWidget):
    """Interactive QPainter well-plate heatmap (supports 96-well 8×12 & 384-well 16×24)."""

    well_hovered = Signal(object)  # dict | None
    well_clicked = Signal(str)  # well_id
    well_double_clicked = Signal(str)  # well_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(460, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._n_rows: int = 8
        self._n_cols: int = 12
        self._wells: dict[str, dict[str, Any]] = {}
        self._metric: str = "cellsift_mean_score"
        self._vmin: float = 0.0
        self._vmax: float = 1.0
        self._selected_well: str | None = None
        self._hovered_well: str | None = None
        self._well_rects: dict[str, QRectF] = {}

    def set_plate_data(
        self,
        *,
        n_rows: int,
        n_cols: int,
        wells_by_id: Mapping[str, Mapping[str, Any]],
        metric: str,
        vmin: float,
        vmax: float,
        selected_well: str | None = None,
    ) -> None:
        self._n_rows = int(n_rows)
        self._n_cols = int(n_cols)
        self._wells = {str(k): dict(v) for k, v in wells_by_id.items()}
        self._metric = str(metric)
        self._vmin = float(vmin)
        self._vmax = float(vmax)
        self._selected_well = selected_well
        self._hovered_well = None
        self.update()

    def set_selected_well(self, well_id: str | None) -> None:
        self._selected_well = well_id
        self.update()

    def _layout_grid(self) -> tuple[float, float, float, float, float]:
        w, h = max(100, self.width()), max(100, self.height())
        hdr_left = 28.0
        hdr_top = 24.0
        pad_r = 12.0
        pad_b = 12.0
        avail_w = max(40.0, w - hdr_left - pad_r)
        avail_h = max(40.0, h - hdr_top - pad_b)
        gap = 4.0 if self._n_cols <= 12 else 2.0
        cell_w = (avail_w - gap * (self._n_cols - 1)) / self._n_cols
        cell_h = (avail_h - gap * (self._n_rows - 1)) / self._n_rows
        side = max(8.0, min(cell_w, cell_h))
        total_w = side * self._n_cols + gap * (self._n_cols - 1)
        total_h = side * self._n_rows + gap * (self._n_rows - 1)
        ox = hdr_left + (avail_w - total_w) * 0.5
        oy = hdr_top + (avail_h - total_h) * 0.5
        return ox, oy, side, gap, hdr_top

    def well_at_pos(self, pos: QPointF) -> str | None:
        for wid, rect in self._well_rects.items():
            if rect.contains(pos):
                return wid
        return None

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#0d1117"))

        ox, oy, side, gap, _hdr_top = self._layout_grid()
        step = side + gap

        # Column headers (1..12 or 1..24)
        hdr_font = QFont()
        hdr_font.setPixelSize(11 if self._n_cols <= 12 else 9)
        hdr_font.setBold(True)
        p.setFont(hdr_font)
        p.setPen(QColor("#94a3b8"))
        for c in range(self._n_cols):
            cx = ox + c * step
            p.drawText(QRectF(cx, oy - 20, side, 18), Qt.AlignCenter, str(c + 1))

        # Row headers (A..H or A..P)
        for r in range(self._n_rows):
            ry = oy + r * step
            row_ch = chr(ord("A") + r)
            p.drawText(QRectF(ox - 24, ry, 20, side), Qt.AlignCenter, row_ch)

        self._well_rects.clear()
        radius = max(3.0, min(8.0, side * 0.20))

        id_font = QFont()
        id_font.setPixelSize(max(7, min(11, int(side * 0.24))))
        id_font.setBold(True)
        val_font = QFont()
        val_font.setPixelSize(max(7, min(10, int(side * 0.21))))

        for r in range(self._n_rows):
            row_ch = chr(ord("A") + r)
            ry = oy + r * step
            for c in range(self._n_cols):
                wid = f"{row_ch}{c + 1:02d}"
                cx = ox + c * step
                rect = QRectF(cx, ry, side, side)
                rec = self._wells.get(wid)

                if rec is None:
                    # Empty / unpopulated well (grayed out & non-selectable)
                    p.setBrush(QColor(*_EMPTY_RGB))
                    p.setPen(QPen(QColor("#1e293b"), 1))
                    p.drawRoundedRect(rect, radius, radius)
                    continue

                self._well_rects[wid] = rect
                val = rec.get(self._metric)
                rgb = metric_to_rgb(val, self._metric, self._vmin, self._vmax)
                bg = QColor(*rgb)
                p.setBrush(bg)

                if wid == self._selected_well:
                    p.setPen(QPen(QColor("#ffffff"), 2.6))
                elif wid == self._hovered_well:
                    p.setPen(QPen(QColor("#38bdf8"), 2.0))
                else:
                    p.setPen(QPen(QColor(15, 23, 42, 180), 1.0))
                p.drawRoundedRect(rect, radius, radius)

                # Contrast-aware text inside well cell
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                fg = QColor("#090d12") if lum > 150 else QColor("#f8fafc")
                p.setPen(fg)

                if side >= 36.0:
                    p.setFont(id_font)
                    p.drawText(
                        QRectF(cx, ry + side * 0.10, side, side * 0.42),
                        Qt.AlignCenter,
                        wid,
                    )
                    p.setFont(val_font)
                    p.drawText(
                        QRectF(cx, ry + side * 0.48, side, side * 0.42),
                        Qt.AlignCenter,
                        _format_metric_short(val, self._metric),
                    )
                elif side >= 20.0:
                    p.setFont(val_font)
                    p.drawText(rect, Qt.AlignCenter, wid)

    def mouseMoveEvent(self, event: Any) -> None:
        pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
        wid = self.well_at_pos(pos)
        if wid != self._hovered_well:
            self._hovered_well = wid
            self.setCursor(Qt.PointingHandCursor if wid is not None else Qt.ArrowCursor)
            self.well_hovered.emit(self._wells.get(wid) if wid is not None else None)
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hovered_well is not None:
            self._hovered_well = None
            self.setCursor(Qt.ArrowCursor)
            self.well_hovered.emit(None)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
            wid = self.well_at_pos(pos)
            if wid is not None:
                self._selected_well = wid
                self.well_clicked.emit(wid)
                self.update()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
            wid = self.well_at_pos(pos)
            if wid is not None:
                self._selected_well = wid
                self.well_double_clicked.emit(wid)
                self.update()
        super().mouseDoubleClickEvent(event)


class PlateViewerDialog(QDialog):
    """Non-modal 96/384-well interactive Plate Map navigator for ``momia3.Project``.

    Signals
    -------
    fov_load_requested(int)
        Emitted when user selects an FOV (or double-clicks a well) to load its
        full multi-channel image + saved ``derived.zarr`` labels into ``MainShell``.
    inspect_patch_heatmap_requested(int)
        Emitted when user clicks **Inspect Patch Heatmap** for the active FOV.
    well_selected(str, str)
        Emitted with ``(plate_id, well_id)`` when a well is selected.
    """

    fov_load_requested = Signal(int)
    inspect_patch_heatmap_requested = Signal(int)
    well_selected = Signal(str, str)

    def __init__(
        self,
        project: Any,
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("PlateViewerDialog")
        self.setWindowTitle("momia3 · Multi-Well Plate Map Navigator")
        self.setModal(False)
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowMinMaxButtonsHint
            | Qt.WindowCloseButtonHint
        )
        self.resize(self.tokens.px(1180), self.tokens.px(720))
        self.setStyleSheet(build_stylesheet(self.tokens))

        self._project = project
        self._plates: list[dict[str, Any]] = []
        self._active_plate_id: str | None = None
        self._plate_well_df: pl.DataFrame | None = None
        self._wells_by_id: dict[str, dict[str, Any]] = {}
        self._selected_well_id: str | None = None
        self._well_fov_rows: list[dict[str, Any]] = []
        self._selected_fov_id: int | None = None
        self._active_metric: str = "cellsift_mean_score"
        self._plate_dims: tuple[int, int, str] = (8, 12, "96-well")

        self._build_ui()
        self.set_project(project)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Top bar: plate selector, coloring metric, format chip, aggregate stats
        top = QFrame()
        top.setProperty("role", "strip")
        tl = QHBoxLayout(top)
        tl.setContentsMargins(10, 6, 10, 6)
        tl.setSpacing(10)

        tl.addWidget(QLabel("Plate:"))
        self.plate_combo = QComboBox()
        self.plate_combo.setObjectName("PlateSelectorCombo")
        self.plate_combo.setMinimumWidth(160)
        self.plate_combo.currentIndexChanged.connect(self._on_plate_combo_changed)
        tl.addWidget(self.plate_combo)

        tl.addWidget(QLabel("Color by:"))
        self.metric_combo = QComboBox()
        self.metric_combo.setObjectName("PlateMetricCombo")
        self.metric_combo.setMinimumWidth(175)
        for key, (label, _low_good, _fmt, _rng) in PLATE_METRICS.items():
            self.metric_combo.addItem(label, key)
        self.metric_combo.currentIndexChanged.connect(self._on_metric_combo_changed)
        tl.addWidget(self.metric_combo)

        self.format_badge = QLabel("96-well")
        self.format_badge.setObjectName("PlateFormatBadge")
        self.format_badge.setProperty("role", "chip")
        tl.addWidget(self.format_badge)

        self.plate_summary_label = QLabel("No plate loaded.")
        self.plate_summary_label.setProperty("role", "dim")
        tl.addWidget(self.plate_summary_label, 1)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("PlateRefreshButton")
        self.refresh_button.clicked.connect(self.reload_from_project)
        tl.addWidget(self.refresh_button)

        root.addWidget(top)

        # Main splitter: Left = Plate heatmap grid + colorbar; Right = Well FOV drill-down
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_host = QWidget()
        ll = QVBoxLayout(left_host)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)

        self.plate_grid = _PlateGridCanvas(left_host)
        self.plate_grid.well_hovered.connect(self._on_well_hovered)
        self.plate_grid.well_clicked.connect(self._on_well_clicked)
        self.plate_grid.well_double_clicked.connect(self._on_well_double_clicked)
        ll.addWidget(self.plate_grid, 1)

        self.colorbar = _ColorbarWidget(left_host)
        ll.addWidget(self.colorbar)

        self.hover_status_label = QLabel(
            "Hover a well for QC metrics · Click to list FOVs · Double-click to load best FOV"
        )
        self.hover_status_label.setProperty("role", "dim")
        ll.addWidget(self.hover_status_label)
        splitter.addWidget(left_host)

        # Right pane: Selected well summary + FOV table + quick actions
        right_host = QFrame()
        right_host.setProperty("role", "panel")
        right_host.setMinimumWidth(self.tokens.px(390))
        rl = QVBoxLayout(right_host)
        rl.setContentsMargins(10, 10, 10, 10)
        rl.setSpacing(8)

        self.well_title_label = QLabel("Select a well")
        self.well_title_label.setProperty("role", "title")
        rl.addWidget(self.well_title_label)

        self.well_stats_label = QLabel("Click any populated well on the left to inspect its FOVs.")
        self.well_stats_label.setProperty("role", "dim")
        self.well_stats_label.setWordWrap(True)
        rl.addWidget(self.well_stats_label)

        self.fov_table = QTableWidget(0, 7)
        self.fov_table.setObjectName("WellFovTable")
        self.fov_table.setHorizontalHeaderLabels(
            ["Site", "FOV", "Score", "HIGH%", "Pass%", "Kept", "Status"]
        )
        self.fov_table.verticalHeader().setVisible(False)
        self.fov_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.fov_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.fov_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.fov_table.setAlternatingRowColors(True)
        hdr = self.fov_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setStretchLastSection(True)
        self.fov_table.cellClicked.connect(self._on_fov_row_clicked)
        self.fov_table.cellDoubleClicked.connect(self._on_fov_row_clicked)
        rl.addWidget(self.fov_table, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.load_fov_button = QPushButton("Load FOV in Canvas")
        self.load_fov_button.setObjectName("PlateLoadFovButton")
        self.load_fov_button.setEnabled(False)
        self.load_fov_button.clicked.connect(self._on_load_fov_button_clicked)
        btn_row.addWidget(self.load_fov_button, 1)

        self.inspect_patch_button = QPushButton("Inspect Patch Heatmap")
        self.inspect_patch_button.setObjectName("PlateInspectPatchButton")
        self.inspect_patch_button.setProperty("variant", "primary")
        self.inspect_patch_button.setEnabled(False)
        self.inspect_patch_button.setToolTip(
            "Load the selected FOV (if needed) and open CellSiftPatchInspector"
        )
        self.inspect_patch_button.clicked.connect(self._on_inspect_patch_clicked)
        btn_row.addWidget(self.inspect_patch_button, 1)
        rl.addLayout(btn_row)

        splitter.addWidget(right_host)
        splitter.setSizes([self.tokens.px(730), self.tokens.px(430)])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

    def set_project(self, project: Any) -> None:
        """Bind a ``momia3.Project`` and populate the plate selector & active plate grid."""
        self._project = project
        self.reload_from_project()

    def reload_from_project(self) -> None:
        """Refresh plate list and well metrics directly from ``Project.well_summary()``."""
        if self._project is None:
            return
        prev_plate = self._active_plate_id
        self._plates = self._project.list_plates()

        self.plate_combo.blockSignals(True)
        self.plate_combo.clear()
        for info in self._plates:
            pid = str(info["plate_id"])
            pdir = str(info.get("plate_dir") or "")
            label = f"{pid} ({pdir}) · {info['n_wells']}w / {info['n_fovs']} FOVs" if (pdir and pdir != pid) else f"{pid} · {info['n_wells']}w / {info['n_fovs']} FOVs"
            self.plate_combo.addItem(label, pid)

        target_idx = 0
        if prev_plate is not None:
            idx = self.plate_combo.findData(prev_plate)
            if idx >= 0:
                target_idx = idx
        if self.plate_combo.count() > 0:
            self.plate_combo.setCurrentIndex(target_idx)
        self.plate_combo.blockSignals(False)

        if self._plates:
            self.setWindowTitle(
                f"momia3 · Plate Map — {self._project.name} ({len(self._plates)} plate(s))"
            )
            self.select_plate(str(self.plate_combo.currentData()))
        else:
            self._active_plate_id = None
            self._wells_by_id = {}
            self.plate_summary_label.setText("No well metadata found in this Project.")
            self.plate_grid.set_plate_data(
                n_rows=8,
                n_cols=12,
                wells_by_id={},
                metric=self._active_metric,
                vmin=0.0,
                vmax=1.0,
            )

    def plate_ids(self) -> list[str]:
        return [str(p["plate_id"]) for p in self._plates]

    def select_plate(self, plate_id: str) -> None:
        """Switch the displayed plate using ``Project.well_summary(plate_id)``."""
        if self._project is None:
            return
        self._active_plate_id = str(plate_id)
        idx = self.plate_combo.findData(self._active_plate_id)
        if idx >= 0 and self.plate_combo.currentIndex() != idx:
            self.plate_combo.blockSignals(True)
            self.plate_combo.setCurrentIndex(idx)
            self.plate_combo.blockSignals(False)

        well_df = self._project.well_summary(plate_id=self._active_plate_id)
        self._plate_well_df = well_df
        plate_meta = next((p for p in self._plates if str(p["plate_id"]) == self._active_plate_id), {})
        n_rows, n_cols, fmt_label = infer_plate_dimensions(
            well_df, plate_format=plate_meta.get("plate_format")
        )
        self._plate_dims = (n_rows, n_cols, fmt_label)
        self.format_badge.setText(f"{fmt_label} ({n_rows}×{n_cols})")

        self._wells_by_id = {
            str(r["well_id"]): dict(r) for r in well_df.iter_rows(named=True)
        }
        self._update_plate_summary_header(well_df)
        self._refresh_plate_grid()

        # Preserve selected well if present on new plate, else select first well
        if self._selected_well_id not in self._wells_by_id:
            self._selected_well_id = (
                sorted(self._wells_by_id.keys())[0] if self._wells_by_id else None
            )
        if self._selected_well_id is not None:
            self.select_well(self._selected_well_id, load_best=False)
        else:
            self._clear_fov_panel()

    def set_metric(self, metric_key: str) -> None:
        """Switch heatmap coloring metric (e.g. ``cellsift_mean_score``, ``cellsift_n_cells_kept``)."""
        if metric_key not in PLATE_METRICS:
            raise ValueError(f"Unknown plate metric {metric_key!r}; expected one of {list(PLATE_METRICS)}")
        self._active_metric = metric_key
        idx = self.metric_combo.findData(metric_key)
        if idx >= 0 and self.metric_combo.currentIndex() != idx:
            self.metric_combo.blockSignals(True)
            self.metric_combo.setCurrentIndex(idx)
            self.metric_combo.blockSignals(False)
        self._refresh_plate_grid()

    def _update_plate_summary_header(self, well_df: pl.DataFrame) -> None:
        if well_df.height == 0:
            self.plate_summary_label.setText(f"{self._active_plate_id} · 0 wells")
            return
        n_wells = int(well_df.height)
        n_fovs = int(well_df["n_fovs"].sum())
        n_done = int(well_df["n_fovs_done"].sum())
        scores = [
            float(v)
            for v in well_df["cellsift_mean_score"].to_list()
            if v is not None and math.isfinite(float(v))
        ]
        kepts = [
            int(v)
            for v in well_df["cellsift_n_cells_kept"].to_list()
            if v is not None
        ]
        sc_txt = f"Mean {np.mean(scores):.3f}" if scores else "Pending"
        kept_txt = f"Kept {sum(kepts):,} cells" if kepts else "0 cells"
        self.plate_summary_label.setText(
            f"{n_wells} wells · {n_done}/{n_fovs} FOVs done · {sc_txt} · {kept_txt}"
        )

    def _refresh_plate_grid(self) -> None:
        vals = [
            float(rec[self._active_metric])
            for rec in self._wells_by_id.values()
            if rec.get(self._active_metric) is not None
            and math.isfinite(float(rec[self._active_metric]))
        ]
        fixed = PLATE_METRICS[self._active_metric][3]
        if fixed is not None:
            vmin, vmax = fixed
        elif vals:
            vmin, vmax = 0.0, max(float(max(vals)), 1.0)
        else:
            vmin, vmax = 0.0, 1.0

        n_rows, n_cols, _ = self._plate_dims
        self.plate_grid.set_plate_data(
            n_rows=n_rows,
            n_cols=n_cols,
            wells_by_id=self._wells_by_id,
            metric=self._active_metric,
            vmin=vmin,
            vmax=vmax,
            selected_well=self._selected_well_id,
        )
        self.colorbar.set_scale(self._active_metric, vmin, vmax)

    def _pick_best_fov_id(self, fov_rows: list[dict[str, Any]]) -> int | None:
        if not fov_rows:
            return None
        scored = [
            r
            for r in fov_rows
            if r.get("cellsift_mean_score") is not None
            and math.isfinite(float(r["cellsift_mean_score"]))
        ]
        if scored:
            best = min(scored, key=lambda r: float(r["cellsift_mean_score"]))
            return int(best["fov_id"])
        return int(fov_rows[0]["fov_id"])

    def select_well(self, well_id: str, *, load_best: bool = False) -> list[dict[str, Any]]:
        """Select a well on the active plate, list its FOVs, and optionally load its best FOV."""
        if self._project is None or self._active_plate_id is None:
            return []
        wid = str(well_id).strip().upper()
        self._selected_well_id = wid
        self.plate_grid.set_selected_well(wid)

        fovs_df = self._project.fovs_in_well(self._active_plate_id, wid)
        self._well_fov_rows = fovs_df.to_dicts() if fovs_df.height > 0 else []

        rec = self._wells_by_id.get(wid)
        if rec is not None:
            sc = rec.get("cellsift_mean_score")
            sc_s = f"{float(sc):.3f}" if (sc is not None and math.isfinite(float(sc))) else "—"
            hi = rec.get("cellsift_high_frac")
            hi_s = f"{float(hi)*100:.1f}%" if (hi is not None and math.isfinite(float(hi))) else "—"
            kept = rec.get("cellsift_n_cells_kept")
            kept_s = f"{int(kept):,}" if kept is not None else "—"
            self.well_title_label.setText(f"{self._active_plate_id} · Well {wid}")
            self.well_stats_label.setText(
                f"{rec['n_fovs_done']}/{rec['n_fovs']} FOVs · Score {sc_s} · "
                f"HIGH {hi_s} · Kept {kept_s} cells · Status: {rec['qc_status']}"
            )
        else:
            self.well_title_label.setText(f"{self._active_plate_id} · Well {wid}")
            self.well_stats_label.setText(f"{len(self._well_fov_rows)} FOV(s)")

        self._populate_fov_table(self._well_fov_rows)
        self.well_selected.emit(self._active_plate_id, wid)

        if load_best:
            best_fid = self._pick_best_fov_id(self._well_fov_rows)
            if best_fid is not None:
                self.select_fov(best_fid, emit_load=True)
        return self._well_fov_rows

    def _populate_fov_table(self, rows: list[dict[str, Any]]) -> None:
        self.fov_table.setRowCount(len(rows))
        self._selected_fov_id = None
        for idx, r in enumerate(rows):
            fiw = r.get("fov_in_well")
            site_lbl = f"P{int(fiw)}" if fiw is not None else f"#{idx + 1}"
            fid = int(r["fov_id"])
            sc = r.get("cellsift_mean_score")
            sc_s = f"{float(sc):.3f}" if (sc is not None and math.isfinite(float(sc))) else "—"
            hi = r.get("cellsift_high_frac")
            hi_s = f"{float(hi)*100:.0f}%" if (hi is not None and math.isfinite(float(hi))) else "—"
            pa = r.get("cellsift_pass_frac")
            pa_s = f"{float(pa)*100:.0f}%" if (pa is not None and math.isfinite(float(pa))) else "—"
            kept = r.get("cellsift_n_cells_kept")
            kept_s = f"{int(kept)}" if kept is not None else "—"
            status_s = str(r.get("qc_status") or "pending")

            for col_i, txt in enumerate((site_lbl, str(fid), sc_s, hi_s, pa_s, kept_s, status_s)):
                item = QTableWidgetItem(txt)
                item.setData(Qt.UserRole, fid)
                if col_i in (1, 2, 3, 4, 5):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.fov_table.setItem(idx, col_i, item)

        has_rows = len(rows) > 0
        self.load_fov_button.setEnabled(has_rows)
        self.inspect_patch_button.setEnabled(has_rows)
        if has_rows:
            best_fid = self._pick_best_fov_id(rows)
            self._selected_fov_id = best_fid
            for idx, r in enumerate(rows):
                if int(r["fov_id"]) == best_fid:
                    self.fov_table.selectRow(idx)
                    break

    def _clear_fov_panel(self) -> None:
        self._well_fov_rows = []
        self._selected_fov_id = None
        self.fov_table.setRowCount(0)
        self.load_fov_button.setEnabled(False)
        self.inspect_patch_button.setEnabled(False)
        self.well_title_label.setText("No wells")
        self.well_stats_label.setText("")

    def select_fov(self, fov_id: int, *, emit_load: bool = True) -> None:
        """Highlight ``fov_id`` in the well table and optionally emit ``fov_load_requested``."""
        fid = int(fov_id)
        self._selected_fov_id = fid
        for idx, r in enumerate(self._well_fov_rows):
            if int(r["fov_id"]) == fid:
                self.fov_table.selectRow(idx)
                break
        self.load_fov_button.setEnabled(True)
        self.inspect_patch_button.setEnabled(True)
        if emit_load:
            self.fov_load_requested.emit(fid)

    def _on_plate_combo_changed(self, idx: int) -> None:
        if idx < 0:
            return
        pid = self.plate_combo.itemData(idx)
        if pid is not None:
            self.select_plate(str(pid))

    def _on_metric_combo_changed(self, idx: int) -> None:
        if idx < 0:
            return
        key = self.metric_combo.itemData(idx)
        if key is not None:
            self.set_metric(str(key))

    def _on_well_hovered(self, rec: dict[str, Any] | None) -> None:
        if rec is None:
            self.hover_status_label.setText(
                "Hover a well for QC metrics · Click to list FOVs · Double-click to load best FOV"
            )
            return
        sc = rec.get("cellsift_mean_score")
        sc_s = f"{float(sc):.3f}" if (sc is not None and math.isfinite(float(sc))) else "—"
        hi = rec.get("cellsift_high_frac")
        hi_s = f"{float(hi)*100:.1f}%" if (hi is not None and math.isfinite(float(hi))) else "—"
        pa = rec.get("cellsift_pass_frac")
        pa_s = f"{float(pa)*100:.1f}%" if (pa is not None and math.isfinite(float(pa))) else "—"
        kept = rec.get("cellsift_n_cells_kept")
        kept_s = f"{int(kept):,}" if kept is not None else "—"
        self.hover_status_label.setText(
            f"Well {rec['well_id']} · {rec['n_fovs_done']}/{rec['n_fovs']} FOVs · "
            f"Score {sc_s} · HIGH {hi_s} · Pass {pa_s} · Kept {kept_s} · {rec['qc_status']}"
        )

    def _on_well_clicked(self, well_id: str) -> None:
        self.select_well(well_id, load_best=False)

    def _on_well_double_clicked(self, well_id: str) -> None:
        self.select_well(well_id, load_best=True)

    def _on_fov_row_clicked(self, row_idx: int, _col_idx: int) -> None:
        if 0 <= row_idx < len(self._well_fov_rows):
            fid = int(self._well_fov_rows[row_idx]["fov_id"])
            self.select_fov(fid, emit_load=True)

    def _on_load_fov_button_clicked(self) -> None:
        if self._selected_fov_id is not None:
            self.fov_load_requested.emit(int(self._selected_fov_id))

    def _on_inspect_patch_clicked(self) -> None:
        if self._selected_fov_id is not None:
            self.inspect_patch_heatmap_requested.emit(int(self._selected_fov_id))
