"""Paginated single-cell thumbnail montage gallery with lazy cropping and batch QC.

Renders single-cell crops on demand (one page at a time) via a bounded
``QThreadPool`` + ``gen_id`` cancellation pattern (matching ``StageMapWidget``),
reusing ``LabelBBoxCache`` and ``GalleryFrameProvider`` so selecting thousands
of cells never spikes memory.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

import numpy as np
import polars as pl
from qtpy.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, Signal
from qtpy.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..analytics.gallery import (
    CellCropResult,
    GalleryFrameProvider,
    GalleryPage,
    GalleryQuery,
    QcFilter,
    QcFlag,
    discover_sort_columns,
    ensure_cell_gallery_table,
    query_gallery_page,
)
from .theme import Tokens, build_stylesheet

__all__ = ["CellGalleryWidget", "CellTileCard"]

TILE_SIZE_PX = 108
PAGE_SIZES = (16, 36, 64, 100)


def _rgb_to_qimage(rgb: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        return QImage()
    h, w, _ = arr.shape
    fmt = getattr(QImage, "Format_RGB888", QImage.Format.Format_RGB888)
    return QImage(arr.data, w, h, w * 3, fmt).copy()


class _CropSignals(QObject):
    batch_ready = Signal(int, list)  # (gen_id, list[tuple[int, CellCropResult]])
    finished = Signal(int, int)  # (gen_id, total_crops)


class _PageCropWorker(QRunnable):
    """Background worker cropping one gallery page in parallel across FOVs with progressive streaming."""

    def __init__(
        self,
        gen_id: int,
        provider: GalleryFrameProvider,
        rows: list[dict[str, Any]],
        *,
        pad_px: int,
        display_mode: Literal["channel", "composite"],
        channel_name: str | None,
        include_outline: bool,
        sort_column: str | None,
        cancel_check: Any = None,
        max_workers: int = 6,
        batch_size: int = 6,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.gen_id = int(gen_id)
        self.provider = provider
        self.rows = rows
        self.pad_px = int(pad_px)
        self.display_mode = display_mode
        self.channel_name = channel_name
        self.include_outline = bool(include_outline)
        self.sort_column = sort_column
        self.cancel_check = cancel_check
        self.max_workers = int(max_workers)
        self.batch_size = int(batch_size)
        self.signals = _CropSignals()

    def run(self) -> None:
        total = 0

        def _emit_batch(batch: list[tuple[int, CellCropResult]]) -> None:
            nonlocal total
            total += len(batch)
            try:
                self.signals.batch_ready.emit(self.gen_id, batch)
            except RuntimeError:
                pass

        try:
            self.provider.crop_page_progressive(
                self.rows,
                pad_px=self.pad_px,
                square=True,
                display_mode=self.display_mode,
                channel_name=self.channel_name,
                include_outline=self.include_outline,
                sort_column=self.sort_column,
                max_workers=self.max_workers,
                batch_size=self.batch_size,
                cancel_check=self.cancel_check,
                on_batch=_emit_batch,
            )
        finally:
            try:
                self.signals.finished.emit(self.gen_id, total)
            except RuntimeError:
                pass


class _GalleryGridHost(QWidget):
    """Grid viewport container emitting ``blank_clicked`` on empty-area clicks."""

    blank_clicked = Signal()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            self.blank_clicked.emit()
        super().mousePressEvent(event)


class CellTileCard(QFrame):
    """Single-cell thumbnail card with optional vector outline & QC badge."""

    clicked = Signal(object, object)  # (CellCropResult, Qt.KeyboardModifiers)
    qc_requested = Signal(int, str)  # (cell_uid, flag)
    focus_requested = Signal(object)  # CellCropResult

    def __init__(
        self,
        crop: CellCropResult,
        tokens: Tokens,
        *,
        show_outline: bool = True,
        selected: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.crop = crop
        self.tokens = tokens
        self._show_outline = bool(show_outline)
        self._selected = bool(selected)
        self._qc_flag = str(crop.qc_flag or "valid")
        self._qimage = _rgb_to_qimage(crop.image_rgb)
        self._hovered = False

        self.setObjectName("CellTileCard")
        self.setProperty("selected", self._selected)
        self.setCursor(Qt.PointingHandCursor)
        w = tokens.px(TILE_SIZE_PX)
        h = tokens.px(TILE_SIZE_PX + 24)
        self.setFixedSize(w, h)
        self.setMouseTracking(True)
        self._update_tooltip()

    @property
    def cell_uid(self) -> int:
        return int(self.crop.cell_uid)

    @property
    def qc_flag(self) -> str:
        return self._qc_flag

    def set_tokens(self, tokens: Tokens) -> None:
        self.tokens = tokens
        w = tokens.px(TILE_SIZE_PX)
        h = tokens.px(TILE_SIZE_PX + 24)
        self.setFixedSize(w, h)
        self.update()

    def set_selected(self, selected: bool) -> None:
        target = bool(selected)
        if self._selected != target:
            self._selected = target
            self.setProperty("selected", target)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def set_qc_flag(self, flag: str) -> None:
        norm = str(flag or "valid")
        if self._qc_flag != norm:
            self._qc_flag = norm
            self._update_tooltip()
            self.update()

    def set_show_outline(self, show: bool) -> None:
        if self._show_outline != bool(show):
            self._show_outline = bool(show)
            self.update()

    def _update_tooltip(self) -> None:
        c = self.crop
        lines = [
            f"Cell #{c.label} · FOV {c.fov_id} · Frame {c.frame}",
            f"QC: {self._qc_flag}",
        ]
        if c.sort_column and c.sort_value is not None:
            lines.append(f"{c.sort_column}: {c.sort_value}")
        lines.append("Click to focus in main canvas · Right-click to tag QC")
        self.setToolTip("\n".join(lines))

    def enterEvent(self, event: Any) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.crop, event.modifiers())
            event.accept()
            return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event: Any) -> None:
        menu = QMenu(self)
        menu.addAction("Focus in Main Canvas", lambda: self.focus_requested.emit(self.crop))
        menu.addSeparator()
        menu.addAction("Mark as Artifact", lambda: self.qc_requested.emit(self.cell_uid, "artifact"))
        menu.addAction("Mark as Exclude", lambda: self.qc_requested.emit(self.cell_uid, "exclude"))
        menu.addAction("Restore Valid", lambda: self.qc_requested.emit(self.cell_uid, "valid"))
        menu.exec(event.globalPos())

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        p = self.tokens.palette

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        bg = QColor(p.accent_soft if self._selected else p.card_bg)
        if self._selected:
            border_col = QColor(p.overlay_selection)
            border_w = 2.0
        elif self._qc_flag == "artifact":
            border_col = QColor(p.danger)
            border_w = 1.6
        elif self._qc_flag == "exclude":
            border_col = QColor(p.warning)
            border_w = 1.6
        elif self._hovered:
            border_col = QColor(p.accent)
            border_w = 1.4
        else:
            border_col = QColor(p.border)
            border_w = 1.0

        painter.setBrush(bg)
        painter.setPen(QPen(border_col, border_w))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        # Thumbnail image area
        pad = 5.0
        footer_h = 20.0
        img_rect = QRectF(pad, pad, self.width() - 2 * pad, self.height() - footer_h - pad - 2.0)
        painter.setBrush(QColor(p.viewer_bg))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(img_rect, 4.0, 4.0)

        if not self._qimage.isNull():
            iw = max(1, self._qimage.width())
            ih = max(1, self._qimage.height())
            scale = min(img_rect.width() / iw, img_rect.height() / ih)
            dw, dh = iw * scale, ih * scale
            dx = img_rect.x() + (img_rect.width() - dw) * 0.5
            dy = img_rect.y() + (img_rect.height() - dh) * 0.5
            draw_rect = QRectF(dx, dy, dw, dh)
            painter.save()
            painter.setClipRect(img_rect)
            painter.drawImage(draw_rect, self._qimage)

            # Optional vector cell outline overlay
            outline = self.crop.outline_local_yx
            if self._show_outline and outline is not None and len(outline) >= 3:
                poly = QPolygonF(
                    [QPointF(dx + float(pt[1]) * scale, dy + float(pt[0]) * scale) for pt in outline]
                )
                out_col = QColor(p.overlay_selection if self._selected else p.overlay_roi)
                out_col.setAlpha(210)
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(out_col, 1.3))
                painter.drawPolygon(poly)

            # Dim overlay on excluded / artifact thumbnails
            if self._qc_flag != "valid":
                veil = QColor(p.bg)
                veil.setAlpha(110)
                painter.fillRect(img_rect, veil)
            painter.restore()

        # QC badge pill in top-right corner
        if self._qc_flag != "valid":
            tag = "ART" if self._qc_flag == "artifact" else "EXCL"
            badge_col = QColor(p.danger if self._qc_flag == "artifact" else p.warning)
            badge_rect = QRectF(img_rect.right() - 34.0, img_rect.top() + 3.0, 31.0, 14.0)
            painter.setBrush(badge_col)
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(badge_rect, 3.0, 3.0)
            bf = QFont(self.font())
            bf.setPixelSize(9)
            bf.setBold(True)
            painter.setFont(bf)
            painter.setPen(QColor("#0b0f17"))
            painter.drawText(badge_rect, Qt.AlignCenter, tag)

        # Caption footer
        footer_rect = QRectF(5.0, self.height() - footer_h, self.width() - 10.0, footer_h - 2.0)
        cf = QFont(self.font())
        cf.setPixelSize(max(9, round(self.tokens.size("xs"))))
        cf.setBold(self._selected)
        painter.setFont(cf)
        painter.setPen(QColor(p.text if self._qc_flag == "valid" else p.text_dim))
        txt = self.crop.caption
        if len(txt) > 16:
            txt = txt[:15] + "…"
        painter.drawText(footer_rect, Qt.AlignCenter, txt)


class CellGalleryWidget(QWidget):
    """Paginated single-cell thumbnail gallery with sort, channel/outline toggles & batch QC."""

    cell_focus_requested = Signal(int, int, int, object)  # (fov_id, frame, label, bbox_yx)
    tile_selection_changed = Signal(list)  # list[int] cell_uids selected inside gallery
    qc_action_requested = Signal(list, str)  # (cell_uids, flag)
    qc_undo_requested = Signal()
    qc_redo_requested = Signal()
    qc_save_requested = Signal()
    qc_filter_changed = Signal(str)

    def __init__(
        self,
        tokens: Tokens | None = None,
        *,
        sync_crop: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("CellGalleryWidget")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(build_stylesheet(self.tokens))

        self._df: pl.DataFrame | None = None
        self._provider = GalleryFrameProvider()
        self._brushed_uids: list[int] | None = None  # None = show all cells
        self._tile_selected_uids: list[int] = []
        self._page_idx: int = 0
        self._page_size: int = 36
        self._descending: bool = True
        self._qc_filter: QcFilter = "all"
        self._last_page: GalleryPage | None = None
        self._slot_crops: dict[int, CellCropResult] = {}
        self._crops: list[CellCropResult] = []
        self._tiles: dict[int, CellTileCard] = {}
        self._grid_cols: int = 4

        self._sync_crop = bool(sync_crop)
        self._gen_id = 0
        self._disposed = False
        self._workers: dict[int, _PageCropWorker] = {}
        self._updating_controls = False

        self.setFocusPolicy(Qt.ClickFocus)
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

        # Row 1: Sort + Channel/Composite + Outline + Padding
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(self.tokens.space(0.45))

        lbl_sort = QLabel("Sort")
        lbl_sort.setProperty("role", "dim")
        ctrl_row.addWidget(lbl_sort)
        self.sort_combo = QComboBox()
        self.sort_combo.setObjectName("GallerySortCombo")
        self.sort_combo.setMinimumWidth(self.tokens.px(88))
        self.sort_combo.currentTextChanged.connect(self._on_sort_changed)
        ctrl_row.addWidget(self.sort_combo, 1)

        self.sort_dir_btn = QToolButton()
        self.sort_dir_btn.setObjectName("OverlayPill")
        self.sort_dir_btn.setText("↓")
        self.sort_dir_btn.setToolTip("Toggle descending / ascending sort order")
        self.sort_dir_btn.setFocusPolicy(Qt.NoFocus)
        self.sort_dir_btn.clicked.connect(self._toggle_sort_dir)
        ctrl_row.addWidget(self.sort_dir_btn)

        lbl_ch = QLabel("Ch")
        lbl_ch.setProperty("role", "dim")
        ctrl_row.addWidget(lbl_ch)
        self.channel_combo = QComboBox()
        self.channel_combo.setObjectName("GalleryChannelCombo")
        self.channel_combo.setMinimumWidth(self.tokens.px(82))
        self.channel_combo.currentIndexChanged.connect(self._on_display_changed)
        ctrl_row.addWidget(self.channel_combo, 1)

        self.outline_check = QCheckBox("Outline")
        self.outline_check.setObjectName("GalleryOutlineCheck")
        self.outline_check.setChecked(True)
        self.outline_check.toggled.connect(self._on_outline_toggled)
        ctrl_row.addWidget(self.outline_check)

        lbl_pad = QLabel("Pad")
        lbl_pad.setProperty("role", "dim")
        ctrl_row.addWidget(lbl_pad)
        self.pad_spin = QSpinBox()
        self.pad_spin.setObjectName("GalleryPadSpin")
        self.pad_spin.setRange(0, 32)
        self.pad_spin.setValue(8)
        self.pad_spin.setFixedWidth(self.tokens.px(48))
        self.pad_spin.setToolTip("Crop border padding in pixels")
        self.pad_spin.valueChanged.connect(lambda _v: self.refresh_page())
        ctrl_row.addWidget(self.pad_spin)

        root.addLayout(ctrl_row)

        # Row 2: QC Filter + Batch QC action buttons
        qc_row = QHBoxLayout()
        qc_row.setSpacing(self.tokens.space(0.4))

        self.filter_combo = QComboBox()
        self.filter_combo.setObjectName("GalleryFilterCombo")
        self.filter_combo.addItem("All QC", "all")
        self.filter_combo.addItem("Valid only", "valid_only")
        self.filter_combo.addItem("Artifact only", "artifact_only")
        self.filter_combo.addItem("Exclude only", "exclude_only")
        self.filter_combo.currentIndexChanged.connect(self._on_filter_ui_changed)
        qc_row.addWidget(self.filter_combo)

        self.mark_artifact_btn = QPushButton("Artifact")
        self.mark_artifact_btn.setObjectName("GalleryMarkArtifactBtn")
        self.mark_artifact_btn.setToolTip("Mark selected gallery tile(s) or brushed cells as artifact")
        self.mark_artifact_btn.clicked.connect(lambda: self._emit_qc("artifact"))
        qc_row.addWidget(self.mark_artifact_btn)

        self.mark_exclude_btn = QPushButton("Exclude")
        self.mark_exclude_btn.setObjectName("GalleryMarkExcludeBtn")
        self.mark_exclude_btn.setToolTip("Mark selected gallery tile(s) or brushed cells as exclude")
        self.mark_exclude_btn.clicked.connect(lambda: self._emit_qc("exclude"))
        qc_row.addWidget(self.mark_exclude_btn)

        self.mark_valid_btn = QPushButton("Valid")
        self.mark_valid_btn.setObjectName("GalleryMarkValidBtn")
        self.mark_valid_btn.setProperty("variant", "ghost")
        self.mark_valid_btn.setToolTip("Restore selected gallery tile(s) or brushed cells to valid")
        self.mark_valid_btn.clicked.connect(lambda: self._emit_qc("valid"))
        qc_row.addWidget(self.mark_valid_btn)

        self.all_brushed_btn = QToolButton()
        self.all_brushed_btn.setObjectName("GallerySelectAllBrushedBtn")
        self.all_brushed_btn.setProperty("role", "auto")
        self.all_brushed_btn.setText("All Brushed")
        self.all_brushed_btn.setToolTip("Clear single-card selection and switch QC buttons back to all brushed cells (Esc)")
        self.all_brushed_btn.setFocusPolicy(Qt.NoFocus)
        self.all_brushed_btn.setVisible(False)
        self.all_brushed_btn.clicked.connect(self.clear_tile_selection)
        qc_row.addWidget(self.all_brushed_btn)

        self.undo_qc_btn = QPushButton("Undo")
        self.undo_qc_btn.setObjectName("GalleryUndoQcBtn")
        self.undo_qc_btn.setProperty("variant", "ghost")
        self.undo_qc_btn.setEnabled(False)
        self.undo_qc_btn.clicked.connect(self.qc_undo_requested.emit)
        qc_row.addWidget(self.undo_qc_btn)

        self.redo_qc_btn = QPushButton("Redo")
        self.redo_qc_btn.setObjectName("GalleryRedoQcBtn")
        self.redo_qc_btn.setProperty("variant", "ghost")
        self.redo_qc_btn.setEnabled(False)
        self.redo_qc_btn.clicked.connect(self.qc_redo_requested.emit)
        qc_row.addWidget(self.redo_qc_btn)

        qc_row.addStretch(1)

        self.save_qc_btn = QPushButton("Save QC")
        self.save_qc_btn.setObjectName("GallerySaveQcBtn")
        self.save_qc_btn.setProperty("variant", "primary")
        self.save_qc_btn.setToolTip("Persist qc_flag/is_artifact/include to Project tables (never modifies raw images)")
        self.save_qc_btn.setEnabled(False)
        self.save_qc_btn.clicked.connect(self.qc_save_requested.emit)
        qc_row.addWidget(self.save_qc_btn)

        root.addLayout(qc_row)

        # Scrollable tile grid
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self._grid_container = _GalleryGridHost()
        self._grid_container.blank_clicked.connect(self.clear_tile_selection)
        self._grid_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._grid = QGridLayout(self._grid_container)
        self._grid.setContentsMargins(4, 4, 4, 4)
        self._grid.setSpacing(self.tokens.space(1.5))
        self._grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll.setWidget(self._grid_container)
        root.addWidget(self.scroll, 1)

        self.empty_label = QLabel("Brush points in the scatter plot or select rows in Results to inspect single cells.")
        self.empty_label.setProperty("role", "dim")
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.empty_label.setWordWrap(True)
        self._grid.addWidget(self.empty_label, 0, 0)

        # Pagination footer
        pag_row = QHBoxLayout()
        pag_row.setSpacing(self.tokens.space(0.5))

        self.prev_btn = QPushButton("◀ Prev")
        self.prev_btn.setObjectName("GalleryPrevBtn")
        self.prev_btn.setProperty("variant", "ghost")
        self.prev_btn.setEnabled(False)
        self.prev_btn.clicked.connect(self.prev_page)
        pag_row.addWidget(self.prev_btn)

        self.page_label = QLabel("Page 0 / 0 (0 cells)")
        self.page_label.setProperty("role", "dim")
        pag_row.addWidget(self.page_label)

        self.next_btn = QPushButton("Next ▶")
        self.next_btn.setObjectName("GalleryNextBtn")
        self.next_btn.setProperty("variant", "ghost")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self.next_page)
        pag_row.addWidget(self.next_btn)

        pag_row.addStretch(1)

        lbl_ps = QLabel("Per page")
        lbl_ps.setProperty("role", "dim")
        pag_row.addWidget(lbl_ps)
        self.page_size_combo = QComboBox()
        self.page_size_combo.setObjectName("GalleryPageSizeCombo")
        for ps in PAGE_SIZES:
            self.page_size_combo.addItem(str(ps), ps)
        self.page_size_combo.setCurrentIndex(1)  # 36
        self.page_size_combo.currentIndexChanged.connect(self._on_page_size_changed)
        pag_row.addWidget(self.page_size_combo)

        root.addLayout(pag_row)
        self._refresh_qc_scope_ui()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_sync_crop(self, enabled: bool) -> None:
        self._sync_crop = bool(enabled)

    def set_tokens(self, tokens: Tokens) -> None:
        self.tokens = tokens
        self.setStyleSheet(build_stylesheet(tokens))
        for tile in self._tiles.values():
            tile.set_tokens(tokens)
        self._relayout_tiles()

    def set_frame_provider(self, provider: GalleryFrameProvider) -> None:
        self._provider = provider
        self.refresh_channels()
        self.save_qc_btn.setEnabled(provider.project is not None and self._df is not None and self._df.height > 0)

    def refresh_channels(self) -> None:
        channels = self._provider.available_channels()
        prev_data = self.channel_combo.currentData()
        self._updating_controls = True
        try:
            self.channel_combo.clear()
            if len(channels) > 1:
                self.channel_combo.addItem("Composite", ("composite", None))
            for ch in channels:
                self.channel_combo.addItem(ch, ("channel", ch))
            if not channels:
                self.channel_combo.addItem("Auto", ("channel", None))
            if prev_data is not None:
                for i in range(self.channel_combo.count()):
                    if self.channel_combo.itemData(i) == prev_data:
                        self.channel_combo.setCurrentIndex(i)
                        break
        finally:
            self._updating_controls = False

    def set_dataframe(self, df: pl.DataFrame | None, *, reset_page: bool = True) -> None:
        if df is None or df.height == 0:
            self._df = None
            self._brushed_uids = None
            self._tile_selected_uids = []
            self._page_idx = 0
            self._updating_controls = True
            try:
                self.sort_combo.clear()
            finally:
                self._updating_controls = False
            self.save_qc_btn.setEnabled(False)
            self._clear_tiles("No cells available.")
            self._update_pagination_ui(None)
            self._refresh_qc_scope_ui()
            return

        prev_sort = self.sort_combo.currentText()
        self._df = ensure_cell_gallery_table(df, fast_check=True)
        sort_cols = discover_sort_columns(self._df)
        self._updating_controls = True
        try:
            self.sort_combo.clear()
            self.sort_combo.addItems(sort_cols)
            if prev_sort and prev_sort in sort_cols:
                self.sort_combo.setCurrentText(prev_sort)
        finally:
            self._updating_controls = False

        if reset_page:
            self._page_idx = 0
        self.save_qc_btn.setEnabled(self._provider.project is not None)
        self._refresh_qc_scope_ui()
        self.refresh_page()

    def set_brushed_uids(self, uids: Sequence[int] | None) -> None:
        """Set active subset of cell UIDs from Scatter / Results selection (empty -> show all)."""
        if uids is None or len(uids) == 0:
            self._brushed_uids = None
        else:
            self._brushed_uids = [int(u) for u in uids]
        self._tile_selected_uids = []
        self._page_idx = 0
        self._refresh_qc_scope_ui()
        self.refresh_page()

    def clear_tile_selection(self) -> None:
        """Clear single/multi-tile sub-selection so QC buttons act on all brushed cells."""
        if not self._tile_selected_uids:
            return
        self._tile_selected_uids = []
        for card in self._tiles.values():
            card.set_selected(False)
        self._refresh_qc_scope_ui()
        self.tile_selection_changed.emit([])

    def qc_target_uids(self) -> list[int]:
        """Return cell UIDs that QC buttons will currently act on."""
        if self._tile_selected_uids:
            return list(self._tile_selected_uids)
        if self._brushed_uids:
            return list(self._brushed_uids)
        return []

    def _refresh_qc_scope_ui(self) -> None:
        n_tile = len(self._tile_selected_uids)
        n_brush = len(self._brushed_uids) if self._brushed_uids else 0
        if n_tile > 0:
            self.mark_artifact_btn.setText(f"Artifact ({n_tile})")
            self.mark_exclude_btn.setText(f"Exclude ({n_tile})")
            self.mark_valid_btn.setText(f"Valid ({n_tile})")
            enabled = True
            if n_brush > 0:
                self.all_brushed_btn.setText(f"All Brushed ({n_brush})")
                self.all_brushed_btn.setVisible(True)
            else:
                self.all_brushed_btn.setVisible(False)
        elif n_brush > 0:
            self.mark_artifact_btn.setText(f"Artifact ({n_brush})")
            self.mark_exclude_btn.setText(f"Exclude ({n_brush})")
            self.mark_valid_btn.setText(f"Valid ({n_brush})")
            enabled = True
            self.all_brushed_btn.setVisible(False)
        else:
            self.mark_artifact_btn.setText("Artifact")
            self.mark_exclude_btn.setText("Exclude")
            self.mark_valid_btn.setText("Valid")
            enabled = False
            self.all_brushed_btn.setVisible(False)
        self.mark_artifact_btn.setEnabled(enabled)
        self.mark_exclude_btn.setEnabled(enabled)
        self.mark_valid_btn.setEnabled(enabled)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key_Escape and self._tile_selected_uids:
            self.clear_tile_selection()
            event.accept()
            return
        super().keyPressEvent(event)

    def set_qc_filter(self, qc_filter: QcFilter) -> None:
        if self._qc_filter == qc_filter:
            return
        self._qc_filter = qc_filter
        self._updating_controls = True
        try:
            idx = self.filter_combo.findData(qc_filter)
            if idx >= 0:
                self.filter_combo.setCurrentIndex(idx)
        finally:
            self._updating_controls = False
        self._page_idx = 0
        self.refresh_page()

    def set_undo_redo_state(self, can_undo: bool, can_redo: bool) -> None:
        self.undo_qc_btn.setEnabled(bool(can_undo))
        self.redo_qc_btn.setEnabled(bool(can_redo))

    def update_dataframe_qc(self, df: pl.DataFrame) -> None:
        """Refresh QC badges in-place (zero re-crop when filter is 'all' and tiles exist)."""
        self._df = ensure_cell_gallery_table(df, fast_check=True)
        if self._qc_filter != "all" and self._tile_selected_uids:
            # Prune tile sub-selection items hidden by the active QC filter
            sub_sel = self._df.filter(pl.col("cell_uid").is_in(self._tile_selected_uids)).select(
                ["cell_uid", "qc_flag"]
            )
            want = (
                "valid"
                if self._qc_filter in ("valid_only", "hide_excluded")
                else ("artifact" if self._qc_filter == "artifact_only" else "exclude")
            )
            self._tile_selected_uids = [int(u) for u, f in sub_sel.iter_rows() if str(f) == want]
        if self._qc_filter != "all" or not self._tiles:
            self.refresh_page()
            self._refresh_qc_scope_ui()
            return
        uids = list(self._tiles.keys())
        sub = self._df.filter(pl.col("cell_uid").is_in(uids)).select(["cell_uid", "qc_flag"])
        flag_map = {int(u): str(f) for u, f in sub.iter_rows()}
        for uid, tile in self._tiles.items():
            if uid in flag_map:
                tile.set_qc_flag(flag_map[uid])
        self._refresh_qc_scope_ui()

    def tile_selected_uids(self) -> list[int]:
        return list(self._tile_selected_uids)

    def current_tiles(self) -> list[CellTileCard]:
        return list(self._tiles.values())

    def current_page_info(self) -> GalleryPage | None:
        return self._last_page

    def prev_page(self) -> None:
        if self._page_idx > 0:
            self._page_idx -= 1
            self.refresh_page()

    def next_page(self) -> None:
        if self._last_page is not None and self._page_idx + 1 < self._last_page.total_pages:
            self._page_idx += 1
            self.refresh_page()

    def set_page(self, page: int) -> None:
        self._page_idx = max(0, int(page))
        self.refresh_page()

    def set_page_size(self, page_size: int) -> None:
        self._page_size = max(1, int(page_size))
        self._updating_controls = True
        try:
            idx = self.page_size_combo.findData(self._page_size)
            if idx >= 0:
                self.page_size_combo.setCurrentIndex(idx)
        finally:
            self._updating_controls = False
        self._page_idx = 0
        self.refresh_page()

    def refresh_page(self) -> None:
        """Query current page rows and lazily crop only this page's cells."""
        self._gen_id += 1
        gen = self._gen_id

        if self._df is None or self._df.height == 0:
            self._last_page = None
            self._clear_tiles("No cells loaded.")
            self._update_pagination_ui(None)
            return

        sort_col = self.sort_combo.currentText() or None
        query = GalleryQuery(
            selected_uids=tuple(self._brushed_uids) if self._brushed_uids is not None else None,
            sort_by=sort_col,
            descending=self._descending,
            qc_filter=self._qc_filter,
            page=self._page_idx,
            page_size=self._page_size,
        )
        page = query_gallery_page(self._df, query)
        self._last_page = page
        self._page_idx = page.page
        self._update_pagination_ui(page)

        if page.rows_df.height == 0:
            self._clear_tiles("No cells match the current selection / QC filter.")
            return

        rows = page.rows_df.to_dicts()
        disp_data = self.channel_combo.currentData()
        if isinstance(disp_data, tuple) and len(disp_data) == 2:
            disp_mode, ch_name = disp_data[0], disp_data[1]
        else:
            disp_mode, ch_name = "channel", None

        pad_px = int(self.pad_spin.value())
        inc_outline = bool(self.outline_check.isChecked())
        self._grid_cols = self._compute_columns()

        if self._sync_crop:
            self._clear_tiles("")
            pairs = self._provider.crop_page_progressive(
                rows,
                pad_px=pad_px,
                square=True,
                display_mode=disp_mode,  # type: ignore[arg-type]
                channel_name=ch_name,
                include_outline=inc_outline,
                sort_column=sort_col,
                max_workers=1,
                batch_size=len(rows),
            )
            self._append_crop_batch(gen, pairs)
            if not pairs:
                self._clear_tiles("No image data available to render thumbnails for these cells.")
            return

        # Clear stale messages immediately (never leave stale 'No cells match' while loading!)
        self._clear_tiles(f"Loading {len(rows)} thumbnail(s)…")
        worker = _PageCropWorker(
            gen,
            self._provider,
            rows,
            pad_px=pad_px,
            display_mode=disp_mode,  # type: ignore[arg-type]
            channel_name=ch_name,
            include_outline=inc_outline,
            sort_column=sort_col,
            cancel_check=lambda g=gen: self._disposed or self._gen_id != g,
            max_workers=6,
            batch_size=6,
        )
        self._workers[gen] = worker
        worker.signals.batch_ready.connect(self._on_worker_batch)
        worker.signals.finished.connect(self._on_worker_finished)
        QThreadPool.globalInstance().start(worker)

    def wait_for_crops(self, timeout_ms: int = 5000) -> None:
        """Wait for any pending background crop worker (test helper)."""
        QThreadPool.globalInstance().waitForDone(int(timeout_ms))

    def dispose(self) -> None:
        self._disposed = True
        self._gen_id += 1

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _on_worker_batch(self, gen_id: int, batch: list[tuple[int, CellCropResult]]) -> None:
        if self._disposed or gen_id != self._gen_id:
            return
        self._append_crop_batch(gen_id, batch)

    def _on_worker_finished(self, gen_id: int, total: int) -> None:
        self._workers.pop(gen_id, None)
        if self._disposed or gen_id != self._gen_id:
            return
        if total == 0 and not self._tiles:
            self._clear_tiles("No image data available to render thumbnails for these cells.")

    def _clear_tiles(self, message: str = "") -> None:
        self._slot_crops = {}
        self._crops = []
        self._tiles.clear()
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None and w is not self.empty_label:
                w.deleteLater()
        self.empty_label.setText(message)
        self.empty_label.setVisible(bool(message))
        if message:
            self._grid.addWidget(self.empty_label, 0, 0)

    def _append_crop_batch(self, gen_id: int, batch: list[tuple[int, CellCropResult]]) -> None:
        if gen_id != self._gen_id or not batch:
            return
        if self.empty_label.isVisible():
            self._grid.removeWidget(self.empty_label)
            self.empty_label.hide()

        cols = max(2, self._grid_cols)
        sel_set = set(self._tile_selected_uids)
        show_out = bool(self.outline_check.isChecked())
        for slot_idx, crop in batch:
            self._slot_crops[int(slot_idx)] = crop
            card = CellTileCard(
                crop,
                self.tokens,
                show_outline=show_out,
                selected=(crop.cell_uid in sel_set),
                parent=self._grid_container,
            )
            card.clicked.connect(self._on_tile_clicked)
            card.focus_requested.connect(self._emit_focus)
            card.qc_requested.connect(self._on_single_tile_qc)
            self._tiles[crop.cell_uid] = card
            self._grid.addWidget(card, int(slot_idx) // cols, int(slot_idx) % cols)

        self._crops = [self._slot_crops[k] for k in sorted(self._slot_crops)]

    def _compute_columns(self) -> int:
        vp_w = max(200, self.scroll.viewport().width() or self.width())
        tile_step = self.tokens.px(TILE_SIZE_PX) + self._grid.spacing()
        return max(2, vp_w // max(60, tile_step))

    def _relayout_tiles(self) -> None:
        if not self._slot_crops:
            return
        cols = self._compute_columns()
        self._grid_cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for slot_idx in sorted(self._slot_crops):
            crop = self._slot_crops[slot_idx]
            card = self._tiles.get(crop.cell_uid)
            if card is not None:
                self._grid.addWidget(card, int(slot_idx) // cols, int(slot_idx) % cols)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        new_cols = self._compute_columns()
        if new_cols != self._grid_cols and self._slot_crops:
            self._relayout_tiles()

    def _update_pagination_ui(self, page: GalleryPage | None) -> None:
        if page is None or page.total_pages == 0:
            self.page_label.setText("Page 0 / 0 (0 cells)")
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            return
        scope = "brushed" if self._brushed_uids is not None else "total"
        self.page_label.setText(
            f"Page {page.page + 1} / {page.total_pages} ({page.total_matched:,} {scope})"
        )
        self.prev_btn.setEnabled(page.page > 0)
        self.next_btn.setEnabled(page.page + 1 < page.total_pages)

    def _on_tile_clicked(self, crop: CellCropResult, modifiers: Any) -> None:
        uid = int(crop.cell_uid)
        ctrl_or_shift = bool(modifiers & (Qt.ControlModifier | Qt.MetaModifier | Qt.ShiftModifier))
        if ctrl_or_shift:
            if uid in self._tile_selected_uids:
                self._tile_selected_uids.remove(uid)
            else:
                self._tile_selected_uids.append(uid)
        else:
            self._tile_selected_uids = [uid]
        sel_set = set(self._tile_selected_uids)
        for tid, card in self._tiles.items():
            card.set_selected(tid in sel_set)
        self._refresh_qc_scope_ui()
        self.setFocus(Qt.MouseFocusReason)
        self.tile_selection_changed.emit(list(self._tile_selected_uids))
        if not ctrl_or_shift:
            self._emit_focus(crop)

    def _emit_focus(self, crop: CellCropResult) -> None:
        self.cell_focus_requested.emit(int(crop.fov_id), int(crop.frame), int(crop.label), crop.bbox_yx)

    def _on_single_tile_qc(self, uid: int, flag: str) -> None:
        self.qc_action_requested.emit([int(uid)], flag)

    def _emit_qc(self, flag: QcFlag) -> None:
        targets = self.qc_target_uids()
        if not targets:
            return
        self.qc_action_requested.emit(targets, flag)

    def _on_sort_changed(self, _text: str) -> None:
        if self._updating_controls:
            return
        self._page_idx = 0
        self.refresh_page()

    def _toggle_sort_dir(self) -> None:
        self._descending = not self._descending
        self.sort_dir_btn.setText("↓" if self._descending else "↑")
        self._page_idx = 0
        self.refresh_page()

    def _on_display_changed(self, _idx: int) -> None:
        if self._updating_controls:
            return
        self.refresh_page()

    def _on_outline_toggled(self, checked: bool) -> None:
        for tile in self._tiles.values():
            tile.set_show_outline(bool(checked))
        # If outlines were not extracted previously, re-crop when turning on
        if checked and self._crops and all(c.outline_local_yx is None for c in self._crops):
            self.refresh_page()

    def _on_filter_ui_changed(self, _idx: int) -> None:
        if self._updating_controls:
            return
        data = str(self.filter_combo.currentData() or "all")
        self._qc_filter = data  # type: ignore[assignment]
        self._page_idx = 0
        self._refresh_qc_scope_ui()
        self.refresh_page()
        self.qc_filter_changed.emit(data)

    def _on_page_size_changed(self, _idx: int) -> None:
        if self._updating_controls:
            return
        val = self.page_size_combo.currentData()
        if val is not None:
            self._page_size = int(val)
            self._page_idx = 0
            self.refresh_page()
