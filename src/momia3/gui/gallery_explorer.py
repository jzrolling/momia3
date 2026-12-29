"""Non-modal Cell Gallery & Linked Brushing workstation window.

Unites :class:`ScatterPlotWidget` (left) and :class:`CellGalleryWidget` (right)
in a spacious floating ``QDialog`` matching ``MainShell``'s pop-out style, wired
for real-time bidirectional selection sync with ``ResultsPanel``, cross-FOV main
canvas focus + VisPy highlight, and one-click batch ``qc_flag`` curation.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..analytics.gallery import (
    GalleryFrameProvider,
    QcFlag,
    QcStateController,
    ensure_cell_gallery_table,
    persist_qc_to_project,
    qc_summary,
    resolve_cell_bbox,
)
from .cell_gallery import CellGalleryWidget
from .scatter_plot import ScatterPlotWidget
from .theme import Tokens, build_stylesheet

__all__ = ["CellGalleryExplorer", "CellGalleryWindow"]


class CellGalleryExplorer(QWidget):
    """Combined Scatter <-> Cell Gallery linked-brushing workspace widget."""

    selection_changed = Signal(list)  # list[int] cell_uids
    cell_focus_requested = Signal(int, int, int, object)  # (fov_id, frame, label, bbox_yx)
    cells_table_updated = Signal(object)  # pl.DataFrame

    def __init__(
        self,
        tokens: Tokens | None = None,
        *,
        sync_crop: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("CellGalleryExplorer")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(build_stylesheet(self.tokens))

        self._df: pl.DataFrame | None = None
        self._project: Any | None = None
        self._provider = GalleryFrameProvider()
        self._qc_ctrl = QcStateController(max_entries=50)
        self._dirty_fovs: set[int] = set()
        self._syncing_qc_filter = False

        self._build_ui(sync_crop=sync_crop)

    def _build_ui(self, *, sync_crop: bool) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(
            self.tokens.space(1.0),
            self.tokens.space(0.8),
            self.tokens.space(1.0),
            self.tokens.space(0.8),
        )
        root.setSpacing(self.tokens.space(0.7))

        # Top summary & Project loader strip
        header = QHBoxLayout()
        header.setSpacing(self.tokens.space(0.6))

        title = QLabel("CELL GALLERY & LINKED BRUSHING")
        title.setProperty("role", "section")
        header.addWidget(title)

        self.source_badge = QLabel("idle")
        self.source_badge.setProperty("role", "chip")
        header.addWidget(self.source_badge)

        self.qc_summary_badge = QLabel("")
        self.qc_summary_badge.setProperty("role", "chip-ok")
        self.qc_summary_badge.hide()
        header.addWidget(self.qc_summary_badge)

        header.addStretch(1)

        self.status_label = QLabel("")
        self.status_label.setProperty("role", "dim")
        header.addWidget(self.status_label)

        self.load_project_btn = QPushButton("Load Project Cells")
        self.load_project_btn.setObjectName("GalleryLoadProjectBtn")
        self.load_project_btn.setProperty("variant", "ghost")
        self.load_project_btn.setToolTip(
            "Load multi-FOV cells table from active momia3.Project (scan_cells with FOV metadata)"
        )
        self.load_project_btn.setVisible(False)
        self.load_project_btn.clicked.connect(self.load_project_cells)
        header.addWidget(self.load_project_btn)

        root.addLayout(header)

        # Main horizontal splitter: Scatter (left) <-> Cell Gallery (right)
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setObjectName("GalleryExplorerSplitter")
        self.splitter.setChildrenCollapsible(False)

        self.scatter = ScatterPlotWidget(self.tokens, self)
        self.gallery = CellGalleryWidget(self.tokens, sync_crop=sync_crop, parent=self)
        self.gallery.set_frame_provider(self._provider)

        self.splitter.addWidget(self.scatter)
        self.splitter.addWidget(self.gallery)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([self.tokens.px(520), self.tokens.px(520)])
        root.addWidget(self.splitter, 1)

        # Bidirectional internal wiring
        self.scatter.selection_changed.connect(self._on_scatter_selection)
        self.scatter.cell_activated.connect(self._on_scatter_cell_activated)
        self.scatter.hide_excluded_changed.connect(self._on_scatter_hide_excluded)

        self.gallery.cell_focus_requested.connect(self.cell_focus_requested.emit)
        self.gallery.qc_action_requested.connect(self._on_qc_action)
        self.gallery.qc_undo_requested.connect(self.undo_qc)
        self.gallery.qc_redo_requested.connect(self.redo_qc)
        self.gallery.qc_save_requested.connect(self.save_qc_to_project)
        self.gallery.qc_filter_changed.connect(self._on_gallery_qc_filter)

    # ------------------------------------------------------------------
    # Data & context binding
    # ------------------------------------------------------------------
    @property
    def dataframe(self) -> pl.DataFrame | None:
        return self._df

    @property
    def frame_provider(self) -> GalleryFrameProvider:
        return self._provider

    def set_tokens(self, tokens: Tokens) -> None:
        self.tokens = tokens
        self.setStyleSheet(build_stylesheet(tokens))
        self.scatter.set_tokens(tokens)
        self.gallery.set_tokens(tokens)

    def set_project(
        self,
        project: Any | None,
        *,
        calibrated: bool = False,
        labels_layer: str | None = None,
    ) -> None:
        self._project = project
        self._provider.set_project(project, calibrated=calibrated, labels_layer=labels_layer)
        self.gallery.set_frame_provider(self._provider)
        self.load_project_btn.setVisible(project is not None)

    def set_active_memory_frame(
        self,
        channels: Mapping[str, np.ndarray],
        labels_2d: np.ndarray | None = None,
        *,
        fov_id: int = 0,
        frame: int = 0,
    ) -> None:
        if channels:
            self._provider.set_memory_frame(channels, labels_2d, fov_id=fov_id, frame=frame)
            self.gallery.refresh_channels()

    def set_cells_dataframe(
        self,
        df: pl.DataFrame | None,
        *,
        source_name: str = "",
        preserve_axes: bool = True,
    ) -> None:
        self._qc_ctrl.clear()
        self._dirty_fovs.clear()
        self.gallery.set_undo_redo_state(False, False)
        if df is None or df.height == 0:
            self._df = None
            self.source_badge.setText(source_name or "idle")
            self.qc_summary_badge.hide()
            self.scatter.set_dataframe(None)
            self.gallery.set_dataframe(None)
            return

        self._df = ensure_cell_gallery_table(df)
        n_fovs = int(self._df["fov_id"].n_unique()) if "fov_id" in self._df.columns else 1
        tag = f"{self._df.height:,} cells · {n_fovs} FOV" + ("s" if n_fovs != 1 else "")
        self.source_badge.setText(f"{source_name} · {tag}" if source_name else tag)
        self._refresh_qc_badge()

        self.scatter.set_dataframe(self._df, preserve_axes=preserve_axes, preserve_selection=False)
        self.gallery.set_dataframe(self._df, reset_page=True)

    def load_project_cells(self) -> pl.DataFrame | None:
        """Load multi-FOV cells table from the active ``momia3.Project``."""
        if self._project is None:
            return None
        shards = self._project.list_table_shards("cells")
        if not shards:
            self.status_label.setText("No cells parquet shards found in Project.")
            return None
        try:
            df = self._project.scan_cells(with_fov_meta=True).collect()
        except Exception as exc:
            QMessageBox.warning(self, "Load Project Cells Failed", str(exc))
            return None

        # Re-hydrate saved sidecar QC flags if present and not already on shard
        qc_sidecar = self._project.tables_dir / "custom" / "cell_qc_flags.parquet"
        if qc_sidecar.is_file() and "qc_flag" not in df.columns:
            try:
                sc = pl.read_parquet(qc_sidecar)
                on_cols = (
                    ["cell_key"]
                    if ("cell_key" in df.columns and "cell_key" in sc.columns)
                    else ["fov_id", "frame", "label"]
                )
                if all(c in sc.columns and c in df.columns for c in on_cols):
                    keep = [c for c in (*on_cols, "qc_flag", "is_artifact", "include") if c in sc.columns]
                    sc_u = sc.select(keep).unique(subset=on_cols, keep="last")
                    drop_overlap = [c for c in ("qc_flag", "is_artifact", "include") if c in df.columns and c in sc_u.columns]
                    if drop_overlap:
                        df = df.drop(drop_overlap)
                    df = df.join(sc_u, on=on_cols, how="left")
            except Exception:
                pass

        self.set_cells_dataframe(df, source_name=self._project.name, preserve_axes=False)
        self.status_label.setText(f"Loaded {df.height:,} cells from {self._project.name}")
        self.cells_table_updated.emit(self._df)
        return self._df

    # ------------------------------------------------------------------
    # External selection sync (from ResultsPanel table)
    # ------------------------------------------------------------------
    def set_selected_uids(self, uids: Sequence[int]) -> None:
        clean = [int(u) for u in uids]
        self.scatter.set_selected_uids(clean)
        self.gallery.set_brushed_uids(clean)

    # ------------------------------------------------------------------
    # QC curation actions & real-time refresh
    # ------------------------------------------------------------------
    def apply_qc_flag(self, cell_uids: Sequence[int], flag: QcFlag) -> int:
        if self._df is None or not cell_uids:
            return 0
        updated, changed = self._qc_ctrl.apply(self._df, cell_uids, flag)
        if changed == 0:
            return 0
        self._record_dirty_fovs(cell_uids)
        self._commit_qc_update(updated, f"Marked {changed} cell(s) as {flag}")
        return changed

    def undo_qc(self) -> bool:
        if self._df is None or not self._qc_ctrl.can_undo:
            return False
        updated, act = self._qc_ctrl.undo(self._df)
        if act is None:
            return False
        self._record_dirty_fovs(list(act.previous_flags.keys()))
        self._commit_qc_update(updated, f"Undid: {act.description}")
        return True

    def redo_qc(self) -> bool:
        if self._df is None or not self._qc_ctrl.can_redo:
            return False
        updated, act = self._qc_ctrl.redo(self._df)
        if act is None:
            return False
        self._record_dirty_fovs(list(act.previous_flags.keys()))
        self._commit_qc_update(updated, f"Redid: {act.description}")
        return True

    def save_qc_to_project(self) -> list[str]:
        if self._project is None or self._df is None or self._df.height == 0:
            return []
        try:
            written = persist_qc_to_project(
                self._project,
                self._df,
                changed_fov_ids=sorted(self._dirty_fovs) if self._dirty_fovs else None,
            )
            self._dirty_fovs.clear()
            self.status_label.setText(f"Saved QC to {len(written)} Project table file(s)")
            return [str(p) for p in written]
        except Exception as exc:
            QMessageBox.warning(self, "Save QC Failed", str(exc))
            return []

    def dispose(self) -> None:
        self.gallery.dispose()

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key_Escape and self.gallery.tile_selected_uids():
            self.gallery.clear_tile_selection()
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Internal slots
    # ------------------------------------------------------------------
    def _record_dirty_fovs(self, cell_uids: Sequence[int]) -> None:
        if self._df is None or "fov_id" not in self._df.columns:
            return
        sub = self._df.filter(pl.col("cell_uid").is_in([int(u) for u in cell_uids]))["fov_id"].unique().to_list()
        for f in sub:
            if f is not None:
                self._dirty_fovs.add(int(f))

    def _commit_qc_update(self, updated_df: pl.DataFrame, status_msg: str) -> None:
        self._df = updated_df
        self.scatter.update_dataframe(updated_df)
        self.gallery.update_dataframe_qc(updated_df)
        self.gallery.set_undo_redo_state(self._qc_ctrl.can_undo, self._qc_ctrl.can_redo)
        self._refresh_qc_badge()
        self.status_label.setText(status_msg)
        self.cells_table_updated.emit(self._df)

    def _refresh_qc_badge(self) -> None:
        if self._df is None or self._df.height == 0:
            self.qc_summary_badge.hide()
            return
        s = qc_summary(self._df)
        parts = [f"{s['valid']:,} valid"]
        if s["artifact"]:
            parts.append(f"{s['artifact']:,} art")
        if s["exclude"]:
            parts.append(f"{s['exclude']:,} excl")
        self.qc_summary_badge.setText(" · ".join(parts))
        self.qc_summary_badge.setProperty("role", "chip-ok" if (s["artifact"] + s["exclude"] == 0) else "chip")
        self.qc_summary_badge.style().unpolish(self.qc_summary_badge)
        self.qc_summary_badge.style().polish(self.qc_summary_badge)
        self.qc_summary_badge.show()

    def _on_scatter_selection(self, uids: list[int]) -> None:
        self.gallery.set_brushed_uids(uids)
        self.selection_changed.emit(list(uids))

    def _on_scatter_cell_activated(self, uid: int) -> None:
        if self._df is None:
            return
        hit = self._df.filter(pl.col("cell_uid") == int(uid))
        if hit.height == 0:
            return
        row = hit.row(0, named=True)
        bbox = resolve_cell_bbox(row)
        self.cell_focus_requested.emit(int(row["fov_id"]), int(row["frame"]), int(row["label"]), bbox)

    def _on_scatter_hide_excluded(self, hide: bool) -> None:
        if self._syncing_qc_filter:
            return
        self._syncing_qc_filter = True
        try:
            self.gallery.set_qc_filter("valid_only" if hide else "all")
        finally:
            self._syncing_qc_filter = False

    def _on_gallery_qc_filter(self, flt: str) -> None:
        if self._syncing_qc_filter:
            return
        self._syncing_qc_filter = True
        try:
            self.scatter.set_hide_excluded(flt == "valid_only")
        finally:
            self._syncing_qc_filter = False

    def _on_qc_action(self, uids: list[int], flag: str) -> None:
        self.apply_qc_flag(uids, flag)  # type: ignore[arg-type]


class CellGalleryWindow(QDialog):
    """Floating non-modal Pop-out window hosting :class:`CellGalleryExplorer`."""

    selection_changed = Signal(list)
    cell_focus_requested = Signal(int, int, int, object)
    cells_table_updated = Signal(object)
    closed = Signal()

    def __init__(
        self,
        tokens: Tokens | None = None,
        *,
        sync_crop: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("CellGalleryWindow")
        self.setWindowTitle("momia3 · Cell Gallery & Linked Brushing")
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowMinMaxButtonsHint
            | Qt.WindowCloseButtonHint
        )
        self.resize(self.tokens.px(1080), self.tokens.px(660))
        self.setStyleSheet(build_stylesheet(self.tokens))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.explorer = CellGalleryExplorer(self.tokens, sync_crop=sync_crop, parent=self)
        self.explorer.selection_changed.connect(self.selection_changed.emit)
        self.explorer.cell_focus_requested.connect(self.cell_focus_requested.emit)
        self.explorer.cells_table_updated.connect(self.cells_table_updated.emit)
        lay.addWidget(self.explorer, 1)

    @property
    def scatter(self) -> ScatterPlotWidget:
        return self.explorer.scatter

    @property
    def gallery(self) -> CellGalleryWidget:
        return self.explorer.gallery

    def set_tokens(self, tokens: Tokens) -> None:
        self.tokens = tokens
        self.setStyleSheet(build_stylesheet(tokens))
        self.explorer.set_tokens(tokens)

    def set_selected_uids(self, uids: Sequence[int]) -> None:
        self.explorer.set_selected_uids(uids)

    def closeEvent(self, event: Any) -> None:
        self.explorer.dispose()
        self.closed.emit()
        super().closeEvent(event)
