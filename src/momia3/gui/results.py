"""Results tab widget for displaying ROI / frame cell measurements and QC summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import polars as pl
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .theme import Tokens, build_stylesheet

__all__ = ["ResultsPanel"]

MAX_DISPLAY_ROWS = 500
CELL_UID_ROLE = Qt.UserRole + 1


class _SortableTableItem(QTableWidgetItem):
    """QTableWidgetItem supporting true numeric sorting via ``Qt.UserRole``."""

    def __lt__(self, other: QTableWidgetItem) -> bool:
        a = self.data(Qt.UserRole)
        b = other.data(Qt.UserRole)
        if a is not None and b is not None:
            try:
                return float(a) < float(b)
            except (TypeError, ValueError):
                pass
        return super().__lt__(other)


def _scalar_columns(df: pl.DataFrame) -> list[str]:
    """Return scalar/readable column names in display order (skip heavy nested blobs)."""
    skip = {"cell_uid", "cell_key", "fov_id", "frame", "track_id", "parent_track", "outline", "midline", "width_profile", "coords", "bbox", "centroid", "embedding"}
    preferred = [
        "label",
        "qc_flag",
        "area",
        "perimeter",
        "major_axis_length",
        "minor_axis_length",
        "aspect_ratio",
        "eccentricity",
        "solidity",
        "length_um",
        "width_median_um",
        "contact_fraction",
        "mean_neighbor_alignment",
    ]
    cols: list[str] = [c for c in preferred if c in df.columns]
    for col, dtype in zip(df.columns, df.dtypes):
        if col in cols or col in skip:
            continue
        if dtype.is_nested():
            continue
        cols.append(col)
    return cols


def _format_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if abs(value) >= 1000 or (abs(value) > 0 and abs(value) < 0.001):
            return f"{value:.3g}"
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


class ResultsPanel(QWidget):
    """Live measurement and QC inspector bound to PipelineComposer runs."""

    gallery_requested = Signal()
    cells_selection_changed = Signal(list)  # list[int] cell_uids

    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("ResultsPanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(build_stylesheet(self.tokens))
        self._df: pl.DataFrame | None = None
        self._metrics: list[dict[str, Any]] = []
        self._project: Any = None
        self._selected_uids: list[int] = []
        self._syncing_selection: bool = False
        self._show_selected_only: bool = False
        self.plot_checks: dict[str, QCheckBox] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(
            self.tokens.space(1.0),
            self.tokens.space(1.0),
            self.tokens.space(1.0),
            self.tokens.space(1.0),
        )
        root.setSpacing(self.tokens.space(0.7))

        header = QHBoxLayout()
        title = QLabel("RESULTS")
        title.setProperty("role", "section")
        header.addWidget(title)
        self.scope_badge = QLabel("idle")
        self.scope_badge.setProperty("role", "chip")
        header.addWidget(self.scope_badge)
        self.qc_badge = QLabel("")
        self.qc_badge.setProperty("role", "chip-ok")
        self.qc_badge.hide()
        header.addWidget(self.qc_badge)
        header.addStretch(1)
        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.setProperty("variant", "ghost")
        self.export_csv_button.setEnabled(False)
        self.export_csv_button.clicked.connect(self._export_csv_dialog)
        header.addWidget(self.export_csv_button)
        root.addLayout(header)

        self.summary_label = QLabel("Run a segmentation or measurement step to populate results.")
        self.summary_label.setProperty("role", "dim")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        metrics_label = QLabel("METRICS & QC")
        metrics_label.setProperty("role", "section")
        root.addWidget(metrics_label)
        self.metrics_table = QTableWidget(0, 2)
        self.metrics_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metrics_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.metrics_table.setAlternatingRowColors(True)
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.metrics_table.setMaximumHeight(self.tokens.px(165))
        root.addWidget(self.metrics_table)

        cells_header = QHBoxLayout()
        cells_header.setSpacing(self.tokens.space(0.5))
        cells_label = QLabel("CELLS TABLE")
        cells_label.setProperty("role", "section")
        cells_header.addWidget(cells_label)
        self.selected_only_check = QCheckBox("Selected only")
        self.selected_only_check.setObjectName("ResultsSelectedOnlyCheck")
        self.selected_only_check.setToolTip("Show only brushed/selected cells in the table (useful when >500 cells)")
        self.selected_only_check.toggled.connect(self._on_selected_only_toggled)
        cells_header.addWidget(self.selected_only_check)
        cells_header.addStretch(1)
        self.gallery_button = QPushButton("Gallery & Scatter")
        self.gallery_button.setObjectName("OpenCellGalleryButton")
        self.gallery_button.setProperty("variant", "primary")
        self.gallery_button.setToolTip("Open interactive Scatter Plot <-> Single-Cell Gallery & QC workspace")
        self.gallery_button.clicked.connect(self.gallery_requested.emit)
        cells_header.addWidget(self.gallery_button)
        root.addLayout(cells_header)
        self.cells_table = QTableWidget(0, 0)
        self.cells_table.verticalHeader().setVisible(False)
        self.cells_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cells_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cells_table.setAlternatingRowColors(True)
        self.cells_table.setSortingEnabled(True)
        self.cells_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        root.addWidget(self.cells_table, 1)

        # Standard Static Plots — selectable checklist + one-click export
        plots_label = QLabel("STANDARD STATIC PLOTS")
        plots_label.setProperty("role", "section")
        root.addWidget(plots_label)

        plots_card = QFrame()
        plots_card.setObjectName("StaticPlotsCard")
        pl_lay = QVBoxLayout(plots_card)
        pl_lay.setContentsMargins(6, 6, 6, 6)
        pl_lay.setSpacing(4)

        from ..analytics.plots import list_plots

        for spec in list_plots():
            cb = QCheckBox(spec.title)
            cb.setChecked(spec.default_checked)
            cb.setToolTip(spec.description)
            self.plot_checks[spec.plot_id] = cb
            pl_lay.addWidget(cb)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.plot_format_combo = QComboBox()
        self.plot_format_combo.addItems(["png", "svg"])
        self.plot_format_combo.setFixedWidth(64)
        btn_row.addWidget(self.plot_format_combo)

        self.generate_plots_button = QPushButton("Generate Selected Plots")
        self.generate_plots_button.setObjectName("GeneratePlotsButton")
        self.generate_plots_button.setToolTip(
            "One-click export of checked static plots to <project>/figures (or chosen folder)"
        )
        self.generate_plots_button.clicked.connect(self._generate_plots_clicked)
        btn_row.addWidget(self.generate_plots_button, 1)
        pl_lay.addLayout(btn_row)

        self.plot_status_label = QLabel("")
        self.plot_status_label.setProperty("role", "dim")
        self.plot_status_label.setWordWrap(True)
        pl_lay.addWidget(self.plot_status_label)
        root.addWidget(plots_card)

    def set_project(self, project: Any | None) -> None:
        """Bind active ``momia3.Project`` so one-click plots export into ``<project>/figures``."""
        self._project = project

    def selected_plot_ids(self) -> list[str]:
        """Return checked plot IDs in registry order."""
        return [pid for pid, cb in self.plot_checks.items() if cb.isChecked()]

    def export_selected_plots(
        self,
        output_dir: str | Path,
        *,
        rod_tensors: Any = None,
        edges_df: pl.DataFrame | None = None,
    ) -> dict[str, str]:
        """Render all checked static plots into ``output_dir``."""
        from ..analytics.plots import render_selected_plots

        chosen = self.selected_plot_ids()
        if not chosen:
            return {}
        cells_df = self._df
        if self._project is not None:
            if cells_df is None and any(self._project.tables_dir.glob("cells/**/*.parquet")):
                cells_df = self._project.scan_cells().collect()
            if edges_df is None and any(self._project.tables_dir.glob("edges/**/*.parquet")):
                edges_df = self._project.scan_edges().collect()
            if rod_tensors is None and self._project.store.fov_ids:
                chs = self._project.list_rod_tensors(self._project.store.fov_ids[0])
                if chs:
                    rod_tensors = self._project.load_all_rod_tensors(chs[0])
        fmt = str(self.plot_format_combo.currentText())
        saved = render_selected_plots(
            chosen,
            output_dir=output_dir,
            cells_df=cells_df,
            edges_df=edges_df,
            rod_tensors=rod_tensors,
            fmt=fmt,  # type: ignore[arg-type]
        )
        if saved:
            self.plot_status_label.setText(
                f"Exported {len(saved)} plot(s) to {Path(output_dir)}"
            )
        else:
            self.plot_status_label.setText(
                "No plots generated (missing required cells/tensors/edges for selected plots)."
            )
        return saved

    def _generate_plots_clicked(self) -> None:
        if not self.selected_plot_ids():
            QMessageBox.information(self, "Static Plots", "Select at least one plot to generate.")
            return
        if self._project is not None:
            out_dir: str | Path = self._project.root / "figures"
        else:
            chosen = QFileDialog.getExistingDirectory(self, "Choose output directory for figures")
            if not chosen:
                return
            out_dir = chosen
        try:
            self.export_selected_plots(out_dir)
        except Exception as exc:
            QMessageBox.warning(self, "Plot Export Failed", str(exc))

    def clear_results(self) -> None:
        self._df = None
        self._metrics = []
        self._selected_uids = []
        self.scope_badge.setText("idle")
        self.qc_badge.hide()
        self.summary_label.setText("Run a segmentation or measurement step to populate results.")
        self.metrics_table.setRowCount(0)
        self._syncing_selection = True
        try:
            self.cells_table.setRowCount(0)
            self.cells_table.setColumnCount(0)
        finally:
            self._syncing_selection = False
        self.export_csv_button.setEnabled(False)

    def update_from_run(
        self,
        *,
        cells_df: pl.DataFrame | None,
        metrics: Sequence[Mapping[str, Any]],
        scope: str = "ROI",
        source_name: str = "",
        n_instances: int | None = None,
        n_points: int | None = None,
    ) -> None:
        self._df = cells_df
        self._metrics = [dict(m) for m in metrics]

        self.scope_badge.setText(scope)
        parts: list[str] = []
        if source_name:
            parts.append(source_name)
        if cells_df is not None:
            parts.append(f"{cells_df.height} cells")
        elif n_instances is not None:
            parts.append(f"{n_instances} instances")
        if n_points is not None:
            parts.append(f"{n_points} puncta")
        self.summary_label.setText(" · ".join(parts) if parts else "Updated.")

        # Check for QC status in metrics.
        qc_entry = next((m for m in self._metrics if m.get("op") == "segment.mask_qc"), None)
        if qc_entry is not None:
            ok = bool(qc_entry.get("details", {}).get("ok", True))
            issues = qc_entry.get("details", {}).get("issues", [])
            self.qc_badge.setText("QC OK" if ok else f"QC: {len(issues)} issue(s)")
            self.qc_badge.setProperty("role", "chip-ok" if ok else "chip")
            self.qc_badge.style().unpolish(self.qc_badge)
            self.qc_badge.style().polish(self.qc_badge)
            self.qc_badge.show()
        else:
            self.qc_badge.hide()

        self._populate_metrics(self._metrics)
        self._populate_cells(cells_df)
        self.export_csv_button.setEnabled(cells_df is not None and cells_df.height > 0)

    def _populate_metrics(self, metrics: Sequence[Mapping[str, Any]]) -> None:
        rows: list[tuple[str, str]] = []
        for entry in metrics:
            op = str(entry.get("op", ""))
            short = op.split(".")[-1]
            rows.append((op, str(entry.get("summary", ""))))
            details = entry.get("details")
            if isinstance(details, Mapping):
                for key, val in details.items():
                    if isinstance(val, (list, dict)):
                        continue
                    rows.append((f"  {short}.{key}", _format_cell(val)))
        self.metrics_table.setRowCount(len(rows))
        for r, (k, v) in enumerate(rows):
            self.metrics_table.setItem(r, 0, QTableWidgetItem(k))
            self.metrics_table.setItem(r, 1, QTableWidgetItem(v))

    def _populate_cells(self, df: pl.DataFrame | None) -> None:
        from ..analytics.gallery import ensure_cell_gallery_table

        self._syncing_selection = True
        self.cells_table.setUpdatesEnabled(False)
        try:
            self.cells_table.setSortingEnabled(False)
            if df is None or df.height == 0:
                self.cells_table.setRowCount(0)
                self.cells_table.setColumnCount(0)
                return
            norm = ensure_cell_gallery_table(df, fast_check=True)
            self._df = norm
            display_df = norm
            if self._show_selected_only and self._selected_uids:
                display_df = norm.filter(pl.col("cell_uid").is_in(self._selected_uids))
            cols = _scalar_columns(display_df)
            prev_cols = [
                self.cells_table.horizontalHeaderItem(i).text()
                for i in range(self.cells_table.columnCount())
                if self.cells_table.horizontalHeaderItem(i) is not None
            ]
            cols_changed = prev_cols != cols
            view_df = display_df.select(["cell_uid", *cols]).head(MAX_DISPLAY_ROWS)
            self.cells_table.setColumnCount(len(cols))
            if cols_changed:
                self.cells_table.setHorizontalHeaderLabels(cols)
            self.cells_table.setRowCount(view_df.height)
            for r, row in enumerate(view_df.iter_rows()):
                uid = int(row[0])
                for c, val in enumerate(row[1:]):
                    item = _SortableTableItem(_format_cell(val))
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        item.setData(Qt.UserRole, float(val))
                    if c == 0:
                        item.setData(CELL_UID_ROLE, uid)
                    self.cells_table.setItem(r, c, item)
            if cols_changed:
                for c in range(min(len(cols), 16)):
                    self.cells_table.resizeColumnToContents(c)
            self.cells_table.setSortingEnabled(True)
            self._apply_table_selection_locked()
        finally:
            self.cells_table.setUpdatesEnabled(True)
            self._syncing_selection = False

    def selected_cell_uids(self) -> list[int]:
        """Return currently selected canonical ``cell_uid`` values."""
        return list(self._selected_uids)

    def _displayed_row_uids(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for r in range(self.cells_table.rowCount()):
            item = self.cells_table.item(r, 0)
            if item is not None:
                uid = item.data(CELL_UID_ROLE)
                if uid is not None:
                    out[int(uid)] = r
        return out

    def _apply_table_selection_locked(self) -> None:
        self.cells_table.clearSelection()
        if not self._selected_uids or self.cells_table.rowCount() == 0:
            return
        uid_to_row = self._displayed_row_uids()
        sel_model = self.cells_table.selectionModel()
        if sel_model is None:
            return
        from qtpy.QtCore import QItemSelection, QItemSelectionModel

        selection = QItemSelection()
        first_row: int | None = None
        last_col = max(0, self.cells_table.columnCount() - 1)
        model = self.cells_table.model()
        for uid in self._selected_uids:
            r = uid_to_row.get(int(uid))
            if r is not None:
                if first_row is None:
                    first_row = r
                selection.select(model.index(r, 0), model.index(r, last_col))
        if not selection.isEmpty():
            sel_model.select(selection, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        if first_row is not None:
            item0 = self.cells_table.item(first_row, 0)
            if item0 is not None:
                self.cells_table.scrollToItem(item0)

    def set_selected_cell_uids(self, uids: Sequence[int]) -> None:
        """Synchronize selected rows from external Scatter/Gallery brushing without re-emitting."""
        clean = list(dict.fromkeys(int(u) for u in uids))
        self._selected_uids = clean
        if self._df is None or self._df.height == 0:
            return

        # If table is truncated (>500 rows) and brushed cells are outside the displayed head,
        # automatically reveal them via Selected-only view so sync stays visible and responsive.
        if self._show_selected_only:
            self._populate_cells(self._df)
            return
        if clean and self._df.height > MAX_DISPLAY_ROWS:
            displayed = self._displayed_row_uids()
            if not any(u in displayed for u in clean):
                self._show_selected_only = True
                self.selected_only_check.blockSignals(True)
                self.selected_only_check.setChecked(True)
                self.selected_only_check.blockSignals(False)
                self._populate_cells(self._df)
                return

        self._syncing_selection = True
        try:
            self._apply_table_selection_locked()
        finally:
            self._syncing_selection = False

    def update_cells_df(
        self,
        df: pl.DataFrame,
        *,
        scope: str | None = None,
        source_name: str | None = None,
    ) -> None:
        """Update table & summary metrics in place after QC curation or Project cells load."""
        from ..analytics.gallery import ensure_cell_gallery_table, qc_summary

        norm = ensure_cell_gallery_table(df, fast_check=True)
        self._df = norm
        s = qc_summary(norm)
        n_fovs = int(norm["fov_id"].n_unique()) if "fov_id" in norm.columns and norm.height > 0 else 1

        if scope is not None:
            self.scope_badge.setText(scope)
        elif self.scope_badge.text() == "idle" and norm.height > 0:
            self.scope_badge.setText(f"Project · {n_fovs} FOVs" if n_fovs > 1 else "Cells")

        bad = s["artifact"] + s["exclude"]
        if bad > 0:
            self.qc_badge.setText(f"QC: {s['artifact']} art · {s['exclude']} excl")
            self.qc_badge.setProperty("role", "chip")
        else:
            self.qc_badge.setText("QC OK")
            self.qc_badge.setProperty("role", "chip-ok")
        self.qc_badge.style().unpolish(self.qc_badge)
        self.qc_badge.style().polish(self.qc_badge)
        self.qc_badge.show()

        parts: list[str] = []
        if source_name:
            parts.append(source_name)
        parts.append(f"{norm.height:,} cells")
        if n_fovs > 1:
            parts.append(f"{n_fovs:,} FOVs")
        parts.append(f"{s['valid']:,} valid")
        self.summary_label.setText(" · ".join(parts))

        if (not self._metrics or (scope and scope.startswith("Project"))) and norm.height > 0:
            summary_rows = [
                ("cells.total", f"{s['total']:,}"),
                ("cells.fovs", f"{n_fovs:,}"),
                ("qc.valid", f"{s['valid']:,}"),
                ("qc.artifact", f"{s['artifact']:,}"),
                ("qc.exclude", f"{s['exclude']:,}"),
            ]
            self.metrics_table.setRowCount(len(summary_rows))
            for r, (k, v) in enumerate(summary_rows):
                self.metrics_table.setItem(r, 0, QTableWidgetItem(k))
                self.metrics_table.setItem(r, 1, QTableWidgetItem(v))

        self._populate_cells(norm)
        self.export_csv_button.setEnabled(norm.height > 0)

    def _on_selected_only_toggled(self, checked: bool) -> None:
        self._show_selected_only = bool(checked)
        if self._df is not None:
            self._populate_cells(self._df)

    def _on_table_selection_changed(self) -> None:
        if self._syncing_selection:
            return
        rows = sorted({idx.row() for idx in self.cells_table.selectedIndexes()})
        uids: list[int] = []
        for r in rows:
            item = self.cells_table.item(r, 0)
            if item is not None:
                uid = item.data(CELL_UID_ROLE)
                if uid is not None:
                    uids.append(int(uid))
        self._selected_uids = uids
        self.cells_selection_changed.emit(list(uids))

    def export_csv(self, path: str | Path) -> Path:
        if self._df is None:
            raise ValueError("No cells table available to export.")
        target = Path(path)
        cols = _scalar_columns(self._df)
        self._df.select(cols).write_csv(target)
        return target

    def _export_csv_dialog(self) -> None:
        if self._df is None or self._df.height == 0:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export cells CSV", "momia3_cells.csv", "CSV (*.csv)"
        )
        if filename:
            self.export_csv(filename)
