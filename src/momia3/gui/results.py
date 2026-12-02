"""Results tab widget for displaying ROI / frame cell measurements and QC summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import polars as pl
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .theme import Tokens, build_stylesheet

__all__ = ["ResultsPanel"]

MAX_DISPLAY_ROWS = 500


def _scalar_columns(df: pl.DataFrame) -> list[str]:
    """Return scalar/readable column names in display order (skip heavy nested blobs)."""
    skip = {"cell_key", "fov_id", "frame", "track_id", "parent_track", "outline", "midline", "width_profile", "coords", "bbox", "centroid", "embedding"}
    preferred = [
        "label",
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

    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("ResultsPanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(build_stylesheet(self.tokens))
        self._df: pl.DataFrame | None = None
        self._metrics: list[dict[str, Any]] = []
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

        cells_label = QLabel("CELLS TABLE")
        cells_label.setProperty("role", "section")
        root.addWidget(cells_label)
        self.cells_table = QTableWidget(0, 0)
        self.cells_table.verticalHeader().setVisible(False)
        self.cells_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cells_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cells_table.setAlternatingRowColors(True)
        self.cells_table.setSortingEnabled(True)
        root.addWidget(self.cells_table, 1)

    def clear_results(self) -> None:
        self._df = None
        self._metrics = []
        self.scope_badge.setText("idle")
        self.qc_badge.hide()
        self.summary_label.setText("Run a segmentation or measurement step to populate results.")
        self.metrics_table.setRowCount(0)
        self.cells_table.setRowCount(0)
        self.cells_table.setColumnCount(0)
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
        self.cells_table.setSortingEnabled(False)
        if df is None or df.height == 0:
            self.cells_table.setRowCount(0)
            self.cells_table.setColumnCount(0)
            return
        cols = _scalar_columns(df)
        view_df = df.select(cols).head(MAX_DISPLAY_ROWS)
        self.cells_table.setColumnCount(len(cols))
        self.cells_table.setHorizontalHeaderLabels(cols)
        self.cells_table.setRowCount(view_df.height)
        for r, row in enumerate(view_df.iter_rows()):
            for c, val in enumerate(row):
                item = QTableWidgetItem(_format_cell(val))
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    item.setData(Qt.UserRole, float(val))
                self.cells_table.setItem(r, c, item)
        self.cells_table.resizeColumnsToContents()
        self.cells_table.setSortingEnabled(True)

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
