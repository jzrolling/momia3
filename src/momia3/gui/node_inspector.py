"""Dedicated single-operator parameter UI and hidden Workflow JSON dialog."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .dag_engine import (
    DagNodeSpec,
    DagOpDescriptor,
    DagWorkflow,
    export_workflow_json,
    load_workflow_json,
)
from .icons import line_icon
from .theme import DARK, Tokens, build_stylesheet
from .widgets import ParamForm

__all__ = ["NodeParamInspector", "WorkflowJsonDialog"]

_CAT_STYLE: dict[str, tuple[str, str]] = {
    "source": ("op-calibrate", "#9ca3af"),
    "calibration": ("op-calibrate", "#9e9e9e"),
    "enhance": ("op-enhance", "#63e0e0"),
    "segment": ("op-segment", "#2196f3"),
    "geometry": ("op-geometry", "#4caf50"),
    "measure": ("op-measure", "#b388ff"),
    "characterize": ("op-characterize", "#ffb300"),
}


class _ConvolveMatrixEditor(QWidget):
    """Compact interactive 3x3 numeric convolution kernel editor."""

    matrix_changed = Signal(str)

    def __init__(self, kernel_json: str, tokens: Tokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens
        self._updating = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 4)
        root.setSpacing(4)

        hdr = QLabel("CUSTOM KERNEL MATRIX (3×3)")
        hdr.setProperty("role", "section")
        root.addWidget(hdr)

        grid = QGridLayout()
        grid.setSpacing(4)
        self._cells: list[list[QDoubleSpinBox]] = []
        values = self._parse(kernel_json)
        for r in range(3):
            row_cells: list[QDoubleSpinBox] = []
            for c in range(3):
                sb = QDoubleSpinBox()
                sb.setRange(-99.0, 99.0)
                sb.setSingleStep(0.5)
                sb.setDecimals(2)
                sb.setValue(values[r][c])
                sb.setFixedWidth(tokens.px(68))
                sb.valueChanged.connect(self._emit_matrix)
                grid.addWidget(sb, r, c)
                row_cells.append(sb)
            self._cells.append(row_cells)
        root.addLayout(grid)

    @staticmethod
    def _parse(kernel_json: str) -> list[list[float]]:
        default = [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]]
        try:
            mat = json.loads(kernel_json)
            if isinstance(mat, list) and len(mat) == 3 and all(isinstance(r, list) and len(r) == 3 for r in mat):
                return [[float(v) for v in r] for r in mat]
        except Exception:
            pass
        return default

    def set_matrix_json(self, kernel_json: str) -> None:
        vals = self._parse(kernel_json)
        self._updating = True
        try:
            for r in range(3):
                for c in range(3):
                    self._cells[r][c].setValue(vals[r][c])
        finally:
            self._updating = False

    def _emit_matrix(self) -> None:
        if self._updating:
            return
        mat = [[round(float(self._cells[r][c].value()), 4) for c in range(3)] for r in range(3)]
        self.matrix_changed.emit(json.dumps(mat))


class NodeParamInspector(QWidget):
    """Dedicated single-operator parameter panel shown on node click / right-click."""

    params_changed = Signal(str, dict)
    bypass_toggled = Signal(str, bool)
    patch_heatmap_requested = Signal()

    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("NodeParamInspector")
        self._node: DagNodeSpec | None = None
        self._desc: DagOpDescriptor | None = None
        self._channels: list[str] = ["Phase", "Fluorescence"]
        self._form: ParamForm | None = None
        self._matrix_editor: _ConvolveMatrixEditor | None = None
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(self.tokens.space(0.7))

        # Node identity card
        self.header_card = QWidget()
        self.header_card.setObjectName("QuickTuneCard")
        hc = QVBoxLayout(self.header_card)
        hc.setContentsMargins(self.tokens.space(0.8), self.tokens.space(0.7), self.tokens.space(0.8), self.tokens.space(0.7))
        hc.setSpacing(4)

        top_row = QHBoxLayout()
        self.icon_label = QLabel()
        top_row.addWidget(self.icon_label)
        self.title_label = QLabel("Select a node")
        self.title_label.setProperty("role", "title")
        top_row.addWidget(self.title_label, 1)
        self.bypass_btn = QToolButton()
        self.bypass_btn.setText("Bypass")
        self.bypass_btn.setCheckable(True)
        self.bypass_btn.setToolTip("Skip this node cleanly without rewiring (Ctrl+B)")
        self.bypass_btn.toggled.connect(self._on_bypass_clicked)
        top_row.addWidget(self.bypass_btn)
        hc.addLayout(top_row)

        self.op_label = QLabel("Click any node in Workflow DAG to inspect & tune its parameters.")
        self.op_label.setProperty("role", "dim")
        self.op_label.setWordWrap(True)
        hc.addWidget(self.op_label)

        self.patch_heatmap_btn = QPushButton("Open Patch Heatmap")
        self.patch_heatmap_btn.setObjectName("NodeOpenPatchHeatmapButton")
        self.patch_heatmap_btn.setProperty("variant", "primary")
        self.patch_heatmap_btn.setToolTip(
            "Inspect full-frame CellSift 224×224 patch scores & 4-channel crops (auto-scores if needed)"
        )
        self.patch_heatmap_btn.setVisible(False)
        self.patch_heatmap_btn.clicked.connect(self.patch_heatmap_requested.emit)
        hc.addWidget(self.patch_heatmap_btn)
        root.addWidget(self.header_card)

        # Dedicated parameter scroll area
        self.form_holder = QWidget()
        self.form_holder.setObjectName("WandFormHolder")
        self.form_layout = QVBoxLayout(self.form_holder)
        self.form_layout.setContentsMargins(0, 0, 0, 0)
        self.form_layout.setSpacing(self.tokens.space(0.5))

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.viewport().setObjectName("WandFormViewport")
        self.scroll.setWidget(self.form_holder)
        root.addWidget(self.scroll, 1)

        # Port footer
        self.ports_label = QLabel("")
        self.ports_label.setProperty("role", "dim")
        self.ports_label.setWordWrap(True)
        root.addWidget(self.ports_label)

        self.set_node(None, None)

    def set_channels(self, channels: Sequence[str]) -> None:
        self._channels = list(channels) or ["Phase"]
        if self._node is not None and self._node.op == "gui.channel_source":
            self.set_node(self._node, self._desc, self._channels)

    def set_node(
        self,
        node: DagNodeSpec | None,
        desc: DagOpDescriptor | None,
        channels: Sequence[str] | None = None,
    ) -> None:
        if channels is not None:
            self._channels = list(channels) or ["Phase"]
        self._node = node
        self._desc = desc
        self._form = None
        self._matrix_editor = None
        self._clear_form_holder()

        if node is None or desc is None:
            self.title_label.setText("No node selected")
            self.icon_label.clear()
            self.op_label.setText("Left-click or right-click any node in the DAG graph to inspect it on napari and tune its parameters.")
            self.bypass_btn.setVisible(False)
            self.patch_heatmap_btn.setVisible(False)
            self.ports_label.setText("")
            return

        icon_name, color = _CAT_STYLE.get(desc.category, ("op-enhance", DARK.text_dim))
        self.icon_label.setPixmap(line_icon(icon_name, color, 16).pixmap(16, 16))
        self.title_label.setText(node.title)
        self.op_label.setText(f"{node.op} · {desc.description}")
        self.bypass_btn.setVisible(bool(desc.inputs))
        self.patch_heatmap_btn.setVisible(node.op == "segment.cellsift_filter")
        self._updating = True
        try:
            self.bypass_btn.setChecked(bool(node.bypass))
        finally:
            self._updating = False

        in_txt = ", ".join(f"{p.name}:{p.kind}" for p in desc.inputs) or "source"
        out_txt = ", ".join(f"{p.name}:{p.kind}" for p in desc.outputs)
        self.ports_label.setText(f"Ports: [{in_txt}] → [{out_txt}]")

        if node.op == "gui.channel_source":
            self._build_channel_source_ui(node)
        else:
            self._build_generic_form_ui(node, desc)

    def _clear_form_holder(self) -> None:
        while self.form_layout.count():
            item = self.form_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _build_channel_source_ui(self, node: DagNodeSpec) -> None:
        qform = QFormLayout()
        qform.setContentsMargins(0, 0, 0, 0)
        qform.setVerticalSpacing(8)
        ch_combo = QComboBox()
        names = list(dict.fromkeys(list(self._channels) + [str(node.params.get("channel", "Phase"))]))
        ch_combo.addItems(names)
        ch_combo.setCurrentText(str(node.params.get("channel", names[0])))
        z_combo = QComboBox()
        z_combo.addItems(["slice", "max", "mean"])
        z_combo.setCurrentText(str(node.params.get("z_project", "slice")))

        def _emit() -> None:
            new_p = {"channel": ch_combo.currentText(), "z_project": z_combo.currentText()}
            node.params = new_p
            self.params_changed.emit(node.id, dict(new_p))

        ch_combo.currentTextChanged.connect(lambda *_: _emit())
        z_combo.currentTextChanged.connect(lambda *_: _emit())
        qform.addRow(QLabel("Image Layer"), ch_combo)
        qform.addRow(QLabel("Z Handling"), z_combo)
        holder = QWidget()
        holder.setLayout(qform)
        self.form_layout.addWidget(holder)
        self.form_layout.addStretch(1)

    def _build_generic_form_ui(self, node: DagNodeSpec, desc: DagOpDescriptor) -> None:
        form = ParamForm(desc.params_model)
        for name, value in node.params.items():
            try:
                widget = form.container[name]
                if isinstance(widget.value, str) and not isinstance(value, str):
                    widget.value = "" if value is None else json.dumps(value)
                else:
                    widget.value = "" if value is None else value
            except Exception:
                continue
        self._form = form

        def _on_changed(*_args: Any) -> None:
            if self._updating or self._node is None:
                return
            try:
                validated = form.validated_params()
            except Exception:
                return
            self._node.params = validated
            if self._matrix_editor is not None:
                self._matrix_editor.set_matrix_json(str(validated.get("kernel_json", "")))
            self.params_changed.emit(self._node.id, dict(validated))

        form.container.changed.connect(_on_changed)

        widgets = list(form.container)
        primary_widgets = widgets[:6]
        adv_widgets = widgets[6:]

        def _make_qform(items: list[Any]) -> QWidget:
            box = QWidget()
            qf = QFormLayout(box)
            qf.setContentsMargins(0, 0, 0, 0)
            qf.setHorizontalSpacing(self.tokens.px(8))
            qf.setVerticalSpacing(self.tokens.px(6))
            qf.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            qf.setRowWrapPolicy(QFormLayout.DontWrapRows)
            qf.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            for w in items:
                lbl = QLabel(w.label or w.name.replace("_", " "))
                lbl.setProperty("role", "dim")
                lbl.setMinimumWidth(self.tokens.px(108))
                native = w.native
                if isinstance(native, QCheckBox):
                    native.setText("")
                native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                native.setMinimumWidth(0)
                native.setMaximumWidth(self.tokens.px(220))
                qf.addRow(lbl, native)
            return box

        if primary_widgets:
            self.form_layout.addWidget(_make_qform(primary_widgets))
        else:
            note = QLabel("This operator has no tunable parameters.")
            note.setProperty("role", "dim")
            self.form_layout.addWidget(note)

        # Dedicated micro-widget: interactive 3x3 matrix for preprocess.convolve
        if node.op == "preprocess.convolve":
            editor = _ConvolveMatrixEditor(str(node.params.get("kernel_json", "")), self.tokens)

            def _on_matrix(kj: str) -> None:
                if self._node is None:
                    return
                self._updating = True
                try:
                    form.container["kernel_preset"].value = "custom"
                    form.container["kernel_json"].value = kj
                    validated = form.validated_params()
                    self._node.params = validated
                finally:
                    self._updating = False
                self.params_changed.emit(self._node.id, dict(self._node.params))

            editor.matrix_changed.connect(_on_matrix)
            self._matrix_editor = editor
            self.form_layout.addWidget(editor)

        if adv_widgets:
            adv_btn = QToolButton()
            adv_btn.setText(f"Advanced parameters ({len(adv_widgets)}) ▸")
            adv_btn.setCheckable(True)
            adv_btn.setChecked(False)
            adv_panel = _make_qform(adv_widgets)
            adv_panel.setVisible(False)

            def _toggle_adv(checked: bool) -> None:
                adv_panel.setVisible(checked)
                adv_btn.setText(
                    f"Advanced parameters ({len(adv_widgets)}) {'▾' if checked else '▸'}"
                )

            adv_btn.toggled.connect(_toggle_adv)
            self.form_layout.addWidget(adv_btn)
            self.form_layout.addWidget(adv_panel)

        self.form_layout.addStretch(1)

    def _on_bypass_clicked(self, checked: bool) -> None:
        if self._updating or self._node is None:
            return
        self._node.bypass = bool(checked)
        self.bypass_toggled.emit(self._node.id, bool(checked))


class WorkflowJsonDialog(QDialog):
    """Hidden on-demand Workflow JSON viewer, exporter, and loader for advanced users."""

    workflow_applied = Signal(object)

    def __init__(
        self,
        workflow: DagWorkflow,
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("WorkflowJsonDialog")
        self.setWindowTitle("momia3 · Workflow JSON Specification")
        self.resize(self.tokens.px(740), self.tokens.px(540))
        self.setStyleSheet(build_stylesheet(self.tokens))

        root = QVBoxLayout(self)
        root.setContentsMargins(self.tokens.space(1.0), self.tokens.space(1.0), self.tokens.space(1.0), self.tokens.space(1.0))
        root.setSpacing(self.tokens.space(0.7))

        desc = QLabel(
            "Complete DAG specification (momia3.pipeline-compatible steps + node layout & parameters). "
            "Copy, save for CLI batch runs, or edit & apply back to the graph."
        )
        desc.setProperty("role", "dim")
        desc.setWordWrap(True)
        root.addWidget(desc)

        self.editor = QPlainTextEdit()
        self.editor.setObjectName("WorkflowJsonEditor")
        root.addWidget(self.editor, 1)

        btn_row = QHBoxLayout()
        copy_btn = QPushButton("Copy JSON")
        copy_btn.setProperty("variant", "ghost")
        copy_btn.clicked.connect(self._copy)
        btn_row.addWidget(copy_btn)

        load_btn = QPushButton("Load File…")
        load_btn.setProperty("variant", "ghost")
        load_btn.clicked.connect(self._load_file)
        btn_row.addWidget(load_btn)

        save_btn = QPushButton("Save .json…")
        save_btn.setProperty("variant", "ghost")
        save_btn.clicked.connect(self._save_file)
        btn_row.addWidget(save_btn)

        btn_row.addStretch(1)

        close_btn = QPushButton("Close")
        close_btn.setProperty("variant", "ghost")
        close_btn.clicked.connect(self.reject)
        btn_row.addWidget(close_btn)

        apply_btn = QPushButton("Apply to DAG")
        apply_btn.setProperty("variant", "primary")
        apply_btn.clicked.connect(self._apply)
        btn_row.addWidget(apply_btn)
        root.addLayout(btn_row)

        self.set_workflow(workflow)

    def set_workflow(self, workflow: DagWorkflow) -> None:
        self.editor.setPlainText(json.dumps(export_workflow_json(workflow), indent=2))

    def _copy(self) -> None:
        from qtpy.QtWidgets import QApplication

        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.editor.toPlainText())

    def _load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open workflow JSON", "", "JSON (*.json)")
        if path:
            self.editor.setPlainText(Path(path).read_text(encoding="utf-8"))

    def _save_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save workflow JSON", "workflow.json", "JSON (*.json)")
        if path:
            Path(path).write_text(self.editor.toPlainText(), encoding="utf-8")

    def _apply(self) -> None:
        try:
            wf = load_workflow_json(self.editor.toPlainText())
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Workflow JSON", str(exc))
            return
        self.workflow_applied.emit(wf)
        self.accept()
