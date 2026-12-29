"""Minimalist 3-column workstation shell for momia3.

Left: Project tree + HyperView channels.
Center: Full-bleed napari canvas with slim ROI/Tools bar and dimension sliders.
Right: Analyze (Presets + Quick Tune + Edit steps popup) and Results tabs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from qtpy.QtCore import QEvent, QSettings, QSize, QTimer, Qt, Signal
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .icons import color_square_icon, line_icon
from .results import ResultsPanel
from .theme import (
    SCALE_PRESETS,
    THEME_PRESETS,
    Tokens,
    apply_app_palette,
    build_stylesheet,
    get_theme_tokens,
    initialize_application,
)

__all__ = ["MainShell", "ThemeSettingsDialog", "launch_shell"]


class _Panel(QFrame):
    def __init__(self, tokens: Tokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens
        self.setProperty("role", "panel")
        self.setFrameShape(QFrame.NoFrame)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(tokens.space(1.2), tokens.space(1.2), tokens.space(1.2), tokens.space(1.2))
        self._layout.setSpacing(tokens.space(0.8))


class _DatasetPanel(_Panel):
    hyperview_popout_requested = Signal()

    def __init__(self, tokens: Tokens, parent: QWidget | None = None) -> None:
        super().__init__(tokens, parent)
        from .project import ProjectSidebar

        self.setObjectName("DatasetPanel")
        self.setMinimumWidth(tokens.px(240))
        self.project = ProjectSidebar(Path.cwd() / "data", tokens, self)
        self._layout.addWidget(self.project, 1)
        hyper_header = QHBoxLayout()
        hyper_header.addWidget(_section("Channels"))
        hyper_header.addStretch(1)
        self.hyperview_popout_button = QToolButton()
        self.hyperview_popout_button.setObjectName("PanelToolButton")
        self.hyperview_popout_button.setIcon(line_icon("popout", "#b8b8b8"))
        self.hyperview_popout_button.setIconSize(QSize(16, 16))
        self.hyperview_popout_button.setFixedSize(24, 24)
        self.hyperview_popout_button.setToolTip("Pop out full channel controls")
        self.hyperview_popout_button.setEnabled(False)
        self.hyperview_popout_button.clicked.connect(self.hyperview_popout_requested.emit)
        hyper_header.addWidget(self.hyperview_popout_button)
        self._layout.addLayout(hyper_header)
        self.hyperview_host = QWidget()
        self._hyperview_layout = QVBoxLayout(self.hyperview_host)
        self._hyperview_layout.setContentsMargins(0, 0, 0, 0)
        self._hyperview_layout.setSpacing(tokens.space(0.4))
        self._layout.addWidget(self.hyperview_host)

    def set_hyperview_controls(self, widget: QWidget) -> None:
        while self._hyperview_layout.count():
            item = self._hyperview_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._hyperview_layout.addWidget(widget)


class _PanelPopoutWindow(QDialog):
    """Generic floating window host for popping out Inspector Tools or Copilot."""

    dock_back_requested = Signal()

    def __init__(
        self,
        title: str,
        object_name: str,
        tokens: Tokens,
        size: tuple[int, int] = (500, 700),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        self.setWindowTitle(title)
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowMinMaxButtonsHint
            | Qt.WindowCloseButtonHint
        )
        self.resize(tokens.px(size[0]), tokens.px(size[1]))
        self.setStyleSheet(build_stylesheet(tokens))
        self._suppress_dock_signal = False
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(
            tokens.space(0.6), tokens.space(0.6), tokens.space(0.6), tokens.space(0.6)
        )
        self._layout.setSpacing(0)

    def set_content_widget(self, widget: QWidget) -> None:
        self._layout.addWidget(widget, 1)

    def release_content_widget(self, widget: QWidget) -> None:
        self._layout.removeWidget(widget)

    def close_silently(self) -> None:
        self._suppress_dock_signal = True
        try:
            self.close()
        finally:
            self._suppress_dock_signal = False

    def closeEvent(self, event) -> None:
        if not self._suppress_dock_signal:
            self.dock_back_requested.emit()
        super().closeEvent(event)


class _DagPopoutWindow(QDialog):
    """Floating maximized/full-screen host when Workflow DAG pops out from the dock."""

    dock_back_requested = Signal()

    def __init__(self, tokens: Tokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkflowDagPopout")
        self.setWindowTitle("momia3 · Workflow DAG Editor")
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowMinMaxButtonsHint
            | Qt.WindowCloseButtonHint
        )
        self.setStyleSheet(build_stylesheet(tokens))
        self._suppress_dock_signal = False
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(tokens.space(0.8), tokens.space(0.8), tokens.space(0.8), tokens.space(0.8))
        self._layout.setSpacing(0)

    def set_dag_widget(self, widget: QWidget) -> None:
        self._layout.addWidget(widget, 1)

    def release_dag_widget(self, widget: QWidget) -> None:
        self._layout.removeWidget(widget)

    def close_silently(self) -> None:
        self._suppress_dock_signal = True
        try:
            self.close()
        finally:
            self._suppress_dock_signal = False

    def closeEvent(self, event) -> None:
        if not self._suppress_dock_signal:
            self.dock_back_requested.emit()
        super().closeEvent(event)


class _ViewerPanel(_Panel):
    magic_wand_toggled = Signal(bool)
    workflow_mode_toggled = Signal(bool)
    reset_view_requested = Signal()
    scene_changed = Signal(int)
    labels_layer_changed = Signal(str)
    roi_requested = Signal()
    plugins_requested = Signal()
    download_weights_requested = Signal()

    def __init__(self, tokens: Tokens, parent: QWidget | None = None) -> None:
        super().__init__(tokens, parent)
        self.setObjectName("ViewerPanel")
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._hyperview = None

        toolbar = QFrame()
        toolbar.setProperty("role", "strip")
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(tokens.space(1.2), tokens.space(0.5), tokens.space(1.0), tokens.space(0.5))
        tb.setSpacing(tokens.space(0.8))

        self._source_label = QLabel("demo · bacteria")
        tb.addWidget(self._source_label)
        self._axes_label = _dim("T · Y · X")
        tb.addWidget(self._axes_label)

        self._scene_combo = QComboBox()
        self._scene_combo.setObjectName("ViewerSceneCombo")
        self._scene_combo.setToolTip("Switch scene / FOV / series in multi-position files")
        self._scene_combo.setVisible(False)
        self._scene_combo.currentIndexChanged.connect(self._on_scene_index)
        tb.addWidget(self._scene_combo)

        self._stage_map_button = QPushButton("Map")
        self._stage_map_button.setObjectName("StageMapToggle")
        self._stage_map_button.setProperty("variant", "ghost")
        self._stage_map_button.setCheckable(True)
        self._stage_map_button.setFocusPolicy(Qt.NoFocus)
        self._stage_map_button.setAutoDefault(False)
        self._stage_map_button.setVisible(False)
        self._stage_map_button.setToolTip("Show / hide Spatial Stage & Multi-FOV Thumbnail Navigator")
        self._stage_map_button.toggled.connect(self._toggle_stage_map)
        tb.addWidget(self._stage_map_button)

        self._labels_layer_combo = QComboBox()
        self._labels_layer_combo.setObjectName("ViewerLabelsLayerCombo")
        self._labels_layer_combo.setToolTip("Switch active project labels/<name> layer")
        self._labels_layer_combo.setVisible(False)
        self._labels_layer_combo.currentIndexChanged.connect(self._on_labels_layer_index)
        tb.addWidget(self._labels_layer_combo)
        tb.addStretch(1)

        self._center_button = QPushButton("Center")
        self._center_button.setObjectName("CenterViewButton")
        self._center_button.setProperty("variant", "ghost")
        self._center_button.setFocusPolicy(Qt.NoFocus)
        self._center_button.setAutoDefault(False)
        self._center_button.setDefault(False)
        self._center_button.setIcon(line_icon("center"))
        self._center_button.setIconSize(QSize(15, 15))
        self._center_button.setToolTip("Center & fit main image in viewport (R / Cmd+0)")
        self._center_button.clicked.connect(self.reset_view_requested.emit)
        tb.addWidget(self._center_button)

        self._magic_button = QPushButton("Magic Wand")
        self._magic_button.setObjectName("MagicWandToggle")
        self._magic_button.setProperty("variant", "ghost")
        self._magic_button.setCheckable(True)
        self._magic_button.setFocusPolicy(Qt.NoFocus)
        self._magic_button.setAutoDefault(False)
        self._magic_button.setDefault(False)
        self._magic_button.setIcon(line_icon("wand"))
        self._magic_button.setIconSize(QSize(15, 15))
        self._magic_button.setToolTip("Toggle interactive ROI box preview")
        self._magic_button.toggled.connect(self.magic_wand_toggled.emit)
        tb.addWidget(self._magic_button)

        self._workflow_button = QPushButton("Workflow")
        self._workflow_button.setObjectName("WorkflowToggle")
        self._workflow_button.setProperty("variant", "ghost")
        self._workflow_button.setCheckable(True)
        self._workflow_button.setFocusPolicy(Qt.NoFocus)
        self._workflow_button.setAutoDefault(False)
        self._workflow_button.setDefault(False)
        self._workflow_button.setIcon(line_icon("steps"))
        self._workflow_button.setIconSize(QSize(15, 15))
        self._workflow_button.setToolTip("Toggle ComfyUI-style interactive Workflow DAG editor")
        self._workflow_button.toggled.connect(self.workflow_mode_toggled.emit)
        tb.addWidget(self._workflow_button)

        self._tools_button = QToolButton()
        self._tools_button.setText("Tools")
        self._tools_button.setFocusPolicy(Qt.NoFocus)
        self._tools_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self._tools_button)
        menu.addAction("ROI Manager", self.roi_requested.emit)
        menu.addAction("Plugins", self.plugins_requested.emit)
        menu.addSeparator()
        menu.addAction("Download Omnipose Weights…", self.download_weights_requested.emit)
        self._tools_button.setMenu(menu)
        tb.addWidget(self._tools_button)

        self._layout.addWidget(toolbar)

        self._stage_map = None
        self._stage_map_host = QFrame()
        self._stage_map_host.setObjectName("StageMapHost")
        self._stage_map_host.setFixedHeight(tokens.px(168))
        self._stage_map_layout = QVBoxLayout(self._stage_map_host)
        self._stage_map_layout.setContentsMargins(0, 0, 0, 0)
        self._stage_map_layout.setSpacing(0)
        self._stage_map_host.setVisible(False)
        self._layout.addWidget(self._stage_map_host)

        self._stage_splitter = QSplitter(Qt.Vertical)
        self._stage_splitter.setObjectName("CenterStageSplitter")
        self._stage_splitter.setChildrenCollapsible(False)

        self._canvas_host = QWidget()
        self._canvas_host.setObjectName("NapariStageHost")
        self._canvas_layout = QVBoxLayout(self._canvas_host)
        self._canvas_layout.setContentsMargins(0, 0, 0, 0)
        self._canvas_layout.setSpacing(0)

        self._placeholder = QLabel("Viewer loads on first show")
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setStyleSheet("color: #9e9e9e;")
        self._canvas_layout.addWidget(self._placeholder, 1)

        self._dimension_host = QWidget()
        self._dimension_layout = QVBoxLayout(self._dimension_host)
        self._dimension_layout.setContentsMargins(0, 0, 0, 0)
        self._dimension_layout.setSpacing(0)
        self._canvas_layout.addWidget(self._dimension_host)

        self._dag_host = QWidget()
        self._dag_host.setObjectName("WorkflowDagDock")
        self._dag_host.setMinimumHeight(tokens.px(120))
        self._dag_layout = QVBoxLayout(self._dag_host)
        self._dag_layout.setContentsMargins(0, 0, 0, 0)
        self._dag_layout.setSpacing(0)
        self._dag_host.setVisible(False)

        self._stage_splitter.addWidget(self._canvas_host)
        self._stage_splitter.addWidget(self._dag_host)
        self._stage_splitter.setStretchFactor(0, 1)
        self._stage_splitter.setStretchFactor(1, 1)
        self._layout.addWidget(self._stage_splitter, 1)

    def ensure_hyperview(self):
        if self._hyperview is not None:
            return self._hyperview
        from .hyperview import HyperViewWidget

        self._placeholder.hide()
        self._hyperview = HyperViewWidget(self.tokens, self._canvas_host)
        self._canvas_layout.insertWidget(0, self._hyperview, 1)
        return self._hyperview

    def set_dimension_controls(self, widget: QWidget) -> None:
        while self._dimension_layout.count():
            item = self._dimension_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._dimension_layout.addWidget(widget)

    def set_dag_widget(self, widget: QWidget) -> None:
        while self._dag_layout.count():
            item = self._dag_layout.takeAt(0)
            w = item.widget()
            if w is not None and w is not widget:
                w.deleteLater()
        self._dag_layout.addWidget(widget, 1)

    def release_dag_widget(self, widget: QWidget) -> None:
        self._dag_layout.removeWidget(widget)

    def apply_even_split(self) -> None:
        """Give Napari and the docked Workflow DAG an exact 50% / 50% vertical split."""
        if not self._dag_host.isVisible():
            return
        total = max(self.tokens.px(320), self._stage_splitter.height() or (self.height() - self.tokens.px(36)))
        half = total // 2
        self._stage_splitter.setSizes([half, max(self.tokens.px(120), total - half)])

    def set_workflow_visible(self, visible: bool) -> None:
        self._dag_host.setVisible(visible)
        if visible:
            self.apply_even_split()
            QTimer.singleShot(0, self.apply_even_split)

    def set_source_info(
        self,
        text: str,
        axes: str | None = None,
        scenes: tuple[str, ...] = (),
        scene_index: int = 0,
    ) -> None:
        self._source_label.setText(text)
        if axes is not None:
            self._axes_label.setText(" · ".join(axes))
        self._scene_combo.blockSignals(True)
        self._scene_combo.clear()
        if len(scenes) > 1:
            self._scene_combo.addItems(list(scenes))
            self._scene_combo.setCurrentIndex(max(0, min(scene_index, len(scenes) - 1)))
            self._scene_combo.setVisible(True)
            self._stage_map_button.setText(f"Map ({len(scenes)})")
            self._stage_map_button.setVisible(True)
        else:
            self._scene_combo.setVisible(False)
            self._stage_map_button.setVisible(False)
            self._stage_map_button.setChecked(False)
            self._stage_map_host.setVisible(False)
        self._scene_combo.blockSignals(False)

    def ensure_stage_map(self):
        if self._stage_map is not None:
            return self._stage_map
        from .stage_map import StageMapWidget

        widget = StageMapWidget(self.tokens, self._stage_map_host)
        widget.scene_selected.connect(self.scene_changed.emit)
        self._stage_map_layout.addWidget(widget, 1)
        self._stage_map = widget
        return widget

    def _toggle_stage_map(self, visible: bool) -> None:
        self._stage_map_host.setVisible(bool(visible))
        if visible and self._stage_map is not None:
            QTimer.singleShot(0, self._stage_map.fit_stage)

    def dispose_stage_map(self) -> None:
        if self._stage_map is not None:
            self._stage_map.dispose()

    def _on_scene_index(self, index: int) -> None:
        if index >= 0:
            if self._stage_map is not None:
                self._stage_map.set_active_scene(index)
            self.scene_changed.emit(index)

    def set_labels_layers(
        self,
        layer_names: list[str] | tuple[str, ...],
        active: str | None = None,
    ) -> None:
        names = [str(n) for n in layer_names if str(n)]
        self._labels_layer_combo.blockSignals(True)
        self._labels_layer_combo.clear()
        if names:
            for name in names:
                self._labels_layer_combo.addItem(f"labels/{name}", name)
            idx = names.index(active) if (active and active in names) else 0
            self._labels_layer_combo.setCurrentIndex(idx)
            self._labels_layer_combo.setVisible(len(names) >= 1)
        else:
            self._labels_layer_combo.setVisible(False)
        self._labels_layer_combo.blockSignals(False)

    def _on_labels_layer_index(self, index: int) -> None:
        if index >= 0:
            name = self._labels_layer_combo.itemData(index)
            if name:
                self.labels_layer_changed.emit(str(name))


class _InspectorPanel(_Panel):
    def __init__(self, tokens: Tokens, parent: QWidget | None = None) -> None:
        super().__init__(tokens, parent)
        from .agent_panel import AgentCopilotPanel

        self.setObjectName("InspectorPanel")
        self.setMinimumWidth(tokens.px(380))
        self.tabs = QTabWidget()
        self.tabs.setObjectName("InspectorTabs")

        self._analyze_stack = QStackedWidget()
        self._analyze_stack.setObjectName("AnalyzeStack")

        self._pipeline_host = QWidget()
        self._pipeline_layout = QVBoxLayout(self._pipeline_host)
        self._pipeline_layout.setContentsMargins(0, 0, 0, 0)
        self._pipeline_placeholder = _dim("Analyze controls load on first show.")
        self._pipeline_placeholder.setAlignment(Qt.AlignCenter)
        self._pipeline_layout.addWidget(self._pipeline_placeholder)

        self._dag_inspector_host = QWidget()
        self._dag_inspector_layout = QVBoxLayout(self._dag_inspector_host)
        self._dag_inspector_layout.setContentsMargins(0, 0, 0, 0)
        self._dag_inspector_placeholder = _dim("Click a DAG node to inspect its parameters.")
        self._dag_inspector_placeholder.setAlignment(Qt.AlignCenter)
        self._dag_inspector_layout.addWidget(self._dag_inspector_placeholder)

        self._analyze_stack.addWidget(self._pipeline_host)
        self._analyze_stack.addWidget(self._dag_inspector_host)

        self._analyze_container = QWidget()
        ac_lay = QVBoxLayout(self._analyze_container)
        ac_lay.setContentsMargins(0, 0, 0, 0)
        ac_lay.setSpacing(tokens.space(0.5))
        cs_strip = QHBoxLayout()
        cs_strip.setContentsMargins(0, 0, 0, 0)
        self.analyze_patch_heatmap_btn = QPushButton("Open Patch Heatmap")
        self.analyze_patch_heatmap_btn.setObjectName("AnalyzeOpenPatchHeatmapButton")
        self.analyze_patch_heatmap_btn.setProperty("variant", "primary")
        self.analyze_patch_heatmap_btn.setToolTip(
            "Open interactive CellSift 224×224 Patch Score Heatmap (auto-runs CellSift if not yet scored)"
        )
        cs_strip.addWidget(self.analyze_patch_heatmap_btn, 1)
        ac_lay.addLayout(cs_strip)
        ac_lay.addWidget(self._analyze_stack, 1)

        self.results_panel = ResultsPanel(tokens, self)
        self.tabs.addTab(self._analyze_container, "Analyze")
        self.tabs.addTab(self.results_panel, "Results")

        # Corner pop-out button on InspectorTabs header
        self.tools_popout_btn = QToolButton()
        self.tools_popout_btn.setObjectName("InspectorToolsPopoutButton")
        self.tools_popout_btn.setIcon(line_icon("popout", tokens.palette.text, 13))
        self.tools_popout_btn.setIconSize(QSize(13, 13))
        self.tools_popout_btn.setToolTip("Pop out Inspector Tools into a separate floating window")
        self.tools_popout_btn.setFocusPolicy(Qt.NoFocus)
        self.tools_popout_btn.clicked.connect(self.toggle_tools_popout)
        self.tabs.setCornerWidget(self.tools_popout_btn, Qt.TopRightCorner)

        # Dock hosts so either Inspector Tools or Copilot can pop out cleanly
        self._tools_popout_win: _PanelPopoutWindow | None = None
        self._copilot_popout_win: _PanelPopoutWindow | None = None
        self._tools_popped_out = False
        self._copilot_popped_out = False

        self._tools_dock_host = QWidget()
        self._tools_dock_layout = QVBoxLayout(self._tools_dock_host)
        self._tools_dock_layout.setContentsMargins(0, 0, 0, 0)
        self._tools_dock_layout.setSpacing(0)
        self._tools_placeholder = QFrame()
        self._tools_placeholder.setProperty("role", "strip")
        tp_lay = QHBoxLayout(self._tools_placeholder)
        tp_lay.setContentsMargins(tokens.space(0.8), tokens.space(0.35), tokens.space(0.6), tokens.space(0.35))
        tp_lay.addWidget(_dim("Inspector Tools popped out"))
        tp_lay.addStretch(1)
        tp_dock_btn = QPushButton("Dock Back")
        tp_dock_btn.setProperty("variant", "ghost")
        tp_dock_btn.clicked.connect(lambda: self.set_tools_popped_out(False))
        tp_lay.addWidget(tp_dock_btn)
        self._tools_placeholder.setVisible(False)
        self._tools_dock_layout.addWidget(self._tools_placeholder)
        self._tools_dock_layout.addWidget(self.tabs, 1)

        self.copilot_panel = AgentCopilotPanel(tokens, self)
        self.copilot_panel.collapse_toggled.connect(self._on_copilot_collapsed)
        self.copilot_panel.popout_requested.connect(self.toggle_copilot_popout)

        self._copilot_dock_host = QWidget()
        self._copilot_dock_layout = QVBoxLayout(self._copilot_dock_host)
        self._copilot_dock_layout.setContentsMargins(0, 0, 0, 0)
        self._copilot_dock_layout.setSpacing(0)
        self._copilot_placeholder = QFrame()
        self._copilot_placeholder.setProperty("role", "strip")
        cp_lay = QHBoxLayout(self._copilot_placeholder)
        cp_lay.setContentsMargins(tokens.space(0.8), tokens.space(0.35), tokens.space(0.6), tokens.space(0.35))
        cp_lay.addWidget(_dim("✦ Copilot popped out"))
        cp_lay.addStretch(1)
        cp_dock_btn = QPushButton("Dock Back")
        cp_dock_btn.setProperty("variant", "ghost")
        cp_dock_btn.clicked.connect(lambda: self.set_copilot_popped_out(False))
        cp_lay.addWidget(cp_dock_btn)
        self._copilot_placeholder.setVisible(False)
        self._copilot_dock_layout.addWidget(self._copilot_placeholder)
        self._copilot_dock_layout.addWidget(self.copilot_panel, 1)

        self.vertical_splitter = QSplitter(Qt.Vertical)
        self.vertical_splitter.setObjectName("InspectorVerticalSplitter")
        self.vertical_splitter.setChildrenCollapsible(False)
        self.vertical_splitter.addWidget(self._tools_dock_host)
        self.vertical_splitter.addWidget(self._copilot_dock_host)
        self.vertical_splitter.setStretchFactor(0, 2)
        self.vertical_splitter.setStretchFactor(1, 1)
        self.vertical_splitter.setSizes([tokens.px(440), tokens.px(230)])
        self._layout.addWidget(self.vertical_splitter, 1)

    def _rebalance_vertical_splitter(self) -> None:
        total = max(320, self.vertical_splitter.height() or 670)
        strip_h = self.tokens.px(36)
        if self._tools_popped_out and not self._copilot_popped_out:
            self.vertical_splitter.setSizes([strip_h, max(180, total - strip_h)])
        elif self._copilot_popped_out and not self._tools_popped_out:
            self.vertical_splitter.setSizes([max(180, total - strip_h), strip_h])
        elif self._copilot_panel_collapsed():
            self.vertical_splitter.setSizes([max(180, total - strip_h), strip_h])
        else:
            top_h = int(total * 0.65)
            self.vertical_splitter.setSizes([top_h, max(160, total - top_h)])

    def _copilot_panel_collapsed(self) -> bool:
        return bool(getattr(self.copilot_panel, "_collapsed", False))

    def toggle_tools_popout(self) -> None:
        self.set_tools_popped_out(not self._tools_popped_out)

    def set_tools_popped_out(self, popped: bool) -> None:
        popped = bool(popped)
        if popped == self._tools_popped_out:
            return
        self._tools_popped_out = popped
        if popped:
            if self._tools_popout_win is None:
                win = _PanelPopoutWindow(
                    "momia3 · Inspector Tools",
                    "InspectorToolsPopout",
                    self.tokens,
                    size=(520, 740),
                    parent=self.window(),
                )
                win.dock_back_requested.connect(lambda: self.set_tools_popped_out(False))
                self._tools_popout_win = win
            self._tools_dock_layout.removeWidget(self.tabs)
            self._tools_placeholder.setVisible(True)
            self._tools_popout_win.set_content_widget(self.tabs)
            self.tabs.show()
            self.tools_popout_btn.setToolTip("Dock Inspector Tools back into right sidebar")
            self._tools_popout_win.show()
            self._tools_popout_win.raise_()
            self._tools_popout_win.activateWindow()
        else:
            if self._tools_popout_win is not None:
                self._tools_popout_win.release_content_widget(self.tabs)
                self._tools_popout_win.close_silently()
            self._tools_placeholder.setVisible(False)
            self._tools_dock_layout.addWidget(self.tabs, 1)
            self.tabs.show()
            self.tools_popout_btn.setToolTip("Pop out Inspector Tools into a separate floating window")
        self._rebalance_vertical_splitter()

    def toggle_copilot_popout(self) -> None:
        self.set_copilot_popped_out(not self._copilot_popped_out)

    def set_copilot_popped_out(self, popped: bool) -> None:
        popped = bool(popped)
        if popped == self._copilot_popped_out:
            return
        self._copilot_popped_out = popped
        if popped:
            if self._copilot_popout_win is None:
                win = _PanelPopoutWindow(
                    "momia3 · Copilot",
                    "CopilotPopout",
                    self.tokens,
                    size=(480, 700),
                    parent=self.window(),
                )
                win.dock_back_requested.connect(lambda: self.set_copilot_popped_out(False))
                self._copilot_popout_win = win
            self._copilot_dock_layout.removeWidget(self.copilot_panel)
            self._copilot_placeholder.setVisible(True)
            self._copilot_popout_win.set_content_widget(self.copilot_panel)
            self.copilot_panel.set_popped_out(True)
            self.copilot_panel.show()
            self._copilot_popout_win.show()
            self._copilot_popout_win.raise_()
            self._copilot_popout_win.activateWindow()
        else:
            if self._copilot_popout_win is not None:
                self._copilot_popout_win.release_content_widget(self.copilot_panel)
                self._copilot_popout_win.close_silently()
            self._copilot_placeholder.setVisible(False)
            self._copilot_dock_layout.addWidget(self.copilot_panel, 1)
            self.copilot_panel.set_popped_out(False)
            self.copilot_panel.show()
        self._rebalance_vertical_splitter()

    def close_popouts(self) -> None:
        if self._tools_popout_win is not None:
            self._tools_popout_win.close_silently()
            self._tools_popout_win = None
        if self._copilot_popout_win is not None:
            self._copilot_popout_win.close_silently()
            self._copilot_popout_win = None

    def _on_copilot_collapsed(self, _collapsed: bool) -> None:
        self._rebalance_vertical_splitter()

    def set_pipeline_widget(self, widget: QWidget) -> None:
        while self._pipeline_layout.count():
            item = self._pipeline_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._pipeline_layout.addWidget(widget)

    def set_workflow_inspector_widget(self, widget: QWidget) -> None:
        while self._dag_inspector_layout.count():
            item = self._dag_inspector_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._dag_inspector_layout.addWidget(widget)

    def set_analyze_mode(self, workflow_mode: bool) -> None:
        self._analyze_stack.setCurrentIndex(1 if workflow_mode else 0)

    def add_tab(self, title: str, widget: QWidget) -> None:
        self.tabs.addTab(widget, title)


class ThemeSettingsDialog(QDialog):
    """Live theme & UI scale switcher for momia3."""

    appearance_changed = Signal(str, str)  # (theme_id, scale_id)

    def __init__(
        self,
        theme_id: str,
        scale_id: str,
        tokens: Tokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ThemeSettingsDialog")
        self.setWindowTitle("Appearance & Theme Settings")
        self.setMinimumWidth(tokens.px(420))
        self._theme_id = theme_id if theme_id in THEME_PRESETS else "obsidian"
        self._scale_id = scale_id if scale_id in SCALE_PRESETS else "normal"
        self.setStyleSheet(build_stylesheet(tokens))

        root = QVBoxLayout(self)
        root.setContentsMargins(tokens.space(1.4), tokens.space(1.4), tokens.space(1.4), tokens.space(1.4))
        root.setSpacing(tokens.space(1.0))

        hdr = QLabel("WORKSTATION THEME")
        hdr.setProperty("role", "section")
        root.addWidget(hdr)

        self._theme_group = QButtonGroup(self)
        self._theme_group.setExclusive(True)
        self._cards: dict[str, QPushButton] = {}
        for tid, (label, desc, pal) in THEME_PRESETS.items():
            btn = QPushButton(f"  {label}\n  {desc}")
            btn.setObjectName("ThemeCardButton")
            btn.setCheckable(True)
            btn.setChecked(tid == self._theme_id)
            btn.setIcon(color_square_icon(pal.accent, 18))
            btn.setIconSize(QSize(18, 18))
            btn.setFocusPolicy(Qt.NoFocus)
            btn.clicked.connect(lambda _c=False, t=tid: self._select_theme(t))
            self._theme_group.addButton(btn)
            self._cards[tid] = btn
            root.addWidget(btn)

        scale_row = QHBoxLayout()
        scale_row.setSpacing(tokens.space(0.8))
        scale_lbl = QLabel("UI Scale")
        scale_lbl.setProperty("role", "title")
        scale_row.addWidget(scale_lbl)
        self.scale_combo = QComboBox()
        for sid, factor in SCALE_PRESETS.items():
            self.scale_combo.addItem(f"{sid.capitalize()} ({int(round(factor * 100))}%)", sid)
        idx = self.scale_combo.findData(self._scale_id)
        if idx >= 0:
            self.scale_combo.setCurrentIndex(idx)
        self.scale_combo.currentIndexChanged.connect(self._on_scale_changed)
        scale_row.addWidget(self.scale_combo, 1)
        root.addLayout(scale_row)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("Done")
        close_btn.setProperty("variant", "primary")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

    def _select_theme(self, theme_id: str) -> None:
        self._theme_id = theme_id
        self.appearance_changed.emit(self._theme_id, self._scale_id)

    def _on_scale_changed(self, _index: int) -> None:
        sid = self.scale_combo.currentData()
        if sid:
            self._scale_id = str(sid)
            self.appearance_changed.emit(self._theme_id, self._scale_id)

    def sync_tokens(self, theme_id: str, scale_id: str, tokens: Tokens) -> None:
        self._theme_id = theme_id
        self._scale_id = scale_id
        self.setStyleSheet(build_stylesheet(tokens))
        for tid, btn in self._cards.items():
            btn.blockSignals(True)
            btn.setChecked(tid == theme_id)
            btn.blockSignals(False)


class _AppToolBar(QFrame):
    """Slim top application toolbar for Project actions, modes, Inspector & Theme Settings."""

    open_folder_requested = Signal()
    init_project_requested = Signal()
    save_labels_requested = Signal()
    magic_wand_toggled = Signal(bool)
    workflow_toggled = Signal(bool)
    cell_edit_toggled = Signal(bool)
    inspector_toggled = Signal(bool)
    roi_manager_requested = Signal()
    plate_map_requested = Signal()
    plugins_requested = Signal()
    theme_settings_requested = Signal()
    theme_quick_selected = Signal(str)

    def __init__(self, theme_id: str, tokens: Tokens, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AppToolBar")
        self.setFixedHeight(tokens.px(38))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(tokens.space(1.0), tokens.space(0.4), tokens.space(1.0), tokens.space(0.4))
        lay.setSpacing(tokens.space(0.6))

        mark = QLabel("m3")
        mark.setObjectName("BrandMark")
        lay.addWidget(mark)
        brand = QLabel("momia3")
        brand.setObjectName("BrandName")
        lay.addWidget(brand)
        self.project_badge = QLabel("Folder")
        self.project_badge.setProperty("role", "chip")
        lay.addWidget(self.project_badge)

        lay.addWidget(self._divider())

        self.open_btn = self._tb_btn("folder", "Open", "Open image folder or .momia3 Project", self.open_folder_requested.emit)
        lay.addWidget(self.open_btn)
        self.init_proj_btn = self._tb_btn("layers", "Init Project", "Initialize .momia3 Project from folder", self.init_project_requested.emit)
        lay.addWidget(self.init_proj_btn)
        self.save_labels_btn = self._tb_btn("save", "Save Labels", "Save active Labels layer back into Project", self.save_labels_requested.emit)
        self.save_labels_btn.setEnabled(False)
        lay.addWidget(self.save_labels_btn)
        self.plate_map_btn = self._tb_btn(
            "layers",
            "Plate Map",
            "Open interactive 96/384-well Plate Map navigator",
            self.plate_map_requested.emit,
        )
        self.plate_map_btn.setObjectName("PlateMapButton")
        self.plate_map_btn.setProperty("hasPlates", False)
        lay.addWidget(self.plate_map_btn)

        lay.addStretch(1)

        self.wand_btn = self._tb_btn("wand", "Magic Wand", "Toggle ROI live preview", None, checkable=True)
        self.wand_btn.toggled.connect(self.magic_wand_toggled.emit)
        lay.addWidget(self.wand_btn)

        self.workflow_btn = self._tb_btn("steps", "Workflow", "Toggle ComfyUI-style Workflow DAG", None, checkable=True)
        self.workflow_btn.toggled.connect(self.workflow_toggled.emit)
        lay.addWidget(self.workflow_btn)

        self.cell_edit_btn = self._tb_btn(
            "op-geometry",
            "Cell Edit",
            "Toggle A/B single-cell interaction (click select, Shift+click multi, right-click or Del/M/S to edit)",
            None,
            checkable=True,
        )
        self.cell_edit_btn.toggled.connect(self.cell_edit_toggled.emit)
        lay.addWidget(self.cell_edit_btn)

        self.roi_btn = self._tb_btn("image", "ROI", "Open ROI Manager", self.roi_manager_requested.emit)
        lay.addWidget(self.roi_btn)
        self.plugins_btn = self._tb_btn("plugin", "Plugins", "Open Plugin Manager", self.plugins_requested.emit)
        lay.addWidget(self.plugins_btn)

        lay.addWidget(self._divider())

        self.inspector_btn = self._tb_btn("sidebar", "Inspector", "Show / hide Right Inspector Panel", None, checkable=True, checked=True)
        self.inspector_btn.setObjectName("InspectorToggle")
        self.inspector_btn.toggled.connect(self.inspector_toggled.emit)
        lay.addWidget(self.inspector_btn)

        self.theme_btn = QToolButton()
        self.theme_btn.setObjectName("ThemeSettingsButton")
        self.theme_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.theme_btn.setIcon(line_icon("palette", tokens.palette.text, 15))
        self.theme_btn.setIconSize(QSize(15, 15))
        self.theme_btn.setFocusPolicy(Qt.NoFocus)
        self.theme_btn.setToolTip("Theme & Appearance Settings (right-click or click for quick presets)")
        self.theme_btn.clicked.connect(self.theme_settings_requested.emit)
        menu = QMenu(self.theme_btn)
        for tid, (tname, _desc, _pal) in THEME_PRESETS.items():
            menu.addAction(tname, lambda _c=False, t=tid: self.theme_quick_selected.emit(t))
        menu.addSeparator()
        menu.addAction("Theme Settings…", self.theme_settings_requested.emit)
        self.theme_btn.setContextMenuPolicy(Qt.CustomContextMenu)
        self.theme_btn.customContextMenuRequested.connect(
            lambda pos: menu.exec(self.theme_btn.mapToGlobal(pos))
        )
        self.update_theme_label(theme_id, tokens)
        lay.addWidget(self.theme_btn)

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setObjectName("ToolDivider")
        line.setFixedWidth(1)
        line.setFixedHeight(18)
        return line

    @staticmethod
    def _tb_btn(
        icon: str,
        text: str,
        tooltip: str,
        callback,
        *,
        checkable: bool = False,
        checked: bool = False,
    ) -> QToolButton:
        btn = QToolButton()
        btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        btn.setIcon(line_icon(icon, "#cbd5e1", 14))
        btn.setIconSize(QSize(14, 14))
        btn.setText(text)
        btn.setToolTip(tooltip)
        btn.setFocusPolicy(Qt.NoFocus)
        btn.setCheckable(checkable)
        if checkable:
            btn.setChecked(checked)
        if callback is not None:
            btn.clicked.connect(callback)
        return btn

    def update_theme_label(self, theme_id: str, tokens: Tokens) -> None:
        title = THEME_PRESETS.get(theme_id, ("Obsidian Precision",))[0].split()[0]
        self.theme_btn.setText(f"Theme · {title}")
        self.theme_btn.setIcon(line_icon("palette", tokens.palette.text, 15))
        self.setFixedHeight(tokens.px(38))


class MainShell(QWidget):
    """Minimalist 3-column workstation shell for momia3."""

    theme_changed = Signal(str, str)  # (theme_id, scale_id)

    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme_id, self._scale_id = self._load_saved_appearance()
        self.tokens = tokens if tokens is not None else get_theme_tokens(self._theme_id, self._scale_id)
        if tokens is not None:
            self._theme_id = getattr(tokens, "theme_id", "classic")
        initialize_application(tokens=self.tokens)
        self.setObjectName("ShellRoot")
        self.setWindowTitle("momia3")
        self.setMinimumSize(self.tokens.px(1100), self.tokens.px(680))
        self.setStyleSheet(build_stylesheet(self.tokens))
        self._roi_window = None
        self._roi_session = None
        self._plugin_dialog = None
        self._plugins = None
        self._plugin_context = None
        self._hyperview_controls = None
        self._hyperview_dimensions = None
        self._hyperview_popout = None
        self._theme_dialog: ThemeSettingsDialog | None = None
        self._splitter_initialized = False
        self._composer = None
        self._workflow_mode = False
        self._cell_edit_mode = False
        self._split_draw_mode = False
        self._selected_cell_ids: list[int] = []
        self._hover_cell_id: int = 0
        self._cell_overlay: Any | None = None
        self._label_caches: dict[tuple[int, tuple[int, ...]], Any] = {}
        self._label_histories: dict[tuple[int, tuple[int, ...]], Any] = {}
        self._active_project_labels_name: str | None = None
        self._active_labels_layer_ref: Any | None = None
        self._cell_mouse_hooked = False
        self._viewer_events_hooked = False
        self._viewer_keys_hooked = False
        self._filtered_key_targets: list[Any] = []
        self._workflow_popped_out = False
        self._workflow_dag = None
        self._dag_popout = None
        self._node_inspector = None
        self._agent_controller = None
        self._cellsift_inspector = None
        self._plate_viewer = None
        self._last_cellsift_patches = None
        self._last_cellsift_summary: dict[str, Any] = {}
        self._last_cellsift_thresholds: tuple[float, float] = (0.30, 0.60)
        self._last_cellsift_source_key: str | None = None
        self._last_cellsift_channel_map: dict[str, str | None] | None = None
        self._current_image_path: str | None = None
        self._active_project = None
        self._active_fov_id: int | None = None
        self._pending_initial_project_fov: int | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(self.tokens.space(0.8), self.tokens.space(0.8), self.tokens.space(0.8), self.tokens.space(0.8))
        root.setSpacing(self.tokens.space(0.6))

        toolbar = _AppToolBar(self._theme_id, self.tokens, self)
        self._app_toolbar = toolbar
        root.addWidget(toolbar)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("MainSplitter")
        splitter.setChildrenCollapsible(False)
        self._splitter = splitter

        dataset = _DatasetPanel(self.tokens)
        dataset.hyperview_popout_requested.connect(self._popout_hyperview_controls)
        dataset.project.image_selected.connect(self._load_project_image)
        dataset.project.fov_selected.connect(self._load_project_fov)
        dataset.project.save_labels_requested.connect(self.save_active_labels_to_project)
        dataset.project.plate_map_requested.connect(self.open_plate_viewer)
        dataset.project.project_changed.connect(self._on_project_changed)
        dataset.project.calibration_updated.connect(self._on_project_calibration_updated)
        self._dataset_panel = dataset

        viewer = _ViewerPanel(self.tokens)
        viewer.magic_wand_toggled.connect(self._on_magic_wand_toggled)
        viewer.workflow_mode_toggled.connect(self.set_workflow_mode)
        viewer.reset_view_requested.connect(self.reset_main_view)
        viewer.scene_changed.connect(self._on_scene_changed)
        viewer.labels_layer_changed.connect(self._on_project_labels_layer_selected)
        viewer.roi_requested.connect(self.open_roi_manager)
        viewer.plugins_requested.connect(self.open_plugins)
        viewer.download_weights_requested.connect(self.open_omnipose_weights_dialog)
        self._viewer_panel = viewer

        inspector = _InspectorPanel(self.tokens)
        inspector.results_panel.patch_heatmap_requested.connect(
            lambda: self.open_cellsift_patch_inspector()
        )
        inspector.analyze_patch_heatmap_btn.clicked.connect(
            lambda _c=False: self.open_cellsift_patch_inspector()
        )
        self._inspector = inspector

        # Wire AppToolBar controls cleanly to existing panels & actions
        toolbar.open_folder_requested.connect(dataset.project._choose_project)
        toolbar.init_project_requested.connect(dataset.project._init_project_dialog)
        toolbar.save_labels_requested.connect(self.save_active_labels_to_project)
        toolbar.magic_wand_toggled.connect(self._on_magic_wand_toggled)
        toolbar.workflow_toggled.connect(self.set_workflow_mode)
        toolbar.cell_edit_toggled.connect(self.set_cell_edit_mode)
        toolbar.roi_manager_requested.connect(self.open_roi_manager)
        toolbar.plate_map_requested.connect(self.open_plate_viewer)
        toolbar.plugins_requested.connect(self.open_plugins)
        toolbar.inspector_toggled.connect(self.set_inspector_visible)
        toolbar.theme_settings_requested.connect(self.open_theme_settings)
        toolbar.theme_quick_selected.connect(lambda tid: self.apply_theme(tid, self._scale_id))
        self._sync_project_toolbar_state(dataset.project.active_project)

        splitter.addWidget(dataset)
        splitter.addWidget(viewer)
        splitter.addWidget(inspector)
        splitter.setSizes([self.tokens.px(230), self.tokens.px(750), self.tokens.px(410)])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        root.addWidget(splitter, 1)

        from .agent_controller import GuiActionController

        self._agent_controller = GuiActionController(self)
        inspector.copilot_panel.set_controller(self._agent_controller)

        self._load_plugins()

    @staticmethod
    def _load_saved_appearance() -> tuple[str, str]:
        try:
            settings = QSettings("momia3", "Appearance")
            tid = str(settings.value("theme_id", "obsidian"))
            sid = str(settings.value("scale_id", "normal"))
            return (
                tid if tid in THEME_PRESETS else "obsidian",
                sid if sid in SCALE_PRESETS else "normal",
            )
        except Exception:
            return "obsidian", "normal"

    def set_inspector_visible(self, visible: bool) -> None:
        """Show or collapse the right Inspector drawer for maximum canvas space."""
        target = bool(visible)
        self._inspector.setVisible(target)
        btn = self._app_toolbar.inspector_btn
        if btn.isChecked() != target:
            btn.blockSignals(True)
            btn.setChecked(target)
            btn.blockSignals(False)

    def apply_theme(self, theme_id: str, scale_id: str | None = None) -> Tokens:
        """Switch workstation theme & UI scale live across every panel and dialog."""
        tid = theme_id if theme_id in THEME_PRESETS else "obsidian"
        sid = (scale_id or self._scale_id) if (scale_id or self._scale_id) in SCALE_PRESETS else "normal"
        self._theme_id = tid
        self._scale_id = sid
        self.tokens = get_theme_tokens(tid, sid)
        apply_app_palette(QApplication.instance(), self.tokens)
        qss = build_stylesheet(self.tokens)
        self.setStyleSheet(qss)
        self._app_toolbar.update_theme_label(tid, self.tokens)

        for widget in (
            self._dataset_panel,
            self._dataset_panel.project,
            self._viewer_panel,
            self._inspector,
            self._inspector.results_panel,
            self._composer,
            self._node_inspector,
            self._hyperview_controls,
            self._hyperview_dimensions,
            self._dag_popout,
            self._inspector._tools_popout_win,
            self._inspector._copilot_popout_win,
            self._hyperview_popout,
            self._plugin_dialog,
            self._roi_window,
            self._cellsift_inspector,
            self._plate_viewer,
        ):
            if widget is not None:
                try:
                    widget.tokens = self.tokens
                except Exception:
                    pass
                widget.setStyleSheet(qss)

        if self._roi_window is not None and hasattr(self._roi_window, "apply_tokens"):
            self._roi_window.apply_tokens(self.tokens)
        if self._cell_overlay is not None:
            self._cell_overlay.apply_tokens(self.tokens)
            self._refresh_cell_overlay()
        if self._workflow_dag is not None:
            self._workflow_dag.set_tokens(self.tokens)
        if getattr(self._inspector, "copilot_panel", None) is not None:
            self._inspector.copilot_panel.set_tokens(self.tokens)
        if self._theme_dialog is not None:
            self._theme_dialog.sync_tokens(tid, sid, self.tokens)

        try:
            settings = QSettings("momia3", "Appearance")
            settings.setValue("theme_id", tid)
            settings.setValue("scale_id", sid)
        except Exception:
            pass
        self.theme_changed.emit(tid, sid)
        return self.tokens

    def open_theme_settings(self) -> None:
        """Open the live Appearance & Theme Settings dialog."""
        if self._theme_dialog is None:
            dlg = ThemeSettingsDialog(self._theme_id, self._scale_id, self.tokens, self)
            dlg.appearance_changed.connect(self.apply_theme)
            self._theme_dialog = dlg
        else:
            self._theme_dialog.sync_tokens(self._theme_id, self._scale_id, self.tokens)
        self._theme_dialog.show()
        self._theme_dialog.raise_()
        self._theme_dialog.activateWindow()

    def _ensure_roi_session(self):
        from .roi_manager import ROISession

        if self._roi_session is None:
            self._roi_session = ROISession()
        return self._roi_session

    def _active_labels_layer(self) -> Any | None:
        hv = self._viewer_panel._hyperview
        if hv is None:
            return None
        viewer = hv.viewer
        active = getattr(getattr(viewer.layers, "selection", None), "active", None)
        if active is not None and active.__class__.__name__ == "Labels" and active in viewer.layers:
            return active
        for candidate in ("Labels (Project)", "Labels"):
            if candidate in viewer.layers:
                lyr = viewer.layers[candidate]
                if lyr.__class__.__name__ == "Labels" and getattr(lyr, "visible", True):
                    return lyr
        for layer in reversed(list(viewer.layers)):
            if layer.__class__.__name__ == "Labels" and getattr(layer, "visible", True):
                return layer
        for layer in reversed(list(viewer.layers)):
            if layer.__class__.__name__ == "Labels":
                return layer
        return None

    def _labels_slice_2d(self, layer: Any) -> tuple[Any, tuple[int, ...]] | None:
        """Return writable 2D ``(slice_view, leading_index_tuple)`` for the current viewer dims step."""
        data = getattr(layer, "data", None)
        if data is None or getattr(data, "ndim", 0) < 2 or getattr(data, "size", 0) == 0:
            return None
        ndim = int(data.ndim)
        if ndim == 2:
            return data, ()
        hv = self._viewer_panel._hyperview
        viewer = getattr(hv, "viewer", None) if hv is not None else None
        raw_step = getattr(getattr(viewer, "dims", None), "current_step", None)
        leading = ndim - 2
        if raw_step is not None and len(raw_step) >= ndim:
            step_lead = raw_step[len(raw_step) - ndim : len(raw_step) - 2]
        elif raw_step is not None and len(raw_step) >= leading:
            step_lead = raw_step[:leading]
        else:
            step_lead = (0,) * leading
        idx = tuple(
            int(max(0, min(int(step_lead[i]), int(data.shape[i]) - 1)))
            for i in range(leading)
        )
        return data[idx], idx

    def _world_to_label_yx(
        self,
        layer: Any,
        y_world: float,
        x_world: float,
        *,
        full_pos: Any = None,
        slice_idx: tuple[int, ...] = (),
    ) -> tuple[float, float]:
        """Map canvas world coordinates to 2D pixel ``(y, x)`` inside ``layer`` (respects translate/scale)."""
        ndim = int(getattr(getattr(layer, "data", None), "ndim", 2))
        if hasattr(layer, "world_to_data"):
            try:
                if full_pos is not None and len(full_pos) >= ndim:
                    world_vec = tuple(float(v) for v in full_pos[-ndim:])
                elif ndim > 2:
                    lead = slice_idx if len(slice_idx) == ndim - 2 else (0,) * (ndim - 2)
                    world_vec = (*[float(v) for v in lead], float(y_world), float(x_world))
                else:
                    world_vec = (float(y_world), float(x_world))
                dpos = layer.world_to_data(world_vec)
                return float(dpos[-2]), float(dpos[-1])
            except Exception:
                pass
        translate = getattr(layer, "translate", None)
        scale = getattr(layer, "scale", None)
        ty = float(translate[-2]) if (translate is not None and len(translate) >= 2) else 0.0
        tx = float(translate[-1]) if (translate is not None and len(translate) >= 2) else 0.0
        sy = float(scale[-2]) if (scale is not None and len(scale) >= 2 and abs(float(scale[-2])) > 1e-12) else 1.0
        sx = float(scale[-1]) if (scale is not None and len(scale) >= 2 and abs(float(scale[-1])) > 1e-12) else 1.0
        return (float(y_world) - ty) / sy, (float(x_world) - tx) / sx

    def _label_yx_to_world_xy(
        self,
        layer: Any,
        pts_yx: Any,
        slice_idx: tuple[int, ...] = (),
    ) -> Any:
        """Transform ``(N, 2)`` label pixel ``(y, x)`` coords to canvas world ``(x, y)``.

        Note: ``napari.layers.Layer.data_to_world`` only accepts a single 1D point
        and slices ``pos[-ndim:]`` if passed a 2D array. Use the vectorized
        ``layer._data_to_world`` transform chain when present, falling back to
        vectorized ``scale`` / ``translate`` arithmetic.
        """
        import numpy as np

        arr = np.asarray(pts_yx, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
            return np.empty((0, 2), dtype=np.float32)
        ndim = int(getattr(getattr(layer, "data", None), "ndim", 2))
        xf = getattr(layer, "_data_to_world", None)
        if xf is not None and callable(xf):
            try:
                if ndim > 2:
                    lead = slice_idx if len(slice_idx) == ndim - 2 else (0,) * (ndim - 2)
                    lead_cols = np.broadcast_to(
                        np.asarray(lead, dtype=np.float64)[None, :], (len(arr), ndim - 2)
                    )
                    full_d = np.column_stack([lead_cols, arr.astype(np.float64)])
                else:
                    full_d = arr.astype(np.float64)
                world = np.asarray(xf(full_d), dtype=np.float32)
                if world.ndim == 2 and len(world) == len(arr) and world.shape[1] >= 2:
                    return np.column_stack([world[:, -1], world[:, -2]]).astype(np.float32, copy=False)
            except Exception:
                pass
        translate = getattr(layer, "translate", None)
        scale = getattr(layer, "scale", None)
        ty = float(translate[-2]) if (translate is not None and len(translate) >= 2) else 0.0
        tx = float(translate[-1]) if (translate is not None and len(translate) >= 2) else 0.0
        sy = float(scale[-2]) if (scale is not None and len(scale) >= 2) else 1.0
        sx = float(scale[-1]) if (scale is not None and len(scale) >= 2) else 1.0
        return np.column_stack([arr[:, 1] * sx + tx, arr[:, 0] * sy + ty]).astype(np.float32, copy=False)

    def _world_xy_to_label_yx(
        self,
        layer: Any,
        pts_xy: Any,
        slice_idx: tuple[int, ...] = (),
    ) -> Any:
        """Transform ``(N, 2)`` canvas world ``(x, y)`` coords back to label pixel ``(y, x)``."""
        import numpy as np

        arr = np.asarray(pts_xy, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
            return np.empty((0, 2), dtype=np.float64)
        ndim = int(getattr(getattr(layer, "data", None), "ndim", 2))
        xf = getattr(layer, "_data_to_world", None)
        inv = getattr(xf, "inverse", None) if xf is not None else None
        if inv is not None and callable(inv):
            try:
                yx_w = np.column_stack([arr[:, 1], arr[:, 0]])
                if ndim > 2:
                    lead = slice_idx if len(slice_idx) == ndim - 2 else (0,) * (ndim - 2)
                    lead_cols = np.broadcast_to(
                        np.asarray(lead, dtype=np.float64)[None, :], (len(arr), ndim - 2)
                    )
                    full_w = np.column_stack([lead_cols, yx_w])
                else:
                    full_w = yx_w
                data_pts = np.asarray(inv(full_w), dtype=np.float64)
                if data_pts.ndim == 2 and len(data_pts) == len(arr) and data_pts.shape[1] >= 2:
                    return np.column_stack([data_pts[:, -2], data_pts[:, -1]])
            except Exception:
                pass
        translate = getattr(layer, "translate", None)
        scale = getattr(layer, "scale", None)
        ty = float(translate[-2]) if (translate is not None and len(translate) >= 2) else 0.0
        tx = float(translate[-1]) if (translate is not None and len(translate) >= 2) else 0.0
        sy = float(scale[-2]) if (scale is not None and len(scale) >= 2 and abs(float(scale[-2])) > 1e-12) else 1.0
        sx = float(scale[-1]) if (scale is not None and len(scale) >= 2 and abs(float(scale[-1])) > 1e-12) else 1.0
        return np.column_stack([(arr[:, 1] - ty) / sy, (arr[:, 0] - tx) / sx])

    def _get_label_cache(self, layer: Any, arr: Any, slice_idx: tuple[int, ...]) -> Any:
        from ..ops.label_edit import LabelBBoxCache

        key = (id(layer.data), slice_idx)
        cache = self._label_caches.get(key)
        if cache is None or cache.shape != tuple(int(s) for s in arr.shape):
            cache = LabelBBoxCache(arr)
            if len(self._label_caches) >= 8:
                self._label_caches.pop(next(iter(self._label_caches)))
            self._label_caches[key] = cache
        return cache

    def _get_label_history(self, layer: Any, slice_idx: tuple[int, ...]) -> Any:
        from ..ops.label_edit import LabelEditHistory

        key = (id(layer.data), slice_idx)
        history = self._label_histories.get(key)
        if history is None:
            history = LabelEditHistory(max_entries=50)
            if len(self._label_histories) >= 8:
                self._label_histories.pop(next(iter(self._label_histories)))
            self._label_histories[key] = history
        return history

    @staticmethod
    def _refresh_labels_layer(layer: Any) -> None:
        """Trigger minimal napari slice refresh without full data-setter re-validation."""
        if hasattr(layer, "refresh"):
            try:
                layer.refresh()
                return
            except Exception:
                pass
        layer.data = layer.data

    def _ensure_cell_overlay(self) -> Any | None:
        """Lazily attach lightweight persistent Vispy overlay for hover/selection/split draft."""
        if self._cell_overlay is not None:
            return self._cell_overlay
        hv = self._viewer_panel._hyperview
        viewer = getattr(hv, "viewer", None) if hv is not None else None
        if viewer is None:
            return None
        try:
            view = viewer.window._qt_viewer.canvas.view
        except Exception:
            return None
        if view is None or not hasattr(view, "scene"):
            return None
        try:
            from .roi_overlay import ROIVispyOverlay

            self._cell_overlay = ROIVispyOverlay(view, tokens=self.tokens)
        except Exception:
            self._cell_overlay = None
        return self._cell_overlay

    @staticmethod
    def _closed_contour_segments(contours_xy: list[Any]) -> Any:
        import numpy as np

        parts = []
        for pts in contours_xy:
            arr = np.asarray(pts, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2:
                continue
            loop = np.vstack([arr, arr[:1]])
            parts.append(np.stack([loop[:-1], loop[1:]], axis=1))
        if not parts:
            return np.empty((0, 2, 2), dtype=np.float32)
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def _refresh_cell_overlay(self, contours_xy: dict[int, Any] | None = None) -> None:
        """Update persistent lightweight selection highlight when ROI Manager is closed."""
        import numpy as np

        overlay = self._ensure_cell_overlay()
        if overlay is None:
            return
        roi_ctrl = getattr(self._roi_window, "controller", None) if self._roi_window is not None else None
        if roi_ctrl is not None and self._roi_window.isVisible():
            # ROI Manager renders selection + editable vertex handles; avoid duplicate stroke
            overlay.set_selection(np.empty((0, 2, 2), dtype=np.float32))
            return
        if contours_xy is None:
            layer = self._active_labels_layer()
            sl = self._labels_slice_2d(layer) if layer is not None else None
            contours_xy = {}
            if layer is not None and sl is not None:
                from ..ops.label_edit import label_contour_points

                arr, slice_idx = sl
                cache = self._get_label_cache(layer, arr, slice_idx)
                for cid in list(getattr(self, "_selected_cell_ids", ())):
                    pts_yx = label_contour_points(arr, cid, cache=cache)
                    if pts_yx is not None:
                        contours_xy[int(cid)] = self._label_yx_to_world_xy(layer, pts_yx, slice_idx)
        segs = self._closed_contour_segments(list(contours_xy.values()))
        overlay.set_selection(segs)

    def _set_hover_contour(self, layer: Any | None, arr: Any | None, slice_idx: tuple[int, ...], cid: int) -> None:
        import numpy as np

        overlay = self._ensure_cell_overlay()
        if overlay is None:
            return
        if cid <= 0 or layer is None or arr is None:
            overlay.set_hover(np.empty((0, 2, 2), dtype=np.float32))
            return
        from ..ops.label_edit import label_contour_points

        cache = self._get_label_cache(layer, arr, slice_idx)
        pts_yx = label_contour_points(arr, cid, cache=cache)
        if pts_yx is None:
            overlay.set_hover(np.empty((0, 2, 2), dtype=np.float32))
            return
        pts_xy = self._label_yx_to_world_xy(layer, pts_yx, slice_idx)
        overlay.set_hover(self._closed_contour_segments([pts_xy]))

    def _set_split_draft_line(
        self, p0_yx: tuple[float, float] | None, p1_yx: tuple[float, float] | None
    ) -> None:
        import numpy as np

        overlay = self._ensure_cell_overlay()
        if overlay is None:
            return
        if p0_yx is None or p1_yx is None:
            overlay.clear_draft()
            return
        pts_xy = np.array([[p0_yx[1], p0_yx[0]], [p1_yx[1], p1_yx[0]]], dtype=np.float32)
        segs = np.array([[pts_xy[0], pts_xy[1]]], dtype=np.float32)
        overlay.set_draft(segs, pts_xy)

    def _clear_cell_interaction_state(self, *, clear_history: bool = False) -> None:
        """Reset selected/hovered cells, split draft, and stale B-assist contours (no ghosts)."""
        import numpy as np

        self._selected_cell_ids = []
        self._hover_cell_id = 0
        self._split_draw_mode = False
        if clear_history:
            self._label_caches.clear()
            self._label_histories.clear()
        if self._cell_overlay is not None:
            self._cell_overlay.set_selection(np.empty((0, 2, 2), dtype=np.float32))
            self._cell_overlay.set_hover(np.empty((0, 2, 2), dtype=np.float32))
            self._cell_overlay.clear_draft()
        if self._roi_window is not None:
            self._roi_window.sync_cell_contours({}, label="selected_cell", coords_order="xy")
        elif self._roi_session is not None:
            self._roi_session.sync_cell_contours({}, label="selected_cell", coords_order="xy")

    def _on_dims_step_changed(self, _event: Any = None) -> None:
        if self._selected_cell_ids or self._hover_cell_id or self._split_draw_mode:
            self._clear_cell_interaction_state(clear_history=False)

    def _on_active_layer_changed(self, _event: Any = None) -> None:
        layer = self._active_labels_layer()
        if layer is not self._active_labels_layer_ref:
            self._active_labels_layer_ref = layer
            self._clear_cell_interaction_state(clear_history=False)

    def _on_layer_removed(self, event: Any = None) -> None:
        removed = getattr(event, "value", None)
        if removed is not None and removed is self._active_labels_layer_ref:
            self._active_labels_layer_ref = None
            self._clear_cell_interaction_state(clear_history=True)

    def _on_roi_window_closed(self) -> None:
        self._refresh_cell_overlay()

    def _sync_selected_cells_to_roi(
        self,
        labels_arr: Any,
        *,
        layer: Any | None = None,
        slice_idx: tuple[int, ...] = (),
        cache: Any | None = None,
    ) -> None:
        import numpy as np
        from ..ops.label_edit import label_contour_points

        lyr = layer if layer is not None else self._active_labels_layer()
        if cache is None and lyr is not None:
            cache = self._get_label_cache(lyr, labels_arr, slice_idx)
        selected = list(getattr(self, "_selected_cell_ids", ()))
        contours_xy: dict[int, np.ndarray] = {}
        for cid in selected:
            pts_yx = label_contour_points(labels_arr, cid, cache=cache)
            if pts_yx is not None:
                if lyr is not None:
                    contours_xy[int(cid)] = self._label_yx_to_world_xy(lyr, pts_yx, slice_idx)
                else:
                    contours_xy[int(cid)] = np.column_stack([pts_yx[:, 1], pts_yx[:, 0]]).astype(np.float32)
        session = self._ensure_roi_session()
        sel_color = getattr(self.tokens.palette, "overlay_selection", "#ff9f1c")
        if self._roi_window is not None:
            self._roi_window.sync_cell_contours(
                contours_xy, label="selected_cell", color=sel_color, coords_order="xy"
            )
        else:
            session.sync_cell_contours(
                contours_xy, label="selected_cell", color=sel_color, coords_order="xy"
            )
        self._refresh_cell_overlay(contours_xy)

    def hover_cell_at(self, y: float, x: float, *, full_pos: Any = None) -> int:
        """O(1) hover hit-test; extracts contour only when hovered cell ID changes."""
        from ..ops.label_edit import pick_label_at

        layer = self._active_labels_layer()
        if layer is None:
            if self._hover_cell_id != 0:
                self._hover_cell_id = 0
                self._set_hover_contour(None, None, (), 0)
            return 0
        sl = self._labels_slice_2d(layer)
        if sl is None:
            return 0
        arr, slice_idx = sl
        yd, xd = self._world_to_label_yx(layer, y, x, full_pos=full_pos, slice_idx=slice_idx)
        cid = pick_label_at(arr, yd, xd)
        if cid == self._hover_cell_id:
            return cid
        self._hover_cell_id = cid
        self._set_hover_contour(layer, arr, slice_idx, cid)
        return cid

    def pick_cell_at(
        self,
        y: float,
        x: float,
        *,
        additive: bool = False,
        full_pos: Any = None,
    ) -> int:
        """A-primary O(1) cell hit-test on active Labels + B-assist contour highlight."""
        from ..ops.label_edit import pick_label_at

        layer = self._active_labels_layer()
        if layer is None:
            return 0
        sl = self._labels_slice_2d(layer)
        if sl is None:
            return 0
        arr, slice_idx = sl
        self._active_labels_layer_ref = layer
        yd, xd = self._world_to_label_yx(layer, y, x, full_pos=full_pos, slice_idx=slice_idx)
        cid = pick_label_at(arr, yd, xd)
        selected: list[int] = list(getattr(self, "_selected_cell_ids", ())) if additive else []
        if cid > 0 and cid not in selected:
            selected.append(cid)
        self._selected_cell_ids = selected
        cache = self._get_label_cache(layer, arr, slice_idx)
        self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
        return cid

    def delete_selected_cells(self) -> int:
        """Delete currently selected cell instance(s) in place inside local bbox (undoable)."""
        from ..ops.label_edit import LabelPatch, delete_label, union_bboxes

        layer = self._active_labels_layer()
        if layer is None:
            return 0
        sl = self._labels_slice_2d(layer)
        if sl is None:
            return 0
        arr, slice_idx = sl
        sel_before = list(getattr(self, "_selected_cell_ids", ()))
        if not sel_before:
            return 0
        cache = self._get_label_cache(layer, arr, slice_idx)
        region = union_bboxes([cache.bbox(cid, pad=0) for cid in sel_before], shape=arr.shape)
        if region is None:
            return 0
        y0, y1, x0, x1 = region
        before = arr[y0:y1, x0:x1].copy()
        removed = 0
        for cid in sel_before:
            if delete_label(arr, cid, cache=cache):
                removed += 1
        if removed:
            after = arr[y0:y1, x0:x1].copy()
            history = self._get_label_history(layer, slice_idx)
            history.record(
                LabelPatch(
                    bbox=region,
                    before=before,
                    after=after,
                    description=f"Delete {removed} cell(s)",
                    selected_before=tuple(sel_before),
                    selected_after=(),
                    affected_ids=tuple(sorted(set(int(c) for c in sel_before if int(c) > 0))),
                )
            )
            self._selected_cell_ids = []
            self._hover_cell_id = 0
            self._set_hover_contour(None, None, (), 0)
            self._refresh_labels_layer(layer)
            self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
        return removed

    def merge_selected_cells(self) -> int | None:
        """Merge multiple selected cells into the first selected cell ID (undoable)."""
        from ..ops.label_edit import LabelPatch, merge_labels, union_bboxes

        layer = self._active_labels_layer()
        if layer is None:
            return None
        sl = self._labels_slice_2d(layer)
        if sl is None:
            return None
        arr, slice_idx = sl
        sel_before = list(getattr(self, "_selected_cell_ids", ()))
        if len(sel_before) < 2:
            return None
        cache = self._get_label_cache(layer, arr, slice_idx)
        region = union_bboxes([cache.bbox(cid, pad=0) for cid in sel_before], shape=arr.shape)
        if region is None:
            return None
        y0, y1, x0, x1 = region
        before = arr[y0:y1, x0:x1].copy()
        target = merge_labels(arr, sel_before, cache=cache)
        if target is not None:
            after = arr[y0:y1, x0:x1].copy()
            history = self._get_label_history(layer, slice_idx)
            history.record(
                LabelPatch(
                    bbox=region,
                    before=before,
                    after=after,
                    description=f"Merge {len(sel_before)} cells -> #{target}",
                    selected_before=tuple(sel_before),
                    selected_after=(int(target),),
                    affected_ids=tuple(sorted(set(int(c) for c in sel_before if int(c) > 0))),
                )
            )
            self._selected_cell_ids = [target]
            self._refresh_labels_layer(layer)
            self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
        return target

    def split_selected_cell(
        self,
        p0_yx: tuple[float, float],
        p1_yx: tuple[float, float],
        *,
        world_coords: bool = True,
    ) -> int | None:
        """Split the selected cell along segment ``p0_yx -> p1_yx`` (undoable)."""
        from ..ops.label_edit import LabelPatch, split_label_by_line

        selected = list(getattr(self, "_selected_cell_ids", ()))
        layer = self._active_labels_layer()
        if layer is None or not selected:
            return None
        sl = self._labels_slice_2d(layer)
        if sl is None:
            return None
        arr, slice_idx = sl
        cid = int(selected[0])
        cache = self._get_label_cache(layer, arr, slice_idx)
        region = cache.bbox(cid, pad=2)
        if region is None:
            return None
        if world_coords:
            p0 = self._world_to_label_yx(layer, p0_yx[0], p0_yx[1], slice_idx=slice_idx)
            p1 = self._world_to_label_yx(layer, p1_yx[0], p1_yx[1], slice_idx=slice_idx)
        else:
            p0, p1 = p0_yx, p1_yx
        y0, y1, x0, x1 = region
        before = arr[y0:y1, x0:x1].copy()
        new_id = split_label_by_line(arr, cid, p0, p1, cache=cache)
        if new_id is not None:
            after = arr[y0:y1, x0:x1].copy()
            history = self._get_label_history(layer, slice_idx)
            history.record(
                LabelPatch(
                    bbox=region,
                    before=before,
                    after=after,
                    description=f"Split #{cid} -> #{cid}, #{new_id}",
                    selected_before=tuple(selected),
                    selected_after=(cid, int(new_id)),
                    affected_ids=(cid, int(new_id)),
                )
            )
            self._selected_cell_ids = [cid, new_id]
            self._refresh_labels_layer(layer)
            self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
        return new_id

    def apply_cell_rois_to_labels(
        self,
        contours_xy: dict[int, Any],
        *,
        allow_overwrite: bool = False,
    ) -> int:
        """Rasterize B-assist edited ROI polygon contours back into the active Labels layer."""
        import numpy as np
        from ..ops.label_edit import LabelPatch, rasterize_polygon_to_label, union_bboxes

        if not contours_xy:
            return 0
        layer = self._active_labels_layer()
        if layer is None:
            return 0
        sl = self._labels_slice_2d(layer)
        if sl is None:
            return 0
        arr, slice_idx = sl
        cache = self._get_label_cache(layer, arr, slice_idx)

        local_polys: list[tuple[int, np.ndarray, tuple[int, int, int, int] | None]] = []
        boxes: list[tuple[int, int, int, int] | None] = []
        h, w = int(arr.shape[0]), int(arr.shape[1])
        for cid_raw, poly_xy in contours_xy.items():
            cid = int(cid_raw)
            if cid <= 0:
                continue
            pts_yx = self._world_xy_to_label_yx(layer, poly_xy, slice_idx)
            if len(pts_yx) < 3 or not np.isfinite(pts_yx).all():
                continue
            py0 = max(0, int(np.floor(float(pts_yx[:, 0].min()))) - 1)
            py1 = min(h, int(np.ceil(float(pts_yx[:, 0].max()))) + 2)
            px0 = max(0, int(np.floor(float(pts_yx[:, 1].min()))) - 1)
            px1 = min(w, int(np.ceil(float(pts_yx[:, 1].max()))) + 2)
            poly_bb = (py0, py1, px0, px1) if (py1 > py0 and px1 > px0) else None
            boxes.append(cache.bbox(cid, pad=0))
            boxes.append(poly_bb)
            local_polys.append((cid, pts_yx, poly_bb))

        region = union_bboxes(boxes, shape=(h, w), pad=1)
        if region is None or not local_polys:
            return 0
        y0, y1, x0, x1 = region
        before = arr[y0:y1, x0:x1].copy()
        sel_before = tuple(getattr(self, "_selected_cell_ids", ()))
        updated = 0
        affected: set[int] = set()
        for cid, pts_yx, _ in local_polys:
            changed_bb = rasterize_polygon_to_label(
                arr,
                cid,
                pts_yx,
                coords_order="yx",
                cache=cache,
                allow_overwrite=allow_overwrite,
            )
            if changed_bb is not None:
                updated += 1
                affected.add(cid)

        if updated:
            after = arr[y0:y1, x0:x1].copy()
            diff = before != after
            affected.update(int(v) for v in np.unique(before[diff]) if int(v) > 0)
            affected.update(int(v) for v in np.unique(after[diff]) if int(v) > 0)
            history = self._get_label_history(layer, slice_idx)
            history.record(
                LabelPatch(
                    bbox=region,
                    before=before,
                    after=after,
                    description=f"Rasterize {updated} B-assist ROI contour(s)",
                    selected_before=sel_before,
                    selected_after=sel_before,
                    affected_ids=tuple(sorted(affected)),
                )
            )
            self._refresh_labels_layer(layer)
            self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
        return updated

    def undo_cell_edit(self) -> bool:
        """Undo the most recent local-bbox single-cell label edit (Ctrl+Z)."""
        layer = self._active_labels_layer()
        if layer is None:
            return False
        sl = self._labels_slice_2d(layer)
        if sl is None:
            return False
        arr, slice_idx = sl
        history = self._get_label_history(layer, slice_idx)
        cache = self._get_label_cache(layer, arr, slice_idx)
        patch = history.undo(arr, cache=cache)
        if patch is None:
            return False
        self._selected_cell_ids = list(patch.selected_before)
        self._hover_cell_id = 0
        self._set_hover_contour(None, None, (), 0)
        self._refresh_labels_layer(layer)
        self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
        return True

    def redo_cell_edit(self) -> bool:
        """Redo the most recently undone local-bbox single-cell label edit (Ctrl+Y)."""
        layer = self._active_labels_layer()
        if layer is None:
            return False
        sl = self._labels_slice_2d(layer)
        if sl is None:
            return False
        arr, slice_idx = sl
        history = self._get_label_history(layer, slice_idx)
        cache = self._get_label_cache(layer, arr, slice_idx)
        patch = history.redo(arr, cache=cache)
        if patch is None:
            return False
        self._selected_cell_ids = list(patch.selected_after)
        self._hover_cell_id = 0
        self._set_hover_contour(None, None, (), 0)
        self._refresh_labels_layer(layer)
        self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
        return True

    def _update_canvas_cursor(self) -> None:
        """Show crosshair cursor when split-line cut mode is armed on the canvas."""
        hv = getattr(self._viewer_panel, "_hyperview", None)
        viewer = getattr(hv, "viewer", None) if hv is not None else None
        if viewer is None:
            return
        try:
            native = viewer.window._qt_viewer.canvas.native
            if native is not None and hasattr(native, "setCursor"):
                if self._split_draw_mode:
                    native.setCursor(Qt.CrossCursor)
                else:
                    native.unsetCursor()
        except Exception:
            pass

    def set_cell_edit_mode(self, enabled: bool) -> None:
        """Enable or disable interactive A/B cell click/right-click editing on the canvas."""
        self._cell_edit_mode = bool(enabled)
        if self._cell_edit_mode:
            self._ensure_cell_overlay()
            # Ensure active napari layer is the target Labels layer in pan_zoom mode so
            # Magic Wand Shapes or Labels brush modes never steal left-clicks.
            layer = self._active_labels_layer()
            hv = getattr(self._viewer_panel, "_hyperview", None)
            viewer = getattr(hv, "viewer", None) if hv is not None else None
            if layer is not None and viewer is not None:
                self._active_labels_layer_ref = layer
                try:
                    if getattr(viewer.layers.selection, "active", None) is not layer:
                        viewer.layers.selection.active = layer
                    if hasattr(layer, "mode") and str(layer.mode) != "pan_zoom":
                        layer.mode = "pan_zoom"
                except Exception:
                    pass
        else:
            self._split_draw_mode = False
            self._hover_cell_id = 0
            self._set_hover_contour(None, None, (), 0)
            self._set_split_draft_line(None, None)
        self._update_canvas_cursor()
        btn = getattr(self._app_toolbar, "cell_edit_btn", None)
        if btn is not None and btn.isChecked() != self._cell_edit_mode:
            btn.blockSignals(True)
            btn.setChecked(self._cell_edit_mode)
            btn.blockSignals(False)

    def start_cell_split_mode(self) -> bool:
        """Arm one-shot drag-to-split line cut for the selected or currently hovered cell."""
        if not getattr(self, "_selected_cell_ids", ()):
            # Auto-promote hovered cell (or cell directly under live viewer cursor)
            promoted = False
            hover_cid = int(getattr(self, "_hover_cell_id", 0) or 0)
            if hover_cid > 0:
                layer = self._active_labels_layer()
                sl = self._labels_slice_2d(layer) if layer is not None else None
                if layer is not None and sl is not None:
                    arr, slice_idx = sl
                    cache = self._get_label_cache(layer, arr, slice_idx)
                    if hover_cid in cache:
                        self._selected_cell_ids = [hover_cid]
                        self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
                        promoted = True
            if not promoted:
                hv = getattr(self._viewer_panel, "_hyperview", None)
                viewer = getattr(hv, "viewer", None) if hv is not None else None
                cpos = getattr(getattr(viewer, "cursor", None), "position", None)
                if cpos is not None and len(cpos) >= 2:
                    cid = self.pick_cell_at(float(cpos[-2]), float(cpos[-1]), additive=False, full_pos=cpos)
                    promoted = cid > 0
            if not promoted:
                return False
        self._split_draw_mode = True
        self._update_canvas_cursor()
        return True

    def clear_cell_selection(self) -> None:
        """Clear selected cell IDs, split draft, hover, and B-assist contour highlights."""
        self._clear_cell_interaction_state(clear_history=False)
        self._update_canvas_cursor()

    def show_cell_context_menu(self, global_pos: Any = None, *, y: float | None = None, x: float | None = None) -> QMenu:
        """Build and show the A/B cell-editing right-click context menu."""
        layer = self._active_labels_layer()
        sl = self._labels_slice_2d(layer) if layer is not None else None
        if y is not None and x is not None and layer is not None and sl is not None:
            from ..ops.label_edit import pick_label_at

            arr, slice_idx = sl
            yd, xd = self._world_to_label_yx(layer, y, x, slice_idx=slice_idx)
            cid = pick_label_at(arr, yd, xd)
            if cid > 0 and cid not in self._selected_cell_ids:
                self.pick_cell_at(y, x, additive=False)

        sel = list(getattr(self, "_selected_cell_ids", ()))
        history = (
            self._get_label_history(layer, sl[1])
            if (layer is not None and sl is not None)
            else None
        )
        menu = QMenu(self)
        hdr = menu.addAction(
            f"Selected: {', '.join(f'#{c}' for c in sel)}" if sel else "No cell selected"
        )
        hdr.setEnabled(False)
        menu.addSeparator()

        act_split = menu.addAction("Split Cell (Draw Line)  [S]")
        act_split.setEnabled(len(sel) == 1)
        act_split.triggered.connect(self.start_cell_split_mode)

        act_merge = menu.addAction(f"Merge Selected ({len(sel)})  [M]")
        act_merge.setEnabled(len(sel) >= 2)
        act_merge.triggered.connect(self.merge_selected_cells)

        act_del = menu.addAction("Delete Selected  [Del]")
        act_del.setEnabled(len(sel) >= 1)
        act_del.triggered.connect(self.delete_selected_cells)

        menu.addSeparator()
        act_roi = menu.addAction("Refine Contour in ROI Manager (B-assist)")
        act_roi.setEnabled(len(sel) >= 1)
        act_roi.triggered.connect(self.open_roi_manager)

        act_undo = menu.addAction("Undo Label Edit  [Ctrl+Z]")
        act_undo.setEnabled(bool(history and history.can_undo))
        act_undo.triggered.connect(self.undo_cell_edit)

        act_redo = menu.addAction("Redo Label Edit  [Ctrl+Y]")
        act_redo.setEnabled(bool(history and history.can_redo))
        act_redo.triggered.connect(self.redo_cell_edit)

        menu.addSeparator()
        act_clear = menu.addAction("Clear Selection  [Esc]")
        act_clear.setEnabled(bool(sel))
        act_clear.triggered.connect(self.clear_cell_selection)

        act_save = menu.addAction("Save Edits to manual_fix")
        has_proj = getattr(self, "_active_project", None) is not None
        act_save.setEnabled(has_proj and layer is not None)
        act_save.triggered.connect(self.save_active_labels_to_project)

        if global_pos is not None:
            menu.exec(global_pos)
        return menu

    def _roi_controller_wants_event(self, y: float, x: float) -> bool:
        """Yield canvas pointer events to ROI Manager when drawing or dragging ROI handles."""
        if self._roi_window is None or not self._roi_window.isVisible():
            return False
        ctrl = getattr(self._roi_window, "controller", None)
        if ctrl is None:
            return False
        if ctrl._add_mode is not None or ctrl._drag is not None:
            return True
        if ctrl._hit_handle(x, y) is not None:
            return True
        return False

    def _on_canvas_mouse_move(self, _viewer: Any, event: Any) -> None:
        if not self._cell_edit_mode or self._split_draw_mode:
            return
        pos = getattr(event, "position", None)
        if pos is None or len(pos) < 2:
            return
        y, x = float(pos[-2]), float(pos[-1])
        if self._roi_controller_wants_event(y, x):
            return
        self.hover_cell_at(y, x, full_pos=pos)

    def _on_canvas_mouse_drag(self, _viewer: Any, event: Any):
        pos = getattr(event, "position", None)
        if pos is None or len(pos) < 2:
            return
        y, x = float(pos[-2]), float(pos[-1])
        btn = getattr(event, "button", 1)

        if btn == 2 and self._cell_edit_mode:
            event.handled = True
            self.show_cell_context_menu(QCursor.pos(), y=y, x=x)
            return

        if btn != 1:
            return

        if self._roi_controller_wants_event(y, x):
            return

        if self._split_draw_mode and self._selected_cell_ids:
            p0 = (y, x)
            p1 = p0
            event.handled = True
            self._set_split_draft_line(p0, p1)
            yield
            while getattr(event, "type", "") == "mouse_move":
                cur_pos = getattr(event, "position", pos)
                if cur_pos is not None and len(cur_pos) >= 2:
                    p1 = (float(cur_pos[-2]), float(cur_pos[-1]))
                    self._set_split_draft_line(p0, p1)
                event.handled = True
                yield
            p1_pos = getattr(event, "position", None)
            if p1_pos is not None and len(p1_pos) >= 2:
                p1 = (float(p1_pos[-2]), float(p1_pos[-1]))
            self._set_split_draft_line(None, None)
            self._split_draw_mode = False
            self._update_canvas_cursor()
            self.split_selected_cell(p0, p1, world_coords=True)
            event.handled = True
            return

        if self._cell_edit_mode:
            mods = QApplication.keyboardModifiers()
            if mods & Qt.AltModifier and self._selected_cell_ids:
                p0 = (y, x)
                p1 = p0
                event.handled = True
                self._set_split_draft_line(p0, p1)
                yield
                while getattr(event, "type", "") == "mouse_move":
                    cur_pos = getattr(event, "position", pos)
                    if cur_pos is not None and len(cur_pos) >= 2:
                        p1 = (float(cur_pos[-2]), float(cur_pos[-1]))
                        self._set_split_draft_line(p0, p1)
                    event.handled = True
                    yield
                p1_pos = getattr(event, "position", None)
                if p1_pos is not None and len(p1_pos) >= 2:
                    p1 = (float(p1_pos[-2]), float(p1_pos[-1]))
                self._set_split_draft_line(None, None)
                self.split_selected_cell(p0, p1, world_coords=True)
                event.handled = True
                return
            additive = bool(mods & Qt.ShiftModifier)
            # Check hit before consuming so background drag still pans the canvas naturally
            layer = self._active_labels_layer()
            sl = self._labels_slice_2d(layer) if layer is not None else None
            hit_cid = 0
            if layer is not None and sl is not None:
                from ..ops.label_edit import pick_label_at

                arr, slice_idx = sl
                yd, xd = self._world_to_label_yx(layer, y, x, full_pos=pos, slice_idx=slice_idx)
                hit_cid = pick_label_at(arr, yd, xd)
            if hit_cid > 0:
                self.pick_cell_at(y, x, additive=additive, full_pos=pos)
                event.handled = True
                yield
                while getattr(event, "type", "") == "mouse_move":
                    event.handled = True
                    yield
                return
            # Background press: allow canvas pan on drag; clear selection only on stationary click
            moved = False
            yield
            while getattr(event, "type", "") == "mouse_move":
                cur_pos = getattr(event, "position", pos)
                if cur_pos is not None and len(cur_pos) >= 2:
                    if abs(float(cur_pos[-2]) - y) > 2.5 or abs(float(cur_pos[-1]) - x) > 2.5:
                        moved = True
                yield
            if not moved and not additive:
                self.clear_cell_selection()

    def reset_main_view(self) -> bool:
        """Center and fit the main napari image viewport."""
        hv = getattr(self._viewer_panel, "_hyperview", None)
        viewer = getattr(hv, "viewer", None) if hv is not None else None
        if viewer is None or not hasattr(viewer, "reset_view"):
            return False
        try:
            viewer.reset_view(margin=0.05)
        except TypeError:
            viewer.reset_view()
        return True

    def _is_text_input_focused(self) -> bool:
        from qtpy.QtWidgets import QLineEdit, QPlainTextEdit, QTextEdit

        focus = QApplication.focusWidget()
        return isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit))

    def _handle_shell_key_event(self, event: Any) -> bool:
        """Unified shortcut dispatcher shared by canvas eventFilter, Qt keyPressEvent, and tests."""
        if self._is_text_input_focused():
            return False
        key = event.key()
        mods = event.modifiers()
        ctrl_or_meta = bool(mods & (Qt.ControlModifier | Qt.MetaModifier))
        if (key == Qt.Key_R and mods == Qt.NoModifier) or (key == Qt.Key_0 and ctrl_or_meta):
            if self.reset_main_view():
                return True
        if not self._cell_edit_mode:
            return False
        if ctrl_or_meta and key == Qt.Key_Z:
            return bool(self.redo_cell_edit() if bool(mods & Qt.ShiftModifier) else self.undo_cell_edit())
        if ctrl_or_meta and key == Qt.Key_Y:
            return bool(self.redo_cell_edit())
        if key in (Qt.Key_Delete, Qt.Key_Backspace) and mods == Qt.NoModifier:
            return bool(self.delete_selected_cells())
        if key == Qt.Key_M and mods == Qt.NoModifier:
            return self.merge_selected_cells() is not None
        if key == Qt.Key_S and mods == Qt.NoModifier:
            return bool(self.start_cell_split_mode())
        if key == Qt.Key_Escape:
            if self._split_draw_mode:
                self._split_draw_mode = False
                self._set_split_draft_line(None, None)
                self._update_canvas_cursor()
            else:
                self.clear_cell_selection()
            return True
        return False

    def _should_claim_shortcut_override(self, event: Any) -> bool:
        """Prevent QtViewer / Labels default keymaps from swallowing active Cell Edit shortcuts."""
        if self._is_text_input_focused():
            return False
        key = event.key()
        mods = event.modifiers()
        ctrl_or_meta = bool(mods & (Qt.ControlModifier | Qt.MetaModifier))
        if (key == Qt.Key_R and mods == Qt.NoModifier) or (key == Qt.Key_0 and ctrl_or_meta):
            return True
        if not self._cell_edit_mode:
            return False
        if ctrl_or_meta and key in (Qt.Key_Z, Qt.Key_Y):
            return True
        if mods == Qt.NoModifier and key in (
            Qt.Key_S,
            Qt.Key_M,
            Qt.Key_Delete,
            Qt.Key_Backspace,
            Qt.Key_Escape,
        ):
            return True
        return False

    def eventFilter(self, watched: Any, event: Any) -> bool:
        ev_type = event.type()
        if ev_type == QEvent.ShortcutOverride:
            if self._should_claim_shortcut_override(event):
                event.accept()
                return True
        elif ev_type == QEvent.KeyPress:
            if self._handle_shell_key_event(event):
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def _hook_viewer_shortcuts(self, viewer: Any) -> None:
        """Attach canvas eventFilter + napari viewer key bindings so shortcuts work reliably."""
        if self._viewer_keys_hooked:
            return
        targets: list[Any] = []
        win = getattr(viewer, "window", None)
        qt_viewer = getattr(win, "_qt_viewer", None) if win is not None else None
        qt_window = getattr(win, "_qt_window", None) if win is not None else None
        canvas = getattr(qt_viewer, "canvas", None) if qt_viewer is not None else None
        native = getattr(canvas, "native", None) if canvas is not None else None
        for obj in (native, qt_viewer, qt_window):
            if obj is not None and hasattr(obj, "installEventFilter") and obj not in self._filtered_key_targets:
                try:
                    obj.installEventFilter(self)
                    targets.append(obj)
                except Exception:
                    pass
        self._filtered_key_targets.extend(targets)

        # Also bind on viewer.bind_key as fallback for programmatic napari key dispatch
        if hasattr(viewer, "bind_key"):
            def _bind(key_str: str, fn) -> None:
                try:
                    viewer.bind_key(key_str, fn, overwrite=True)
                except Exception:
                    pass

            _bind("s", lambda _v: self.start_cell_split_mode() if self._cell_edit_mode else None)
            _bind("m", lambda _v: self.merge_selected_cells() if self._cell_edit_mode else None)
            _bind("Delete", lambda _v: self.delete_selected_cells() if self._cell_edit_mode else None)
            _bind("Backspace", lambda _v: self.delete_selected_cells() if self._cell_edit_mode else None)
            _bind(
                "Escape",
                lambda _v: (
                    (setattr(self, "_split_draw_mode", False), self._set_split_draft_line(None, None), self._update_canvas_cursor())
                    if self._split_draw_mode
                    else self.clear_cell_selection()
                )
                if self._cell_edit_mode
                else None,
            )
            _bind("Control-z", lambda _v: self.undo_cell_edit() if self._cell_edit_mode else None)
            _bind("Control-y", lambda _v: self.redo_cell_edit() if self._cell_edit_mode else None)
            _bind("Control-Shift-z", lambda _v: self.redo_cell_edit() if self._cell_edit_mode else None)
            _bind("r", lambda _v: self.reset_main_view())
        self._viewer_keys_hooked = True

    def keyPressEvent(self, event: Any) -> None:
        if self._handle_shell_key_event(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def _notify(self, _message: str) -> None:
        # Minimalist shell omits a dedicated status bar; composer shows task feedback inline.
        return

    def _open_plugin_window(self, title: str, widget: QWidget) -> None:
        widget.setWindowTitle(title)
        widget.setParent(self, widget.windowFlags())
        widget.show()
        widget.raise_()
        widget.activateWindow()

    def _load_plugins(self) -> None:
        from .plugins import GuiContext, InspectorTab, PluginRegistry

        self._plugins = PluginRegistry()
        self._plugins.load()
        self._plugin_context = GuiContext(
            tokens=self.tokens,
            roi_session_getter=self._ensure_roi_session,
            open_window=self._open_plugin_window,
            notify=self._notify,
        )
        for spec in self._plugins.specs():
            for contribution in spec.contributions:
                if isinstance(contribution, InspectorTab):
                    try:
                        self._inspector.add_tab(contribution.title, contribution.factory(self._plugin_context))
                    except Exception as exc:
                        self._plugins.errors.append(f"{spec.id}: inspector tab failed: {exc}")

    def _ensure_composer(self) -> None:
        if self._composer is not None or self._viewer_panel._hyperview is None:
            return
        from .magic_wand import PipelineComposer

        composer = PipelineComposer(self._viewer_panel._hyperview.viewer, self.tokens, self)
        composer.results_ready.connect(self._on_composer_results)
        composer.roi_mode_changed.connect(self._sync_magic_button)
        composer.overlay_combo.currentTextChanged.connect(self._on_overlay_mode_changed)
        self._composer = composer
        self._inspector.set_pipeline_widget(composer)

    def _ensure_workflow_dag(self) -> None:
        if self._workflow_dag is not None or self._viewer_panel._hyperview is None:
            return
        from .node_inspector import NodeParamInspector
        from .workflow_dag import WorkflowDagPanel

        node_inspector = NodeParamInspector(self.tokens, self)
        dag = WorkflowDagPanel(self._viewer_panel._hyperview.viewer, self.tokens, self)
        if self._composer is not None:
            dag.set_overlay_mode(self._composer.overlay_combo.currentText())

        dag.node_selected.connect(self._on_dag_node_selected)
        dag.node_agent_requested.connect(self._on_node_agent_requested)
        dag.results_ready.connect(self._on_dag_results)
        dag.popout_requested.connect(self.set_workflow_popped_out)
        node_inspector.params_changed.connect(dag.update_node_params)
        node_inspector.bypass_toggled.connect(lambda nid, bypassed: dag.toggle_node_bypass(nid, bypassed))
        node_inspector.patch_heatmap_requested.connect(self.open_cellsift_patch_inspector)

        self._node_inspector = node_inspector
        self._workflow_dag = dag
        self._inspector.set_workflow_inspector_widget(node_inspector)
        self._viewer_panel.set_dag_widget(dag)
        if hasattr(self, "_dataset_panel"):
            proj_sidebar = self._dataset_panel.project
            dag.set_project_context(
                proj_sidebar.active_project,
                fov_id=proj_sidebar.active_fov_id,
            )
        node = dag.workflow.node_map().get(dag.workflow.active_node or "")
        desc = dag.catalog.get(node.op) if node is not None else None
        node_inspector.set_node(node, desc, channels=dag.available_channels())

    def set_workflow_popped_out(self, pop_out: bool) -> None:
        """Pop Workflow DAG out into a maximized full-screen window (or dock it back to 50%)."""
        if self._workflow_dag is None:
            return
        want_pop = bool(pop_out)
        if want_pop == self._workflow_popped_out:
            return
        self._workflow_popped_out = want_pop
        dag = self._workflow_dag

        if want_pop:
            if self._dag_popout is None:
                pop = _DagPopoutWindow(self.tokens, self)
                pop.dock_back_requested.connect(lambda: self.set_workflow_popped_out(False))
                self._dag_popout = pop
            self._viewer_panel.release_dag_widget(dag)
            self._viewer_panel.set_workflow_visible(False)
            self._dag_popout.set_dag_widget(dag)
            dag.set_popped_out(True)
            dag.setVisible(True)
            self._dag_popout.showMaximized()
            self._dag_popout.raise_()
            self._dag_popout.activateWindow()
        else:
            if self._dag_popout is not None:
                self._dag_popout.release_dag_widget(dag)
                self._dag_popout.close_silently()
            dag.set_popped_out(False)
            self._viewer_panel.set_dag_widget(dag)
            dag.setVisible(True)
            self._viewer_panel.set_workflow_visible(self._workflow_mode)

    def set_workflow_mode(self, enabled: bool) -> None:
        """Toggle between minimalist Simple mode and 50/50 ComfyUI Workflow DAG mode."""
        target = bool(enabled)
        for btn in (self._viewer_panel._workflow_button, self._app_toolbar.workflow_btn):
            if btn.isChecked() != target:
                btn.blockSignals(True)
                btn.setChecked(target)
                btn.blockSignals(False)
        self._workflow_mode = target
        if target:
            self._ensure_hyperview()
            self._ensure_workflow_dag()
            if self._composer is not None:
                self._composer.set_preview_paused(True)
                if not getattr(self._composer, "_roi_mode_enabled", False):
                    self._composer.set_roi_mode_enabled(True)
            if self._workflow_popped_out and self._dag_popout is not None:
                self._viewer_panel.set_workflow_visible(False)
                self._dag_popout.showMaximized()
            else:
                self._viewer_panel.set_workflow_visible(True)
            self._inspector.set_analyze_mode(True)
            if self._workflow_dag is not None:
                self._workflow_dag.set_workflow_active(True)
        else:
            if self._workflow_popped_out:
                self.set_workflow_popped_out(False)
            self._inspector.set_analyze_mode(False)
            self._viewer_panel.set_workflow_visible(False)
            if self._workflow_dag is not None:
                self._workflow_dag.set_workflow_active(False)
            if self._composer is not None:
                self._composer.set_preview_paused(False)

    def _on_overlay_mode_changed(self, mode: str) -> None:
        if self._workflow_dag is not None:
            self._workflow_dag.set_overlay_mode(mode)

    def _on_dag_node_selected(self, node: Any, desc: Any) -> None:
        if self._node_inspector is None or self._workflow_dag is None:
            return
        self._node_inspector.set_node(node, desc, channels=self._workflow_dag.available_channels())
        if self._workflow_mode and node is not None:
            self._inspector.tabs.setCurrentIndex(0)

    def _on_node_agent_requested(self, node_id: str) -> None:
        self.set_inspector_visible(True)
        self._inspector.copilot_panel.focus_on_node(node_id)

    def _on_dag_results(self, result: Any, scope: str) -> None:
        # Capture latest CellSift patch table/summary regardless of active tab so Open Patch Heatmap is instant
        if result is not None and hasattr(result, "node_outputs"):
            for out in result.node_outputs.values():
                if getattr(out, "op", "") == "segment.cellsift_filter":
                    aux = getattr(out, "aux_data", None) or {}
                    patches = aux.get("patches")
                    if patches is None and getattr(out, "cells_table", None) is not None:
                        ct = out.cells_table
                        if "patch_id" in getattr(ct, "columns", ()):
                            patches = ct
                    if patches is not None:
                        self._last_cellsift_patches = patches
                        self._last_cellsift_summary = dict(aux.get("summary") or {})
                        if not self._last_cellsift_summary and out.metrics:
                            self._last_cellsift_summary = dict(out.metrics[0].get("details") or {})
                        self._last_cellsift_source_key = self._current_image_path
                        if self._workflow_dag is not None:
                            for n in self._workflow_dag.workflow.nodes:
                                if n.op == "segment.cellsift_filter":
                                    self._last_cellsift_thresholds = (
                                        float(n.params.get("threshold_high", 0.30)),
                                        float(n.params.get("threshold_low", 0.60)),
                                    )
                                    break
        if not self._workflow_mode:
            return
        n_instances = int(result.cells_table.height) if result.cells_table is not None else 0
        n_points = sum(
            int(len(out.data))
            for out in result.node_outputs.values()
            if out.kind == "points" and out.data is not None
        )
        self._inspector.results_panel.update_from_run(
            cells_df=result.cells_table,
            metrics=result.metrics,
            scope=scope,
            source_name="Workflow DAG",
            n_instances=n_instances,
            n_points=n_points,
        )

    def _ensure_hyperview(self) -> None:
        widget = self._viewer_panel.ensure_hyperview()
        if widget is None:
            return
        if self._hyperview_controls is None:
            from .hyperview import HyperViewChannelPanel, HyperViewDimensionBar

            panel = HyperViewChannelPanel(widget.viewer, self.tokens, compact=True)
            panel.bind_layers(widget.layers)
            self._dataset_panel.hyperview_popout_button.setEnabled(True)
            self._dataset_panel.set_hyperview_controls(panel)
            dimensions = HyperViewDimensionBar(widget.viewer, self.tokens)
            dimensions.bind_layers(widget.layers)
            self._viewer_panel.set_dimension_controls(dimensions)
            self._hyperview_controls = panel
            self._hyperview_dimensions = dimensions
        if not self._cell_mouse_hooked and hasattr(widget.viewer, "mouse_drag_callbacks"):
            widget.viewer.mouse_drag_callbacks.append(self._on_canvas_mouse_drag)
            if hasattr(widget.viewer, "mouse_move_callbacks"):
                widget.viewer.mouse_move_callbacks.append(self._on_canvas_mouse_move)
            self._cell_mouse_hooked = True
        if not self._viewer_events_hooked:
            try:
                if hasattr(widget.viewer, "dims") and hasattr(widget.viewer.dims, "events"):
                    widget.viewer.dims.events.current_step.connect(self._on_dims_step_changed)
                if hasattr(widget.viewer, "layers") and hasattr(widget.viewer.layers, "selection"):
                    widget.viewer.layers.selection.events.active.connect(self._on_active_layer_changed)
                if hasattr(widget.viewer, "layers") and hasattr(widget.viewer.layers, "events"):
                    widget.viewer.layers.events.removed.connect(self._on_layer_removed)
                self._viewer_events_hooked = True
            except Exception:
                pass
        self._hook_viewer_shortcuts(widget.viewer)
        self._ensure_composer()
        if (
            self._pending_initial_project_fov is not None
            and self._active_project is not None
            and self._active_fov_id is None
        ):
            fid = self._pending_initial_project_fov
            self._pending_initial_project_fov = None
            cal = bool(self._dataset_panel.project.calibrated_checkbox.isChecked())
            self._load_project_fov(self._active_project, int(fid), calibrated=cal)

    def _sync_magic_button(self, enabled: bool) -> None:
        for btn in (self._viewer_panel._magic_button, self._app_toolbar.wand_btn):
            if btn.isChecked() != enabled:
                btn.blockSignals(True)
                btn.setChecked(enabled)
                btn.blockSignals(False)

    def _on_magic_wand_toggled(self, enabled: bool) -> None:
        self._sync_magic_button(bool(enabled))
        self._ensure_hyperview()
        if self._composer is None:
            return
        if enabled:
            self._inspector.tabs.setCurrentIndex(0)
        self._composer.set_roi_mode_enabled(enabled)
        if self._workflow_mode and self._workflow_dag is not None:
            if enabled:
                self._workflow_dag.schedule_roi_refresh()
            else:
                self._workflow_dag.clear_roi_preview()

    def _on_composer_results(self, result: Any, scope: str) -> None:
        if self._workflow_mode:
            return
        source_name = self._composer.source_combo.currentText() if self._composer else ""
        self._inspector.results_panel.update_from_run(
            cells_df=result.cells_table,
            metrics=result.metrics,
            scope=scope,
            source_name=source_name,
            n_instances=result.n_instances,
            n_points=result.n_points,
        )

    def _apply_loaded_image(
        self,
        loaded: Any,
        *,
        source_key: str,
        info: str,
        same_dataset: bool = False,
        stage_map_path: Path | None = None,
        show_scenes: bool = True,
    ) -> bool:
        from ..io import SceneMeta

        self._ensure_hyperview()
        self._current_image_path = source_key
        if not same_dataset:
            self._last_cellsift_patches = None
            self._last_cellsift_summary = {}
            self._last_cellsift_source_key = None

        widget = self._viewer_panel._hyperview
        reused = widget.load_image(loaded, preserve_display=same_dataset)
        if self._hyperview_controls is not None:
            if reused:
                self._hyperview_controls.sync_all()
            else:
                self._hyperview_controls.bind_layers(widget.layers)
        if self._hyperview_dimensions is not None:
            self._hyperview_dimensions.bind_layers(widget.layers)
        if self._hyperview_popout is not None and not reused:
            self._hyperview_popout.close()
            self._hyperview_popout = None

        axes = "".join(loaded.axes)
        scenes = loaded.scenes if show_scenes else ()
        scene_index = loaded.scene_index if show_scenes else 0
        self._viewer_panel.set_source_info(
            info,
            axes=axes,
            scenes=scenes,
            scene_index=scene_index,
        )
        if show_scenes and stage_map_path is not None and len(loaded.scenes) > 1:
            stage_map = self._viewer_panel.ensure_stage_map()
            metas = loaded.scene_metas or tuple(
                SceneMeta(index=i, name=s) for i, s in enumerate(loaded.scenes)
            )
            if not same_dataset:
                stage_map.set_dataset(stage_map_path, metas, active_index=loaded.scene_index)
                self._viewer_panel._stage_map_button.setChecked(True)
            else:
                stage_map.set_active_scene(loaded.scene_index)
        if not same_dataset:
            self._inspector.results_panel.clear_results()
        if self._composer is not None:
            if not same_dataset or not reused:
                self._composer.on_source_dataset_changed()
            else:
                self._composer._schedule_preview()
        if self._workflow_dag is not None:
            if not same_dataset or not reused:
                self._workflow_dag.on_source_dataset_changed()
                if self._node_inspector is not None:
                    self._node_inspector.set_channels(self._workflow_dag.available_channels())
            else:
                self._workflow_dag.cache.clear()
                self._workflow_dag.schedule_roi_refresh()
        return reused

    def _load_project_image(self, path_text: str, scene: int = 0) -> None:
        from ..io import open_image

        path = Path(path_text)
        same_dataset = self._current_image_path == str(path)
        self._clear_cell_interaction_state(clear_history=True)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            loaded = open_image(path, scene=scene)
            info = f"{path.name} · {loaded.source}"
            if loaded.pixel_microns is not None:
                info += f" · {loaded.pixel_microns:.3g} µm/px"
            self._apply_loaded_image(
                loaded,
                source_key=str(path),
                info=info,
                same_dataset=same_dataset,
                stage_map_path=path,
                show_scenes=True,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Load failed", f"{path}\n\n{exc}")
        finally:
            QApplication.restoreOverrideCursor()

    @staticmethod
    def _pick_initial_project_fov(project: Any, fov_df: Any | None = None) -> int | None:
        """Pick the first valid (preferring kept-cells / done) FOV id in O(1) Polars time."""
        import polars as pl

        df = fov_df if fov_df is not None else project.fovs
        if df is None or df.height == 0:
            return None
        if "cellsift_n_cells_kept" in df.columns:
            good = df.filter(pl.col("cellsift_n_cells_kept").fill_null(0) > 0)
            if good.height > 0:
                return int(good["fov_id"][0])
        if "qc_status" in df.columns:
            done = df.filter(pl.col("qc_status") == "done")
            if done.height > 0:
                return int(done["fov_id"][0])
        return int(df["fov_id"][0])

    def _sync_project_toolbar_state(self, project: Any) -> None:
        is_proj = project is not None
        self._app_toolbar.save_labels_btn.setEnabled(is_proj)
        self._app_toolbar.init_proj_btn.setVisible(not is_proj)
        plates: list[dict[str, Any]] = []
        if is_proj:
            cached_p = getattr(self._dataset_panel.project, "_cached_plates", None) if hasattr(self, "_dataset_panel") else None
            plates = list(cached_p) if cached_p is not None else project.list_plates()
            self._app_toolbar.project_badge.setText(f"Project · {project.name}")
            self._app_toolbar.project_badge.setProperty("role", "chip-ok")
        else:
            self._app_toolbar.project_badge.setText("Folder")
            self._app_toolbar.project_badge.setProperty("role", "chip")

        n_plates = len(plates)
        pm_btn = self._app_toolbar.plate_map_btn
        if n_plates > 0:
            pm_btn.setText(f"Plate Map ({n_plates} plate{'s' if n_plates != 1 else ''})")
            pm_btn.setProperty("hasPlates", True)
            pm_btn.setToolTip(
                f"Open interactive 96/384-well Plate Map navigator ({n_plates} plates loaded)"
            )
        else:
            pm_btn.setText("Plate Map")
            pm_btn.setProperty("hasPlates", False)
            pm_btn.setToolTip("Open interactive 96/384-well Plate Map navigator")
        pm_btn.style().unpolish(pm_btn)
        pm_btn.style().polish(pm_btn)

        self._app_toolbar.project_badge.style().unpolish(self._app_toolbar.project_badge)
        self._app_toolbar.project_badge.style().polish(self._app_toolbar.project_badge)

    def _on_project_changed(self, project: Any) -> None:
        self._active_project = project
        self._active_fov_id = None
        self._pending_initial_project_fov = None
        self._clear_cell_interaction_state(clear_history=True)
        if project is None:
            self._active_project_labels_name = None
            self._viewer_panel.set_labels_layers(())
        self._sync_project_toolbar_state(project)
        if hasattr(self, "_inspector") and hasattr(self._inspector, "results_panel"):
            self._inspector.results_panel.set_project(project)
        if self._workflow_dag is not None:
            fov_id = self._dataset_panel.project.active_fov_id if hasattr(self, "_dataset_panel") else None
            self._workflow_dag.set_project_context(project, fov_id=fov_id)
        if self._plate_viewer is not None and project is not None:
            self._plate_viewer.set_project(project)
        if project is not None:
            cached_df = getattr(self._dataset_panel.project, "_cached_fov_df", None)
            first_fid = self._pick_initial_project_fov(project, cached_df)
            if first_fid is not None:
                if self._viewer_panel._hyperview is not None:
                    cal = bool(self._dataset_panel.project.calibrated_checkbox.isChecked())
                    self._load_project_fov(project, first_fid, calibrated=cal)
                else:
                    self._pending_initial_project_fov = first_fid
                    plates = getattr(self._dataset_panel.project, "_cached_plates", ())
                    n_fovs = cached_df.height if cached_df is not None else project.fovs.height
                    if plates:
                        self._viewer_panel.set_source_info(
                            f"{project.name} · {len(plates)} plates · {n_fovs:,} FOVs — click Plate Map or expand a plate"
                        )

    def _on_project_calibration_updated(self, project: Any) -> None:
        self._active_project = project
        if self._workflow_dag is not None:
            fov_id = self._dataset_panel.project.active_fov_id if hasattr(self, "_dataset_panel") else None
            self._workflow_dag.set_project_context(project, fov_id=fov_id, clear_cache=True)

    def _overlay_project_labels(
        self,
        project: Any,
        fov_id: int,
        *,
        preferred_layer: str | None = None,
    ) -> None:
        if self._viewer_panel._hyperview is None:
            return
        self._clear_cell_interaction_state(clear_history=True)
        viewer = self._viewer_panel._hyperview.viewer
        layer_name = "Labels (Project)"
        avail_layers = (
            list(project.list_labels_layers(int(fov_id)))
            if hasattr(project, "list_labels_layers")
            else []
        )
        if not project.has_labels(fov_id):
            if layer_name in viewer.layers:
                viewer.layers.remove(layer_name)
            self._active_project_labels_name = None
            self._viewer_panel.set_labels_layers(())
            return
        resolved = (
            project.resolve_labels_layer(int(fov_id), preferred=preferred_layer)
            if hasattr(project, "resolve_labels_layer")
            else preferred_layer
        )
        self._active_project_labels_name = resolved
        self._viewer_panel.set_labels_layers(avail_layers, active=resolved)
        labels = (
            project.get_labels(fov_id, layer=resolved)
            if resolved is not None
            else project.get_labels(fov_id)
        )
        if labels.ndim == 3 and labels.shape[0] == 1:
            labels = labels[0]
        if layer_name in viewer.layers:
            viewer.layers[layer_name].data = labels
            viewer.layers[layer_name].visible = True
            self._active_labels_layer_ref = viewer.layers[layer_name]
        else:
            self._active_labels_layer_ref = viewer.add_labels(labels, name=layer_name, opacity=0.45)

    def _on_project_labels_layer_selected(self, layer_name: str) -> None:
        """Switch displayed project ``labels/<name>`` layer cleanly without ghost contours."""
        sidebar = getattr(self._dataset_panel, "project", None)
        project = getattr(sidebar, "active_project", None)
        fov_id = getattr(sidebar, "active_fov_id", None)
        if project is None or fov_id is None or not layer_name:
            return
        if layer_name == self._active_project_labels_name:
            return
        self._overlay_project_labels(project, int(fov_id), preferred_layer=layer_name)

    def save_active_labels_to_project(self) -> bool:
        """Save the active Napari Labels layer back into the open momia3.Project."""
        sidebar = self._dataset_panel.project
        if sidebar.active_project is None or sidebar.active_fov_id is None:
            return False
        label_layer = self._active_labels_layer()
        if label_layer is None:
            return False
        sidebar.save_labels_to_project(label_layer.data)
        if hasattr(sidebar.active_project, "list_labels_layers"):
            avail = list(sidebar.active_project.list_labels_layers(int(sidebar.active_fov_id)))
            self._active_project_labels_name = "manual_fix"
            self._viewer_panel.set_labels_layers(avail, active="manual_fix")
        return True

    def _load_project_fov(self, project: Any, fov_id: int, calibrated: bool = False) -> None:
        from ..io import ChannelData, DEFAULT_LUTS, LoadedImage
        from ..project import _parse_channel_uris

        try:
            self._clear_cell_interaction_state(clear_history=True)
            self._active_project = project
            self._active_fov_id = int(fov_id)
            row = project._fov_row(int(fov_id))
            resolved_path = project.resolve_source_uri(row["source_uri"])
            scene_index = int(row.get("scene_index") or 0)
            batch_id = row.get("batch_id")
            basic_key = batch_id or "default"
            has_basic = bool(project.has_calibration("basic", basic_key))
            has_picasso = bool(batch_id and project.has_calibration("picasso", batch_id))
            has_drift = project.has_calibration("alignment", "channel_drift")
            use_calibrated = bool(calibrated and (has_basic or has_picasso or has_drift))
            has_virtual_channels = bool(_parse_channel_uris(row.get("channel_uris")))

            if self._workflow_dag is not None:
                self._workflow_dag.set_project_context(
                    project, fov_id=int(fov_id), batch_id=basic_key if has_basic else batch_id
                )

            if not use_calibrated and not has_virtual_channels:
                self._load_project_image(str(resolved_path), scene=scene_index)
                self._overlay_project_labels(project, int(fov_id))
                return

            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                raw_loaded = project.open_raw_fov(int(fov_id))
                well_tag = row.get("well_id") or row.get("well")
                well_suffix = f" · {well_tag}" if well_tag else ""
                if not use_calibrated:
                    # Multi-file virtual FOV: load all channels (e.g. Bright, AF594, DAPI)
                    info = f"FOV #{fov_id}{well_suffix} · {row.get('scene_name') or resolved_path.name} · {len(raw_loaded.channels)} ch"
                    if row.get("pixel_microns") is not None:
                        info += f" · {float(row['pixel_microns']):.3g} µm/px"
                    self._apply_loaded_image(
                        raw_loaded,
                        source_key=f"project:{project.root}:fov:{int(fov_id)}",
                        info=info,
                        same_dataset=False,
                        show_scenes=False,
                    )
                    self._overlay_project_labels(project, int(fov_id))
                    return

                cal_channels: list[ChannelData] = []
                for idx, ch in enumerate(raw_loaded.channels):
                    arr = project.get_calibrated_frame(
                        int(fov_id),
                        ch.name,
                        t=0,
                        apply_basic=has_basic,
                        apply_drift=has_drift,
                        apply_picasso=has_picasso,
                    )
                    cal_channels.append(
                        ChannelData(
                            data=arr,
                            name=ch.name,
                            lut=ch.lut or DEFAULT_LUTS[idx % len(DEFAULT_LUTS)],
                        )
                    )
                cal_loaded = LoadedImage(
                    path=resolved_path,
                    axes="YX",
                    channels=cal_channels,
                    source=f"{project.name} · Calibrated",
                    pixel_microns=float(row["pixel_microns"]),
                    time_interval_s=row.get("time_interval_s"),
                    scenes=raw_loaded.scenes,
                    scene_index=scene_index,
                    backend=raw_loaded.backend,
                )
                info = f"FOV #{fov_id}{well_suffix} · {row.get('scene_name') or resolved_path.name} · Calibrated"
                if row.get("pixel_microns") is not None:
                    info += f" · {float(row['pixel_microns']):.3g} µm/px"
                self._apply_loaded_image(
                    cal_loaded,
                    source_key=f"project:{project.root}:fov:{int(fov_id)}:cal",
                    info=info,
                    same_dataset=False,
                    show_scenes=False,
                )
                self._overlay_project_labels(project, int(fov_id))
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:
            QMessageBox.warning(self, "Load FOV failed", f"FOV #{fov_id}\n\n{exc}")

    def _extract_active_cellsift_channels(
        self,
        channel_map: Mapping[str, str | None] | None = None,
    ) -> tuple[Any | None, Any | None, Any | None, str, list[str], dict[str, str | None]]:
        """Extract current 2D (Bright, AF594, DAPI) planes, title, available channels & resolved mapping."""
        import numpy as np

        self._ensure_hyperview()
        hv = self._viewer_panel._hyperview
        if hv is None or not hv.layers:
            return None, None, None, "", [], {"bright": None, "nilered": None, "dapi": None}
        step = tuple(hv.viewer.dims.current_step)

        def _plane_2d(layer: Any) -> np.ndarray:
            arr = layer.data
            if getattr(arr, "ndim", 2) <= 2:
                return np.asarray(arr)
            n_lead = arr.ndim - 2
            idx = tuple(
                int(step[i]) if i < len(step) and 0 <= int(step[i]) < arr.shape[i] else 0
                for i in range(n_lead)
            )
            return np.asarray(arr[idx])

        planes_by_name: dict[str, np.ndarray] = {}
        available_channels: list[str] = []
        for layer in hv.layers:
            name = str(layer.name)
            if name not in planes_by_name:
                available_channels.append(name)
                planes_by_name[name] = _plane_2d(layer)

        # Auto-infer semantic channels first, then apply any explicit overrides
        auto_b = auto_r = auto_d = None
        for name in available_channels:
            lname = name.lower()
            if auto_b is None and any(k in lname for k in ("bright", "phase", "bf", "trans", "dic", "c00")):
                auto_b = name
            elif auto_r is None and any(k in lname for k in ("af594", "nile", "red", "mcherry", "txred", "membrane", "c01")):
                auto_r = name
            elif auto_d is None and any(k in lname for k in ("dapi", "blue", "hoechst", "nucleoid", "c02")):
                auto_d = name
        if auto_b is None and available_channels:
            auto_b = available_channels[0]

        if channel_map is not None:
            sel_b = channel_map.get("bright") if "bright" in channel_map else auto_b
            sel_r = channel_map.get("nilered") if "nilered" in channel_map else auto_r
            sel_d = channel_map.get("dapi") if "dapi" in channel_map else auto_d
            if sel_b not in planes_by_name:
                sel_b = auto_b
            if sel_r not in planes_by_name:
                sel_r = None
            if sel_d not in planes_by_name:
                sel_d = None
        else:
            sel_b, sel_r, sel_d = auto_b, auto_r, auto_d

        bright = planes_by_name.get(sel_b) if sel_b is not None else None
        nilered = planes_by_name.get(sel_r) if sel_r is not None else None
        dapi = planes_by_name.get(sel_d) if sel_d is not None else None
        resolved_map = {"bright": sel_b, "nilered": sel_r, "dapi": sel_d}
        title = self._viewer_panel._source_label.text().split(" · ")[0]
        return bright, nilered, dapi, title, available_channels, resolved_map

    def _apply_cellsift_thresholds_to_workflow(
        self, threshold_high: float, threshold_low: float
    ) -> int:
        """Write tuned CellSift thresholds back into DAG ``segment.cellsift_filter`` node(s)."""
        th_hi = float(threshold_high)
        th_lo = float(threshold_low)
        self._last_cellsift_thresholds = (th_hi, th_lo)
        updated = 0
        if self._workflow_dag is not None:
            for node in self._workflow_dag.workflow.nodes:
                if node.op == "segment.cellsift_filter":
                    node.params["threshold_high"] = round(th_hi, 4)
                    node.params["threshold_low"] = round(th_lo, 4)
                    updated += 1
                    if (
                        self._node_inspector is not None
                        and getattr(self._node_inspector, "_node", None) is not None
                        and self._node_inspector._node.id == node.id
                    ):
                        self._node_inspector.set_node(
                            node,
                            self._node_inspector._desc,
                            channels=self._workflow_dag.available_channels(),
                        )
            if updated > 0:
                if hasattr(self._workflow_dag, "cache"):
                    self._workflow_dag.cache.clear()
                if hasattr(self._workflow_dag, "schedule_roi_refresh"):
                    self._workflow_dag.schedule_roi_refresh()
        return updated

    def _locate_patch_on_canvas(self, y0: int, y1: int, x0: int, x1: int) -> bool:
        """Center & zoom the main Napari viewport onto the selected CellSift patch bounds."""
        import numpy as np

        hv = getattr(self._viewer_panel, "_hyperview", None)
        viewer = getattr(hv, "viewer", None) if hv is not None else None
        if viewer is None:
            return False

        cy = 0.5 * (float(y0) + float(y1))
        cx = 0.5 * (float(x0) + float(x1))
        ph = max(16.0, float(y1 - y0))
        pw = max(16.0, float(x1 - x0))
        try:
            cur_center = list(viewer.camera.center)
            if len(cur_center) >= 2:
                cur_center[-2] = cy
                cur_center[-1] = cx
                viewer.camera.center = tuple(cur_center)
            else:
                viewer.camera.center = (cy, cx)
            canvas_w = max(200.0, float(hv.width() or 640))
            canvas_h = max(200.0, float(hv.height() or 480))
            viewer.camera.zoom = float(min(canvas_w / (pw * 1.8), canvas_h / (ph * 1.8)))
        except Exception:
            pass

        # Highlight selected patch rectangle on main Napari canvas
        rect = np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=np.float32)
        layer_name = "CellSift Patch Focus"
        try:
            if layer_name in viewer.layers:
                lyr = viewer.layers[layer_name]
                lyr.data = [rect]
                lyr.visible = True
            else:
                viewer.add_shapes(
                    [rect],
                    shape_type="rectangle",
                    name=layer_name,
                    edge_color="#38bdf8",
                    face_color=[0.22, 0.74, 0.97, 0.12],
                    edge_width=4,
                )
        except Exception:
            pass
        return True

    def open_cellsift_patch_inspector(
        self,
        *,
        auto_score: bool = True,
        params: Any = None,
        _infer_fn: Any = None,
        channel_map: Mapping[str, str | None] | None = None,
        force_rescore: bool = False,
    ) -> Any:
        """Open (or update) the non-modal CellSiftPatchInspector for the active frame.

        Reuses cached patch scores from the latest ``segment.cellsift_filter`` DAG
        run on the current frame when available; otherwise automatically runs
        ``cellsift_score`` on the active channels.
        """
        from ..ops.cellsift import CellSiftParams, cellsift_score
        from .cellsift_inspector import CellSiftPatchInspector

        # If a real Project is active but no concrete FOV has been loaded onto canvas yet,
        # automatically load its first valid FOV so clicking Open Patch Heatmap works out-of-the-box!
        proj = self._active_project or self._dataset_panel.project.active_project
        if proj is not None and self._current_image_path is None:
            cached_df = getattr(self._dataset_panel.project, "_cached_fov_df", None)
            first_fid = self._pick_initial_project_fov(proj, cached_df)
            if first_fid is not None:
                self._pending_initial_project_fov = None
                self._load_project_fov(
                    proj,
                    first_fid,
                    calibrated=bool(self._dataset_panel.project.calibrated_checkbox.isChecked()),
                )

        bright, nilered, dapi, title, avail_chs, resolved_map = self._extract_active_cellsift_channels(
            channel_map=channel_map
        )
        if bright is None:
            QMessageBox.information(self, "CellSift Patch Heatmap", "Load an image or FOV first.")
            return None

        same_cache = (
            (not force_rescore)
            and (self._last_cellsift_source_key == self._current_image_path)
            and (
                channel_map is None
                or self._last_cellsift_channel_map == resolved_map
            )
        )
        patches = self._last_cellsift_patches if same_cache else None
        summary = dict(self._last_cellsift_summary) if patches is not None else {}
        th_hi, th_lo = self._last_cellsift_thresholds

        if patches is None and auto_score:
            cfg = params
            if cfg is None:
                node_params: dict[str, Any] = {}
                if self._workflow_dag is not None:
                    for n in self._workflow_dag.workflow.nodes:
                        if n.op == "segment.cellsift_filter":
                            node_params = dict(n.params)
                            break
                cfg = CellSiftParams.model_validate(node_params)
            th_hi = float(cfg.threshold_high)
            th_lo = float(cfg.threshold_low)
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                res = cellsift_score(
                    bright,
                    nilered=nilered,
                    dapi=dapi,
                    params=cfg,
                    _infer_fn=_infer_fn,
                )
                patches = res.patches
                summary = dict(res.summary)
                self._last_cellsift_patches = patches
                self._last_cellsift_summary = summary
                self._last_cellsift_thresholds = (th_hi, th_lo)
                self._last_cellsift_source_key = self._current_image_path
                self._last_cellsift_channel_map = dict(resolved_map)
            except Exception as exc:
                QMessageBox.warning(
                    self,
                    "CellSift Scoring Failed",
                    f"Could not score the active frame with CellSift v5:\n\n{exc}",
                )
                return None
            finally:
                QApplication.restoreOverrideCursor()

        if patches is None:
            return None

        if self._cellsift_inspector is None:
            dlg = CellSiftPatchInspector(self.tokens, self)
            dlg.locate_patch_requested.connect(self._locate_patch_on_canvas)
            dlg.apply_thresholds_requested.connect(self._apply_cellsift_thresholds_to_workflow)
            dlg.channel_mapping_rescore_requested.connect(
                lambda cmap: self.open_cellsift_patch_inspector(
                    channel_map=cmap, force_rescore=True
                )
            )
            self._cellsift_inspector = dlg

        self._cellsift_inspector.set_data(
            bright=bright,
            patches_df=patches,
            nilered=nilered,
            dapi=dapi,
            summary=summary,
            threshold_high=th_hi,
            threshold_low=th_lo,
            title=title,
            available_channels=avail_chs,
            channel_map=resolved_map,
        )
        self._cellsift_inspector.show()
        self._cellsift_inspector.raise_()
        self._cellsift_inspector.activateWindow()
        return self._cellsift_inspector

    def _on_plate_viewer_load_fov(self, fov_id: int) -> None:
        proj = self._active_project or self._dataset_panel.project.active_project
        if proj is None:
            return
        self._load_project_fov(proj, int(fov_id))

    def _on_plate_viewer_inspect_patch(self, fov_id: int) -> None:
        proj = self._active_project or self._dataset_panel.project.active_project
        if proj is None:
            return
        if self._active_fov_id != int(fov_id):
            self._load_project_fov(proj, int(fov_id))
        self.open_cellsift_patch_inspector()

    def open_plate_viewer(self) -> Any:
        """Open (or raise) the non-modal 96/384-well ``PlateViewerDialog`` for the active Project."""
        from .plate_viewer import PlateViewerDialog

        proj = self._active_project or self._dataset_panel.project.active_project
        if proj is None:
            QMessageBox.information(
                self,
                "Plate Map",
                "Open a .momia3 Project containing well metadata first.",
            )
            return None
        if not proj.list_plates():
            QMessageBox.information(
                self,
                "Plate Map",
                f"Project {proj.name!r} has no parsed well metadata (well_id/well columns).",
            )
            return None

        if self._plate_viewer is None:
            dlg = PlateViewerDialog(proj, self.tokens, parent=self)
            dlg.fov_load_requested.connect(self._on_plate_viewer_load_fov)
            dlg.inspect_patch_heatmap_requested.connect(self._on_plate_viewer_inspect_patch)
            self._plate_viewer = dlg
        else:
            self._plate_viewer.set_project(proj)

        self._plate_viewer.show()
        self._plate_viewer.raise_()
        self._plate_viewer.activateWindow()
        return self._plate_viewer

    def _on_scene_changed(self, scene_index: int) -> None:
        self._clear_cell_interaction_state(clear_history=True)
        if self._current_image_path:
            self._load_project_image(self._current_image_path, scene=scene_index)

    def _popout_hyperview_controls(self) -> None:
        widget = self._viewer_panel._hyperview
        if widget is None:
            return
        from .hyperview import HyperViewChannelPanel

        if self._hyperview_popout is None:
            dialog = QDialog(self)
            dialog.setObjectName("HyperViewPopout")
            dialog.setWindowTitle("momia3 · Channels & Composite")
            dialog.resize(self.tokens.px(820), self.tokens.px(360))
            dialog.setStyleSheet(build_stylesheet(self.tokens))
            layout = QVBoxLayout(dialog)
            layout.setContentsMargins(self.tokens.space(1.0), self.tokens.space(1.0), self.tokens.space(1.0), self.tokens.space(1.0))
            panel = HyperViewChannelPanel(widget.viewer, self.tokens, compact=False)
            panel.bind_layers(widget.layers)
            if self._hyperview_controls is not None:
                dialog.finished.connect(lambda _r=0: self._hyperview_controls.sync_all())
            layout.addWidget(panel)
            self._hyperview_popout = dialog
        self._hyperview_popout.show()
        self._hyperview_popout.raise_()
        self._hyperview_popout.activateWindow()

    def _initialize_splitter(self) -> None:
        if self._splitter_initialized:
            return
        self._splitter_initialized = True
        width = self._splitter.width() or self.width()
        if width <= 0:
            return
        left = min(self.tokens.px(320), max(self.tokens.px(250), int(width * 0.20)))
        right = min(self.tokens.px(460), max(self.tokens.px(390), int(width * 0.28)))
        center = max(self.tokens.px(400), width - left - right)
        self._splitter.setSizes([left, center, right])

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._initialize_splitter)
        QTimer.singleShot(0, self._ensure_hyperview)

    def closeEvent(self, event) -> None:
        if getattr(self._inspector, "copilot_panel", None) is not None:
            self._inspector.copilot_panel.dispose()
        self._viewer_panel.dispose_stage_map()
        if self._workflow_dag is not None:
            self._workflow_dag.dispose()
        if self._dag_popout is not None:
            self._dag_popout.close_silently()
            self._dag_popout = None
        if hasattr(self, "_inspector") and self._inspector is not None:
            self._inspector.close_popouts()
        if self._composer is not None:
            self._composer._mark_disposed()
        if self._hyperview_popout is not None:
            self._hyperview_popout.close()
            self._hyperview_popout = None
        if self._roi_window is not None:
            self._roi_window.close()
        if self._plugin_dialog is not None:
            self._plugin_dialog.close()
        if self._cellsift_inspector is not None:
            self._cellsift_inspector.close()
            self._cellsift_inspector = None
        if self._plate_viewer is not None:
            self._plate_viewer.close()
            self._plate_viewer = None
        hyperview = self._viewer_panel._hyperview
        if hyperview is not None:
            try:
                hyperview.viewer.close()
            except Exception:
                pass
        super().closeEvent(event)

    def open_omnipose_weights_dialog(self) -> None:
        """Open a modal dialog to inspect and download pretrained Omnipose-Lite weights."""
        from qtpy.QtCore import QThread
        from qtpy.QtWidgets import QProgressBar

        from momia3.models.omnipose_lite.weights import (
            download_omnipose_weights,
            list_omnipose_models,
        )

        class _DownloadWorker(QThread):
            progress = Signal(int, int)
            finished_dl = Signal(bool, str)

            def __init__(self, model_name: str, parent: QWidget | None = None) -> None:
                super().__init__(parent)
                self._model_name = model_name

            def run(self) -> None:
                try:
                    out = download_omnipose_weights(
                        self._model_name,
                        progress_cb=lambda d, t: self.progress.emit(int(d), int(t or 0)),
                    )
                    self.finished_dl.emit(True, str(out))
                except Exception as exc:
                    self.finished_dl.emit(False, str(exc))

        dlg = QDialog(self)
        dlg.setObjectName("OmniposeWeightsDialog")
        dlg.setWindowTitle("Omnipose-Lite Pretrained Weights")
        dlg.setMinimumWidth(self.tokens.px(480))
        dlg.setStyleSheet(build_stylesheet(self.tokens))

        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(
            self.tokens.space(1.2), self.tokens.space(1.2), self.tokens.space(1.2), self.tokens.space(1.2)
        )
        lay.setSpacing(self.tokens.space(0.7))

        combo = QComboBox()
        status_lbl = QLabel("")
        status_lbl.setProperty("role", "dim")
        status_lbl.setWordWrap(True)

        rows_ref: list[list[dict[str, Any]]] = [[]]

        def _refresh() -> None:
            cur = combo.currentText()
            rows = list_omnipose_models()
            rows_ref[0] = rows
            combo.blockSignals(True)
            combo.clear()
            for r in rows:
                tag = " [installed]" if r["installed"] else ""
                combo.addItem(f"{r['model']}{tag}", r["model"])
            for i in range(combo.count()):
                if cur and str(combo.itemData(i)) == cur.split()[0]:
                    combo.setCurrentIndex(i)
                    break
            combo.blockSignals(False)
            _update_status()

        def _update_status() -> None:
            idx = combo.currentIndex()
            if 0 <= idx < len(rows_ref[0]):
                r = rows_ref[0][idx]
                if r["installed"]:
                    status_lbl.setText(f"✓ Installed at: {r['path']}\n{r['description']}")
                else:
                    status_lbl.setText(f"Not downloaded yet · {r['description']}")

        combo.currentIndexChanged.connect(lambda _i: _update_status())
        lay.addWidget(QLabel("Select pretrained Omnipose model:"))
        lay.addWidget(combo)
        lay.addWidget(status_lbl)

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setVisible(False)
        lay.addWidget(bar)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        dl_btn = QPushButton("Download")
        dl_btn.setProperty("variant", "primary")
        btn_row.addWidget(close_btn)
        btn_row.addWidget(dl_btn)
        lay.addLayout(btn_row)

        worker_ref: list[_DownloadWorker | None] = [None]

        def _start_download() -> None:
            model_name = str(combo.currentData() or "bact_phase_omnitorch_0")
            dl_btn.setEnabled(False)
            bar.setVisible(True)
            bar.setValue(0)
            status_lbl.setText(f"Downloading {model_name}…")
            w = _DownloadWorker(model_name, dlg)

            def _on_prog(done: int, total: int) -> None:
                if total > 0:
                    bar.setValue(min(100, int(done * 100 / total)))

            def _on_done(ok: bool, msg: str) -> None:
                dl_btn.setEnabled(True)
                if ok:
                    bar.setValue(100)
                    _refresh()
                    status_lbl.setText(f"✓ Downloaded to {msg}")
                else:
                    status_lbl.setText(f"✗ Download failed: {msg}")
                worker_ref[0] = None

            w.progress.connect(_on_prog)
            w.finished_dl.connect(_on_done)
            worker_ref[0] = w
            w.start()

        dl_btn.clicked.connect(_start_download)
        _refresh()
        dlg.exec()

    def open_plugins(self) -> None:
        from .plugins import PluginManagerDialog

        if self._plugins is None or self._plugin_context is None:
            self._load_plugins()
        if self._plugin_dialog is None:
            self._plugin_dialog = PluginManagerDialog(self._plugins, self._plugin_context, parent=self)
        self._plugin_dialog.show()
        self._plugin_dialog.raise_()
        self._plugin_dialog.activateWindow()

    def open_roi_manager(self) -> None:
        from .roi_manager import ROIManagerWindow

        self._ensure_hyperview()
        viewer = self._viewer_panel._hyperview.viewer
        if self._roi_window is None:
            win = ROIManagerWindow(self._ensure_roi_session(), self.tokens, parent=self, viewer=viewer)
            win.cell_rois_committed.connect(self.apply_cell_rois_to_labels)
            win.closed.connect(self._on_roi_window_closed)
            self._roi_window = win
        else:
            self._roi_window.attach_viewer(viewer)
        # Ensure currently selected cell contours are freshly populated in ROI Manager
        if self._selected_cell_ids:
            layer = self._active_labels_layer()
            sl = self._labels_slice_2d(layer) if layer is not None else None
            if layer is not None and sl is not None:
                arr, slice_idx = sl
                cache = self._get_label_cache(layer, arr, slice_idx)
                self._sync_selected_cells_to_roi(arr, layer=layer, slice_idx=slice_idx, cache=cache)
        self._roi_window.show()
        self._roi_window.raise_()
        self._roi_window.activateWindow()
        self._refresh_cell_overlay()


def launch_shell(
    path: str | Path | None = None,
    *,
    exec_app: bool = True,
) -> MainShell:
    """Launch the unified ``MainShell`` GUI (optional image file, folder, or ``.momia3`` Project)."""
    import sys

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    initialize_application(app=app)
    shell = MainShell()
    shell._qt_app = app
    if path is not None:
        candidate = Path(path).expanduser().resolve()
        if candidate.is_dir():
            shell._dataset_panel.project.open_project(candidate)
        elif candidate.exists():
            shell._dataset_panel.project.open_project(candidate.parent)
            shell._load_project_image(str(candidate))
    shell.show()
    shell.raise_()
    shell.activateWindow()
    if exec_app:
        app.exec()
    return shell


def _section(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setProperty("role", "section")
    return label


def _dim(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "dim")
    return label
