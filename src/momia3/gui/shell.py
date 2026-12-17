"""Minimalist 3-column workstation shell for momia3.

Left: Project tree + HyperView channels.
Center: Full-bleed napari canvas with slim ROI/Tools bar and dimension sliders.
Right: Analyze (Presets + Quick Tune + Edit steps popup) and Results tabs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtCore import QSettings, QSize, QTimer, Qt, Signal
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

        self.results_panel = ResultsPanel(tokens, self)
        self.tabs.addTab(self._analyze_stack, "Analyze")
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
        self._cell_mouse_hooked = False
        self._workflow_popped_out = False
        self._workflow_dag = None
        self._dag_popout = None
        self._node_inspector = None
        self._agent_controller = None
        self._current_image_path: str | None = None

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
        dataset.project.project_changed.connect(self._on_project_changed)
        dataset.project.calibration_updated.connect(self._on_project_calibration_updated)
        self._dataset_panel = dataset

        viewer = _ViewerPanel(self.tokens)
        viewer.magic_wand_toggled.connect(self._on_magic_wand_toggled)
        viewer.workflow_mode_toggled.connect(self.set_workflow_mode)
        viewer.reset_view_requested.connect(self.reset_main_view)
        viewer.scene_changed.connect(self._on_scene_changed)
        viewer.roi_requested.connect(self.open_roi_manager)
        viewer.plugins_requested.connect(self.open_plugins)
        viewer.download_weights_requested.connect(self.open_omnipose_weights_dialog)
        self._viewer_panel = viewer

        inspector = _InspectorPanel(self.tokens)
        self._inspector = inspector

        # Wire AppToolBar controls cleanly to existing panels & actions
        toolbar.open_folder_requested.connect(dataset.project._choose_project)
        toolbar.init_project_requested.connect(dataset.project._init_project_dialog)
        toolbar.save_labels_requested.connect(self.save_active_labels_to_project)
        toolbar.magic_wand_toggled.connect(self._on_magic_wand_toggled)
        toolbar.workflow_toggled.connect(self.set_workflow_mode)
        toolbar.cell_edit_toggled.connect(self.set_cell_edit_mode)
        toolbar.roi_manager_requested.connect(self.open_roi_manager)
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
        ):
            if widget is not None:
                try:
                    widget.tokens = self.tokens
                except Exception:
                    pass
                widget.setStyleSheet(qss)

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
        for candidate in ("Labels (Project)", "Labels"):
            if candidate in viewer.layers:
                return viewer.layers[candidate]
        for layer in reversed(list(viewer.layers)):
            if layer.__class__.__name__ == "Labels":
                return layer
        return None

    def _sync_selected_cells_to_roi(self, labels_arr: Any) -> None:
        import numpy as np
        from ..ops.label_edit import label_contour_points

        selected = list(getattr(self, "_selected_cell_ids", ()))
        contours: dict[int, np.ndarray] = {}
        for cid in selected:
            pts = label_contour_points(labels_arr, cid)
            if pts is not None:
                contours[int(cid)] = pts
        session = self._ensure_roi_session()
        if self._roi_window is not None:
            self._roi_window.sync_cell_contours(contours, label="selected_cell")
        else:
            session.sync_cell_contours(contours, label="selected_cell")

    def pick_cell_at(self, y: float, x: float, *, additive: bool = False) -> int:
        """A-primary O(1) cell hit-test on active Labels + B-assist contour highlight."""
        from ..ops.label_edit import pick_label_at

        layer = self._active_labels_layer()
        if layer is None:
            return 0
        arr = layer.data[0] if getattr(layer.data, "ndim", 2) == 3 else layer.data
        cid = pick_label_at(arr, y, x)
        selected: list[int] = list(getattr(self, "_selected_cell_ids", ())) if additive else []
        if cid > 0 and cid not in selected:
            selected.append(cid)
        self._selected_cell_ids = selected
        self._sync_selected_cells_to_roi(arr)
        return cid

    def delete_selected_cells(self) -> int:
        """Delete currently selected cell instance(s) in place inside local bbox."""
        from ..ops.label_edit import delete_label

        layer = self._active_labels_layer()
        if layer is None:
            return 0
        arr = layer.data[0] if getattr(layer.data, "ndim", 2) == 3 else layer.data
        removed = 0
        for cid in list(getattr(self, "_selected_cell_ids", ())):
            if delete_label(arr, cid):
                removed += 1
        if removed:
            self._selected_cell_ids = []
            layer.data = layer.data
            self._sync_selected_cells_to_roi(arr)
        return removed

    def merge_selected_cells(self) -> int | None:
        """Merge multiple selected cells into the first selected cell ID."""
        from ..ops.label_edit import merge_labels

        layer = self._active_labels_layer()
        if layer is None:
            return None
        arr = layer.data[0] if getattr(layer.data, "ndim", 2) == 3 else layer.data
        target = merge_labels(arr, list(getattr(self, "_selected_cell_ids", ())))
        if target is not None:
            self._selected_cell_ids = [target]
            layer.data = layer.data
            self._sync_selected_cells_to_roi(arr)
        return target

    def split_selected_cell(
        self, p0_yx: tuple[float, float], p1_yx: tuple[float, float]
    ) -> int | None:
        """Split the selected cell along segment ``p0_yx -> p1_yx``."""
        from ..ops.label_edit import split_label_by_line

        selected = list(getattr(self, "_selected_cell_ids", ()))
        layer = self._active_labels_layer()
        if layer is None or not selected:
            return None
        arr = layer.data[0] if getattr(layer.data, "ndim", 2) == 3 else layer.data
        new_id = split_label_by_line(arr, selected[0], p0_yx, p1_yx)
        if new_id is not None:
            self._selected_cell_ids = [selected[0], new_id]
            layer.data = layer.data
            self._sync_selected_cells_to_roi(arr)
        return new_id

    def set_cell_edit_mode(self, enabled: bool) -> None:
        """Enable or disable interactive A/B cell click/right-click editing on the canvas."""
        self._cell_edit_mode = bool(enabled)
        if not self._cell_edit_mode:
            self._split_draw_mode = False
        btn = getattr(self._app_toolbar, "cell_edit_btn", None)
        if btn is not None and btn.isChecked() != self._cell_edit_mode:
            btn.blockSignals(True)
            btn.setChecked(self._cell_edit_mode)
            btn.blockSignals(False)

    def start_cell_split_mode(self) -> None:
        """Arm one-shot drag-to-split line cut for the currently selected cell."""
        if getattr(self, "_selected_cell_ids", ()):
            self._split_draw_mode = True

    def clear_cell_selection(self) -> None:
        """Clear selected cell IDs and B-assist contour highlights."""
        self._selected_cell_ids = []
        self._split_draw_mode = False
        layer = self._active_labels_layer()
        if layer is not None:
            arr = layer.data[0] if getattr(layer.data, "ndim", 2) == 3 else layer.data
            self._sync_selected_cells_to_roi(arr)

    def show_cell_context_menu(self, global_pos: Any = None, *, y: float | None = None, x: float | None = None) -> QMenu:
        """Build and show the A/B cell-editing right-click context menu."""
        if y is not None and x is not None:
            layer = self._active_labels_layer()
            if layer is not None:
                from ..ops.label_edit import pick_label_at

                arr = layer.data[0] if getattr(layer.data, "ndim", 2) == 3 else layer.data
                cid = pick_label_at(arr, y, x)
                if cid > 0 and cid not in self._selected_cell_ids:
                    self.pick_cell_at(y, x, additive=False)

        sel = list(getattr(self, "_selected_cell_ids", ()))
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
        act_clear = menu.addAction("Clear Selection  [Esc]")
        act_clear.setEnabled(bool(sel))
        act_clear.triggered.connect(self.clear_cell_selection)

        act_save = menu.addAction("Save Edits to manual_fix")
        has_proj = getattr(self, "_active_project", None) is not None
        act_save.setEnabled(has_proj and self._active_labels_layer() is not None)
        act_save.triggered.connect(self.save_active_labels_to_project)

        if global_pos is not None:
            menu.exec(global_pos)
        return menu

    def _on_canvas_mouse_drag(self, _viewer: Any, event: Any):
        pos = getattr(event, "position", None)
        if pos is None or len(pos) < 2:
            return
        y, x = float(pos[-2]), float(pos[-1])
        btn = getattr(event, "button", 1)

        if btn == 2 and (self._cell_edit_mode or self._active_labels_layer() is not None):
            if self._cell_edit_mode:
                self.show_cell_context_menu(QCursor.pos(), y=y, x=x)
            return

        if btn != 1:
            return

        if self._split_draw_mode and self._selected_cell_ids:
            p0 = (y, x)
            yield
            while getattr(event, "type", "") == "mouse_move":
                yield
            p1_pos = getattr(event, "position", pos)
            p1 = (float(p1_pos[-2]), float(p1_pos[-1]))
            self._split_draw_mode = False
            self.split_selected_cell(p0, p1)
            return

        if self._cell_edit_mode:
            mods = QApplication.keyboardModifiers()
            if mods & Qt.AltModifier and self._selected_cell_ids:
                p0 = (y, x)
                yield
                while getattr(event, "type", "") == "mouse_move":
                    yield
                p1_pos = getattr(event, "position", pos)
                p1 = (float(p1_pos[-2]), float(p1_pos[-1]))
                self.split_selected_cell(p0, p1)
                return
            additive = bool(mods & Qt.ShiftModifier)
            self.pick_cell_at(y, x, additive=additive)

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

    def keyPressEvent(self, event: Any) -> None:
        from qtpy.QtWidgets import QLineEdit, QPlainTextEdit, QTextEdit

        focus = QApplication.focusWidget()
        in_text_input = isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit))
        if not in_text_input:
            key = event.key()
            mods = event.modifiers()
            if (key == Qt.Key_R and mods == Qt.NoModifier) or (
                key == Qt.Key_0 and bool(mods & (Qt.ControlModifier | Qt.MetaModifier))
            ):
                if self.reset_main_view():
                    event.accept()
                    return
        if self._cell_edit_mode and not in_text_input:
            key = event.key()
            if key in (Qt.Key_Delete, Qt.Key_Backspace):
                if self.delete_selected_cells():
                    event.accept()
                    return
            elif key == Qt.Key_M:
                if self.merge_selected_cells() is not None:
                    event.accept()
                    return
            elif key == Qt.Key_S and event.modifiers() == Qt.NoModifier:
                self.start_cell_split_mode()
                event.accept()
                return
            elif key == Qt.Key_Escape:
                self.clear_cell_selection()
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
            self._cell_mouse_hooked = True
        self._ensure_composer()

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

    def _load_project_image(self, path_text: str, scene: int = 0) -> None:
        from ..io import SceneMeta, open_image

        path = Path(path_text)
        same_dataset = self._current_image_path == str(path)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._ensure_hyperview()
            loaded = open_image(path, scene=scene)
            self._current_image_path = str(path)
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
            info = f"{path.name} · {loaded.source}"
            if loaded.pixel_microns is not None:
                info += f" · {loaded.pixel_microns:.3g} µm/px"
            self._viewer_panel.set_source_info(
                info,
                axes=axes,
                scenes=loaded.scenes,
                scene_index=loaded.scene_index,
            )
            if len(loaded.scenes) > 1:
                stage_map = self._viewer_panel.ensure_stage_map()
                metas = loaded.scene_metas or tuple(
                    SceneMeta(index=i, name=s) for i, s in enumerate(loaded.scenes)
                )
                if not same_dataset:
                    stage_map.set_dataset(path, metas, active_index=loaded.scene_index)
                    self._viewer_panel._stage_map_button.setChecked(True)
                else:
                    stage_map.set_active_scene(loaded.scene_index)
            if not same_dataset:
                self._inspector.results_panel.clear_results()
            if self._composer is not None:
                if not same_dataset:
                    self._composer.on_source_dataset_changed()
                else:
                    self._composer._schedule_preview()
            if self._workflow_dag is not None:
                if not same_dataset:
                    self._workflow_dag.on_source_dataset_changed()
                    if self._node_inspector is not None:
                        self._node_inspector.set_channels(self._workflow_dag.available_channels())
                else:
                    self._workflow_dag.cache.clear()
                    self._workflow_dag.schedule_roi_refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Load failed", f"{path}\n\n{exc}")
        finally:
            QApplication.restoreOverrideCursor()

    def _sync_project_toolbar_state(self, project: Any) -> None:
        is_proj = project is not None
        self._app_toolbar.save_labels_btn.setEnabled(is_proj)
        self._app_toolbar.init_proj_btn.setVisible(not is_proj)
        if is_proj:
            self._app_toolbar.project_badge.setText(f"Project · {project.name}")
            self._app_toolbar.project_badge.setProperty("role", "chip-ok")
        else:
            self._app_toolbar.project_badge.setText("Folder")
            self._app_toolbar.project_badge.setProperty("role", "chip")
        self._app_toolbar.project_badge.style().unpolish(self._app_toolbar.project_badge)
        self._app_toolbar.project_badge.style().polish(self._app_toolbar.project_badge)

    def _on_project_changed(self, project: Any) -> None:
        self._active_project = project
        self._sync_project_toolbar_state(project)
        if hasattr(self, "_inspector") and hasattr(self._inspector, "results_panel"):
            self._inspector.results_panel.set_project(project)
        if self._workflow_dag is not None:
            fov_id = self._dataset_panel.project.active_fov_id if hasattr(self, "_dataset_panel") else None
            self._workflow_dag.set_project_context(project, fov_id=fov_id)

    def _on_project_calibration_updated(self, project: Any) -> None:
        self._active_project = project
        if self._workflow_dag is not None:
            fov_id = self._dataset_panel.project.active_fov_id if hasattr(self, "_dataset_panel") else None
            self._workflow_dag.set_project_context(project, fov_id=fov_id, clear_cache=True)

    def _overlay_project_labels(self, project: Any, fov_id: int) -> None:
        if self._viewer_panel._hyperview is None:
            return
        viewer = self._viewer_panel._hyperview.viewer
        layer_name = "Labels (Project)"
        if not project.has_labels(fov_id):
            if layer_name in viewer.layers:
                viewer.layers.remove(layer_name)
            return
        labels = project.get_labels(fov_id)
        if labels.ndim == 3 and labels.shape[0] == 1:
            labels = labels[0]
        if layer_name in viewer.layers:
            viewer.layers[layer_name].data = labels
            viewer.layers[layer_name].visible = True
        else:
            viewer.add_labels(labels, name=layer_name, opacity=0.45)

    def save_active_labels_to_project(self) -> bool:
        """Save the active Napari Labels layer back into the open momia3.Project."""
        sidebar = self._dataset_panel.project
        if sidebar.active_project is None or sidebar.active_fov_id is None:
            return False
        hv = self._viewer_panel._hyperview
        viewer = hv.viewer if hv is not None else None
        if viewer is None:
            return False
        label_layer = None
        if "Labels (Project)" in viewer.layers:
            label_layer = viewer.layers["Labels (Project)"]
        else:
            for layer in reversed(list(viewer.layers)):
                if type(layer).__name__ == "Labels":
                    label_layer = layer
                    break
        if label_layer is None:
            return False
        sidebar.save_labels_to_project(label_layer.data)
        return True

    def _load_project_fov(self, project: Any, fov_id: int, calibrated: bool = False) -> None:
        from ..io import ChannelData, DEFAULT_LUTS, LoadedImage

        try:
            row = project._fov_row(int(fov_id))
            resolved_path = project.resolve_source_uri(row["source_uri"])
            scene_index = int(row.get("scene_index") or 0)
            batch_id = row.get("batch_id")
            basic_key = batch_id or "default"
            has_basic = bool(project.has_calibration("basic", basic_key))
            has_picasso = bool(batch_id and project.has_calibration("picasso", batch_id))
            has_drift = project.has_calibration("alignment", "channel_drift")
            use_calibrated = bool(calibrated and (has_basic or has_picasso or has_drift))

            if self._workflow_dag is not None:
                self._workflow_dag.set_project_context(
                    project, fov_id=int(fov_id), batch_id=basic_key if has_basic else batch_id
                )

            if not use_calibrated:
                self._load_project_image(str(resolved_path), scene=scene_index)
                self._overlay_project_labels(project, int(fov_id))
                return

            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._ensure_hyperview()
                raw_loaded = project.open_raw_fov(int(fov_id))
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
                self._current_image_path = str(resolved_path)
                widget = self._viewer_panel._hyperview
                reused = widget.load_image(cal_loaded, preserve_display=False)
                if self._hyperview_controls is not None:
                    if reused:
                        self._hyperview_controls.sync_all()
                    else:
                        self._hyperview_controls.bind_layers(widget.layers)
                if self._hyperview_dimensions is not None:
                    self._hyperview_dimensions.bind_layers(widget.layers)
                info = f"FOV #{fov_id} · {row.get('scene_name') or resolved_path.name} · Calibrated"
                if row.get("pixel_microns") is not None:
                    info += f" · {float(row['pixel_microns']):.3g} µm/px"
                self._viewer_panel.set_source_info(
                    info,
                    axes="YX",
                    scenes=(),
                    scene_index=0,
                )
                self._overlay_project_labels(project, int(fov_id))
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:
            QMessageBox.warning(self, "Load FOV failed", f"FOV #{fov_id}\n\n{exc}")

    def _on_scene_changed(self, scene_index: int) -> None:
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
            self._roi_window = ROIManagerWindow(self._ensure_roi_session(), self.tokens, parent=self, viewer=viewer)
        else:
            self._roi_window.attach_viewer(viewer)
        self._roi_window.show()
        self._roi_window.raise_()
        self._roi_window.activateWindow()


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
