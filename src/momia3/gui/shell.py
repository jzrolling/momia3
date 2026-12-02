"""Minimalist 3-column workstation shell for momia3.

Left: Project tree + HyperView channels.
Center: Full-bleed napari canvas with slim ROI/Tools bar and dimension sliders.
Right: Analyze (Presets + Quick Tune + Edit steps popup) and Results tabs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtCore import QSize, QTimer, Qt, Signal
from qtpy.QtWidgets import (
    QApplication,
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

from .icons import line_icon
from .results import ResultsPanel
from .theme import Tokens, build_stylesheet, initialize_application

__all__ = ["MainShell"]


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
    scene_changed = Signal(int)
    roi_requested = Signal()
    plugins_requested = Signal()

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
        self.setObjectName("InspectorPanel")
        self.setMinimumWidth(tokens.px(320))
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
        self._layout.addWidget(self.tabs, 1)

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


class MainShell(QWidget):
    """Minimalist 3-column workstation shell for momia3."""

    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        initialize_application()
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
        self._splitter_initialized = False
        self._composer = None
        self._workflow_mode = False
        self._workflow_popped_out = False
        self._workflow_dag = None
        self._dag_popout = None
        self._node_inspector = None
        self._current_image_path: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(self.tokens.space(0.8), self.tokens.space(0.8), self.tokens.space(0.8), self.tokens.space(0.8))
        root.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("MainSplitter")
        splitter.setChildrenCollapsible(False)
        self._splitter = splitter

        dataset = _DatasetPanel(self.tokens)
        dataset.hyperview_popout_requested.connect(self._popout_hyperview_controls)
        dataset.project.image_selected.connect(self._load_project_image)
        self._dataset_panel = dataset

        viewer = _ViewerPanel(self.tokens)
        viewer.magic_wand_toggled.connect(self._on_magic_wand_toggled)
        viewer.workflow_mode_toggled.connect(self.set_workflow_mode)
        viewer.scene_changed.connect(self._on_scene_changed)
        viewer.roi_requested.connect(self.open_roi_manager)
        viewer.plugins_requested.connect(self.open_plugins)
        self._viewer_panel = viewer

        inspector = _InspectorPanel(self.tokens)
        self._inspector = inspector

        splitter.addWidget(dataset)
        splitter.addWidget(viewer)
        splitter.addWidget(inspector)
        splitter.setSizes([self.tokens.px(230), self.tokens.px(790), self.tokens.px(360)])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        root.addWidget(splitter, 1)

        self._load_plugins()

    def _ensure_roi_session(self):
        from .roi_manager import demo_roi_session

        if self._roi_session is None:
            self._roi_session = demo_roi_session()
        return self._roi_session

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
        dag.results_ready.connect(self._on_dag_results)
        dag.popout_requested.connect(self.set_workflow_popped_out)
        node_inspector.params_changed.connect(dag.update_node_params)
        node_inspector.bypass_toggled.connect(lambda nid, bypassed: dag.toggle_node_bypass(nid, bypassed))

        self._node_inspector = node_inspector
        self._workflow_dag = dag
        self._inspector.set_workflow_inspector_widget(node_inspector)
        self._viewer_panel.set_dag_widget(dag)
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
        btn = self._viewer_panel._workflow_button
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
        self._ensure_composer()

    def _sync_magic_button(self, enabled: bool) -> None:
        btn = self._viewer_panel._magic_button
        if btn.isChecked() != enabled:
            btn.blockSignals(True)
            btn.setChecked(enabled)
            btn.blockSignals(False)

    def _on_magic_wand_toggled(self, enabled: bool) -> None:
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
        right = min(self.tokens.px(420), max(self.tokens.px(340), int(width * 0.25)))
        center = max(self.tokens.px(400), width - left - right)
        self._splitter.setSizes([left, center, right])

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._initialize_splitter)
        QTimer.singleShot(0, self._ensure_hyperview)

    def closeEvent(self, event) -> None:
        self._viewer_panel.dispose_stage_map()
        if self._workflow_dag is not None:
            self._workflow_dag.dispose()
        if self._dag_popout is not None:
            self._dag_popout.close_silently()
            self._dag_popout = None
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


def _section(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setProperty("role", "section")
    return label


def _dim(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "dim")
    return label
