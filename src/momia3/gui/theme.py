"""Design tokens, multi-theme presets, and QSS for the momia3 GUI shell.

Supports three curated dark workstation themes:
- ``obsidian``: **Obsidian Precision** — cool obsidian slate with tonal
  elevation and restrained cyan precision accents.
- ``graphite``: **Studio Graphite** — color-neutral darkroom charcoal engineered
  to avoid color-cast distortion when inspecting fluorescence LUTs.
- ``classic``: **Classic Slate** — the original flat dark gray palette (kept
  as :data:`DARK` for backwards compatibility).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from string import Template

from qtpy.QtGui import QColor, QFont, QFontDatabase, QPalette
from qtpy.QtWidgets import QApplication

__all__ = [
    "CLASSIC",
    "DARK",
    "GRAPHITE",
    "OBSIDIAN",
    "SCALE_PRESETS",
    "THEME_PRESETS",
    "Palette",
    "Tokens",
    "apply_app_palette",
    "build_stylesheet",
    "get_theme_tokens",
    "initialize_application",
]

SCALE_PRESETS = {"small": 0.85, "normal": 1.0, "large": 1.15, "xlarge": 1.3}


@dataclass(frozen=True)
class Palette:
    bg: str
    surface: str
    surface_alt: str
    border: str
    border_strong: str
    text: str
    text_dim: str
    text_disabled: str
    accent: str
    success: str
    danger: str
    warning: str
    # Extended surface & DAG tokens (optional defaults preserve positional/12-arg compatibility)
    surface_hover: str = "#474747"
    input_bg: str = "#2b2b2b"
    viewer_bg: str = "#232323"
    accent_soft: str = "#1d3448"
    accent_border: str = "#2b5b83"
    accent_hover: str = "#2aa7ff"
    chip_bg: str = "#2b2b2b"
    ok_bg: str = "#233323"
    ok_border: str = "#355635"
    dag_canvas: str = "#16181d"
    dag_grid: str = "#232732"
    dag_node: str = "#252932"
    dag_header: str = "#1e222a"
    dag_node_border: str = "#3d4452"
    show_dag_grid: bool = True
    # Clean borderless/tonal chrome tokens (True in classic, quiet/borderless in obsidian/graphite)
    tonal_chrome: bool = False
    card_bg: str = "#2b2b2b"
    slider_track: str = "#3c3c3c"
    slider_fill: str = "#4c7896"
    # High-contrast canvas overlay tokens (visible on both dark fluorescence & brightfield/print)
    overlay_roi: str = "#22d3ee"
    overlay_selection: str = "#ff9f1c"
    overlay_hover: str = "#ff2d95"
    overlay_draft: str = "#ff2e63"
    overlay_handle_edge: str = "#0b0f17"


CLASSIC = Palette(
    bg="#2b2b2b",
    surface="#333333",
    surface_alt="#3c3c3c",
    border="#4a4a4a",
    border_strong="#5f5f5f",
    text="#e8e8e8",
    text_dim="#9e9e9e",
    text_disabled="#6b6b6b",
    accent="#2196f3",
    success="#4caf50",
    danger="#f44336",
    warning="#ffb300",
    surface_hover="#474747",
    input_bg="#2b2b2b",
    viewer_bg="#232323",
    accent_soft="#1d3448",
    accent_border="#2b5b83",
    accent_hover="#2aa7ff",
    chip_bg="#2b2b2b",
    ok_bg="#233323",
    ok_border="#355635",
    dag_canvas="#16181d",
    dag_grid="#212530",
    dag_node="#252932",
    dag_header="#1e222a",
    dag_node_border="#3d4452",
    show_dag_grid=False,
    tonal_chrome=False,
    card_bg="#2b2b2b",
    slider_track="#3c3c3c",
    slider_fill="#4c7896",
    overlay_roi="#2dd4bf",
    overlay_selection="#ff9f1c",
    overlay_hover="#ff2d95",
    overlay_draft="#ef233c",
    overlay_handle_edge="#0b0f17",
)

OBSIDIAN = Palette(
    bg="#0e1116",
    surface="#151922",
    surface_alt="#1e2430",
    border="#222938",
    border_strong="#374151",
    text="#e6edf3",
    text_dim="#8b949e",
    text_disabled="#555e6b",
    accent="#38bdf8",
    success="#34d399",
    danger="#f87171",
    warning="#fbbf24",
    surface_hover="#272f40",
    input_bg="#10131a",
    viewer_bg="#090b0f",
    accent_soft="#153246",
    accent_border="#256389",
    accent_hover="#60ccfa",
    chip_bg="#11151d",
    ok_bg="#122b23",
    ok_border="#1f5342",
    dag_canvas="#0b0d12",
    dag_grid="#1b212e",
    dag_node="#161b24",
    dag_header="#11151d",
    dag_node_border="#2a3244",
    show_dag_grid=True,
    tonal_chrome=True,
    card_bg="#1a202c",
    slider_track="#252c3b",
    slider_fill="#256389",
    overlay_roi="#22d3ee",
    overlay_selection="#ff9f1c",
    overlay_hover="#ff2d95",
    overlay_draft="#ff2e63",
    overlay_handle_edge="#090b0f",
)

GRAPHITE = Palette(
    bg="#161616",
    surface="#1e1e1e",
    surface_alt="#272727",
    border="#2c2c2c",
    border_strong="#444444",
    text="#ededed",
    text_dim="#969696",
    text_disabled="#5e5e5e",
    accent="#60a5fa",
    success="#4ade80",
    danger="#f87171",
    warning="#f59e0b",
    surface_hover="#313131",
    input_bg="#141414",
    viewer_bg="#101010",
    accent_soft="#1e2c3f",
    accent_border="#36557e",
    accent_hover="#7fb6fc",
    chip_bg="#171717",
    ok_bg="#182b1e",
    ok_border="#2b5438",
    dag_canvas="#111111",
    dag_grid="#222222",
    dag_node="#1c1c1c",
    dag_header="#151515",
    dag_node_border="#323232",
    show_dag_grid=True,
    tonal_chrome=True,
    card_bg="#232323",
    slider_track="#303030",
    slider_fill="#36557e",
    overlay_roi="#38bdf8",
    overlay_selection="#f59e0b",
    overlay_hover="#ec4899",
    overlay_draft="#f43f5e",
    overlay_handle_edge="#0a0a0a",
)

DARK = CLASSIC
"""Default / backwards-compatible alias of the Classic Slate palette."""

THEME_PRESETS: dict[str, tuple[str, str, Palette]] = {
    "obsidian": (
        "Obsidian Precision",
        "Cool slate obsidian with tonal layering & precision cyan highlights",
        OBSIDIAN,
    ),
    "graphite": (
        "Studio Graphite",
        "Color-neutral darkroom charcoal for zero color-cast fluorescence review",
        GRAPHITE,
    ),
    "classic": (
        "Classic Slate",
        "Original flat dark gray workstation theme",
        CLASSIC,
    ),
}


@dataclass(frozen=True)
class Tokens:
    scale: float = 1.0
    family: str = "Inter"
    base_size: float = 12.0
    palette: Palette = DARK
    space_unit: float = 4.0
    radius: float = 6.0
    theme_id: str = "classic"

    def px(self, value: float) -> int:
        return max(1, round(value * self.scale))

    def space(self, steps: float = 1.0) -> int:
        return max(1, round(self.space_unit * steps * self.scale))

    def size(self, key: str = "md") -> float:
        offsets = {"xs": -2.0, "sm": -1.0, "md": 0.0, "lg": 2.0, "xl": 4.0, "xxl": 7.0}
        return max(6.0, (self.base_size + offsets.get(key, 0.0)) * self.scale)

    def scaled(self, factor: float) -> "Tokens":
        return replace(self, scale=factor)


def get_theme_tokens(
    theme_id: str = "obsidian",
    scale: float | str = 1.0,
) -> Tokens:
    """Construct :class:`Tokens` for a named theme preset and UI scale."""
    tid = theme_id if theme_id in THEME_PRESETS else "obsidian"
    _, _, pal = THEME_PRESETS[tid]
    if isinstance(scale, str):
        factor = SCALE_PRESETS.get(scale, 1.0)
    else:
        factor = float(scale)
    radius = 4.0 if tid == "classic" else 6.0
    return Tokens(scale=factor, palette=pal, radius=radius, theme_id=tid)


def apply_app_palette(app: QApplication | None, tokens: Tokens) -> None:
    """Sync Qt's application QPalette with ``tokens`` so Fusion controls stay dark."""
    app = app or QApplication.instance()
    if app is None:
        return
    p = tokens.palette
    qpal = QPalette()
    qpal.setColor(QPalette.Window, QColor(p.surface))
    qpal.setColor(QPalette.WindowText, QColor(p.text))
    qpal.setColor(QPalette.Base, QColor(p.input_bg))
    qpal.setColor(QPalette.AlternateBase, QColor(p.slider_track))
    qpal.setColor(QPalette.ToolTipBase, QColor(p.surface))
    qpal.setColor(QPalette.ToolTipText, QColor(p.text))
    qpal.setColor(QPalette.Text, QColor(p.text))
    qpal.setColor(QPalette.Button, QColor(p.surface_alt))
    qpal.setColor(QPalette.ButtonText, QColor(p.text))
    qpal.setColor(QPalette.BrightText, QColor("#ffffff"))
    qpal.setColor(QPalette.Highlight, QColor(p.slider_fill))
    qpal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    qpal.setColor(QPalette.Link, QColor(p.accent))
    qpal.setColor(QPalette.Light, QColor(p.surface_alt))
    qpal.setColor(QPalette.Midlight, QColor(p.slider_track))
    qpal.setColor(QPalette.Mid, QColor(p.border))
    qpal.setColor(QPalette.Dark, QColor(p.bg))
    qpal.setColor(QPalette.Disabled, QPalette.Text, QColor(p.text_disabled))
    qpal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(p.text_disabled))
    qpal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(p.text_disabled))
    app.setPalette(qpal)


def initialize_application(app: QApplication | None = None, tokens: Tokens | None = None) -> None:
    app = app or QApplication.instance()
    if app is None or app.property("momia3Typography"):
        if tokens is not None and app is not None:
            apply_app_palette(app, tokens)
        return
    folder = Path(__file__).with_name("fonts")
    for name in ("Inter-Regular.otf", "Inter-SemiBold.otf", "Inter-Bold.otf"):
        path = folder / name
        if path.exists():
            QFontDatabase.addApplicationFont(str(path))
    families = set(QFontDatabase.families())
    family = next((f for f in ("Inter", "Segoe UI", "Helvetica Neue", "Noto Sans") if f in families), app.font().family())
    font = QFont(family)
    font.setPixelSize(12)
    app.setFont(font)
    app.setStyle("Fusion")
    apply_app_palette(app, tokens or Tokens())
    app.setProperty("momia3Typography", True)


_QSS = Template(
    """
* { font-size: ${base_size}px; font-family: "${family}"; }
QWidget#ShellRoot, QWidget#ROIManagerWindow, QWidget#PluginManagerDialog, QWidget#HyperViewPanel, QWidget#MagicWandPanel, QWidget#PipelineComposer, QWidget#ResultsPanel, QWidget#WorkflowDagPanel, QWidget#NodeParamInspector, QWidget#WorkflowDagDock, QDialog#PipelineBuilderDialog, QDialog#WorkflowJsonDialog, QDialog#WorkflowDagPopout, QDialog#OperatorBrowserDialog, QDialog#ThemeSettingsDialog { background-color: $bg; color: $text; }
QPlainTextEdit#WorkflowJsonEditor { background-color: $input_bg; color: $text; border: 1px solid $border; border-radius: ${radius}px; font-family: "Menlo", "Monaco", monospace; padding: ${input_h}px; }
QDialog { background-color: $bg; color: $text; }
QFrame#AppToolBar { background-color: $surface; border: $panel_border; border-radius: ${panel_radius}px; }
QFrame#TopBar { background-color: $surface; border: $panel_border; border-radius: ${panel_radius}px; }
QLabel#BrandMark { background-color: $accent; color: #0b1220; border-radius: ${radius}px; font-weight: bold; padding: 1px 6px; font-size: 11px; }
QLabel#BrandName { font-weight: bold; color: $text; letter-spacing: 0.3px; }
QLabel[role="chip"] { color: $dim; background-color: $chip_bg; border: $card_border; border-radius: ${radius}px; padding: ${badge_v}px ${badge_h}px; font-size: ${badge_size}px; }
QLabel[role="chip-ok"] { color: $success; background-color: $ok_bg; border: 1px solid $ok_border; border-radius: ${radius}px; padding: ${badge_v}px ${badge_h}px; font-size: ${badge_size}px; }
QFrame[role="panel"] { background-color: $surface; border: $panel_border; border-radius: ${panel_radius}px; }
QFrame[role="strip"] { background-color: $surface; border: $panel_border; border-radius: ${panel_radius}px; }
QFrame[role="viewer"] { background-color: $viewer_bg; border: $panel_border; border-radius: ${panel_radius}px; }
QFrame[role="rule"] { background-color: $border; border: none; }
QFrame#ToolDivider { background-color: $border; border: none; max-width: 1px; }
QSplitter::handle { background-color: $bg; width: ${gap}px; height: ${gap}px; }
QTabWidget::pane { background-color: transparent; border: none; border-top: 1px solid $border; }
QTabBar::tab { background: transparent; color: $dim; padding: ${tab_v}px ${tab_h}px; border: none; border-bottom: 2px solid transparent; font-weight: 500; }
QTabBar::tab:selected { color: $text; border-bottom-color: $accent; font-weight: bold; }
QTabBar::tab:hover { color: $text; }
QLabel { background: transparent; color: $text; }
QLabel[role="section"] { color: $dim; font-size: ${section_size}px; font-weight: bold; letter-spacing: 0.4px; }
QLabel[role="dim"] { color: $dim; }
QLabel[role="title"] { font-weight: bold; }
QLabel[role="value"] { color: $text; font-weight: bold; }
QLabel[role="stage"] { color: $dim; padding: ${stage_pad_v}px ${stage_pad_h}px; }
QLabel[role="stage"][state="done"] { color: $success; }
QLabel[role="stage"][state="current"] { color: $accent; background-color: ${accent_soft}; border: 1px solid ${accent_border}; border-radius: ${radius}px; }
QLabel[role="stage"][state="future"] { color: $disabled; }
QLabel[role="badge"] { color: $accent; background-color: ${accent_soft}; border: 1px solid ${accent_border}; border-radius: ${radius}px; padding: ${badge_v}px ${badge_h}px; font-size: ${badge_size}px; }
QLabel[role="ok"] { color: $success; }
QPushButton { background-color: $alt; color: $text; border: 1px solid transparent; border-radius: 6px; padding: ${btn_v}px ${btn_h}px; }
QPushButton:hover { background-color: $alt_hover; }
QPushButton:pressed { background-color: ${accent_soft}; }
QPushButton:focus { border: 1px solid $accent; }
QPushButton[variant="primary"] { background-color: $accent; color: #081018; font-weight: bold; }
QPushButton[variant="primary"]:hover { background-color: $accent_hover; }
QPushButton[variant="ghost"] { background-color: transparent; border: 1px solid transparent; }
QPushButton[variant="ghost"]:hover { background-color: $alt; }
QPushButton[variant="primary"]:disabled, QPushButton:disabled { color: $disabled; background-color: $surface; border: none; }
QPushButton[variant="ghost"]:disabled { background-color: transparent; color: $disabled; }
QPushButton#ThemeCardButton { background-color: $surface; color: $text; border: 1px solid $border; border-radius: 8px; padding: 10px 12px; text-align: left; }
QPushButton#ThemeCardButton:hover { background-color: $alt; border-color: $strong; }
QPushButton#ThemeCardButton:checked { background-color: ${accent_soft}; border: 1.5px solid $accent; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QLargeIntSpinBox { background-color: $input_bg; color: $text; border: 1px solid $input_border; border-radius: ${radius}px; padding: ${input_v}px ${input_h}px; selection-background-color: $accent; }
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLargeIntSpinBox:hover { border-color: $strong; }
QSpinBox QLineEdit, QDoubleSpinBox QLineEdit, QLargeIntSpinBox QLineEdit { background: transparent; color: $text; border: none; }
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button, QLargeIntSpinBox::up-button, QLargeIntSpinBox::down-button { border: none; background: transparent; width: 14px; }
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget, QWidget#WandFormHolder, QWidget#WandFormViewport { background: transparent; }
QComboBox { padding-right: 22px; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: top right; width: 20px; border: none; background: transparent; }
QComboBox::down-arrow { image: url("${chevron}"); width: 10px; height: 6px; }
QComboBox QAbstractItemView { background-color: $surface; color: $text; border: 1px solid $border; outline: 0; selection-background-color: $accent; selection-color: #ffffff; }
QComboBox QAbstractItemView::item { min-height: 22px; padding: 3px 8px; }
QComboBox:disabled { color: $disabled; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLargeIntSpinBox:focus { border-color: $accent; }
QCheckBox { color: $text; background: transparent; spacing: 6px; }
QCheckBox:disabled { color: $disabled; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid $strong; border-radius: 3px; background-color: $input_bg; }
QCheckBox::indicator:checked { background-color: $accent; border-color: $accent; }
QToolButton { background: transparent; color: $text; border: none; padding: 2px 6px; border-radius: 5px; }
QToolButton:hover { background-color: $alt; border-radius: 5px; }
QToolButton:checked { background-color: ${accent_soft}; border: 1px solid ${accent_border}; color: $text; }
QToolButton::menu-indicator { image: none; }
QToolButton#ROIToolButton, QToolButton#ProjectToolButton, QToolButton#PanelToolButton { background: $alt; border: none; border-radius: 6px; padding: 0; }
QToolButton#ROIToolButton:hover, QToolButton#ProjectToolButton:hover, QToolButton#PanelToolButton:hover { background: $alt_hover; }
QToolButton#ROIToolButton:pressed, QToolButton#ProjectToolButton:pressed, QToolButton#PanelToolButton:pressed { background: ${accent_soft}; }
QToolButton#ROIToolButton:checked, QToolButton#PanelToolButton:checked { background: ${accent_soft}; border: 1px solid ${accent_border}; }
QToolButton#CategoryButton { background: $alt; color: $dim; border: 1px solid transparent; border-radius: 5px; padding: 3px 6px; font-size: ${badge_size}px; }
QToolButton#CategoryButton:hover { background: $alt_hover; color: $text; }
QToolButton#CategoryButton:checked { background: ${accent_soft}; color: $text; border-color: ${accent_border}; }
QPushButton#DrawerToggleButton { background: transparent; border: none; color: $dim; font-size: ${section_size}px; font-weight: bold; text-align: left; padding: 2px 0; }
QPushButton#DrawerToggleButton:hover { color: $text; }
QPushButton#MagicWandToggle:checked, QPushButton#WorkflowToggle:checked, QPushButton#StageMapToggle:checked, QPushButton#InspectorToggle:checked { background-color: ${accent_soft}; border: 1px solid ${accent_border}; color: $text; }
QPushButton#ChainRemoveButton { background: transparent; border: none; color: $dim; padding: 0; border-radius: 4px; }
QPushButton#ChainRemoveButton:hover { background: #5a2a2a; color: #ffffff; }
QFrame#OpDrawerBox, QFrame#QuickTuneCard { background-color: $card_bg; border: $card_border; border-radius: ${panel_radius}px; }
QWidget#QuickTuneCard { background-color: $card_bg; border: none; border-radius: ${panel_radius}px; }
QListWidget#ChainDropList, QListWidget#OpPaletteList { background-color: $input_bg; border: $card_border; border-radius: ${radius}px; }
QToolButton#DimensionToolButton { background: transparent; border: none; color: $text; padding: 0; font-size: 10px; }
QToolButton#DimensionToolButton:hover { background: $alt; border-radius: 4px; }
QToolButton#DimensionToolButton:checked { background: ${accent_soft}; border-radius: 4px; }
QToolButton#DimensionToolButton:disabled { background: transparent; color: $disabled; }
QToolButton#ROIToolButton:disabled, QToolButton#ProjectToolButton:disabled, QToolButton#PanelToolButton:disabled { background: $surface; color: $disabled; }
QPushButton#ROISecondaryButton { background: transparent; border: none; color: $dim; padding: ${btn_v}px ${btn_h}px; }
QPushButton#ROISecondaryButton:hover { background: $alt; color: $text; }
QPushButton#ROISecondaryButton:disabled { background: transparent; color: $disabled; }
QPushButton#ROIPrimaryButton { background: $accent; border: none; color: #081018; font-weight: bold; padding: ${btn_v}px ${btn_h}px; }
QPushButton#ROIPrimaryButton:hover { background: $accent_hover; }
QPushButton#ROIPrimaryButton:disabled { background: $surface; color: $disabled; }
QPushButton#ROICloseButton { background: transparent; border: none; color: $text; padding: 4px 10px; }
QPushButton#ROICloseButton:hover { background: $alt; }
QToolButton[role="auto"] { color: $dim; border: none; border-radius: 5px; padding: 2px 6px; font-size: 9px; font-weight: bold; background: $alt; }
QToolButton[role="auto"]:hover { color: $text; background: $alt_hover; }
QToolButton[role="auto"][autoOn="true"] { color: $accent; background: ${accent_soft}; border: 1px solid ${accent_border}; }
QToolButton#OverlayPill { background: $alt; color: $dim; border: 1px solid transparent; border-radius: 5px; padding: 2px 7px; font-size: 10px; }
QToolButton#OverlayPill:hover { background: $alt_hover; color: $text; }
QToolButton#OverlayPill:checked { background: ${accent_soft}; color: $text; border-color: ${accent_border}; font-weight: bold; }
QToolButton#ChannelSoloBtn { background: $alt; color: $dim; border: 1px solid transparent; border-radius: 5px; padding: 1px 5px; font-size: 9px; font-weight: bold; }
QToolButton#ChannelSoloBtn:hover { background: $alt_hover; color: $text; }
QToolButton#ChannelSoloBtn:checked { background: #3b2d14; color: #f5b942; border-color: #8c651d; }
QToolButton#BlendPill { background: $input_bg; color: $dim; border: 1px solid $border; border-radius: 4px; padding: 1px 6px; font-size: 9px; }
QToolButton#BlendPill:hover { color: $text; border-color: $strong; }
QFrame#LutGridPopup { background: $surface; border: 1px solid $strong; border-radius: 8px; }
QToolButton#LutTileButton { background: $input_bg; color: $dim; border: 1px solid $border; border-radius: 5px; padding: 3px; font-size: 9px; }
QToolButton#LutTileButton:hover { background: $alt; color: $text; border-color: $strong; }
QToolButton#LutTileButton:checked { background: ${accent_soft}; color: $text; border-color: $accent; }
QSlider { min-height: 18px; max-height: 20px; background: transparent; border: none; }
QSlider::groove:horizontal { border: none; height: 4px; background: $slider_track; border-radius: 2px; margin: 0px; }
QSlider::sub-page:horizontal { border: none; height: 4px; background: $slider_fill; border-radius: 2px; }
QSlider::add-page:horizontal { border: none; height: 4px; background: $slider_track; border-radius: 2px; }
QSlider::handle:horizontal { width: 10px; height: 10px; margin: -3px 0px; border-radius: 5px; background: #d4d4d8; border: 1px solid $bg; }
QSlider::handle:horizontal:hover { background: $text; border-color: $accent; }
QSlider::groove:horizontal:disabled { border: none; height: 4px; background: $slider_track; border-radius: 2px; }
QSlider::sub-page:horizontal:disabled { border: none; height: 4px; background: $strong; border-radius: 2px; }
QSlider::add-page:horizontal:disabled { border: none; height: 4px; background: $slider_track; border-radius: 2px; }
QSlider::handle:horizontal:disabled { width: 10px; height: 10px; margin: -3px 0px; border-radius: 5px; background: #8e95a3; border: 1px solid $bg; }
QToolTip { background-color: $surface; color: $text; border: 1px solid $strong; padding: 4px 7px; border-radius: 5px; }
QMenu { background-color: $surface; color: $text; border: 1px solid $border; padding: 4px; border-radius: 6px; }
QMenu::item { padding: 5px 18px; border-radius: 4px; }
QMenu::item:selected { background-color: ${accent_soft}; color: $text; }
QScrollArea { background: transparent; border: none; }
QTreeWidget, QListWidget { background-color: $surface; color: $text; border: none; outline: none; }
QTreeWidget::item, QListWidget::item { color: $text; padding: ${item_v}px ${item_h}px; border-radius: 3px; }
QTreeWidget::item:selected, QListWidget::item:selected { background-color: ${accent_soft}; color: $text; }
QTreeWidget::item:hover, QListWidget::item:hover { background-color: $alt_hover; }
QHeaderView::section { background-color: $alt; color: $dim; border: 0; border-right: 1px solid $border; padding: ${input_v}px ${input_h}px; }
QTableView { background-color: $surface; alternate-background-color: $alt; color: $text; border: none; gridline-color: $border; }
QScrollBar:vertical, QScrollBar:horizontal { background: transparent; border: none; margin: 0; }
QScrollBar:vertical { width: ${scroll}px; }
QScrollBar:horizontal { height: ${scroll}px; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal { background: $strong; border-radius: ${scroll_radius}px; }
QScrollBar::handle:vertical { min-height: ${scroll_handle}px; }
QScrollBar::handle:horizontal { min-width: ${scroll_handle}px; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: $accent; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { background: transparent; border: none; width: 0; height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }
QAbstractScrollArea::corner { background: transparent; border: none; }
QStatusBar { background: $surface; color: $dim; border-top: 1px solid $border; }
QSplitter::handle:hover { background-color: $border; }
QDialog#CellGalleryWindow, QWidget#CellGalleryExplorer, QWidget#ScatterPlotWidget, QWidget#CellGalleryWidget { background-color: $bg; color: $text; }
QFrame#CellTileCard { background-color: $card_bg; border: 1px solid $border; border-radius: ${radius}px; }
QFrame#CellTileCard:hover { border-color: $accent; }
QFrame#CellTileCard[selected="true"] { border: 2px solid $accent; background-color: ${accent_soft}; }
"""
)


def build_stylesheet(tokens: Tokens = Tokens()) -> str:
    p = tokens.palette
    tonal = bool(getattr(p, "tonal_chrome", False))
    panel_border = "none" if tonal else f"1px solid {p.border}"
    card_border = "none" if tonal else f"1px solid {p.border}"
    input_border = "transparent" if tonal else p.border
    return _QSS.safe_substitute(
        bg=p.bg,
        surface=p.surface,
        alt=p.surface_alt,
        alt_hover=p.surface_hover,
        border=p.border,
        strong=p.border_strong,
        text=p.text,
        dim=p.text_dim,
        disabled=p.text_disabled,
        accent=p.accent,
        accent_soft=p.accent_soft,
        accent_border=p.accent_border,
        accent_hover=p.accent_hover,
        input_bg=p.input_bg,
        card_bg=p.card_bg,
        viewer_bg=p.viewer_bg,
        chip_bg=p.chip_bg,
        ok_bg=p.ok_bg,
        ok_border=p.ok_border,
        slider_track=p.slider_track,
        slider_fill=p.slider_fill,
        panel_border=panel_border,
        card_border=card_border,
        input_border=input_border,
        success=p.success,
        danger=p.danger,
        warning=p.warning,
        family=tokens.family,
        radius=tokens.px(tokens.radius),
        panel_radius=tokens.px(max(4.0, tokens.radius + 1.0)),
        base_size=round(tokens.size("md")),
        section_size=round(tokens.size("xs")),
        gap=tokens.px(5),
        tab_v=tokens.px(8),
        tab_h=tokens.px(12),
        stage_pad_v=tokens.px(4),
        stage_pad_h=tokens.px(6),
        badge_v=tokens.px(2),
        badge_h=tokens.px(5),
        badge_size=round(tokens.size("xs")),
        btn_v=tokens.px(5),
        btn_h=tokens.px(10),
        input_v=tokens.px(4),
        input_h=tokens.px(7),
        item_v=tokens.px(3),
        item_h=tokens.px(5),
        scroll=tokens.px(8),
        scroll_radius=tokens.px(4),
        scroll_handle=tokens.px(24),
        chevron=(Path(__file__).resolve().parent / "assets" / "chevron-down.svg").as_posix(),
    )
