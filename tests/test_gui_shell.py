import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtWidgets import QApplication, QSplitter, QTabWidget

from momia3.gui.shell import MainShell
from momia3.gui.theme import Tokens, build_stylesheet


_APP = None


def _app():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


def test_shell_has_minimalist_three_columns():
    _app()
    shell = MainShell()
    assert shell.objectName() == "ShellRoot"
    assert shell.findChild(QSplitter, "MainSplitter").count() == 3
    assert shell.findChild(object, "DatasetPanel") is not None
    assert shell.findChild(object, "ViewerPanel") is not None
    assert shell.findChild(object, "InspectorPanel") is not None
    assert shell.findChild(object, "TopBar") is None
    assert shell.findChild(object, "WorkflowStrip") is None
    tabs = shell.findChild(QTabWidget, "InspectorTabs")
    assert tabs is not None and tabs.count() >= 2
    assert tabs.tabText(0) == "Analyze"
    assert tabs.tabText(1) == "Results"
    shell.close()


def test_stylesheet_has_no_unsubstituted_tokens():
    qss = build_stylesheet(Tokens())
    assert "$" not in qss


def test_app_toolbar_theme_switching_and_inspector_toggle():
    _app()
    shell = MainShell()
    try:
        assert shell.findChild(object, "AppToolBar") is not None
        assert shell.findChild(object, "ThemeSettingsButton") is not None
        assert shell.findChild(object, "InspectorToggle") is not None

        # Collapsing and restoring InspectorPanel updates visibility & toolbar state
        inspector = shell.findChild(object, "InspectorPanel")
        assert inspector is not None
        shell.set_inspector_visible(False)
        assert not inspector.isVisible()
        assert not shell._app_toolbar.inspector_btn.isChecked()
        shell.set_inspector_visible(True)
        assert not shell._app_toolbar.inspector_btn.isChecked() is False
        assert shell._app_toolbar.inspector_btn.isChecked()

        # Live switching between all 3 themes propagates cleanly
        for tid in ("graphite", "classic", "obsidian"):
            tok = shell.apply_theme(tid, "large")
            assert shell._theme_id == tid
            assert tok.palette.bg in shell.styleSheet()

        # ThemeSettingsDialog emits live updates
        shell.open_theme_settings()
        dlg = shell._theme_dialog
        assert dlg is not None
        dlg._cards["graphite"].click()
        assert shell._theme_id == "graphite"
        dlg.close()
    finally:
        shell.close()
