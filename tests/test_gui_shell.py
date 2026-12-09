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


def test_cli_gui_command_and_launch_shell(tmp_path):
    """Verify issue #5: momia3 gui CLI entrypoint opens unified MainShell cleanly."""
    from typer.testing import CliRunner

    from momia3.gui.shell import MainShell, launch_shell
    from momia3.pipeline.cli import app

    runner = CliRunner()
    res = runner.invoke(app, ["gui", "--help"])
    assert res.exit_code == 0
    assert "MainShell" in res.output

    shell = launch_shell(tmp_path, exec_app=False)
    try:
        assert isinstance(shell, MainShell)
        assert shell.isVisible()

        # Cell Edit toolbar toggle & right-click context menu state
        assert hasattr(shell._app_toolbar, "cell_edit_btn")
        shell.set_cell_edit_mode(True)
        assert shell._app_toolbar.cell_edit_btn.isChecked() is True
        shell._selected_cell_ids = [1]
        menu = shell.show_cell_context_menu()
        texts = [a.text() for a in menu.actions() if a.text()]
        assert any("Split Cell" in t for t in texts)
        assert any("Merge Selected" in t for t in texts)
        assert any("Delete Selected" in t for t in texts)
        shell.start_cell_split_mode()
        assert shell._split_draw_mode is True
        shell.clear_cell_selection()
        assert shell._selected_cell_ids == [] and shell._split_draw_mode is False
    finally:
        shell.close()

