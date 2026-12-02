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
