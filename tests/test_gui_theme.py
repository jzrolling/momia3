from momia3.gui.theme import Tokens, build_stylesheet


def test_dark_form_controls_are_styled():
    qss = build_stylesheet(Tokens())
    assert "QLargeIntSpinBox" in qss
    assert "QScrollArea > QWidget > QWidget" in qss
    assert "QCheckBox { color:" in qss
    assert "background: transparent" in qss
