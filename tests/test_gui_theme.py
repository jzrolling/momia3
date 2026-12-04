from momia3.gui.theme import (
    CLASSIC,
    DARK,
    GRAPHITE,
    OBSIDIAN,
    SCALE_PRESETS,
    THEME_PRESETS,
    Tokens,
    build_stylesheet,
    get_theme_tokens,
)


def test_dark_form_controls_are_styled():
    qss = build_stylesheet(Tokens())
    assert "QLargeIntSpinBox" in qss
    assert "QScrollArea > QWidget > QWidget" in qss
    assert "QCheckBox { color:" in qss
    assert "background: transparent" in qss


def test_all_theme_presets_and_scales_compile_cleanly():
    assert DARK == CLASSIC
    assert set(THEME_PRESETS) >= {"obsidian", "graphite", "classic"}
    assert OBSIDIAN.show_dag_grid is True
    assert GRAPHITE.show_dag_grid is True

    for tid in THEME_PRESETS:
        for sid in SCALE_PRESETS:
            tok = get_theme_tokens(tid, sid)
            qss = build_stylesheet(tok)
            assert "$" not in qss
            assert tok.palette.bg in qss
            assert tok.palette.accent in qss
            assert ":disabled::" not in qss


def test_slider_background_and_palette_consistency():
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QColor
    from qtpy.QtWidgets import QApplication, QFrame, QSlider, QVBoxLayout

    from momia3.gui.hyperview import ClickJumpSlider
    from momia3.gui.theme import apply_app_palette, initialize_application

    app = QApplication.instance() or QApplication([])
    tok = get_theme_tokens("obsidian")
    initialize_application(app, tok)
    apply_app_palette(app, tok)

    frame = QFrame()
    frame.setObjectName("QuickTuneCard")
    frame.setStyleSheet(build_stylesheet(tok))
    lay = QVBoxLayout(frame)
    qslider = QSlider(Qt.Horizontal)
    qslider.setRange(0, 100)
    qslider.setValue(40)
    cslider = ClickJumpSlider(Qt.Horizontal)
    cslider.setRange(0, 100)
    cslider.setValue(40)
    lay.addWidget(qslider)
    lay.addWidget(cslider)
    frame.resize(240, 80)
    frame.show()

    img = frame.grab().toImage()
    expected_card = QColor(tok.palette.card_bg)
    p = qslider.pos()
    around = img.pixelColor(p.x() + 10, p.y() + 1)
    assert (around.red(), around.green(), around.blue()) == (
        expected_card.red(),
        expected_card.green(),
        expected_card.blue(),
    )
    frame.close()
