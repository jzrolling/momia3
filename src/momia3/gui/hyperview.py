"""HyperView: native multi-dimensional image interaction for momia3.

napari supplies the canvas.  HyperView owns the display semantics around it:
a compact channel list in the dataset panel, a pop-out full channel sheet, and
a T/Z bar below the canvas.  The napari layer-list and dims bars are hidden;
they are not a second source of UI truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from qtpy.QtWidgets import (
    QButtonGroup,
    QColorDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..io import ChannelData, LoadedImage
from .icons import line_icon
from .theme import Tokens, build_stylesheet, initialize_application

__all__ = [
    "HyperViewChannelPanel",
    "HyperViewDimensionBar",
    "HyperViewWidget",
    "LUT_COLORS",
    "LUT_GROUPS",
    "OVERLAY_MODES",
    "apply_overlay_scheme",
    "apply_palette_preset",
    "demo_volume",
]

CHANNELS = (
    ("Phase", "gray"),
    ("Fluorescence", "green"),
)

LUT_COLORS = {
    "gray": "#e8e8e8",
    "gray_r": "#b8c0cc",
    "blue": "#4c8dff",
    "green": "#65d68b",
    "magenta": "#f078d0",
    "yellow": "#f2c45e",
    "cyan": "#63e0e0",
    "red": "#ff6d6d",
    "fire": "#ff9e3d",
    "inferno": "#f98c3c",
    "viridis": "#5ec962",
    "magma": "#e86fa5",
    "plasma": "#df68a8",
    "ice": "#7de3f4",
    "turbo": "#30c7b4",
    "HiLo": "#60a5fa",
    "I Forest": "#4caf6a",
    "I Blue": "#4c8dff",
    "I Purple": "#b388ff",
    "I Orange": "#f59e42",
    "I Bordeaux": "#e0566b",
}

LUT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Channels", ("gray", "green", "cyan", "magenta", "yellow", "red", "blue", "gray_r")),
    ("Scientific", ("fire", "inferno", "viridis", "magma", "plasma", "ice", "turbo", "HiLo")),
    ("Inverted Print", ("gray_r", "I Forest", "I Blue", "I Purple", "I Orange", "I Bordeaux")),
)

_FALLBACK_RAMP_STOPS: dict[str, tuple[str, ...]] = {
    "gray": ("#09090b", "#808088", "#f4f4f5"),
    "gray_r": ("#f4f4f5", "#808088", "#0b0b0e"),
    "green": ("#061209", "#1d7a42", "#65f298"),
    "cyan": ("#061316", "#16808c", "#63f3f3"),
    "magenta": ("#150613", "#8a2b7c", "#f57de0"),
    "yellow": ("#141004", "#9a7416", "#fbe06b"),
    "red": ("#160606", "#9a2323", "#ff7070"),
    "blue": ("#050a18", "#214da8", "#5da2ff"),
    "fire": ("#09040c", "#8e1b52", "#ee7b1c", "#fcf9b6"),
    "inferno": ("#04030d", "#6c186e", "#dd513a", "#fcffa4"),
    "viridis": ("#440154", "#31688e", "#35b779", "#fde725"),
    "magma": ("#04030f", "#721f81", "#f1605d", "#fcfdbf"),
    "plasma": ("#0d0887", "#9c179e", "#ed7953", "#f0f921"),
    "ice": ("#050a16", "#16508a", "#52b6d9", "#eafafc"),
    "turbo": ("#30123b", "#28bbec", "#a2fc3c", "#fb7e21", "#7a0403"),
    "HiLo": ("#2563eb", "#141418", "#9ca3af", "#ef4444"),
    "I Forest": ("#f8fafc", "#6ec287", "#0f5132"),
    "I Blue": ("#f8fafc", "#6aa8ff", "#133b8a"),
    "I Purple": ("#f8fafc", "#b68cff", "#4c1d95"),
    "I Orange": ("#f8fafc", "#f5a554", "#9a3412"),
    "I Bordeaux": ("#f8fafc", "#d6657c", "#6b1228"),
}

OVERLAY_MODES: tuple[tuple[str, str, str], ...] = (
    ("composite", "Comp", "Smart merge: brightfield base + additive fluorescence"),
    ("additive", "Add", "Pure additive RGB/CMY fluorescence merge"),
    ("blend", "Mix", "Translucent alpha blending across channels"),
    ("print", "Print", "Inverted light-background overlay (minimum blend)"),
)

_BRIGHTFIELD_TOKENS = ("phase", "bf", "bright", "trans", "dic", "pc")
_FWD_TO_INV_LUT = {
    "gray": "gray_r",
    "green": "I Forest",
    "blue": "I Blue",
    "cyan": "I Blue",
    "magenta": "I Purple",
    "yellow": "I Orange",
    "red": "I Bordeaux",
}
_INV_TO_FWD_LUT = {v: k for k, v in _FWD_TO_INV_LUT.items()}
_PALETTE_PRESETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "default": ("Microscopy Default (Gray / Green / Magenta / Cyan)", ("gray", "green", "magenta", "cyan", "yellow")),
    "okabe": ("Colorblind Safe (Gray / Cyan / Yellow / Magenta)", ("gray", "cyan", "yellow", "magenta", "blue")),
    "rgb": ("RGB Classic (Gray / Green / Red / Blue)", ("gray", "green", "red", "blue", "cyan")),
    "fire_ice": ("Dual Heat (Gray / Fire / Ice / Viridis)", ("gray", "fire", "ice", "viridis", "magenta")),
    "print": ("Inverted Print (White BG)", ("gray_r", "I Forest", "I Purple", "I Blue", "I Orange")),
}


def _segment_distance(
    yy: np.ndarray,
    xx: np.ndarray,
    y1: float,
    x1: float,
    y2: float,
    x2: float,
) -> np.ndarray:
    """Euclidean distance from each grid pixel to the line segment (y1,x1)-(y2,x2)."""
    vy = y2 - y1
    vx = x2 - x1
    len_sq = vy * vy + vx * vx
    if len_sq < 1e-6:
        return np.hypot(yy - y1, xx - x1)
    t = np.clip(((yy - y1) * vy + (xx - x1) * vx) / len_sq, 0.0, 1.0)
    proj_y = y1 + t * vy
    proj_x = x1 + t * vx
    return np.hypot(yy - proj_y, xx - proj_x)


def demo_volume() -> np.ndarray:
    """Generate a synthetic dividing rod-bacteria timelapse (Phase + Fluorescence)."""
    t, c, z = 8, len(CHANNELS), 1
    h, w = 320, 400
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((t, c, z, h, w), dtype=np.uint16)

    # Seed a small microcolony near the center with varied orientations and touching pairs.
    seeds = [
        (148.0, 185.0, 0.32, 24.0, 5.0),
        (165.0, 198.0, 0.41, 21.0, 4.8),
        (134.0, 224.0, -0.48, 26.0, 5.2),
        (178.0, 152.0, 1.15, 22.0, 4.9),
        (196.0, 212.0, -0.18, 28.0, 5.1),
        (122.0, 158.0, 0.85, 19.0, 4.7),
        (158.0, 248.0, 1.42, 23.0, 5.0),
        (206.0, 174.0, -0.82, 20.0, 4.8),
        (112.0, 202.0, 0.12, 22.0, 4.9),
        (184.0, 244.0, 0.65, 21.0, 5.0),
    ]

    for ti in range(t):
        phase = np.full((h, w), 47500.0, dtype=np.float32)
        fluor = np.full((h, w), 1600.0, dtype=np.float32)
        growth = 1.0 + 0.08 * ti

        for idx, (cy, cx, angle, base_len, radius) in enumerate(seeds):
            # Divide longer cells after frame 3 into V-snapped daughters.
            length = base_len * growth
            if length > 30.0:
                uy, ux = np.sin(angle), np.cos(angle)
                sub_len = length * 0.45
                parts = [
                    (cy - uy * (sub_len * 0.55), cx - ux * (sub_len * 0.55), angle - 0.16, sub_len),
                    (cy + uy * (sub_len * 0.55), cx + ux * (sub_len * 0.55), angle + 0.16, sub_len),
                ]
            else:
                parts = [(cy, cx, angle, length)]

            for py, px, ang, seg_len in parts:
                half = max(seg_len * 0.5 - radius, 1.0)
                uy, ux = np.sin(ang), np.cos(ang)
                y1, x1 = py - uy * half, px - ux * half
                y2, x2 = py + uy * half, px + ux * half

                pad = int(half + radius + 10)
                r0, r1 = max(0, int(py - pad)), min(h, int(py + pad + 1))
                c0, c1 = max(0, int(px - pad)), min(w, int(px + pad + 1))
                dist = _segment_distance(yy[r0:r1, c0:c1], xx[r0:r1, c0:c1], y1, x1, y2, x2)
                signed = dist - radius

                # Smooth phase interior + subtle bright phase halo outside cell wall.
                interior = 1.0 / (1.0 + np.exp(signed * 2.1))
                halo = np.exp(-((signed - 1.6) ** 2) / 1.8)
                phase[r0:r1, c0:c1] = np.minimum(
                    phase[r0:r1, c0:c1],
                    47500.0 - interior * (26500.0 + 900.0 * (idx % 3)),
                )
                phase[r0:r1, c0:c1] += halo * 3800.0 * (1.0 - interior)

                # Fluorescence interior + bright polar foci for puncta testing.
                fl_cell = interior * (30000.0 + 1800.0 * (idx % 3))
                spot_y, spot_x = py + uy * (half * 0.55), px + ux * (half * 0.55)
                spot = np.exp(-(((yy[r0:r1, c0:c1] - spot_y) ** 2 + (xx[r0:r1, c0:c1] - spot_x) ** 2) / 4.2))
                fluor[r0:r1, c0:c1] = np.maximum(fluor[r0:r1, c0:c1], 1600.0 + fl_cell + spot * 17000.0)

        phase += rng.normal(0.0, 950.0, (h, w)).astype(np.float32)
        fluor += rng.normal(0.0, 420.0, (h, w)).astype(np.float32)
        out[ti, 0, 0] = np.clip(phase, 0, 65535).astype(np.uint16)
        out[ti, 1, 0] = np.clip(fluor, 0, 65535).astype(np.uint16)
    return out


def _layer_lut_name(layer: Any) -> str:
    try:
        cmap = getattr(layer, "colormap", None)
        name = getattr(cmap, "name", None) or str(cmap or "gray")
        return str(name)
    except Exception:
        return "gray"


def _lut_stops(name: str, layer: Any = None) -> list[QColor]:
    if name in _FALLBACK_RAMP_STOPS:
        return [QColor(hx) for hx in _FALLBACK_RAMP_STOPS[name]]
    if name.startswith("#"):
        return [QColor("#0a0a0d"), QColor(name)]
    if layer is not None:
        try:
            colors = np.asarray(getattr(getattr(layer, "colormap", None), "colors", None))
            if colors.ndim == 2 and colors.shape[0] >= 2 and colors.shape[1] >= 3:
                idxs = np.linspace(0, colors.shape[0] - 1, 5).astype(int)
                return [
                    QColor(
                        int(np.clip(colors[i, 0] * 255.0, 0, 255)),
                        int(np.clip(colors[i, 1] * 255.0, 0, 255)),
                        int(np.clip(colors[i, 2] * 255.0, 0, 255)),
                    )
                    for i in idxs
                ]
        except Exception:
            pass
    return [QColor("#0b0b0e"), QColor(LUT_COLORS.get(name, "#e8e8e8"))]


def _lut_accent_hex(name: str, layer: Any = None) -> str:
    if name in LUT_COLORS:
        return LUT_COLORS[name]
    if name.startswith("#"):
        return name
    stops = _lut_stops(name, layer=layer)
    if stops:
        return stops[-1].name()
    return "#63e0e0"


def _lut_ramp_pixmap(name: str, width: int = 44, height: int = 12, layer: Any = None) -> QPixmap:
    pix = QPixmap(width, height)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing, True)
    grad = QLinearGradient(1.0, 0.0, float(width - 1), 0.0)
    stops = _lut_stops(name, layer=layer)
    if len(stops) == 1:
        grad.setColorAt(0.0, stops[0])
        grad.setColorAt(1.0, stops[0])
    else:
        for idx, col in enumerate(stops):
            grad.setColorAt(idx / float(len(stops) - 1), col)
    painter.setBrush(grad)
    painter.setPen(QPen(QColor("#4f5666"), 1.0))
    painter.drawRoundedRect(QRectF(0.5, 0.5, width - 1.0, height - 1.0), 3.0, 3.0)
    painter.end()
    return pix


def _lut_pixmap(name: str, size: int = 18) -> QPixmap:
    return _lut_ramp_pixmap(name, width=size, height=size)


def _apply_layer_lut(layer: Any, lut_spec: str) -> None:
    if lut_spec.startswith("#"):
        try:
            from napari.utils import Colormap

            layer.colormap = Colormap(["#000000", lut_spec], name=lut_spec)
            return
        except Exception:
            pass
    try:
        layer.colormap = lut_spec
    except Exception:
        pass


def _is_brightfield_layer(layer: Any, all_layers: list[Any] | None = None) -> bool:
    name = str(getattr(layer, "name", "")).lower()
    if any(tok in name for tok in _BRIGHTFIELD_TOKENS):
        return True
    if all_layers and len(all_layers) > 1:
        lut = _layer_lut_name(layer)
        if lut in ("gray", "gray_r"):
            other_luts = [_layer_lut_name(it) for it in all_layers if it is not layer]
            if any(ol not in ("gray", "gray_r") for ol in other_luts):
                return True
    return False


def _layer_frame_sample(layer: Any, viewer: Any = None) -> np.ndarray:
    data = getattr(layer, "data", None)
    if data is None:
        return np.empty((0,), dtype=np.float32)
    arr = np.asarray(data)
    if arr.ndim <= 2:
        return arr
    step = getattr(getattr(viewer, "dims", None), "current_step", ())
    axes = str(getattr(layer, "metadata", {}).get("hyperview_axes", ""))
    if axes and len(axes) == arr.ndim:
        sels: list[Any] = []
        for idx, ax in enumerate(axes):
            if ax in ("T", "Z") and idx < len(step):
                sels.append(min(arr.shape[idx] - 1, max(0, int(step[idx]))))
            elif ax in ("T", "Z"):
                sels.append(0)
            else:
                sels.append(slice(None))
        return np.asarray(arr[tuple(sels)])
    while arr.ndim > 2:
        arr = arr[0]
    return arr


def _auto_limits_for_frame(frame: np.ndarray, *, additive_floor: bool = False) -> tuple[float, float]:
    if frame.size == 0:
        return (0.0, 1.0)
    finite = frame[np.isfinite(frame)] if np.issubdtype(frame.dtype, np.floating) else frame.ravel()
    if finite.size == 0:
        return (0.0, 1.0)
    if additive_floor:
        lo_p = float(np.percentile(finite, 5.0))
        med = float(np.median(finite))
        hi = float(np.percentile(finite, 99.7))
        # Pull black floor near dark background median when signal is sparse over brightfield
        lo = med if hi > med and (hi - med) > 0.25 * max(1.0, hi - lo_p) else lo_p
    else:
        lo = float(np.percentile(finite, 0.5))
        hi = float(np.percentile(finite, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)


def apply_overlay_scheme(layers: list[Any], mode: str, viewer: Any = None) -> str:
    """Configure channel visibility, blending, order, and LUT polarity for clean overlays."""
    norm = (mode or "composite").strip().lower()
    if norm not in ("composite", "additive", "blend", "print"):
        norm = "composite"
    if not layers:
        return norm

    bright = [layer for layer in layers if _is_brightfield_layer(layer, layers)]
    fluor = [layer for layer in layers if layer not in bright]

    for layer in layers:
        try:
            layer.visible = True
            if isinstance(getattr(layer, "metadata", None), dict):
                layer.metadata["hyperview_overlay_mode"] = norm
        except Exception:
            pass

    if norm == "print":
        for idx, layer in enumerate(layers):
            cur = _layer_lut_name(layer)
            if cur in _FWD_TO_INV_LUT:
                _apply_layer_lut(layer, _FWD_TO_INV_LUT[cur])
            elif cur not in _INV_TO_FWD_LUT and cur != "gray_r":
                fallback_inv = ("gray_r", "I Forest", "I Purple", "I Blue", "I Orange", "I Bordeaux")
                _apply_layer_lut(layer, fallback_inv[idx % len(fallback_inv)])
            try:
                layer.blending = "minimum"
                layer.opacity = 1.0
            except Exception:
                pass
    else:
        for layer in layers:
            cur = _layer_lut_name(layer)
            if cur in _INV_TO_FWD_LUT:
                _apply_layer_lut(layer, _INV_TO_FWD_LUT[cur])

        if norm == "additive":
            for layer in layers:
                try:
                    layer.blending = "additive"
                    layer.opacity = 1.0
                except Exception:
                    pass
        elif norm == "blend":
            for idx, layer in enumerate(layers):
                try:
                    layer.blending = "translucent_no_depth"
                    layer.opacity = 1.0 if idx == 0 else 0.65
                except Exception:
                    pass
        else:  # composite
            has_mixed = bool(bright and fluor)
            for layer in bright:
                try:
                    layer.blending = "translucent_no_depth"
                    layer.opacity = 0.92 if has_mixed else 1.0
                except Exception:
                    pass
            for layer in fluor:
                try:
                    layer.blending = "additive"
                    layer.opacity = 1.0
                except Exception:
                    pass
            if has_mixed and viewer is not None and hasattr(viewer, "layers"):
                # Keep brightfield at bottom of image stack and additive fluorescence above it,
                # leaving ROI / workflow overlay layers untouched on top.
                try:
                    vlayers = viewer.layers
                    desired = bright + fluor
                    indices = [vlayers.index(it) for it in desired if it in vlayers]
                    if indices:
                        target_top = max(indices)
                        for offset, item in enumerate(desired):
                            if item in vlayers:
                                cur_idx = vlayers.index(item)
                                dst_idx = min(len(vlayers) - 1, min(indices) + offset)
                                if cur_idx != dst_idx and dst_idx <= target_top:
                                    vlayers.move(cur_idx, dst_idx + (1 if cur_idx < dst_idx else 0))
                except Exception:
                    pass
    return norm


def apply_palette_preset(layers: list[Any], preset_id: str, viewer: Any = None) -> str:
    """Assign a cohesive pseudocolor palette across loaded image channels."""
    if not layers:
        return "composite"
    _, luts = _PALETTE_PRESETS.get(preset_id, _PALETTE_PRESETS["default"])
    bright = [layer for layer in layers if _is_brightfield_layer(layer, layers)]
    fluor = [layer for layer in layers if layer not in bright]

    if bright and fluor and luts[0] in ("gray", "gray_r"):
        _apply_layer_lut(bright[0], luts[0])
        for b_extra in bright[1:]:
            _apply_layer_lut(b_extra, luts[0])
        fluor_luts = luts[1:] or luts
        for idx, layer in enumerate(fluor):
            _apply_layer_lut(layer, fluor_luts[idx % len(fluor_luts)])
    else:
        for idx, layer in enumerate(layers):
            _apply_layer_lut(layer, luts[idx % len(luts)])
    return apply_overlay_scheme(layers, "print" if preset_id == "print" else "composite", viewer=viewer)


class ClickJumpSlider(QSlider):
    """Horizontal slider whose groove click jumps to the nearest value."""

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        qpal = self.palette()
        y = self.rect().center().y()
        left, right = 6, self.width() - 6
        span = max(1, right - left)
        painter.setPen(Qt.NoPen)
        track_col = qpal.color(qpal.ColorRole.AlternateBase)
        painter.setBrush(track_col)
        painter.drawRoundedRect(left, y - 2, span, 4, 2, 2)
        minimum, maximum = self.minimum(), self.maximum()
        value = self.value()
        ratio = 0.0 if maximum <= minimum else (value - minimum) / (maximum - minimum)
        handle_x = left + int(span * max(0.0, min(1.0, ratio)))
        fill = qpal.color(qpal.ColorRole.Highlight) if self.isEnabled() else qpal.color(qpal.ColorRole.Mid)
        painter.setBrush(fill)
        painter.drawRoundedRect(left, y - 2, max(0, handle_x - left), 4, 2, 2)
        painter.setBrush(QColor("#d4d4d8") if self.isEnabled() else QColor("#8e95a3"))
        painter.setPen(QPen(qpal.color(qpal.ColorRole.Dark), 1))
        painter.drawEllipse(handle_x - 5, y - 5, 10, 10)
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            option = QStyleOptionSlider()
            self.initStyleOption(option)
            groove = self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderGroove, self)
            handle = self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, self)
            pos = event.position().toPoint()
            if not handle.contains(pos) and groove.contains(pos):
                span = max(1, groove.width() - handle.width())
                offset = pos.x() - groove.x() - handle.width() // 2
                self.setValue(QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), offset, span))
                event.accept()
                return
        super().mousePressEvent(event)


class AutoContrastButton(QToolButton):
    single_clicked = Signal()
    double_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setText("AUTO")
        self.setToolTip("Click: auto contrast this frame\nDouble-click: keep auto on T/Z changes")
        self.setProperty("role", "auto")
        self._suppress_release = False

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and not self._suppress_release:
            self.single_clicked.emit()
        self._suppress_release = False
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self._suppress_release = True
        self.double_clicked.emit()
        event.accept()


def _eye_icon(color: str = "#9e9e9e", visible: bool = True) -> QIcon:
    pix = QPixmap(18, 18)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color), 1.4)
    painter.setPen(pen)
    if visible:
        painter.drawEllipse(2, 5, 14, 8)
        painter.setBrush(QColor(color))
        painter.drawEllipse(7, 7, 4, 4)
    else:
        painter.drawLine(3, 14, 15, 4)
        painter.drawEllipse(2, 5, 14, 8)
    painter.end()
    return QIcon(pix)


class _ContrastRangeSlider(QWidget):
    """Dual-handle contrast window slider filled with the active channel's LUT ramp."""

    range_changed = Signal(float, float)
    auto_requested = Signal()

    def __init__(
        self,
        bounds: tuple[float, float],
        values: tuple[float, float],
        lut_name: str = "gray",
        histogram: np.ndarray | None = None,
        compact: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bmin, self._bmax = float(bounds[0]), max(float(bounds[0]) + 1e-6, float(bounds[1]))
        self._low = float(values[0])
        self._high = max(self._low + 1e-6, float(values[1]))
        self._lut_name = lut_name
        self._stops = _lut_stops(lut_name)
        self._hist = histogram
        self._compact = compact
        self._drag_mode: str | None = None  # "low", "high", "pan"
        self._drag_start_x = 0.0
        self._drag_start_vals = (self._low, self._high)
        self._hover_handle: str | None = None
        self.setMouseTracking(True)
        self.setMinimumWidth(72)
        self.setFixedHeight(20 if compact else 28)
        self._update_tooltip()

    def set_lut(self, lut_name: str, layer: Any = None) -> None:
        self._lut_name = lut_name
        self._stops = _lut_stops(lut_name, layer=layer)
        self.update()

    def set_range(self, low: float, high: float, bounds: tuple[float, float] | None = None) -> None:
        if bounds is not None:
            b0, b1 = float(bounds[0]), float(bounds[1])
            self._bmin = min(b0, float(low))
            self._bmax = max(b1, float(high), self._bmin + 1e-6)
        else:
            self._bmin = min(self._bmin, float(low))
            self._bmax = max(self._bmax, float(high), self._bmin + 1e-6)
        self._low = float(low)
        self._high = max(self._low + 1e-6, float(high))
        self._update_tooltip()
        self.update()

    def _update_tooltip(self) -> None:
        fmt = "{:.2f}" if (self._bmax - self._bmin) <= 10.0 else "{:.0f}"
        self.setToolTip(
            f"Contrast window: {fmt.format(self._low)} – {fmt.format(self._high)}\n"
            "Drag handles for min/max · Drag bar to shift · Double-click for Auto"
        )

    def _track_rect(self) -> QRectF:
        pad = 7.0
        h = 6.0 if self._compact else 12.0
        cy = self.height() / 2.0
        return QRectF(pad, cy - h / 2.0, max(12.0, self.width() - 2.0 * pad), h)

    def _val_to_x(self, val: float) -> float:
        r = self._track_rect()
        ratio = (val - self._bmin) / max(1e-9, self._bmax - self._bmin)
        return r.left() + max(0.0, min(1.0, ratio)) * r.width()

    def _x_to_val(self, x: float) -> float:
        r = self._track_rect()
        ratio = max(0.0, min(1.0, (x - r.left()) / max(1.0, r.width())))
        return self._bmin + ratio * (self._bmax - self._bmin)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        tr = self._track_rect()

        # Background groove
        painter.setBrush(QColor("#14171d"))
        painter.setPen(QPen(QColor("#2c323f"), 1.0))
        painter.drawRoundedRect(tr, 3.0, 3.0)

        # Optional normalized histogram sparkline in full mode
        if not self._compact and self._hist is not None and len(self._hist) > 1:
            n = len(self._hist)
            bar_w = tr.width() / float(n)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(148, 163, 184, 55))
            for i, h_norm in enumerate(self._hist):
                bh = max(1.0, float(h_norm) * (tr.height() - 2.0))
                bx = tr.left() + i * bar_w
                painter.drawRect(QRectF(bx, tr.bottom() - bh, max(1.0, bar_w - 0.5), bh))

        x_lo = self._val_to_x(self._low)
        x_hi = self._val_to_x(self._high)
        if x_hi - x_lo < 2.0:
            x_hi = min(tr.right(), x_lo + 2.0)

        # Active LUT gradient span between [low, high]
        span_rect = QRectF(x_lo, tr.top(), max(2.0, x_hi - x_lo), tr.height())
        grad = QLinearGradient(span_rect.left(), 0.0, span_rect.right(), 0.0)
        if len(self._stops) <= 1:
            c = self._stops[0] if self._stops else QColor("#63e0e0")
            grad.setColorAt(0.0, c)
            grad.setColorAt(1.0, c)
        else:
            for idx, col in enumerate(self._stops):
                grad.setColorAt(idx / float(len(self._stops) - 1), col)
        painter.setBrush(grad)
        painter.setPen(QPen(QColor(255, 255, 255, 70), 0.8))
        painter.drawRoundedRect(span_rect, 2.5, 2.5)

        # Circular thumbs
        cy = tr.center().y()
        for tag, hx in (("low", x_lo), ("high", x_hi)):
            r = 5.0 if self._hover_handle == tag or self._drag_mode == tag else 4.2
            painter.setBrush(QColor("#f1f5f9") if tag == "high" else QColor("#cbd5e1"))
            painter.setPen(QPen(QColor("#0f172a"), 1.3))
            painter.drawEllipse(QPointF(hx, cy), r, r)
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        x = float(event.position().x())
        x_lo = self._val_to_x(self._low)
        x_hi = self._val_to_x(self._high)
        d_lo = abs(x - x_lo)
        d_hi = abs(x - x_hi)
        if min(d_lo, d_hi) <= 10.0:
            self._drag_mode = "low" if d_lo <= d_hi else "high"
        elif x_lo < x < x_hi:
            self._drag_mode = "pan"
        else:
            self._drag_mode = "low" if x < x_lo else "high"
            self._apply_handle_x(x)
        self._drag_start_x = x
        self._drag_start_vals = (self._low, self._high)
        self.update()
        event.accept()

    def _apply_handle_x(self, x: float) -> None:
        span = max(1e-6, (self._bmax - self._bmin) * 0.005)
        val = self._x_to_val(x)
        if self._drag_mode == "low":
            self._low = max(self._bmin, min(self._high - span, val))
        elif self._drag_mode == "high":
            self._high = min(self._bmax, max(self._low + span, val))
        self._update_tooltip()
        self.range_changed.emit(self._low, self._high)

    def mouseMoveEvent(self, event) -> None:
        x = float(event.position().x())
        if self._drag_mode is not None:
            if self._drag_mode == "pan":
                r = self._track_rect()
                dv = ((x - self._drag_start_x) / max(1.0, r.width())) * (self._bmax - self._bmin)
                lo0, hi0 = self._drag_start_vals
                width = hi0 - lo0
                lo = max(self._bmin, min(self._bmax - width, lo0 + dv))
                hi = lo + width
                self._low, self._high = lo, hi
                self._update_tooltip()
                self.range_changed.emit(self._low, self._high)
            else:
                self._apply_handle_x(x)
            self.update()
            event.accept()
            return

        x_lo = self._val_to_x(self._low)
        x_hi = self._val_to_x(self._high)
        if abs(x - x_lo) <= 8.0:
            self._hover_handle = "low"
            self.setCursor(Qt.SizeHorCursor)
        elif abs(x - x_hi) <= 8.0:
            self._hover_handle = "high"
            self.setCursor(Qt.SizeHorCursor)
        elif x_lo < x < x_hi:
            self._hover_handle = "pan"
            self.setCursor(Qt.OpenHandCursor)
        else:
            self._hover_handle = None
            self.setCursor(Qt.ArrowCursor)
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_mode is not None:
            self._drag_mode = None
            self.setCursor(Qt.ArrowCursor)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.auto_requested.emit()
        event.accept()


class _LutGridPopup(QFrame):
    """Compact grouped visual LUT / pseudocolor grid popover with custom color support."""

    lut_selected = Signal(str)

    def __init__(self, current_lut: str, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
        self.setObjectName("LutGridPopup")
        self.setStyleSheet(build_stylesheet(Tokens()))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        for group_name, names in LUT_GROUPS:
            hdr = QLabel(group_name.upper())
            hdr.setStyleSheet("color: #6b7280; font-size: 9px; font-weight: bold;")
            layout.addWidget(hdr)

            grid = QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setSpacing(4)
            for idx, lut_name in enumerate(names):
                btn = QToolButton()
                btn.setObjectName("LutTileButton")
                btn.setCheckable(True)
                btn.setChecked(lut_name == current_lut)
                btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                btn.setIcon(QIcon(_lut_ramp_pixmap(lut_name, width=52, height=10)))
                btn.setIconSize(QSize(52, 10))
                btn.setText(lut_name)
                btn.setFixedSize(64, 34)
                btn.clicked.connect(lambda _c=False, n=lut_name: self._choose(n))
                grid.addWidget(btn, idx // 4, idx % 4)
            layout.addLayout(grid)

        custom_btn = QPushButton("Custom tint color…")
        custom_btn.setProperty("variant", "ghost")
        custom_btn.clicked.connect(self._pick_custom_color)
        layout.addWidget(custom_btn)

    def _choose(self, lut_name: str) -> None:
        self.lut_selected.emit(lut_name)
        self.close()

    def _pick_custom_color(self) -> None:
        color = QColorDialog.getColor(QColor("#63e0e0"), self, "Pick Channel Pseudocolor")
        if color.isValid():
            self.lut_selected.emit(color.name())
        self.close()


_BLENDING_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("additive", "Add", "Additive blending (best for fluorescence overlays)"),
    ("translucent_no_depth", "Mix", "Translucent alpha blending (best for brightfield base)"),
    ("minimum", "Min", "Minimum intensity blending (for inverted white-bg print)"),
)
_BLENDING_LABEL = {k: short for k, short, _ in _BLENDING_OPTIONS}
_BLENDING_CYCLE = [k for k, _, _ in _BLENDING_OPTIONS]


class _ChannelRow(QFrame):
    """Sleek dark channel card with LUT ramp pill, dual contrast bar, blend & alpha pills."""

    changed = Signal()

    def __init__(self, layer: Any, tokens: Tokens, full: bool, solo_cb=None, auto_cb=None) -> None:
        super().__init__()
        self.layer = layer
        self.tokens = tokens
        self.full = full
        self.solo_cb = solo_cb
        self.auto_cb = auto_cb
        self._syncing = False
        self._lut_popup: _LutGridPopup | None = None

        self.setObjectName("ChannelCard")
        self.setFrameShape(QFrame.NoFrame)
        self.setStyleSheet(
            "QFrame#ChannelCard {"
            " background-color: #232730;"
            " border: 1px solid #323744;"
            " border-radius: 7px;"
            "}"
            "QFrame#ChannelCard:hover {"
            " border-color: #465066;"
            "}"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(9, 5, 6, 5)
        outer.setSpacing(4)

        # Top row: visibility, name, LUT ramp pill, Solo, Auto
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)

        self.eye = QToolButton()
        self.eye.setCheckable(True)
        self.eye.setAutoRaise(True)
        self.eye.setIconSize(QSize(16, 16))
        self.eye.setFixedSize(20, 20)
        self.eye.setChecked(bool(getattr(layer, "visible", True)))
        self.eye.setIcon(_eye_icon("#e8e8e8", bool(getattr(layer, "visible", True))))
        self.eye.setToolTip("Show / hide channel")
        self.eye.toggled.connect(self._set_visible)
        top.addWidget(self.eye)

        self.name = QLabel(str(getattr(layer, "name", "Channel")))
        self.name.setToolTip(str(getattr(layer, "name", "Channel")))
        self.name.setStyleSheet(
            "font-weight: 600; font-size: 11px; color: #e5e7eb;"
            if getattr(layer, "visible", True)
            else "font-weight: 600; font-size: 11px; color: #6b7280;"
        )
        top.addWidget(self.name, 1)

        self.lut = QToolButton()
        self.lut.setObjectName("ChannelLutButton")
        self.lut.setAutoRaise(False)
        self.lut.setToolTip("Choose pseudocolor LUT / ramp or custom tint")
        self.lut.setStyleSheet(
            "QToolButton#ChannelLutButton {"
            " background: #1a1d24; border: 1px solid #383e4e; border-radius: 4px; padding: 1px 4px;"
            "}"
            "QToolButton#ChannelLutButton:hover { border-color: #60a5fa; }"
        )
        self._refresh_lut_button()
        self.lut.clicked.connect(self._open_lut_popup)
        top.addWidget(self.lut)

        self.solo_btn = QToolButton()
        self.solo_btn.setObjectName("ChannelSoloBtn")
        self.solo_btn.setText("S")
        self.solo_btn.setCheckable(True)
        self.solo_btn.setFixedHeight(19)
        self.solo_btn.setToolTip("Solo this channel cleanly")
        if self.solo_cb is not None:
            self.solo_btn.clicked.connect(lambda _c=False: self.solo_cb(layer))
        top.addWidget(self.solo_btn)

        self.auto_button = AutoContrastButton()
        self.auto_button.setFixedHeight(19)
        self.auto_button.single_clicked.connect(lambda: self.auto_cb(layer, False) if self.auto_cb else None)
        self.auto_button.double_clicked.connect(lambda: self.auto_cb(layer, True) if self.auto_cb else None)
        top.addWidget(self.auto_button)

        outer.addLayout(top)

        # Bottom control row: Dual-handle contrast range bar + Blend mode + Opacity pill
        bounds, cur_lims, hist = self._data_stats()
        self._bound_min, self._bound_max = bounds
        ctrl = QHBoxLayout()
        ctrl.setContentsMargins(0, 0, 0, 0)
        ctrl.setSpacing(5)

        self.contrast_slider = _ContrastRangeSlider(
            bounds=bounds,
            values=cur_lims,
            lut_name=self._lut_name(),
            histogram=hist,
            compact=not full,
        )
        self.contrast_slider.range_changed.connect(self._on_slider_range_changed)
        self.contrast_slider.auto_requested.connect(lambda: self.auto_cb(layer, False) if self.auto_cb else None)
        ctrl.addWidget(self.contrast_slider, 1)

        self.blend_btn = QToolButton()
        self.blend_btn.setObjectName("BlendPill")
        self.blend_btn.setFixedHeight(19)
        self.blend_btn.setToolTip("Cycle blend mode (Add / Mix / Min) · Right-click for menu")
        self.blend_btn.clicked.connect(self._cycle_blending)
        self.blend_btn.setContextMenuPolicy(Qt.CustomContextMenu)
        self.blend_btn.customContextMenuRequested.connect(self._open_blend_menu)
        self._refresh_blend_button()
        ctrl.addWidget(self.blend_btn)

        self.alpha_btn = QToolButton()
        self.alpha_btn.setObjectName("BlendPill")
        self.alpha_btn.setFixedHeight(19)
        self.alpha_btn.setToolTip("Opacity (click to step 100% / 85% / 65% / 40%, or scroll wheel)")
        self.alpha_btn.clicked.connect(self._cycle_alpha)
        self._refresh_alpha_button()
        ctrl.addWidget(self.alpha_btn)

        outer.addLayout(ctrl)

        if full:
            decimals = 2 if (bounds[1] - bounds[0]) <= 10.0 else 0
            detail = QHBoxLayout()
            detail.setContentsMargins(0, 2, 0, 0)
            detail.setSpacing(5)
            self.low = self._spin(cur_lims[0], bounds[0], bounds[1], decimals, lambda _v: self._apply_spin_limits())
            self.high = self._spin(cur_lims[1], bounds[0], bounds[1], decimals, lambda _v: self._apply_spin_limits())
            detail.addWidget(self._tag("min"))
            detail.addWidget(self.low)
            detail.addWidget(self._tag("max"))
            detail.addWidget(self.high)
            self.gamma = self._spin(
                float(getattr(layer, "gamma", 1.0)),
                0.1,
                4.0,
                2,
                lambda v: setattr(layer, "gamma", float(v)),
            )
            self.alpha = self._spin(
                float(getattr(layer, "opacity", 1.0)),
                0.0,
                1.0,
                2,
                self._on_alpha_spin,
            )
            detail.addWidget(self._tag("γ"))
            detail.addWidget(self.gamma)
            detail.addWidget(self._tag("α"))
            detail.addWidget(self.alpha)
            detail.addStretch(1)
            outer.addLayout(detail)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        visible = bool(getattr(self.layer, "visible", True))
        accent = _lut_accent_hex(self._lut_name(), layer=self.layer) if visible else "#4b5563"
        painter.setBrush(QColor(accent))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(QRectF(2.0, 5.0, 3.0, max(12.0, self.height() - 10.0)), 1.5, 1.5)
        painter.end()

    def _data_stats(self) -> tuple[tuple[float, float], tuple[float, float], np.ndarray | None]:
        cur = getattr(self.layer, "contrast_limits", None)
        arr = _layer_frame_sample(self.layer)
        if arr.size:
            finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr.ravel()
            if finite.size:
                dmin = float(finite.min())
                dmax = float(finite.max())
            else:
                dmin, dmax = 0.0, 1.0
        else:
            dmin, dmax = 0.0, 65535.0
        if dmax <= dmin:
            dmax = dmin + 1.0
        if cur is not None and len(cur) == 2:
            c0, c1 = float(cur[0]), float(cur[1])
        else:
            c0, c1 = _auto_limits_for_frame(arr)
        b0, b1 = min(dmin, c0), max(dmax, c1, dmin + 1.0)
        hist = None
        if self.full and arr.size:
            try:
                counts, _ = np.histogram(arr, bins=24, range=(b0, b1))
                log_c = np.log1p(counts.astype(np.float32))
                peak = float(log_c.max())
                if peak > 0:
                    hist = log_c / peak
            except Exception:
                hist = None
        return (b0, b1), (c0, c1), hist

    def _tag(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("color: #6b7280; font-size: 10px;")
        return label

    def _spin(self, value, low, high, decimals, callback):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(max(1.0, (high - low) / 100.0) if decimals == 0 else 0.05)
        spin.setValue(value)
        spin.setFixedWidth(self.tokens.px(70))
        spin.valueChanged.connect(callback)
        return spin

    def _lut_name(self) -> str:
        return _layer_lut_name(self.layer)

    def _refresh_lut_button(self) -> None:
        name = self._lut_name()
        w = 48 if self.full else 32
        self.lut.setIcon(QIcon(_lut_ramp_pixmap(name, width=w, height=11, layer=self.layer)))
        self.lut.setIconSize(QSize(w, 11))

    def _open_lut_popup(self) -> None:
        popup = _LutGridPopup(self._lut_name(), self)
        popup.lut_selected.connect(self._set_lut)
        self._lut_popup = popup
        pos = self.lut.mapToGlobal(self.lut.rect().bottomLeft())
        popup.move(pos)
        popup.show()

    def _set_lut(self, name: str) -> None:
        _apply_layer_lut(self.layer, name)
        self.sync_from_layer()
        self.changed.emit()

    def _refresh_blend_button(self) -> None:
        cur = str(getattr(self.layer, "blending", "translucent_no_depth"))
        self.blend_btn.setText(_BLENDING_LABEL.get(cur, cur[:4].title()))

    def _cycle_blending(self) -> None:
        cur = str(getattr(self.layer, "blending", "translucent_no_depth"))
        try:
            nxt = _BLENDING_CYCLE[(_BLENDING_CYCLE.index(cur) + 1) % len(_BLENDING_CYCLE)]
        except ValueError:
            nxt = "additive"
        self.layer.blending = nxt
        self._refresh_blend_button()
        self.changed.emit()

    def _open_blend_menu(self, pos) -> None:
        menu = QMenu(self.blend_btn)
        cur = str(getattr(self.layer, "blending", "translucent_no_depth"))
        for key, label, tip in _BLENDING_OPTIONS:
            act = menu.addAction(f"{label} — {tip}")
            act.setCheckable(True)
            act.setChecked(cur == key)
            act.triggered.connect(lambda _c=False, k=key: self._set_blending(k))
        menu.exec(self.blend_btn.mapToGlobal(pos))

    def _set_blending(self, key: str) -> None:
        self.layer.blending = key
        self._refresh_blend_button()
        self.changed.emit()

    def _refresh_alpha_button(self) -> None:
        pct = int(round(float(getattr(self.layer, "opacity", 1.0)) * 100.0))
        self.alpha_btn.setText(f"{pct}%")

    def _cycle_alpha(self) -> None:
        cur = float(getattr(self.layer, "opacity", 1.0))
        steps = (1.0, 0.85, 0.65, 0.40)
        nxt = next((s for s in steps if cur - s > 0.05), 1.0)
        self.layer.opacity = nxt
        self.sync_from_layer()
        self.changed.emit()

    def _on_alpha_spin(self, val: float) -> None:
        if self._syncing:
            return
        self.layer.opacity = float(val)
        self._refresh_alpha_button()
        self.changed.emit()

    def _on_slider_range_changed(self, low: float, high: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.layer.contrast_limits = (float(low), float(high))
            if self.full:
                self.low.setValue(float(low))
                self.high.setValue(float(high))
        finally:
            self._syncing = False

    def _apply_spin_limits(self) -> None:
        if self._syncing:
            return
        low, high = sorted((float(self.low.value()), float(self.high.value())))
        if high <= low:
            high = low + 1e-4
        self._syncing = True
        try:
            self.layer.contrast_limits = (low, high)
            self.contrast_slider.set_range(low, high)
        finally:
            self._syncing = False

    def _set_visible(self, checked: bool) -> None:
        self.layer.visible = checked
        self.eye.setIcon(_eye_icon("#e8e8e8", checked))
        self.name.setStyleSheet(
            "font-weight: 600; font-size: 11px; color: #e5e7eb;"
            if checked
            else "font-weight: 600; font-size: 11px; color: #6b7280;"
        )
        self.update()

    def set_auto(self, enabled: bool) -> None:
        self.auto_button.setProperty("autoOn", enabled)
        self.auto_button.style().unpolish(self.auto_button)
        self.auto_button.style().polish(self.auto_button)

    def sync_visibility(self, solo_active: bool = False) -> None:
        vis = bool(getattr(self.layer, "visible", True))
        self.eye.blockSignals(True)
        self.eye.setChecked(vis)
        self.eye.setIcon(_eye_icon("#e8e8e8", vis))
        self.eye.blockSignals(False)
        self.solo_btn.blockSignals(True)
        self.solo_btn.setChecked(solo_active)
        self.solo_btn.blockSignals(False)
        self.name.setStyleSheet(
            "font-weight: 600; font-size: 11px; color: #e5e7eb;"
            if vis
            else "font-weight: 600; font-size: 11px; color: #6b7280;"
        )
        self.update()

    def sync_contrast(self) -> None:
        lims = getattr(self.layer, "contrast_limits", None)
        if lims is None or len(lims) != 2:
            return
        lo, hi = float(lims[0]), float(lims[1])
        self._syncing = True
        try:
            self.contrast_slider.set_range(lo, hi)
            if self.full:
                self.low.setValue(lo)
                self.high.setValue(hi)
        finally:
            self._syncing = False

    def sync_from_layer(self, solo_layer: Any = None) -> None:
        self._refresh_lut_button()
        self.contrast_slider.set_lut(self._lut_name(), layer=self.layer)
        self._refresh_blend_button()
        self._refresh_alpha_button()
        if self.full:
            self._syncing = True
            try:
                self.alpha.setValue(float(getattr(self.layer, "opacity", 1.0)))
                self.gamma.setValue(float(getattr(self.layer, "gamma", 1.0)))
            finally:
                self._syncing = False
        self.sync_contrast()
        self.sync_visibility(solo_active=(solo_layer is self.layer))


class HyperViewChannelPanel(QWidget):
    """Multi-channel pseudocolor, contrast window, and overlay mode controls."""

    def __init__(self, viewer: Any, tokens: Tokens | None = None, compact: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.tokens = tokens or Tokens()
        self.compact = compact
        self.layers: list[Any] = []
        self.rows: list[_ChannelRow] = []
        self._solo: Any = None
        self._pre_solo_visibility: dict[int, bool] = {}
        self._overlay_mode = "composite"
        self.overlay_buttons: dict[str, QToolButton] = {}
        self.setObjectName("HyperViewChannelPanel")
        self.setStyleSheet(build_stylesheet(self.tokens))

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(self.tokens.space(0.45))

        if not compact:
            title = QLabel("CHANNEL COMPOSITOR & PSEUDOCOLORS")
            title.setStyleSheet("font-weight: bold; font-size: 12px; color: #e8e8e8;")
            root.addWidget(title)

        # Compact overlay preset bar + multi-channel pseudocolor palette picker
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(3)
        self._overlay_group = QButtonGroup(self)
        self._overlay_group.setExclusive(True)
        for mode_id, label, tip in OVERLAY_MODES:
            btn = QToolButton()
            btn.setObjectName("OverlayPill")
            btn.setText(label)
            btn.setCheckable(True)
            btn.setChecked(mode_id == self._overlay_mode)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, m=mode_id: self.set_overlay_mode(m))
            self._overlay_group.addButton(btn)
            self.overlay_buttons[mode_id] = btn
            bar.addWidget(btn)
        bar.addStretch(1)

        self.palette_btn = QToolButton()
        self.palette_btn.setObjectName("PanelToolButton")
        self.palette_btn.setIcon(line_icon("palette", "#cbd5e1", 15))
        self.palette_btn.setIconSize(QSize(15, 15))
        self.palette_btn.setFixedSize(22, 22)
        self.palette_btn.setToolTip("Apply multi-channel pseudocolor palette preset")
        self.palette_btn.setPopupMode(QToolButton.InstantPopup)
        pal_menu = QMenu(self.palette_btn)
        for pid, (label, _luts) in _PALETTE_PRESETS.items():
            act = pal_menu.addAction(label)
            act.triggered.connect(lambda _c=False, p=pid: self.apply_palette(p))
        self.palette_btn.setMenu(pal_menu)
        bar.addWidget(self.palette_btn)
        root.addLayout(bar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 2, 0, 2)
        self.body_layout.setSpacing(self.tokens.space(0.45))
        self.body_layout.addStretch(1)
        self.scroll.setWidget(self.body)
        self.viewer.dims.events.current_step.connect(self._on_dim_step)
        self._update_scroll_height()
        root.addWidget(self.scroll, 1)

    def _update_scroll_height(self) -> None:
        """Fit 1..5 channel cards cleanly; cap at 5 channels and enable scrolling beyond 5."""
        if not self.compact:
            self.scroll.setMinimumHeight(0)
            self.scroll.setMaximumHeight(16777215)
            self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            return
        max_visible = 5
        spacing = max(0, self.body_layout.spacing())
        margins = self.body_layout.contentsMargins()
        v_pad = margins.top() + margins.bottom()
        if not self.rows:
            target_h = self.tokens.px(36)
            self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        else:
            count = min(len(self.rows), max_visible)
            rows_h = sum(max(r.sizeHint().height(), self.tokens.px(54)) for r in self.rows[:count])
            gaps = max(0, count - 1) * spacing
            target_h = rows_h + gaps + v_pad + 2
            overflow = len(self.rows) > max_visible
            self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded if overflow else Qt.ScrollBarAlwaysOff)
        self.scroll.setMinimumHeight(target_h)
        self.scroll.setMaximumHeight(target_h)
        self.updateGeometry()

    def bind_layers(self, layers: list[Any]) -> None:
        self.layers = list(layers)
        self._solo = None
        self._pre_solo_visibility.clear()
        for row in self.rows:
            row.deleteLater()
        self.rows = []
        for index, layer in enumerate(self.layers):
            row = _ChannelRow(
                layer,
                self.tokens,
                full=not self.compact,
                solo_cb=self._solo_channel,
                auto_cb=self._auto_channel,
            )
            self.body_layout.insertWidget(index, row)
            self.rows.append(row)
            meta = getattr(layer, "metadata", {})
            row.set_auto(bool(meta.get("hyperview_auto", False)))
        if self.layers:
            saved_mode = str(getattr(self.layers[0], "metadata", {}).get("hyperview_overlay_mode", ""))
            if saved_mode in self.overlay_buttons:
                self._overlay_mode = saved_mode
                self.overlay_buttons[saved_mode].setChecked(True)
        self._update_scroll_height()

    def set_overlay_mode(self, mode: str) -> None:
        if not self.layers:
            return
        self._solo = None
        applied = apply_overlay_scheme(self.layers, mode, viewer=self.viewer)
        self._overlay_mode = applied
        if applied in self.overlay_buttons:
            self.overlay_buttons[applied].setChecked(True)
        # Re-normalize additive fluorescence floor gently so brightfield overlay stays crisp
        for layer in self.layers:
            if getattr(layer, "blending", "") == "additive":
                frame = _layer_frame_sample(layer, viewer=self.viewer)
                if frame.size:
                    layer.contrast_limits = _auto_limits_for_frame(frame, additive_floor=True)
        for row in self.rows:
            row.sync_from_layer(solo_layer=None)

    def apply_palette(self, preset_id: str) -> None:
        if not self.layers:
            return
        self._solo = None
        applied = apply_palette_preset(self.layers, preset_id, viewer=self.viewer)
        self._overlay_mode = applied
        if applied in self.overlay_buttons:
            self.overlay_buttons[applied].setChecked(True)
        for row in self.rows:
            row.sync_from_layer(solo_layer=None)

    def sync_all(self) -> None:
        if self.layers:
            saved_mode = str(getattr(self.layers[0], "metadata", {}).get("hyperview_overlay_mode", self._overlay_mode))
            if saved_mode in self.overlay_buttons:
                self._overlay_mode = saved_mode
                self.overlay_buttons[saved_mode].setChecked(True)
        for row in self.rows:
            row.sync_from_layer(solo_layer=self._solo)

    def _current_slice(self, layer: Any):
        return _layer_frame_sample(layer, viewer=self.viewer)

    def _apply_auto(self, layer: Any) -> None:
        frame = self._current_slice(layer)
        if not frame.size:
            return
        is_add = getattr(layer, "blending", "") == "additive"
        layer.contrast_limits = _auto_limits_for_frame(frame, additive_floor=is_add)
        for row in self.rows:
            if row.layer is layer:
                row.sync_contrast()

    def _auto_channel(self, layer: Any, persistent: bool) -> None:
        if persistent:
            enabled = not bool(layer.metadata.get("hyperview_auto", False))
            layer.metadata["hyperview_auto"] = enabled
            if enabled:
                self._apply_auto(layer)
        else:
            self._apply_auto(layer)
            enabled = bool(layer.metadata.get("hyperview_auto", False))
        for row in self.rows:
            row.set_auto(bool(row.layer.metadata.get("hyperview_auto", False)))
        if enabled:
            self._apply_auto(layer)

    def _on_dim_step(self, _event=None) -> None:
        for layer in self.layers:
            if layer.metadata.get("hyperview_auto", False):
                self._apply_auto(layer)

    def _solo_channel(self, layer: Any) -> None:
        if self._solo is layer:
            for item in self.layers:
                item.visible = self._pre_solo_visibility.get(id(item), True)
            self._solo = None
            self._pre_solo_visibility.clear()
        else:
            if self._solo is None:
                self._pre_solo_visibility = {id(item): bool(getattr(item, "visible", True)) for item in self.layers}
            for item in self.layers:
                item.visible = item is layer
            self._solo = layer
        for row in self.rows:
            row.sync_visibility(solo_active=(row.layer is self._solo))


class HyperViewDimensionBar(QWidget):
    FRAME_RATES = (1, 2, 5, 10, 15, 24, 30, 60)

    def __init__(self, viewer: Any, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.tokens = tokens or Tokens()
        self.layers: list[Any] = []
        self._syncing = False
        self._t_index = -1
        self._z_index = -1
        self._t_single = True
        self._z_single = True
        self._axes: dict[str, dict[str, Any]] = {}
        self.setObjectName("HyperViewDimensionBar")
        self.setStyleSheet(build_stylesheet(self.tokens))
        root = QVBoxLayout(self)
        root.setContentsMargins(self.tokens.space(1.0), self.tokens.space(0.5), self.tokens.space(1.0), self.tokens.space(0.5))
        root.setSpacing(self.tokens.space(0.4))

        self.time_slider = ClickJumpSlider(Qt.Horizontal)
        self.time_label = QLabel("—")
        self.time_label.setProperty("role", "dim")
        self.t_play_button, self.t_fps_button = self._build_axis_row("T", self.time_slider, self.time_label, root)
        self.time_slider.valueChanged.connect(self._set_time)

        self.z_slider = ClickJumpSlider(Qt.Horizontal)
        self.z_label = QLabel("—")
        self.z_label.setProperty("role", "dim")
        self.z_play_button, self.z_fps_button = self._build_axis_row("Z", self.z_slider, self.z_label, root)
        self.z_slider.valueChanged.connect(self._set_z)

        # Backwards-compatible aliases for the T controls.
        self.play_button = self.t_play_button
        self.fps_button = self.t_fps_button

        self.viewer.dims.events.current_step.connect(self._sync)

    def _build_axis_row(self, axis: str, slider: ClickJumpSlider, label: QLabel, root: QVBoxLayout):
        row = QHBoxLayout()
        row.setSpacing(1)
        row.addWidget(QLabel(axis))
        row.addSpacing(self.tokens.px(6))
        play = QToolButton()
        play.setObjectName("DimensionToolButton")
        play.setIcon(line_icon("play"))
        play.setIconSize(QSize(16, 16))
        play.setFixedSize(24, 24)
        play.setCheckable(True)
        play.setToolTip(f"Play / pause {axis} index")
        play.toggled.connect(lambda enabled, axis=axis: self._toggle_axis_play(axis, enabled))
        row.addWidget(play)
        fps = QToolButton()
        fps.setObjectName("DimensionToolButton")
        fps.setFixedSize(58, 24)
        fps.setToolButtonStyle(Qt.ToolButtonTextOnly)
        fps.setPopupMode(QToolButton.InstantPopup)
        fps.setToolTip(f"Playback frame rate for {axis} index")
        menu = QMenu(fps)
        actions = {}
        for rate in self.FRAME_RATES:
            action = menu.addAction(f"{rate} fps")
            action.setCheckable(True)
            action.triggered.connect(lambda _checked=False, axis=axis, rate=rate: self._set_axis_fps(axis, rate))
            actions[rate] = action
        fps.setMenu(menu)
        row.addWidget(fps)
        row.addWidget(slider, 1)
        row.addWidget(label)
        root.addLayout(row)
        timer = QTimer(self)
        timer.timeout.connect(lambda axis=axis: self._advance_axis(axis))
        self._axes[axis] = {"play": play, "fps": fps, "actions": actions, "timer": timer, "rate": 10, "single": True}
        self._set_axis_fps(axis, 10)
        return play, fps

    def _set_axis_fps(self, axis: str, rate: int) -> None:
        data = self._axes[axis]
        data["rate"] = int(rate)
        data["fps"].setText(f"{rate} fps")
        for value, action in data["actions"].items():
            action.setChecked(value == int(rate))
        if data["timer"].isActive():
            data["timer"].start(max(10, int(1000 / int(rate))))

    def _toggle_axis_play(self, axis: str, enabled: bool) -> None:
        data = self._axes[axis]
        slider = self.time_slider if axis == "T" else self.z_slider
        if enabled and not slider.isEnabled():
            data["play"].blockSignals(True)
            data["play"].setChecked(False)
            data["play"].blockSignals(False)
            return
        data["play"].setIcon(line_icon("pause" if enabled else "play"))
        if enabled:
            data["timer"].start(max(10, int(1000 / data["rate"])))
        else:
            data["timer"].stop()

    def _advance_axis(self, axis: str) -> None:
        slider = self.time_slider if axis == "T" else self.z_slider
        if not slider.isEnabled() or slider.maximum() <= 0:
            return
        slider.setValue((slider.value() + 1) % (slider.maximum() + 1))

    def bind_layers(self, layers: list[Any]) -> None:
        self.layers = layers
        axes = str(layers[0].metadata.get("hyperview_axes", "")) if layers else ""
        shape = layers[0].data.shape if layers else (0, 0)
        self._t_index = axes.find("T")
        self._z_index = axes.find("Z")
        self._t_single = self._t_index < 0 or shape[self._t_index] <= 1
        self._z_single = self._z_index < 0 or shape[self._z_index] <= 1
        self._configure_axis("T", self._t_single, shape[self._t_index] if self._t_index >= 0 else 1, self.time_slider, self.time_label)
        self._configure_axis("Z", self._z_single, shape[self._z_index] if self._z_index >= 0 else 1, self.z_slider, self.z_label)
        self._sync()

    def _configure_axis(self, axis: str, single: bool, size: int, slider: ClickJumpSlider, label: QLabel) -> None:
        data = self._axes[axis]
        data["single"] = single
        slider.blockSignals(True)
        try:
            if single:
                slider.setRange(0, 1)
                slider.setValue(1)
                slider.setEnabled(False)
                label.setText("1 / 1" if (self._t_index >= 0 if axis == "T" else self._z_index >= 0) else "—")
                data["play"].setEnabled(False)
                data["fps"].setEnabled(False)
                data["timer"].stop()
                data["play"].blockSignals(True)
                data["play"].setChecked(False)
                data["play"].setIcon(line_icon("play"))
                data["play"].blockSignals(False)
            else:
                slider.setRange(0, size - 1)
                slider.setEnabled(True)
                data["play"].setEnabled(True)
                data["fps"].setEnabled(True)
        finally:
            slider.blockSignals(False)

    def _set_time(self, value: int) -> None:
        if self._syncing or self._t_single or not self.layers or self._t_index < 0:
            return
        self._syncing = True
        try:
            self.viewer.dims.set_point(self._t_index, int(value))
        finally:
            self._syncing = False
        self.time_label.setText(f"{value + 1} / {self.time_slider.maximum() + 1}")

    def _set_z(self, value: int) -> None:
        if self._syncing or self._z_single or not self.layers or self._z_index < 0:
            return
        self._syncing = True
        try:
            self.viewer.dims.set_point(self._z_index, int(value))
        finally:
            self._syncing = False
        self.z_label.setText(f"{value + 1} / {self.z_slider.maximum() + 1}")

    def _sync(self, _event=None) -> None:
        if self._syncing or not self.layers:
            return
        step = self.viewer.dims.current_step
        self._syncing = True
        try:
            self._sync_axis("T", self._t_index, self._t_single, self.time_slider, self.time_label, step)
            self._sync_axis("Z", self._z_index, self._z_single, self.z_slider, self.z_label, step)
        finally:
            self._syncing = False

    def _sync_axis(self, axis: str, index: int, single: bool, slider: ClickJumpSlider, label: QLabel, step: Any) -> None:
        if single:
            slider.blockSignals(True)
            slider.setValue(1)
            slider.blockSignals(False)
            label.setText("1 / 1" if index >= 0 else "—")
            return
        if 0 <= index < len(step):
            slider.setValue(int(step[index]))
            label.setText(f"{int(step[index]) + 1} / {slider.maximum() + 1}")
        else:
            label.setText("—")


class HyperViewWidget(QWidget):
    def __init__(self, tokens: Tokens | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        import napari

        self.tokens = tokens or Tokens()
        initialize_application()
        self.setObjectName("HyperViewWidget")
        self.viewer = napari.Viewer(show=False)
        self.layers = []
        data = demo_volume()
        channels = [
            ChannelData(
                data[:, ci],
                name,
                lut,
                _auto_limits_for_frame(data[0, ci], additive_floor=(lut != "gray")),
            )
            for ci, (name, lut) in enumerate(CHANNELS)
        ]
        self.load_image(LoadedImage(Path("demo"), "TZYX", channels, "demo"))
        qt_window = self.viewer.window._qt_window
        qt_window.setWindowFlags(Qt.Widget)
        qt_window.setAttribute(Qt.WA_DeleteOnClose, False)
        if qt_window.menuBar() is not None:
            qt_window.menuBar().hide()
        if qt_window.statusBar() is not None:
            qt_window.statusBar().hide()
        for dock in qt_window.findChildren(QWidget):
            if type(dock).__name__ == "QtViewerDockWidget":
                dock.hide()
        dims = getattr(self.viewer.window._qt_viewer, "dims", None)
        if dims is not None:
            dims.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(qt_window)
        self.viewer.window._qt_window.show()

    def load_image(self, loaded: LoadedImage, *, preserve_display: bool = False) -> bool:
        """Bind *loaded* into the napari canvas; return True when existing layers were reused."""
        axes = "".join(loaded.axes)
        can_reuse = (
            preserve_display
            and len(self.layers) == len(loaded.channels)
            and len(self.layers) > 0
            and [str(layer.name) for layer in self.layers] == [ch.name for ch in loaded.channels]
            and all(layer in self.viewer.layers for layer in self.layers)
        )
        if can_reuse:
            for layer, channel in zip(self.layers, loaded.channels):
                layer.data = channel.data
                layer.metadata["hyperview_axes"] = axes
            self.viewer.dims.axis_labels = tuple(axis.lower() for axis in axes)
            self.viewer.dims.ndisplay = 2
            if hasattr(self.viewer, "reset_view"):
                self.viewer.reset_view()
            self.loaded = loaded
            return True

        self.viewer.layers.clear()
        self.layers = []
        for channel in loaded.channels:
            layer = self.viewer.add_image(
                channel.data,
                name=channel.name,
                colormap=channel.lut,
                blending="translucent_no_depth",
                opacity=1.0,
                contrast_limits=channel.contrast_limits,
                visible=True,
            )
            layer.metadata["hyperview_axes"] = axes
            layer.metadata["hyperview_auto"] = False
            self.layers.append(layer)
        apply_overlay_scheme(self.layers, "composite", viewer=self.viewer)
        self.viewer.dims.axis_labels = tuple(axis.lower() for axis in axes)
        self.viewer.dims.ndisplay = 2
        if hasattr(self.viewer, "reset_view"):
            self.viewer.reset_view()
        self.loaded = loaded
        return False
