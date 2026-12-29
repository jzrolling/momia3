"""Non-modal interactive CellSift v5 Patch Heatmap & 4-channel Crop Inspector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
from qtpy.QtCore import QPointF, QRect, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..models.cellsift.network import add_edge_channel, robust_normalize
from .theme import Tokens, build_stylesheet

__all__ = [
    "CellSiftPatchInspector",
    "crop_patch_quad",
    "hit_test_patch",
    "reclassify_patches_df",
    "render_patch_heatmap_rgb",
]

# Tier fill RGB colors: Green = HIGH, Yellow = MID, Red = LOW
_TIER_RGB: dict[str, tuple[int, int, int]] = {
    "HIGH": (34, 197, 94),
    "MID": (250, 204, 21),
    "LOW": (239, 68, 68),
}
_TIER_HEX: dict[str, str] = {
    "HIGH": "#22c55e",
    "MID": "#facc15",
    "LOW": "#ef4444",
}


def _display_u8(plane: np.ndarray, p_low: float = 0.5, p_high: float = 99.5) -> np.ndarray:
    """Percentile-stretch any 2D array into uint8 ``[0, 255]`` for crisp visualization."""
    arr = np.asarray(plane)
    if arr.ndim != 2 or arr.size == 0:
        return np.zeros((16, 16), dtype=np.uint8)
    if arr.dtype == np.uint8:
        lo, hi = np.percentile(arr, (p_low, p_high))
    else:
        arr_f = np.asarray(arr, dtype=np.float32)
        finite = arr_f[np.isfinite(arr_f)]
        if finite.size == 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        lo, hi = np.percentile(finite, (p_low, p_high))
    if hi - lo < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = np.clip((arr.astype(np.float32) - float(lo)) / float(hi - lo), 0.0, 1.0) * 255.0
    return out.astype(np.uint8)


def _patch_tier_from_record(
    rec: Mapping[str, Any],
    threshold_high: float = 0.30,
    threshold_low: float = 0.60,
    *,
    use_cached_tier: bool = False,
) -> str:
    if use_cached_tier:
        tier = rec.get("cellsift_tier")
        if isinstance(tier, str) and tier.upper() in _TIER_RGB:
            return tier.upper()
    g1 = str(rec.get("gate1_status", "Pass"))
    if g1 == "Fail":
        return "LOW"
    sc = rec.get("cellsift_score")
    if sc is not None and np.isfinite(float(sc)):
        val = float(sc)
        if val < threshold_high:
            return "HIGH"
        if val < threshold_low:
            return "MID"
        return "LOW"
    tier = rec.get("cellsift_tier")
    if isinstance(tier, str) and tier.upper() in _TIER_RGB:
        return tier.upper()
    return "LOW"


def reclassify_patches_df(
    patches_df: pl.DataFrame,
    threshold_high: float,
    threshold_low: float,
    *,
    filter_mode: str = "keep_high_mid",
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Recompute patch quality tiers & acceptance purely in-memory from continuous scores."""
    if patches_df is None or patches_df.height == 0:
        return patches_df, {
            "n_patches": 0,
            "n_high": 0,
            "n_mid": 0,
            "n_low": 0,
            "n_accepted": 0,
            "frac_high": 0.0,
            "frac_pass": 0.0,
            "mean_score": float("nan"),
        }
    th_hi = float(threshold_high)
    th_lo = float(threshold_low)
    tiers: list[str] = []
    accepted: list[bool] = []
    scores: list[float] = []
    for rec in patches_df.iter_rows(named=True):
        tier = _patch_tier_from_record(rec, th_hi, th_lo, use_cached_tier=False)
        tiers.append(tier)
        sc = rec.get("cellsift_score")
        g1 = str(rec.get("gate1_status", "Skip"))
        sc_f = float(sc) if (sc is not None and np.isfinite(float(sc))) else float("nan")
        if np.isfinite(sc_f):
            scores.append(sc_f)
        if filter_mode == "score_only":
            acc = True
        elif g1 == "Fail" or not np.isfinite(sc_f):
            acc = False
        elif filter_mode == "keep_high":
            acc = sc_f < th_hi
        else:
            acc = sc_f < th_lo
        accepted.append(acc)

    updated = patches_df.with_columns(
        pl.Series("cellsift_tier", tiers, dtype=pl.Utf8),
        pl.Series("cellsift_accepted", accepted, dtype=pl.Boolean),
    )
    n_p = int(updated.height)
    n_hi = tiers.count("HIGH")
    n_mid = tiers.count("MID")
    n_lo = tiers.count("LOW")
    n_acc = sum(1 for a in accepted if a)
    stats = {
        "n_patches": n_p,
        "n_high": n_hi,
        "n_mid": n_mid,
        "n_low": n_lo,
        "n_accepted": n_acc,
        "frac_high": float(n_hi / max(1, n_p)),
        "frac_pass": float(n_acc / max(1, n_p)),
        "mean_score": float(np.mean(scores)) if scores else float("nan"),
    }
    return updated, stats


def render_patch_heatmap_rgb(
    bright: np.ndarray,
    patches_df: pl.DataFrame,
    *,
    alpha: float = 0.45,
    threshold_high: float = 0.30,
    threshold_low: float = 0.60,
    selected_patch_id: int | None = None,
    hovered_patch_id: int | None = None,
    show_grid: bool = True,
    base_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Render an ``(H, W, 3)`` uint8 RGB composite of Bright + CellSift patch heatmap."""
    if base_rgb is not None and base_rgb.ndim == 3 and base_rgb.shape[2] == 3:
        base = base_rgb
    else:
        g8 = _display_u8(bright)
        base = np.stack([g8, g8, g8], axis=-1)

    h, w = base.shape[:2]
    a = float(np.clip(alpha, 0.0, 0.95))
    if patches_df is None or patches_df.height == 0:
        return base.copy()

    # Accumulate overlay color per pixel (supports cover_edges overlap cleanly by averaging)
    acc_rgb = np.zeros((h, w, 3), dtype=np.float32)
    acc_cnt = np.zeros((h, w), dtype=np.uint16)
    records = patches_df.to_dicts()

    for rec in records:
        x0 = max(0, int(rec["x"]))
        y0 = max(0, int(rec["y"]))
        ps = int(rec.get("patch_size", 224))
        x1 = min(w, x0 + ps)
        y1 = min(h, y0 + ps)
        if x1 <= x0 or y1 <= y0:
            continue
        tier = _patch_tier_from_record(rec, threshold_high, threshold_low)
        col = _TIER_RGB[tier]
        acc_rgb[y0:y1, x0:x1, 0] += col[0]
        acc_rgb[y0:y1, x0:x1, 1] += col[1]
        acc_rgb[y0:y1, x0:x1, 2] += col[2]
        acc_cnt[y0:y1, x0:x1] += 1

    out = base.astype(np.float32, copy=True)
    covered = acc_cnt > 0
    if np.any(covered) and a > 0.0:
        inv_cnt = 1.0 / np.maximum(acc_cnt[covered].astype(np.float32), 1.0)
        for ch in range(3):
            ov = acc_rgb[..., ch][covered] * inv_cnt
            out[..., ch][covered] = (1.0 - a) * out[..., ch][covered] + a * ov

    out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)

    if show_grid:
        bw = max(1, min(h, w) // 700)
        for rec in records:
            x0 = max(0, int(rec["x"]))
            y0 = max(0, int(rec["y"]))
            ps = int(rec.get("patch_size", 224))
            x1 = min(w, x0 + ps)
            y1 = min(h, y0 + ps)
            if x1 <= x0 or y1 <= y0:
                continue
            tier = _patch_tier_from_record(rec, threshold_high, threshold_low)
            r_c, g_c, b_c = _TIER_RGB[tier]
            border = np.array([min(255, int(r_c * 0.85)), min(255, int(g_c * 0.85)), min(255, int(b_c * 0.85))], dtype=np.uint8)
            out_u8[y0 : min(y0 + bw, y1), x0:x1] = border
            out_u8[max(y0, y1 - bw) : y1, x0:x1] = border
            out_u8[y0:y1, x0 : min(x0 + bw, x1)] = border
            out_u8[y0:y1, max(x0, x1 - bw) : x1] = border

    # Draw hover and selected highlight outlines on top
    hi_bw = max(3, min(h, w) // 260)
    for target_pid, col_rgb in (
        (hovered_patch_id, np.array([56, 189, 248], dtype=np.uint8)),
        (selected_patch_id, np.array([255, 255, 255], dtype=np.uint8)),
    ):
        if target_pid is None:
            continue
        for rec in records:
            if int(rec["patch_id"]) != int(target_pid):
                continue
            x0 = max(0, int(rec["x"]))
            y0 = max(0, int(rec["y"]))
            ps = int(rec.get("patch_size", 224))
            x1 = min(w, x0 + ps)
            y1 = min(h, y0 + ps)
            if x1 <= x0 or y1 <= y0:
                continue
            out_u8[y0 : min(y0 + hi_bw, y1), x0:x1] = col_rgb
            out_u8[max(y0, y1 - hi_bw) : y1, x0:x1] = col_rgb
            out_u8[y0:y1, x0 : min(x0 + hi_bw, x1)] = col_rgb
            out_u8[y0:y1, max(x0, x1 - hi_bw) : x1] = col_rgb
            break

    return out_u8


def hit_test_patch(
    patches_df: pl.DataFrame | None,
    img_x: float,
    img_y: float,
) -> dict[str, Any] | None:
    """Return the patch record containing ``(img_x, img_y)`` (nearest center if overlapping)."""
    if patches_df is None or patches_df.height == 0:
        return None
    best: dict[str, Any] | None = None
    best_dist = float("inf")
    for rec in patches_df.iter_rows(named=True):
        x0 = float(rec["x"])
        y0 = float(rec["y"])
        ps = float(rec.get("patch_size", 224))
        if x0 <= img_x < x0 + ps and y0 <= img_y < y0 + ps:
            cx = x0 + 0.5 * ps
            cy = y0 + 0.5 * ps
            d2 = (img_x - cx) ** 2 + (img_y - cy) ** 2
            if d2 < best_dist:
                best_dist = d2
                best = dict(rec)
    return best


def _crop_pad_2d(arr: np.ndarray, x: int, y: int, ps: int) -> np.ndarray:
    h, w = arr.shape[:2]
    y0, x0 = max(0, int(y)), max(0, int(x))
    y1, x1 = min(h, y0 + ps), min(w, x0 + ps)
    crop = np.asarray(arr[y0:y1, x0:x1])
    if crop.shape == (ps, ps):
        return crop
    out = np.zeros((ps, ps), dtype=crop.dtype)
    out[: crop.shape[0], : crop.shape[1]] = crop
    return out


def crop_patch_quad(
    bright: np.ndarray,
    *,
    x: int,
    y: int,
    patch_size: int = 224,
    nilered: np.ndarray | None = None,
    dapi: np.ndarray | None = None,
    norm_r: np.ndarray | None = None,
    norm_g: np.ndarray | None = None,
    norm_b: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Crop ``224x224`` channel tiles + exact CellSift Laplacian edge tile for a patch.

    In single-channel mode (``nilered is None and dapi is None``), degrades cleanly
    to returning ``{"Bright": ..., "Edge": ...}``. Otherwise returns available
    channels plus ``"Edge"`` (``Bright``, ``AF594``, ``DAPI``, ``Edge``).
    """
    ps = int(patch_size)
    g_u8 = norm_g if norm_g is not None else robust_normalize(bright)
    r_u8 = (
        norm_r
        if norm_r is not None
        else (robust_normalize(nilered) if nilered is not None else np.zeros_like(g_u8))
    )
    b_u8 = (
        norm_b
        if norm_b is not None
        else (robust_normalize(dapi) if dapi is not None else np.zeros_like(g_u8))
    )

    g_crop = _crop_pad_2d(g_u8, x, y, ps)
    r_crop = _crop_pad_2d(r_u8, x, y, ps)
    b_crop = _crop_pad_2d(b_u8, x, y, ps)

    rgb_patch = np.stack([r_crop, g_crop, b_crop], axis=-1)
    rgba = add_edge_channel(rgb_patch)
    edge_crop = rgba[..., 3]

    # Single-channel graceful degradation: Bright + Edge only
    if nilered is None and dapi is None:
        return {
            "Bright": g_crop,
            "Edge": edge_crop,
        }

    out: dict[str, np.ndarray] = {"Bright": g_crop}
    if nilered is not None:
        out["AF594"] = r_crop
    if dapi is not None:
        out["DAPI"] = b_crop
    out["Edge"] = edge_crop
    return out


def _u8_to_qpixmap(img: np.ndarray, tint_rgb: tuple[int, int, int] | None = None) -> QPixmap:
    """Convert a 2D grayscale or 3D RGB uint8 numpy array to a QPixmap safely."""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        if tint_rgb is not None:
            h, w = arr.shape
            rgb = np.empty((h, w, 3), dtype=np.uint8)
            rgb[..., 0] = ((arr.astype(np.uint16) * tint_rgb[0]) // 255).astype(np.uint8)
            rgb[..., 1] = ((arr.astype(np.uint16) * tint_rgb[1]) // 255).astype(np.uint8)
            rgb[..., 2] = ((arr.astype(np.uint16) * tint_rgb[2]) // 255).astype(np.uint8)
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
            return QPixmap.fromImage(qimg)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
        return QPixmap.fromImage(qimg)
    h, w = arr.shape[:2]
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class _HeatmapCanvas(QWidget):
    """Interactive aspect-preserving image canvas displaying the patch score heatmap."""

    patch_hovered = Signal(object)  # dict | None
    patch_clicked = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._pixmap: QPixmap | None = None
        self._img_shape: tuple[int, int] = (1, 1)
        self._patches_df: pl.DataFrame | None = None
        self._show_scores: bool = True
        self._threshold_high: float = 0.30
        self._threshold_low: float = 0.60
        self._display_rect = QRectF()
        self._hovered_id: int | None = None
        self._selected_id: int | None = None

    def set_heatmap_image(
        self,
        rgb: np.ndarray,
        patches_df: pl.DataFrame | None,
        *,
        show_scores: bool = True,
        threshold_high: float = 0.30,
        threshold_low: float = 0.60,
        hovered_id: int | None = None,
        selected_id: int | None = None,
    ) -> None:
        self._img_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        self._pixmap = _u8_to_qpixmap(rgb)
        self._patches_df = patches_df
        self._show_scores = bool(show_scores)
        self._threshold_high = float(threshold_high)
        self._threshold_low = float(threshold_low)
        self._hovered_id = hovered_id
        self._selected_id = selected_id
        self.update()

    def _compute_display_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        ih, iw = self._img_shape
        ww, wh = max(1, self.width()), max(1, self.height())
        scale = min(ww / max(iw, 1), wh / max(ih, 1))
        dw = iw * scale
        dh = ih * scale
        ox = (ww - dw) * 0.5
        oy = (wh - dh) * 0.5
        return QRectF(ox, oy, dw, dh)

    def widget_to_image_xy(self, pos: QPointF) -> tuple[float, float] | None:
        rect = self._display_rect if not self._display_rect.isEmpty() else self._compute_display_rect()
        if rect.isEmpty() or not rect.contains(pos):
            return None
        ih, iw = self._img_shape
        ix = (pos.x() - rect.x()) / rect.width() * iw
        iy = (pos.y() - rect.y()) / rect.height() * ih
        return ix, iy

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0d1117"))
        if self._pixmap is None or self._pixmap.isNull():
            p.setPen(QColor("#94a3b8"))
            p.drawText(self.rect(), Qt.AlignCenter, "No CellSift heatmap loaded.")
            return

        rect = self._compute_display_rect()
        self._display_rect = rect
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.drawPixmap(rect.toRect(), self._pixmap)

        if self._show_scores and self._patches_df is not None and self._patches_df.height > 0:
            ih, iw = self._img_shape
            sx = rect.width() / max(iw, 1)
            sy = rect.height() / max(ih, 1)
            # Only draw text if each cell is large enough to remain legible
            sample_ps = float(self._patches_df["patch_size"][0]) if "patch_size" in self._patches_df.columns else 224.0
            cell_px = min(sample_ps * sx, sample_ps * sy)
            if cell_px >= 24.0:
                font = QFont()
                font.setPixelSize(max(8, min(12, int(cell_px * 0.24))))
                font.setBold(True)
                p.setFont(font)
                for rec in self._patches_df.iter_rows(named=True):
                    x0 = rect.x() + float(rec["x"]) * sx
                    y0 = rect.y() + float(rec["y"]) * sy
                    ps = float(rec.get("patch_size", 224))
                    w_box = ps * sx
                    h_box = ps * sy
                    sc = rec.get("cellsift_score")
                    txt = f"{float(sc):.2f}" if (sc is not None and np.isfinite(float(sc))) else "—"
                    t_rect = QRect(int(x0), int(y0), max(1, int(w_box)), max(1, int(h_box)))
                    # Subtle dark halo for legibility over bright/colored backgrounds
                    p.setPen(QColor(0, 0, 0, 210))
                    p.drawText(t_rect.translated(1, 1), Qt.AlignCenter, txt)
                    p.setPen(QColor(255, 255, 255, 235))
                    p.drawText(t_rect, Qt.AlignCenter, txt)

        # Crisp white/cyan frame around selected/hovered cell in screen coordinates
        if self._patches_df is not None and (self._selected_id is not None or self._hovered_id is not None):
            ih, iw = self._img_shape
            sx = rect.width() / max(iw, 1)
            sy = rect.height() / max(ih, 1)
            for pid, color, width in (
                (self._hovered_id, QColor("#38bdf8"), 2),
                (self._selected_id, QColor("#ffffff"), 3),
            ):
                if pid is None:
                    continue
                for rec in self._patches_df.iter_rows(named=True):
                    if int(rec["patch_id"]) == int(pid):
                        x0 = rect.x() + float(rec["x"]) * sx
                        y0 = rect.y() + float(rec["y"]) * sy
                        ps = float(rec.get("patch_size", 224))
                        p.setPen(QPen(color, width))
                        p.setBrush(Qt.NoBrush)
                        p.drawRect(QRectF(x0, y0, ps * sx, ps * sy))
                        break

    def mouseMoveEvent(self, event: Any) -> None:
        pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
        xy = self.widget_to_image_xy(pos)
        hit = hit_test_patch(self._patches_df, xy[0], xy[1]) if xy is not None else None
        new_id = int(hit["patch_id"]) if hit is not None else None
        if new_id != self._hovered_id:
            self._hovered_id = new_id
            self.patch_hovered.emit(hit)
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hovered_id is not None:
            self._hovered_id = None
            self.patch_hovered.emit(None)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.LeftButton:
            pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
            xy = self.widget_to_image_xy(pos)
            if xy is not None:
                hit = hit_test_patch(self._patches_df, xy[0], xy[1])
                if hit is not None:
                    self._selected_id = int(hit["patch_id"])
                    self.patch_clicked.emit(hit)
                    self.update()
        super().mousePressEvent(event)


class _CropTileWidget(QFrame):
    """Single square crop display card (channel title + aspect-preserved image)."""

    def __init__(self, title: str, accent_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PatchCropCard")
        self.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 5, 6, 6)
        lay.setSpacing(4)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(f"color: {accent_hex}; font-weight: 600; font-size: 11px;")
        lay.addWidget(self.title_label)

        self.image_label = QLabel("—")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(160, 160)
        self.image_label.setStyleSheet("background-color: #0b0f14; border-radius: 4px;")
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.image_label, 1)
        self._pixmap: QPixmap | None = None

    def set_array(self, arr: np.ndarray, *, tint_rgb: tuple[int, int, int] | None = None) -> None:
        self._pixmap = _u8_to_qpixmap(arr, tint_rgb=tint_rgb)
        self._refresh_pixmap()

    def _refresh_pixmap(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        side = max(140, min(self.image_label.width(), self.image_label.height()))
        self.image_label.setPixmap(
            self._pixmap.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._refresh_pixmap()


class CellSiftPatchInspector(QDialog):
    """Non-modal interactive CellSift v5 Patch Heatmap & 4-channel Crop Inspector.

    Left pane displays the Brightfield base image overlaid with a semi-transparent
    ``224x224`` quality score heatmap (Green=HIGH, Yellow=MID, Red=LOW). Clicking
    any patch cell immediately displays its ``Bright | AF594 | DAPI | Edge`` quad
    (or ``Bright | Edge`` in single-channel mode), exact score/tier/Gate-1 details,
    and offers one-click zoom/locate on the main Napari canvas.
    """

    locate_patch_requested = Signal(int, int, int, int)  # (y0, y1, x0, x1)
    patch_selected = Signal(dict)
    thresholds_changed = Signal(float, float)
    apply_thresholds_requested = Signal(float, float)
    channel_mapping_rescore_requested = Signal(dict)  # {"bright": str, "nilered": str|None, "dapi": str|None}

    def __init__(
        self,
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("CellSiftPatchInspector")
        self.setWindowTitle("momia3 · CellSift Patch Score Heatmap")
        self.setModal(False)
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowMinMaxButtonsHint
            | Qt.WindowCloseButtonHint
        )
        self.resize(self.tokens.px(1220), self.tokens.px(780))
        self.setStyleSheet(build_stylesheet(self.tokens))

        self._bright: np.ndarray | None = None
        self._nilered: np.ndarray | None = None
        self._dapi: np.ndarray | None = None
        self._base_rgb: np.ndarray | None = None
        self._norm_r: np.ndarray | None = None
        self._norm_g: np.ndarray | None = None
        self._norm_b: np.ndarray | None = None
        self._patches_df: pl.DataFrame | None = None
        self._summary: dict[str, Any] = {}
        self._threshold_high: float = 0.30
        self._threshold_low: float = 0.60
        self._filter_mode: str = "keep_high_mid"
        self._title_prefix: str = ""
        self._available_channels: list[str] = []
        self._channel_map: dict[str, str | None] = {"bright": None, "nilered": None, "dapi": None}
        self._selected_patch: dict[str, Any] | None = None
        self._hovered_patch_id: int | None = None
        self._last_quad: dict[str, np.ndarray] = {}
        self._syncing_thresholds: bool = False

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # Top summary & display control strip
        top = QFrame()
        top.setProperty("role", "strip")
        tl = QHBoxLayout(top)
        tl.setContentsMargins(10, 6, 10, 6)
        tl.setSpacing(10)

        self.summary_label = QLabel("No CellSift result loaded.")
        self.summary_label.setProperty("role", "title")
        tl.addWidget(self.summary_label, 1)

        tl.addWidget(QLabel("Opacity"))
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setObjectName("HeatmapOpacitySlider")
        self.opacity_slider.setRange(0, 90)
        self.opacity_slider.setValue(45)
        self.opacity_slider.setFixedWidth(96)
        self.opacity_slider.valueChanged.connect(self._on_display_controls_changed)
        tl.addWidget(self.opacity_slider)

        self.opacity_value_label = QLabel("45%")
        self.opacity_value_label.setFixedWidth(32)
        tl.addWidget(self.opacity_value_label)

        self.show_scores_check = QCheckBox("Scores")
        self.show_scores_check.setObjectName("ShowScoresCheck")
        self.show_scores_check.setChecked(True)
        self.show_scores_check.toggled.connect(self._on_display_controls_changed)
        tl.addWidget(self.show_scores_check)

        self.show_grid_check = QCheckBox("Grid")
        self.show_grid_check.setObjectName("ShowGridCheck")
        self.show_grid_check.setChecked(True)
        self.show_grid_check.toggled.connect(self._on_display_controls_changed)
        tl.addWidget(self.show_grid_check)

        root.addWidget(top)

        # Live threshold tuning + workflow apply + explicit patch export strip
        thresh_bar = QFrame()
        thresh_bar.setProperty("role", "strip")
        th_l = QHBoxLayout(thresh_bar)
        th_l.setContentsMargins(10, 5, 10, 5)
        th_l.setSpacing(8)

        lbl_hi = QLabel("HIGH <")
        lbl_hi.setStyleSheet(f"color: {_TIER_HEX['HIGH']}; font-weight: 600;")
        th_l.addWidget(lbl_hi)

        self.threshold_high_slider = QSlider(Qt.Horizontal)
        self.threshold_high_slider.setObjectName("ThresholdHighSlider")
        self.threshold_high_slider.setRange(0, 100)
        self.threshold_high_slider.setValue(30)
        self.threshold_high_slider.setFixedWidth(95)
        self.threshold_high_slider.valueChanged.connect(self._on_threshold_high_slider)
        th_l.addWidget(self.threshold_high_slider)

        self.threshold_high_spin = QDoubleSpinBox()
        self.threshold_high_spin.setObjectName("ThresholdHighSpin")
        self.threshold_high_spin.setRange(0.0, 1.0)
        self.threshold_high_spin.setSingleStep(0.02)
        self.threshold_high_spin.setDecimals(2)
        self.threshold_high_spin.setValue(0.30)
        self.threshold_high_spin.setFixedWidth(64)
        self.threshold_high_spin.valueChanged.connect(self._on_threshold_high_spin)
        th_l.addWidget(self.threshold_high_spin)

        lbl_lo = QLabel("LOW ≥")
        lbl_lo.setStyleSheet(f"color: {_TIER_HEX['LOW']}; font-weight: 600;")
        th_l.addWidget(lbl_lo)

        self.threshold_low_slider = QSlider(Qt.Horizontal)
        self.threshold_low_slider.setObjectName("ThresholdLowSlider")
        self.threshold_low_slider.setRange(0, 100)
        self.threshold_low_slider.setValue(60)
        self.threshold_low_slider.setFixedWidth(95)
        self.threshold_low_slider.valueChanged.connect(self._on_threshold_low_slider)
        th_l.addWidget(self.threshold_low_slider)

        self.threshold_low_spin = QDoubleSpinBox()
        self.threshold_low_spin.setObjectName("ThresholdLowSpin")
        self.threshold_low_spin.setRange(0.0, 1.0)
        self.threshold_low_spin.setSingleStep(0.02)
        self.threshold_low_spin.setDecimals(2)
        self.threshold_low_spin.setValue(0.60)
        self.threshold_low_spin.setFixedWidth(64)
        self.threshold_low_spin.valueChanged.connect(self._on_threshold_low_spin)
        th_l.addWidget(self.threshold_low_spin)

        self.pass_rate_badge = QLabel("Pass —")
        self.pass_rate_badge.setObjectName("PassRateBadge")
        self.pass_rate_badge.setProperty("role", "chip")
        th_l.addWidget(self.pass_rate_badge)

        th_l.addStretch(1)

        self.apply_thresholds_button = QPushButton("Apply Thresholds to Workflow")
        self.apply_thresholds_button.setObjectName("ApplyThresholdsButton")
        self.apply_thresholds_button.setProperty("variant", "primary")
        self.apply_thresholds_button.setToolTip(
            "Write current threshold_high and threshold_low into the Workflow DAG's segment.cellsift_filter node"
        )
        self.apply_thresholds_button.clicked.connect(self._on_apply_thresholds_clicked)
        th_l.addWidget(self.apply_thresholds_button)

        self.export_patches_button = QPushButton("Export Patches…")
        self.export_patches_button.setObjectName("ExportPatchesButton")
        self.export_patches_button.setToolTip(
            "Explicitly export selected or filtered 224×224 patch PNGs + CSV manifest to a chosen folder"
        )
        self.export_patches_button.clicked.connect(self._on_export_patches_clicked)
        th_l.addWidget(self.export_patches_button)

        root.addWidget(thresh_bar)

        # Channel semantic mapping strip (<3 zero-fill / >3 selective mapping)
        self.channel_map_bar = QFrame()
        self.channel_map_bar.setObjectName("ChannelMapStrip")
        self.channel_map_bar.setProperty("role", "strip")
        cm_l = QHBoxLayout(self.channel_map_bar)
        cm_l.setContentsMargins(10, 5, 10, 5)
        cm_l.setSpacing(8)

        cm_l.addWidget(QLabel("Bright/Phase:"))
        self.bright_channel_combo = QComboBox()
        self.bright_channel_combo.setObjectName("ChannelMapBrightCombo")
        self.bright_channel_combo.setMinimumWidth(110)
        cm_l.addWidget(self.bright_channel_combo)

        cm_l.addWidget(QLabel("Membrane/AF594:"))
        self.nilered_channel_combo = QComboBox()
        self.nilered_channel_combo.setObjectName("ChannelMapNileredCombo")
        self.nilered_channel_combo.setMinimumWidth(120)
        cm_l.addWidget(self.nilered_channel_combo)

        cm_l.addWidget(QLabel("DNA/DAPI:"))
        self.dapi_channel_combo = QComboBox()
        self.dapi_channel_combo.setObjectName("ChannelMapDapiCombo")
        self.dapi_channel_combo.setMinimumWidth(120)
        cm_l.addWidget(self.dapi_channel_combo)

        for _cb in (
            self.bright_channel_combo,
            self.nilered_channel_combo,
            self.dapi_channel_combo,
        ):
            _cb.currentIndexChanged.connect(lambda _i=0: self._update_channel_status_banner())

        self.rescore_channels_button = QPushButton("Re-score")
        self.rescore_channels_button.setObjectName("RescoreChannelsButton")
        self.rescore_channels_button.setToolTip(
            "Re-run CellSift v5 scoring using the selected channel mapping"
        )
        self.rescore_channels_button.clicked.connect(self._on_rescore_channels_clicked)
        cm_l.addWidget(self.rescore_channels_button)

        self.channel_status_banner = QLabel("")
        self.channel_status_banner.setObjectName("ChannelStatusBanner")
        self.channel_status_banner.setWordWrap(False)
        cm_l.addWidget(self.channel_status_banner, 1)

        root.addWidget(self.channel_map_bar)

        # Main splitter: Left = full-frame heatmap, Right = selected patch quad + details
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left pane
        left_host = QWidget()
        ll = QVBoxLayout(left_host)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(4)

        self.heatmap_canvas = _HeatmapCanvas(left_host)
        self.heatmap_canvas.patch_hovered.connect(self._on_patch_hovered)
        self.heatmap_canvas.patch_clicked.connect(self._on_patch_clicked)
        ll.addWidget(self.heatmap_canvas, 1)

        legend_row = QHBoxLayout()
        legend_row.setSpacing(12)
        self._legend_labels: dict[str, QLabel] = {}
        for tier, txt in (
            ("HIGH", "● HIGH (< 0.30)"),
            ("MID", "● MID (0.30–0.60)"),
            ("LOW", "● LOW (≥ 0.60)"),
        ):
            lbl = QLabel(txt)
            lbl.setStyleSheet(f"color: {_TIER_HEX[tier]}; font-weight: 600; font-size: 11px;")
            legend_row.addWidget(lbl)
            self._legend_labels[tier] = lbl
        legend_row.addStretch(1)
        self.hover_label = QLabel("Hover or click any patch tile to inspect")
        self.hover_label.setProperty("role", "dim")
        legend_row.addWidget(self.hover_label)
        ll.addLayout(legend_row)
        splitter.addWidget(left_host)

        # Right pane
        right_host = QFrame()
        right_host.setProperty("role", "panel")
        right_host.setMinimumWidth(self.tokens.px(420))
        rl = QVBoxLayout(right_host)
        rl.setContentsMargins(10, 10, 10, 10)
        rl.setSpacing(8)

        hdr = QHBoxLayout()
        self.patch_title_label = QLabel("Patch Inspector")
        self.patch_title_label.setProperty("role", "title")
        hdr.addWidget(self.patch_title_label, 1)

        self.tier_badge = QLabel("—")
        self.tier_badge.setObjectName("PatchTierBadge")
        self.tier_badge.setAlignment(Qt.AlignCenter)
        self.tier_badge.setMinimumWidth(64)
        self.tier_badge.setStyleSheet(
            "padding: 2px 8px; border-radius: 10px; font-weight: 700; background: #334155; color: #f8fafc;"
        )
        hdr.addWidget(self.tier_badge)
        rl.addLayout(hdr)

        self.channel_mode_label = QLabel("4-Channel View: Bright | AF594 | DAPI | Edge(Laplacian)")
        self.channel_mode_label.setProperty("role", "dim")
        rl.addWidget(self.channel_mode_label)

        # 2x2 quad grid
        grid = QGridLayout()
        grid.setSpacing(8)
        self.tile_bright = _CropTileWidget("Bright (Phase / BF)", "#e2e8f0")
        self.tile_af594 = _CropTileWidget("AF594 (Membrane / NileRed)", "#fb7185")
        self.tile_dapi = _CropTileWidget("DAPI (Nucleoid)", "#60a5fa")
        self.tile_edge = _CropTileWidget("Edge (Laplacian 3×3)", "#34d399")
        grid.addWidget(self.tile_bright, 0, 0)
        grid.addWidget(self.tile_af594, 0, 1)
        grid.addWidget(self.tile_dapi, 1, 0)
        grid.addWidget(self.tile_edge, 1, 1)
        rl.addLayout(grid, 1)

        # Metadata details card
        meta_card = QFrame()
        meta_card.setObjectName("QuickTuneCard")
        ml = QGridLayout(meta_card)
        ml.setContentsMargins(10, 8, 10, 8)
        ml.setHorizontalSpacing(14)
        ml.setVerticalSpacing(4)

        self._meta_vals: dict[str, QLabel] = {}
        for idx, (key, caption) in enumerate(
            (
                ("score", "Defect Score"),
                ("tier", "Quality Tier"),
                ("gate1", "Gate-1 Bouncer"),
                ("coords", "Pixel Bounds"),
                ("grid_rc", "Grid (row, col)"),
            )
        ):
            k_lbl = QLabel(caption)
            k_lbl.setProperty("role", "dim")
            v_lbl = QLabel("—")
            v_lbl.setStyleSheet("font-weight: 600;")
            ml.addWidget(k_lbl, idx, 0)
            ml.addWidget(v_lbl, idx, 1)
            self._meta_vals[key] = v_lbl
        rl.addWidget(meta_card)

        btn_row = QHBoxLayout()
        self.locate_button = QPushButton("Locate & Zoom in Main Canvas")
        self.locate_button.setObjectName("LocatePatchButton")
        self.locate_button.setProperty("variant", "primary")
        self.locate_button.setEnabled(False)
        self.locate_button.setToolTip("Center and zoom the main Napari viewport onto the selected patch")
        self.locate_button.clicked.connect(self._on_locate_clicked)
        btn_row.addWidget(self.locate_button, 1)
        rl.addLayout(btn_row)

        splitter.addWidget(right_host)
        splitter.setSizes([self.tokens.px(680), self.tokens.px(460)])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

    def set_data(
        self,
        *,
        bright: np.ndarray,
        patches_df: pl.DataFrame,
        nilered: np.ndarray | None = None,
        dapi: np.ndarray | None = None,
        summary: Mapping[str, Any] | None = None,
        threshold_high: float = 0.30,
        threshold_low: float = 0.60,
        filter_mode: str = "keep_high_mid",
        title: str = "",
        available_channels: Sequence[str] | None = None,
        channel_map: Mapping[str, str | None] | None = None,
    ) -> None:
        """Load a scored frame + patch table into the inspector and select the first patch."""
        self._bright = np.asarray(bright)
        self._nilered = None if nilered is None else np.asarray(nilered)
        self._dapi = None if dapi is None else np.asarray(dapi)
        self._summary = dict(summary or {})
        self._threshold_high = float(threshold_high)
        self._threshold_low = max(self._threshold_high, float(threshold_low))
        self._filter_mode = str(filter_mode or "keep_high_mid")
        self._title_prefix = str(title or "")
        self._hovered_patch_id = None

        # Sync threshold sliders & spinboxes without triggering redundant redraws
        self._sync_threshold_widgets(self._threshold_high, self._threshold_low)

        # Populate channel mapping dropdowns & <3 / >3 channel status banner
        avail = [str(c) for c in (available_channels or ())]
        if not avail:
            avail = ["Bright"]
            if self._nilered is not None:
                avail.append("AF594")
            if self._dapi is not None:
                avail.append("DAPI")
        self._available_channels = avail
        resolved_map = {
            "bright": (channel_map or {}).get("bright") or avail[0],
            "nilered": (channel_map or {}).get("nilered") if channel_map is not None else ("AF594" if self._nilered is not None else None),
            "dapi": (channel_map or {}).get("dapi") if channel_map is not None else ("DAPI" if self._dapi is not None else None),
        }
        self._channel_map = resolved_map
        self._populate_channel_combos(avail, resolved_map)

        # Precompute display base & CellSift normalized channels once per frame
        g_disp = _display_u8(self._bright)
        self._base_rgb = np.stack([g_disp, g_disp, g_disp], axis=-1)
        self._norm_g = robust_normalize(self._bright)
        self._norm_r = robust_normalize(self._nilered) if self._nilered is not None else None
        self._norm_b = robust_normalize(self._dapi) if self._dapi is not None else None

        # Channel availability layout (auto-degrade to Bright + Edge in single-channel mode)
        has_r = self._nilered is not None
        has_b = self._dapi is not None
        self.tile_af594.setVisible(has_r)
        self.tile_dapi.setVisible(has_b)
        if not has_r and not has_b:
            self.channel_mode_label.setText("Single-Channel Mode: Bright | Edge(Laplacian)")
        else:
            shown = ["Bright"] + (["AF594"] if has_r else []) + (["DAPI"] if has_b else []) + ["Edge(Laplacian)"]
            self.channel_mode_label.setText(" · ".join(shown))

        # Reclassify tiers consistently with active thresholds
        reclassified, stats = reclassify_patches_df(
            patches_df,
            self._threshold_high,
            self._threshold_low,
            filter_mode=self._filter_mode,
        )
        self._patches_df = reclassified
        self._summary.update(stats)
        self._refresh_summary_and_legend()

        if self._title_prefix:
            self.setWindowTitle(f"momia3 · CellSift Patch Heatmap — {self._title_prefix}")

        # Auto-select first HIGH patch if any, else patch 0
        first_rec: dict[str, Any] | None = None
        n_p = int(self._patches_df.height) if self._patches_df is not None else 0
        if n_p > 0:
            hi_rows = self._patches_df.filter(pl.col("cellsift_tier") == "HIGH")
            first_rec = hi_rows.row(0, named=True) if hi_rows.height > 0 else self._patches_df.row(0, named=True)
        self._selected_patch = first_rec
        self._redraw_heatmap()
        if first_rec is not None:
            self.select_patch_record(first_rec)

    def _populate_channel_combos(
        self, available: Sequence[str], cmap: Mapping[str, str | None]
    ) -> None:
        for combo in (self.bright_channel_combo, self.nilered_channel_combo, self.dapi_channel_combo):
            combo.blockSignals(True)
            combo.clear()

        for ch in available:
            self.bright_channel_combo.addItem(ch, ch)
        b_target = cmap.get("bright")
        if b_target:
            idx = self.bright_channel_combo.findData(b_target)
            if idx >= 0:
                self.bright_channel_combo.setCurrentIndex(idx)

        for combo, key in (
            (self.nilered_channel_combo, "nilered"),
            (self.dapi_channel_combo, "dapi"),
        ):
            combo.addItem("None (Zero-fill)", None)
            for ch in available:
                combo.addItem(ch, ch)
            target = cmap.get(key)
            idx = combo.findData(target) if target is not None else 0
            combo.setCurrentIndex(idx if idx >= 0 else 0)

        for combo in (self.bright_channel_combo, self.nilered_channel_combo, self.dapi_channel_combo):
            combo.blockSignals(False)

        self._update_channel_status_banner()

    def current_channel_mapping(self) -> dict[str, str | None]:
        """Return currently selected semantic channel mapping from the top dropdowns."""
        return {
            "bright": self.bright_channel_combo.currentData(),
            "nilered": self.nilered_channel_combo.currentData(),
            "dapi": self.dapi_channel_combo.currentData(),
        }

    def _update_channel_status_banner(self) -> None:
        cmap = self.current_channel_mapping()
        missing: list[str] = []
        if cmap.get("nilered") is None:
            missing.append("Membrane/AF594")
        if cmap.get("dapi") is None:
            missing.append("DNA/DAPI")
        used = {v for v in cmap.values() if v is not None}
        extras = [ch for ch in self._available_channels if ch not in used]

        parts: list[str] = []
        if missing:
            parts.append(f"⚠ Missing {', '.join(missing)} → zero-filled")
        if extras:
            parts.append(f"ℹ {len(extras)} extra ch ({', '.join(extras)}) preserved for measurement")
        if not parts:
            self.channel_status_banner.setText("✓ 3-channel RGB + Laplacian active")
            self.channel_status_banner.setStyleSheet("color: #34d399; font-size: 11px;")
        elif missing:
            self.channel_status_banner.setText(" · ".join(parts))
            self.channel_status_banner.setStyleSheet("color: #fbbf24; font-weight: 600; font-size: 11px;")
        else:
            self.channel_status_banner.setText(" · ".join(parts))
            self.channel_status_banner.setStyleSheet("color: #38bdf8; font-size: 11px;")

    def _sync_threshold_widgets(self, th_high: float, th_low: float) -> None:
        self._syncing_thresholds = True
        try:
            self.threshold_high_spin.setValue(float(th_high))
            self.threshold_high_slider.setValue(int(round(float(th_high) * 100)))
            self.threshold_low_spin.setValue(float(th_low))
            self.threshold_low_slider.setValue(int(round(float(th_low) * 100)))
        finally:
            self._syncing_thresholds = False

    def set_thresholds(self, threshold_high: float, threshold_low: float) -> None:
        """Update HIGH/LOW cutoffs and re-render heatmap + stats in-memory (no inference)."""
        th_hi = float(np.clip(threshold_high, 0.0, 1.0))
        th_lo = float(np.clip(threshold_low, th_hi, 1.0))
        self._threshold_high = th_hi
        self._threshold_low = th_lo
        self._sync_threshold_widgets(th_hi, th_lo)

        if self._patches_df is not None and self._patches_df.height > 0:
            reclassified, stats = reclassify_patches_df(
                self._patches_df,
                th_hi,
                th_lo,
                filter_mode=self._filter_mode,
            )
            self._patches_df = reclassified
            self._summary.update(stats)
            self._refresh_summary_and_legend()
            if self._selected_patch is not None:
                sel_pid = int(self._selected_patch["patch_id"])
                hit = self._patches_df.filter(pl.col("patch_id") == sel_pid)
                if hit.height > 0:
                    rec = hit.row(0, named=True)
                    self._selected_patch = dict(rec)
                    self._update_selected_tier_labels(rec)
            self._redraw_heatmap()
        else:
            self._refresh_summary_and_legend()
        self.thresholds_changed.emit(th_hi, th_lo)

    def _refresh_summary_and_legend(self) -> None:
        self._legend_labels["HIGH"].setText(f"● HIGH (< {self._threshold_high:.2f})")
        self._legend_labels["MID"].setText(f"● MID ({self._threshold_high:.2f}–{self._threshold_low:.2f})")
        self._legend_labels["LOW"].setText(f"● LOW (≥ {self._threshold_low:.2f})")

        n_p = int(self._patches_df.height) if self._patches_df is not None else 0
        if n_p == 0:
            self.pass_rate_badge.setText("Pass —")
            return
        n_hi = int(self._summary.get("n_high", 0))
        n_mid = int(self._summary.get("n_mid", 0))
        n_lo = int(self._summary.get("n_low", 0))
        n_acc = int(self._summary.get("n_accepted", n_hi + n_mid))
        mean_sc = self._summary.get("mean_score")
        prefix = f"{self._title_prefix} · " if self._title_prefix else ""
        sc_txt = f"Mean {float(mean_sc):.3f}" if (mean_sc is not None and np.isfinite(float(mean_sc))) else "Mean —"
        self.summary_label.setText(
            f"{prefix}{n_p} patches · HIGH {n_hi} ({n_hi/max(1,n_p)*100:.0f}%) · "
            f"MID {n_mid} ({n_mid/max(1,n_p)*100:.0f}%) · LOW {n_lo} ({n_lo/max(1,n_p)*100:.0f}%) · {sc_txt}"
        )
        self.pass_rate_badge.setText(f"Pass {n_acc}/{n_p} ({n_acc/max(1,n_p)*100:.1f}%)")

    def _on_threshold_high_slider(self, val: int) -> None:
        if self._syncing_thresholds:
            return
        th_hi = val / 100.0
        th_lo = max(th_hi, self._threshold_low)
        self.set_thresholds(th_hi, th_lo)

    def _on_threshold_high_spin(self, val: float) -> None:
        if self._syncing_thresholds:
            return
        th_hi = float(val)
        th_lo = max(th_hi, self._threshold_low)
        self.set_thresholds(th_hi, th_lo)

    def _on_threshold_low_slider(self, val: int) -> None:
        if self._syncing_thresholds:
            return
        th_lo = val / 100.0
        th_hi = min(self._threshold_high, th_lo)
        self.set_thresholds(th_hi, th_lo)

    def _on_threshold_low_spin(self, val: float) -> None:
        if self._syncing_thresholds:
            return
        th_lo = float(val)
        th_hi = min(self._threshold_high, th_lo)
        self.set_thresholds(th_hi, th_lo)

    def _on_apply_thresholds_clicked(self) -> None:
        self.apply_thresholds_requested.emit(self._threshold_high, self._threshold_low)

    def _on_rescore_channels_clicked(self) -> None:
        self._update_channel_status_banner()
        self.channel_mapping_rescore_requested.emit(self.current_channel_mapping())

    def export_patches(
        self,
        output_dir: str | Path,
        *,
        tiers: Sequence[str] = ("HIGH", "MID", "LOW"),
        selected_only: bool = False,
    ) -> dict[str, Any]:
        """Explicitly export selected or tier-filtered ``224×224`` patch PNGs + CSV manifest."""
        from PIL import Image

        if self._bright is None or self._patches_df is None or self._patches_df.height == 0:
            raise ValueError("No scored patches loaded to export.")

        out_path = Path(output_dir).expanduser().resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        want_tiers = {str(t).upper() for t in tiers}

        if selected_only:
            if self._selected_patch is None:
                raise ValueError("No patch is currently selected.")
            targets = [dict(self._selected_patch)]
        else:
            targets = [
                dict(r)
                for r in self._patches_df.iter_rows(named=True)
                if _patch_tier_from_record(r, self._threshold_high, self._threshold_low) in want_tiers
            ]

        manifest_rows: list[dict[str, Any]] = []
        for rec in targets:
            pid = int(rec["patch_id"])
            row_i = int(rec.get("row", 0))
            col_i = int(rec.get("col", 0))
            x0 = int(rec["x"])
            y0 = int(rec["y"])
            ps = int(rec.get("patch_size", 224))
            tier = _patch_tier_from_record(rec, self._threshold_high, self._threshold_low)

            quad = crop_patch_quad(
                self._bright,
                x=x0,
                y=y0,
                patch_size=ps,
                nilered=self._nilered,
                dapi=self._dapi,
                norm_r=self._norm_r,
                norm_g=self._norm_g,
                norm_b=self._norm_b,
            )
            stem = f"patch_{pid:04d}_r{row_i:02d}_c{col_i:02d}_{tier}"
            saved_files: dict[str, str] = {}
            for ch_key, arr in quad.items():
                fname = f"{stem}_{ch_key}.png"
                Image.fromarray(arr).save(out_path / fname)
                saved_files[ch_key] = fname

            # Also save merged 3-channel RGB preview matching CellSift input channels
            zeros = np.zeros((ps, ps), dtype=np.uint8)
            rgb_arr = np.stack(
                [quad.get("AF594", zeros), quad["Bright"], quad.get("DAPI", zeros)],
                axis=-1,
            )
            rgb_name = f"{stem}_RGB.png"
            Image.fromarray(rgb_arr).save(out_path / rgb_name)

            manifest_rows.append(
                {
                    "patch_id": pid,
                    "row": row_i,
                    "col": col_i,
                    "x": x0,
                    "y": y0,
                    "patch_size": ps,
                    "gate1_status": str(rec.get("gate1_status", "")),
                    "cellsift_score": float(rec.get("cellsift_score", float("nan"))),
                    "cellsift_tier": tier,
                    "cellsift_accepted": bool(rec.get("cellsift_accepted", False)),
                    "threshold_high": float(self._threshold_high),
                    "threshold_low": float(self._threshold_low),
                    "bright_file": saved_files.get("Bright", ""),
                    "af594_file": saved_files.get("AF594", ""),
                    "dapi_file": saved_files.get("DAPI", ""),
                    "edge_file": saved_files.get("Edge", ""),
                    "rgb_file": rgb_name,
                }
            )

        csv_path = out_path / "patches_export.csv"
        pl.DataFrame(manifest_rows).write_csv(csv_path) if manifest_rows else pl.DataFrame(
            schema={
                "patch_id": pl.Int32,
                "row": pl.Int32,
                "col": pl.Int32,
                "x": pl.Int32,
                "y": pl.Int32,
                "patch_size": pl.Int32,
                "gate1_status": pl.Utf8,
                "cellsift_score": pl.Float32,
                "cellsift_tier": pl.Utf8,
                "cellsift_accepted": pl.Boolean,
                "threshold_high": pl.Float32,
                "threshold_low": pl.Float32,
                "bright_file": pl.Utf8,
                "af594_file": pl.Utf8,
                "dapi_file": pl.Utf8,
                "edge_file": pl.Utf8,
                "rgb_file": pl.Utf8,
            }
        ).write_csv(csv_path)
        return {
            "output_dir": str(out_path),
            "csv_path": str(csv_path),
            "n_exported": len(manifest_rows),
        }

    def _on_export_patches_clicked(self) -> None:
        if self._bright is None or self._patches_df is None or self._patches_df.height == 0:
            QMessageBox.information(self, "Export Patches", "No scored patches available to export.")
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("Export CellSift Patches")
        dlg.setStyleSheet(build_stylesheet(self.tokens))
        lay = QVBoxLayout(dlg)
        lay.setSpacing(8)

        cb_sel = QCheckBox("Export currently selected patch only")
        cb_sel.setChecked(False)
        lay.addWidget(cb_sel)

        tier_row = QHBoxLayout()
        cb_hi = QCheckBox("HIGH")
        cb_hi.setChecked(True)
        cb_mid = QCheckBox("MID")
        cb_mid.setChecked(True)
        cb_lo = QCheckBox("LOW")
        cb_lo.setChecked(False)
        for cb in (cb_hi, cb_mid, cb_lo):
            tier_row.addWidget(cb)
        lay.addLayout(tier_row)

        cb_sel.toggled.connect(
            lambda checked: [cb.setEnabled(not checked) for cb in (cb_hi, cb_mid, cb_lo)]
        )

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        if dlg.exec() != QDialog.Accepted:
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose Patch Export Folder")
        if not folder:
            return

        tiers = [
            name
            for name, cb in (("HIGH", cb_hi), ("MID", cb_mid), ("LOW", cb_lo))
            if cb.isChecked()
        ]
        try:
            res = self.export_patches(
                folder,
                tiers=tiers,
                selected_only=cb_sel.isChecked(),
            )
            QMessageBox.information(
                self,
                "Patches Exported",
                f"Exported {res['n_exported']} patch(es) and manifest to:\n{res['csv_path']}",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))

    def _update_selected_tier_labels(self, rec: Mapping[str, Any]) -> None:
        tier = _patch_tier_from_record(rec, self._threshold_high, self._threshold_low)
        self.tier_badge.setText(tier)
        fg_col = "#090d12" if tier == "MID" else "#ffffff"
        self.tier_badge.setStyleSheet(
            f"padding: 2px 10px; border-radius: 10px; font-weight: 700; "
            f"background: {_TIER_HEX[tier]}; color: {fg_col};"
        )
        self._meta_vals["tier"].setText(
            f"{tier}  (H < {self._threshold_high:.2f} · M < {self._threshold_low:.2f})"
        )

    def select_patch_by_id(self, patch_id: int) -> dict[str, Any] | None:
        """Programmatically select a patch by ``patch_id`` and refresh quad crops."""
        if self._patches_df is None or self._patches_df.height == 0:
            return None
        hit = self._patches_df.filter(pl.col("patch_id") == int(patch_id))
        if hit.height == 0:
            return None
        rec = hit.row(0, named=True)
        self.select_patch_record(rec)
        return rec

    def select_patch_at(self, img_x: float, img_y: float) -> dict[str, Any] | None:
        """Select the patch covering image coordinate ``(img_x, img_y)``."""
        hit = hit_test_patch(self._patches_df, img_x, img_y)
        if hit is not None:
            self.select_patch_record(hit)
        return hit

    def select_patch_record(self, rec: Mapping[str, Any]) -> None:
        """Update right-side quad viewer & metadata panel for the selected patch record."""
        if self._bright is None:
            return
        self._selected_patch = dict(rec)
        pid = int(rec["patch_id"])
        x0 = int(rec["x"])
        y0 = int(rec["y"])
        ps = int(rec.get("patch_size", 224))
        h, w = self._bright.shape[:2]
        y1 = min(h, y0 + ps)
        x1 = min(w, x0 + ps)
        tier = _patch_tier_from_record(rec, self._threshold_high, self._threshold_low)
        sc = rec.get("cellsift_score")
        g1 = str(rec.get("gate1_status", "Disabled"))
        dog = rec.get("gate1_dog_edge")

        quad = crop_patch_quad(
            self._bright,
            x=x0,
            y=y0,
            patch_size=ps,
            nilered=self._nilered,
            dapi=self._dapi,
            norm_r=self._norm_r,
            norm_g=self._norm_g,
            norm_b=self._norm_b,
        )
        self._last_quad = quad
        self.tile_bright.set_array(quad["Bright"])
        if "AF594" in quad:
            self.tile_af594.set_array(quad["AF594"], tint_rgb=(255, 110, 130))
        if "DAPI" in quad:
            self.tile_dapi.set_array(quad["DAPI"], tint_rgb=(110, 175, 255))
        self.tile_edge.set_array(quad["Edge"])

        self.patch_title_label.setText(f"Patch #{pid}")
        self.tier_badge.setText(tier)
        fg_col = "#090d12" if tier == "MID" else "#ffffff"
        self.tier_badge.setStyleSheet(
            f"padding: 2px 10px; border-radius: 10px; font-weight: 700; "
            f"background: {_TIER_HEX[tier]}; color: {fg_col};"
        )
        self._meta_vals["score"].setText(
            f"{float(sc):.4f}" if (sc is not None and np.isfinite(float(sc))) else "—"
        )
        self._meta_vals["tier"].setText(
            f"{tier}  (H < {self._threshold_high:.2f} · M < {self._threshold_low:.2f})"
        )
        g1_txt = f"{g1} (DoG={float(dog):.2f})" if (dog is not None and np.isfinite(float(dog))) else g1
        self._meta_vals["gate1"].setText(g1_txt)
        self._meta_vals["coords"].setText(f"y=[{y0}:{y1}], x=[{x0}:{x1}]  ({y1 - y0}×{x1 - x0})")
        self._meta_vals["grid_rc"].setText(f"row={rec.get('row', '—')}, col={rec.get('col', '—')}")
        self.locate_button.setEnabled(True)

        self._redraw_heatmap()
        self.patch_selected.emit(dict(rec))

    def _redraw_heatmap(self) -> None:
        if self._bright is None or self._patches_df is None:
            return
        alpha = self.opacity_slider.value() / 100.0
        self.opacity_value_label.setText(f"{self.opacity_slider.value()}%")
        sel_id = int(self._selected_patch["patch_id"]) if self._selected_patch is not None else None
        rgb = render_patch_heatmap_rgb(
            self._bright,
            self._patches_df,
            alpha=alpha,
            threshold_high=self._threshold_high,
            threshold_low=self._threshold_low,
            selected_patch_id=sel_id,
            hovered_patch_id=self._hovered_patch_id,
            show_grid=self.show_grid_check.isChecked(),
            base_rgb=self._base_rgb,
        )
        self.heatmap_canvas.set_heatmap_image(
            rgb,
            self._patches_df,
            show_scores=self.show_scores_check.isChecked(),
            threshold_high=self._threshold_high,
            threshold_low=self._threshold_low,
            hovered_id=self._hovered_patch_id,
            selected_id=sel_id,
        )

    def _on_display_controls_changed(self, *_args: Any) -> None:
        self._redraw_heatmap()

    def _on_patch_hovered(self, rec: dict[str, Any] | None) -> None:
        if rec is None:
            self._hovered_patch_id = None
            self.hover_label.setText("Hover or click any patch tile to inspect")
            return
        self._hovered_patch_id = int(rec["patch_id"])
        tier = _patch_tier_from_record(rec, self._threshold_high, self._threshold_low)
        sc = rec.get("cellsift_score")
        sc_txt = f"{float(sc):.3f}" if (sc is not None and np.isfinite(float(sc))) else "—"
        self.hover_label.setText(
            f"Hover: Patch #{rec['patch_id']} ({rec['x']},{rec['y']}) · score={sc_txt} · {tier}"
        )

    def _on_patch_clicked(self, rec: dict[str, Any]) -> None:
        self.select_patch_record(rec)

    def _on_locate_clicked(self) -> None:
        if self._selected_patch is None or self._bright is None:
            return
        h, w = self._bright.shape[:2]
        y0 = max(0, int(self._selected_patch["y"]))
        x0 = max(0, int(self._selected_patch["x"]))
        ps = int(self._selected_patch.get("patch_size", 224))
        y1 = min(h, y0 + ps)
        x1 = min(w, x0 + ps)
        self.locate_patch_requested.emit(y0, y1, x0, x1)
