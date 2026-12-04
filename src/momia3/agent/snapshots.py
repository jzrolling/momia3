"""Pure ``NumPy + Pillow`` multimodal snapshot renderer for the ``momia3`` Agent Harness.

Zero Qt / napari dependencies. Renders token-budgeted, spatially aligned
diagnostic images for lightweight VLM / MoE models:

- :func:`render_roi_per_channel` — per-channel contrast-normalized views with
  polarity & SNR metadata, packed as a single labeled grid (2×2 / 1×N) or
  bounded separate attachments;
- :func:`render_node_diptych` — side-by-side ``[INPUT] | [OUTPUT]`` diptych
  overlaid on the exact same base crop so sparse-attention VLMs compare
  identical ``(x, y)`` coordinates directly;
- :func:`render_detail_crop` — 2× zoomed detail crop anchored on the largest
  QC anomaly centroid (e.g. unsplit clump);
- :func:`register_snapshot_renderer` — open extension seam for future
  ``spatial_overview``, ``figure_preview``, and ``cell_montage`` renderers.
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from momia3.pipeline.dag import (
    DagExecutionResult,
    DagNodeOutput,
    DagOpDescriptor,
    DagWorkflow,
    PortType,
)

__all__ = [
    "ChannelStats",
    "PerChannelPacket",
    "PixelBudgetPolicy",
    "SNAPSHOT_RENDERERS",
    "SnapshotKind",
    "VisionAttachment",
    "analyze_channel_slice",
    "register_snapshot_renderer",
    "render_detail_crop",
    "render_node_diptych",
    "render_roi_overlay",
    "render_roi_per_channel",
]

SnapshotKind = Literal[
    "roi_channels",
    "node_diptych",
    "detail_crop",
    "spatial_overview",
    "figure_preview",
    "cell_montage",
]

VisionPackMode = Literal["grid", "separate", "auto"]

# High-contrast label palette (distinct on grayscale phase/fluorescence)
_INSTANCE_RGB = np.array(
    [
        [76, 175, 80],
        [33, 150, 243],
        [255, 179, 0],
        [179, 136, 255],
        [34, 211, 238],
        [244, 114, 182],
        [251, 146, 60],
        [163, 230, 53],
    ],
    dtype=np.uint8,
)

SNAPSHOT_RENDERERS: dict[str, Callable[..., "VisionAttachment"]] = {}


def register_snapshot_renderer(
    kind: SnapshotKind | str,
    renderer: Callable[..., "VisionAttachment"],
) -> None:
    """Register an extension snapshot renderer (e.g. ``cell_montage``, ``figure_preview``)."""
    SNAPSHOT_RENDERERS[str(kind)] = renderer


@dataclass(frozen=True)
class PixelBudgetPolicy:
    """Resolution and multi-image budget caps for VLM context safety."""

    max_grid_width: int = 768
    max_single_edge: int = 512
    max_images_per_turn: int = 2
    vision_pack_mode: VisionPackMode = "grid"
    patch_align: int = 1  # optional multiple alignment (e.g. 28); <=1 disables rounding


@dataclass(frozen=True)
class ChannelStats:
    """Intensity summary and polarity hint computed from an image crop."""

    name: str
    shape: tuple[int, int]
    p01: float
    p10: float
    p50: float
    p90: float
    p995: float
    snr_est: float
    polarity_hint: Literal["dark_foreground", "bright_foreground", "ambiguous"]


@dataclass
class VisionAttachment:
    """Encoded image payload ready for OpenAI/Gemini/MCP multimodal transport."""

    kind: SnapshotKind
    data_b64: str
    width: int
    height: int
    caption: str
    mime: str = "image/png"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_png_bytes(self) -> bytes:
        return base64.b64decode(self.data_b64)

    def to_data_url(self) -> str:
        return f"data:{self.mime};base64,{self.data_b64}"


@dataclass
class PerChannelPacket:
    """Per-channel vision attachments plus intensity/polarity telemetry."""

    attachments: list[VisionAttachment]
    channels: list[ChannelStats]
    bounds: tuple[int, int, int, int]
    pixel_microns: float | None = None


def _encode_png(pil_img: Image.Image) -> tuple[str, int, int]:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, int(pil_img.width), int(pil_img.height)


def _get_font(size: int = 12) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _extract_2d_roi(arr: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
    a = np.asarray(arr)
    while a.ndim > 2:
        a = a[a.shape[0] // 2] if a.shape[0] > 1 else a[0]
    y0, y1, x0, x1 = bounds
    y0_c = max(0, min(a.shape[0], int(y0)))
    y1_c = max(y0_c + 1, min(a.shape[0], int(y1)))
    x0_c = max(0, min(a.shape[1], int(x0)))
    x1_c = max(x0_c + 1, min(a.shape[1], int(x1)))
    return np.ascontiguousarray(a[y0_c:y1_c, x0_c:x1_c], dtype=np.float32)


def _align_dim(val: int, align: int, max_val: int) -> int:
    if align <= 1:
        return max(16, min(max_val, val))
    snapped = max(align, int(round(val / align)) * align)
    if snapped > max_val:
        snapped = max(align, (max_val // align) * align)
    return snapped


def _resize_pil(
    im: Image.Image,
    target_w: int,
    target_h: int,
    *,
    resample: int = Image.Resampling.BILINEAR,
) -> Image.Image:
    if im.width == target_w and im.height == target_h:
        return im
    return im.resize((max(1, int(target_w)), max(1, int(target_h))), resample=resample)


def _normalize_gray_u8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return np.zeros(a.shape[:2], dtype=np.uint8)
    lo = float(np.percentile(finite, 1.0))
    hi = float(np.percentile(finite, 99.5))
    if hi <= lo:
        lo = float(finite.min())
        hi = float(finite.max())
    if hi <= lo:
        return np.zeros(a.shape[:2], dtype=np.uint8)
    norm = np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def analyze_channel_slice(arr_2d: np.ndarray, channel_name: str) -> ChannelStats:
    """Compute robust intensity quantiles, SNR estimate, and foreground polarity hint."""
    a = np.asarray(arr_2d, dtype=np.float32)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return ChannelStats(
            name=channel_name,
            shape=(int(a.shape[0]), int(a.shape[1])),
            p01=0.0,
            p10=0.0,
            p50=0.0,
            p90=0.0,
            p995=0.0,
            snr_est=0.0,
            polarity_hint="ambiguous",
        )
    p01, p10, p50, p90, p995 = [
        float(v) for v in np.percentile(finite, [1.0, 10.0, 50.0, 90.0, 99.5])
    ]
    mad = float(np.median(np.abs(finite - p50)))
    noise_sigma = max(mad * 1.4826, 1e-6)
    dark_excursion = max(0.0, p50 - p01)
    bright_excursion = max(0.0, p995 - p50)

    # Phase-contrast images sit near a mid-to-bright background plateau with a dark cell core
    # (and sometimes bright phase halos); fluorescence sits near a low dark floor with bright spikes.
    span = max(p995 - p01, 1e-6)
    rel_median = (p50 - p01) / span
    if dark_excursion > bright_excursion * 1.35 and (p50 - p10) >= (p90 - p50) * 0.9:
        polarity: Literal["dark_foreground", "bright_foreground", "ambiguous"] = "dark_foreground"
    elif bright_excursion > dark_excursion * 1.6 and rel_median < 0.40:
        polarity = "bright_foreground"
    else:
        polarity = "ambiguous"

    signal_span = max(dark_excursion, bright_excursion)
    snr = float(signal_span / noise_sigma) if noise_sigma > 0 else 0.0
    return ChannelStats(
        name=channel_name,
        shape=(int(a.shape[0]), int(a.shape[1])),
        p01=round(p01, 4),
        p10=round(p10, 4),
        p50=round(p50, 4),
        p90=round(p90, 4),
        p995=round(p995, 4),
        snr_est=round(snr, 2),
        polarity_hint=polarity,
    )


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    bg: tuple[int, int, int, int] = (14, 18, 26, 210),
    fg: tuple[int, int, int] = (235, 240, 248),
    font: ImageFont.ImageFont | None = None,
) -> None:
    font = font or _get_font(11)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x, y = xy
    pad_x, pad_y = 5, 3
    draw.rectangle((x, y, x + tw + pad_x * 2, y + th + pad_y * 2), fill=bg[:3])
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, fill=fg, font=font)


def _draw_scalebar(
    draw: ImageDraw.ImageDraw,
    img_w: int,
    img_h: int,
    src_w: int,
    pixel_microns: float | None,
) -> None:
    if src_w <= 0 or img_w < 48 or img_h < 32:
        return
    px_per_src = img_w / float(src_w)
    if pixel_microns is not None and pixel_microns > 0:
        fov_um = src_w * float(pixel_microns)
        target_um = fov_um * 0.22
        candidates = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
        bar_um = min(candidates, key=lambda c: abs(c - target_um))
        bar_px = int(round((bar_um / float(pixel_microns)) * px_per_src))
        label = f"{bar_um:g} um"
    else:
        fov_px = float(src_w)
        target_px = fov_px * 0.22
        candidates_px = (10, 20, 25, 50, 100, 200)
        bar_src_px = min(candidates_px, key=lambda c: abs(c - target_px))
        bar_px = int(round(bar_src_px * px_per_src))
        label = f"{bar_src_px} px"

    bar_px = max(12, min(img_w // 3, bar_px))
    x1 = img_w - 10
    x0 = x1 - bar_px
    y_bar = img_h - 10
    draw.rectangle((x0 - 4, y_bar - 16, x1 + 4, y_bar + 5), fill=(12, 14, 20))
    draw.line((x0, y_bar, x1, y_bar), fill=(255, 255, 255), width=2)
    font = _get_font(10)
    draw.text((x0, y_bar - 14), label, fill=(240, 244, 250), font=font)


def _overlay_mask_rgb(base_gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = np.repeat(base_gray[..., None], 3, axis=2).astype(np.float32)
    fg = np.asarray(mask) != 0
    if np.any(fg):
        # Semi-transparent blue fill + bright cyan border
        fill = np.array([59.0, 130.0, 246.0], dtype=np.float32)
        rgb[fg] = rgb[fg] * 0.58 + fill * 0.42
        eroded = ndi.binary_erosion(fg)
        border = fg & (~eroded)
        rgb[border] = np.array([56.0, 224.0, 255.0], dtype=np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _overlay_labels_rgb(base_gray: np.ndarray, labels: np.ndarray) -> np.ndarray:
    rgb = np.repeat(base_gray[..., None], 3, axis=2).astype(np.float32)
    lbl = np.asarray(labels, dtype=np.int64)
    fg = lbl > 0
    if np.any(fg):
        idx = (lbl[fg] - 1) % len(_INSTANCE_RGB)
        colors = _INSTANCE_RGB[idx].astype(np.float32)
        rgb[fg] = rgb[fg] * 0.42 + colors * 0.58
        # Highlight interior boundaries between touching labels
        same_h = (lbl[:, 1:] == lbl[:, :-1])
        same_v = (lbl[1:, :] == lbl[:-1, :])
        edge = np.zeros_like(fg)
        edge[:, :-1] |= fg[:, :-1] & (~same_h)
        edge[:, 1:] |= fg[:, 1:] & (~same_h)
        edge[:-1, :] |= fg[:-1, :] & (~same_v)
        edge[1:, :] |= fg[1:, :] & (~same_v)
        rgb[edge] = np.clip(rgb[edge] * 0.35 + 165.0, 0, 255)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _annotate_label_ids(
    pil_im: Image.Image,
    labels: np.ndarray,
    *,
    scale_x: float,
    scale_y: float,
    max_labels: int = 40,
) -> None:
    lbl = np.asarray(labels, dtype=np.int64)
    unique_ids = [int(i) for i in np.unique(lbl) if i > 0]
    if not unique_ids or len(unique_ids) > max_labels:
        return
    draw = ImageDraw.Draw(pil_im)
    font = _get_font(10)
    slices = ndi.find_objects(lbl)
    for lid in unique_ids:
        sl = slices[lid - 1] if lid - 1 < len(slices) else None
        if sl is None:
            continue
        sub = lbl[sl] == lid
        ys, xs = np.nonzero(sub)
        if ys.size == 0:
            continue
        cy = (float(ys.mean()) + sl[0].start) * scale_y
        cx = (float(xs.mean()) + sl[1].start) * scale_x
        txt = str(lid)
        draw.text((cx - 3, cy - 5), txt, fill=(255, 255, 255), font=font)


def _render_vector_panel(
    base_gray: np.ndarray,
    kind: PortType,
    data: Any,
    bounds: tuple[int, int, int, int],
    target_w: int,
    target_h: int,
) -> Image.Image:
    h, w = base_gray.shape[:2]
    rgb = np.repeat(base_gray[..., None], 3, axis=2)
    pil = _resize_pil(Image.fromarray(rgb, mode="RGB"), target_w, target_h)
    draw = ImageDraw.Draw(pil)
    y0, _, x0, _ = bounds
    sx = target_w / float(max(1, w))
    sy = target_h / float(max(1, h))

    if kind == "points" and isinstance(data, np.ndarray) and len(data) > 0:
        pts = np.asarray(data, dtype=float).reshape(-1, 2)
        for py, px in pts[:250]:
            rx = (px - x0) * sx
            ry = (py - y0) * sy
            r = 4
            draw.ellipse((rx - r, ry - r, rx + r, ry + r), outline=(255, 193, 7), width=2)
        return pil

    if kind in ("outlines", "midlines") and isinstance(data, list):
        color = (76, 225, 100) if kind == "outlines" else (163, 240, 65)
        for poly in data[:200]:
            arr = np.asarray(poly, dtype=float)
            if len(arr) < 2:
                continue
            coords = [((float(pt[1]) - x0) * sx, (float(pt[0]) - y0) * sy) for pt in arr]
            if kind == "outlines" and len(coords) >= 3:
                draw.polygon(coords, outline=color)
            else:
                draw.line(coords, fill=color, width=2)
    return pil


def _render_panel_for_port(
    kind: PortType,
    data: Any,
    base_gray: np.ndarray,
    bounds: tuple[int, int, int, int],
    target_w: int,
    target_h: int,
) -> Image.Image:
    h, w = base_gray.shape[:2]
    sx = target_w / float(max(1, w))
    sy = target_h / float(max(1, h))

    if kind == "image" and isinstance(data, np.ndarray) and data.ndim == 2:
        g = _normalize_gray_u8(data)
        rgb = np.repeat(g[..., None], 3, axis=2)
        return _resize_pil(Image.fromarray(rgb, mode="RGB"), target_w, target_h)
    if kind == "mask" and isinstance(data, np.ndarray) and data.ndim == 2:
        rgb = _overlay_mask_rgb(base_gray, data)
        return _resize_pil(Image.fromarray(rgb, mode="RGB"), target_w, target_h)
    if kind == "labels" and isinstance(data, np.ndarray) and data.ndim == 2:
        rgb = _overlay_labels_rgb(base_gray, data)
        pil = _resize_pil(
            Image.fromarray(rgb, mode="RGB"),
            target_w,
            target_h,
            resample=Image.Resampling.NEAREST,
        )
        _annotate_label_ids(pil, data, scale_x=sx, scale_y=sy)
        return pil
    if kind in ("outlines", "midlines", "points"):
        return _render_vector_panel(base_gray, kind, data, bounds, target_w, target_h)

    rgb = np.repeat(base_gray[..., None], 3, axis=2)
    return _resize_pil(Image.fromarray(rgb, mode="RGB"), target_w, target_h)


def render_roi_per_channel(
    sources: Mapping[str, np.ndarray],
    bounds: tuple[int, int, int, int],
    *,
    pixel_microns: float | None = None,
    budget: PixelBudgetPolicy | None = None,
    max_edge: int | None = None,
    pack_mode: VisionPackMode | None = None,
) -> PerChannelPacket:
    """Render contrast-normalized ROI snapshots for all source channels.

    By default packs 2–4 channels into a single labeled grid (``<= max_grid_width``)
    to conserve visual tokens and preserve cross-channel coordinate alignment.
    """
    if not sources:
        raise ValueError("Cannot render ROI channels: no source channels available.")

    policy = budget or PixelBudgetPolicy()
    mode: VisionPackMode = pack_mode or policy.vision_pack_mode
    edge_cap = int(max_edge if max_edge is not None else policy.max_single_edge)

    channel_stats: list[ChannelStats] = []
    channel_panels: list[tuple[str, ChannelStats, np.ndarray]] = []
    for name, arr in sources.items():
        roi = _extract_2d_roi(arr, bounds)
        stats = analyze_channel_slice(roi, name)
        channel_stats.append(stats)
        channel_panels.append((name, stats, roi))

    n_ch = len(channel_panels)
    use_grid = (mode == "grid" and n_ch > 1) or (mode == "auto" and 2 <= n_ch <= 4)

    if not use_grid:
        attachments: list[VisionAttachment] = []
        for name, stats, roi in channel_panels[: policy.max_images_per_turn]:
            sh, sw = roi.shape
            scale = min(1.0, edge_cap / float(max(sh, sw)))
            tw = _align_dim(int(round(sw * scale)), policy.patch_align, edge_cap)
            th = _align_dim(int(round(sh * scale)), policy.patch_align, edge_cap)
            gray = _normalize_gray_u8(roi)
            pil = _resize_pil(Image.fromarray(np.repeat(gray[..., None], 3, axis=2), mode="RGB"), tw, th)
            draw = ImageDraw.Draw(pil)
            _draw_badge(draw, (6, 6), f"{name} · {stats.polarity_hint}")
            _draw_scalebar(draw, tw, th, sw, pixel_microns)
            b64, iw, ih = _encode_png(pil)
            attachments.append(
                VisionAttachment(
                    kind="roi_channels",
                    data_b64=b64,
                    width=iw,
                    height=ih,
                    caption=f"Channel {name} ({stats.polarity_hint}, SNR≈{stats.snr_est:.1f})",
                    metadata={"channel": name, "bounds": list(bounds)},
                )
            )
        return PerChannelPacket(
            attachments=attachments,
            channels=channel_stats,
            bounds=bounds,
            pixel_microns=pixel_microns,
        )

    # Grid packing (1x2 for 2 ch, 2x2 for 3-4 ch, 2x3 for 5-6 ch, etc.)
    cols = 2 if n_ch <= 4 else 3
    rows = int(math.ceil(n_ch / cols))
    gap = 6
    ref_h, ref_w = channel_panels[0][2].shape
    cell_max_w = max(128, (policy.max_grid_width - gap * (cols - 1)) // cols)
    scale = min(1.0, cell_max_w / float(max(1, ref_w)), edge_cap / float(max(ref_h, ref_w)))
    cell_w = _align_dim(int(round(ref_w * scale)), policy.patch_align, cell_max_w)
    cell_h = _align_dim(int(round(ref_h * scale)), policy.patch_align, edge_cap)

    grid_w = cols * cell_w + gap * (cols - 1)
    grid_h = rows * cell_h + gap * (rows - 1)
    canvas = Image.new("RGB", (grid_w, grid_h), (14, 16, 22))
    draw = ImageDraw.Draw(canvas)

    for idx, (name, stats, roi) in enumerate(channel_panels):
        r = idx // cols
        c = idx % cols
        ox = c * (cell_w + gap)
        oy = r * (cell_h + gap)
        gray = _normalize_gray_u8(roi)
        tile = _resize_pil(Image.fromarray(np.repeat(gray[..., None], 3, axis=2), mode="RGB"), cell_w, cell_h)
        canvas.paste(tile, (ox, oy))
        tag = f"{name} · {stats.polarity_hint.replace('_foreground', '_fg')}"
        _draw_badge(draw, (ox + 6, oy + 6), tag)
        if idx == 0:
            tile_draw = ImageDraw.Draw(canvas)
            _draw_scalebar(tile_draw, ox + cell_w, oy + cell_h, ref_w, pixel_microns)

    b64, iw, ih = _encode_png(canvas)
    names_str = ", ".join(c[0] for c in channel_panels)
    att = VisionAttachment(
        kind="roi_channels",
        data_b64=b64,
        width=iw,
        height=ih,
        caption=f"Per-channel normalized grid ({names_str}) over ROI {bounds}",
        metadata={"channels": [c[0] for c in channel_panels], "grid": [rows, cols], "bounds": list(bounds)},
    )
    return PerChannelPacket(
        attachments=[att],
        channels=channel_stats,
        bounds=bounds,
        pixel_microns=pixel_microns,
    )


def _find_base_gray_for_node(
    node_id: str,
    workflow: DagWorkflow,
    result: DagExecutionResult,
    sources: Mapping[str, np.ndarray],
    bounds: tuple[int, int, int, int],
) -> tuple[np.ndarray, int]:
    """Walk upstream to locate the best 2D grayscale image underlay for ``node_id``."""
    nmap = workflow.node_map()
    incoming: dict[str, list[str]] = {n.id: [] for n in workflow.nodes}
    for e in workflow.edges:
        if e.dst_node in incoming and e.src_node in nmap:
            incoming[e.dst_node].append(e.src_node)

    visited: set[str] = set()
    queue: list[str] = list(incoming.get(node_id, []))
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        out = result.node_outputs.get(cur)
        if out is not None and out.kind == "image" and isinstance(out.data, np.ndarray) and out.data.ndim == 2:
            return _normalize_gray_u8(out.data), int(out.data.shape[1])
        node = nmap.get(cur)
        if node is not None and node.op == "gui.channel_source":
            ch = str(node.params.get("channel", ""))
            if ch in sources:
                roi = _extract_2d_roi(sources[ch], bounds)
                return _normalize_gray_u8(roi), int(roi.shape[1])
        queue.extend(incoming.get(cur, []))

    first_ch = next(iter(sources))
    roi = _extract_2d_roi(sources[first_ch], bounds)
    return _normalize_gray_u8(roi), int(roi.shape[1])


def render_node_diptych(
    node_id: str,
    workflow: DagWorkflow,
    result: DagExecutionResult,
    sources: Mapping[str, np.ndarray],
    bounds: tuple[int, int, int, int],
    *,
    catalog: Mapping[str, DagOpDescriptor] | None = None,
    pixel_microns: float | None = None,
    budget: PixelBudgetPolicy | None = None,
    max_width: int | None = None,
) -> VisionAttachment:
    """Render a side-by-side ``[INPUT] | [OUTPUT]`` diptych for ``node_id``."""
    policy = budget or PixelBudgetPolicy()
    width_cap = int(max_width if max_width is not None else policy.max_grid_width)
    nmap = workflow.node_map()
    node = nmap.get(node_id)
    if node is None:
        raise KeyError(f"Node {node_id!r} not found in workflow.")

    base_gray, src_w = _find_base_gray_for_node(node_id, workflow, result, sources, bounds)
    bh, bw = base_gray.shape[:2]

    gap = 6
    header_h = 24
    panel_max_w = max(128, (width_cap - gap) // 2)
    scale = min(1.0, panel_max_w / float(max(1, bw)), policy.max_single_edge / float(max(bh, bw)))
    pw = _align_dim(int(round(bw * scale)), policy.patch_align, panel_max_w)
    ph = _align_dim(int(round(bh * scale)), policy.patch_align, policy.max_single_edge)

    # Identify primary upstream output for the left [INPUT] panel
    primary_in_id: str | None = None
    in_edges = [e for e in workflow.edges if e.dst_node == node_id]
    if catalog and node.op in catalog:
        desc = catalog[node.op]
        for port in desc.inputs:
            match = next((e for e in in_edges if e.dst_port == port.name), None)
            if match is not None:
                primary_in_id = match.src_node
                break
    if primary_in_id is None and in_edges:
        primary_in_id = in_edges[0].src_node

    in_out: DagNodeOutput | None = result.node_outputs.get(primary_in_id) if primary_in_id else None
    out_out: DagNodeOutput | None = result.node_outputs.get(node_id)

    if in_out is not None and in_out.data is not None:
        left_im = _render_panel_for_port(in_out.kind, in_out.data, base_gray, bounds, pw, ph)
        left_label = f"INPUT ({primary_in_id}: {in_out.kind})"
    else:
        left_im = _resize_pil(Image.fromarray(np.repeat(base_gray[..., None], 3, axis=2), mode="RGB"), pw, ph)
        left_label = "INPUT (source base)"

    is_error = out_out is None or out_out.summary.startswith(("err:", "unwired", "waiting", "needs "))
    if out_out is not None and out_out.data is not None and not is_error:
        if out_out.kind == "table":
            # Show upstream labels overlaid when inspecting a tabular measurement node
            if in_out is not None and in_out.kind in ("labels", "mask") and in_out.data is not None:
                right_im = _render_panel_for_port(in_out.kind, in_out.data, base_gray, bounds, pw, ph)
            else:
                right_im = left_im.copy()
        else:
            right_im = _render_panel_for_port(out_out.kind, out_out.data, base_gray, bounds, pw, ph)
        right_label = f"OUTPUT ({node_id}: {out_out.summary})"
    else:
        right_im = left_im.copy()
        err_msg = out_out.summary if out_out is not None else "no output"
        right_label = f"OUTPUT ({node_id}: {err_msg})"
        rdraw = ImageDraw.Draw(right_im)
        rdraw.rectangle((4, ph // 2 - 14, pw - 4, ph // 2 + 14), fill=(150, 32, 32))
        rdraw.text((10, ph // 2 - 6), err_msg[:42], fill=(255, 240, 240), font=_get_font(11))

    total_w = pw * 2 + gap
    total_h = header_h + ph
    canvas = Image.new("RGB", (total_w, total_h), (18, 21, 28))
    canvas.paste(left_im, (0, header_h))
    canvas.paste(right_im, (pw + gap, header_h))

    draw = ImageDraw.Draw(canvas)
    font = _get_font(11)
    draw.rectangle((0, 0, pw, header_h - 1), fill=(28, 34, 46))
    draw.rectangle((pw + gap, 0, total_w, header_h - 1), fill=(46, 30, 34) if is_error else (24, 44, 40))
    draw.text((6, 5), left_label[:44], fill=(215, 225, 240), font=font)
    draw.text((pw + gap + 6, 5), right_label[:44], fill=(255, 210, 210) if is_error else (210, 250, 225), font=font)
    draw.line((pw + gap // 2, 0, pw + gap // 2, total_h), fill=(70, 78, 92), width=2)
    _draw_scalebar(draw, total_w, total_h, src_w, pixel_microns)

    b64, iw, ih = _encode_png(canvas)
    return VisionAttachment(
        kind="node_diptych",
        data_b64=b64,
        width=iw,
        height=ih,
        caption=f"Diptych [{left_label}] -> [{right_label}]",
        metadata={
            "node_id": node_id,
            "op": node.op,
            "upstream_id": primary_in_id,
            "bounds": list(bounds),
            "is_error": is_error,
        },
    )


def render_roi_overlay(
    sources: Mapping[str, np.ndarray],
    bounds: tuple[int, int, int, int],
    result: DagExecutionResult,
    *,
    focus_node_id: str | None = None,
    pixel_microns: float | None = None,
    budget: PixelBudgetPolicy | None = None,
) -> VisionAttachment:
    """Render the current DAG focused output overlaid onto the primary source ROI."""
    policy = budget or PixelBudgetPolicy()
    first_ch = next(iter(sources))
    roi = _extract_2d_roi(sources[first_ch], bounds)
    base_gray = _normalize_gray_u8(roi)
    bh, bw = base_gray.shape

    fid = focus_node_id or result.focused_node_id
    out = result.node_outputs.get(fid) if fid else None
    scale = min(1.0, policy.max_single_edge / float(max(bh, bw)))
    tw = _align_dim(int(round(bw * scale)), policy.patch_align, policy.max_single_edge)
    th = _align_dim(int(round(bh * scale)), policy.patch_align, policy.max_single_edge)

    if out is not None and out.data is not None:
        im = _render_panel_for_port(out.kind, out.data, base_gray, bounds, tw, th)
        tag = f"Overlay · {fid} ({out.summary})"
    else:
        im = _resize_pil(Image.fromarray(np.repeat(base_gray[..., None], 3, axis=2), mode="RGB"), tw, th)
        tag = "Overlay · raw (no active output)"

    draw = ImageDraw.Draw(im)
    _draw_badge(draw, (6, 6), tag[:52])
    _draw_scalebar(draw, tw, th, bw, pixel_microns)
    b64, iw, ih = _encode_png(im)
    return VisionAttachment(
        kind="roi_channels",
        data_b64=b64,
        width=iw,
        height=ih,
        caption=tag,
        metadata={"focus_node_id": fid, "bounds": list(bounds)},
    )


def render_detail_crop(
    base_image: np.ndarray,
    center_yx: tuple[float, float],
    *,
    overlay_kind: PortType | None = None,
    overlay_data: Any = None,
    bounds: tuple[int, int, int, int] | None = None,
    crop_size: int = 112,
    output_size: int = 256,
    caption: str = "",
    pixel_microns: float | None = None,
) -> VisionAttachment:
    """Render a 2× zoomed local crop centered on ``center_yx`` (e.g. largest clump)."""
    img_2d = np.asarray(base_image, dtype=np.float32)
    h, w = img_2d.shape[:2]
    cy, cx = float(center_yx[0]), float(center_yx[1])
    half = max(16, int(crop_size) // 2)
    y0 = max(0, min(max(0, h - half * 2), int(round(cy)) - half))
    x0 = max(0, min(max(0, w - half * 2), int(round(cx)) - half))
    y1 = min(h, y0 + half * 2)
    x1 = min(w, x0 + half * 2)

    sub_gray = _normalize_gray_u8(img_2d[y0:y1, x0:x1])
    sub_h, sub_w = sub_gray.shape
    scale = float(output_size) / float(max(1, max(sub_h, sub_w)))
    tw = max(32, int(round(sub_w * scale)))
    th = max(32, int(round(sub_h * scale)))

    local_bounds = (y0, y1, x0, x1)
    if overlay_kind in ("mask", "labels") and isinstance(overlay_data, np.ndarray) and overlay_data.shape[:2] == (h, w):
        sub_ov = overlay_data[y0:y1, x0:x1]
        pil = _render_panel_for_port(overlay_kind, sub_ov, sub_gray, local_bounds, tw, th)
    elif overlay_kind in ("outlines", "midlines", "points") and overlay_data is not None:
        # Adjust origin offset if bounds were provided in full-frame coordinates
        oy = (bounds[0] if bounds else 0) + y0
        ox = (bounds[2] if bounds else 0) + x0
        pil = _render_vector_panel(sub_gray, overlay_kind, overlay_data, (oy, oy + sub_h, ox, ox + sub_w), tw, th)
    else:
        pil = _resize_pil(Image.fromarray(np.repeat(sub_gray[..., None], 3, axis=2), mode="RGB"), tw, th)

    draw = ImageDraw.Draw(pil)
    rel_x = (cx - x0) * (tw / float(max(1, sub_w)))
    rel_y = (cy - y0) * (th / float(max(1, sub_h)))
    draw.ellipse((rel_x - 8, rel_y - 8, rel_x + 8, rel_y + 8), outline=(255, 90, 90), width=2)
    title = caption or f"2x Detail Crop @(y={int(round(cy))}, x={int(round(cx))})"
    _draw_badge(draw, (6, 6), title[:48])
    _draw_scalebar(draw, tw, th, sub_w, pixel_microns)

    b64, iw, ih = _encode_png(pil)
    return VisionAttachment(
        kind="detail_crop",
        data_b64=b64,
        width=iw,
        height=ih,
        caption=title,
        metadata={"center_yx": [round(cy, 1), round(cx, 1)], "crop_bounds": [y0, y1, x0, x1]},
    )
