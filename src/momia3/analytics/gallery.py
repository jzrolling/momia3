"""Headless core for interactive cell gallery, linked brushing, and batch QC.

Strictly Qt/napari/vispy/matplotlib/torch-free: relies only on NumPy, Polars,
SciPy, optional Numba JIT acceleration, and ``momia3`` headless primitives
(:mod:`momia3.keys`, :mod:`momia3.ops.label_edit`).

Capabilities
------------
- Canonical cell table normalization (``cell_uid``, ``qc_flag``, ``is_artifact``,
  ``include`` three-column synchronization).
- Fast single-cell bounding-box / outline resolution reusing PR #1's O(1)
  :class:`momia3.ops.label_edit.LabelBBoxCache`.
- Single-channel and multi-channel pseudo-color composite thumbnail cropping
  with border-safe centered square padding.
- Thread-safe bounded LRU :class:`GalleryFrameProvider` supporting both active
  in-memory viewer frames and lazy multi-FOV :class:`momia3.Project` reads.
- Scalar sorting, QC filtering, and pagination (:func:`query_gallery_page`).
- Differential batch QC state machine (:class:`QcStateController`) and atomic
  table-only Project persistence (:func:`persist_qc_to_project`).
- High-performance 2D spatial indexing (:class:`ScatterSpatialIndex`:
  normalized-viewport ``cKDTree`` point pick, vectorized Box AABB, AABB +
  Numba/NumPy ray-casting Lasso) and offscreen RGBA scatter rasterization
  (:func:`rasterize_scatter_rgba`) built for 5,000–20,000+ cells.
"""

from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from momia3 import keys as _keys

if TYPE_CHECKING:  # pragma: no cover
    from momia3.ops.label_edit import LabelBBoxCache

try:
    import numba as _numba

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _numba = None
    _HAS_NUMBA = False

__all__ = [
    "CATEGORICAL_PALETTE",
    "CONTINUOUS_LUT_STOPS",
    "DEFAULT_COMPOSITE_COLORS",
    "VALID_QC_FLAGS",
    "CachedFrame",
    "CellCropResult",
    "GalleryFrameProvider",
    "GalleryPage",
    "GalleryQuery",
    "QcAction",
    "QcFilter",
    "QcFlag",
    "QcStateController",
    "ScatterColorResult",
    "ScatterSpatialIndex",
    "apply_qc_flag",
    "compose_thumbnail_rgb",
    "discover_scatter_columns",
    "discover_sort_columns",
    "ensure_cell_gallery_table",
    "extract_cell_crop",
    "map_scatter_colors",
    "persist_qc_to_project",
    "point_in_polygon_mask",
    "qc_summary",
    "query_gallery_page",
    "rasterize_scatter_rgba",
    "resolve_cell_bbox",
    "resolve_cell_outline_local",
]

QcFlag = Literal["valid", "artifact", "exclude"]
QcFilter = Literal["all", "valid_only", "hide_excluded", "artifact_only", "exclude_only"]

VALID_QC_FLAGS: tuple[str, ...] = ("valid", "artifact", "exclude")

_BRIGHTFIELD_TOKENS: tuple[str, ...] = ("phase", "bf", "bright", "trans", "dic", "pc")

# Okabe-Ito + high-contrast darkroom categorical palette (RGB uint8)
CATEGORICAL_PALETTE: tuple[tuple[int, int, int], ...] = (
    (56, 189, 248),   # cyan-blue
    (52, 211, 153),   # emerald
    (251, 191, 36),   # amber
    (244, 114, 182),  # pink
    (167, 139, 250),  # violet
    (248, 113, 113),  # coral-red
    (45, 212, 191),   # teal
    (251, 146, 60),   # orange
    (96, 165, 250),   # sky
    (163, 230, 53),   # lime
    (232, 121, 249),  # fuchsia
    (148, 163, 184),  # slate
)

# Viridis-like perceptually uniform RGB stops (0..1)
CONTINUOUS_LUT_STOPS: np.ndarray = np.array(
    [
        [68, 1, 84],
        [59, 82, 139],
        [33, 145, 140],
        [94, 201, 98],
        [253, 231, 37],
    ],
    dtype=np.float32,
)

# Distinct QC colors when coloring explicitly by qc_flag
_QC_FLAG_RGB: dict[str, tuple[int, int, int]] = {
    "valid": (52, 211, 153),     # emerald green
    "artifact": (248, 113, 113), # red
    "exclude": (251, 191, 36),   # amber
}

# Fluorescence pseudo-color cycle for composite thumbnails (float RGB 0..1)
DEFAULT_COMPOSITE_COLORS: tuple[tuple[float, float, float], ...] = (
    (0.15, 0.95, 0.35),  # green
    (0.95, 0.25, 0.85),  # magenta
    (0.15, 0.88, 0.95),  # cyan
    (0.98, 0.85, 0.20),  # yellow
    (0.98, 0.32, 0.32),  # red
    (0.32, 0.58, 1.00),  # blue
)

_ID_SKIP_FOR_AXES = frozenset(
    {
        "cell_uid",
        "cell_key",
        "track_id",
        "parent_track",
        "parent_key",
        "annotation",
    }
)

_CATEGORICAL_HINTS = frozenset(
    {
        "qc_flag",
        "condition",
        "well",
        "well_id",
        "compound",
        "drug",
        "treatment",
        "strain",
        "batch_id",
        "cluster",
        "nmf_dominant_mode",
        "object_class",
        "fov_id",
        "frame",
        "touching_edge",
        "include",
        "is_artifact",
    }
)

_EPS = 1e-12


# ---------------------------------------------------------------------------
# 1. Canonical table normalization & column discovery
# ---------------------------------------------------------------------------


def _to_polars(table: Any) -> pl.DataFrame:
    if isinstance(table, pl.DataFrame):
        return table
    if isinstance(table, pl.LazyFrame):
        return table.collect()
    return pl.from_arrow(table)


def _is_normalized_gallery_table(df: pl.DataFrame) -> bool:
    """Fast O(1) schema check skipping redundant passes on already-normalized large tables."""
    sch = df.schema
    return (
        sch.get("cell_uid") == pl.UInt64
        and sch.get("fov_id") == pl.UInt32
        and sch.get("frame") == pl.UInt32
        and sch.get("label") == pl.UInt32
        and sch.get("qc_flag") in (pl.Utf8, pl.String)
        and sch.get("is_artifact") == pl.Boolean
        and sch.get("include") == pl.Boolean
        and df["cell_uid"].null_count() == 0
        and df["qc_flag"].null_count() == 0
    )


def ensure_cell_gallery_table(df: Any, *, fast_check: bool = False) -> pl.DataFrame:
    """Normalize a cells table for scatter brushing, gallery browsing, and QC.

    Guarantees:
    - ``cell_uid`` (``UInt64``): unique row identity, reusing ``cell_key`` when
      present and unique, else encoded from ``(fov_id, frame, label)``.
    - ``fov_id``, ``frame``, ``label`` (``UInt32``): non-null defaults (0 / 1..N).
    - Three-column QC synchronization:
      ``qc_flag`` (``Utf8`` in ``{"valid", "artifact", "exclude"}``),
      ``is_artifact`` (``Boolean`` == ``qc_flag == "artifact"``),
      ``include`` (``Boolean`` == ``qc_flag == "valid"``).
    """
    work = _to_polars(df)
    if fast_check and _is_normalized_gallery_table(work):
        return work
    n = work.height
    if n == 0:
        exprs: list[pl.Series] = []
        if "cell_uid" not in work.columns:
            exprs.append(pl.Series("cell_uid", [], dtype=pl.UInt64))
        if "fov_id" not in work.columns:
            exprs.append(pl.Series("fov_id", [], dtype=pl.UInt32))
        if "frame" not in work.columns:
            exprs.append(pl.Series("frame", [], dtype=pl.UInt32))
        if "label" not in work.columns:
            exprs.append(pl.Series("label", [], dtype=pl.UInt32))
        if "qc_flag" not in work.columns:
            exprs.append(pl.Series("qc_flag", [], dtype=pl.Utf8))
        if "is_artifact" not in work.columns:
            exprs.append(pl.Series("is_artifact", [], dtype=pl.Boolean))
        if "include" not in work.columns:
            exprs.append(pl.Series("include", [], dtype=pl.Boolean))
        return work.with_columns(exprs) if exprs else work

    add_cols: list[pl.Expr | pl.Series] = []
    if "fov_id" not in work.columns:
        add_cols.append(pl.lit(0, dtype=pl.UInt32).alias("fov_id"))
    else:
        add_cols.append(pl.col("fov_id").fill_null(0).cast(pl.UInt32).alias("fov_id"))

    if "frame" not in work.columns:
        add_cols.append(pl.lit(0, dtype=pl.UInt32).alias("frame"))
    else:
        add_cols.append(pl.col("frame").fill_null(0).cast(pl.UInt32).alias("frame"))

    if "label" not in work.columns:
        add_cols.append(pl.Series("label", np.arange(1, n + 1, dtype=np.uint32)))
    else:
        add_cols.append(pl.col("label").fill_null(0).cast(pl.UInt32).alias("label"))

    work = work.with_columns(add_cols)

    # Canonical unique cell_uid
    uid_ready = (
        "cell_uid" in work.columns
        and work["cell_uid"].null_count() == 0
        and work["cell_uid"].n_unique() == n
    )
    if uid_ready:
        if work.schema["cell_uid"] != pl.UInt64:
            work = work.with_columns(pl.col("cell_uid").cast(pl.UInt64))
    elif (
        "cell_key" in work.columns
        and work["cell_key"].null_count() == 0
        and work["cell_key"].n_unique() == n
    ):
        work = work.with_columns(pl.col("cell_key").cast(pl.UInt64).alias("cell_uid"))
    else:
        fov_arr = work["fov_id"].to_numpy().astype(np.int64, copy=False)
        frm_arr = work["frame"].to_numpy().astype(np.int64, copy=False)
        lbl_arr = work["label"].to_numpy().astype(np.int64, copy=False)
        in_range = (
            (fov_arr >= 0)
            & (fov_arr <= _keys.FOV_MAX)
            & (frm_arr >= 0)
            & (frm_arr <= _keys.FRAME_MAX)
            & (lbl_arr >= 0)
            & (lbl_arr <= _keys.LABEL_MAX)
        )
        if bool(np.all(in_range)):
            uids = _keys.encode_keys(fov_arr, frm_arr, lbl_arr)
            if np.unique(uids).size != n:
                uids = np.arange(1, n + 1, dtype=np.uint64)
        else:
            uids = np.arange(1, n + 1, dtype=np.uint64)
        work = work.with_columns(pl.Series("cell_uid", uids, dtype=pl.UInt64))

    # Reconcile qc_flag, is_artifact, include
    if "qc_flag" in work.columns:
        raw_flags = work["qc_flag"].cast(pl.Utf8).str.strip_chars().str.to_lowercase()
        # Start from normalized qc_flag where valid, fallback to is_artifact / include
        fallback_expr: pl.Expr = pl.lit("valid")
        if "include" in work.columns:
            fallback_expr = (
                pl.when(pl.col("include") == False)  # noqa: E712
                .then(pl.lit("exclude"))
                .otherwise(fallback_expr)
            )
        if "is_artifact" in work.columns:
            fallback_expr = (
                pl.when(pl.col("is_artifact") == True)  # noqa: E712
                .then(pl.lit("artifact"))
                .otherwise(fallback_expr)
            )
        qc_expr = (
            pl.when(raw_flags.is_in(list(VALID_QC_FLAGS)))
            .then(raw_flags)
            .otherwise(fallback_expr)
            .alias("qc_flag")
        )
    else:
        qc_expr = pl.lit("valid")
        if "include" in work.columns:
            qc_expr = (
                pl.when(pl.col("include") == False)  # noqa: E712
                .then(pl.lit("exclude"))
                .otherwise(qc_expr)
            )
        if "is_artifact" in work.columns:
            qc_expr = (
                pl.when(pl.col("is_artifact") == True)  # noqa: E712
                .then(pl.lit("artifact"))
                .otherwise(qc_expr)
            )
        qc_expr = qc_expr.alias("qc_flag")

    work = work.with_columns(qc_expr)
    work = work.with_columns(
        (pl.col("qc_flag") == "artifact").alias("is_artifact"),
        (pl.col("qc_flag") == "valid").alias("include"),
    )
    return work


def _column_axis_health(df: pl.DataFrame, col: str) -> tuple[bool, bool]:
    """Return ``(has_signal, has_extreme_outlier)`` via fast O(min(N, 20000)) sampling."""
    if df.height < 2 or col not in df.columns:
        return (False, False)
    s = df[col]
    step = max(1, df.height // 20_000)
    sample = s.gather_every(step) if step > 1 else s
    arr = sample.cast(pl.Float64, strict=False).to_numpy()
    fin = arr[np.isfinite(arr)]
    if fin.size < 2:
        return (False, False)
    p0_1, p1, p50, p99, p99_9 = np.percentile(fin, [0.1, 1.0, 50.0, 99.0, 99.9])
    amin = float(fin.min())
    amax = float(fin.max())
    # Also check full-column min/max so a single sentinel outlier in 188k rows is never missed!
    try:
        full_min_v = s.min()
        full_max_v = s.max()
        if full_min_v is not None and math.isfinite(float(full_min_v)):
            amin = min(amin, float(full_min_v))
        if full_max_v is not None and math.isfinite(float(full_max_v)):
            amax = max(amax, float(full_max_v))
    except Exception:
        pass
    has_signal = (amax - amin) > 1e-9 and (float(p99_9) - float(p0_1)) > 1e-9
    core_scale = max(abs(float(p99_9)), abs(float(p0_1)), abs(float(p50)), abs(float(p99) - float(p1)), 1.0)
    max_abs = max(abs(amin), abs(amax))
    has_extreme = bool(max_abs >= 1e5 and max_abs > 1000.0 * core_scale)
    return (has_signal, has_extreme)


def discover_scatter_columns(df: pl.DataFrame) -> dict[str, Any]:
    """Identify numeric axes, color columns, categorical columns, and smart defaults."""
    numeric_cols: list[str] = []
    categorical_cols: set[str] = set()
    color_cols: list[str] = []

    for col, dt in zip(df.columns, df.dtypes):
        if dt.is_nested() or col in _ID_SKIP_FOR_AXES:
            continue
        if dt.is_numeric():
            if col not in ("fov_id", "frame", "label"):
                numeric_cols.append(col)
            if col in _CATEGORICAL_HINTS or (
                dt.is_integer() and df.height > 0 and df[col].n_unique() <= 24
            ):
                categorical_cols.add(col)
            color_cols.append(col)
        elif dt in (pl.Utf8, pl.String, pl.Categorical, pl.Boolean):
            categorical_cols.add(col)
            color_cols.append(col)

    # Allow label/fov_id as fallback numeric axes only if < 2 measurement cols exist
    if len(numeric_cols) < 2:
        for fb in ("label", "fov_id", "frame"):
            if fb in df.columns and fb not in numeric_cols:
                numeric_cols.append(fb)

    # Lazily evaluate column health to avoid sentinel-outlier columns (e.g. 1.5e+09) as default axes
    health_cache: dict[str, tuple[bool, bool]] = {}

    def _healthy(col: str) -> bool:
        if col not in health_cache:
            health_cache[col] = _column_axis_health(df, col)
        sig, extreme = health_cache[col]
        return sig and not extreme

    def _has_sig(col: str) -> bool:
        if col not in health_cache:
            health_cache[col] = _column_axis_health(df, col)
        return health_cache[col][0]

    candidate_pairs = (
        ("umap_1", "umap_2"),
        ("pca_1", "pca_2"),
        ("length_um", "area"),
        ("area", "eccentricity"),
        ("major_axis_length", "minor_axis_length"),
        ("area", "aspect_ratio"),
        ("area", "solidity"),
    )

    # Pass 1: prefer clean, outlier-free pairs
    default_x: str | None = None
    default_y: str | None = None
    for cx, cy in candidate_pairs:
        if cx in numeric_cols and cy in numeric_cols and _healthy(cx) and _healthy(cy):
            default_x, default_y = cx, cy
            break
    # Pass 2: any two healthy numeric columns
    if default_x is None and numeric_cols:
        healthy_cols = [c for c in numeric_cols if _healthy(c)]
        if len(healthy_cols) >= 2:
            default_x, default_y = healthy_cols[0], healthy_cols[1]
    # Pass 3: fallback to preferred pairs with signal (robust bounds will still clip outliers)
    if default_x is None:
        for cx, cy in candidate_pairs:
            if cx in numeric_cols and cy in numeric_cols and _has_sig(cx) and _has_sig(cy):
                default_x, default_y = cx, cy
                break
    if default_x is None and numeric_cols:
        default_x = numeric_cols[0]
        default_y = numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0]

    # Preferred default color column (skip extreme sentinel columns as default color)
    default_color: str | None = None
    for cand in (
        "cluster",
        "condition",
        "compound",
        "well_id",
        "well",
        "nmf_dominant_mode",
        "qc_flag",
        "length_um",
        "area",
        "eccentricity",
    ):
        if cand in color_cols:
            if cand == "qc_flag" and df.height > 0 and df[cand].n_unique() <= 1:
                continue
            if cand in numeric_cols and cand not in categorical_cols and not _healthy(cand):
                continue
            default_color = cand
            break
    if default_color is None:
        if "qc_flag" in color_cols:
            default_color = "qc_flag"
        elif color_cols:
            default_color = color_cols[0]

    return {
        "numeric_cols": numeric_cols,
        "color_cols": color_cols,
        "categorical_cols": categorical_cols,
        "default_x": default_x,
        "default_y": default_y,
        "default_color": default_color,
    }


def discover_sort_columns(df: pl.DataFrame) -> list[str]:
    """Return ordered list of scalar columns suitable for gallery sorting."""
    preferred = [
        "area",
        "length_um",
        "eccentricity",
        "geoecc_sqrt2",
        "aspect_ratio",
        "solidity",
        "width_median_um",
        "major_axis_length",
        "perimeter",
        "label",
        "fov_id",
        "qc_flag",
    ]
    out: list[str] = [c for c in preferred if c in df.columns and not df.schema[c].is_nested()]
    for col, dt in zip(df.columns, df.dtypes):
        if col in out or dt.is_nested() or col in ("cell_uid", "cell_key"):
            continue
        if dt.is_numeric() or dt in (pl.Utf8, pl.String, pl.Categorical, pl.Boolean):
            out.append(col)
    return out


# ---------------------------------------------------------------------------
# 2. BBox / outline resolution, cropping, and multi-channel composition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CellCropResult:
    """Single-cell thumbnail payload produced by :func:`extract_cell_crop`."""

    cell_uid: int
    fov_id: int
    frame: int
    label: int
    bbox_yx: tuple[int, int, int, int]
    crop_origin_yx: tuple[int, int]
    image_rgb: np.ndarray  # (H, W, 3) uint8
    outline_local_yx: np.ndarray | None  # (N, 2) float32 in crop coords (y, x)
    sort_column: str | None = None
    sort_value: Any = None
    qc_flag: str = "valid"
    caption: str = ""


def _clip_bbox_yx(
    bbox: tuple[int, int, int, int],
    shape: tuple[int, int] | None,
) -> tuple[int, int, int, int] | None:
    y0, y1, x0, x1 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    if shape is not None:
        h, w = int(shape[0]), int(shape[1])
        y0 = max(0, min(y0, h))
        y1 = max(0, min(y1, h))
        x0 = max(0, min(x0, w))
        x1 = max(0, min(x1, w))
    if y1 <= y0 or x1 <= x0:
        return None
    return (y0, y1, x0, x1)


def resolve_cell_bbox(
    row: Mapping[str, Any],
    *,
    shape: tuple[int, int] | None = None,
    bbox_cache: LabelBBoxCache | None = None,
    labels_2d: np.ndarray | None = None,
    fallback_half_size: int = 16,
) -> tuple[int, int, int, int] | None:
    """Resolve cell ``(y0, y1, x0, x1)`` pixel bbox with O(1) ``LabelBBoxCache`` priority.

    Resolution order:
    1. ``bbox_cache.bbox(label)`` (O(1), reflects live A/B label edits).
    2. ``row["bbox"]`` struct ``{x0, y0, x1, y1}`` (canonical ``momia3.schema.BBOX_T``)
       or flat ``(y0, y1, x0, x1)`` / ``bbox-0..3`` columns.
    3. ``row["centroid"]`` struct ``{x, y}`` or flat ``centroid_x``/``centroid_y``
       expanded by ``±fallback_half_size``.
    4. Fallback scan of ``labels_2d`` only when cache and table geometry are absent.
    """
    if shape is None and labels_2d is not None and labels_2d.ndim == 2:
        shape = (int(labels_2d.shape[0]), int(labels_2d.shape[1]))
    if shape is None and bbox_cache is not None and bbox_cache.shape != (0, 0):
        shape = bbox_cache.shape

    label = int(row.get("label") or 0)
    if label > 0 and bbox_cache is not None:
        bb = bbox_cache.bbox(label, pad=0)
        if bb is not None:
            return _clip_bbox_yx(bb, shape)

    # Canonical Arrow/Polars struct bbox: {"x0", "y0", "x1", "y1"}
    raw_bb = row.get("bbox")
    if isinstance(raw_bb, Mapping):
        if all(raw_bb.get(k) is not None for k in ("x0", "y0", "x1", "y1")):
            bb = (int(raw_bb["y0"]), int(raw_bb["y1"]), int(raw_bb["x0"]), int(raw_bb["x1"]))
            clipped = _clip_bbox_yx(bb, shape)
            if clipped is not None:
                return clipped
    elif isinstance(raw_bb, (tuple, list)) and len(raw_bb) == 4 and all(v is not None for v in raw_bb):
        bb = (int(raw_bb[0]), int(raw_bb[1]), int(raw_bb[2]), int(raw_bb[3]))
        clipped = _clip_bbox_yx(bb, shape)
        if clipped is not None:
            return clipped

    # Flat bbox columns (y0/y1/x0/x1 or regionprops bbox-0..3)
    if all(row.get(k) is not None for k in ("y0", "y1", "x0", "x1")):
        bb = (int(row["y0"]), int(row["y1"]), int(row["x0"]), int(row["x1"]))
        clipped = _clip_bbox_yx(bb, shape)
        if clipped is not None:
            return clipped
    if all(row.get(k) is not None for k in ("bbox-0", "bbox-1", "bbox-2", "bbox-3")):
        bb = (int(row["bbox-0"]), int(row["bbox-2"]), int(row["bbox-1"]), int(row["bbox-3"]))
        clipped = _clip_bbox_yx(bb, shape)
        if clipped is not None:
            return clipped

    # Centroid fallback
    cx: float | None = None
    cy: float | None = None
    raw_cent = row.get("centroid")
    if isinstance(raw_cent, Mapping) and raw_cent.get("x") is not None and raw_cent.get("y") is not None:
        cx, cy = float(raw_cent["x"]), float(raw_cent["y"])
    elif row.get("centroid_x") is not None and row.get("centroid_y") is not None:
        cx, cy = float(row["centroid_x"]), float(row["centroid_y"])
    elif row.get("centroid-1") is not None and row.get("centroid-0") is not None:
        cx, cy = float(row["centroid-1"]), float(row["centroid-0"])
    if cx is not None and cy is not None and math.isfinite(cx) and math.isfinite(cy):
        hs = max(2, int(fallback_half_size))
        bb = (int(round(cy)) - hs, int(round(cy)) + hs, int(round(cx)) - hs, int(round(cx)) + hs)
        clipped = _clip_bbox_yx(bb, shape)
        if clipped is not None:
            return clipped

    # Last-resort scan of labels_2d if no cache and no table bbox/centroid
    if label > 0 and labels_2d is not None and labels_2d.ndim == 2:
        ys, xs = np.where(labels_2d == label)
        if ys.size > 0:
            bb = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
            return _clip_bbox_yx(bb, shape)

    return None


def resolve_cell_outline_local(
    row: Mapping[str, Any],
    crop_origin_yx: tuple[int, int],
    *,
    labels_2d: np.ndarray | None = None,
    bbox_cache: LabelBBoxCache | None = None,
) -> np.ndarray | None:
    """Return ``(N, 2)`` float32 cell outline in crop-local ``(y, x)`` coordinates."""
    oy, ox = float(crop_origin_yx[0]), float(crop_origin_yx[1])

    raw_out = row.get("outline")
    if isinstance(raw_out, Mapping):
        xs = raw_out.get("x")
        ys = raw_out.get("y")
        if xs is not None and ys is not None and len(xs) >= 3 and len(xs) == len(ys):
            pts = np.column_stack(
                [
                    np.asarray(ys, dtype=np.float32) - oy,
                    np.asarray(xs, dtype=np.float32) - ox,
                ]
            )
            if np.isfinite(pts).all():
                return pts

    label = int(row.get("label") or 0)
    if label > 0 and labels_2d is not None and labels_2d.ndim == 2:
        from momia3.ops.label_edit import label_contour_points

        pts_yx = label_contour_points(labels_2d, label, cache=bbox_cache)
        if pts_yx is not None and len(pts_yx) >= 3:
            local = pts_yx.astype(np.float32, copy=True)
            local[:, 0] -= oy
            local[:, 1] -= ox
            return local
    return None


def _parse_channel_uris(raw: Any) -> dict[str, str] | None:
    """Decode ``channel_uris`` JSON column into an ordered ``{channel: uri}`` dict."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        out = {str(k): str(v) for k, v in raw.items() if v}
        return out or None
    s = str(raw).strip()
    if not s:
        return None
    try:
        parsed = json.loads(s)
    except Exception:
        return None
    if isinstance(parsed, dict) and parsed:
        out = {str(k): str(v) for k, v in parsed.items() if v}
        return out or None
    return None


def _robust_limits_from_sample(sample: np.ndarray) -> tuple[float, float]:
    """Compute (p1, p99.5) from a 1D pixel sample via O(N) ``np.partition``."""
    if np.issubdtype(sample.dtype, np.floating):
        fin = sample[np.isfinite(sample)]
    else:
        fin = sample
    n = fin.size
    if n == 0:
        return (0.0, 1.0)
    k_lo = max(0, min(n - 1, int(0.01 * (n - 1))))
    k_hi = max(0, min(n - 1, int(0.995 * (n - 1))))
    part = np.partition(fin, (k_lo, k_hi))
    lo_f = float(part[k_lo])
    hi_f = float(part[k_hi])
    if hi_f - lo_f < 1e-6:
        lo_f = float(fin.min())
        hi_f = float(fin.max())
        if hi_f - lo_f < 1e-6:
            hi_f = lo_f + 1.0
    return (lo_f, hi_f)


def _robust_limits(arr: np.ndarray) -> tuple[float, float]:
    """Fast contrast range (p1..p99.5) via >=8x8 strided subsampling (64x fewer px, <1 ms)."""
    a = np.asarray(arr)
    if a.size == 0:
        return (0.0, 1.0)
    if a.ndim == 2:
        h, w = a.shape
        if h >= 128 and w >= 128:
            step = max(8, int(math.sqrt(a.size / 32768.0)))
        else:
            step = 1
        sample = a[::step, ::step].ravel()
    else:
        step = max(1, a.size // 32768)
        sample = a.ravel()[::step]
    return _robust_limits_from_sample(sample)


def _is_brightfield_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _BRIGHTFIELD_TOKENS)


def compose_thumbnail_rgb(
    channel_crops: Mapping[str, np.ndarray],
    *,
    display_mode: Literal["channel", "composite"] = "channel",
    channel_name: str | None = None,
    channel_limits: Mapping[str, tuple[float, float]] | None = None,
    channel_colors: Mapping[str, tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Compose single-channel grayscale or multi-channel pseudo-color RGB ``uint8`` image."""
    if not channel_crops:
        return np.zeros((32, 32, 3), dtype=np.uint8)

    names = list(channel_crops.keys())
    limits = channel_limits or {}

    def _norm(name: str) -> np.ndarray:
        raw = np.asarray(channel_crops[name], dtype=np.float32)
        lo, hi = limits.get(name) or _robust_limits(raw)
        denom = max(float(hi) - float(lo), 1e-6)
        return np.clip((raw - float(lo)) / denom, 0.0, 1.0)

    if display_mode == "channel" or len(names) == 1:
        chosen = channel_name if (channel_name and channel_name in channel_crops) else names[0]
        g = _norm(chosen)
        u8 = np.rint(g * 255.0).astype(np.uint8)
        return np.repeat(u8[..., np.newaxis], 3, axis=2)

    # Multi-channel composite: optional brightfield base + additive fluorescence tints
    first_shape = np.asarray(channel_crops[names[0]]).shape[:2]
    rgb = np.zeros((first_shape[0], first_shape[1], 3), dtype=np.float32)

    bf_names = [n for n in names if _is_brightfield_name(n)]
    fl_names = [n for n in names if n not in bf_names]
    if not fl_names:
        # All look like brightfield: fall back to first channel grayscale
        g = _norm(names[0])
        u8 = np.rint(g * 255.0).astype(np.uint8)
        return np.repeat(u8[..., np.newaxis], 3, axis=2)

    if bf_names:
        base = _norm(bf_names[0]) * 0.68
        rgb[..., 0] = base
        rgb[..., 1] = base
        rgb[..., 2] = base

    colors = channel_colors or {}
    for idx, cname in enumerate(fl_names):
        g = _norm(cname)
        col = colors.get(cname) or DEFAULT_COMPOSITE_COLORS[idx % len(DEFAULT_COMPOSITE_COLORS)]
        rgb[..., 0] += g * float(col[0])
        rgb[..., 1] += g * float(col[1])
        rgb[..., 2] += g * float(col[2])

    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _crop_with_square_pad(
    img_2d: np.ndarray,
    bbox_yx: tuple[int, int, int, int],
    *,
    pad_px: int = 8,
    square: bool = True,
    fill_value: float | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Slice ``bbox_yx`` with ``pad_px`` and optional centered square border padding."""
    arr = np.asarray(img_2d)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    p = max(0, int(pad_px))
    y0, y1, x0, x1 = bbox_yx
    py0, py1 = y0 - p, y1 + p
    px0, px1 = x0 - p, x1 + p

    if square:
        side = max(py1 - py0, px1 - px0, 1)
        cy = 0.5 * (py0 + py1)
        cx = 0.5 * (px0 + px1)
        vy0 = int(math.floor(cy - side * 0.5))
        vx0 = int(math.floor(cx - side * 0.5))
        vy1 = vy0 + side
        vx1 = vx0 + side
    else:
        vy0 = max(0, py0)
        vy1 = min(h, py1)
        vx0 = max(0, px0)
        vx1 = min(w, px1)

    out_h = max(1, vy1 - vy0)
    out_w = max(1, vx1 - vx0)

    sy0 = max(0, vy0)
    sy1 = min(h, vy1)
    sx0 = max(0, vx0)
    sx1 = min(w, vx1)

    if sy0 == vy0 and sy1 == vy1 and sx0 == vx0 and sx1 == vx1:
        return np.asarray(arr[sy0:sy1, sx0:sx1]), (vy0, vx0)

    if fill_value is None:
        if sy1 > sy0 and sx1 > sx0:
            sub = arr[sy0:sy1, sx0:sx1]
            fill_value = float(np.median(sub))
        else:
            fill_value = 0.0

    out = np.full((out_h, out_w), fill_value, dtype=np.float32)
    if sy1 > sy0 and sx1 > sx0:
        dy0 = sy0 - vy0
        dx0 = sx0 - vx0
        out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = arr[sy0:sy1, sx0:sx1]
    return out, (vy0, vx0)


def _format_sort_val(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            return "NaN"
        if abs(fv) >= 1000 or (0 < abs(fv) < 0.01):
            return f"{fv:.2g}"
        return f"{fv:.2f}".rstrip("0").rstrip(".")
    return str(val)


def extract_cell_crop(
    channels_2d: Mapping[str, np.ndarray] | np.ndarray,
    bbox_yx: tuple[int, int, int, int],
    *,
    pad_px: int = 8,
    square: bool = True,
    labels_2d: np.ndarray | None = None,
    bbox_cache: LabelBBoxCache | None = None,
    row: Mapping[str, Any] | None = None,
    display_mode: Literal["channel", "composite"] = "channel",
    channel_name: str | None = None,
    channel_limits: Mapping[str, tuple[float, float]] | None = None,
    channel_colors: Mapping[str, tuple[float, float, float]] | None = None,
    include_outline: bool = True,
    sort_column: str | None = None,
    max_size: int = 256,
) -> CellCropResult:
    """Extract padded single-cell RGB crop + crop-local outline coordinates."""
    if isinstance(channels_2d, np.ndarray):
        ch_map: dict[str, np.ndarray] = {"Phase": channels_2d}
    else:
        ch_map = {str(k): np.asarray(v) for k, v in channels_2d.items()}

    row_dict = dict(row) if row is not None else {}
    limits = dict(channel_limits or {})

    # Determine which channels actually need slicing
    if display_mode == "composite" and len(ch_map) > 1:
        needed = list(ch_map.keys())
    else:
        chosen = channel_name if (channel_name and channel_name in ch_map) else next(iter(ch_map))
        needed = [chosen]

    cropped: dict[str, np.ndarray] = {}
    origin_yx: tuple[int, int] = (bbox_yx[0], bbox_yx[2])
    for cname in needed:
        lim = limits.get(cname)
        fill = float(lim[0]) if (lim is not None and not _is_brightfield_name(cname)) else None
        patch, origin_yx = _crop_with_square_pad(
            ch_map[cname],
            bbox_yx,
            pad_px=pad_px,
            square=square,
            fill_value=fill,
        )
        cropped[cname] = patch

    rgb = compose_thumbnail_rgb(
        cropped,
        display_mode=display_mode,
        channel_name=channel_name,
        channel_limits=limits,
        channel_colors=channel_colors,
    )

    outline_local: np.ndarray | None = None
    if include_outline:
        outline_local = resolve_cell_outline_local(
            row_dict,
            origin_yx,
            labels_2d=labels_2d,
            bbox_cache=bbox_cache,
        )

    # Downsample very large crops (e.g., giant microcolonies) cleanly while scaling outline
    crop_h, crop_w = int(rgb.shape[0]), int(rgb.shape[1])
    if max_size > 0 and max(crop_h, crop_w) > max_size:
        stride = max(2, int(math.ceil(max(crop_h, crop_w) / float(max_size))))
        rgb = np.ascontiguousarray(rgb[::stride, ::stride])
        if outline_local is not None:
            outline_local = outline_local / float(stride)

    cell_uid = int(row_dict.get("cell_uid") or row_dict.get("cell_key") or row_dict.get("label") or 0)
    fov_id = int(row_dict.get("fov_id") or 0)
    frame = int(row_dict.get("frame") or 0)
    label = int(row_dict.get("label") or 0)
    qc_flag = str(row_dict.get("qc_flag") or "valid")
    sort_val = row_dict.get(sort_column) if sort_column and sort_column in row_dict else None

    cap_parts = [f"#{label}"]
    if fov_id > 0 or ("fov_id" in row_dict and row_dict.get("fov_id") is not None):
        cap_parts.append(f"F{fov_id}")
    if sort_column and sort_column not in ("label", "fov_id") and sort_val is not None:
        cap_parts.append(_format_sort_val(sort_val))
    caption = " · ".join(cap_parts)

    return CellCropResult(
        cell_uid=cell_uid,
        fov_id=fov_id,
        frame=frame,
        label=label,
        bbox_yx=bbox_yx,
        crop_origin_yx=origin_yx,
        image_rgb=np.ascontiguousarray(rgb),
        outline_local_yx=outline_local,
        sort_column=sort_column,
        sort_value=sort_val,
        qc_flag=qc_flag,
        caption=caption,
    )


# ---------------------------------------------------------------------------
# 3. Bounded LRU Frame Provider (Active Memory Frame + Lazy momia3.Project)
# ---------------------------------------------------------------------------


@dataclass
class CachedFrame:
    """In-memory frame bundle cached per ``(fov_id, frame)``."""

    fov_id: int
    frame: int
    channels: dict[str, np.ndarray]
    labels_2d: np.ndarray | None
    bbox_cache: LabelBBoxCache | None
    channel_limits: dict[str, tuple[float, float]]
    channel_order: tuple[str, ...] = field(default_factory=tuple)

    @property
    def shape(self) -> tuple[int, int]:
        if self.channels:
            arr = next(iter(self.channels.values()))
            return (int(arr.shape[0]), int(arr.shape[1]))
        if self.labels_2d is not None and self.labels_2d.ndim == 2:
            return (int(self.labels_2d.shape[0]), int(self.labels_2d.shape[1]))
        return (0, 0)


class GalleryFrameProvider:
    """Thread-safe bounded LRU frame cache uniting active viewer frames and ``Project``.

    Optimized for large multi-FOV projects (e.g. 1,000+ FOVs of 2208x2752 images):
    - Caches ``fovs.parquet`` metadata and calibration flags once on ``set_project``.
    - Loads only the requested channel(s) on demand (never decodes unused channels).
    - Fast path skips full-frame ``labels`` decompression and full-image
      ``LabelBBoxCache`` builds whenever table rows carry ``bbox``/``centroid``;
      when ``outline`` is missing in table rows and outline overlay is enabled,
      reads only a tiny local Zarr chunk slice around the cell's bbox.
    - Independently caches strided ``(fov_id, frame, channel) -> (lo, hi)``
      contrast limits (capacity 512) to avoid recomputing percentiles.
    - Supports multi-threaded per-FOV parallel prefetch + progressive batching.
    """

    def __init__(
        self,
        project: Any | None = None,
        *,
        calibrated: bool = False,
        labels_layer: str | None = None,
        max_frames: int = 16,
        max_limits_cache: int = 512,
    ) -> None:
        self._lock = threading.RLock()
        self._project: Any | None = None
        self._calibrated = bool(calibrated)
        self._labels_layer = labels_layer
        self._max_frames = max(1, int(max_frames))
        self._max_limits_cache = max(256, int(max_limits_cache))
        self._memory_frames: dict[tuple[int, int], CachedFrame] = {}
        self._lru_cache: OrderedDict[tuple[int, int], CachedFrame] = OrderedDict()
        self._limits_cache: OrderedDict[tuple[int, int, str], tuple[float, float]] = OrderedDict()
        self._fov_meta_cache: dict[int, dict[str, Any]] = {}
        self._cal_info: dict[str, set[str]] = {"basic": set(), "picasso": set(), "alignment": set()}
        self._resolved_label_layers: dict[int, str | None] = {}
        self._zarr_v3_meta_cache: dict[tuple[int, str | None], dict[str, Any] | None] = {}
        self._zstd_codec: Any | None = None
        self.full_label_loads: int = 0
        if project is not None:
            self.set_project(project, calibrated=calibrated, labels_layer=labels_layer)

    @property
    def project(self) -> Any | None:
        return self._project

    @property
    def max_frames(self) -> int:
        return self._max_frames

    def set_project(
        self,
        project: Any | None,
        *,
        calibrated: bool = False,
        labels_layer: str | None = None,
    ) -> None:
        fov_meta: dict[int, dict[str, Any]] = {}
        cal_info: dict[str, set[str]] = {"basic": set(), "picasso": set(), "alignment": set()}
        if project is not None:
            try:
                fov_df = project.fovs
                for row in fov_df.iter_rows(named=True):
                    fid = int(row["fov_id"])
                    fov_meta[fid] = dict(row)
            except Exception:
                fov_meta = {}
            try:
                cals = project.list_calibrations()
                for k in ("basic", "picasso", "alignment"):
                    cal_info[k] = set(str(x) for x in cals.get(k, ()))
            except Exception:
                pass
        with self._lock:
            self._project = project
            self._calibrated = bool(calibrated)
            self._labels_layer = labels_layer
            self._lru_cache.clear()
            self._limits_cache.clear()
            self._fov_meta_cache = fov_meta
            self._cal_info = cal_info
            self._resolved_label_layers.clear()
            self._zarr_v3_meta_cache.clear()

    def set_memory_frame(
        self,
        channels: Mapping[str, np.ndarray],
        labels_2d: np.ndarray | None = None,
        *,
        fov_id: int = 0,
        frame: int = 0,
        channel_limits: Mapping[str, tuple[float, float]] | None = None,
        bbox_cache: LabelBBoxCache | None = None,
    ) -> CachedFrame:
        """Register an active 2D viewer frame directly (no disk I/O required)."""
        ch_dict = {str(k): np.asarray(v) for k, v in channels.items() if np.asarray(v).ndim == 2}
        limits = {k: tuple(v) for k, v in (channel_limits or {}).items()}
        for cname, arr in ch_dict.items():
            if cname not in limits:
                limits[cname] = _robust_limits(arr)
        lbl = np.asarray(labels_2d) if (labels_2d is not None and np.asarray(labels_2d).ndim == 2) else None
        if bbox_cache is not None:
            cache = bbox_cache
        elif lbl is not None:
            from momia3.ops.label_edit import LabelBBoxCache

            cache = LabelBBoxCache(lbl)
        else:
            cache = None
        entry = CachedFrame(
            fov_id=int(fov_id),
            frame=int(frame),
            channels=ch_dict,
            labels_2d=lbl,
            bbox_cache=cache,
            channel_limits=limits,
            channel_order=tuple(ch_dict.keys()),
        )
        with self._lock:
            self._memory_frames[(int(fov_id), int(frame))] = entry
            self._lru_cache.pop((int(fov_id), int(frame)), None)
            for cname, lim in limits.items():
                self._store_limit_locked(int(fov_id), int(frame), cname, lim)
        return entry

    def _store_limit_locked(self, fov_id: int, frame: int, channel: str, lim: tuple[float, float]) -> None:
        key = (int(fov_id), int(frame), str(channel))
        self._limits_cache[key] = lim
        self._limits_cache.move_to_end(key)
        while len(self._limits_cache) > self._max_limits_cache:
            self._limits_cache.popitem(last=False)

    def _get_or_compute_limit(self, fov_id: int, frame: int, channel: str, arr_2d: np.ndarray) -> tuple[float, float]:
        key = (int(fov_id), int(frame), str(channel))
        with self._lock:
            cached = self._limits_cache.get(key)
            if cached is not None:
                self._limits_cache.move_to_end(key)
                return cached
        lim = _robust_limits(arr_2d)
        with self._lock:
            self._store_limit_locked(fov_id, frame, channel, lim)
        return lim

    def clear_memory_frames(self) -> None:
        with self._lock:
            self._memory_frames.clear()

    def clear_cache(self) -> None:
        with self._lock:
            self._lru_cache.clear()
            self._limits_cache.clear()
            self._resolved_label_layers.clear()
            self._zarr_v3_meta_cache.clear()

    def cached_frame_keys(self) -> list[tuple[int, int]]:
        with self._lock:
            return list(self._lru_cache.keys())

    def limits_cache_size(self) -> int:
        with self._lock:
            return len(self._limits_cache)

    def available_channels(self) -> list[str]:
        with self._lock:
            if self._memory_frames:
                first = next(iter(self._memory_frames.values()))
                if first.channel_order:
                    return list(first.channel_order)
            if self._project is not None and getattr(self._project, "channels", ()):
                return [str(c) for c in self._project.channels]
            if self._lru_cache:
                first = next(iter(self._lru_cache.values()))
                if first.channel_order:
                    return list(first.channel_order)
            return []

    def _open_project_raw_fast(self, project: Any, fov_id: int) -> Any:
        """Open raw FOV image while bypassing repeated ``fovs.parquet`` disk reads."""
        with self._lock:
            row = self._fov_meta_cache.get(int(fov_id))
        if row is not None and not row.get("channel_uris"):
            try:
                from momia3 import io as _io

                path = project.resolve_source_uri(row["source_uri"])
                return _io.open_image(path, scene=int(row.get("scene_index") or 0))
            except Exception:
                pass
        return project.open_raw_fov(int(fov_id))

    def _has_calibration_fast(self, fov_id: int) -> bool:
        with self._lock:
            if not self._calibrated:
                return False
            row = self._fov_meta_cache.get(int(fov_id))
            batch_id = row.get("batch_id") if row else None
            basic_key = str(batch_id) if batch_id else "default"
            if basic_key in self._cal_info["basic"]:
                return True
            if batch_id and str(batch_id) in self._cal_info["picasso"]:
                return True
            if "channel_drift" in self._cal_info["alignment"]:
                return True
            return False

    def _resolve_label_layer_cached(self, project: Any, fov_id: int, preferred: str | None) -> str | None:
        fid = int(fov_id)
        with self._lock:
            if fid in self._resolved_label_layers:
                return self._resolved_label_layers[fid]
        resolved: str | None = None
        try:
            if project.has_labels(fid):
                resolved = project.resolve_labels_layer(fid, preferred=preferred)
        except Exception:
            resolved = None
        with self._lock:
            self._resolved_label_layers[fid] = resolved
        return resolved

    def _get_zarr_v3_label_meta(
        self,
        project: Any,
        fov_id: int,
        preferred: str | None,
    ) -> dict[str, Any] | None:
        """Cache Zarr v3 array metadata for direct single-chunk local label reads."""
        cache_key = (int(fov_id), preferred)
        with self._lock:
            if cache_key in self._zarr_v3_meta_cache:
                return self._zarr_v3_meta_cache[cache_key]

        meta_out: dict[str, Any] | None = None
        try:
            proj_root = getattr(project, "root", None)
            if proj_root is not None:
                zroot = Path(proj_root) / "derived.zarr"
                fov_dir = zroot / f"fov_{int(fov_id)}"
                if preferred is None or str(preferred).strip().lower() in ("", "default"):
                    arr_dir = fov_dir / "labels"
                else:
                    arr_dir = fov_dir / "label_layers" / str(preferred).strip()
                mfile = arr_dir / "zarr.json"
                if mfile.is_file():
                    raw_meta = json.loads(mfile.read_bytes())
                    if (
                        raw_meta.get("zarr_format") == 3
                        and raw_meta.get("node_type") == "array"
                        and raw_meta.get("chunk_grid", {}).get("name") == "regular"
                        and raw_meta.get("chunk_key_encoding", {}).get("name") == "default"
                    ):
                        codecs = raw_meta.get("codecs") or []
                        endian = "<"
                        comp = "none"
                        ok_codecs = True
                        for c in codecs:
                            cname = str(c.get("name") or "")
                            if cname == "bytes":
                                endian = ">" if c.get("configuration", {}).get("endian") == "big" else "<"
                            elif cname == "zstd":
                                comp = "zstd"
                            else:
                                ok_codecs = False
                                break
                        dt_map = {
                            "uint8": "u1",
                            "int8": "i1",
                            "uint16": "u2",
                            "int16": "i2",
                            "uint32": "u4",
                            "int32": "i4",
                            "uint64": "u8",
                            "int64": "i8",
                        }
                        dt_code = dt_map.get(str(raw_meta.get("data_type") or ""))
                        shape = tuple(int(s) for s in raw_meta.get("shape", ()))
                        chunks = tuple(
                            int(s) for s in raw_meta.get("chunk_grid", {}).get("configuration", {}).get("chunk_shape", ())
                        )
                        sep = str(raw_meta.get("chunk_key_encoding", {}).get("configuration", {}).get("separator", "/"))
                        if ok_codecs and dt_code is not None and len(shape) in (2, 3) and len(chunks) == len(shape):
                            if comp == "zstd":
                                with self._lock:
                                    if self._zstd_codec is None:
                                        import numcodecs

                                        self._zstd_codec = numcodecs.Zstd()
                            meta_out = {
                                "arr_dir": arr_dir,
                                "shape": shape,
                                "chunks": chunks,
                                "dtype": np.dtype(endian + dt_code),
                                "comp": comp,
                                "sep": sep,
                                "fill_value": int(raw_meta.get("fill_value") or 0),
                            }
        except Exception:
            meta_out = None

        with self._lock:
            self._zarr_v3_meta_cache[cache_key] = meta_out
        return meta_out

    def _read_zarr_v3_label_slice(
        self,
        project: Any,
        fov_id: int,
        frame: int,
        bbox_yx: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, int, int] | None:
        """Directly decode ONLY the 1–4 Zarr v3 label chunks intersecting ``bbox_yx``."""
        meta = self._get_zarr_v3_label_meta(project, fov_id, self._labels_layer)
        if meta is None:
            return None
        try:
            shape = meta["shape"]
            chunks = meta["chunks"]
            dt = meta["dtype"]
            comp = meta["comp"]
            sep = meta["sep"]
            arr_dir: Path = meta["arr_dir"]
            h, w = shape[-2], shape[-1]
            ch, cw = chunks[-2], chunks[-1]
            y0, y1, x0, x1 = bbox_yx
            ly0 = max(0, int(y0) - 2)
            ly1 = min(h, int(y1) + 2)
            lx0 = max(0, int(x0) - 2)
            lx1 = min(w, int(x1) + 2)
            if ly1 <= ly0 or lx1 <= lx0:
                return None

            is_3d = len(shape) == 3
            if is_3d:
                ct = chunks[0]
                t_idx = max(0, min(int(frame), shape[0] - 1))
                tc = t_idx // ct
                t_local = t_idx - tc * ct
            else:
                ct = 1
                tc = 0
                t_local = 0

            cy0, cy1 = ly0 // ch, (ly1 - 1) // ch
            cx0, cx1 = lx0 // cw, (lx1 - 1) // cw
            sub = np.full((ly1 - ly0, lx1 - lx0), meta["fill_value"], dtype=dt)
            codec = self._zstd_codec

            for cy in range(cy0, cy1 + 1):
                for cx in range(cx0, cx1 + 1):
                    if sep == "/":
                        cpath = (arr_dir / "c" / str(tc) / str(cy) / str(cx)) if is_3d else (arr_dir / "c" / str(cy) / str(cx))
                    else:
                        cname = f"{tc}{sep}{cy}{sep}{cx}" if is_3d else f"{cy}{sep}{cx}"
                        cpath = arr_dir / "c" / cname
                    if not cpath.is_file():
                        continue
                    raw = cpath.read_bytes()
                    if comp == "zstd":
                        raw = codec.decode(raw)
                    if is_3d:
                        chunk_arr = np.frombuffer(raw, dtype=dt).reshape((ct, ch, cw))[t_local]
                    else:
                        chunk_arr = np.frombuffer(raw, dtype=dt).reshape((ch, cw))
                    oy0 = max(ly0, cy * ch)
                    oy1 = min(ly1, (cy + 1) * ch)
                    ox0 = max(lx0, cx * cw)
                    ox1 = min(lx1, (cx + 1) * cw)
                    sub[oy0 - ly0 : oy1 - ly0, ox0 - lx0 : ox1 - lx0] = chunk_arr[
                        oy0 - cy * ch : oy1 - cy * ch, ox0 - cx * cw : ox1 - cx * cw
                    ]
            return sub, ly0, lx0
        except Exception:
            return None

    def _extract_local_zarr_outline(
        self,
        project: Any,
        fov_id: int,
        frame: int,
        label: int,
        bbox_yx: tuple[int, int, int, int],
        crop_origin_yx: tuple[int, int],
    ) -> np.ndarray | None:
        """Read ONLY a tiny local Zarr chunk slice around ``bbox_yx`` to extract cell contour."""
        if label <= 0:
            return None
        sub: np.ndarray | None = None
        ly0 = 0
        lx0 = 0

        # Fast path: direct Zarr v3 chunk decode (bypasses ~20 ms/FOV zarr.open_array overhead)
        fast = self._read_zarr_v3_label_slice(project, fov_id, frame, bbox_yx)
        if fast is not None:
            sub, ly0, lx0 = fast
        else:
            resolved = self._resolve_label_layer_cached(project, fov_id, self._labels_layer)
            if resolved is None:
                return None
            try:
                z_arr = project.store.labels(int(fov_id), layer=resolved)
                h, w = int(z_arr.shape[-2]), int(z_arr.shape[-1])
                y0, y1, x0, x1 = bbox_yx
                ly0 = max(0, int(y0) - 2)
                ly1 = min(h, int(y1) + 2)
                lx0 = max(0, int(x0) - 2)
                lx1 = min(w, int(x1) + 2)
                if ly1 <= ly0 or lx1 <= lx0:
                    return None
                if z_arr.ndim == 3:
                    t_idx = max(0, min(int(frame), int(z_arr.shape[0]) - 1))
                    sub = np.asarray(z_arr[t_idx, ly0:ly1, lx0:lx1])
                elif z_arr.ndim == 2:
                    sub = np.asarray(z_arr[ly0:ly1, lx0:lx1])
                else:
                    return None
            except Exception:
                return None

        try:
            mask = (sub == int(label)).astype(np.float32)
            if not np.any(mask):
                return None
            from skimage import measure as ski_measure

            contours = ski_measure.find_contours(mask, level=0.5)
            if not contours:
                return None
            longest = max(contours, key=len)
            pts = np.asarray(longest, dtype=np.float32)
            pts[:, 0] += float(ly0 - crop_origin_yx[0])
            pts[:, 1] += float(lx0 - crop_origin_yx[1])
            return pts
        except Exception:
            return None

    def get_frame(
        self,
        fov_id: int,
        frame: int = 0,
        *,
        display_mode: Literal["channel", "composite"] = "channel",
        channel_name: str | None = None,
        load_full_labels: bool = False,
    ) -> CachedFrame | None:
        """Fetch ``(fov_id, frame)`` from memory or lazily from ``Project`` with LRU caching.

        By default, ``load_full_labels=False`` skips full-frame ``labels`` decompression
        and full-image ``LabelBBoxCache`` construction on Project FOVs, and decodes only
        the requested channel(s) on demand.
        """
        key = (int(fov_id), int(frame))
        with self._lock:
            if key in self._memory_frames:
                return self._memory_frames[key]
            cached = self._lru_cache.get(key)
            if cached is not None:
                self._lru_cache.move_to_end(key)
                need_more_channels = False
                if display_mode == "composite":
                    if len(cached.channels) < len(cached.channel_order):
                        need_more_channels = True
                elif channel_name and channel_name in cached.channel_order and channel_name not in cached.channels:
                    need_more_channels = True
                need_labels = load_full_labels and cached.labels_2d is None
                if not need_more_channels and not need_labels:
                    return cached
            proj = self._project
            use_cal = self._calibrated
            lbl_layer = self._labels_layer

        if proj is None:
            with self._lock:
                if len(self._memory_frames) == 1:
                    return next(iter(self._memory_frames.values()))
            return None

        loaded = self._load_project_frame(
            proj,
            int(fov_id),
            int(frame),
            use_cal,
            lbl_layer,
            existing=cached,
            display_mode=display_mode,
            channel_name=channel_name,
            load_full_labels=load_full_labels,
        )
        if loaded is None:
            return None

        with self._lock:
            self._lru_cache[key] = loaded
            self._lru_cache.move_to_end(key)
            while len(self._lru_cache) > self._max_frames:
                self._lru_cache.popitem(last=False)
        return loaded

    @staticmethod
    def _close_loaded_handles(loaded: Any) -> None:
        keep = getattr(loaded, "keepalive", None)
        if keep is None:
            return
        items = keep if isinstance(keep, (tuple, list)) else (keep,)
        for obj in items:
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def _load_tiff_fast(
        self,
        path: Path,
        scene_index: int,
        frame: int,
        *,
        project_channels: tuple[str, ...],
        display_mode: Literal["channel", "composite"],
        channel_name: str | None,
    ) -> tuple[dict[str, np.ndarray], tuple[str, ...]] | None:
        """Fast direct ``tifffile.TiffFile`` read bypassing Zarr/OME-XML overhead & leaking handles."""
        low = path.name.lower()
        if not any(low.endswith(sfx) for sfx in (".tif", ".tiff")):
            return None
        try:
            import tifffile

            with tifffile.TiffFile(str(path)) as tif:
                if not tif.series or scene_index >= len(tif.series):
                    return None
                series = tif.series[scene_index]
                axes = str(series.axes or "").upper()
                shape = tuple(int(s) for s in series.shape)
                if len(shape) < 2:
                    return None

                if "C" in axes:
                    c_pos = axes.index("C")
                    n_ch = shape[c_pos]
                else:
                    c_pos = -1
                    n_ch = 1

                if project_channels and len(project_channels) == n_ch:
                    all_names = tuple(project_channels)
                elif n_ch == 1:
                    all_names = (project_channels[0],) if project_channels else ("Channel 0",)
                else:
                    all_names = tuple(f"Channel {i}" for i in range(n_ch))

                if display_mode == "composite":
                    target_indices = list(range(n_ch))
                elif channel_name and channel_name in all_names:
                    target_indices = [all_names.index(channel_name)]
                else:
                    target_indices = [0]

                out: dict[str, np.ndarray] = {}
                # Single-plane 2D fast path (most common in high-throughput plate screens!)
                if len(shape) == 2:
                    arr2d = np.asarray(series.asarray())
                    out[all_names[0]] = arr2d
                    return out, all_names

                # Multi-page CYX / TYX / TCYX fast path via direct series/page indexing
                pages = getattr(series, "pages", None)
                if pages is not None and len(axes) == 3 and axes == "CYX" and len(pages) == n_ch:
                    for ci in target_indices:
                        out[all_names[ci]] = np.asarray(pages[ci].asarray())
                    return out, all_names

                full = np.asarray(series.asarray())
                for ci in target_indices:
                    sub = np.take(full, ci, axis=c_pos) if c_pos >= 0 else full
                    sub_axes = axes.replace("C", "") if c_pos >= 0 else axes
                    arr2d = _slice_2d(sub, sub_axes, t=int(frame))
                    if arr2d.ndim == 2:
                        out[all_names[ci]] = arr2d
                return out, all_names
        except Exception:
            return None

    def _load_project_frame(
        self,
        project: Any,
        fov_id: int,
        frame: int,
        calibrated: bool,
        labels_layer: str | None,
        *,
        existing: CachedFrame | None = None,
        display_mode: Literal["channel", "composite"] = "channel",
        channel_name: str | None = None,
        load_full_labels: bool = False,
    ) -> CachedFrame | None:
        channels: dict[str, np.ndarray] = dict(existing.channels) if existing is not None else {}
        limits: dict[str, tuple[float, float]] = dict(existing.channel_limits) if existing is not None else {}
        channel_order: tuple[str, ...] = existing.channel_order if existing is not None else ()

        need_channels = (
            existing is None
            or (display_mode == "composite" and len(channels) < len(channel_order))
            or (channel_name is not None and channel_name not in channels)
        )
        if need_channels:
            has_any_cal = calibrated and self._has_calibration_fast(fov_id)
            used_fast_tiff = False
            if not has_any_cal:
                with self._lock:
                    row = self._fov_meta_cache.get(int(fov_id))
                if row is not None:
                    ch_uris = _parse_channel_uris(row.get("channel_uris"))
                    scene_idx = int(row.get("scene_index") or 0)
                    if ch_uris:
                        try:
                            all_names = tuple(ch_uris.keys())
                            channel_order = all_names
                            if display_mode == "composite":
                                target_names = list(all_names)
                            elif channel_name and channel_name in ch_uris:
                                target_names = [channel_name]
                            else:
                                target_names = [all_names[0]]
                            all_ok = True
                            for cname in target_names:
                                if cname in channels:
                                    continue
                                ch_path = project.resolve_source_uri(ch_uris[cname])
                                fast_res = self._load_tiff_fast(
                                    ch_path,
                                    scene_idx,
                                    int(frame),
                                    project_channels=(cname,),
                                    display_mode="channel",
                                    channel_name=cname,
                                )
                                if fast_res is None or cname not in fast_res[0]:
                                    all_ok = False
                                    break
                                arr_2d = fast_res[0][cname]
                                channels[cname] = arr_2d
                                limits[cname] = self._get_or_compute_limit(fov_id, frame, cname, arr_2d)
                            if all_ok and target_names:
                                used_fast_tiff = True
                        except Exception:
                            used_fast_tiff = False
                    else:
                        try:
                            resolved_path = project.resolve_source_uri(row["source_uri"])
                            proj_chs = tuple(str(c) for c in getattr(project, "channels", ()))
                            fast_res = self._load_tiff_fast(
                                resolved_path,
                                scene_idx,
                                int(frame),
                                project_channels=proj_chs,
                                display_mode=display_mode,
                                channel_name=channel_name,
                            )
                            if fast_res is not None:
                                ch_loaded, all_names = fast_res
                                channel_order = all_names
                                for cname, arr_2d in ch_loaded.items():
                                    if cname not in channels:
                                        channels[cname] = arr_2d
                                        limits[cname] = self._get_or_compute_limit(fov_id, frame, cname, arr_2d)
                                used_fast_tiff = True
                        except Exception:
                            used_fast_tiff = False

            if not used_fast_tiff:
                try:
                    raw_loaded = self._open_project_raw_fast(project, int(fov_id))
                except Exception:
                    return existing
                try:
                    all_names = tuple(str(ch.name) for ch in raw_loaded.channels)
                    channel_order = all_names
                    if display_mode == "composite":
                        target_names = list(all_names)
                    elif channel_name and channel_name in all_names:
                        target_names = [channel_name]
                    elif all_names:
                        target_names = [all_names[0]]
                    else:
                        target_names = []

                    name_to_ch = {str(ch.name): ch for ch in raw_loaded.channels}
                    for cname in target_names:
                        if cname in channels:
                            continue
                        ch = name_to_ch.get(cname)
                        if ch is None:
                            continue
                        try:
                            if has_any_cal:
                                arr = project.get_calibrated_frame(int(fov_id), cname, t=int(frame))
                            else:
                                arr = _slice_2d(ch.data, raw_loaded.axes, t=int(frame))
                        except Exception:
                            continue
                        arr_2d = np.asarray(arr)
                        if arr_2d.ndim == 2:
                            channels[cname] = arr_2d
                            limits[cname] = self._get_or_compute_limit(fov_id, frame, cname, arr_2d)
                finally:
                    self._close_loaded_handles(raw_loaded)

        labels_2d: np.ndarray | None = existing.labels_2d if existing is not None else None
        bbox_cache: LabelBBoxCache | None = existing.bbox_cache if existing is not None else None
        if load_full_labels and labels_2d is None:
            resolved = self._resolve_label_layer_cached(project, fov_id, labels_layer)
            if resolved is not None:
                try:
                    lbl = project.get_labels(int(fov_id), t=int(frame), layer=resolved)
                    lbl_arr = np.asarray(lbl)
                    if lbl_arr.ndim == 2:
                        from momia3.ops.label_edit import LabelBBoxCache

                        labels_2d = lbl_arr
                        bbox_cache = LabelBBoxCache(lbl_arr)
                        with self._lock:
                            self.full_label_loads += 1
                except Exception:
                    labels_2d = None
                    bbox_cache = None

        if not channels and labels_2d is None:
            return None

        return CachedFrame(
            fov_id=int(fov_id),
            frame=int(frame),
            channels=channels,
            labels_2d=labels_2d,
            bbox_cache=bbox_cache,
            channel_limits=limits,
            channel_order=channel_order or tuple(channels.keys()),
        )

    def crop_cell_row(
        self,
        row: Mapping[str, Any],
        *,
        pad_px: int = 8,
        square: bool = True,
        display_mode: Literal["channel", "composite"] = "channel",
        channel_name: str | None = None,
        include_outline: bool = True,
        sort_column: str | None = None,
        max_size: int = 256,
    ) -> CellCropResult | None:
        """Lazily load needed channel(s) and extract one single-cell thumbnail."""
        fov_id = int(row.get("fov_id") or 0)
        frame = int(row.get("frame") or 0)
        label = int(row.get("label") or 0)

        # Fast-path: check if row already has bbox/centroid so we NEVER decompress full labels!
        row_bbox_hint = resolve_cell_bbox(row)
        need_full_labels = row_bbox_hint is None
        bundle = self.get_frame(
            fov_id,
            frame,
            display_mode=display_mode,
            channel_name=channel_name,
            load_full_labels=need_full_labels,
        )
        if bundle is None or not bundle.channels:
            return None
        bbox = resolve_cell_bbox(
            row,
            shape=bundle.shape,
            bbox_cache=bundle.bbox_cache,
            labels_2d=bundle.labels_2d,
        )
        if bbox is None:
            return None

        crop = extract_cell_crop(
            bundle.channels,
            bbox,
            pad_px=pad_px,
            square=square,
            labels_2d=bundle.labels_2d,
            bbox_cache=bundle.bbox_cache,
            row=row,
            display_mode=display_mode,
            channel_name=channel_name,
            channel_limits=bundle.channel_limits,
            include_outline=include_outline,
            sort_column=sort_column,
            max_size=max_size,
        )

        # If outline overlay is requested, table row had no outline, and labels weren't in RAM,
        # read ONLY the tiny local Zarr chunk around bbox instead of decompressing the full frame!
        if (
            include_outline
            and crop.outline_local_yx is None
            and bundle.labels_2d is None
            and self._project is not None
            and label > 0
        ):
            local_out = self._extract_local_zarr_outline(
                self._project,
                fov_id,
                frame,
                label,
                bbox,
                crop.crop_origin_yx,
            )
            if local_out is not None:
                # Apply same stride scaling if crop was downsampled by max_size
                raw_side = max(bbox[1] - bbox[0] + 2 * max(0, int(pad_px)), bbox[3] - bbox[2] + 2 * max(0, int(pad_px)), 1)
                if max_size > 0 and raw_side > max_size:
                    stride = max(2, int(math.ceil(raw_side / float(max_size))))
                    local_out = local_out / float(stride)
                crop = CellCropResult(
                    cell_uid=crop.cell_uid,
                    fov_id=crop.fov_id,
                    frame=crop.frame,
                    label=crop.label,
                    bbox_yx=crop.bbox_yx,
                    crop_origin_yx=crop.crop_origin_yx,
                    image_rgb=crop.image_rgb,
                    outline_local_yx=local_out,
                    sort_column=crop.sort_column,
                    sort_value=crop.sort_value,
                    qc_flag=crop.qc_flag,
                    caption=crop.caption,
                )
        return crop

    def _try_crop_group_direct_tiff(
        self,
        fov_id: int,
        frame: int,
        items: list[tuple[int, Mapping[str, Any]]],
        *,
        pad_px: int,
        square: bool,
        display_mode: Literal["channel", "composite"],
        channel_name: str | None,
        include_outline: bool,
        sort_column: str | None,
        max_size: int,
    ) -> list[tuple[int, CellCropResult]] | None:
        """Ultra-fast strip-seek partial TIFF crop for small cross-FOV groups (<=3 cells/FOV).

        Reads ONLY the exact TIFF strips covering each cell's crop window plus 16 sampled
        strips for frame contrast limits (when uncached), avoiding 12+ MB full-frame reads
        and LRU cache thrashing when brushing cells scattered across 20–36+ large FOVs.
        Returns ``None`` to seamlessly fall back to full-frame cached loading whenever the
        frame is already in RAM/LRU, calibrated, compressed/tiled, multi-frame, or lacks bbox.
        """
        if not items or len(items) > 3 or int(frame) != 0:
            return None
        key = (int(fov_id), int(frame))
        with self._lock:
            proj = self._project
            if proj is None or key in self._memory_frames or key in self._lru_cache:
                return None
            if self._calibrated and self._has_calibration_fast(fov_id):
                return None
            fov_row = self._fov_meta_cache.get(int(fov_id))
        if fov_row is None or int(fov_row.get("scene_index") or 0) != 0:
            return None

        # Require table bbox/centroid on all items in group so we never need full labels
        bboxes_raw: list[tuple[int, int, int, int]] = []
        for _, r in items:
            bb = resolve_cell_bbox(r)
            if bb is None:
                return None
            bboxes_raw.append(bb)

        ch_uris = _parse_channel_uris(fov_row.get("channel_uris"))
        if ch_uris:
            all_names = tuple(ch_uris.keys())
            if display_mode == "composite" and len(all_names) > 1:
                target_names = list(all_names)
            elif channel_name and channel_name in ch_uris:
                target_names = [channel_name]
            else:
                target_names = [all_names[0]]
            path_pairs = [(c, proj.resolve_source_uri(ch_uris[c])) for c in target_names]
        else:
            proj_chs = tuple(str(c) for c in getattr(proj, "channels", ()))
            cname0 = proj_chs[0] if len(proj_chs) == 1 else (channel_name or (proj_chs[0] if proj_chs else "Channel 0"))
            if display_mode == "composite" and len(proj_chs) > 1:
                return None
            path_pairs = [(cname0, proj.resolve_source_uri(fov_row["source_uri"]))]

        for _, p in path_pairs:
            if not p.name.lower().endswith((".tif", ".tiff")):
                return None

        try:
            import tifffile
        except Exception:
            return None

        p_pad = max(0, int(pad_px))
        # Per-cell accumulated channel crops, origins, bboxes, and frame limits
        cell_crops: list[dict[str, np.ndarray]] = [{} for _ in items]
        cell_origins: list[tuple[int, int]] = [(0, 0) for _ in items]
        cell_bboxes: list[tuple[int, int, int, int] | None] = [None for _ in items]
        frame_limits: dict[str, tuple[float, float]] = {}

        for cname, path in path_pairs:
            try:
                with tifffile.TiffFile(str(path)) as tif:
                    if not tif.pages or len(tif.series) > 1:
                        return None
                    pg = tif.pages[0]
                    if (
                        pg.ndim != 2
                        or int(pg.compression) != 1
                        or bool(pg.is_tiled)
                        or int(getattr(pg, "samplesperpixel", 1)) != 1
                    ):
                        return None
                    # Ensure single-plane 2D TIFF (not multi-page CYX/TYX stack)
                    if len(tif.series) == 1 and len(tif.series[0].shape) != 2:
                        return None
                    h, w = int(pg.shape[0]), int(pg.shape[1])
                    rps = int(pg.rowsperstrip)
                    offsets = pg.dataoffsets
                    counts = pg.databytecounts
                    if rps <= 0 or not offsets or len(offsets) != len(counts):
                        return None
                    dt = np.dtype(tif.byteorder + pg.dtype.str[1:])
                    fh = tif.filehandle

                    # Reuse cached contrast limits or sample 16 evenly spaced strips (<0.3 ms)
                    lim_key = (int(fov_id), int(frame), str(cname))
                    with self._lock:
                        lim = self._limits_cache.get(lim_key)
                        if lim is not None:
                            self._limits_cache.move_to_end(lim_key)
                    if lim is None:
                        n_strips = len(offsets)
                        s_idxs = np.linspace(0, n_strips - 1, min(16, n_strips), dtype=np.int64)
                        samps = []
                        for si in s_idxs:
                            idx_i = int(si)
                            fh.seek(int(offsets[idx_i]))
                            raw_s = fh.read(int(counts[idx_i]))
                            samps.append(np.frombuffer(raw_s, dtype=dt)[::8])
                        lim = _robust_limits_from_sample(np.concatenate(samps))
                        with self._lock:
                            self._store_limit_locked(int(fov_id), int(frame), str(cname), lim)
                    frame_limits[cname] = lim

                    is_bf = _is_brightfield_name(cname)
                    for i, (_, row) in enumerate(items):
                        bb = _clip_bbox_yx(bboxes_raw[i], (h, w))
                        if bb is None:
                            return None
                        cell_bboxes[i] = bb
                        y0, y1, x0, x1 = bb
                        py0, py1 = y0 - p_pad, y1 + p_pad
                        px0, px1 = x0 - p_pad, x1 + p_pad
                        if square:
                            side = max(py1 - py0, px1 - px0, 1)
                            cy = 0.5 * (py0 + py1)
                            cx = 0.5 * (px0 + px1)
                            vy0 = int(math.floor(cy - side * 0.5))
                            vx0 = int(math.floor(cx - side * 0.5))
                            vy1 = vy0 + side
                            vx1 = vx0 + side
                        else:
                            vy0 = max(0, py0)
                            vy1 = min(h, py1)
                            vx0 = max(0, px0)
                            vx1 = min(w, px1)

                        sy0, sy1 = max(0, vy0), min(h, vy1)
                        sx0, sx1 = max(0, vx0), min(w, vx1)
                        if sy1 <= sy0 or sx1 <= sx0:
                            patch = np.full((max(1, vy1 - vy0), max(1, vx1 - vx0)), float(lim[0]), dtype=np.float32)
                        else:
                            s0 = sy0 // rps
                            s1 = (sy1 - 1) // rps
                            contiguous = all(
                                int(offsets[k + 1]) == int(offsets[k]) + int(counts[k])
                                for k in range(s0, s1)
                            )
                            if contiguous:
                                total_b = sum(int(counts[k]) for k in range(s0, s1 + 1))
                                fh.seek(int(offsets[s0]))
                                raw = fh.read(total_b)
                            else:
                                parts = []
                                for si in range(s0, s1 + 1):
                                    fh.seek(int(offsets[si]))
                                    parts.append(fh.read(int(counts[si])))
                                raw = b"".join(parts)
                            n_rows = min(h, (s1 + 1) * rps) - s0 * rps
                            strip_arr = np.frombuffer(raw, dtype=dt)[: n_rows * w].reshape(n_rows, w)
                            valid_sub = strip_arr[(sy0 - s0 * rps) : (sy1 - s0 * rps), sx0:sx1]
                            if sy0 == vy0 and sy1 == vy1 and sx0 == vx0 and sx1 == vx1:
                                patch = np.ascontiguousarray(valid_sub)
                            else:
                                fill_val = float(np.median(valid_sub)) if is_bf else float(lim[0])
                                patch = np.full((vy1 - vy0, vx1 - vx0), fill_val, dtype=np.float32)
                                patch[(sy0 - vy0) : (sy1 - vy0), (sx0 - vx0) : (sx1 - vx0)] = valid_sub
                        cell_crops[i][cname] = patch
                        cell_origins[i] = (vy0, vx0)
            except Exception:
                return None

        out: list[tuple[int, CellCropResult]] = []
        for i, (slot_idx, row) in enumerate(items):
            bb = cell_bboxes[i]
            if bb is None or not cell_crops[i]:
                continue
            origin_yx = cell_origins[i]
            rgb = compose_thumbnail_rgb(
                cell_crops[i],
                display_mode=display_mode,
                channel_name=channel_name,
                channel_limits=frame_limits,
            )
            outline_local: np.ndarray | None = None
            label = int(row.get("label") or 0)
            if include_outline:
                outline_local = resolve_cell_outline_local(row, origin_yx)
                if outline_local is None and label > 0:
                    outline_local = self._extract_local_zarr_outline(
                        proj,
                        int(fov_id),
                        int(frame),
                        label,
                        bb,
                        origin_yx,
                    )

            crop_h, crop_w = int(rgb.shape[0]), int(rgb.shape[1])
            if max_size > 0 and max(crop_h, crop_w) > max_size:
                stride = max(2, int(math.ceil(max(crop_h, crop_w) / float(max_size))))
                rgb = np.ascontiguousarray(rgb[::stride, ::stride])
                if outline_local is not None:
                    outline_local = outline_local / float(stride)

            cell_uid = int(row.get("cell_uid") or row.get("cell_key") or label or 0)
            qc_flag = str(row.get("qc_flag") or "valid")
            sort_val = row.get(sort_column) if sort_column and sort_column in row else None
            cap_parts = [f"#{label}"]
            if fov_id > 0 or ("fov_id" in row and row.get("fov_id") is not None):
                cap_parts.append(f"F{fov_id}")
            if sort_column and sort_column not in ("label", "fov_id") and sort_val is not None:
                cap_parts.append(_format_sort_val(sort_val))
            out.append(
                (
                    slot_idx,
                    CellCropResult(
                        cell_uid=cell_uid,
                        fov_id=int(fov_id),
                        frame=int(frame),
                        label=label,
                        bbox_yx=bb,
                        crop_origin_yx=origin_yx,
                        image_rgb=np.ascontiguousarray(rgb),
                        outline_local_yx=outline_local,
                        sort_column=sort_column,
                        sort_value=sort_val,
                        qc_flag=qc_flag,
                        caption=" · ".join(cap_parts),
                    ),
                )
            )
        return out

    def crop_page_progressive(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        pad_px: int = 8,
        square: bool = True,
        display_mode: Literal["channel", "composite"] = "channel",
        channel_name: str | None = None,
        include_outline: bool = True,
        sort_column: str | None = None,
        max_size: int = 256,
        max_workers: int = 6,
        batch_size: int = 6,
        cancel_check: Callable[[], bool] | None = None,
        on_batch: Callable[[list[tuple[int, CellCropResult]]], None] | None = None,
    ) -> list[tuple[int, CellCropResult]]:
        """Group page rows by ``(fov_id, frame)``, crop distinct FOVs in parallel, and stream batches."""
        if not rows:
            return []

        groups: OrderedDict[tuple[int, int], list[tuple[int, Mapping[str, Any]]]] = OrderedDict()
        for slot_idx, row in enumerate(rows):
            key = (int(row.get("fov_id") or 0), int(row.get("frame") or 0))
            groups.setdefault(key, []).append((slot_idx, row))

        def _crop_group(
            grp_key: tuple[int, int],
            items: list[tuple[int, Mapping[str, Any]]],
        ) -> list[tuple[int, CellCropResult]]:
            if cancel_check is not None and cancel_check():
                return []
            fast = self._try_crop_group_direct_tiff(
                grp_key[0],
                grp_key[1],
                items,
                pad_px=pad_px,
                square=square,
                display_mode=display_mode,
                channel_name=channel_name,
                include_outline=include_outline,
                sort_column=sort_column,
                max_size=max_size,
            )
            if fast is not None:
                return fast
            out: list[tuple[int, CellCropResult]] = []
            for s_idx, r in items:
                if cancel_check is not None and cancel_check():
                    break
                c = self.crop_cell_row(
                    r,
                    pad_px=pad_px,
                    square=square,
                    display_mode=display_mode,
                    channel_name=channel_name,
                    include_outline=include_outline,
                    sort_column=sort_column,
                    max_size=max_size,
                )
                if c is not None:
                    out.append((s_idx, c))
            return out

        all_results: list[tuple[int, CellCropResult]] = []
        pending_batch: list[tuple[int, CellCropResult]] = []
        bsize = max(1, int(batch_size))

        def _push(items: list[tuple[int, CellCropResult]]) -> None:
            for item in items:
                all_results.append(item)
                pending_batch.append(item)
                if on_batch is not None and len(pending_batch) >= bsize:
                    on_batch(list(pending_batch))
                    pending_batch.clear()

        n_groups = len(groups)
        n_workers = max(1, min(int(max_workers), n_groups))
        if n_workers == 1:
            for gkey, grp_items in groups.items():
                if cancel_check is not None and cancel_check():
                    break
                _push(_crop_group(gkey, grp_items))
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_crop_group, gkey, grp_items) for gkey, grp_items in groups.items()]
                for fut in as_completed(futures):
                    if cancel_check is not None and cancel_check():
                        break
                    try:
                        res = fut.result()
                    except Exception:
                        continue
                    _push(res)

        if on_batch is not None and pending_batch and not (cancel_check is not None and cancel_check()):
            on_batch(list(pending_batch))
            pending_batch.clear()

        all_results.sort(key=lambda pair: pair[0])
        return all_results


def _slice_2d(arr: Any, axes: str | Sequence[str], t: int = 0) -> np.ndarray:
    data = arr
    ax = (axes if isinstance(axes, str) else "".join(str(a) for a in axes)).upper().replace("C", "")
    while getattr(data, "ndim", 0) > 2:
        if ax and ax[0] == "T":
            idx = max(0, min(int(t), int(data.shape[0]) - 1))
            data = data[idx]
        else:
            data = data[0]
        ax = ax[1:] if len(ax) > 1 else ""
    return np.asarray(data)


# ---------------------------------------------------------------------------
# 4. Sorting, filtering & pagination
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GalleryQuery:
    """Declarative filter / sort / pagination specification for the Cell Gallery."""

    selected_uids: tuple[int, ...] | None = None
    sort_by: str | None = None
    descending: bool = True
    qc_filter: QcFilter = "all"
    page: int = 0
    page_size: int = 36


@dataclass(frozen=True)
class GalleryPage:
    """Paginated slice of cell rows ready for lazy thumbnail rendering."""

    rows_df: pl.DataFrame
    page: int
    page_size: int
    total_matched: int
    total_pages: int
    total_cells: int


def query_gallery_page(df: pl.DataFrame, query: GalleryQuery | None = None) -> GalleryPage:
    """Filter, sort, and paginate ``df`` before touching any image pixels."""
    q = query or GalleryQuery()
    work = ensure_cell_gallery_table(df, fast_check=True)
    total_cells = work.height
    page_size = max(1, int(q.page_size))

    if total_cells == 0:
        return GalleryPage(work, 0, page_size, 0, 0, 0)

    filtered = work
    if q.selected_uids is not None:
        uid_set = [int(u) for u in q.selected_uids]
        if not uid_set:
            return GalleryPage(work.head(0), 0, page_size, 0, 0, total_cells)
        filtered = filtered.filter(pl.col("cell_uid").is_in(uid_set))

    if q.qc_filter in ("valid_only", "hide_excluded"):
        filtered = filtered.filter(pl.col("qc_flag") == "valid")
    elif q.qc_filter == "artifact_only":
        filtered = filtered.filter(pl.col("qc_flag") == "artifact")
    elif q.qc_filter == "exclude_only":
        filtered = filtered.filter(pl.col("qc_flag") == "exclude")

    total_matched = filtered.height
    if total_matched == 0:
        return GalleryPage(filtered, 0, page_size, 0, 0, total_cells)

    if q.sort_by and q.sort_by in filtered.columns and not filtered.schema[q.sort_by].is_nested():
        filtered = filtered.sort(
            by=[q.sort_by, "cell_uid"],
            descending=[bool(q.descending), False],
            nulls_last=True,
        )
    else:
        filtered = filtered.sort("cell_uid")

    total_pages = max(1, int(math.ceil(total_matched / float(page_size))))
    page_idx = max(0, min(int(q.page), total_pages - 1))
    offset = page_idx * page_size
    page_df = filtered.slice(offset, page_size)

    return GalleryPage(
        rows_df=page_df,
        page=page_idx,
        page_size=page_size,
        total_matched=total_matched,
        total_pages=total_pages,
        total_cells=total_cells,
    )


# ---------------------------------------------------------------------------
# 5. Batch QC state machine & atomic table-only Project writeback
# ---------------------------------------------------------------------------


def apply_qc_flag(
    df: pl.DataFrame,
    cell_uids: Sequence[int],
    flag: QcFlag,
) -> pl.DataFrame:
    """Immutably set ``qc_flag`` (and synced ``is_artifact`` / ``include``) on ``cell_uids``."""
    norm_flag = str(flag).strip().lower()
    if norm_flag not in VALID_QC_FLAGS:
        raise ValueError(f"invalid qc_flag {flag!r}; expected one of {VALID_QC_FLAGS}")
    work = ensure_cell_gallery_table(df, fast_check=True)
    targets = [int(u) for u in cell_uids]
    if not targets or work.height == 0:
        return work

    is_target = pl.col("cell_uid").is_in(targets)
    return work.with_columns(
        pl.when(is_target).then(pl.lit(norm_flag)).otherwise(pl.col("qc_flag")).alias("qc_flag"),
        pl.when(is_target)
        .then(pl.lit(norm_flag == "artifact"))
        .otherwise(pl.col("is_artifact"))
        .alias("is_artifact"),
        pl.when(is_target)
        .then(pl.lit(norm_flag == "valid"))
        .otherwise(pl.col("include"))
        .alias("include"),
    )


def _apply_qc_flag_map(df: pl.DataFrame, uid_to_flag: Mapping[int, str]) -> pl.DataFrame:
    """Apply per-cell ``{cell_uid: qc_flag}`` overrides while strictly preserving row order."""
    work = ensure_cell_gallery_table(df, fast_check=True)
    if not uid_to_flag or work.height == 0:
        return work
    override_df = pl.DataFrame(
        {
            "cell_uid": pl.Series(list(uid_to_flag.keys()), dtype=pl.UInt64),
            "__new_qc_flag": pl.Series(list(uid_to_flag.values()), dtype=pl.Utf8),
        }
    )
    joined = work.join(override_df, on="cell_uid", how="left", maintain_order="left")
    updated_flag = pl.coalesce([pl.col("__new_qc_flag"), pl.col("qc_flag")])
    return (
        joined.with_columns(
            updated_flag.alias("qc_flag"),
            (updated_flag == "artifact").alias("is_artifact"),
            (updated_flag == "valid").alias("include"),
        )
        .drop("__new_qc_flag")
    )


def qc_summary(df: pl.DataFrame) -> dict[str, int]:
    """Return counts of ``valid``, ``artifact``, ``exclude``, and ``total`` cells."""
    work = ensure_cell_gallery_table(df, fast_check=True)
    total = work.height
    if total == 0:
        return {"total": 0, "valid": 0, "artifact": 0, "exclude": 0}
    counts = {str(r["qc_flag"]): int(r["len"]) for r in work.group_by("qc_flag").len().iter_rows(named=True)}
    return {
        "total": total,
        "valid": counts.get("valid", 0),
        "artifact": counts.get("artifact", 0),
        "exclude": counts.get("exclude", 0),
    }


@dataclass(frozen=True)
class QcAction:
    """Differential batch QC edit record for Undo/Redo."""

    new_flag: str
    previous_flags: dict[int, str]
    description: str


class QcStateController:
    """Bounded Undo/Redo state machine for batch ``qc_flag`` curation."""

    def __init__(self, max_entries: int = 50) -> None:
        self.max_entries = max(1, int(max_entries))
        self._undo: list[QcAction] = []
        self._redo: list[QcAction] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def apply(
        self,
        df: pl.DataFrame,
        cell_uids: Sequence[int],
        flag: QcFlag,
    ) -> tuple[pl.DataFrame, int]:
        """Apply ``flag`` to ``cell_uids`` and record a differential Undo entry."""
        norm_flag = str(flag).strip().lower()
        if norm_flag not in VALID_QC_FLAGS:
            raise ValueError(f"invalid qc_flag {flag!r}; expected one of {VALID_QC_FLAGS}")
        work = ensure_cell_gallery_table(df, fast_check=True)
        targets = sorted({int(u) for u in cell_uids})
        if not targets or work.height == 0:
            return work, 0

        sub = work.filter(pl.col("cell_uid").is_in(targets)).select(["cell_uid", "qc_flag"])
        prev: dict[int, str] = {}
        for uid, old in sub.iter_rows():
            old_s = str(old)
            if old_s != norm_flag:
                prev[int(uid)] = old_s
        if not prev:
            return work, 0

        updated = apply_qc_flag(work, list(prev.keys()), norm_flag)  # type: ignore[arg-type]
        action = QcAction(
            new_flag=norm_flag,
            previous_flags=prev,
            description=f"Mark {len(prev)} cell(s) as {norm_flag}",
        )
        self._undo.append(action)
        if len(self._undo) > self.max_entries:
            self._undo.pop(0)
        self._redo.clear()
        return updated, len(prev)

    def undo(self, df: pl.DataFrame) -> tuple[pl.DataFrame, QcAction | None]:
        """Revert the most recent batch QC edit."""
        if not self._undo:
            return ensure_cell_gallery_table(df, fast_check=True), None
        action = self._undo.pop()
        restored = _apply_qc_flag_map(df, action.previous_flags)
        self._redo.append(action)
        return restored, action

    def redo(self, df: pl.DataFrame) -> tuple[pl.DataFrame, QcAction | None]:
        """Re-apply the most recently undone batch QC edit."""
        if not self._redo:
            return ensure_cell_gallery_table(df, fast_check=True), None
        action = self._redo.pop()
        reapplied = apply_qc_flag(df, list(action.previous_flags.keys()), action.new_flag)  # type: ignore[arg-type]
        self._undo.append(action)
        return reapplied, action


def persist_qc_to_project(
    project: Any,
    df: pl.DataFrame,
    *,
    changed_fov_ids: Sequence[int] | None = None,
) -> list[Path]:
    """Persist ``qc_flag`` / ``is_artifact`` / ``include`` into a ``momia3.Project``.

    Never modifies raw image files or ``derived.zarr`` label arrays.
    Writes a canonical ``tables/custom/cell_qc_flags.parquet`` index and updates
    matching partitioned ``tables/cells/*.parquet`` shards atomically.
    """
    work = ensure_cell_gallery_table(df)
    written: list[Path] = []

    qc_cols = [c for c in ("cell_key", "cell_uid", "fov_id", "frame", "label", "qc_flag", "is_artifact", "include") if c in work.columns]
    sidecar = work.select(qc_cols)
    written.append(project.write_custom_table("cell_qc_flags", sidecar))

    shards = list(project.list_table_shards("cells"))
    if not shards:
        return written

    filter_fovs = {int(f) for f in changed_fov_ids} if changed_fov_ids is not None else None
    join_key = "cell_key" if "cell_key" in work.columns else None
    qc_lookup = (
        work.select(["cell_key", "qc_flag", "is_artifact", "include"]).unique(subset=["cell_key"], keep="last")
        if join_key is not None
        else work.select(["fov_id", "frame", "label", "qc_flag", "is_artifact", "include"]).unique(
            subset=["fov_id", "frame", "label"], keep="last"
        )
    )
    cells_dir = project.tables_dir / "cells"
    import pyarrow.parquet as pq

    for stem in shards:
        shard_path = cells_dir / f"{stem}.parquet"
        if not shard_path.is_file():
            continue
        schema_names = set(pq.read_schema(shard_path).names)
        has_qc_cols = ("qc_flag" in schema_names) and ("is_artifact" in schema_names)

        shard_df = pl.read_parquet(shard_path)
        if shard_df.height == 0:
            continue
        if filter_fovs is not None and has_qc_cols and "fov_id" in shard_df.columns:
            shard_fovs = set(int(v) for v in shard_df["fov_id"].unique().to_list() if v is not None)
            if not (shard_fovs & filter_fovs):
                continue

        on_cols = ["cell_key"] if (join_key is not None and "cell_key" in shard_df.columns) else ["fov_id", "frame", "label"]
        if not all(c in shard_df.columns for c in on_cols):
            continue

        renamed = qc_lookup.rename(
            {"qc_flag": "__qc_flag", "is_artifact": "__is_artifact", "include": "__include"}
        )
        merged = shard_df.join(renamed, on=on_cols, how="left")
        no_matches = merged["__qc_flag"].null_count() == merged.height
        if no_matches and has_qc_cols:
            continue

        base_flag = pl.col("qc_flag") if "qc_flag" in shard_df.columns else pl.lit("valid")
        base_art = pl.col("is_artifact") if "is_artifact" in shard_df.columns else pl.lit(False)
        base_inc = pl.col("include") if "include" in shard_df.columns else pl.lit(True)

        updated = (
            merged.with_columns(
                pl.coalesce([pl.col("__qc_flag"), base_flag]).alias("qc_flag"),
                pl.coalesce([pl.col("__is_artifact"), base_art]).alias("is_artifact"),
                pl.coalesce([pl.col("__include"), base_inc]).alias("include"),
            )
            .drop(["__qc_flag", "__is_artifact", "__include"])
        )
        written.append(project.write_cells(updated, partition_key=stem))

    return written


# ---------------------------------------------------------------------------
# 6. High-performance spatial indexing & 20k-cell scatter rasterizer
# ---------------------------------------------------------------------------


def _ray_cast_numpy(
    px: np.ndarray,
    py: np.ndarray,
    poly_x: np.ndarray,
    poly_y: np.ndarray,
) -> np.ndarray:
    inside = np.zeros(px.shape[0], dtype=bool)
    m = poly_x.shape[0]
    j = m - 1
    for i in range(m):
        xi, yi = poly_x[i], poly_y[i]
        xj, yj = poly_x[j], poly_y[j]
        cond = (yi > py) != (yj > py)
        denom = yj - yi
        if abs(denom) > _EPS:
            x_intersect = (xj - xi) * (py - yi) / denom + xi
            inside ^= cond & (px < x_intersect)
        j = i
    return inside


if _HAS_NUMBA:

    @_numba.njit(cache=True)
    def _ray_cast_numba(
        px: np.ndarray,
        py: np.ndarray,
        poly_x: np.ndarray,
        poly_y: np.ndarray,
    ) -> np.ndarray:
        n = px.shape[0]
        m = poly_x.shape[0]
        out = np.zeros(n, dtype=np.bool_)
        for k in range(n):
            x = px[k]
            y = py[k]
            inside = False
            j = m - 1
            for i in range(m):
                yi = poly_y[i]
                yj = poly_y[j]
                if (yi > y) != (yj > y):
                    denom = yj - yi
                    if denom != 0.0:
                        xi = poly_x[i]
                        xj = poly_x[j]
                        if x < (xj - xi) * (y - yi) / denom + xi:
                            inside = not inside
                j = i
            out[k] = inside
        return out

    @_numba.njit(cache=True)
    def _splat_points_numba(
        x: np.ndarray,
        y: np.ndarray,
        rgba: np.ndarray,
        vis: np.ndarray,
        sel: np.ndarray,
        xmin: float,
        inv_xspan: float,
        ymin: float,
        inv_yspan: float,
        width: int,
        height: int,
        off_dy: np.ndarray,
        off_dx: np.ndarray,
        off_w: np.ndarray,
        dim_unselected: bool,
        ring_r: int,
        ring_g: int,
        ring_b: int,
        ring_a: int,
        ring_dy: np.ndarray,
        ring_dx: np.ndarray,
        out: np.ndarray,
    ) -> None:
        n = x.shape[0]
        nk = off_dy.shape[0]
        nr = ring_dy.shape[0]
        w_m1 = width - 1
        h_m1 = height - 1

        # Pass 1: unselected points; Pass 2: selected points on top
        for pass_id in range(2):
            want_sel = pass_id == 1
            for i in range(n):
                if vis[i] == 0:
                    continue
                is_sel = sel[i] != 0
                if is_sel != want_sel:
                    continue
                xi = x[i]
                yi = y[i]
                if not (np.isfinite(xi) and np.isfinite(yi)):
                    continue
                px = int(round((xi - xmin) * inv_xspan * w_m1))
                py = h_m1 - int(round((yi - ymin) * inv_yspan * h_m1))
                if px < -4 or px > width + 3 or py < -4 or py > height + 3:
                    continue

                sr = float(rgba[i, 0])
                sg = float(rgba[i, 1])
                sb = float(rgba[i, 2])
                sa_base = float(rgba[i, 3]) / 255.0
                if dim_unselected and not is_sel:
                    sa_base *= 0.28

                # Selection outer ring first
                if is_sel and ring_a > 0:
                    ra = float(ring_a) / 255.0
                    inv_ra = 1.0 - ra
                    for k in range(nr):
                        ry = py + ring_dy[k]
                        rx = px + ring_dx[k]
                        if 0 <= ry < height and 0 <= rx < width:
                            da = float(out[ry, rx, 3]) / 255.0
                            out_a = ra + da * inv_ra
                            if out_a > 1e-6:
                                out[ry, rx, 0] = int(
                                    min(255.0, (ring_r * ra + float(out[ry, rx, 0]) * da * inv_ra) / out_a)
                                )
                                out[ry, rx, 1] = int(
                                    min(255.0, (ring_g * ra + float(out[ry, rx, 1]) * da * inv_ra) / out_a)
                                )
                                out[ry, rx, 2] = int(
                                    min(255.0, (ring_b * ra + float(out[ry, rx, 2]) * da * inv_ra) / out_a)
                                )
                                out[ry, rx, 3] = int(min(255.0, out_a * 255.0))

                # Anti-aliased point disc
                for k in range(nk):
                    yy = py + off_dy[k]
                    xx = px + off_dx[k]
                    if 0 <= yy < height and 0 <= xx < width:
                        sa = sa_base * float(off_w[k])
                        if sa <= 1e-4:
                            continue
                        inv_sa = 1.0 - sa
                        da = float(out[yy, xx, 3]) / 255.0
                        out_a = sa + da * inv_sa
                        if out_a > 1e-6:
                            out[yy, xx, 0] = int(
                                min(255.0, (sr * sa + float(out[yy, xx, 0]) * da * inv_sa) / out_a)
                            )
                            out[yy, xx, 1] = int(
                                min(255.0, (sg * sa + float(out[yy, xx, 1]) * da * inv_sa) / out_a)
                            )
                            out[yy, xx, 2] = int(
                                min(255.0, (sb * sa + float(out[yy, xx, 2]) * da * inv_sa) / out_a)
                            )
                            out[yy, xx, 3] = int(min(255.0, out_a * 255.0))


def point_in_polygon_mask(
    x: np.ndarray,
    y: np.ndarray,
    poly_xy: np.ndarray,
    *,
    _use_numba: bool = True,
) -> np.ndarray:
    """Fast AABB pre-filtered ray-casting point-in-polygon test (pure NumPy / Numba)."""
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    n = xs.shape[0]
    out = np.zeros(n, dtype=bool)
    poly = np.asarray(poly_xy, dtype=np.float64)
    if n == 0 or poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3:
        return out

    px_min, px_max = float(poly[:, 0].min()), float(poly[:, 0].max())
    py_min, py_max = float(poly[:, 1].min()), float(poly[:, 1].max())
    cand_mask = (
        np.isfinite(xs)
        & np.isfinite(ys)
        & (xs >= px_min)
        & (xs <= px_max)
        & (ys >= py_min)
        & (ys <= py_max)
    )
    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size == 0:
        return out

    cx = np.ascontiguousarray(xs[cand_idx], dtype=np.float64)
    cy = np.ascontiguousarray(ys[cand_idx], dtype=np.float64)
    vx = np.ascontiguousarray(poly[:, 0], dtype=np.float64)
    vy = np.ascontiguousarray(poly[:, 1], dtype=np.float64)

    if _HAS_NUMBA and _use_numba:
        hits = _ray_cast_numba(cx, cy, vx, vy)
    else:
        hits = _ray_cast_numpy(cx, cy, vx, vy)
    out[cand_idx] = hits
    return out


class ScatterSpatialIndex:
    """2D spatial index supporting O(log N) point pick, Box AABB, and Lasso queries."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        cell_uids: np.ndarray,
    ) -> None:
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.cell_uids = np.asarray(cell_uids, dtype=np.uint64)
        self.finite_mask = np.isfinite(self.x) & np.isfinite(self.y)
        self._finite_indices = np.flatnonzero(self.finite_mask)

        if self._finite_indices.size > 0:
            fx = self.x[self._finite_indices]
            fy = self.y[self._finite_indices]
            self._xmin = float(fx.min())
            self._xmax = float(fx.max())
            self._ymin = float(fy.min())
            self._ymax = float(fy.max())
            if fx.size >= 20:
                rx0, rx1 = np.percentile(fx, [0.1, 99.9])
                ry0, ry1 = np.percentile(fy, [0.1, 99.9])
                self._rxmin = float(rx0) if (rx1 - rx0) > 1e-9 else self._xmin
                self._rxmax = float(rx1) if (rx1 - rx0) > 1e-9 else self._xmax
                self._rymin = float(ry0) if (ry1 - ry0) > 1e-9 else self._ymin
                self._rymax = float(ry1) if (ry1 - ry0) > 1e-9 else self._ymax
            else:
                self._rxmin, self._rxmax = self._xmin, self._xmax
                self._rymin, self._rymax = self._ymin, self._ymax
        else:
            self._xmin, self._xmax, self._ymin, self._ymax = 0.0, 1.0, 0.0, 1.0
            self._rxmin, self._rxmax, self._rymin, self._rymax = 0.0, 1.0, 0.0, 1.0

        self._xspan = max(self._xmax - self._xmin, 1e-9)
        self._yspan = max(self._ymax - self._ymin, 1e-9)
        self._rxspan = max(self._rxmax - self._rxmin, 1e-9)
        self._ryspan = max(self._rymax - self._rymin, 1e-9)
        self._tree: cKDTree | None = None

    @property
    def size(self) -> int:
        return int(self.cell_uids.shape[0])

    def data_bounds(
        self,
        pad_frac: float = 0.08,
        *,
        clip_outliers: bool = True,
        q_low: float = 0.1,
        q_high: float = 99.9,
    ) -> tuple[float, float, float, float]:
        """Return padded ``(xmin, xmax, ymin, ymax)`` (robust ``[p0.1, p99.9]`` by default)."""
        if self._finite_indices.size == 0:
            return (0.0, 1.0, 0.0, 1.0)
        if clip_outliers and self._finite_indices.size >= 20:
            if abs(float(q_low) - 0.1) < 1e-6 and abs(float(q_high) - 99.9) < 1e-6:
                x0, x1, y0, y1 = self._rxmin, self._rxmax, self._rymin, self._rymax
            else:
                fx = self.x[self._finite_indices]
                fy = self.y[self._finite_indices]
                rx0, rx1 = np.percentile(fx, [q_low, q_high])
                ry0, ry1 = np.percentile(fy, [q_low, q_high])
                x0, x1 = (float(rx0), float(rx1)) if (rx1 - rx0) > 1e-9 else (self._xmin, self._xmax)
                y0, y1 = (float(ry0), float(ry1)) if (ry1 - ry0) > 1e-9 else (self._ymin, self._ymax)
        else:
            x0, x1, y0, y1 = self._xmin, self._xmax, self._ymin, self._ymax
        dx = max(x1 - x0, 1e-6)
        dy = max(y1 - y0, 1e-6)
        px = dx * float(pad_frac)
        py = dy * float(pad_frac)
        return (x0 - px, x1 + px, y0 - py, y1 + py)

    def _ensure_tree(self) -> cKDTree | None:
        if self._tree is not None:
            return self._tree
        if self._finite_indices.size == 0:
            return None
        # Normalize with robust [p0.1, p99.9] span so extreme sentinel outliers never squish the tree
        nx = (self.x[self._finite_indices] - self._rxmin) / self._rxspan
        ny = (self.y[self._finite_indices] - self._rymin) / self._ryspan
        self._tree = cKDTree(np.column_stack([nx, ny]))
        return self._tree

    def pick_nearest(
        self,
        qx: float,
        qy: float,
        *,
        view_x_span: float | None = None,
        view_y_span: float | None = None,
        radius_frac: float = 0.025,
        visible_mask: np.ndarray | None = None,
    ) -> int | None:
        """Pick nearest visible ``cell_uid`` within viewport-normalized radius."""
        tree = self._ensure_tree()
        if tree is None or not (math.isfinite(qx) and math.isfinite(qy)):
            return None

        vx_span = max(float(view_x_span) if view_x_span is not None else self._rxspan, 1e-9)
        vy_span = max(float(view_y_span) if view_y_span is not None else self._ryspan, 1e-9)
        rf = max(1e-5, float(radius_frac))

        # Convert viewport search radii into robust normalized tree coordinates
        rx_global = (rf * vx_span) / self._rxspan
        ry_global = (rf * vy_span) / self._ryspan
        search_r = max(rx_global, ry_global)

        nqx = (float(qx) - self._rxmin) / self._rxspan
        nqy = (float(qy) - self._rymin) / self._ryspan
        cand_local = tree.query_ball_point([nqx, nqy], r=search_r)
        if not cand_local:
            return None

        best_uid: int | None = None
        best_d2 = rf * rf
        for li in cand_local:
            row_i = int(self._finite_indices[li])
            if visible_mask is not None and not bool(visible_mask[row_i]):
                continue
            dx_v = (self.x[row_i] - qx) / vx_span
            dy_v = (self.y[row_i] - qy) / vy_span
            d2 = dx_v * dx_v + dy_v * dy_v
            if d2 <= best_d2:
                best_d2 = d2
                best_uid = int(self.cell_uids[row_i])
        return best_uid

    def query_box_indices(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        visible_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return row indices inside axis-aligned box ``[x0, x1] x [y0, y1]``."""
        lo_x, hi_x = (min(x0, x1), max(x0, x1))
        lo_y, hi_y = (min(y0, y1), max(y0, y1))
        mask = (
            self.finite_mask
            & (self.x >= lo_x)
            & (self.x <= hi_x)
            & (self.y >= lo_y)
            & (self.y <= hi_y)
        )
        if visible_mask is not None:
            mask &= np.asarray(visible_mask, dtype=bool)
        return np.flatnonzero(mask)

    def query_box(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        visible_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return ``cell_uid`` array inside box ``[x0, x1] x [y0, y1]``."""
        idx = self.query_box_indices(x0, y0, x1, y1, visible_mask=visible_mask)
        return self.cell_uids[idx]

    def query_lasso_indices(
        self,
        poly_xy: np.ndarray,
        *,
        visible_mask: np.ndarray | None = None,
        _use_numba: bool = True,
    ) -> np.ndarray:
        """Return row indices inside freehand lasso polygon ``(M, 2)`` ``(x, y)``."""
        mask = point_in_polygon_mask(self.x, self.y, poly_xy, _use_numba=_use_numba)
        if visible_mask is not None:
            mask &= np.asarray(visible_mask, dtype=bool)
        return np.flatnonzero(mask)

    def query_lasso(
        self,
        poly_xy: np.ndarray,
        *,
        visible_mask: np.ndarray | None = None,
        _use_numba: bool = True,
    ) -> np.ndarray:
        """Return ``cell_uid`` array inside freehand lasso polygon ``(M, 2)`` ``(x, y)``."""
        idx = self.query_lasso_indices(poly_xy, visible_mask=visible_mask, _use_numba=_use_numba)
        return self.cell_uids[idx]


@dataclass(frozen=True)
class ScatterColorResult:
    """Precomputed RGBA array and legend metadata for scatter rendering."""

    rgba: np.ndarray  # (N, 4) uint8
    is_categorical: bool
    legend_items: list[tuple[str, tuple[int, int, int]]]
    vmin: float = 0.0
    vmax: float = 1.0
    column: str | None = None


def _eval_continuous_lut(t: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation of ``CONTINUOUS_LUT_STOPS`` for ``t`` in ``[0, 1]``."""
    n_stops = CONTINUOUS_LUT_STOPS.shape[0]
    scaled = np.clip(t, 0.0, 1.0) * float(n_stops - 1)
    idx0 = np.floor(scaled).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, n_stops - 1)
    frac = (scaled - idx0).astype(np.float32)[:, None]
    rgb = CONTINUOUS_LUT_STOPS[idx0] * (1.0 - frac) + CONTINUOUS_LUT_STOPS[idx1] * frac
    return np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)


def map_scatter_colors(
    df: pl.DataFrame,
    color_col: str | None = None,
    *,
    categorical_cols: set[str] | None = None,
    default_rgb: tuple[int, int, int] = (56, 189, 248),
    dim_excluded: bool = True,
    base_alpha: int = 225,
) -> ScatterColorResult:
    """Compute ``(N, 4) uint8`` RGBA colors for continuous/discrete columns + QC dimming."""
    work = ensure_cell_gallery_table(df, fast_check=True)
    n = work.height
    rgba = np.empty((n, 4), dtype=np.uint8)
    if n == 0:
        return ScatterColorResult(rgba, False, [], 0.0, 1.0, color_col)

    cat_set = categorical_cols
    if cat_set is None:
        cat_set = discover_scatter_columns(work)["categorical_cols"]

    legend_items: list[tuple[str, tuple[int, int, int]]] = []
    is_cat = False
    vmin, vmax = 0.0, 1.0

    if not color_col or color_col not in work.columns or work.schema[color_col].is_nested():
        rgba[:, 0] = default_rgb[0]
        rgba[:, 1] = default_rgb[1]
        rgba[:, 2] = default_rgb[2]
        rgba[:, 3] = base_alpha
    elif color_col in cat_set or not work.schema[color_col].is_numeric():
        is_cat = True
        vals = work[color_col].cast(pl.Utf8).fill_null("(null)").to_list()
        if color_col == "qc_flag":
            ordered_cats = [c for c in VALID_QC_FLAGS if c in set(vals)]
            for v in vals:
                if v not in ordered_cats:
                    ordered_cats.append(v)
        else:
            ordered_cats = list(dict.fromkeys(vals))
        cat_to_rgb: dict[str, tuple[int, int, int]] = {}
        for idx, cat in enumerate(ordered_cats):
            if color_col == "qc_flag" and cat in _QC_FLAG_RGB:
                rgb = _QC_FLAG_RGB[cat]
            else:
                rgb = CATEGORICAL_PALETTE[idx % len(CATEGORICAL_PALETTE)]
            cat_to_rgb[cat] = rgb
            if len(legend_items) < 12:
                legend_items.append((cat, rgb))
        lut_r = np.array([cat_to_rgb[v][0] for v in vals], dtype=np.uint8)
        lut_g = np.array([cat_to_rgb[v][1] for v in vals], dtype=np.uint8)
        lut_b = np.array([cat_to_rgb[v][2] for v in vals], dtype=np.uint8)
        rgba[:, 0] = lut_r
        rgba[:, 1] = lut_g
        rgba[:, 2] = lut_b
        rgba[:, 3] = base_alpha
    else:
        arr = work[color_col].cast(pl.Float64, strict=False).to_numpy()
        fin = np.isfinite(arr)
        if np.any(fin):
            p2, p98 = np.percentile(arr[fin], [2.0, 98.0])
            vmin, vmax = float(p2), float(p98)
            if vmax - vmin < 1e-9:
                vmin, vmax = float(arr[fin].min()), float(arr[fin].max())
            if vmax - vmin < 1e-9:
                vmax = vmin + 1.0
            t = np.zeros(n, dtype=np.float32)
            t[fin] = np.clip((arr[fin] - vmin) / (vmax - vmin), 0.0, 1.0)
            rgb = _eval_continuous_lut(t)
            rgba[:, :3] = rgb
            rgba[~fin, :3] = (110, 118, 129)
            rgba[:, 3] = base_alpha
        else:
            rgba[:, :3] = default_rgb
            rgba[:, 3] = base_alpha

    # Always dim excluded/artifact cells visually when not coloring explicitly by qc_flag
    if dim_excluded and color_col != "qc_flag":
        qc_arr = work["qc_flag"].to_numpy()
        is_bad = qc_arr != "valid"
        if np.any(is_bad):
            # Desaturate toward neutral gray and lower alpha
            gray = (
                0.299 * rgba[is_bad, 0].astype(np.float32)
                + 0.587 * rgba[is_bad, 1].astype(np.float32)
                + 0.114 * rgba[is_bad, 2].astype(np.float32)
            )
            gray_u8 = np.rint(np.clip(gray * 0.65 + 42.0, 0.0, 255.0)).astype(np.uint8)
            rgba[is_bad, 0] = gray_u8
            rgba[is_bad, 1] = gray_u8
            rgba[is_bad, 2] = gray_u8
            rgba[is_bad, 3] = 88

    return ScatterColorResult(
        rgba=rgba,
        is_categorical=is_cat,
        legend_items=legend_items,
        vmin=vmin,
        vmax=vmax,
        column=color_col,
    )


def _build_disc_kernel(radius: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = max(1, min(int(radius), 6))
    dy_list: list[int] = []
    dx_list: list[int] = []
    w_list: list[float] = []
    ring_dy: list[int] = []
    ring_dx: list[int] = []
    outer = r + 1
    for dy in range(-outer, outer + 1):
        for dx in range(-outer, outer + 1):
            d = math.hypot(dx, dy)
            if d <= r + 0.35:
                weight = 1.0 if d <= r - 0.35 else max(0.2, 1.0 - (d - (r - 0.35)) / 0.75)
                dy_list.append(dy)
                dx_list.append(dx)
                w_list.append(weight)
            if r - 0.1 <= d <= outer + 0.35:
                ring_dy.append(dy)
                ring_dx.append(dx)
    return (
        np.asarray(dy_list, dtype=np.int64),
        np.asarray(dx_list, dtype=np.int64),
        np.asarray(w_list, dtype=np.float32),
        np.asarray(ring_dy, dtype=np.int64),
        np.asarray(ring_dx, dtype=np.int64),
    )


def _splat_points_numpy(
    x: np.ndarray,
    y: np.ndarray,
    rgba: np.ndarray,
    vis: np.ndarray,
    sel: np.ndarray,
    xmin: float,
    inv_xspan: float,
    ymin: float,
    inv_yspan: float,
    width: int,
    height: int,
    off_dy: np.ndarray,
    off_dx: np.ndarray,
    dim_unselected: bool,
    ring_rgba: tuple[int, int, int, int],
    ring_dy: np.ndarray,
    ring_dx: np.ndarray,
    out: np.ndarray,
) -> None:
    """Pure-NumPy vectorized fallback when Numba is unavailable."""
    w_m1 = width - 1
    h_m1 = height - 1
    finite = np.isfinite(x) & np.isfinite(y) & (vis != 0)
    if not np.any(finite):
        return

    for want_sel in (False, True):
        mask = finite & ((sel != 0) if want_sel else (sel == 0))
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        px = np.rint((x[idx] - xmin) * inv_xspan * w_m1).astype(np.int64)
        py = h_m1 - np.rint((y[idx] - ymin) * inv_yspan * h_m1).astype(np.int64)
        cols = rgba[idx].copy()
        if dim_unselected and not want_sel:
            cols[:, 3] = np.maximum(20, (cols[:, 3].astype(np.int32) * 28) // 100).astype(np.uint8)

        if want_sel and ring_rgba[3] > 0:
            for dy, dx in zip(ring_dy.tolist(), ring_dx.tolist()):
                yy = py + dy
                xx = px + dx
                ok = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
                if np.any(ok):
                    out[yy[ok], xx[ok]] = ring_rgba

        for dy, dx in zip(off_dy.tolist(), off_dx.tolist()):
            yy = py + dy
            xx = px + dx
            ok = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
            if np.any(ok):
                out[yy[ok], xx[ok]] = cols[ok]


def rasterize_scatter_rgba(
    x: np.ndarray,
    y: np.ndarray,
    rgba: np.ndarray,
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    *,
    radius: int = 2,
    visible_mask: np.ndarray | None = None,
    selected_mask: np.ndarray | None = None,
    dim_unselected: bool = False,
    selected_ring_rgba: tuple[int, int, int, int] = (255, 159, 28, 255),
    _use_numba: bool = True,
) -> np.ndarray:
    """Rasterize 5k–20k+ 2D scatter points into a transparent ``(H, W, 4) uint8`` RGBA canvas."""
    w = max(1, int(width))
    h = max(1, int(height))
    out = np.zeros((h, w, 4), dtype=np.uint8)
    xs = np.ascontiguousarray(x, dtype=np.float64)
    ys = np.ascontiguousarray(y, dtype=np.float64)
    n = xs.shape[0]
    if n == 0 or ys.shape[0] != n:
        return out

    cols = np.ascontiguousarray(rgba, dtype=np.uint8)
    vis = (
        np.ascontiguousarray(visible_mask, dtype=np.uint8)
        if visible_mask is not None
        else np.ones(n, dtype=np.uint8)
    )
    sel = (
        np.ascontiguousarray(selected_mask, dtype=np.uint8)
        if selected_mask is not None
        else np.zeros(n, dtype=np.uint8)
    )

    xmin, xmax, ymin, ymax = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    inv_xspan = 1.0 / max(xmax - xmin, 1e-9)
    inv_yspan = 1.0 / max(ymax - ymin, 1e-9)
    off_dy, off_dx, off_w, ring_dy, ring_dx = _build_disc_kernel(radius)

    if _HAS_NUMBA and _use_numba:
        _splat_points_numba(
            xs,
            ys,
            cols,
            vis,
            sel,
            xmin,
            inv_xspan,
            ymin,
            inv_yspan,
            w,
            h,
            off_dy,
            off_dx,
            off_w,
            bool(dim_unselected),
            int(selected_ring_rgba[0]),
            int(selected_ring_rgba[1]),
            int(selected_ring_rgba[2]),
            int(selected_ring_rgba[3]),
            ring_dy,
            ring_dx,
            out,
        )
    else:
        _splat_points_numpy(
            xs,
            ys,
            cols,
            vis,
            sel,
            xmin,
            inv_xspan,
            ymin,
            inv_yspan,
            w,
            h,
            off_dy,
            off_dx,
            bool(dim_unselected),
            selected_ring_rgba,
            ring_dy,
            ring_dx,
            out,
        )
    return out
