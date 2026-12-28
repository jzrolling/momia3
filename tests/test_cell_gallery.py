"""Tests for interactive Cell Gallery & Linked Brushing (Stage A + Stage B).

Covers:
- Headless core isolation (subprocess + AST check: zero qtpy/napari/vispy/matplotlib/torch)
- Canonical table normalization and qc_flag / is_artifact / include 3-column sync + Undo/Redo
- Single-cell cropping with border-safe square padding, LabelBBoxCache priority, multi-channel composite
- Multi-FOV Project lazy loading with bounded LRU FrameProvider + atomic QC table persistence
- Scalar sorting, QC filtering, and pagination
- 20,000-cell ScatterSpatialIndex (cKDTree pick, Box AABB, Numba/NumPy Lasso) & RGBA rasterization
- ScatterPlotWidget offscreen Qt GUI (dual-layer drag cache, Box/Lasso/Pick brushing, themes)
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import polars as pl
import pytest
import tifffile
from qtpy.QtCore import QEvent, QPointF, Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import QApplication

from momia3 import Project
from momia3.analytics.gallery import (
    GalleryFrameProvider,
    GalleryQuery,
    QcStateController,
    ScatterSpatialIndex,
    apply_qc_flag,
    compose_thumbnail_rgb,
    discover_scatter_columns,
    ensure_cell_gallery_table,
    extract_cell_crop,
    map_scatter_colors,
    persist_qc_to_project,
    point_in_polygon_mask,
    qc_summary,
    query_gallery_page,
    rasterize_scatter_rgba,
    resolve_cell_bbox,
)
from momia3.gui.scatter_plot import ScatterPlotWidget
from momia3.gui.theme import get_theme_tokens
from momia3.ops.label_edit import LabelBBoxCache
from momia3.ops.measure import labels_to_cells

_APP = None


def _app():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _mouse_event(ev_type, pos: QPointF, button=Qt.LeftButton, buttons=Qt.LeftButton, modifiers=Qt.NoModifier):
    return QMouseEvent(ev_type, pos, pos, button, buttons, modifiers)


# ---------------------------------------------------------------------------
# 1. Strict headless core isolation invariant
# ---------------------------------------------------------------------------


def test_gallery_headless_core_zero_gui_imports():
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys; import momia3.analytics.gallery; "
        "banned = ('qtpy', 'PyQt', 'PySide', 'napari', 'vispy', 'matplotlib', 'torch'); "
        "bad = [m for m in sys.modules if any(k in m for k in banned)]; "
        "assert not bad, f'Forbidden imports loaded: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    import momia3.analytics.gallery as gal_mod

    forbidden_roots = {
        "qtpy",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "napari",
        "vispy",
        "matplotlib",
        "torch",
    }
    tree = ast.parse(Path(gal_mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots


# ---------------------------------------------------------------------------
# 2. Canonical table normalization, QC state machine & Undo/Redo
# ---------------------------------------------------------------------------


def test_table_normalization_and_qc_three_column_sync_undo_redo():
    raw = pl.DataFrame(
        {
            "label": [1, 2, 3, 4],
            "area": [100.0, 220.0, 50.0, 180.0],
            "include": [True, False, True, True],
            "is_artifact": [False, False, True, False],
        }
    )
    norm = ensure_cell_gallery_table(raw)
    assert norm["cell_uid"].n_unique() == 4
    assert norm["qc_flag"].to_list() == ["valid", "exclude", "artifact", "valid"]
    assert norm["is_artifact"].to_list() == [False, False, True, False]
    assert norm["include"].to_list() == [True, False, False, True]
    assert qc_summary(norm) == {"total": 4, "valid": 2, "artifact": 1, "exclude": 1}

    uids = norm["cell_uid"].to_list()
    ctrl = QcStateController()

    # Batch mark cells [0, 1] as artifact (prior states were mixed: valid + exclude!)
    df1, changed = ctrl.apply(norm, [uids[0], uids[1]], "artifact")
    assert changed == 2
    assert df1["qc_flag"].to_list() == ["artifact", "artifact", "artifact", "valid"]
    assert df1["is_artifact"].to_list() == [True, True, True, False]
    assert df1["include"].to_list() == [False, False, False, True]

    # Batch restore [1, 2] as valid
    df2, changed2 = ctrl.apply(df1, [uids[1], uids[2]], "valid")
    assert changed2 == 2
    assert df2["qc_flag"].to_list() == ["artifact", "valid", "valid", "valid"]

    # Undo step 2 -> back to df1
    df_u1, act1 = ctrl.undo(df2)
    assert act1 is not None
    assert df_u1["qc_flag"].to_list() == ["artifact", "artifact", "artifact", "valid"]

    # Undo step 1 -> restores exact mixed original flags (valid, exclude, artifact, valid)
    df_u2, act2 = ctrl.undo(df_u1)
    assert act2 is not None
    assert df_u2["qc_flag"].to_list() == ["valid", "exclude", "artifact", "valid"]
    assert df_u2["include"].to_list() == [True, False, False, True]

    # Redo restores df1 cleanly
    df_r1, act_r1 = ctrl.redo(df_u2)
    assert act_r1 is not None
    assert df_r1["qc_flag"].to_list() == ["artifact", "artifact", "artifact", "valid"]


# ---------------------------------------------------------------------------
# 3. BBox priority (LabelBBoxCache), border-safe square pad, multi-channel crop
# ---------------------------------------------------------------------------


def test_crop_border_square_padding_label_bbox_cache_and_composite():
    h, w = 80, 100
    phase = np.full((h, w), 1000.0, dtype=np.float32)
    gfp = np.zeros((h, w), dtype=np.float32)
    labels = np.zeros((h, w), dtype=np.int32)

    # Cell #1 touching top-left corner (0:10, 0:18)
    labels[0:10, 0:18] = 1
    phase[0:10, 0:18] = 300.0
    gfp[2:8, 4:14] = 5000.0

    # Cell #2 in interior (30:46, 40:70)
    labels[30:46, 40:70] = 2
    phase[30:46, 40:70] = 250.0
    gfp[34:42, 46:64] = 4200.0

    cache = LabelBBoxCache(labels)

    # Stale table bbox intentionally wrong -> LabelBBoxCache MUST take priority
    stale_row = {
        "cell_uid": 101,
        "fov_id": 0,
        "frame": 0,
        "label": 1,
        "bbox": {"x0": 50, "y0": 50, "x1": 60, "y1": 60},
        "area": 180.0,
        "qc_flag": "valid",
    }
    resolved = resolve_cell_bbox(stale_row, shape=(h, w), bbox_cache=cache)
    assert resolved == (0, 10, 0, 18)

    # Border cell square crop with pad_px=12 must not crash and must be square
    crop_ch = extract_cell_crop(
        {"Phase": phase, "GFP": gfp},
        resolved,
        pad_px=12,
        square=True,
        labels_2d=labels,
        bbox_cache=cache,
        row=stale_row,
        display_mode="channel",
        channel_name="Phase",
        sort_column="area",
    )
    assert crop_ch.image_rgb.ndim == 3 and crop_ch.image_rgb.shape[2] == 3
    assert crop_ch.image_rgb.shape[0] == crop_ch.image_rgb.shape[1]
    assert crop_ch.image_rgb.shape[0] == (18 + 24)  # max(10+24, 18+24) = 42
    assert crop_ch.outline_local_yx is not None and len(crop_ch.outline_local_yx) >= 8
    # Outline sits strictly inside padded square coordinates
    assert float(crop_ch.outline_local_yx[:, 0].min()) >= 0.0
    assert float(crop_ch.outline_local_yx[:, 1].min()) >= 0.0
    assert float(crop_ch.outline_local_yx[:, 0].max()) <= crop_ch.image_rgb.shape[0]
    assert "#1" in crop_ch.caption and "180" in crop_ch.caption

    # Multi-channel composite produces colored (non-grayscale) RGB where GFP signal is bright
    crop_comp = extract_cell_crop(
        {"Phase": phase, "GFP": gfp},
        resolved,
        pad_px=6,
        square=True,
        labels_2d=labels,
        bbox_cache=cache,
        row=stale_row,
        display_mode="composite",
    )
    rgb = crop_comp.image_rgb
    assert rgb.shape[2] == 3
    # Green channel exceeds red/blue where GFP fluorescence is present
    assert int(rgb[..., 1].max()) > int(rgb[..., 0].max())


# ---------------------------------------------------------------------------
# 4. Multi-FOV Project lazy FrameProvider (LRU) & atomic QC persistence
# ---------------------------------------------------------------------------


def test_project_lazy_frame_provider_lru_and_atomic_qc_persistence(tmp_path: Path):
    raw_dir = tmp_path / "raw_fovs"
    raw_dir.mkdir()
    proj = Project.create(tmp_path / "exp.momia3", name="gallery_test", raw_roots={"RAW_ROOT": raw_dir})

    raw_hashes: dict[Path, bytes] = {}
    all_tables: list[pl.DataFrame] = []
    for fid in range(3):
        phase = np.full((64, 64), 1200 + fid * 100, dtype=np.uint16)
        gfp = np.full((64, 64), 80, dtype=np.uint16)
        lbl = np.zeros((64, 64), dtype=np.uint16)
        # 2 cells per FOV
        lbl[10:24, 10:26] = 1
        lbl[36:52, 30:50] = 2
        phase[lbl > 0] = 400
        gfp[lbl == 2] = 4000
        tif_path = raw_dir / f"fov_{fid}.tif"
        tifffile.imwrite(str(tif_path), np.stack([phase, gfp], axis=0), metadata={"axes": "CYX"})
        raw_hashes[tif_path] = tif_path.read_bytes()

    proj.register_fovs(raw_dir)
    for fid in range(3):
        lbl = np.zeros((64, 64), dtype=np.uint16)
        lbl[10:24, 10:26] = 1
        lbl[36:52, 30:50] = 2
        proj.write_labels(fid, lbl)
        ch0 = proj.get_raw_frame(fid, 0, t=0)
        ch1 = proj.get_raw_frame(fid, 1, t=0)
        tbl = pl.from_arrow(labels_to_cells(lbl, fov_id=fid, frame=0, intensity={"C0": ch0, "C1": ch1}))
        proj.write_cells(tbl, partition_key=f"fov_{fid:03d}")
        all_tables.append(tbl)

    cells_df = ensure_cell_gallery_table(proj.scan_cells().collect())
    assert cells_df.height == 6

    # Bounded LRU cache (max_frames=2) across 3 FOVs
    provider = GalleryFrameProvider(proj, max_frames=2)
    for fid in (0, 1, 2):
        row = cells_df.filter(pl.col("fov_id") == fid).row(0, named=True)
        res = provider.crop_cell_row(row, pad_px=6, display_mode="composite", sort_column="area")
        assert res is not None
        assert res.fov_id == fid
        assert res.outline_local_yx is not None
    assert len(provider.cached_frame_keys()) == 2
    assert (0, 0) not in provider.cached_frame_keys()
    assert set(provider.cached_frame_keys()) == {(1, 0), (2, 0)}

    # Batch mark FOV 1's cell #2 as artifact and persist back to Project
    target_uid = int(
        cells_df.filter((pl.col("fov_id") == 1) & (pl.col("label") == 2))["cell_uid"][0]
    )
    updated_df = apply_qc_flag(cells_df, [target_uid], "artifact")
    written = persist_qc_to_project(proj, updated_df, changed_fov_ids=[1])
    assert any("cell_qc_flags.parquet" in str(p) for p in written)
    assert any("fov_001.parquet" in str(p) for p in written)

    # Re-scan project cells -> persisted qc_flag / is_artifact / include intact!
    reloaded = proj.scan_cells().collect()
    hit = reloaded.filter((pl.col("fov_id") == 1) & (pl.col("label") == 2))
    assert hit["qc_flag"][0] == "artifact"
    assert hit["is_artifact"][0] is True
    assert hit["include"][0] is False

    # Untouched raw TIFF files remain byte-for-byte identical
    for tif_path, orig_bytes in raw_hashes.items():
        assert tif_path.read_bytes() == orig_bytes


# ---------------------------------------------------------------------------
# 5. Sorting & pagination
# ---------------------------------------------------------------------------


def test_query_gallery_page_sorting_filtering_and_pagination():
    df = pl.DataFrame(
        {
            "label": list(range(1, 51)),
            "fov_id": [i % 3 for i in range(50)],
            "area": [float(i * 10) if i != 5 else None for i in range(50)],
            "qc_flag": ["artifact" if i % 10 == 0 else ("exclude" if i % 10 == 1 else "valid") for i in range(50)],
        }
    )
    norm = ensure_cell_gallery_table(df)

    # Sort descending by area, hide excluded -> only valid (40 cells), page_size=16 -> 3 pages
    p0 = query_gallery_page(
        norm,
        GalleryQuery(sort_by="area", descending=True, qc_filter="hide_excluded", page=0, page_size=16),
    )
    assert p0.total_cells == 50
    assert p0.total_matched == 40
    assert p0.total_pages == 3
    assert p0.rows_df.height == 16
    areas = p0.rows_df["area"].to_list()
    assert areas[0] == 490.0
    assert areas == sorted(areas, reverse=True)

    # Last page has nulls_last=True and clamps out-of-range page index
    p_last = query_gallery_page(
        norm,
        GalleryQuery(sort_by="area", descending=True, qc_filter="hide_excluded", page=99, page_size=16),
    )
    assert p_last.page == 2
    assert p_last.rows_df.height == 8
    assert p_last.rows_df["area"][-1] is None


# ---------------------------------------------------------------------------
# 6. 20,000-cell Spatial Index, Lasso parity & Performance Micro-Benchmark
# ---------------------------------------------------------------------------


def test_20k_cells_spatial_index_lasso_parity_and_raster_performance():
    rng = np.random.default_rng(123)
    n = 20_000
    # Extreme axis scale mismatch: x in [0, 5000], y in [0, 1]
    x = rng.uniform(0.0, 5000.0, size=n).astype(np.float64)
    y = rng.uniform(0.0, 1.0, size=n).astype(np.float64)
    uids = np.arange(1, n + 1, dtype=np.uint64)
    # Plant a known target point
    x[42] = 2500.0
    y[42] = 0.5

    idx = ScatterSpatialIndex(x, y, uids)

    # 1. Normalized cKDTree pick finds exact point despite 5000:1 axis aspect mismatch
    picked = idx.pick_nearest(2505.0, 0.501, view_x_span=5000.0, view_y_span=1.0, radius_frac=0.02)
    assert picked == int(uids[42])

    # Respects visible_mask (hiding point 42 prevents picking it)
    vis = np.ones(n, dtype=bool)
    vis[42] = False
    picked_hidden = idx.pick_nearest(2500.0, 0.5, view_x_span=5000.0, view_y_span=1.0, radius_frac=0.002, visible_mask=vis)
    assert picked_hidden != int(uids[42])

    # 2. Box AABB accuracy
    box_hits = idx.query_box(1000.0, 0.2, 2000.0, 0.4, visible_mask=vis)
    expected_box = uids[(x >= 1000.0) & (x <= 2000.0) & (y >= 0.2) & (y <= 0.4) & vis]
    assert np.array_equal(box_hits, expected_box)

    # 3. Non-convex L-shaped Lasso parity between Numba and pure-NumPy fallback
    l_poly = np.array(
        [
            [1000.0, 0.2],
            [3000.0, 0.2],
            [3000.0, 0.4],
            [2000.0, 0.4],
            [2000.0, 0.8],
            [1000.0, 0.8],
        ],
        dtype=np.float64,
    )
    mask_nb = point_in_polygon_mask(x, y, l_poly, _use_numba=True)
    mask_np = point_in_polygon_mask(x, y, l_poly, _use_numba=False)
    assert np.array_equal(mask_nb, mask_np)
    assert int(mask_nb.sum()) > 1000

    # 4. Warm up JIT, then verify 20k-cell performance budgets
    df_20k = ensure_cell_gallery_table(
        pl.DataFrame({"cell_key": uids, "umap_1": x.astype(np.float32), "umap_2": y.astype(np.float32)})
    )
    colors = map_scatter_colors(df_20k, "umap_1")
    bounds = idx.data_bounds()
    sel_mask = mask_nb
    _ = rasterize_scatter_rgba(x, y, colors.rgba, bounds, 640, 480, radius=2, selected_mask=sel_mask, dim_unselected=True)

    t0 = time.perf_counter()
    buf_nb = rasterize_scatter_rgba(
        x, y, colors.rgba, bounds, 640, 480, radius=2, selected_mask=sel_mask, dim_unselected=True, _use_numba=True
    )
    dt_raster_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    _ = idx.pick_nearest(2505.0, 0.501, view_x_span=5000.0, view_y_span=1.0)
    dt_pick_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    _ = idx.query_box(1000.0, 0.2, 2000.0, 0.4)
    dt_box_ms = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    _ = idx.query_lasso(l_poly)
    dt_lasso_ms = (time.perf_counter() - t3) * 1000.0

    assert buf_nb.shape == (480, 640, 4)
    assert int((buf_nb[..., 3] > 0).sum()) > 1000
    assert dt_raster_ms < 200.0, f"20k scatter raster too slow: {dt_raster_ms:.2f} ms"
    assert dt_pick_ms < 50.0, f"20k cKDTree pick too slow: {dt_pick_ms:.2f} ms"
    assert dt_box_ms < 50.0, f"20k Box query too slow: {dt_box_ms:.2f} ms"
    assert dt_lasso_ms < 100.0, f"20k Lasso query too slow: {dt_lasso_ms:.2f} ms"

    # Verify NumPy fallback rasterization also produces valid RGBA output
    buf_np = rasterize_scatter_rgba(
        x[:500], y[:500], colors.rgba[:500], bounds, 320, 240, radius=2, selected_mask=sel_mask[:500], _use_numba=False
    )
    assert buf_np.shape == (240, 320, 4) and int((buf_np[..., 3] > 0).sum()) > 50


# ---------------------------------------------------------------------------
# 7. ScatterPlotWidget offscreen Qt GUI tests
# ---------------------------------------------------------------------------


def test_scatter_plot_widget_axis_priority_brushing_cache_and_themes():
    _app()
    # Two distinct clusters at (0, 0) and (10, 10)
    df = pl.DataFrame(
        {
            "label": list(range(1, 21)),
            "umap_1": [float(i * 0.1) for i in range(10)] + [10.0 + float(i * 0.1) for i in range(10)],
            "umap_2": [float(i * 0.1) for i in range(10)] + [10.0 + float(i * 0.1) for i in range(10)],
            "pca_1": [float(i) for i in range(20)],
            "pca_2": [float(20 - i) for i in range(20)],
            "area": [100.0 + i * 10.0 for i in range(20)],
            "condition": ["ctrl"] * 10 + ["drug"] * 10,
            "qc_flag": ["artifact" if i == 0 else "valid" for i in range(20)],
        }
    )

    w = ScatterPlotWidget(tokens=get_theme_tokens("obsidian"))
    try:
        w.resize(520, 420)
        w.show()
        w.set_dataframe(df)
        _APP.processEvents()

        # Priority picks umap_1 / umap_2 automatically
        assert w.x_combo.currentText() == "umap_1"
        assert w.y_combo.currentText() == "umap_2"
        # Default color chooses condition (categorical)
        assert w.color_combo.currentData() == "condition"

        # Trigger initial paint to populate Layer-1 raster cache
        w.canvas.repaint()
        builds_before_drag = w.canvas.raster_build_count
        assert builds_before_drag >= 1

        emitted: list[list[int]] = []
        w.selection_changed.connect(emitted.append)

        # Box select cluster 2 near (10, 10)
        w.set_interaction_mode("box")
        p0 = QPointF(*w.canvas.data_to_pixel(9.5, 11.5))
        p1 = QPointF(*w.canvas.data_to_pixel(11.5, 9.5))
        w.canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, p0))
        # Intermediate drags MUST NOT re-rasterize point cloud (zero rebuilds!)
        for step in range(1, 8):
            frac = step / 8.0
            pm = QPointF(p0.x() + (p1.x() - p0.x()) * frac, p0.y() + (p1.y() - p0.y()) * frac)
            w.canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, pm))
            w.canvas.repaint()
        assert w.canvas.raster_build_count == builds_before_drag

        w.canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, p1))
        assert len(emitted) == 1
        assert len(emitted[-1]) == 10
        assert len(w.selected_uids()) == 10

        # Hide excluded -> artifact cell #1 (at 0, 0) cannot be brushed in cluster 1
        w.set_hide_excluded(True)
        w.set_interaction_mode("lasso")
        poly_data = [(-0.5, -0.5), (2.0, -0.5), (2.0, 2.0), (-0.5, 2.0)]
        poly_px = [QPointF(*w.canvas.data_to_pixel(px, py)) for px, py in poly_data]
        w.canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, poly_px[0]))
        for pt in poly_px[1:]:
            w.canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, pt))
        w.canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, poly_px[-1]))
        # 10 cells in cluster 1 minus 1 hidden artifact = 9 cells!
        assert len(emitted[-1]) == 9

        # Shift+Box adds cluster 2 back -> 9 + 10 = 19 cells!
        w.set_interaction_mode("box")
        w.canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, p0, modifiers=Qt.ShiftModifier))
        w.canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, p1, modifiers=Qt.ShiftModifier))
        w.canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, p1, modifiers=Qt.ShiftModifier))
        assert len(emitted[-1]) == 19

        # Switching color to continuous 'area' & 'qc_flag' + all 3 themes paints cleanly
        for col in ("area", "qc_flag", None):
            w.set_color_column(col)
            w.canvas.repaint()
        for tid in ("graphite", "classic", "obsidian"):
            w.set_tokens(get_theme_tokens(tid))
            w.canvas.repaint()
    finally:
        w.close()


# ---------------------------------------------------------------------------
# 8. Stage B: CellGalleryWidget async/sync paging, sorting, channels & badges
# ---------------------------------------------------------------------------


def test_cell_gallery_widget_async_paging_sorting_channels_and_qc_badges():
    _app()
    from momia3.gui.cell_gallery import CellGalleryWidget

    h, w = 220, 220
    phase = np.full((h, w), 1000.0, dtype=np.float32)
    gfp = np.zeros((h, w), dtype=np.float32)
    labels = np.zeros((h, w), dtype=np.int32)

    rows = []
    for idx in range(25):
        r0 = 8 + (idx // 5) * 40
        c0 = 8 + (idx % 5) * 40
        size = 10 + (idx % 7) * 2
        lbl = idx + 1
        labels[r0 : r0 + size, c0 : c0 + size] = lbl
        phase[r0 : r0 + size, c0 : c0 + size] = 350.0
        gfp[r0 + 2 : r0 + size - 2, c0 + 2 : c0 + size - 2] = float((idx + 1) * 200)
        rows.append(
            {
                "fov_id": 0,
                "frame": 0,
                "label": lbl,
                "area": float(size * size),
                "eccentricity": float(0.1 + 0.03 * idx),
                "bbox": {"x0": c0, "y0": r0, "x1": c0 + size, "y1": r0 + size},
            }
        )

    df = ensure_cell_gallery_table(pl.DataFrame(rows))
    provider = GalleryFrameProvider()
    provider.set_memory_frame({"Phase": phase, "GFP": gfp}, labels, fov_id=0, frame=0)

    gal = CellGalleryWidget(tokens=get_theme_tokens("obsidian"), sync_crop=False)
    try:
        gal.resize(480, 440)
        gal.show()
        gal.set_frame_provider(provider)
        gal.set_page_size(16)
        gal.set_dataframe(df)
        gal.wait_for_crops(5000)
        _APP.processEvents()

        # Page 1 of 2 (16 / 25)
        tiles = gal.current_tiles()
        assert len(tiles) == 16
        assert "Page 1 / 2" in gal.page_label.text()
        # Sorted descending by area by default -> first tile area >= last tile area
        assert float(tiles[0].crop.sort_value) >= float(tiles[-1].crop.sort_value)

        # Next page shows remaining 9 cells
        gal.next_page()
        gal.wait_for_crops(5000)
        _APP.processEvents()
        assert len(gal.current_tiles()) == 9
        assert "Page 2 / 2" in gal.page_label.text()

        # Switch to Composite channel & toggle outline cleanly
        comp_idx = gal.channel_combo.findText("Composite")
        assert comp_idx >= 0
        gal.channel_combo.setCurrentIndex(comp_idx)
        gal.wait_for_crops(5000)
        _APP.processEvents()
        assert len(gal.current_tiles()) == 9
        gal.outline_check.setChecked(False)
        gal.outline_check.setChecked(True)
        for t in gal.current_tiles():
            t.repaint()

        # In-place QC badge update without re-cropping
        first_uid = gal.current_tiles()[0].cell_uid
        df_art = apply_qc_flag(df, [first_uid], "artifact")
        gal.update_dataframe_qc(df_art)
        assert gal._tiles[first_uid].qc_flag == "artifact"
        gal._tiles[first_uid].repaint()
    finally:
        gal.dispose()
        gal.close()
        gal.wait_for_crops(5000)


# ---------------------------------------------------------------------------
# 9. Bidirectional ResultsPanel <-> Scatter/Gallery sync (incl. >500 rows)
# ---------------------------------------------------------------------------


def test_results_panel_bidirectional_sync_beyond_500_rows():
    _app()
    from momia3.gui.gallery_explorer import CellGalleryWindow
    from momia3.gui.results import ResultsPanel

    n = 620
    df = ensure_cell_gallery_table(
        pl.DataFrame(
            {
                "fov_id": [0] * n,
                "frame": [0] * n,
                "label": list(range(1, n + 1)),
                "umap_1": [float(i) for i in range(n)],
                "umap_2": [float((i % 20) * 0.5) for i in range(n)],
                "area": [float(50 + i) for i in range(n)],
            }
        )
    )

    panel = ResultsPanel(tokens=get_theme_tokens("obsidian"))
    win = CellGalleryWindow(tokens=get_theme_tokens("obsidian"), sync_crop=True)
    try:
        panel.update_from_run(cells_df=df, metrics=[], scope="Full", source_name="test")
        win.explorer.set_cells_dataframe(df)

        # Wire bidirectional selection just as MainShell does
        win.selection_changed.connect(panel.set_selected_cell_uids)
        panel.cells_selection_changed.connect(win.set_selected_uids)

        # Initially capped at MAX_DISPLAY_ROWS = 500
        assert panel.cells_table.rowCount() == 500

        # Brush cells beyond row 500 (labels 580..589) -> ResultsPanel auto-reveals them via Selected-only!
        tail_uids = df.filter(pl.col("label").is_between(580, 589))["cell_uid"].to_list()
        win.selection_changed.emit(tail_uids)
        assert panel.selected_only_check.isChecked() is True
        assert panel.cells_table.rowCount() == 10
        assert set(panel.selected_cell_uids()) == set(tail_uids)

        # Turn Selected-only off, sort by area descending, and select visual row 0 in table ->
        # cell_uid mapping must still select the highest-area cell (label=620) in Scatter!
        panel.selected_only_check.setChecked(False)
        area_col = [panel.cells_table.horizontalHeaderItem(c).text() for c in range(panel.cells_table.columnCount())].index("area")
        panel.cells_table.sortItems(area_col, Qt.DescendingOrder)
        panel.cells_table.selectRow(0)
        _APP.processEvents()
        assert len(win.scatter.selected_uids()) == 1
        # Visual row 0 after descending sort of first 500 rows is label 500
        chosen_uid = win.scatter.selected_uids()[0]
        chosen_lbl = int(df.filter(pl.col("cell_uid") == chosen_uid)["label"][0])
        assert chosen_lbl == 500
    finally:
        win.close()
        panel.close()


# ---------------------------------------------------------------------------
# 10. Full E2E MainShell closed loop:
#     Scatter Brush -> Table Sync -> Gallery Refresh -> Cross-FOV / Cross-Frame
#     Click Focus + Zoom + PR #1 VisPy Highlight -> Batch QC + Undo + Save QC
# ---------------------------------------------------------------------------


def test_e2e_shell_linked_brushing_cross_fov_focus_vispy_highlight_and_qc_writeback(tmp_path: Path):
    _app()
    from types import SimpleNamespace

    from momia3.gui.shell import MainShell
    from tests.test_cell_preview import Labels as MockLabels, _FakeOverlay, _FakeViewer

    # Build a real 2-FOV momia3.Project on disk with untouched raw TIFFs & Zarr labels
    raw_dir = tmp_path / "raw_e2e"
    raw_dir.mkdir()
    raw_bytes_orig: dict[Path, bytes] = {}
    labels_by_fov: dict[int, np.ndarray] = {}

    for fid in (0, 1):
        phase = np.full((120, 140), 1500, dtype=np.uint16)
        gfp = np.full((120, 140), 100, dtype=np.uint16)
        lbl = np.zeros((120, 140), dtype=np.uint16)
        # Distinct positions per FOV so camera center checks prove exact FOV switch
        if fid == 0:
            lbl[12:28, 14:34] = 1
            lbl[40:58, 20:42] = 2
        else:
            lbl[70:92, 84:112] = 1
            lbl[20:36, 90:114] = 2
        phase[lbl > 0] = 450
        gfp[lbl == 1] = 4500
        tif_path = raw_dir / f"fov_{fid}.tif"
        tifffile.imwrite(str(tif_path), np.stack([phase, gfp], axis=0), metadata={"axes": "CYX"})
        raw_bytes_orig[tif_path] = tif_path.read_bytes()
        labels_by_fov[fid] = lbl

    proj = Project.create(tmp_path / "e2e.momia3", name="e2e_screen", raw_roots={"RAW_ROOT": raw_dir})
    proj.register_fovs(raw_dir)
    for fid in (0, 1):
        proj.write_labels(fid, labels_by_fov[fid])
        ch0 = proj.get_raw_frame(fid, 0, t=0)
        ch1 = proj.get_raw_frame(fid, 1, t=0)
        tbl = pl.from_arrow(
            labels_to_cells(labels_by_fov[fid], fov_id=fid, frame=0, intensity={"Phase": ch0, "GFP": ch1})
        ).with_columns(
            pl.Series("umap_1", [float(fid * 10 + i) for i in range(2)], dtype=pl.Float32),
            pl.Series("umap_2", [float(fid * 10 + i * 2) for i in range(2)], dtype=pl.Float32),
        )
        proj.write_cells(tbl, partition_key=f"fov_{fid:03d}")

    shell = MainShell()
    try:
        # Attach fake HyperView/Viewer + VisPy overlay (avoiding GL context in offscreen CI)
        lyr0 = MockLabels(labels_by_fov[0].copy(), name="Labels (Project)")
        viewer = _FakeViewer(layers=[lyr0], step=(0, 0, 0), zoom=1.0)
        viewer.camera.center = (0.0, 0.0)
        fake_ov = _FakeOverlay(tokens=shell.tokens)
        shell._viewer_panel._hyperview = SimpleNamespace(
            viewer=viewer,
            layers=viewer.layers,
            width=lambda: 640,
            height=lambda: 480,
        )
        shell._cell_overlay = fake_ov
        viewer.dims.events.current_step.connect(shell._on_dims_step_changed)

        # Bind active project starting at FOV 0
        shell._dataset_panel.project.active_project = proj
        shell._dataset_panel.project.active_fov_id = 0
        shell._inspector.results_panel.set_project(proj)

        # Intercept _load_project_fov to update mock viewer's Labels layer deterministically
        loaded_fov_calls: list[int] = []

        def _mock_load_fov(p, fov_id: int, calibrated: bool = False):
            loaded_fov_calls.append(int(fov_id))
            shell._clear_cell_interaction_state(clear_history=True)
            viewer.layers["Labels (Project)"].data = p.get_labels(int(fov_id), t=0).copy()

        shell._load_project_fov = _mock_load_fov  # type: ignore[method-assign]

        # 1. Open CellGalleryWindow via ResultsPanel button -> auto-loads all 4 Project cells!
        win = shell.open_cell_gallery(sync_crop=True)
        win.resize(980, 620)
        _APP.processEvents()
        assert win.explorer.dataframe is not None
        assert win.explorer.dataframe.height == 4
        assert len(win.gallery.current_tiles()) == 4

        # 2. Box brush FOV 1 cluster around umap=(10..11, 10..12)
        win.scatter.set_interaction_mode("box")
        p0 = QPointF(*win.scatter.canvas.data_to_pixel(9.2, 13.0))
        p1 = QPointF(*win.scatter.canvas.data_to_pixel(12.0, 9.2))
        win.scatter.canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, p0))
        win.scatter.canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, p1))
        win.scatter.canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, p1))
        _APP.processEvents()

        # Scatter -> ResultsPanel table & CellGallery synced to the 2 FOV-1 cells!
        assert len(win.scatter.selected_uids()) == 2
        assert set(shell._inspector.results_panel.selected_cell_uids()) == set(win.scatter.selected_uids())
        assert len(win.gallery.current_tiles()) == 2
        assert all(t.crop.fov_id == 1 for t in win.gallery.current_tiles())

        # 3. Click thumbnail for FOV 1, label #1 (located at y=70..92, x=84..112)
        tile_f1_c1 = next(t for t in win.gallery.current_tiles() if t.crop.label == 1)
        tile_f1_c1.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, QPointF(20.0, 20.0)))
        _APP.processEvents()

        # Verify cross-FOV jump + exact camera center/zoom + PR #1 VisPy selection contour!
        assert loaded_fov_calls == [1]
        assert shell._dataset_panel.project.active_fov_id == 1
        assert viewer.camera.center[0] == pytest.approx(81.0, abs=1.5)
        assert viewer.camera.center[1] == pytest.approx(98.0, abs=1.5)
        assert viewer.camera.zoom > 1.5
        assert shell._selected_cell_ids == [1]
        assert fake_ov.selection.visible is True
        assert len(fake_ov.selection_segments) > 10

        # 4. One-click Mark Artifact on selected tile -> real-time refresh across Scatter, Gallery, ResultsPanel!
        win.gallery.mark_artifact_btn.click()
        _APP.processEvents()
        assert tile_f1_c1.qc_flag == "artifact"
        assert "1 art" in shell._inspector.results_panel.qc_badge.text()
        assert win.gallery.undo_qc_btn.isEnabled() is True

        # Save QC to Project -> persists cleanly & leaves raw TIFFs byte-identical!
        written = win.explorer.save_qc_to_project()
        assert len(written) >= 2
        reloaded = proj.scan_cells().collect()
        row_art = reloaded.filter((pl.col("fov_id") == 1) & (pl.col("label") == 1))
        assert row_art["qc_flag"][0] == "artifact"
        assert row_art["is_artifact"][0] is True
        assert row_art["include"][0] is False
        for tif_path, orig in raw_bytes_orig.items():
            assert tif_path.read_bytes() == orig

        # Undo QC restores valid state across all views
        win.gallery.undo_qc_btn.click()
        _APP.processEvents()
        assert tile_f1_c1.qc_flag == "valid"
        assert "QC OK" in shell._inspector.results_panel.qc_badge.text()

        # Export CSV from ResultsPanel contains qc_flag column
        csv_out = tmp_path / "exported_cells.csv"
        shell._inspector.results_panel.export_csv(csv_out)
        csv_df = pl.read_csv(csv_out)
        assert "qc_flag" in csv_df.columns

        # 5. Cross-frame jump on 3D (T=3, H, W) volume advances dims BEFORE selecting (no ghost wipe!)
        vol3 = np.zeros((3, 120, 140), dtype=np.int32)
        vol3[2, 30:50, 40:70] = 9
        viewer.layers["Labels (Project)"].data = vol3
        viewer.layers["Labels (Project)"].ndim = 3
        viewer.dims.current_step = (0, 0, 0)
        ok = shell.focus_cell_on_canvas(fov_id=1, frame=2, label=9)
        assert ok is True
        assert viewer.dims.current_step[0] == 2
        assert shell._selected_cell_ids == [9]
        assert fake_ov.selection.visible is True
        assert viewer.camera.center[0] == pytest.approx(40.0, abs=1.5)
        assert viewer.camera.center[1] == pytest.approx(55.0, abs=1.5)

        # 6. Live theme switch propagates cleanly to CellGalleryWindow
        for tid in ("graphite", "classic", "obsidian"):
            shell.apply_theme(tid)
            assert win.tokens.theme_id == tid
            win.scatter.canvas.repaint()
    finally:
        shell.close()
