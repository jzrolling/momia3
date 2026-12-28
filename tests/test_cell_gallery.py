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
