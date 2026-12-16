"""Unit tests for Track B downstream analytics: RodFrame Zarr tensors, length-binned
localization (Wilson 95% CI), GEMATRIA NMF, lineage conservation, PCA/UMAP, and
one-click standard static plots + GUI ResultsPanel checklist.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _make_synthetic_rod_dataset(n_cells: int = 40, n_l: int = 32, n_d: int = 8):
    """Build synthetic short (polar) and long (septal) bacteria rod tensors + cells/edges."""
    rng = np.random.default_rng(123)
    s = np.linspace(0.0, 1.0, n_l, dtype=np.float32)
    septal_profile = np.exp(-0.5 * ((s - 0.5) / 0.06) ** 2)
    polar_profile = np.exp(-0.5 * ((s - 0.08) / 0.06) ** 2) + np.exp(-0.5 * ((s - 0.92) / 0.06) ** 2)

    tensors = np.zeros((n_cells, n_l, n_d), dtype=np.float32)
    lengths = np.zeros(n_cells, dtype=np.float64)
    areas = np.zeros(n_cells, dtype=np.float64)
    for i in range(n_cells):
        base = 0.2 + rng.uniform(0.0, 0.05, size=(n_l, n_d))
        if i < n_cells // 2:
            # Short cells -> polar signal
            lengths[i] = rng.uniform(1.8, 2.6)
            areas[i] = lengths[i] * 0.75
            tensors[i] = base + 3.0 * polar_profile[:, None]
        else:
            # Long cells -> septal signal
            lengths[i] = rng.uniform(3.8, 5.2)
            areas[i] = lengths[i] * 0.80
            tensors[i] = base + 3.5 * septal_profile[:, None]

    cell_keys = np.arange(1, n_cells + 1, dtype=np.uint64)
    cells_df = pl.DataFrame(
        {
            "cell_key": cell_keys,
            "fov_id": np.zeros(n_cells, dtype=np.int32),
            "frame": np.zeros(n_cells, dtype=np.int32),
            "label": np.arange(1, n_cells + 1, dtype=np.int32),
            "length_um": lengths,
            "area_um2": areas,
            "width_median_um": rng.uniform(0.7, 0.9, size=n_cells),
        }
    )

    # Synthetic mother -> 2 daughters split edges
    edge_rows = []
    for m_idx in range(n_cells // 2, n_cells - 2, 2):
        mom_k = int(cell_keys[m_idx])
        d0_k = int(cell_keys[m_idx - n_cells // 2])
        d1_k = int(cell_keys[m_idx - n_cells // 2 + 1])
        edge_rows.append({"edge_type": "split", "src_cell_key": mom_k, "dst_cell_key": d0_k})
        edge_rows.append({"edge_type": "split", "src_cell_key": mom_k, "dst_cell_key": d1_k})
    edges_df = pl.DataFrame(edge_rows)
    return cells_df, edges_df, tensors, cell_keys


def test_rod_tensor_zarr_and_project_roundtrip(tmp_path: Path):
    from momia3 import Project

    raw_dir = tmp_path / "raw_rod"
    raw_dir.mkdir()
    img = np.full((1, 24, 24), 100, dtype=np.uint16)
    tifffile.imwrite(str(raw_dir / "f0.tif"), img, metadata={"axes": "CYX"})
    tifffile.imwrite(str(raw_dir / "f1.tif"), img, metadata={"axes": "CYX"})

    proj = Project.create(tmp_path / "rod.momia3", name="rod_proj", raw_roots={"RAW_ROOT": raw_dir})
    proj.register_fovs(raw_dir)

    t0 = np.random.default_rng(1).random((5, 32, 8), dtype=np.float32)
    t1 = np.random.default_rng(2).random((4, 32, 8), dtype=np.float32)
    proj.write_rod_tensor(0, "GFP", t0, [1, 2, 3, 4, 5], polarities=[1, -1, 1, 1, -1])
    proj.write_rod_tensor(1, "GFP", t1, [101, 102, 103, 104], polarities=[1, 1, -1, 1])

    assert proj.list_rod_tensors(0) == ["GFP"]
    got0 = proj.get_rod_tensor(0, "GFP")
    assert np.allclose(got0["data"], t0)
    assert got0["cell_keys"].tolist() == [1, 2, 3, 4, 5]
    assert got0["polarities"].tolist() == [1, -1, 1, 1, -1]

    combined = proj.load_all_rod_tensors("GFP")
    assert combined["data"].shape == (9, 32, 8)
    assert combined["cell_keys"].shape == (9,)
    assert combined["polarities"].shape == (9,)


def test_length_binned_localization_wilson_ci_and_gematria_nmf():
    from momia3.analytics import (
        GematriaNmfParams,
        LengthLocalizationParams,
        gematria_nmf,
        length_binned_localization,
        wilson_ci,
    )

    p, lo, hi = wilson_ci(0, 10)
    assert p == 0.0 and 0.0 <= lo <= hi < 0.35
    p2, lo2, hi2 = wilson_ci(8, 10)
    assert pytest.approx(p2) == 0.8 and lo2 < p2 < hi2 <= 1.0

    cells_df, _edges, tensors, cell_keys = _make_synthetic_rod_dataset()
    loc_df = length_binned_localization(
        cells_df,
        {"data": tensors, "cell_keys": cell_keys},
        LengthLocalizationParams(n_bins=4, binning="quantile"),
    )
    assert loc_df.height == 4
    # Shortest bin should be polar-dominant, longest bin should be septal-dominant
    assert float(loc_df["polar_frac"][0]) > 0.8
    assert float(loc_df["septal_frac"][-1]) > 0.8
    assert float(loc_df["septal_ci_low"][-1]) <= float(loc_df["septal_frac"][-1]) <= float(loc_df["septal_ci_high"][-1])

    # GEMATRIA NMF cleanly separates the 2 spatial modes
    nmf_res = gematria_nmf(tensors, cell_keys, GematriaNmfParams(n_components=2, max_iter=150, seed=7))
    assert nmf_res["basis_maps"].shape == (2, 32, 8)
    assert nmf_res["weights"].shape == (40, 2)
    assert nmf_res["reconstruction_error"] < 0.25
    assert float(nmf_res["basis_maps"].min()) >= 0.0
    dom = nmf_res["dominant_mode"]
    # Short cells and long cells should separate into opposite dominant NMF modes
    assert int(np.median(dom[:20])) != int(np.median(dom[20:]))


def test_lineage_conservation_and_pca_umap_embedding():
    from momia3.analytics import (
        EmbedParams,
        LineageConservationParams,
        embed_pca_umap,
        lineage_conservation,
    )

    cells_df, edges_df, _tensors, _keys = _make_synthetic_rod_dataset()
    lin = lineage_conservation(cells_df, edges_df, LineageConservationParams())
    assert lin["summary"]["n_divisions"] >= 5
    assert lin["summary"]["division_ratio_mean"] is not None
    assert 0.5 < lin["summary"]["division_ratio_mean"] < 1.5
    assert not lin["metrics_table"].is_empty()

    emb_df, info = embed_pca_umap(cells_df, EmbedParams(method="pca", n_components=2))
    assert "pca_1" in emb_df.columns and "pca_2" in emb_df.columns
    assert len(info["pca_explained_variance_ratio"]) == 2
    assert sum(info["pca_explained_variance_ratio"]) > 0.5


def test_standard_static_plots_one_click_and_results_panel(tmp_path: Path):
    pytest.importorskip("matplotlib")
    from qtpy.QtWidgets import QApplication

    from momia3.analytics import PLOT_REGISTRY, render_selected_plots
    from momia3.gui.results import ResultsPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None

    cells_df, edges_df, tensors, cell_keys = _make_synthetic_rod_dataset()
    all_ids = list(PLOT_REGISTRY.keys())

    # 1. Direct batch PNG export of all 5 standard plots
    out_png = tmp_path / "figs_png"
    saved = render_selected_plots(
        all_ids,
        output_dir=out_png,
        cells_df=cells_df,
        edges_df=edges_df,
        rod_tensors={"data": tensors, "cell_keys": cell_keys},
        fmt="png",
    )
    assert set(saved.keys()) == set(all_ids)
    for path_str in saved.values():
        p = Path(path_str)
        assert p.is_file() and p.stat().st_size > 1000

    # 2. GUI ResultsPanel checklist selection + one-click export
    panel = ResultsPanel()
    try:
        panel.update_from_run(cells_df=cells_df, metrics=[], scope="Full")
        assert set(panel.plot_checks.keys()) == set(all_ids)
        # Check only 2 plots and export as SVG
        for pid, cb in panel.plot_checks.items():
            cb.setChecked(pid in ("embedding_scatter", "length_localization_ci"))
        panel.plot_format_combo.setCurrentText("svg")
        out_svg = tmp_path / "figs_svg"
        gui_saved = panel.export_selected_plots(
            out_svg, rod_tensors={"data": tensors, "cell_keys": cell_keys}, edges_df=edges_df
        )
        assert set(gui_saved.keys()) == {"embedding_scatter", "length_localization_ci"}
        assert all(Path(p).suffix == ".svg" and Path(p).is_file() for p in gui_saved.values())
    finally:
        panel.close()
