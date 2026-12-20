"""Tests for user-configurable plate-map / filename parsing and P3 #3 screening statistics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from momia3.analytics.plate_map import (
    FilenameRule,
    PlateRangeRule,
    build_plate_map_from_ranges,
    load_plate_map,
    map_fovs_to_plate,
    normalize_well_id,
    parse_filename_metadata,
)
from momia3.analytics.screening import (
    AggregateGroupParams,
    BatchNormParams,
    DoseDTWParams,
    EffectSizeParams,
    OutlierBatchParams,
    aggregate_by_group,
    dose_trajectory_dtw,
    normalize_batch,
    rank_effect_sizes,
    remove_outliers_batch,
)
from momia3.pipeline.registry import get as get_op


def test_normalize_well_id_and_filename_presets_templates_regex():
    assert normalize_well_id("A1") == "A01"
    assert normalize_well_id("Well-b4") == "B04"
    assert normalize_well_id("r02c05") == "B05"
    assert normalize_well_id("C", col=12) == "C12"
    assert normalize_well_id(8, col=1) == "H01"
    assert normalize_well_id("Z99") is None

    # Auto mode handles mixed real-world naming styles
    paths = [
        "Batch1/Plate1_Well-A1_Pos-4.ome.tif",
        "r02c05f03p01-ch1.tiff",
        "Plate2/C03_site02.tif",
    ]
    parsed_auto = parse_filename_metadata(paths, FilenameRule(mode="auto"))
    assert parsed_auto["well"].to_list() == ["A01", "B05", "C03"]
    assert parsed_auto["pos"].to_list() == [4, 3, 2]

    # Human-friendly token template (no regex needed!)
    custom_paths = [
        "20261218/BCP_Batch2_Plate03_D7_Pos11.tif",
        "20261218/BCP_Batch2_Plate03_H12_Pos02.tif",
    ]
    rule_tpl = FilenameRule(
        mode="template",
        template="{date}/{assay}_{batch}_{plate}_{well}_Pos{pos}",
    )
    parsed_tpl = parse_filename_metadata(custom_paths, rule_tpl)
    assert parsed_tpl["well"].to_list() == ["D07", "H12"]
    assert parsed_tpl["batch"].to_list() == ["Batch2", "Batch2"]
    assert parsed_tpl["plate"].to_list() == ["Plate03", "Plate03"]
    assert parsed_tpl["pos"].to_list() == [11, 2]

    # Power-user custom regex
    rule_rx = FilenameRule(
        mode="regex",
        regex=r"(?P<strain>Msm|Ecoli)_(?P<well>[A-H]\d{1,2})_t(?P<time>\d+)",
    )
    parsed_rx = parse_filename_metadata(["Msm_E3_t015.tif"], rule_rx)
    assert parsed_rx["strain"].to_list() == ["Msm"]
    assert parsed_rx["well"].to_list() == ["E03"]
    assert parsed_rx["time"].to_list() == [15]


def test_plate_map_formats_tidy_matrix_ranges_and_join_report(tmp_path: Path):
    # 1. 2D 96-well matrix auto-detection & melting
    mat_df = pl.DataFrame(
        {
            "Row": ["A", "B"],
            "1": ["DMSO", "RIF"],
            "2": ["DMSO", "RIF"],
            "3": ["INH", "INH"],
            "4": ["INH", "INH"],
            "5": ["VAN", "VAN"],
            "6": ["VAN", "VAN"],
        }
    )
    pm_mat = load_plate_map(mat_df, layout="auto", matrix_value_name="compound")
    assert pm_mat.height == 12
    assert set(pm_mat.columns) == {"well", "compound"}
    assert pm_mat.filter(pl.col("well") == "B01")["compound"].to_list() == ["RIF"]

    # 2. Declarative range rules (later rules override earlier defaults)
    pm_ranges = build_plate_map_from_ranges(
        [
            PlateRangeRule(rows="A-B", cols="1-4", values={"compound": "RIF", "dose_uM": 1.0}),
            PlateRangeRule(rows="A-B", cols="4", values={"compound": "DMSO", "dose_uM": 0.0}),
        ]
    )
    assert pm_ranges.height == 8
    assert pm_ranges.filter(pl.col("well") == "A04")["compound"].to_list() == ["DMSO"]
    assert pm_ranges.filter(pl.col("well") == "A01")["compound"].to_list() == ["RIF"]

    # 3. Tidy CSV with non-padded well names + map_fovs_to_plate coverage report
    csv_path = tmp_path / "layout.csv"
    pl.DataFrame({"Well": ["A1", "A2", "B1"], "compound": ["DMSO", "RIF", "INH"], "dose": [0.0, 2.0, 5.0]}).write_csv(csv_path)
    pm_csv = load_plate_map(csv_path)

    fovs = pl.DataFrame(
        {
            "fov_id": [0, 1, 2],
            "rel_path": ["Well-A01_Pos-1.tif", "Well-A02_Pos-1.tif", "Well-C09_Pos-1.tif"],
        }
    )
    joined, report = map_fovs_to_plate(fovs, pm_csv)
    assert report["n_fovs"] == 3
    assert report["n_matched"] == 2
    assert report["n_unmatched"] == 1
    assert report["wells_in_fovs_missing_from_map"] == ["C09"]
    assert report["wells_in_map_missing_from_fovs"] == ["B01"]
    assert joined.filter(pl.col("fov_id") == 1)["compound"].to_list() == ["RIF"]


def test_screening_outliers_aggregation_batch_norm_dtw_and_effect_sizes():
    rng = np.random.default_rng(2026)
    rows = []
    # Two batches with strong additive (+10) & multiplicative (x2) batch shift on batch B2
    for batch, shift, scale in (("B1", 0.0, 1.0), ("B2", 10.0, 2.0)):
        for comp, dose, effect in (
            ("DMSO", 0.0, 0.0),
            ("RIF", 1.0, 2.0),
            ("RIF", 4.0, 5.0),
            ("RIF_analog", 1.0, 2.1),
            ("RIF_analog", 4.0, 4.9),
            ("VAN", 1.0, -3.0),
            ("VAN", 4.0, -6.0),
        ):
            n_cells = 40
            f1 = (rng.normal(20.0 + effect, 1.0, size=n_cells) * scale) + shift
            f2 = (rng.normal(5.0 - 0.5 * effect, 0.5, size=n_cells) * scale) + 0.5 * shift
            for i in range(n_cells):
                rows.append(
                    {
                        "batch_id": batch,
                        "well": f"{batch}_{comp}_{dose}",
                        "compound": comp,
                        "dose": dose,
                        "length_um": float(f1[i]),
                        "width_um": float(f2[i]),
                    }
                )
    # Inject 2 extreme outliers
    rows[0]["length_um"] = 999.0
    rows[1]["width_um"] = -500.0
    df = pl.DataFrame(rows)

    # 1. Outlier removal drops both extreme outliers
    cleaned = remove_outliers_batch(
        df,
        OutlierBatchParams(feature_cols=["length_um", "width_um"], group_col="well", method="mad", threshold=4.0),
    )
    assert cleaned.height < df.height
    assert float(cleaned["length_um"].max()) < 200.0
    assert float(cleaned["width_um"].min()) > -50.0

    # 2. Well/condition aggregation
    agg = aggregate_by_group(
        cleaned,
        AggregateGroupParams(
            feature_cols=["length_um", "width_um"],
            group_cols=["batch_id", "compound", "dose"],
            stats=["mean", "median", "iqr", "cv", "skew"],
            min_cells=10,
        ),
    )
    assert agg.height == 14
    assert "length_um__median" in agg.columns and "length_um__iqr" in agg.columns

    # 3. Batch normalization: DMSO Robust MAD Z-score aligns B1 and B2 DMSO medians to ~0
    norm_mad = normalize_batch(
        cleaned,
        BatchNormParams(
            feature_cols=["length_um", "width_um"],
            batch_col="batch_id",
            method="control_mad_z",
            control_col="compound",
            control_value="DMSO",
        ),
    )
    b1_dmso = float(norm_mad.filter((pl.col("batch_id") == "B1") & (pl.col("compound") == "DMSO"))["length_um"].median())
    b2_dmso = float(norm_mad.filter((pl.col("batch_id") == "B2") & (pl.col("compound") == "DMSO"))["length_um"].median())
    assert abs(b1_dmso) < 0.05 and abs(b2_dmso) < 0.05

    # Pure-NumPy Empirical Bayes ComBat removes batch mean/scale offset
    norm_combat = normalize_batch(
        cleaned,
        BatchNormParams(feature_cols=["length_um", "width_um"], batch_col="batch_id", method="combat"),
    )
    b1_mu = float(norm_combat.filter(pl.col("batch_id") == "B1")["length_um"].mean())
    b2_mu = float(norm_combat.filter(pl.col("batch_id") == "B2")["length_um"].mean())
    assert abs(b1_mu - b2_mu) < 1.5

    # 4. Dose-trajectory DTW: RIF and RIF_analog must be much closer than RIF and VAN
    entities, dmat = dose_trajectory_dtw(
        norm_mad.filter(pl.col("compound") != "DMSO"),
        DoseDTWParams(feature_cols=["length_um", "width_um"], entity_col="compound", dose_col="dose"),
    )
    idx_rif = entities.index("RIF")
    idx_ana = entities.index("RIF_analog")
    idx_van = entities.index("VAN")
    assert dmat[idx_rif, idx_ana] < dmat[idx_rif, idx_van] * 0.2

    # 5. Effect size ranking: Cohen's d, Cliff's delta, MWU p & BH-FDR q
    eff = rank_effect_sizes(
        norm_mad,
        EffectSizeParams(feature_cols=["length_um", "width_um"], group_col="compound", control_value="DMSO"),
    )
    assert eff.height >= 4
    assert "cohens_d" in eff.columns and "cliffs_delta" in eff.columns and "fdr_q" in eff.columns
    rif_len = eff.filter((pl.col("group") == "RIF") & (pl.col("feature") == "length_um"))
    assert float(rif_len["cliffs_delta"][0]) > 0.8
    assert float(rif_len["fdr_q"][0]) < 1e-5


def test_screening_ops_registered():
    from momia3.pipeline.dag import build_dag_catalog

    for name in (
        "analytics.remove_outliers_batch",
        "analytics.aggregate_by_group",
        "analytics.normalize_batch",
        "analytics.dose_trajectory_dtw",
        "analytics.rank_effect_sizes",
    ):
        assert get_op(name).name == name

    # Ensure build_dag_catalog() succeeds cleanly with default empty params
    catalog = build_dag_catalog()
    assert "analytics.aggregate_by_group" in catalog
    assert "analytics.rank_effect_sizes" in catalog
