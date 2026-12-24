"""Tests for Zeiss HT plate-map parsing, multi-file virtual FOVs, streaming batch execution, and Task C well queries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import tifffile

from momia3.analytics.plate_map import (
    FilenameRule,
    parse_filename_metadata,
    parse_zeiss_ht_well,
)
from momia3.models.cellsift import scorer as cs_scorer
from momia3.pipeline.dag import (
    DagEdgeSpec,
    DagNodeSpec,
    DagWorkflow,
    export_workflow_json,
)
from momia3.pipeline.engine import run_project_dag_batch
from momia3.project import Project


# ---------------------------------------------------------------------------
# 1. Zeiss HT transposed block well parser (96-well)
# ---------------------------------------------------------------------------


def test_zeiss_ht_block_well_parser_and_no_collisions():
    # Direct unit checks of block offsets and transpose (local A..D -> cols, local 1..8 -> rows A..H)
    assert parse_zeiss_ht_well("row1-4", "A1") == ("A01", "A", 1)
    assert parse_zeiss_ht_well("rowA-D", "A1") == ("A01", "A", 1)
    assert parse_zeiss_ht_well("row1-4", "B3") == ("C02", "C", 2)
    assert parse_zeiss_ht_well("row1-4", "D8") == ("H04", "H", 4)
    assert parse_zeiss_ht_well("row5-8", "A1") == ("A05", "A", 5)
    assert parse_zeiss_ht_well("row5-8", "B3") == ("C06", "C", 6)
    assert parse_zeiss_ht_well("row5-8", "D8") == ("H08", "H", 8)
    assert parse_zeiss_ht_well("row9-12", "A1") == ("A09", "A", 9)
    assert parse_zeiss_ht_well("row9-12", "B3") == ("C10", "C", 10)
    assert parse_zeiss_ht_well("row9-12", "D8") == ("H12", "H", 12)

    with pytest.raises(ValueError):
        parse_zeiss_ht_well("row13-16", "A1")
    with pytest.raises(ValueError):
        parse_zeiss_ht_well("row1-4", "E1")
    with pytest.raises(ValueError):
        parse_zeiss_ht_well("row1-4", "A9")

    # Full 96-well plate across 3 sub-scans (including Plate 1's rowA-D alias): zero collisions
    paths: list[str] = []
    site = 0
    for block in ("rowA-D", "row5-8", "row9-12"):
        for l_ch in ("A", "B", "C", "D"):
            for l_num in range(1, 9):
                paths.append(
                    f"#7/2024-01-22/20240118_HT_differetial_plate7_{block}/"
                    f"20240118_HT_differetial_plate7_{block}_S{site:04d}(P7-{l_ch}{l_num})_C00(Bright)_M0000_ORG.tif"
                )
                site += 1

    # Both explicit preset and 'auto' mode resolve all 96 unique wells identically
    for rule in (
        FilenameRule(mode="preset", preset_name="zeiss_ht_block_well"),
        FilenameRule(mode="auto"),
    ):
        df = parse_filename_metadata(paths, rule)
        assert df.height == 96
        wells = set(df["well"].to_list())
        expected = {f"{r}{c:02d}" for r in "ABCDEFGH" for c in range(1, 13)}
        assert wells == expected
        assert set(df["well_id"].to_list()) == expected
        assert set(df["scan_block"].to_list()) == {"rowA-D", "row5-8", "row9-12"}
        assert len(set(df["local_well"].to_list())) == 32
        assert set(df["plate_dir"].to_list()) == {"#7"}
        assert set(df["plate_id"].to_list()) == {"plate7"}
        assert set(df["plate_format"].to_list()) == {"96-well"}
        assert set(df["fov_in_well"].to_list()) == {7}


# ---------------------------------------------------------------------------
# 2. Multi-file virtual FOV registration + bad-file skipping
# ---------------------------------------------------------------------------


def _write_synthetic_cell_triplet(
    out_dir: Path,
    stem: str,
    *,
    shape: tuple[int, int] = (224, 224),
    n_cells: int = 3,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = shape
    bright = np.full((h, w), 14000, dtype=np.uint16)
    af594 = np.full((h, w), 600, dtype=np.uint16)
    dapi = np.full((h, w), 500, dtype=np.uint16)
    for idx in range(n_cells):
        y0 = 30 + (idx % 3) * 55
        x0 = 30 + (idx // 3) * 55
        bright[y0 : y0 + 24, x0 : x0 + 18] = 6000
        af594[y0 : y0 + 24, x0 : x0 + 18] = 4500
        dapi[y0 + 4 : y0 + 20, x0 + 3 : x0 + 15] = 3800

    p_b = out_dir / f"{stem}_C00(Bright)_M0000_ORG.tif"
    p_r = out_dir / f"{stem}_C01(AF594)_M0000_ORG.tif"
    p_d = out_dir / f"{stem}_C02(DAPI)_M0000_ORG.tif"
    tifffile.imwrite(str(p_b), bright)
    tifffile.imwrite(str(p_r), af594)
    tifffile.imwrite(str(p_d), dapi)
    return {"Bright": p_b, "AF594": p_r, "DAPI": p_d}


def test_register_multichannel_fovs_and_bad_file_skipping(tmp_path: Path):
    raw_root = tmp_path / "raw_data"
    p7_b1 = raw_root / "#7" / "2024-01-22" / "20240118_HT_differetial_plate7_row1-4"
    p7_b2 = raw_root / "#7" / "2024-01-22" / "20240118_HT_differetial_plate7_row5-8"

    # 4 valid FOVs across two blocks with identical local_well B3 -> distinct C02 vs C06
    _write_synthetic_cell_triplet(p7_b1, "20240118_HT_differetial_plate7_row1-4_S0001(P1-B3)")
    _write_synthetic_cell_triplet(p7_b1, "20240118_HT_differetial_plate7_row1-4_S0002(P2-B3)")
    _write_synthetic_cell_triplet(p7_b2, "20240118_HT_differetial_plate7_row5-8_S0001(P1-B3)")
    _write_synthetic_cell_triplet(p7_b2, "20240118_HT_differetial_plate7_row5-8_S0002(P2-B3)")

    # 1 FOV with a 0-byte AF594 file
    bad_zero = _write_synthetic_cell_triplet(p7_b1, "20240118_HT_differetial_plate7_row1-4_S0099(P3-B3)")
    bad_zero["AF594"].write_bytes(b"")

    # 1 FOV missing DAPI completely
    bad_miss = _write_synthetic_cell_triplet(p7_b2, "20240118_HT_differetial_plate7_row5-8_S0098(P3-B3)")
    bad_miss["DAPI"].unlink()

    # 1 stray unmatched tif
    tifffile.imwrite(str(p7_b1 / "notes_preview.tif"), np.zeros((16, 16), dtype=np.uint8))

    proj = Project.create(
        tmp_path / "p7_virtual.momia3",
        pixel_microns=0.065,
        raw_roots={"RAW_ROOT": raw_root},
    )
    fovs, skipped = proj.register_multichannel_fovs(
        raw_root / "#7",
        channel_roles={"Bright": "brightfield", "AF594": "fluorescence", "DAPI": "fluorescence"},
        batch_id="plate7",
    )

    assert fovs.height == 4
    assert proj.channels == ("Bright", "AF594", "DAPI")
    assert set(fovs["well_id"].to_list()) == {"C02", "C06"}
    assert set(fovs["local_well"].to_list()) == {"B3"}
    assert set(fovs["scan_block"].to_list()) == {"row1-4", "row5-8"}
    assert set(fovs["plate_dir"].to_list()) == {"#7"}
    assert set(fovs["plate_id"].to_list()) == {"plate7"}
    assert set(fovs["plate_format"].to_list()) == {"96-well"}
    assert set(fovs["qc_status"].to_list()) == {"pending"}
    for col in (
        "channel_uris",
        "well_row",
        "well_col",
        "site_id",
        "fov_in_well",
        "cellsift_mean_score",
        "cellsift_high_frac",
        "cellsift_pass_frac",
        "cellsift_n_cells_raw",
        "cellsift_n_cells_kept",
    ):
        assert col in fovs.columns

    # skipped_fovs.csv persisted and records 0-byte, missing_channel, and unmatched_pattern
    skip_csv = proj.tables_dir / "skipped_fovs.csv"
    assert skip_csv.is_file()
    reasons = set(skipped["reason"].to_list())
    assert {"zero_byte_file", "missing_channel", "unmatched_pattern"} <= reasons

    # Verify virtual channel_uris and zero-copy on-demand loading via open_raw_fov()
    ch_map = json.loads(fovs["channel_uris"][0])
    assert list(ch_map.keys()) == ["Bright", "AF594", "DAPI"]
    assert all(u.startswith("${RAW_ROOT}/") for u in ch_map.values())

    loaded = proj.open_raw_fov(0)
    assert loaded.source == "virtual_multichannel"
    assert [c.name for c in loaded.channels] == ["Bright", "AF594", "DAPI"]
    assert np.asarray(loaded.channels[0].data).shape == (224, 224)

    # verify_raw_sources checks all 3 files per FOV
    ver = proj.verify_raw_sources()
    assert ver["total"] == 4 and ver["ok"] == 4 and ver["missing"] == [] and ver["size_mismatch"] == []

    # Idempotent re-registration adds 0 duplicates
    fovs_again, _ = proj.register_multichannel_fovs(raw_root / "#7", batch_id="plate7")
    assert fovs_again.height == 4


# ---------------------------------------------------------------------------
# 3. Streaming chunked batch + error isolation + resume + Task C well queries
# ---------------------------------------------------------------------------


def test_streaming_batch_error_isolation_resume_and_well_summary(tmp_path: Path, monkeypatch):
    raw_root = tmp_path / "raw_plate"
    b1 = raw_root / "#7" / "2024-01-22" / "20240118_HT_differetial_plate7_row1-4"
    b2 = raw_root / "#7" / "2024-01-22" / "20240118_HT_differetial_plate7_row5-8"

    # Well C02 (row1-4 B3): 3 high-quality FOVs; Well C06 (row5-8 B3): 3 low-quality FOVs
    triplets: list[dict[str, Path]] = []
    for p_idx in (1, 2, 3):
        triplets.append(
            _write_synthetic_cell_triplet(
                b1, f"20240118_HT_differetial_plate7_row1-4_S{p_idx:04d}(P{p_idx}-B3)", n_cells=4
            )
        )
    for p_idx in (1, 2, 3):
        triplets.append(
            _write_synthetic_cell_triplet(
                b2, f"20240118_HT_differetial_plate7_row5-8_S{p_idx:04d}(P{p_idx}-B3)", n_cells=4
            )
        )

    proj = Project.create(
        tmp_path / "batch_test.momia3",
        pixel_microns=0.065,
        raw_roots={"RAW_ROOT": raw_root},
    )
    fovs, _ = proj.register_multichannel_fovs(raw_root / "#7", batch_id="plate7")
    assert fovs.height == 6

    # Corrupt FOV 4's Bright TIFF body AFTER registration (non-zero garbage) to verify runtime error isolation
    corrupt_path = triplets[4]["Bright"]
    backup_bytes = corrupt_path.read_bytes()
    corrupt_path.write_bytes(b"NOT_A_VALID_TIFF_PAYLOAD_1234567890")

    # Mock CellSiftScorer.predict_rgba_batches so test runs cleanly without GPU/weights
    # High mean intensity on AF594 -> score 0.15 (HIGH), low -> 0.80 (LOW), varied by FOV order
    call_counter = {"n": 0}

    def fake_predict(self, rgba_patches, *, batch_size=128, half=True):
        del batch_size, half
        arr = np.asarray(rgba_patches)
        n = arr.shape[0]
        call_counter["n"] += 1
        # Distinguish wells via patch count / call index cleanly using deterministic mock
        return np.full(n, 0.15 if call_counter["n"] <= 3 else 0.78, dtype=np.float32)

    monkeypatch.setattr(cs_scorer.CellSiftScorer, "predict_rgba_batches", fake_predict)

    wf = DagWorkflow(
        name="seg_cellsift_measure",
        nodes=[
            DagNodeSpec("src_b", "gui.channel_source", "Bright", {"channel": "Bright"}, 0, 0),
            DagNodeSpec("src_r", "gui.channel_source", "AF594", {"channel": "AF594"}, 0, 100),
            DagNodeSpec("src_d", "gui.channel_source", "DAPI", {"channel": "DAPI"}, 0, 200),
            DagNodeSpec(
                "thr",
                "segment.threshold_segment",
                "Threshold",
                {"method": "otsu", "dark_foreground": True, "min_size": 20},
                150,
                0,
            ),
            DagNodeSpec("m2l", "segment.mask_to_labels", "Labels", {"min_size": 20}, 300, 0),
            DagNodeSpec(
                "cs",
                "segment.cellsift_filter",
                "CellSift",
                {
                    "patch_size": 224,
                    "cover_edges": False,
                    "enable_bouncer": False,
                    "filter_mode": "keep_high_mid",
                    "threshold_high": 0.30,
                    "threshold_low": 0.60,
                },
                450,
                0,
            ),
            DagNodeSpec("meas", "gui.multi_measure", "Measure", {"pixel_microns": 0.065}, 600, 0),
        ],
        edges=[
            DagEdgeSpec("src_b", "image", "thr", "image"),
            DagEdgeSpec("thr", "mask", "m2l", "mask"),
            DagEdgeSpec("src_b", "image", "cs", "image"),
            DagEdgeSpec("m2l", "labels", "cs", "labels"),
            DagEdgeSpec("src_r", "image", "cs", "nilered"),
            DagEdgeSpec("src_d", "image", "cs", "dapi"),
            DagEdgeSpec("cs", "labels", "meas", "labels"),
            DagEdgeSpec("src_b", "image", "meas", "ch_1"),
            DagEdgeSpec("src_r", "image", "meas", "ch_2"),
            DagEdgeSpec("src_d", "image", "meas", "ch_3"),
        ],
        active_node="meas",
    )
    recipe = export_workflow_json(wf)

    # Pass 1: 5 succeed, 1 fails (isolated into failed_fovs.parquet without aborting)
    res1 = run_project_dag_batch(recipe, proj.root, chunk_size=2, prefetch_workers=2, resume=True)
    meta1 = res1.outputs["dag_batch"]
    assert meta1["n_fovs_computed"] == 5
    assert meta1["n_fovs_failed"] == 1
    assert meta1["n_fovs_skipped_resume"] == 0
    assert (proj.tables_dir / "failed_fovs.parquet").is_file()
    failed_df = pl.read_parquet(proj.tables_dir / "failed_fovs.parquet")
    assert failed_df.height == 1
    assert int(failed_df["fov_id"][0]) == 4
    assert failed_df["stage"][0] == "io_load"

    # Check fovs.parquet received CellSift summary metrics
    proj_re = Project.open(proj.root, read_only=True)
    fovs_after1 = proj_re.fovs
    assert fovs_after1.filter(pl.col("qc_status") == "done").height == 5
    assert fovs_after1.filter(pl.col("qc_status") == "failed").height == 1
    c02_scores = fovs_after1.filter(pl.col("well_id") == "C02")["cellsift_mean_score"].to_list()
    assert all(s is not None and abs(s - 0.15) < 1e-4 for s in c02_scores)

    # Check cells table has multi-channel intensities AND joined cellsift_score
    cells1 = proj_re.scan_cells().collect()
    assert cells1.height == 12  # 3 HIGH FOVs * 4 cells each (LOW FOVs filtered to 0 cells)
    for col in ("Bright_mean", "AF594_mean", "DAPI_mean", "cellsift_score", "cellsift_tier"):
        assert col in cells1.columns

    # Restore corrupted file and run Pass 2 with resume=True: skips 5 done FOVs, recovers FOV 4
    corrupt_path.write_bytes(backup_bytes)
    calls_before_p2 = call_counter["n"]
    res2 = run_project_dag_batch(recipe, proj.root, chunk_size=2, prefetch_workers=2, resume=True)
    meta2 = res2.outputs["dag_batch"]
    assert meta2["n_fovs_skipped_resume"] == 5
    assert meta2["n_fovs_computed"] == 1
    assert meta2["n_fovs_failed"] == 0
    assert call_counter["n"] == calls_before_p2 + 1
    assert not (proj.tables_dir / "failed_fovs.parquet").exists()

    # Pass 3 with resume=True: 100% skipped, zero compute!
    calls_before_p3 = call_counter["n"]
    res3 = run_project_dag_batch(recipe, proj.root, chunk_size=2, prefetch_workers=2, resume=True)
    meta3 = res3.outputs["dag_batch"]
    assert meta3["n_fovs_skipped_resume"] == 6
    assert meta3["n_fovs_computed"] == 0
    assert meta3["n_fovs_failed"] == 0
    assert call_counter["n"] == calls_before_p3

    # Task C well_summary() & fovs_in_well() APIs
    proj_final = Project.open(proj.root, read_only=True)
    ws = proj_final.well_summary(plate_id="plate7")
    assert ws.height == 2
    assert ws["well_id"].to_list() == ["C02", "C06"]
    assert ws["n_fovs"].to_list() == [3, 3]
    assert ws["n_fovs_done"].to_list() == [3, 3]
    assert ws["qc_status"].to_list() == ["done", "done"]
    assert ws["qc_tier"].to_list() == ["HIGH", "LOW"]
    assert ws["cellsift_n_cells_raw"].to_list() == [12, 12]
    assert ws["cellsift_n_cells_kept"].to_list() == [12, 0]
    assert ws["cell_keep_frac"][0] == pytest.approx(1.0)
    assert ws["cell_keep_frac"][1] == pytest.approx(0.0)

    # fovs_in_well normalizes 'c2' -> 'C02' and sorts by fov_in_well
    well_fovs = proj_final.fovs_in_well("plate7", "c2")
    assert well_fovs.height == 3
    assert well_fovs["fov_in_well"].to_list() == [1, 2, 3]


_REAL_PLATE7_DIR = Path(
    r"E:\Research\zxy\projects\OmniMOMIA\momia2-gui-main\stage0_cellsift\data\original\#7"
)


@pytest.mark.skipif(
    not _REAL_PLATE7_DIR.is_dir(),
    reason="Real Plate 7 dataset not present on disk",
)
def test_real_plate7_registration_96_wells_x_12_fovs(tmp_path: Path):
    proj = Project.create(
        tmp_path / "p7_index_check.momia3",
        pixel_microns=0.065,
        raw_roots={"RAW_ROOT": _REAL_PLATE7_DIR.parent},
    )
    fovs, skipped = proj.register_multichannel_fovs(
        _REAL_PLATE7_DIR,
        channel_roles={"Bright": "brightfield", "AF594": "fluorescence", "DAPI": "fluorescence"},
        batch_id="plate7",
        inspect_first_only=True,
    )
    assert fovs.height == 1152
    assert skipped.height == 0
    ws = proj.well_summary(plate_id="plate7")
    assert ws.height == 96
    assert set(ws["n_fovs"].to_list()) == {12}
    assert set(ws["well_id"].to_list()) == {f"{r}{c:02d}" for r in "ABCDEFGH" for c in range(1, 13)}
    assert proj.fovs_in_well("plate7", "C02").height == 12
