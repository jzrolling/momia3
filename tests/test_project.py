"""Unit tests for momia3.Project, fovs schema, Zstd labels, and partitioned tables."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
import tifffile

from momia3 import Project, ProjectError, keys, schema


def _write_multichannel_tif(path: Path, data: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), data, metadata={"axes": "CYX"})
    return path


def _make_cells_df(fov_id: int, frame: int, n_cells: int = 3) -> pl.DataFrame:
    empty = pl.from_arrow(schema.empty_cells_table())
    rows = []
    for lbl in range(1, n_cells + 1):
        row = {col: None for col in empty.columns}
        row.update(
            {
                "cell_key": keys.encode_key(fov_id, frame, lbl),
                "fov_id": fov_id,
                "frame": frame,
                "label": lbl,
                "track_id": 0,
                "parent_track": 0,
                "touching_edge": False,
                "include": True,
                "area": float(100 + lbl * 10),
                "length_um": float(2.0 + 0.5 * lbl),
            }
        )
        rows.append(row)
    return pl.from_dicts(rows, schema=empty.schema)


def test_project_create_open_and_readonly(tmp_path: Path) -> None:
    proj_dir = tmp_path / "demo.momia3"
    assert not Project.is_project(proj_dir)

    proj = Project.create(
        proj_dir,
        name="bcg_screen",
        pixel_microns=0.065,
        channels=["Phase", "FITC"],
        channel_roles={"Phase": "brightfield", "FITC": "fluorescence"},
    )
    assert Project.is_project(proj_dir)
    assert proj.name == "bcg_screen"
    assert proj.channels == ("Phase", "FITC")
    assert proj.channel_roles == {"Phase": "brightfield", "FITC": "fluorescence"}
    assert proj.fovs.height == 0

    with pytest.raises(FileExistsError):
        Project.create(proj_dir)

    ro = Project.open(proj_dir, read_only=True)
    assert ro.name == "bcg_screen"
    with pytest.raises(ProjectError):
        ro.register_raw_root("RAW_ROOT", tmp_path)


def test_relocatable_raw_roots_and_verify(tmp_path: Path) -> None:
    raw_dir = tmp_path / "nas_a" / "Batch01"
    img = np.full((2, 64, 64), 100, dtype=np.uint16)
    f0 = _write_multichannel_tif(raw_dir / "Well-A01_001.tif", img)
    f1 = _write_multichannel_tif(raw_dir / "Well-A02_001.tif", img)

    proj = Project.create(
        tmp_path / "screen.momia3",
        pixel_microns=0.065,
        raw_roots={"RAW_ROOT": tmp_path / "nas_a"},
    )
    fovs = proj.register_fovs(
        [f0, f1],
        batch_id="B01",
        metadata_fn=lambda p, _sm: {"well": p.stem.split("Well-")[1].split("_")[0]},
    )
    assert fovs.height == 2
    assert all(u.startswith("${RAW_ROOT}/") for u in fovs["source_uri"].to_list())
    assert fovs["well"].to_list() == ["A01", "A02"]

    # Idempotent re-registration skips duplicates
    fovs_again = proj.register_fovs([f0, f1], batch_id="B01")
    assert fovs_again.height == 2

    check = proj.verify_raw_sources()
    assert check["total"] == 2
    assert check["ok"] == 2
    assert check["missing"] == []
    assert check["size_mismatch"] == []

    # Simulate relocating raw folder to another mount point without touching manifest.json
    moved_root = tmp_path / "nas_b"
    shutil.move(str(tmp_path / "nas_a"), str(moved_root))
    assert proj.verify_raw_sources()["ok"] == 0

    reopened = Project.open(
        tmp_path / "screen.momia3",
        raw_roots={"RAW_ROOT": moved_root},
        read_only=True,
    )
    assert reopened.verify_raw_sources()["ok"] == 2
    frame = reopened.get_raw_frame(0, 0)
    assert frame.shape == (64, 64)
    assert int(frame[0, 0]) == 100


def test_attach_metadata_from_df_and_csv(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    img = np.zeros((2, 32, 32), dtype=np.uint16)
    _write_multichannel_tif(raw_dir / "A01.tif", img)
    _write_multichannel_tif(raw_dir / "B02.tif", img)

    proj = Project.create(tmp_path / "meta.momia3")
    proj.register_fovs(
        raw_dir,
        batch_id="B1",
        metadata_fn=lambda p, _sm: {"well": p.stem},
    )

    meta_csv = tmp_path / "layout.csv"
    pl.DataFrame(
        {"well": ["A01", "B02"], "compound": ["DMSO", "RIF"], "fold_mic": [0.0, 4.0]}
    ).write_csv(meta_csv)

    updated = proj.attach_metadata(meta_csv, on="well")
    assert updated.sort("fov_id")["compound"].to_list() == ["DMSO", "RIF"]
    assert updated.sort("fov_id")["fold_mic"].to_list() == [0.0, 4.0]


def test_calibrations_and_on_the_fly_replay(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    # Channel 0 = 200 everywhere; Channel 1 = 100 + 0.5 * Channel 0 = 200 (simulated bleed-through)
    c0 = np.full((48, 48), 200, dtype=np.uint16)
    c1 = np.full((48, 48), 200, dtype=np.uint16)
    _write_multichannel_tif(raw_dir / "fov0.tif", np.stack([c0, c1], axis=0))

    proj = Project.create(tmp_path / "cal.momia3", pixel_microns=0.065)
    proj.register_fovs(raw_dir, batch_id="B01")
    ch0, ch1 = proj.channels[:2]

    # 1. BaSiC flatfield=2.0, darkfield=20.0 -> (200 - 20) / 2.0 = 90.0
    flat = np.full((2, 48, 48), 2.0, dtype=np.float32)
    dark = np.full((2, 48, 48), 20.0, dtype=np.float32)
    proj.save_basic_calibration(
        "B01",
        flatfield=flat,
        darkfield=dark,
        channels=[ch0, ch1],
        used_fov_ids=[0],
        seed=42,
    )
    cal_basic = proj.get_calibrated_frame(0, ch0, apply_basic=True, apply_drift=False)
    np.testing.assert_allclose(cal_basic, 90.0, atol=1e-4)

    # 2. PICASSO unmixing matrix subtracting 0.5 * ch0 from ch1 -> 90 - 0.5*90 = 45.0
    # Note: einsum("cyx,ck->kyx", arr, P): output k = sum_c arr[c] * P[c, k]
    p_mat = np.array([[1.0, -0.5], [0.0, 1.0]], dtype=np.float32)
    proj.save_picasso_calibration(
        "B01", matrix=p_mat, channels=[ch0, ch1], used_fov_ids=[0], seed=7
    )
    unmixed_c1 = proj.get_calibrated_frame(
        0, ch1, apply_basic=True, apply_drift=False, apply_picasso=True
    )
    np.testing.assert_allclose(unmixed_c1, 45.0, atol=1e-4)

    # 3. Subpixel drift table roundtrip
    drift_df = pl.DataFrame(
        {"fov_id": [0], "frame": [0], "channel": [ch0], "dy": [1.0], "dx": [-2.0]}
    )
    proj.save_drift_calibration("channel_drift", drift_df)
    assert proj.list_calibrations() == {
        "basic": ["B01"],
        "picasso": ["B01"],
        "alignment": ["channel_drift"],
    }
    loaded_drift = proj.load_drift_calibration("channel_drift")
    assert loaded_drift.height == 1


def test_compressed_adaptive_labels_and_promotion(tmp_path: Path) -> None:
    proj = Project.create(tmp_path / "labels.momia3", pixel_microns=0.065)

    lab2d = np.zeros((128, 128), dtype=np.uint32)
    lab2d[10:30, 10:30] = 1
    lab2d[50:80, 50:80] = 42
    arr = proj.write_labels(0, lab2d, adaptive_dtype=True)
    assert arr.dtype == np.uint16
    assert any("Zstd" in repr(c) for c in arr.compressors)
    assert proj.has_labels(0)
    assert proj.labeled_fov_ids == (0,)
    np.testing.assert_array_equal(proj.get_labels(0, t=0), lab2d)

    # Writing a later frame with label > 65535 promotes uint16 -> uint32 losslessly
    big_frame = np.zeros((128, 128), dtype=np.uint32)
    big_frame[20:40, 20:40] = 70000
    proj.set_labels_frame(0, 1, big_frame, adaptive_dtype=True)
    assert proj.store.labels(0).dtype == np.uint32
    np.testing.assert_array_equal(proj.get_labels(0, t=0), lab2d)
    np.testing.assert_array_equal(proj.get_labels(0, t=1), big_frame)


def test_partitioned_tables_lazy_join_and_pipelines(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    img = np.zeros((1, 32, 32), dtype=np.uint16)
    _write_multichannel_tif(raw_dir / "A01.tif", img)
    _write_multichannel_tif(raw_dir / "B01.tif", img)

    proj = Project.create(tmp_path / "tables.momia3")
    proj.register_fovs(
        raw_dir,
        batch_id="B1",
        metadata_fn=lambda p, _sm: {"well": p.stem},
    )
    proj.attach_metadata(
        pl.DataFrame({"well": ["A01", "B01"], "drug": ["DMSO", "INH"]}),
        on="well",
    )

    # Write independent FOV shards (lock-free parallel pattern)
    proj.write_cells(_make_cells_df(0, 0, n_cells=3), partition_key="fov_000000")
    proj.write_cells(_make_cells_df(1, 0, n_cells=2), partition_key="fov_000001")
    assert proj.list_table_shards("cells") == ["fov_000000", "fov_000001"]

    # Column-pruned lazy scan joined with FOV metadata
    joined = proj.read_cells(
        columns=["fov_id", "label", "length_um", "drug"],
        fov_ids=[1],
        with_fov_meta=True,
    )
    assert joined.height == 2
    assert set(joined["drug"].to_list()) == {"INH"}

    # Custom downstream summary table
    proj.write_custom_table(
        "well_summary", pl.DataFrame({"well": ["A01", "B01"], "mean_len": [3.0, 2.75]})
    )
    assert proj.scan_custom_table("well_summary").collect().height == 2

    # Pipeline persistence + summary
    proj.save_pipeline("main", {"name": "main", "steps": []})
    assert proj.list_pipelines() == ["main"]
    assert proj.load_pipeline("main")["name"] == "main"

    info = proj.summary()
    assert info["n_fovs"] == 2
    assert info["table_shards"]["cells"] == 2
    assert info["pipelines"] == ["main"]
