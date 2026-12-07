"""Tests for the vendored BaSiCpy_torch illumination correction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from momia3.ops import basic_correction as bc
from momia3.pipeline import engine as pipeline_engine
from momia3.pipeline.registry import REGISTRY
from momia3.project import Project


def _shaded_stack(n=4, size=64):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size]
    flat = 0.7 + 0.3 * (xx / (size - 1)) + 0.15 * (yy / (size - 1))
    dark = 10.0
    return np.stack(
        [flat * (100.0 + 50.0 * rng.random((size, size))) + dark for _ in range(n)]
    ).astype(np.float32)


def test_params_and_torch_free_error():
    params = bc.BasicPyParams(device="cpu", max_iterations=2)
    assert params.device == "cpu"
    with pytest.raises(ImportError, match="requires torch"):
        bc.basicpy_fit(_shaded_stack(), params)


def test_fit_apply_reduces_flatfield_gradient():
    pytest.importorskip("torch")
    pytest.importorskip("momia3.vendor.basicpy_torch")
    stack = _shaded_stack()
    params = bc.BasicPyParams(
        device="cpu",
        get_darkfield=True,
        smoothness_flatfield=1.0,
        max_iterations=50,
    )
    model = bc.basicpy_fit(stack, params)
    corrected = bc.basicpy_transform(stack, model)
    assert corrected.shape == stack.shape
    assert corrected.dtype == np.float32
    assert np.isfinite(corrected).all()
    assert corrected.std() < stack.std()


def _make_multichannel_project(
    tmp_path: Path,
    *,
    batch_id: str | None = "B01",
    n_fovs: int = 3,
    n_channels: int = 2,
) -> Project:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    size = 48
    yy, xx = np.mgrid[0:size, 0:size]
    flats = [
        (0.75 + 0.5 * (xx / (size - 1))).astype(np.float32),
        (0.80 + 0.4 * (yy / (size - 1))).astype(np.float32),
        (0.90 + 0.2 * (xx / (size - 1))).astype(np.float32),
    ]

    for idx in range(n_fovs):
        chans = [
            np.clip((1000.0 / (c + 1)) * flats[c % 3] + 20.0 * idx, 0, 65535).astype(np.uint16)
            for c in range(n_channels)
        ]
        tifffile.imwrite(
            raw_dir / f"fov_{idx}.tif",
            np.stack(chans, axis=0),
            photometric="minisblack",
            metadata={"axes": "CYX"},
        )

    proj = Project.create(tmp_path / "cal_basic.momia3", pixel_microns=0.065)
    proj.register_fovs(raw_dir, batch_id=batch_id)
    return proj


def test_calibrate_basic_pipeline_batch_fit_replay_and_channel_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_multichannel_project(tmp_path, batch_id=None, n_fovs=4, n_channels=3)
    ch0, ch1, ch2 = proj.channels[:3]

    # Stub basicpy_fit to verify calibrate.basic sampling, (C, H, W) tensor shape,
    # auto-1.0 fill for uncalibrated channels, and vectorized replay without torch.
    seen_stacks: list[tuple[int, int, int]] = []

    def _fake_fit(stack: np.ndarray, params: bc.BasicPyParams) -> SimpleNamespace:
        seen_stacks.append(tuple(int(d) for d in stack.shape))
        h, w = stack.shape[1:]
        flat = np.full((h, w), 2.0, dtype=np.float32)
        dark = np.full((h, w), 20.0, dtype=np.float32) if params.get_darkfield else None
        return SimpleNamespace(flatfield=flat, darkfield=dark)

    monkeypatch.setattr(bc, "basicpy_fit", _fake_fit)

    # Fit only [1, ch2] (indices 1 & 2); channel 0 must automatically be 1.0 in flatfield (0.0 in darkfield)!
    pipe = {
        "name": "basic_then_seg",
        "project": str(proj.root),
        "steps": [
            {
                "id": "cal",
                "op": "calibrate.basic",
                "params": {
                    "channels": [1, ch2],
                    "get_darkfield": True,
                    "max_fovs": 3,
                    "sample_fraction": 0.5,  # 4 * 0.5 -> 2 sampled FOVs
                    "sample_strategy": "uniform",
                    "seed": 7,
                },
            },
            {
                "id": "seg",
                "op": "project.segment_threshold",
                "params": {"method": "isodata", "min_size": 10},
                "inputs": {"experiment": "cal.experiment"},
            },
        ],
    }
    assert "calibrate.basic" in REGISTRY
    assert pipeline_engine.validate(pipe) == []
    res = pipeline_engine.run(pipe, use_cache=False)
    assert res.stats["computed"] == 2
    assert seen_stacks == [(2, 48, 48), (2, 48, 48)]
    cal_summary = res.outputs["cal"]["summary"]
    assert cal_summary["batches"]["default"]["tensor_shape"] == [3, 48, 48]
    assert cal_summary["batches"]["default"]["identity_channels"] == [ch0]

    reloaded = Project.open(proj.root, read_only=True)
    assert reloaded.list_calibrations()["basic"] == ["default"]
    cal_bundle = reloaded.load_basic_calibration("default")
    assert cal_bundle["flatfield"].shape == (3, 48, 48)
    assert cal_bundle["darkfield"].shape == (3, 48, 48)
    np.testing.assert_allclose(cal_bundle["flatfield"][0], 1.0)
    np.testing.assert_allclose(cal_bundle["darkfield"][0], 0.0)
    np.testing.assert_allclose(cal_bundle["flatfield"][1], 2.0)
    np.testing.assert_allclose(cal_bundle["darkfield"][1], 20.0)
    np.testing.assert_allclose(cal_bundle["flatfield"][2], 2.0)

    # Full-FOV vectorized (C, H, W) calibration matches raw on ch0 and corrected on ch1/ch2
    raw_fov = np.stack([reloaded.get_raw_frame(0, c).astype(np.float32) for c in (ch0, ch1, ch2)], axis=0)
    cal_fov = reloaded.get_calibrated_fov(0, apply_basic=True, apply_drift=False)
    assert cal_fov.shape == (3, 48, 48)
    np.testing.assert_allclose(cal_fov[0], raw_fov[0], atol=1e-5)
    np.testing.assert_allclose(cal_fov[1], (raw_fov[1] - 20.0) / 2.0, atol=1e-4)
    np.testing.assert_allclose(cal_fov[2], (raw_fov[2] - 20.0) / 2.0, atol=1e-4)

    # Pure helper batch apply roundtrip matches get_calibrated_fov
    applied = bc.basicpy_apply_multichannel(raw_fov, cal_bundle["flatfield"], cal_bundle["darkfield"])
    np.testing.assert_allclose(applied, cal_fov, atol=1e-5)

    # overwrite=False skips already fitted batch
    spec = REGISTRY["calibrate.basic"]
    ctx = pipeline_engine.StepContext(
        step_id="cal2",
        workspace=proj.root,
        outputs={},
        project_path=proj.root,
    )
    skip_out = spec.runner(
        {},
        spec.params_model.model_validate({"overwrite": False, "channels": [ch1]}),
        ctx,
    )
    assert skip_out["summary"]["n_fitted"] == 0
    assert skip_out["summary"]["n_skipped"] == 1


def test_calibrate_basic_timelapse_single_fov_and_missing_torch_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "tl_raw"
    raw_dir.mkdir()
    stack = np.full((4, 32, 32), 150, dtype=np.uint16)
    tifffile.imwrite(
        raw_dir / "tl.tif", stack, photometric="minisblack", metadata={"axes": "TYX"}
    )
    proj = Project.create(tmp_path / "tl.momia3", pixel_microns=0.065)
    proj.register_fovs(raw_dir, batch_id="TL01")

    spec = REGISTRY["calibrate.basic"]
    ctx = pipeline_engine.StepContext(
        step_id="cal_tl",
        workspace=proj.root,
        outputs={},
        project_path=proj.root,
    )

    # Without torch, surfaces clean ImportError
    with pytest.raises(ImportError, match="requires torch"):
        spec.runner({}, spec.params_model.model_validate({}), ctx)

    # With mocked basicpy_fit, 1-FOV timelapse samples all 4 time frames
    captured: list[tuple[int, int, int]] = []

    def _fake_fit(arr: np.ndarray, params: bc.BasicPyParams) -> SimpleNamespace:
        del params
        captured.append(tuple(int(d) for d in arr.shape))
        return SimpleNamespace(flatfield=np.ones(arr.shape[1:], dtype=np.float32), darkfield=None)

    monkeypatch.setattr(bc, "basicpy_fit", _fake_fit)
    out = spec.runner({}, spec.params_model.model_validate({}), ctx)
    assert captured == [(4, 32, 32)]
    assert out["summary"]["n_fitted"] == 1
    assert "TL01" in out["summary"]["batches"]


def test_calibrate_basic_end_to_end_real_torch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("momia3.vendor.basicpy_torch")
    proj = _make_multichannel_project(tmp_path, batch_id="B01")
    pipe = {
        "name": "basic_real",
        "project": str(proj.root),
        "steps": [
            {
                "id": "cal",
                "op": "calibrate.basic",
                "params": {"device": "cpu", "max_iterations": 25, "working_size": 32},
            }
        ],
    }
    res = pipeline_engine.run(pipe, use_cache=False)
    assert res.stats["computed"] == 1
    cal = Project.open(proj.root, read_only=True).load_basic_calibration("B01")
    assert cal["flatfield"].shape == (2, 48, 48)
