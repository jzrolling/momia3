"""Unit tests and golden-sample regression tests for CellSift v5 integration."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from momia3.models.cellsift import network as cs_net
from momia3.models.cellsift import scorer as cs_scorer
from momia3.models.cellsift import weights as cs_weights
from momia3.ops.cellsift import CellSiftParams, cellsift_filter, cellsift_score
from momia3.pipeline import dag as dag_mod
from momia3.pipeline.dag import (
    BoundedDagCache,
    DagEdgeSpec,
    DagNodeSpec,
    DagWorkflow,
    build_dag_catalog,
    execute_dag,
    validate_dag,
)
from momia3.pipeline.registry import REGISTRY

_REAL_EXAMPLES_DIR = Path(
    r"E:\Research\zxy\projects\OmniMOMIA\momia2-gui-main\stage0_cellsift\releases\CellSift_Windows_20261020\examples\real"
)
_REAL_WEIGHTS_PATH = Path(
    r"E:\Research\zxy\projects\OmniMOMIA\momia2-gui-main\stage0_cellsift\weights\cellsift_v5_trained.pth"
)


# ---------------------------------------------------------------------------
# 1. Lazy import & torch-free degradation
# ---------------------------------------------------------------------------


def test_cellsift_imports_stay_strictly_torch_and_qt_free():
    import ast

    # 1. Static AST check: none of the CellSift modules import torch/torchvision/cv2 at module level.
    repo_src = Path(__file__).resolve().parents[1] / "src" / "momia3"
    cellsift_files = [
        repo_src / "models" / "cellsift" / "__init__.py",
        repo_src / "models" / "cellsift" / "weights.py",
        repo_src / "models" / "cellsift" / "network.py",
        repo_src / "models" / "cellsift" / "scorer.py",
        repo_src / "ops" / "cellsift.py",
        repo_src / "pipeline" / "cellsift_steps.py",
    ]
    forbidden = ("torch", "torchvision", "cv2", "qtpy", "PyQt5", "PyQt6", "PySide6", "napari")
    for path in cellsift_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"{path.name} has top-level import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{path.name} has top-level from-import {node.module}"

    # 2. Direct import of momia3.models.cellsift* pulls in zero torch/torchvision/cv2/Qt.
    code_models = (
        "import sys; "
        "import momia3.models.cellsift, momia3.models.cellsift.weights, "
        "momia3.models.cellsift.network, momia3.models.cellsift.scorer; "
        "bad = [m for m in sys.modules if m in ('torch', 'torchvision', 'cv2') "
        "or m.startswith(('torch.', 'torchvision.')) "
        "or any(k in m for k in ('qtpy', 'PyQt', 'PySide', 'napari'))]; "
        "assert not bad, f'eager heavy/Qt import in models.cellsift: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code_models], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # 3. Importing ops/pipeline/dag in a strictly torch-free environment succeeds cleanly
    #    and gracefully marks segment.cellsift_filter unavailable without Qt/cv2/torchvision.
    code_no_torch = (
        "import sys\n"
        "class _BlockHeavyFinder:\n"
        "    def __init__(self, inner):\n"
        "        self._inner = inner\n"
        "    def __getattr__(self, attr):\n"
        "        return getattr(self._inner, attr)\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name in ('torch', 'torchvision', 'cv2') or name.startswith(('torch.', 'torchvision.')):\n"
        "            return None\n"
        "        fn = getattr(self._inner, 'find_spec', None)\n"
        "        return fn(name, path, target) if fn is not None else None\n"
        "sys.meta_path[:] = [_BlockHeavyFinder(f) for f in sys.meta_path]\n"
        "import momia3.ops.cellsift, momia3.pipeline.cellsift_steps, momia3.pipeline.dag\n"
        "cat = momia3.pipeline.dag.build_dag_catalog()\n"
        "assert 'segment.cellsift_filter' in cat\n"
        "assert cat['segment.cellsift_filter'].available is False\n"
        "bad = [m for m in sys.modules if m in ('torch', 'torchvision', 'cv2') "
        "or m.startswith(('torch.', 'torchvision.')) "
        "or any(k in m for k in ('qtpy', 'PyQt', 'PySide', 'napari'))]\n"
        "assert not bad, f'unexpected import: {bad}'\n"
    )
    proc2 = subprocess.run([sys.executable, "-c", code_no_torch], capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, proc2.stderr


def test_dag_catalog_degrades_gracefully_without_torch(monkeypatch):
    monkeypatch.setattr(dag_mod, "_torch_available", lambda: False)
    catalog = build_dag_catalog()
    desc = catalog["segment.cellsift_filter"]
    assert desc.available is False
    assert "torch" in desc.unavailable_reason.lower()

    wf = DagWorkflow(
        name="cellsift_no_torch",
        nodes=[
            DagNodeSpec("src", "gui.channel_source", "Bright", {"channel": "Bright"}),
            DagNodeSpec("cs", "segment.cellsift_filter", "CellSift", {}),
        ],
        edges=[DagEdgeSpec("src", "image", "cs", "image")],
    )
    errors = validate_dag(wf, catalog)
    assert any("segment.cellsift_filter" in e and "torch" in e.lower() for e in errors)


# ---------------------------------------------------------------------------
# 2. Weight resolution & Pydantic params
# ---------------------------------------------------------------------------


def test_weight_resolution_priority(tmp_path, monkeypatch):
    monkeypatch.delenv(cs_weights.ENV_VAR, raising=False)
    home_models = tmp_path / "home_models"
    home_models.mkdir()
    monkeypatch.setattr(cs_weights, "default_cellsift_weights_dir", lambda: home_models)

    # Missing everywhere -> clear FileNotFoundError
    with pytest.raises(FileNotFoundError, match=cs_weights.ENV_VAR):
        cs_weights.resolve_cellsift_weights()
    assert cs_weights.inspect_cellsift_weights()["installed"] is False

    # Priority 3: ~/.momia3/models/cellsift_v5_trained.pth
    default_ckpt = home_models / cs_weights.DEFAULT_WEIGHTS_FILENAME
    default_ckpt.write_bytes(b"default")
    assert Path(cs_weights.resolve_cellsift_weights()) == default_ckpt.resolve()

    # Priority 2: MOMIA3_CELLSIFT_WEIGHTS (file and directory forms)
    env_dir = tmp_path / "env_models"
    env_dir.mkdir()
    env_ckpt = env_dir / cs_weights.DEFAULT_WEIGHTS_FILENAME
    env_ckpt.write_bytes(b"env")
    monkeypatch.setenv(cs_weights.ENV_VAR, str(env_dir))
    assert Path(cs_weights.resolve_cellsift_weights()) == env_ckpt.resolve()

    custom_env = tmp_path / "custom_env.pth"
    custom_env.write_bytes(b"custom_env")
    monkeypatch.setenv(cs_weights.ENV_VAR, str(custom_env))
    assert Path(cs_weights.resolve_cellsift_weights()) == custom_env.resolve()

    # Priority 1: explicit path overrides env var
    explicit = tmp_path / "explicit.pth"
    explicit.write_bytes(b"explicit")
    assert Path(cs_weights.resolve_cellsift_weights(explicit)) == explicit.resolve()

    # Explicit missing path raises immediately even when env/default exist
    with pytest.raises(FileNotFoundError):
        cs_weights.resolve_cellsift_weights(tmp_path / "missing.pth")


def test_cellsift_params_validation():
    p = CellSiftParams()
    assert p.patch_size == 224
    assert p.cover_edges is True
    assert p.enable_bouncer is False
    assert p.threshold_high == pytest.approx(0.30)
    assert p.threshold_low == pytest.approx(0.60)
    assert p.filter_mode == "keep_high_mid"
    assert p.cell_assign_mode == "centroid"

    with pytest.raises(ValueError, match="threshold_high"):
        CellSiftParams(threshold_high=0.7, threshold_low=0.4)


# ---------------------------------------------------------------------------
# 3. Registry, core tier quota, multi-output ports, and Copilot search
# ---------------------------------------------------------------------------


def test_registry_core_quota_and_copilot_synonyms():
    assert "segment.cellsift_filter" in REGISTRY
    catalog = build_dag_catalog()
    desc = catalog["segment.cellsift_filter"]
    assert desc.tier == "core"
    assert desc.heavy is True
    assert desc.wand_meta is not None and desc.wand_meta.requires_torch is True
    assert [(p.name, p.kind, p.required) for p in desc.inputs] == [
        ("image", "image", True),
        ("labels", "labels", False),
        ("nilered", "image", False),
        ("dapi", "image", False),
    ]
    assert [(p.name, p.kind) for p in desc.outputs] == [
        ("labels", "labels"),
        ("qc_table", "table"),
        ("score_map", "image"),
    ]

    core_ops = [d for d in catalog.values() if d.tier == "core"]
    assert 25 <= len(core_ops) <= 55

    # Bilingual Copilot search_ops discovery
    from momia3.agent.controller import HeadlessController
    from momia3.agent.tools import dispatch_tool

    ctrl = HeadlessController()
    for q in ("cellsift", "模糊", "失焦", "质控", "focus"):
        out = dispatch_tool(ctrl, "search_ops", {"query": q, "limit": 10})
        assert out.ok
        found_ops = [row["op"] for row in out.data["ops"]]
        assert "segment.cellsift_filter" in found_ops, f"query {q!r} missed cellsift_filter: {found_ops}"


# ---------------------------------------------------------------------------
# 4. Preprocessing, edge coverage, channel fallback, and label filtering (mock)
# ---------------------------------------------------------------------------


def test_preprocessing_and_bouncer_pure_numpy_scipy():
    # Constant image normalizes to zeros without NaN
    zeros = cs_net.robust_normalize(np.full((32, 32), 500, dtype=np.uint16))
    assert zeros.dtype == np.uint8 and np.all(zeros == 0)

    # Edge channel shape and dtype
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[20:40, 20:40, 1] = 200
    rgba = cs_net.add_edge_channel(rgb)
    assert rgba.shape == (64, 64, 4) and rgba.dtype == np.uint8
    assert rgba[..., 3].max() > 0

    bouncer = cs_net.Bouncer()
    # Dark empty patch rejected by Layer 0 raw intensity gate
    passed_dark, edge_dark = bouncer.evaluate(
        np.full((224, 224), 100, dtype=np.uint16),
        np.full((224, 224), 500, dtype=np.uint16),
        patch_size=224,
    )
    assert passed_dark is False and edge_dark == 0.0

    # Structured patch with bright DAPI cell cluster & brightfield edges passes Gate 1
    dapi = np.full((224, 224), 200, dtype=np.uint16)
    bright = np.full((224, 224), 1000, dtype=np.uint16)
    dapi[50:150, 50:150] = 4000
    bright[50:150, 50:150] = 3000
    passed_ok, edge_ok = bouncer.evaluate(dapi, bright, patch_size=224)
    assert passed_ok is True and edge_ok > 0.0


def test_cover_edges_small_roi_and_missing_channel_degradation():
    seen_shapes: list[tuple[int, ...]] = []

    def mock_infer(batch_rgba: np.ndarray) -> np.ndarray:
        seen_shapes.append(batch_rgba.shape)
        # Return deterministic scores [0.1, 0.2, ...]
        return np.linspace(0.1, 0.8, batch_rgba.shape[0], dtype=np.float32)

    # 1) Non-multiple image (300x310) with cover_edges=True vs False
    img = np.random.default_rng(7).integers(100, 4000, size=(300, 310), dtype=np.uint16)
    res_cover = cellsift_score(
        img,
        params=CellSiftParams(patch_size=224, cover_edges=True, enable_bouncer=True, batch_size=2),
        _infer_fn=mock_infer,
    )
    assert res_cover.patches.height == 4
    assert np.isfinite(res_cover.score_map).all()
    assert res_cover.summary["missing_channels"] == ["nilered", "dapi"]
    # Bouncer gracefully skipped because DAPI is absent
    assert res_cover.summary["gate1_enabled"] is False
    assert set(res_cover.patches["gate1_status"].to_list()) == {"Skip"}

    res_nocover = cellsift_score(
        img,
        params=CellSiftParams(patch_size=224, cover_edges=False),
        _infer_fn=mock_infer,
    )
    assert res_nocover.patches.height == 1
    assert np.isnan(res_nocover.score_map[250, 250])

    # 2) Small ROI (< 224) pads cleanly without crashing (GUI live ROI preview)
    small_roi = img[:120, :140]
    res_small = cellsift_score(
        small_roi,
        params=CellSiftParams(patch_size=224, cover_edges=True),
        _infer_fn=mock_infer,
    )
    assert res_small.summary["padded_roi"] is True
    assert res_small.score_map.shape == (120, 140)
    assert res_small.patches.height == 1


def test_label_filtering_modes_and_assign_modes():
    # 224 x 448 image -> 2 patches: left patch score=0.10 (HIGH), right patch score=0.85 (LOW)
    # Third cell straddles mid-quality region via a 3-patch 224 x 672 layout
    img = np.zeros((224, 672), dtype=np.uint16)
    labels = np.zeros((224, 672), dtype=np.uint32)
    labels[80:140, 80:140] = 1     # Patch 0 -> score 0.10 (HIGH)
    labels[80:140, 300:360] = 2    # Patch 1 -> score 0.45 (MID)
    labels[80:140, 520:580] = 3    # Patch 2 -> score 0.85 (LOW)

    def fixed_scores(batch_rgba: np.ndarray) -> np.ndarray:
        assert batch_rgba.shape[0] == 3
        return np.array([0.10, 0.45, 0.85], dtype=np.float32)

    # keep_high_mid drops cell 3, keeps 1 & 2
    r_hm = cellsift_filter(
        img,
        labels=labels,
        params=CellSiftParams(patch_size=224, filter_mode="keep_high_mid", cell_assign_mode="centroid"),
        _infer_fn=fixed_scores,
    )
    assert sorted(np.unique(r_hm.labels).tolist()) == [0, 1, 2]
    assert r_hm.summary["n_cells_raw"] == 3
    assert r_hm.summary["n_cells_kept"] == 2
    assert r_hm.summary["n_cells_dropped"] == 1
    assert r_hm.qc_table["cellsift_tier"].to_list() == ["HIGH", "MID", "LOW"]

    # keep_high keeps only cell 1 (overlap_mean)
    r_h = cellsift_filter(
        img,
        labels=labels,
        params=CellSiftParams(patch_size=224, filter_mode="keep_high", cell_assign_mode="overlap_mean"),
        _infer_fn=fixed_scores,
    )
    assert sorted(np.unique(r_h.labels).tolist()) == [0, 1]

    # score_only keeps all 3 labels unchanged while still reporting QC tiers
    r_so = cellsift_filter(
        img,
        labels=labels,
        params=CellSiftParams(patch_size=224, filter_mode="score_only"),
        _infer_fn=fixed_scores,
    )
    assert np.array_equal(r_so.labels, labels)
    assert r_so.summary["n_cells_kept"] == 3

    # Empty labels handled cleanly
    r_empty = cellsift_filter(
        img,
        labels=np.zeros_like(labels),
        params=CellSiftParams(patch_size=224),
        _infer_fn=fixed_scores,
    )
    assert r_empty.qc_table.height == 0
    assert r_empty.summary["n_cells_raw"] == 0


# ---------------------------------------------------------------------------
# 5. Multi-output DAG execution, port routing, caching, and memory cleanup
# ---------------------------------------------------------------------------


def test_dag_multi_output_routing_and_caching(monkeypatch):
    call_count = {"n": 0}

    def fake_cellsift_filter(image, *, labels=None, nilered=None, dapi=None, params=None):
        call_count["n"] += 1
        # Left half high quality (0.10), right half low quality (0.90)
        def _infer(batch):
            return np.array([0.10 if i == 0 else 0.90 for i in range(batch.shape[0])], dtype=np.float32)

        return cellsift_filter(
            image,
            labels=labels,
            nilered=nilered,
            dapi=dapi,
            params=params,
            _infer_fn=_infer,
        )

    from momia3.ops import cellsift as cs_ops_mod

    monkeypatch.setattr(cs_ops_mod, "cellsift_filter", fake_cellsift_filter)

    # 224 x 448 synthetic Brightfield with two dark rods (left & right)
    bright = np.full((224, 448), 200.0, dtype=np.float32)
    bright[90:130, 80:140] = 40.0    # Left cell (kept)
    bright[90:130, 310:370] = 40.0   # Right cell (filtered out by CellSift)
    nilered = np.full((224, 448), 50.0, dtype=np.float32)
    dapi = np.full((224, 448), 50.0, dtype=np.float32)

    wf = DagWorkflow(
        name="cellsift_multi_output_dag",
        nodes=[
            DagNodeSpec("src_b", "gui.channel_source", "Bright", {"channel": "Bright"}),
            DagNodeSpec("src_r", "gui.channel_source", "AF594", {"channel": "AF594"}),
            DagNodeSpec("src_d", "gui.channel_source", "DAPI", {"channel": "DAPI"}),
            DagNodeSpec(
                "thresh",
                "segment.threshold_segment",
                "Threshold",
                {"method": "otsu", "dark_foreground": True, "min_size": 50},
            ),
            DagNodeSpec("lbl", "segment.mask_to_labels", "Labels", {}),
            DagNodeSpec(
                "cs",
                "segment.cellsift_filter",
                "CellSift",
                {"patch_size": 224, "filter_mode": "keep_high_mid"},
            ),
            # Wire primary port: cs.labels -> multi_measure.labels
            DagNodeSpec("meas", "gui.multi_measure", "Measure", {"pixel_microns": 0.065}),
            # Wire tertiary port: cs.score_map -> preprocess.normalize.image
            DagNodeSpec("norm_map", "preprocess.normalize", "NormScoreMap", {}),
            # Wire secondary port: cs.qc_table -> analytics.remove_outliers_batch.cells
            DagNodeSpec(
                "qc_clean",
                "analytics.remove_outliers_batch",
                "QCTableBranch",
                {"features": ["cellsift_score"]},
            ),
        ],
        edges=[
            DagEdgeSpec("src_b", "image", "thresh", "image"),
            DagEdgeSpec("thresh", "mask", "lbl", "mask"),
            DagEdgeSpec("src_b", "image", "cs", "image"),
            DagEdgeSpec("lbl", "labels", "cs", "labels"),
            DagEdgeSpec("src_r", "image", "cs", "nilered"),
            DagEdgeSpec("src_d", "image", "cs", "dapi"),
            DagEdgeSpec("cs", "labels", "meas", "labels"),
            DagEdgeSpec("src_b", "image", "meas", "ch_1"),
            DagEdgeSpec("cs", "score_map", "norm_map", "image"),
            DagEdgeSpec("cs", "qc_table", "qc_clean", "cells"),
        ],
        active_node="cs",
    )

    cat = build_dag_catalog()
    assert validate_dag(wf, cat) == []

    cache = BoundedDagCache()
    sources = {"Bright": bright, "AF594": nilered, "DAPI": dapi}
    bounds = (0, 224, 0, 448)

    res1 = execute_dag(
        wf,
        sources,
        bounds,
        catalog=cat,
        cache=cache,
        render_thumbnails=False,
        tolerate_incomplete=False,
        keep_all_outputs=True,
    )
    assert call_count["n"] == 1
    # CellSift node produced all 3 outputs and summary metrics
    cs_out = res1.node_outputs["cs"]
    assert cs_out.kind == "labels"
    assert set(cs_out.port_outputs.keys()) == {"labels", "qc_table", "score_map"}
    assert cs_out.cells_table is not None and cs_out.cells_table.height == 2
    assert len(cs_out.metrics) >= 1

    # Downstream labels branch kept ONLY the 1 left cell
    meas_df = res1.node_outputs["meas"].cells_table
    assert meas_df is not None and meas_df.height == 1

    # Downstream score_map branch received the 2D heatmap (values spanning 0.1 and 0.9)
    norm_arr = res1.node_outputs["norm_map"].data
    assert isinstance(norm_arr, np.ndarray) and norm_arr.shape == (224, 448)
    assert float(norm_arr[:, 50].mean()) < float(norm_arr[:, 350].mean())

    # Downstream qc_table branch received the 2-row QC table directly from cs.qc_table
    qc_branch_df = res1.node_outputs["qc_clean"].cells_table
    assert qc_branch_df is not None and qc_branch_df.height == 2
    assert "cellsift_score" in qc_branch_df.columns

    # Second run hits multi-port cache -> zero extra inference calls, all 3 branches still valid
    res2 = execute_dag(
        wf,
        sources,
        bounds,
        catalog=cat,
        cache=cache,
        render_thumbnails=False,
        tolerate_incomplete=False,
        keep_all_outputs=True,
    )
    assert call_count["n"] == 1
    assert res2.node_outputs["cs"].cached is True
    assert res2.node_outputs["meas"].cells_table.height == 1
    assert res2.node_outputs["qc_clean"].cells_table.height == 2


# ---------------------------------------------------------------------------
# 6. Golden real-sample numerical regression (skipped if assets unavailable)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_REAL_EXAMPLES_DIR.is_dir() and _REAL_WEIGHTS_PATH.is_file()),
    reason="Golden real CellSift examples or v5 weights not present on disk",
)
def test_golden_real_samples_numerical_regression():
    import tifffile

    cs_scorer.clear_model_cache()
    ref: dict[tuple[str, int, int], tuple[str, float, str]] = {}
    with (_REAL_EXAMPLES_DIR / "v5_screening_report.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ref[(row["group_id"], int(row["x"]), int(row["y"]))] = (
                row["gate1_status"],
                float(row["gate2_score"]),
                row["final_decision"],
            )

    params = CellSiftParams(
        weights_path=str(_REAL_WEIGHTS_PATH),
        patch_size=224,
        cover_edges=False,
        enable_bouncer=True,
        threshold_high=0.30,
        threshold_low=0.60,
        filter_mode="keep_high_mid",
        batch_size=128,
    )

    g1_mismatches = 0
    abs_errors: list[float] = []
    img_dir = _REAL_EXAMPLES_DIR / "images"
    for gid in (
        "20240118_HT_differetial_plate7_row1-4_S0162(P7-B3)",
        "20240118_HT_differetial_plate7_row1-4_S0304(P5-D7)",
    ):
        bright = tifffile.imread(str(img_dir / f"{gid}_C00(Bright)_M0000_ORG.tif"))
        nilered = tifffile.imread(str(img_dir / f"{gid}_C01(AF594)_M0000_ORG.tif"))
        dapi = tifffile.imread(str(img_dir / f"{gid}_C02(DAPI)_M0000_ORG.tif"))

        res = cellsift_score(bright, nilered=nilered, dapi=dapi, params=params)
        assert res.patches.height == 108

        for rec in res.patches.iter_rows(named=True):
            ref_g1, ref_sc, _ref_dec = ref[(gid, int(rec["x"]), int(rec["y"]))]
            if rec["gate1_status"] != ref_g1:
                g1_mismatches += 1
            if ref_g1 == "Pass":
                abs_errors.append(abs(float(rec["cellsift_score"]) - ref_sc))

    # Gate 1 (Bouncer) must match historical baseline on all 216 patches
    assert g1_mismatches == 0
    assert len(abs_errors) == 207
    # CPU FP32 vs historical CUDA FP16 baseline agrees tightly
    assert max(abs_errors) < 0.01
    assert float(np.mean(abs_errors)) < 0.001
    # Process-level model cache holds exactly 1 cached model after 2 FOVs
    assert len(cs_scorer._MODEL_CACHE) == 1
    # When CUDA is active, GPU-vectorized preprocessing must have been selected
    import torch

    if torch.cuda.is_available():
        assert res.summary["preprocess_backend"] == "gpu_torch"
        assert max(abs_errors) < 0.002


def test_torch_vectorized_preprocess_matches_cpu_numpy_exact():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(123)
    h, w = 300, 500
    bright = rng.integers(0, 65535, size=(h, w), dtype=np.uint16)
    nilered = rng.integers(0, 20000, size=(h, w), dtype=np.uint16)
    dapi = rng.integers(0, 15000, size=(h, w), dtype=np.uint16)
    # Include a sharp high-contrast stripe where |Laplacian| > 255 to verify uint8 wrap parity
    bright[50:80, 50:80] = 65535
    bright[50:80, 80:110] = 0

    grid = cs_scorer.build_patch_grid(h, w, 224, cover_edges=True)
    coords = [(x, y) for (_r, _c, x, y) in grid]

    cpu_rgba = []
    for x, y in coords:
        r = cs_net.robust_normalize(nilered[y : y + 224, x : x + 224], 0.05, 99.5)
        g = cs_net.robust_normalize(bright[y : y + 224, x : x + 224], 0.05, 99.5)
        b = cs_net.robust_normalize(dapi[y : y + 224, x : x + 224], 0.05, 99.5)
        cpu_rgba.append(cs_net.add_edge_channel(np.stack([r, g, b], axis=2)))
    x_cpu = cs_net.normalize_4channel_tensor(
        torch.from_numpy(np.stack(cpu_rgba, axis=0)).permute(0, 3, 1, 2).float().div_(255.0)
    )

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        x_vec = cs_net.preprocess_patches_torch(
            bright, nilered, dapi, coords, patch_size=224, device=dev
        ).cpu()
        assert x_vec.shape == x_cpu.shape
        assert float((x_vec - x_cpu).abs().max().item()) < 1e-5

        # Also test missing-channel (Bright-only) parity
        x_vec_1ch = cs_net.preprocess_patches_torch(
            bright, None, None, coords, patch_size=224, device=dev
        ).cpu()
        zeros = np.zeros((224, 224), dtype=np.uint8)
        cpu_1ch = [
            cs_net.add_edge_channel(
                np.stack(
                    [zeros, cs_net.robust_normalize(bright[y : y + 224, x : x + 224], 0.05, 99.5), zeros],
                    axis=2,
                )
            )
            for x, y in coords
        ]
        x_cpu_1ch = cs_net.normalize_4channel_tensor(
            torch.from_numpy(np.stack(cpu_1ch, axis=0)).permute(0, 3, 1, 2).float().div_(255.0)
        )
        assert float((x_vec_1ch - x_cpu_1ch).abs().max().item()) < 1e-5
