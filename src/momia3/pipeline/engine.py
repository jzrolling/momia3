"""JSON DAG execution engine (ARCHITECTURE.md §3.1/§3.2).

Pipeline file format
--------------------
A pipeline is a JSON object::

    {
      "name": "my_pipeline",                  // optional
      "workspace": "path/to/workspace",       // optional; relative paths resolve
                                              // against the pipeline file's directory
      "steps": [
        {
          "id": "import",                     // unique step id (no dots)
          "op": "io.import_synth",            // registered operation name
          "params": {"n_frames": 12, ...},    // validated against the op's pydantic model
          "inputs": {"experiment": "upstream.experiment"},   // optional
          "outputs": {"experiment": "experiment.zarr"}       // optional; workspace-relative
        }
      ]
    }

``inputs`` maps an op argument name to a ``"<step_id>.<output>"`` reference;
``outputs`` maps an op output name to a workspace-relative artifact path
(defaults to ``<step_id>/<output><ext>`` when omitted).

Execution
---------
- Steps run in topological order (:func:`validate` rejects cycles,
  unknown ops, invalid params and unresolvable references beforehand).
- Every step's outputs are materialized into the workspace: zarr stores
  (written by the runner itself), parquet tables (schema-validated for the
  three canonical kinds), JSON scalars, ``.npy`` arrays.
- Content-addressed caching (§2.5): the step cache key is
  ``sha256(op + version + params + upstream step keys)``; a second
  identical run is fully cache-hit (artifacts are restored without
  recomputation). Cache entries live in ``<workspace>/.momia3_cache/`` with
  a provenance record per step; a human-readable provenance copy is written
  to ``<workspace>/provenance/<step_id>.json``.
- Parallelism (§3.2): ops with shard ``"frame"``/``"fov"`` map their work
  items over :class:`concurrent.futures.ProcessPoolExecutor` when
  ``n_workers > 1`` (serial fallback otherwise). The sharding itself is
  implemented by the runners in :mod:`momia3.pipeline.steps` through
  :meth:`momia3.pipeline.registry.StepContext.map_shards`.

Store-mutation caveat
---------------------
``segment.threshold`` writes labels *into* its input store. Its cache entry
verifies that ``fov_*/labels`` members still exist on restore; if an
intermediate store was deleted, the step (and its upstream) is recomputed.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait as futures_wait,
)
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ValidationError

from momia3.pipeline.registry import REGISTRY, OpSpec, StepContext
from momia3.storage.cache import CacheStore, cache_key, make_provenance
from momia3.storage.tables import write_table

logger = logging.getLogger(__name__)

__all__ = [
    "PipelineError",
    "RunResult",
    "StepRecord",
    "is_dag_pipeline",
    "load_pipeline",
    "parse_cellsift_channel_map",
    "run",
    "run_project_dag_batch",
    "validate",
]

_TABLE_KINDS = (
    "table",
    "table:cells",
    "table:edges",
    "table:tracks",
    "table:colonies",
    "table:colony_edges",
)
_DEFAULT_EXT = {
    "store": "",
    "json": ".json",
    "array": ".npy",
    "table": ".parquet",
    "table:cells": ".parquet",
    "table:edges": ".parquet",
    "table:tracks": ".parquet",
    "table:colonies": ".parquet",
    "table:colony_edges": ".parquet",
}


class PipelineError(Exception):
    """Raised when a pipeline fails validation or execution.

    Attributes
    ----------
    errors : list of str
        Human-readable error messages.
    """

    def __init__(self, errors: list[str] | str) -> None:
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class StepRecord:
    """Bookkeeping of one executed step."""

    step_id: str
    op: str
    status: str  # "computed" | "cached"
    cache_key: str
    duration_s: float
    outputs: dict[str, str]  # output name -> workspace-relative path


@dataclass
class RunResult:
    """Result of :func:`run`."""

    name: str
    workspace: Path
    steps: list[StepRecord]
    stats: dict[str, int]  # {"computed": n, "cached": n}
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    """In-memory output values per step id (store paths, tables, json, arrays)."""


# ---------------------------------------------------------------------------
# loading / graph helpers
# ---------------------------------------------------------------------------


def load_pipeline(path: str | Path) -> dict[str, Any]:
    """Load a pipeline JSON file.

    Raises
    ------
    PipelineError
        If the file does not parse as a JSON object.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot load pipeline {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PipelineError(f"pipeline {path} must be a JSON object")
    return data


def _split_ref(ref: Any) -> tuple[str, str]:
    """Split a ``"<step_id>.<output>"`` input reference."""
    if not isinstance(ref, str) or "." not in ref:
        raise PipelineError(
            f"input reference must be '<step_id>.<output>', got {ref!r}"
        )
    step_id, _, output = ref.rpartition(".")
    if not step_id or not output:
        raise PipelineError(f"malformed input reference {ref!r}")
    return step_id, output


def _dependencies(
    steps: list[Mapping[str, Any]],
) -> dict[str, set[str]]:
    """Dependency edges ``step_id -> {producer step ids}`` from input refs."""
    deps: dict[str, set[str]] = {}
    for step in steps:
        sid = str(step.get("id", ""))
        inputs = step.get("inputs", {})
        refs: set[str] = set()
        if isinstance(inputs, Mapping):
            for ref in inputs.values():
                try:
                    producer, _ = _split_ref(ref)
                except PipelineError:
                    continue  # reported by validate()
                if producer != sid:
                    refs.add(producer)
        deps[sid] = refs
    return deps


def _topo_order(deps: Mapping[str, set[str]]) -> tuple[list[str], set[str]]:
    """Kahn topological sort; returns ``(order, cyclic_node_ids)``."""
    remaining = {sid: set(ds) for sid, ds in deps.items()}
    order: list[str] = []
    ready = sorted(sid for sid, ds in remaining.items() if not ds)
    while ready:
        sid = ready.pop(0)
        if sid not in remaining:
            continue
        order.append(sid)
        del remaining[sid]
        for other, ds in remaining.items():
            if sid in ds:
                ds.discard(sid)
                if not ds:
                    ready.append(other)
        ready.sort()
    return order, set(remaining)


def _kinds_compatible(src: str, dst: str) -> bool:
    """Lenient artifact-type compatibility between an output and an input."""
    dst = dst.rstrip("?")
    if dst == "any" or src == dst:
        return True
    if dst == "table" and src.startswith("table"):
        return True
    if dst.startswith("table") and src == "table":
        return True
    return False


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def is_dag_pipeline(pipeline: Mapping[str, Any]) -> bool:
    """Return True if ``pipeline`` is a GUI/Agent-compiled ``DagWorkflow`` JSON."""
    steps = pipeline.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    if "layout" in pipeline or "ui_layout" in pipeline or "compiled_from" in pipeline:
        return True
    return any(
        isinstance(s, Mapping) and str(s.get("op", "")).startswith("gui.")
        for s in steps
    )


def _validate_dag_pipeline(
    pipeline: Mapping[str, Any], *, project: Path | None = None
) -> list[str]:
    from momia3.pipeline.dag import build_dag_catalog, load_workflow_json, validate_dag
    from momia3.pipeline.plugins import load_external_plugins, verify_external_plugins_lock

    load_external_plugins(project if (project is not None and project.is_dir()) else None)
    errors = list(verify_external_plugins_lock(pipeline))
    try:
        wf = load_workflow_json(pipeline)
    except Exception as exc:
        return errors + [f"invalid DagWorkflow JSON: {exc}"]
    cat = build_dag_catalog()
    errors.extend(validate_dag(wf, cat))
    return errors


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_parquet(df: pl.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".parquet", dir=str(path.parent))
    os.close(fd)
    try:
        df.write_parquet(tmp_name, compression="zstd")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def _current_rss_mb() -> float:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _cuda_vram_peaks_mb() -> tuple[float, float]:
    try:
        import sys

        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            alloc = float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            resv = float(torch_mod.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
            return alloc, resv
    except Exception:
        pass
    return 0.0, 0.0


def _is_canonical_cells_df(df: pl.DataFrame | None) -> bool:
    if df is None or df.height == 0:
        return False
    cols = set(df.columns)
    return "label" in cols and ("bbox" in cols or "area" in cols or "centroid" in cols)


def _extract_cellsift_outputs(
    res: Any,
    order: Sequence[str],
) -> tuple[dict[str, Any] | None, pl.DataFrame | None]:
    """Extract raw summary dict and per-cell QC table from the last ``segment.cellsift_filter`` node."""
    for nid in reversed(order):
        out = res.node_outputs.get(nid)
        if out is None or out.op != "segment.cellsift_filter":
            continue
        summary: dict[str, Any] | None = None
        for m in out.metrics or ():
            details = m.get("details") if isinstance(m, Mapping) else None
            if isinstance(details, Mapping):
                summary = dict(details)
        qc_tbl = out.cells_table if isinstance(out.cells_table, pl.DataFrame) else None
        return summary, qc_tbl
    return None, None


def _execute_dag_on_loaded_frames(
    *,
    proj: Any,
    fov_id: int,
    row: Mapping[str, Any],
    frames_by_t: list[dict[str, np.ndarray]],
    wf: Any,
    cat: Mapping[str, Any],
    order: Sequence[str],
    final_labels_nid: str | None,
) -> tuple[dict[int, np.ndarray], pl.DataFrame | None, dict[str, Any], dict[str, float]]:
    """Run ``execute_dag`` over preloaded frames with memory-bounded eviction."""
    from momia3.pipeline.dag import execute_dag

    batch_id = row.get("batch_id")
    px_um = float(row["pixel_microns"]) if row.get("pixel_microns") is not None else None

    labels_by_t: dict[int, np.ndarray] = {}
    cells_frames: list[pl.DataFrame] = []
    cs_summaries: list[dict[str, Any]] = []
    timings = {"cellsift_s": 0.0, "segment_s": 0.0, "measure_s": 0.0}

    for t, sources in enumerate(frames_by_t):
        if not sources:
            continue
        first_plane = next(iter(sources.values()))
        h, w = int(first_plane.shape[-2]), int(first_plane.shape[-1])
        bounds = (0, h, 0, w)

        res = execute_dag(
            wf,
            sources,
            bounds,
            catalog=cat,
            focused_node_id=final_labels_nid or wf.active_node,
            is_full_frame=True,
            render_thumbnails=False,
            tolerate_incomplete=False,
            keep_all_outputs=False,
            pixel_microns=px_um,
            project_path=proj.root,
            fov_id=int(fov_id),
            batch_id=batch_id,
        )

        for nid in order:
            out = res.node_outputs.get(nid)
            if out is None:
                continue
            dt_s = float(out.elapsed_ms) / 1000.0
            if out.op == "segment.cellsift_filter":
                timings["cellsift_s"] += dt_s
            elif out.op.startswith(("preprocess.", "segment.", "calibrate.")):
                timings["segment_s"] += dt_s
            elif out.op != "gui.channel_source":
                timings["measure_s"] += dt_s

        # Persist final labels layer
        final_lbl: np.ndarray | None = None
        if final_labels_nid is not None:
            out_lbl = res.node_outputs.get(final_labels_nid)
            if out_lbl is not None and out_lbl.data is not None:
                final_lbl = np.asarray(out_lbl.data, dtype=np.uint32)
        if final_lbl is None:
            for nid in reversed(order):
                out = res.node_outputs.get(nid)
                if out is not None and out.kind == "labels" and out.data is not None:
                    final_lbl = np.asarray(out.data, dtype=np.uint32)
                    break
        if final_lbl is not None:
            labels_by_t[t] = final_lbl

        cs_sum, cs_qc_tbl = _extract_cellsift_outputs(res, order)
        if cs_sum is not None:
            cs_summaries.append(cs_sum)

        # Find canonical measured cells table (do not confuse with patch-level QC table)
        measured_df: pl.DataFrame | None = None
        if _is_canonical_cells_df(res.cells_table):
            measured_df = res.cells_table
        else:
            for nid in reversed(order):
                out = res.node_outputs.get(nid)
                if out is not None and out.op != "segment.cellsift_filter" and _is_canonical_cells_df(out.cells_table):
                    measured_df = out.cells_table
                    break

        if measured_df is not None and measured_df.height > 0:
            df = measured_df.with_columns(
                pl.lit(int(fov_id)).cast(pl.UInt32).alias("fov_id"),
                pl.lit(int(t)).cast(pl.UInt32).alias("frame"),
            )
            if "label" in df.columns:
                df = df.with_columns(
                    (
                        pl.lit(int(fov_id) * 1_000_000 + int(t) * 10_000).cast(pl.UInt64)
                        + pl.col("label").cast(pl.UInt64)
                    ).alias("cell_key")
                )
                # Join per-cell CellSift score/tier if available and not yet present
                if (
                    cs_qc_tbl is not None
                    and cs_qc_tbl.height > 0
                    and "label" in cs_qc_tbl.columns
                    and "cellsift_score" in cs_qc_tbl.columns
                    and "cellsift_score" not in df.columns
                ):
                    join_cols = [
                        c
                        for c in ("label", "cellsift_score", "cellsift_tier", "cellsift_accepted")
                        if c in cs_qc_tbl.columns
                    ]
                    qc_sub = cs_qc_tbl.select(join_cols).with_columns(
                        pl.col("label").cast(df.schema["label"])
                    )
                    df = df.join(qc_sub, on="label", how="left")
            cells_frames.append(df)

    merged_cells = pl.concat(cells_frames, how="diagonal_relaxed") if cells_frames else None
    n_cells_measured = int(merged_cells.height) if merged_cells is not None else 0

    fov_metrics: dict[str, Any] = {
        "fov_id": int(fov_id),
        "qc_status": "done",
    }
    if cs_summaries:
        mean_scores = [float(s["mean_score"]) for s in cs_summaries if "mean_score" in s and np.isfinite(float(s["mean_score"]))]
        high_fracs = [float(s["frac_high"]) for s in cs_summaries if "frac_high" in s and np.isfinite(float(s["frac_high"]))]
        pass_fracs = [float(s["frac_pass"]) for s in cs_summaries if "frac_pass" in s and np.isfinite(float(s["frac_pass"]))]
        raw_counts = [int(s["n_cells_raw"]) for s in cs_summaries if "n_cells_raw" in s]
        kept_counts = [int(s["n_cells_kept"]) for s in cs_summaries if "n_cells_kept" in s]
        fov_metrics["cellsift_mean_score"] = float(np.mean(mean_scores)) if mean_scores else None
        fov_metrics["cellsift_high_frac"] = float(np.mean(high_fracs)) if high_fracs else None
        fov_metrics["cellsift_pass_frac"] = float(np.mean(pass_fracs)) if pass_fracs else None
        fov_metrics["cellsift_n_cells_raw"] = int(sum(raw_counts)) if raw_counts else n_cells_measured
        fov_metrics["cellsift_n_cells_kept"] = int(sum(kept_counts)) if kept_counts else n_cells_measured
        fov_metrics["cellsift_n_high"] = int(sum(int(s.get("n_high", 0)) for s in cs_summaries))
        fov_metrics["cellsift_n_mid"] = int(sum(int(s.get("n_mid", 0)) for s in cs_summaries))
        fov_metrics["cellsift_n_low"] = int(sum(int(s.get("n_low", 0)) for s in cs_summaries))
        fov_metrics["cellsift_n_patches"] = int(sum(int(s.get("n_patches", 0)) for s in cs_summaries))
    else:
        fov_metrics["cellsift_n_cells_raw"] = n_cells_measured
        fov_metrics["cellsift_n_cells_kept"] = n_cells_measured

    return labels_by_t, merged_cells, fov_metrics, timings


def _load_fov_frames(
    proj: Any,
    row: Mapping[str, Any],
    has_apply_basic: bool,
) -> tuple[int, Mapping[str, Any], list[dict[str, np.ndarray]], float, BaseException | None]:
    """Prefetch all frames of one FOV into memory, closing file handles immediately."""
    t0 = time.perf_counter()
    fov_id = int(row["fov_id"])
    try:
        batch_id = row.get("batch_id")
        basic_key = batch_id or "default"
        has_basic = (not has_apply_basic) and bool(proj.has_calibration("basic", basic_key))
        has_picasso = bool(batch_id and proj.has_calibration("picasso", batch_id))
        has_drift = proj.has_calibration("alignment", "channel_drift")

        first_sources, n_frames = proj.read_fov_frame_dict(
            fov_id,
            row=row,
            t=0,
            apply_basic=has_basic,
            apply_drift=has_drift,
            apply_picasso=has_picasso,
        )
        frames: list[dict[str, np.ndarray]] = [first_sources] if first_sources else []
        for t in range(1, max(1, int(n_frames))):
            src_t, _ = proj.read_fov_frame_dict(
                fov_id,
                row=row,
                t=t,
                apply_basic=has_basic,
                apply_drift=has_drift,
                apply_picasso=has_picasso,
            )
            frames.append(src_t)
        return fov_id, row, frames, time.perf_counter() - t0, None
    except BaseException as exc:
        return fov_id, row, [], time.perf_counter() - t0, exc


_WORKER_DAG_CACHE: dict[str, tuple[Any, Mapping[str, Any], list[str], str | None]] = {}


def parse_cellsift_channel_map(
    spec: Mapping[str, str | None] | str | None,
) -> dict[str, str | None] | None:
    """Parse explicit CellSift semantic channel mapping (dict, JSON, or ``'bright=Phase,nilered=FM464,dapi=None'``).

    Returns normalized keys ``{'bright', 'nilered', 'dapi'}`` (subset of keys specified)
    where ``None`` / ``'none'`` / ``''`` explicitly disables an optional channel (zero-filled).
    """
    if spec is None:
        return None
    raw_map: dict[str, Any]
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return None
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"cellsift channel map JSON must be an object, got {type(parsed).__name__}")
            raw_map = dict(parsed)
        else:
            raw_map = {}
            for item in text.split(","):
                item = item.strip()
                if not item:
                    continue
                if "=" not in item:
                    raise ValueError(
                        f"Invalid cellsift channel entry {item!r}; expected 'role=ChannelName' (e.g. 'bright=Phase,nilered=AF594,dapi=None')"
                    )
                k, v = item.split("=", 1)
                raw_map[k.strip()] = v.strip()
    elif isinstance(spec, Mapping):
        raw_map = dict(spec)
    else:
        raise TypeError(f"Unsupported cellsift_channel_map type: {type(spec).__name__}")

    aliases = {
        "bright": "bright",
        "phase": "bright",
        "bf": "bright",
        "image": "bright",
        "g": "bright",
        "nilered": "nilered",
        "membrane": "nilered",
        "af594": "nilered",
        "red": "nilered",
        "r": "nilered",
        "dapi": "dapi",
        "dna": "dapi",
        "nucleoid": "dapi",
        "blue": "dapi",
        "b": "dapi",
    }
    out: dict[str, str | None] = {}
    for k, v in raw_map.items():
        canon = aliases.get(str(k).strip().lower())
        if canon is None:
            raise ValueError(
                f"Unknown CellSift channel role {k!r}; expected bright/phase, nilered/membrane/af594, or dapi/dna"
            )
        if v is None:
            out[canon] = None
        else:
            sv = str(v).strip()
            out[canon] = None if (not sv or sv.lower() in ("none", "null", "-")) else sv
    return out or None


def _apply_cellsift_channel_map_to_pipeline(
    pipeline: Mapping[str, Any],
    channel_map: Mapping[str, str | None] | None,
) -> dict[str, Any]:
    """Return a copy of ``pipeline`` with CellSift's 1..3 channel wires rebound to ``channel_map``.

    Leaves all extra channels (e.g. >3 channels wired into downstream measurement) untouched.
    """
    if not channel_map:
        return dict(pipeline)
    steps_orig = pipeline.get("steps")
    if not isinstance(steps_orig, list):
        return dict(pipeline)

    steps = [json.loads(json.dumps(s)) for s in steps_orig]
    existing_ids = {str(s.get("id", "")) for s in steps if isinstance(s, Mapping)}
    ch_to_src_id: dict[str, str] = {}
    for s in steps:
        if isinstance(s, Mapping) and s.get("op") == "gui.channel_source":
            ch_val = str((s.get("params") or {}).get("channel") or "")
            if ch_val and ch_val not in ch_to_src_id:
                ch_to_src_id[ch_val] = str(s["id"])

    def _ensure_source_node(ch_name: str) -> str:
        if ch_name in ch_to_src_id:
            return ch_to_src_id[ch_name]
        safe = "".join(c if c.isalnum() else "_" for c in ch_name).strip("_") or "ch"
        cand = f"cs_src_{safe}"
        i = 1
        while cand in existing_ids:
            i += 1
            cand = f"cs_src_{safe}_{i}"
        existing_ids.add(cand)
        steps.insert(
            0,
            {"id": cand, "op": "gui.channel_source", "params": {"channel": ch_name}},
        )
        ch_to_src_id[ch_name] = cand
        return cand

    port_for_role = {"bright": "image", "nilered": "nilered", "dapi": "dapi"}
    for s in steps:
        if not isinstance(s, Mapping) or s.get("op") != "segment.cellsift_filter":
            continue
        inputs = dict(s.get("inputs") or {})
        for role, port in port_for_role.items():
            if role not in channel_map:
                continue
            target_ch = channel_map[role]
            if target_ch is None:
                if port == "image":
                    raise ValueError("CellSift 'bright' channel mapping cannot be None.")
                inputs.pop(port, None)
            else:
                src_nid = _ensure_source_node(target_ch)
                inputs[port] = f"{src_nid}.image"
        s["inputs"] = inputs

    out = dict(pipeline)
    out["steps"] = steps
    return out


def _can_spawn_process_pool() -> bool:
    """Return False on Windows interactive/stdin sessions where spawn cannot import ``__main__``."""
    if os.name != "nt":
        return True
    import sys as _sys

    main_mod = _sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    if not main_file or main_file in ("<stdin>", "<string>"):
        return False
    return os.path.isfile(main_file)


def _fast_frame_percentiles(
    arr: np.ndarray, lo_p: float, hi_p: float
) -> tuple[float, float]:
    """Exact fast percentile bounds for uint8/uint16 microscopy frames (~3 ms vs ~60 ms)."""
    a = np.asarray(arr)
    if a.size == 0:
        return 0.0, 0.0
    if a.dtype == np.uint16 or a.dtype == np.uint8:
        max_v = 65536 if a.dtype == np.uint16 else 256
        hist = np.bincount(a.ravel(), minlength=max_v)
        cdf = np.cumsum(hist)
        n = int(cdf[-1])
        out: list[float] = []
        for q in (lo_p, hi_p):
            pos = (float(q) / 100.0) * (n - 1)
            i0 = int(np.floor(pos))
            i1 = int(np.ceil(pos))
            v0 = int(np.searchsorted(cdf, i0 + 1))
            v1 = int(np.searchsorted(cdf, i1 + 1))
            out.append(float(v0 + (pos - i0) * (v1 - v0)))
        return out[0], out[1]
    lo, hi = np.percentile(np.asarray(a, dtype=np.float32), [float(lo_p), float(hi_p)])
    return float(lo), float(hi)


def _analyze_cellsift_first_plan(
    wf: Any,
    cat: Mapping[str, Any],
    order: Sequence[str],
    torch_ops: set[str],
) -> dict[str, Any] | None:
    """Analyze whether a DAG qualifies for CellSift-first gating, early-exit & CPU pool decoupling."""
    nmap = wf.node_map()
    cs_nodes = [
        nmap[nid]
        for nid in order
        if nmap[nid].op == "segment.cellsift_filter" and not nmap[nid].bypass
    ]
    if len(cs_nodes) != 1:
        return None
    cs_node = cs_nodes[0]
    cs_nid = cs_node.id
    if str(cs_node.params.get("filter_mode", "keep_high_mid")) == "score_only":
        return None

    incoming: dict[str, dict[str, Any]] = {nid: {} for nid in order}
    outgoing: dict[str, list[Any]] = {nid: [] for nid in order}
    for edge in wf.edges:
        if edge.src_node in nmap and edge.dst_node in nmap:
            incoming[edge.dst_node][edge.dst_port] = edge
            outgoing[edge.src_node].append(edge)

    # All image channels feeding CellSift must trace directly to gui.channel_source nodes
    cs_in = incoming[cs_nid]
    img_edge = cs_in.get("image")
    if img_edge is None or nmap[img_edge.src_node].op != "gui.channel_source":
        return None
    bright_ch = str(nmap[img_edge.src_node].params.get("channel") or "Bright")

    nilered_ch: str | None = None
    nr_edge = cs_in.get("nilered")
    if nr_edge is not None:
        if nmap[nr_edge.src_node].op != "gui.channel_source":
            return None
        nilered_ch = str(nmap[nr_edge.src_node].params.get("channel") or "")

    dapi_ch: str | None = None
    dp_edge = cs_in.get("dapi")
    if dp_edge is not None:
        if nmap[dp_edge.src_node].op != "gui.channel_source":
            return None
        dapi_ch = str(nmap[dp_edge.src_node].params.get("channel") or "")

    # Collect ancestors of cs_nid.labels (the segmentation sub-graph)
    lbl_ancestors: set[str] = set()
    lbl_edge = cs_in.get("labels")
    if lbl_edge is not None:
        stack = [lbl_edge.src_node]
        while stack:
            cur = stack.pop()
            if cur in lbl_ancestors:
                continue
            lbl_ancestors.add(cur)
            for e in incoming[cur].values():
                stack.append(e.src_node)

    mask_gate_nids: list[str] = []
    norm_specs: list[tuple[str, str, float, float]] = []
    for nid in order:
        if nid not in lbl_ancestors:
            continue
        node = nmap[nid]
        desc = cat.get(node.op)
        if desc is not None and desc.outputs and desc.outputs[0].kind == "mask":
            mask_gate_nids.append(nid)
        if node.op == "preprocess.normalize" and not node.bypass:
            n_in = incoming[nid].get("image")
            if n_in is not None and nmap[n_in.src_node].op == "gui.channel_source":
                from momia3.ops.preprocess import NormalizeParams

                np_cfg = NormalizeParams.model_validate(node.params)
                ch_name = str(nmap[n_in.src_node].params.get("channel") or bright_ch)
                norm_specs.append(
                    (nid, ch_name, float(np_cfg.lower_percentile), float(np_cfg.upper_percentile))
                )

    has_other_torch_op = any(
        nid != cs_nid and (not nmap[nid].bypass) and (nmap[nid].op in torch_ops)
        for nid in order
    )

    # Check if ROI cropping is safe (no full-frame score_map consumers or unshifted geometry ops)
    has_score_map_consumer = any(e.src_port == "score_map" for e in outgoing[cs_nid])
    has_geometry_op = any(
        (not nmap[nid].bypass)
        and (
            nmap[nid].op.startswith(("outline.", "midline.", "track."))
            or (
                cat.get(nmap[nid].op) is not None
                and getattr(cat[nmap[nid].op].wand_meta, "needs_geometry", False)
            )
        )
        for nid in order
    )
    allow_roi_crop = (not has_score_map_consumer) and (not has_geometry_op)

    final_labels_nid: str | None = None
    for nid in reversed(order):
        desc = cat.get(nmap[nid].op)
        if desc is not None and any(p.kind == "labels" for p in desc.outputs):
            final_labels_nid = nid
            break

    return {
        "cs_nid": cs_nid,
        "cs_params": dict(cs_node.params),
        "bright_channel": bright_ch,
        "nilered_channel": nilered_ch,
        "dapi_channel": dapi_ch,
        "mask_gate_nids": tuple(mask_gate_nids),
        "norm_specs": norm_specs,
        "has_other_torch_op": has_other_torch_op,
        "allow_roi_crop": allow_roi_crop,
        "final_labels_nid": final_labels_nid,
    }


def _reconstruct_roi_score_and_gate(
    cs_compact: Mapping[str, Any],
    crop_bounds: tuple[int, int, int, int],
    *,
    mask_pad: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct exact ``(score_map_roi, pass_mask_roi, dilated_gate_mask)`` from compact patch list."""
    from scipy import ndimage as _ndi

    ry0, ry1, rx0, rx1 = crop_bounds
    roi_h, roi_w = int(ry1 - ry0), int(rx1 - rx0)
    ps = int(cs_compact["patch_size"])
    xs = cs_compact["patch_xs"]
    ys = cs_compact["patch_ys"]
    scores = cs_compact["patch_scores"]
    cover_edges = bool(cs_compact["cover_edges"])
    filter_mode = str(cs_compact["filter_mode"])
    th_hi = float(cs_compact["threshold_high"])
    th_lo = float(cs_compact["threshold_low"])

    roi_sum = np.zeros((roi_h, roi_w), dtype=np.float32)
    roi_cnt = np.zeros((roi_h, roi_w), dtype=np.uint8)
    for x, y, sc in zip(xs, ys, scores):
        iy0 = y if y > ry0 else ry0
        iy1 = (y + ps) if (y + ps) < ry1 else ry1
        ix0 = x if x > rx0 else rx0
        ix1 = (x + ps) if (x + ps) < rx1 else rx1
        if iy0 < iy1 and ix0 < ix1:
            roi_sum[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] += float(sc)
            roi_cnt[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] += 1

    np.divide(roi_sum, roi_cnt, out=roi_sum, where=roi_cnt > 1)
    if not cover_edges:
        roi_sum[roi_cnt == 0] = np.nan
    score_map_roi = roi_sum

    if filter_mode == "keep_high":
        pass_mask_roi = np.isfinite(score_map_roi) & (score_map_roi < th_hi)
    else:
        pass_mask_roi = np.isfinite(score_map_roi) & (score_map_roi < th_lo)

    if mask_pad > 0 and np.any(pass_mask_roi):
        win = 2 * int(mask_pad) + 1
        gate = _ndi.maximum_filter1d(pass_mask_roi, size=win, axis=0, mode="nearest")
        gate = _ndi.maximum_filter1d(gate, size=win, axis=1, mode="nearest")
    else:
        gate = pass_mask_roi
    return score_map_roi, pass_mask_roi, gate


def _shift_cells_df_coords(
    df: pl.DataFrame,
    *,
    ry0: int,
    rx0: int,
    full_h: int,
    full_w: int,
) -> pl.DataFrame:
    """Translate ROI-local ``bbox`` / ``centroid`` coordinates back into full-frame space."""
    if (ry0 == 0 and rx0 == 0) or df.height == 0:
        return df
    exprs: list[pl.Expr] = []
    if "bbox" in df.columns:
        bx0 = (pl.col("bbox").struct.field("x0") + int(rx0)).cast(pl.Int32)
        by0 = (pl.col("bbox").struct.field("y0") + int(ry0)).cast(pl.Int32)
        bx1 = (pl.col("bbox").struct.field("x1") + int(rx0)).cast(pl.Int32)
        by1 = (pl.col("bbox").struct.field("y1") + int(ry0)).cast(pl.Int32)
        exprs.append(
            pl.struct(
                bx0.alias("x0"),
                by0.alias("y0"),
                bx1.alias("x1"),
                by1.alias("y1"),
            ).alias("bbox")
        )
        if "touching_edge" in df.columns:
            exprs.append(
                ((bx0 <= 0) | (by0 <= 0) | (bx1 >= int(full_w)) | (by1 >= int(full_h))).alias(
                    "touching_edge"
                )
            )
    if "centroid" in df.columns:
        cx = (pl.col("centroid").struct.field("x") + float(rx0)).cast(pl.Float32)
        cy = (pl.col("centroid").struct.field("y") + float(ry0)).cast(pl.Float32)
        exprs.append(pl.struct(cx.alias("x"), cy.alias("y")).alias("centroid"))
    return df.with_columns(exprs) if exprs else df


def _run_cellsift_gated_cpu_worker(
    task: dict[str, Any],
) -> tuple[
    int,
    dict[int, tuple[tuple[int, int, int, int], np.ndarray] | None],
    tuple[int, int],
    pl.DataFrame | None,
    dict[str, Any],
    dict[str, float],
    float,
    str | None,
    str | None,
]:
    """Pure-CPU worker executing ROI-gated segmentation + multi-channel measurement without torch."""
    t_w0 = time.perf_counter()
    fov_id = int(task["fov_id"])
    full_h, full_w = int(task["full_h"]), int(task["full_w"])
    wf_hash = str(task["wf_hash"])
    try:
        from momia3.pipeline.dag import (
            build_dag_catalog,
            execute_dag,
            load_workflow_json,
            topological_sort_dag,
        )

        cached_dag = _WORKER_DAG_CACHE.get(wf_hash)
        if cached_dag is None:
            wf = load_workflow_json(task["pipeline_dict"])
            cat = build_dag_catalog()
            order = topological_sort_dag(wf)
            final_labels_nid = task.get("final_labels_nid")
            _WORKER_DAG_CACHE[wf_hash] = (wf, cat, order, final_labels_nid)
        else:
            wf, cat, order, final_labels_nid = cached_dag

        cs_nid = str(task["cs_nid"])
        mask_gate_nids: tuple[str, ...] = tuple(task.get("mask_gate_nids") or ())
        px_um = task.get("pixel_microns")
        batch_id = task.get("batch_id")
        project_root = Path(str(task["project_root"]))

        cropped_labels_by_t: dict[int, tuple[tuple[int, int, int, int], np.ndarray] | None] = {}
        cells_frames: list[pl.DataFrame] = []
        cs_summaries: list[dict[str, Any]] = []
        timings = {"segment_s": 0.0, "measure_s": 0.0}

        for frame_item in task["frames"]:
            t = int(frame_item["t"])
            cs_compact = frame_item["cs_compact"]
            if frame_item["empty"]:
                cropped_labels_by_t[t] = None
                s_copy = dict(cs_compact["summary"])
                s_copy.setdefault("n_cells_raw", 0)
                s_copy.setdefault("n_cells_kept", 0)
                s_copy.setdefault("n_cells_dropped", 0)
                s_copy.setdefault("cell_keep_frac", 1.0)
                cs_summaries.append(s_copy)
                continue

            crop_bounds = tuple(int(v) for v in frame_item["crop_bounds"])
            ry0, ry1, rx0, rx1 = crop_bounds
            roi_h, roi_w = ry1 - ry0, rx1 - rx0
            cropped_sources = frame_item["cropped_sources"]
            norm_bounds = frame_item.get("norm_bounds") or {}

            score_map_roi, pass_mask_roi, gate_mask = _reconstruct_roi_score_and_gate(
                cs_compact, crop_bounds, mask_pad=36
            )
            pre_cs = {
                cs_nid: {
                    "score_map": score_map_roi,
                    "pass_mask": pass_mask_roi,
                    "summary": dict(cs_compact["summary"]),
                    "patches": None,
                }
            }
            gate_map = {nid: gate_mask for nid in mask_gate_nids} if mask_gate_nids else None

            res = execute_dag(
                wf,
                cropped_sources,
                (0, roi_h, 0, roi_w),
                catalog=cat,
                focused_node_id=final_labels_nid or wf.active_node,
                is_full_frame=True,
                render_thumbnails=False,
                tolerate_incomplete=False,
                keep_all_outputs=False,
                pixel_microns=px_um,
                project_path=project_root,
                fov_id=fov_id,
                batch_id=batch_id,
                precomputed_cellsift=pre_cs,
                roi_mask_gate_nodes=gate_map,
                precomputed_norm_bounds=norm_bounds or None,
            )

            for nid in order:
                out = res.node_outputs.get(nid)
                if out is None:
                    continue
                dt_s = float(out.elapsed_ms) / 1000.0
                if out.op == "segment.cellsift_filter":
                    timings["segment_s"] += dt_s
                elif out.op.startswith(("preprocess.", "segment.", "calibrate.")):
                    timings["segment_s"] += dt_s
                elif out.op != "gui.channel_source":
                    timings["measure_s"] += dt_s

            final_lbl: np.ndarray | None = None
            if final_labels_nid is not None:
                out_lbl = res.node_outputs.get(final_labels_nid)
                if out_lbl is not None and out_lbl.data is not None:
                    final_lbl = np.asarray(out_lbl.data)
            if final_lbl is None:
                for nid in reversed(order):
                    out = res.node_outputs.get(nid)
                    if out is not None and out.kind == "labels" and out.data is not None:
                        final_lbl = np.asarray(out.data)
                        break

            if final_lbl is not None:
                max_id = int(final_lbl.max()) if final_lbl.size else 0
                if max_id == 0:
                    cropped_labels_by_t[t] = None
                elif max_id <= 65535:
                    cropped_labels_by_t[t] = (crop_bounds, np.ascontiguousarray(final_lbl, dtype=np.uint16))
                else:
                    cropped_labels_by_t[t] = (crop_bounds, np.ascontiguousarray(final_lbl, dtype=np.uint32))
            else:
                cropped_labels_by_t[t] = None

            cs_sum, cs_qc_tbl = _extract_cellsift_outputs(res, order)
            if cs_sum is not None:
                cs_summaries.append(cs_sum)
            else:
                cs_summaries.append(dict(cs_compact["summary"]))

            measured_df: pl.DataFrame | None = None
            if _is_canonical_cells_df(res.cells_table):
                measured_df = res.cells_table
            else:
                for nid in reversed(order):
                    out = res.node_outputs.get(nid)
                    if (
                        out is not None
                        and out.op != "segment.cellsift_filter"
                        and _is_canonical_cells_df(out.cells_table)
                    ):
                        measured_df = out.cells_table
                        break

            if measured_df is not None and measured_df.height > 0:
                df = _shift_cells_df_coords(
                    measured_df, ry0=ry0, rx0=rx0, full_h=full_h, full_w=full_w
                )
                df = df.with_columns(
                    pl.lit(fov_id).cast(pl.UInt32).alias("fov_id"),
                    pl.lit(t).cast(pl.UInt32).alias("frame"),
                )
                if "label" in df.columns:
                    df = df.with_columns(
                        (
                            pl.lit(fov_id * 1_000_000 + t * 10_000).cast(pl.UInt64)
                            + pl.col("label").cast(pl.UInt64)
                        ).alias("cell_key")
                    )
                    if (
                        cs_qc_tbl is not None
                        and cs_qc_tbl.height > 0
                        and "label" in cs_qc_tbl.columns
                        and "cellsift_score" in cs_qc_tbl.columns
                        and "cellsift_score" not in df.columns
                    ):
                        join_cols = [
                            c
                            for c in ("label", "cellsift_score", "cellsift_tier", "cellsift_accepted")
                            if c in cs_qc_tbl.columns
                        ]
                        qc_sub = cs_qc_tbl.select(join_cols).with_columns(
                            pl.col("label").cast(df.schema["label"])
                        )
                        df = df.join(qc_sub, on="label", how="left")
                cells_frames.append(df)

        merged_cells = pl.concat(cells_frames, how="diagonal_relaxed") if cells_frames else None
        n_cells_measured = int(merged_cells.height) if merged_cells is not None else 0
        fov_metrics = _aggregate_cellsift_fov_metrics(fov_id, cs_summaries, n_cells_measured)
        return (
            fov_id,
            cropped_labels_by_t,
            (full_h, full_w),
            merged_cells,
            fov_metrics,
            timings,
            time.perf_counter() - t_w0,
            None,
            None,
        )
    except Exception as exc:
        return (
            fov_id,
            {},
            (full_h, full_w),
            None,
            {"fov_id": fov_id, "qc_status": "failed"},
            {"segment_s": 0.0, "measure_s": 0.0},
            time.perf_counter() - t_w0,
            "cpu_worker",
            f"{type(exc).__name__}: {exc}",
        )


def _aggregate_cellsift_fov_metrics(
    fov_id: int,
    cs_summaries: Sequence[Mapping[str, Any]],
    n_cells_measured: int,
) -> dict[str, Any]:
    """Summarize frame-level CellSift dicts into canonical ``tables/fovs.parquet`` columns."""
    fov_metrics: dict[str, Any] = {
        "fov_id": int(fov_id),
        "qc_status": "done",
    }
    if cs_summaries:
        mean_scores = [
            float(s["mean_score"])
            for s in cs_summaries
            if "mean_score" in s and np.isfinite(float(s["mean_score"]))
        ]
        high_fracs = [
            float(s["frac_high"])
            for s in cs_summaries
            if "frac_high" in s and np.isfinite(float(s["frac_high"]))
        ]
        pass_fracs = [
            float(s["frac_pass"])
            for s in cs_summaries
            if "frac_pass" in s and np.isfinite(float(s["frac_pass"]))
        ]
        raw_counts = [int(s["n_cells_raw"]) for s in cs_summaries if "n_cells_raw" in s]
        kept_counts = [int(s["n_cells_kept"]) for s in cs_summaries if "n_cells_kept" in s]
        fov_metrics["cellsift_mean_score"] = float(np.mean(mean_scores)) if mean_scores else None
        fov_metrics["cellsift_high_frac"] = float(np.mean(high_fracs)) if high_fracs else None
        fov_metrics["cellsift_pass_frac"] = float(np.mean(pass_fracs)) if pass_fracs else None
        fov_metrics["cellsift_n_cells_raw"] = int(sum(raw_counts)) if raw_counts else n_cells_measured
        fov_metrics["cellsift_n_cells_kept"] = int(sum(kept_counts)) if kept_counts else n_cells_measured
        fov_metrics["cellsift_n_high"] = int(sum(int(s.get("n_high", 0)) for s in cs_summaries))
        fov_metrics["cellsift_n_mid"] = int(sum(int(s.get("n_mid", 0)) for s in cs_summaries))
        fov_metrics["cellsift_n_low"] = int(sum(int(s.get("n_low", 0)) for s in cs_summaries))
        fov_metrics["cellsift_n_patches"] = int(sum(int(s.get("n_patches", 0)) for s in cs_summaries))
    else:
        fov_metrics["cellsift_n_cells_raw"] = n_cells_measured
        fov_metrics["cellsift_n_cells_kept"] = n_cells_measured
    return fov_metrics


def _expand_cropped_labels(
    cropped_labels_by_t: Mapping[int, tuple[tuple[int, int, int, int], np.ndarray] | None],
    full_shape: tuple[int, int],
) -> np.ndarray:
    """Embed per-frame cropped ROI label arrays into a full ``(T, H, W)`` stack."""
    full_h, full_w = int(full_shape[0]), int(full_shape[1])
    max_t = max(cropped_labels_by_t.keys()) if cropped_labels_by_t else 0
    non_empty = [v for v in cropped_labels_by_t.values() if v is not None]
    if not non_empty:
        return np.zeros((max_t + 1, full_h, full_w), dtype=np.uint8)
    dtype = np.uint32 if any(arr.dtype == np.uint32 for _b, arr in non_empty) else np.uint16
    stack = np.zeros((max_t + 1, full_h, full_w), dtype=dtype)
    for t_idx, item in cropped_labels_by_t.items():
        if item is None:
            continue
        (ry0, ry1, rx0, rx1), arr = item
        stack[int(t_idx), ry0:ry1, rx0:rx1] = arr
    return stack


def _run_dag_fov_worker(
    args: tuple[str, int, dict[str, Any], bool],
) -> tuple[int, dict[int, np.ndarray], Any, dict[str, Any], dict[str, float], float, str | None, str | None]:
    """Process-pool worker for CPU-only chunked DAG execution with error isolation."""
    project_str, fov_id, pipeline_dict, has_apply_basic = args
    from momia3.pipeline.dag import (
        build_dag_catalog,
        load_workflow_json,
        topological_sort_dag,
    )
    from momia3.project import Project

    try:
        proj = Project.open(project_str, read_only=True)
        row = proj._fov_row(int(fov_id))
        _, _, frames, io_s, load_err = _load_fov_frames(proj, row, has_apply_basic)
        if load_err is not None:
            return (
                int(fov_id),
                {},
                None,
                {"fov_id": int(fov_id), "qc_status": "failed"},
                {"cellsift_s": 0.0, "segment_s": 0.0, "measure_s": 0.0},
                io_s,
                "io_load",
                f"{type(load_err).__name__}: {load_err}",
            )
        if not frames:
            return (
                int(fov_id),
                {},
                None,
                {"fov_id": int(fov_id), "qc_status": "done"},
                {"cellsift_s": 0.0, "segment_s": 0.0, "measure_s": 0.0},
                io_s,
                None,
                None,
            )
        wf = load_workflow_json(pipeline_dict)
        cat = build_dag_catalog()
        order = topological_sort_dag(wf)
        final_labels_nid: str | None = None
        nmap = wf.node_map()
        for nid in reversed(order):
            desc = cat.get(nmap[nid].op)
            if desc is not None and any(p.kind == "labels" for p in desc.outputs):
                final_labels_nid = nid
                break
        labels_by_t, cells_df, fov_metrics, timings = _execute_dag_on_loaded_frames(
            proj=proj,
            fov_id=int(fov_id),
            row=row,
            frames_by_t=frames,
            wf=wf,
            cat=cat,
            order=order,
            final_labels_nid=final_labels_nid,
        )
        return int(fov_id), labels_by_t, cells_df, fov_metrics, timings, io_s, None, None
    except Exception as exc:
        return (
            int(fov_id),
            {},
            None,
            {"fov_id": int(fov_id), "qc_status": "failed"},
            {"cellsift_s": 0.0, "segment_s": 0.0, "measure_s": 0.0},
            0.0,
            "execute_dag",
            f"{type(exc).__name__}: {exc}",
        )


def run_project_dag_batch(
    pipeline: Mapping[str, Any] | str | Path,
    project_dir: str | Path,
    *,
    n_workers: int = 1,
    cpu_workers: int = 8,
    cellsift_first: bool = True,
    cellsift_channel_map: Mapping[str, str | None] | str | None = None,
    prefetch_workers: int = 4,
    chunk_size: int = 32,
    resume: bool = True,
    fov_ids: Sequence[int] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Streaming, fault-tolerant, resumable batch executor for a compiled ``DagWorkflow`` on a ``Project``.

    Architecture:
    - Eliminates unbounded ``list(pool.map(...))`` memory growth.
    - Uses bounded asynchronous TIF prefetching via :class:`ThreadPoolExecutor`
      coupled with a single resident GPU/compute worker (preserving hot CUDA
      weights across thousands of FOVs).
    - When ``cellsift_first=True`` and the workflow contains a gating
      ``segment.cellsift_filter`` node, runs CellSift FIRST on GPU, early-exits
      FOVs with 0 passing patches, restricts segmentation/measurement to the
      passing-patch ROI, and dispatches passing FOVs to a bounded CPU
      :class:`ProcessPoolExecutor` (``cpu_workers`` processes, never importing
      ``torch``) while the main thread streams Zarr + chunked Parquet writes.
    - Isolates per-FOV exceptions into ``tables/failed_fovs.parquet`` without
      aborting the batch, and supports ``resume=True`` checkpoint skipping.
    """
    if isinstance(pipeline, (str, Path)):
        pipeline_dict: dict[str, Any] = dict(load_pipeline(pipeline))
    else:
        pipeline_dict = dict(pipeline)

    parsed_cmap = parse_cellsift_channel_map(cellsift_channel_map)
    if parsed_cmap:
        pipeline_dict = _apply_cellsift_channel_map_to_pipeline(pipeline_dict, parsed_cmap)

    proj_path = Path(project_dir).resolve()
    errors = _validate_dag_pipeline(pipeline_dict, project=proj_path)
    if errors:
        raise PipelineError(errors)

    return _run_dag_on_project(
        pipeline_dict,
        proj_path,
        n_workers=int(n_workers),
        cpu_workers=int(cpu_workers),
        cellsift_first=bool(cellsift_first),
        prefetch_workers=int(prefetch_workers),
        chunk_size=int(chunk_size),
        resume=bool(resume),
        fov_ids=fov_ids,
        progress_cb=progress_cb,
    )


def _run_dag_on_project(
    pipeline: Mapping[str, Any],
    project_dir: Path,
    *,
    n_workers: int = 1,
    cpu_workers: int = 8,
    cellsift_first: bool = True,
    prefetch_workers: int = 4,
    chunk_size: int = 32,
    resume: bool = False,
    fov_ids: Sequence[int] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Execute a compiled ``DagWorkflow`` JSON across FOVs of a ``Project`` with streaming flushes."""
    from momia3.pipeline.dag import (
        _TORCH_OPS,
        build_dag_catalog,
        load_workflow_json,
        topological_sort_dag,
    )
    from momia3.project import Project

    t0 = time.perf_counter()
    proj = Project.open(project_dir)
    fovs_df = proj.fovs
    include_col = "included" if "included" in fovs_df.columns else ("include" if "include" in fovs_df.columns else None)

    all_rows = fovs_df.to_dicts()
    if fov_ids is not None:
        want_order = [int(x) for x in fov_ids]
        by_id = {int(r["fov_id"]): r for r in all_rows}
        target_rows = [by_id[fid] for fid in want_order if fid in by_id]
    elif include_col is not None:
        target_rows = [r for r in all_rows if bool(r.get(include_col, True))]
    else:
        target_rows = list(all_rows)

    steps = [s for s in pipeline.get("steps", []) if isinstance(s, Mapping)]
    has_apply_basic = any(str(s.get("op", "")) == "calibrate.apply_basic" for s in steps)
    has_torch_op = any(str(s.get("op", "")) in _TORCH_OPS for s in steps)
    labels_layer = str(pipeline.get("labels_layer") or "default")
    eff_chunk = max(1, int(chunk_size))
    eff_prefetch = max(1, int(prefetch_workers))

    wf_hash = hashlib.sha256(
        json.dumps({"steps": steps, "labels_layer": labels_layer}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]

    progress_path = proj.tables_dir / "batch_progress.parquet"
    failed_path = proj.tables_dir / "failed_fovs.parquet"
    progress_schema = {
        "fov_id": pl.UInt32,
        "workflow_hash": pl.Utf8,
        "labels_layer": pl.Utf8,
        "status": pl.Utf8,
        "n_cells_raw": pl.Int32,
        "n_cells_kept": pl.Int32,
        "elapsed_s": pl.Float32,
        "updated_at": pl.Utf8,
    }
    failed_schema = {
        "fov_id": pl.UInt32,
        "source_uri": pl.Utf8,
        "plate_id": pl.Utf8,
        "well_id": pl.Utf8,
        "stage": pl.Utf8,
        "error_type": pl.Utf8,
        "error_message": pl.Utf8,
        "timestamp": pl.Utf8,
    }

    existing_progress_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    if progress_path.is_file():
        try:
            for rec in pl.read_parquet(progress_path).to_dicts():
                key = (int(rec["fov_id"]), str(rec["workflow_hash"]), str(rec["labels_layer"]))
                existing_progress_rows[key] = rec
        except Exception:
            existing_progress_rows = {}

    existing_failed_by_fov: dict[int, dict[str, Any]] = {}
    if failed_path.is_file():
        try:
            for rec in pl.read_parquet(failed_path).to_dicts():
                existing_failed_by_fov[int(rec["fov_id"])] = rec
        except Exception:
            existing_failed_by_fov = {}

    # Determine already-completed FOVs when resume=True
    done_fov_ids: set[int] = set()
    if resume:
        for (fid, wh, layer), rec in existing_progress_rows.items():
            if wh == wf_hash and layer == labels_layer and str(rec.get("status", "")) == "done":
                done_fov_ids.add(fid)
        if not done_fov_ids:
            # Fallback if progress table was removed: rely on fovs.parquet qc_status + derived.zarr labels
            for r in target_rows:
                fid = int(r["fov_id"])
                if str(r.get("qc_status", "")).lower() == "done" and proj.has_labels(fid, layer=labels_layer):
                    done_fov_ids.add(fid)

    pending_rows = [r for r in target_rows if int(r["fov_id"]) not in done_fov_ids]
    n_skipped_resume = len(target_rows) - len(pending_rows)

    # Reset CUDA peak stats if torch CUDA is already initialized
    try:
        import sys as _sys

        _tmod = _sys.modules.get("torch")
        if _tmod is not None and _tmod.cuda.is_available():
            _tmod.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    n_computed = 0
    n_failed = 0
    n_labeled = 0
    n_tables = 0
    n_cells_total = 0
    n_fovs_early_exit = 0
    cellsift_first_active = False
    eff_cpu_workers_used = 1
    timings_acc = {
        "io_wait_s": 0.0,
        "io_thread_s": 0.0,
        "cellsift_s": 0.0,
        "segment_s": 0.0,
        "measure_s": 0.0,
        "cpu_wait_s": 0.0,
        "write_s": 0.0,
    }
    peak_rss_mb = _current_rss_mb()

    chunk_cells_buf: list[pl.DataFrame] = []
    chunk_fov_metrics_buf: list[dict[str, Any]] = []
    chunk_fov_ids_buf: list[int] = []
    new_failed_rows: list[dict[str, Any]] = []

    def _flush_chunk() -> None:
        nonlocal n_tables, peak_rss_mb
        if not chunk_fov_ids_buf and not chunk_cells_buf and not chunk_fov_metrics_buf and not new_failed_rows:
            return
        tw0 = time.perf_counter()
        if chunk_cells_buf:
            merged_chunk = (
                chunk_cells_buf[0]
                if len(chunk_cells_buf) == 1
                else pl.concat(chunk_cells_buf, how="diagonal_relaxed")
            )
            fids_sorted = sorted(
                {int(x) for df in chunk_cells_buf for x in df["fov_id"].unique().to_list()}
            )
            part_key = (
                f"fov_{fids_sorted[0]:06d}"
                if len(fids_sorted) == 1
                else f"chunk_fov_{fids_sorted[0]:06d}_{fids_sorted[-1]:06d}"
            )
            measured_cols = set(merged_chunk.columns)
            measured_chs = [
                ch
                for ch in proj.channels
                if all(
                    f"{ch}_{st}" in measured_cols
                    for st in ("mean", "max", "min", "std", "p25", "p75", "integrated")
                )
            ]
            proj.write_cells(merged_chunk, partition_key=part_key, channels=measured_chs)
            n_tables += 1

        if chunk_fov_metrics_buf:
            proj.update_fov_metrics(chunk_fov_metrics_buf)

        if existing_progress_rows:
            prog_df = pl.from_dicts(
                list(existing_progress_rows.values()),
                schema=progress_schema,
            )
            _atomic_write_parquet(prog_df, progress_path)

        if existing_failed_by_fov:
            fail_df = pl.from_dicts(
                list(existing_failed_by_fov.values()),
                schema=failed_schema,
            )
            _atomic_write_parquet(fail_df, failed_path)
        elif failed_path.is_file():
            try:
                failed_path.unlink()
            except OSError:
                pass

        chunk_cells_buf.clear()
        chunk_fov_metrics_buf.clear()
        chunk_fov_ids_buf.clear()
        new_failed_rows.clear()
        gc.collect()
        timings_acc["write_s"] += time.perf_counter() - tw0
        peak_rss_mb = max(peak_rss_mb, _current_rss_mb())
        if progress_cb is not None:
            progress_cb(
                {
                    "done": n_skipped_resume + n_computed,
                    "computed": n_computed,
                    "skipped": n_skipped_resume,
                    "failed": n_failed,
                    "total": len(target_rows),
                    "elapsed_s": time.perf_counter() - t0,
                    "rss_mb": peak_rss_mb,
                }
            )

    def _record_fov_success(
        fid: int,
        labels_by_t: dict[int, np.ndarray] | np.ndarray | None,
        cells_df: pl.DataFrame | None,
        fov_metrics: dict[str, Any],
        fov_elapsed_s: float,
    ) -> None:
        nonlocal n_computed, n_labeled, n_cells_total, peak_rss_mb
        tw0 = time.perf_counter()
        if isinstance(labels_by_t, np.ndarray):
            proj.write_labels(fid, labels_by_t, layer=labels_layer)
            n_labeled += 1
        elif labels_by_t:
            max_t = max(labels_by_t.keys())
            sample = next(iter(labels_by_t.values()))
            stack = np.zeros((max_t + 1, *sample.shape), dtype=sample.dtype)
            for t_idx, arr in labels_by_t.items():
                stack[t_idx] = arr
            proj.write_labels(fid, stack, layer=labels_layer)
            del stack
            n_labeled += 1
        timings_acc["write_s"] += time.perf_counter() - tw0

        if cells_df is not None and cells_df.height > 0:
            chunk_cells_buf.append(cells_df)
            n_cells_total += int(cells_df.height)

        chunk_fov_metrics_buf.append(fov_metrics)
        chunk_fov_ids_buf.append(fid)
        existing_failed_by_fov.pop(fid, None)
        existing_progress_rows[(fid, wf_hash, labels_layer)] = {
            "fov_id": int(fid),
            "workflow_hash": wf_hash,
            "labels_layer": labels_layer,
            "status": "done",
            "n_cells_raw": int(fov_metrics.get("cellsift_n_cells_raw") or 0),
            "n_cells_kept": int(fov_metrics.get("cellsift_n_cells_kept") or 0),
            "elapsed_s": float(fov_elapsed_s),
            "updated_at": _utc_now_iso(),
        }
        n_computed += 1
        peak_rss_mb = max(peak_rss_mb, _current_rss_mb())

    def _record_fov_failure(
        row: Mapping[str, Any],
        stage: str,
        err_type: str,
        err_msg: str,
    ) -> None:
        nonlocal n_failed
        fid = int(row["fov_id"])
        rec = {
            "fov_id": fid,
            "source_uri": str(row.get("source_uri") or ""),
            "plate_id": str(row.get("plate_id") or row.get("plate_dir") or ""),
            "well_id": str(row.get("well_id") or row.get("well") or ""),
            "stage": str(stage),
            "error_type": str(err_type),
            "error_message": str(err_msg)[:2000],
            "timestamp": _utc_now_iso(),
        }
        existing_failed_by_fov[fid] = rec
        new_failed_rows.append(rec)
        chunk_fov_metrics_buf.append({"fov_id": fid, "qc_status": "failed"})
        chunk_fov_ids_buf.append(fid)
        existing_progress_rows[(fid, wf_hash, labels_layer)] = {
            "fov_id": fid,
            "workflow_hash": wf_hash,
            "labels_layer": labels_layer,
            "status": "failed",
            "n_cells_raw": 0,
            "n_cells_kept": 0,
            "elapsed_s": 0.0,
            "updated_at": _utc_now_iso(),
        }
        n_failed += 1
        logger.warning("FOV %d failed at %s (%s): %s", fid, stage, err_type, err_msg)

    if pending_rows:
        use_resident_worker = (int(n_workers) <= 1) or has_torch_op or (len(pending_rows) <= 1)
        if use_resident_worker:
            wf = load_workflow_json(pipeline)
            cat = build_dag_catalog()
            order = topological_sort_dag(wf)
            nmap = wf.node_map()
            final_labels_nid: str | None = None
            for nid in reversed(order):
                desc = cat.get(nmap[nid].op)
                if desc is not None and any(p.kind == "labels" for p in desc.outputs):
                    final_labels_nid = nid
                    break

            cs_plan = (
                _analyze_cellsift_first_plan(wf, cat, order, set(_TORCH_OPS))
                if bool(cellsift_first)
                else None
            )

            if cs_plan is not None:
                from momia3.models.cellsift.scorer import CellSiftScorer
                from momia3.ops.cellsift import CellSiftParams

                cellsift_first_active = True
                cs_cfg = CellSiftParams.model_validate(cs_plan["cs_params"])
                cs_scorer = CellSiftScorer(
                    weights_path=cs_cfg.weights_path,
                    device=cs_cfg.device,
                )
                eff_cpu = (
                    1
                    if (
                        cs_plan["has_other_torch_op"]
                        or len(pending_rows) <= 1
                        or not _can_spawn_process_pool()
                    )
                    else max(1, min(int(cpu_workers), len(pending_rows)))
                )
                eff_cpu_workers_used = eff_cpu
                max_io_in_flight = max(2, min(len(pending_rows), eff_prefetch * 2))
                max_cpu_in_flight = max(2, min(len(pending_rows), eff_cpu * 2))
                row_iter = iter(pending_rows)
                io_in_flight: deque[Any] = deque()
                cpu_in_flight: dict[Any, tuple[Mapping[str, Any], float]] = {}
                pipeline_dict_plain = dict(pipeline)
                bbox_margin = 48

                def _consume_cpu_result(
                    row_done: Mapping[str, Any],
                    result_tuple: tuple[Any, ...],
                    cs_elapsed_s: float,
                ) -> None:
                    (
                        rfid,
                        cropped_lbl_map,
                        full_shape_hw,
                        cells_df,
                        fov_metrics,
                        node_t,
                        worker_s,
                        err_stage,
                        err_msg,
                    ) = result_tuple
                    if err_stage is not None:
                        err_type, _, msg_body = (err_msg or "RuntimeError: unknown").partition(": ")
                        _record_fov_failure(row_done, err_stage, err_type, msg_body or err_type)
                    else:
                        timings_acc["segment_s"] += float(node_t.get("segment_s", 0.0))
                        timings_acc["measure_s"] += float(node_t.get("measure_s", 0.0))
                        full_stack = _expand_cropped_labels(cropped_lbl_map, full_shape_hw)
                        _record_fov_success(
                            rfid,
                            full_stack,
                            cells_df,
                            fov_metrics,
                            cs_elapsed_s + float(worker_s),
                        )
                        del full_stack
                    if len(chunk_fov_ids_buf) >= eff_chunk:
                        _flush_chunk()

                def _drain_cpu_futures(*, block_for_one: bool) -> None:
                    if not cpu_in_flight:
                        return
                    done_futs = [f for f in list(cpu_in_flight.keys()) if f.done()]
                    if not done_futs and block_for_one:
                        tcw0 = time.perf_counter()
                        done_set, _ = futures_wait(
                            list(cpu_in_flight.keys()), return_when=FIRST_COMPLETED
                        )
                        timings_acc["cpu_wait_s"] += time.perf_counter() - tcw0
                        done_futs = list(done_set)
                    for dfut in done_futs:
                        row_done, cs_dt = cpu_in_flight.pop(dfut)
                        try:
                            res_tup = dfut.result()
                        except Exception as exc:
                            _record_fov_failure(row_done, "cpu_worker", type(exc).__name__, str(exc))
                            if len(chunk_fov_ids_buf) >= eff_chunk:
                                _flush_chunk()
                            continue
                        _consume_cpu_result(row_done, res_tup, cs_dt)

                def _resolve_ch(sources: Mapping[str, np.ndarray], ch_name: str | None) -> np.ndarray | None:
                    if ch_name is None:
                        return None
                    if ch_name in sources:
                        return sources[ch_name]
                    if sources and ch_name == cs_plan["bright_channel"]:
                        return next(iter(sources.values()))
                    return None

                cpu_pool = ProcessPoolExecutor(max_workers=eff_cpu) if eff_cpu > 1 else None
                try:
                    with ThreadPoolExecutor(max_workers=eff_prefetch) as io_pool:
                        for _ in range(max_io_in_flight):
                            nxt = next(row_iter, None)
                            if nxt is None:
                                break
                            io_in_flight.append(
                                io_pool.submit(_load_fov_frames, proj, nxt, has_apply_basic)
                            )

                        while io_in_flight:
                            twait0 = time.perf_counter()
                            fut = io_in_flight.popleft()
                            fid, row, frames_by_t, io_thread_s, load_err = fut.result()
                            timings_acc["io_wait_s"] += time.perf_counter() - twait0
                            timings_acc["io_thread_s"] += io_thread_s

                            nxt = next(row_iter, None)
                            if nxt is not None:
                                io_in_flight.append(
                                    io_pool.submit(_load_fov_frames, proj, nxt, has_apply_basic)
                                )

                            if cpu_pool is not None:
                                _drain_cpu_futures(block_for_one=False)

                            if load_err is not None:
                                _record_fov_failure(
                                    row, "io_load", type(load_err).__name__, str(load_err)
                                )
                                if len(chunk_fov_ids_buf) >= eff_chunk:
                                    _flush_chunk()
                                continue

                            if not frames_by_t:
                                _record_fov_success(
                                    fid,
                                    None,
                                    None,
                                    {"fov_id": int(fid), "qc_status": "done"},
                                    0.0,
                                )
                                if len(chunk_fov_ids_buf) >= eff_chunk:
                                    _flush_chunk()
                                continue

                            t_cs0 = time.perf_counter()
                            try:
                                first_plane = next(iter(frames_by_t[0].values()))
                                full_h, full_w = int(first_plane.shape[-2]), int(first_plane.shape[-1])
                                scored_frames: list[dict[str, Any]] = []
                                any_accepted = False

                                for t_idx, sources in enumerate(frames_by_t):
                                    if not sources:
                                        continue
                                    img_b = _resolve_ch(sources, cs_plan["bright_channel"])
                                    if img_b is None:
                                        raise ValueError(
                                            f"Channel {cs_plan['bright_channel']!r} missing in FOV {fid}"
                                        )
                                    img_nr = _resolve_ch(sources, cs_plan["nilered_channel"])
                                    img_dp = _resolve_ch(sources, cs_plan["dapi_channel"])
                                    scored = cs_scorer.score_frame(
                                        bright=img_b,
                                        nilered=img_nr,
                                        dapi=img_dp,
                                        patch_size=cs_cfg.patch_size,
                                        cover_edges=cs_cfg.cover_edges,
                                        enable_bouncer=cs_cfg.enable_bouncer,
                                        threshold_high=cs_cfg.threshold_high,
                                        threshold_low=cs_cfg.threshold_low,
                                        filter_mode=cs_cfg.filter_mode,
                                        batch_size=cs_cfg.batch_size,
                                        half=cs_cfg.half,
                                    )
                                    n_acc = int(scored["summary"].get("n_accepted", 0))
                                    if n_acc > 0:
                                        any_accepted = True
                                    scored_frames.append({"t": t_idx, "scored": scored})

                                cs_dt = time.perf_counter() - t_cs0
                                timings_acc["cellsift_s"] += cs_dt

                                if not any_accepted:
                                    # Early-exit: 0 passing patches across all frames -> skip seg & meas
                                    n_fovs_early_exit += 1
                                    cs_sums = []
                                    for sf in scored_frames:
                                        sc_sum = dict(sf["scored"]["summary"])
                                        sc_sum["n_cells_raw"] = 0
                                        sc_sum["n_cells_kept"] = 0
                                        sc_sum["n_cells_dropped"] = 0
                                        sc_sum["cell_keep_frac"] = 1.0
                                        cs_sums.append(sc_sum)
                                    fov_metrics = _aggregate_cellsift_fov_metrics(fid, cs_sums, 0)
                                    zero_stack = np.zeros(
                                        (max(1, len(frames_by_t)), full_h, full_w),
                                        dtype=np.uint8,
                                    )
                                    _record_fov_success(fid, zero_stack, None, fov_metrics, cs_dt)
                                    del zero_stack, scored_frames
                                    frames_by_t.clear()
                                    if len(chunk_fov_ids_buf) >= eff_chunk:
                                        _flush_chunk()
                                    continue

                                # Build lightweight cropped ROI task for CPU worker(s)
                                task_frames: list[dict[str, Any]] = []
                                for sf in scored_frames:
                                    t_idx = int(sf["t"])
                                    scored = sf["scored"]
                                    patches_df = scored["patches"]
                                    cs_compact = {
                                        "patch_xs": patches_df["x"].to_list(),
                                        "patch_ys": patches_df["y"].to_list(),
                                        "patch_scores": patches_df["cellsift_score"].to_list(),
                                        "patch_size": int(cs_cfg.patch_size),
                                        "cover_edges": bool(cs_cfg.cover_edges),
                                        "filter_mode": str(cs_cfg.filter_mode),
                                        "threshold_high": float(cs_cfg.threshold_high),
                                        "threshold_low": float(cs_cfg.threshold_low),
                                        "summary": dict(scored["summary"]),
                                    }
                                    pass_mask = scored["pass_mask"]
                                    if int(scored["summary"].get("n_accepted", 0)) == 0 or not np.any(pass_mask):
                                        task_frames.append(
                                            {"t": t_idx, "empty": True, "cs_compact": cs_compact}
                                        )
                                        continue

                                    sources = frames_by_t[t_idx]
                                    if cs_plan["allow_roi_crop"]:
                                        ys_nz = np.flatnonzero(pass_mask.any(axis=1))
                                        xs_nz = np.flatnonzero(pass_mask.any(axis=0))
                                        ry0 = max(0, int(ys_nz[0]) - bbox_margin)
                                        ry1 = min(full_h, int(ys_nz[-1]) + 1 + bbox_margin)
                                        rx0 = max(0, int(xs_nz[0]) - bbox_margin)
                                        rx1 = min(full_w, int(xs_nz[-1]) + 1 + bbox_margin)
                                    else:
                                        ry0, ry1, rx0, rx1 = 0, full_h, 0, full_w

                                    norm_bounds: dict[str, tuple[float, float]] = {}
                                    if ry0 > 0 or ry1 < full_h or rx0 > 0 or rx1 < full_w:
                                        for norm_nid, ch_name, lo_p, hi_p in cs_plan["norm_specs"]:
                                            ch_arr = _resolve_ch(sources, ch_name)
                                            if ch_arr is not None:
                                                norm_bounds[norm_nid] = _fast_frame_percentiles(
                                                    ch_arr, lo_p, hi_p
                                                )

                                    cropped_sources = {
                                        k: np.ascontiguousarray(v[ry0:ry1, rx0:rx1])
                                        for k, v in sources.items()
                                    }
                                    task_frames.append(
                                        {
                                            "t": t_idx,
                                            "empty": False,
                                            "crop_bounds": (ry0, ry1, rx0, rx1),
                                            "cropped_sources": cropped_sources,
                                            "cs_compact": cs_compact,
                                            "norm_bounds": norm_bounds,
                                        }
                                    )

                                del scored_frames
                                frames_by_t.clear()

                                px_um = (
                                    float(row["pixel_microns"])
                                    if row.get("pixel_microns") is not None
                                    else None
                                )
                                worker_task = {
                                    "fov_id": int(fid),
                                    "full_h": full_h,
                                    "full_w": full_w,
                                    "wf_hash": wf_hash,
                                    "pipeline_dict": pipeline_dict_plain,
                                    "final_labels_nid": cs_plan["final_labels_nid"],
                                    "cs_nid": cs_plan["cs_nid"],
                                    "mask_gate_nids": cs_plan["mask_gate_nids"],
                                    "pixel_microns": px_um,
                                    "batch_id": row.get("batch_id"),
                                    "project_root": str(proj.root),
                                    "frames": task_frames,
                                }

                                if cpu_pool is not None:
                                    while len(cpu_in_flight) >= max_cpu_in_flight:
                                        _drain_cpu_futures(block_for_one=True)
                                    cfut = cpu_pool.submit(_run_cellsift_gated_cpu_worker, worker_task)
                                    cpu_in_flight[cfut] = (row, cs_dt)
                                else:
                                    res_tup = _run_cellsift_gated_cpu_worker(worker_task)
                                    _consume_cpu_result(row, res_tup, cs_dt)
                            except Exception as exc:
                                frames_by_t.clear()
                                _record_fov_failure(row, "cellsift_gpu", type(exc).__name__, str(exc))
                                if len(chunk_fov_ids_buf) >= eff_chunk:
                                    _flush_chunk()

                        # Drain all remaining CPU workers
                        while cpu_in_flight:
                            _drain_cpu_futures(block_for_one=True)
                finally:
                    if cpu_pool is not None:
                        cpu_pool.shutdown(wait=True)

                _flush_chunk()
            else:
                max_in_flight = max(2, min(len(pending_rows), eff_prefetch * 2))
                row_iter = iter(pending_rows)
                in_flight: deque[Any] = deque()

                with ThreadPoolExecutor(max_workers=eff_prefetch) as io_pool:
                    for _ in range(max_in_flight):
                        nxt = next(row_iter, None)
                        if nxt is None:
                            break
                        in_flight.append(io_pool.submit(_load_fov_frames, proj, nxt, has_apply_basic))

                    while in_flight:
                        twait0 = time.perf_counter()
                        fut = in_flight.popleft()
                        fid, row, frames_by_t, io_thread_s, load_err = fut.result()
                        timings_acc["io_wait_s"] += time.perf_counter() - twait0
                        timings_acc["io_thread_s"] += io_thread_s

                        # Keep prefetch queue filled while GPU/worker computes current FOV
                        nxt = next(row_iter, None)
                        if nxt is not None:
                            in_flight.append(io_pool.submit(_load_fov_frames, proj, nxt, has_apply_basic))

                        if load_err is not None:
                            _record_fov_failure(row, "io_load", type(load_err).__name__, str(load_err))
                        else:
                            tf0 = time.perf_counter()
                            try:
                                labels_by_t, cells_df, fov_metrics, node_t = _execute_dag_on_loaded_frames(
                                    proj=proj,
                                    fov_id=fid,
                                    row=row,
                                    frames_by_t=frames_by_t,
                                    wf=wf,
                                    cat=cat,
                                    order=order,
                                    final_labels_nid=final_labels_nid,
                                )
                                timings_acc["cellsift_s"] += node_t["cellsift_s"]
                                timings_acc["segment_s"] += node_t["segment_s"]
                                timings_acc["measure_s"] += node_t["measure_s"]
                                _record_fov_success(
                                    fid,
                                    labels_by_t,
                                    cells_df,
                                    fov_metrics,
                                    time.perf_counter() - tf0,
                                )
                                del labels_by_t
                            except Exception as exc:
                                _record_fov_failure(row, "execute_dag", type(exc).__name__, str(exc))
                            finally:
                                frames_by_t.clear()

                        if len(chunk_fov_ids_buf) >= eff_chunk:
                            _flush_chunk()

                _flush_chunk()
        else:
            # CPU-only multi-process chunked streaming (never buffers all FOVs at once)
            row_by_id = {int(r["fov_id"]): r for r in pending_rows}
            with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
                for start in range(0, len(pending_rows), eff_chunk):
                    slice_rows = pending_rows[start : start + eff_chunk]
                    items = [
                        (str(proj.root), int(r["fov_id"]), dict(pipeline), has_apply_basic)
                        for r in slice_rows
                    ]
                    for (
                        fid,
                        labels_by_t,
                        cells_df,
                        fov_metrics,
                        node_t,
                        io_s,
                        err_stage,
                        err_msg,
                    ) in pool.map(_run_dag_fov_worker, items):
                        timings_acc["io_thread_s"] += io_s
                        if err_stage is not None:
                            err_type, _, msg_body = (err_msg or "RuntimeError: unknown").partition(": ")
                            _record_fov_failure(row_by_id[fid], err_stage, err_type, msg_body or err_type)
                        else:
                            timings_acc["cellsift_s"] += node_t["cellsift_s"]
                            timings_acc["segment_s"] += node_t["segment_s"]
                            timings_acc["measure_s"] += node_t["measure_s"]
                            _record_fov_success(
                                fid,
                                labels_by_t,
                                cells_df,
                                fov_metrics,
                                io_s + node_t["cellsift_s"] + node_t["segment_s"] + node_t["measure_s"],
                            )
                            del labels_by_t
                    _flush_chunk()

    dur = time.perf_counter() - t0
    vram_alloc_mb, vram_resv_mb = _cuda_vram_peaks_mb()
    peak_rss_mb = max(peak_rss_mb, _current_rss_mb())
    throughput = float(n_computed / max(dur, 1e-9)) if n_computed > 0 else 0.0

    dag_key = hashlib.sha256(
        json.dumps({"op": "dag.project_run", "n_fovs": len(target_rows), "steps": steps}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    rec = StepRecord(
        step_id="dag_batch",
        op="dag.project_run",
        status="cached" if (n_computed == 0 and n_skipped_resume > 0 and n_failed == 0) else "computed",
        cache_key=dag_key,
        duration_s=dur,
        outputs={
            "labels": f"derived.zarr ({n_labeled} fov)",
            "cells": f"tables/cells ({n_tables} shard)",
            "failed": str(failed_path.relative_to(proj.root)) if existing_failed_by_fov else "none",
        },
    )
    return RunResult(
        name=str(pipeline.get("name", "dag_workflow")),
        workspace=proj.root,
        steps=[rec],
        stats={"computed": n_computed, "cached": n_skipped_resume},
        outputs={
            "dag_batch": {
                "n_fovs": n_computed + n_skipped_resume,
                "n_fovs_total": len(target_rows),
                "n_fovs_computed": n_computed,
                "n_fovs_skipped_resume": n_skipped_resume,
                "n_fovs_early_exit": n_fovs_early_exit,
                "n_fovs_failed": n_failed,
                "cellsift_first_active": cellsift_first_active,
                "cpu_workers_used": eff_cpu_workers_used,
                "n_labeled": n_labeled,
                "n_tables": n_tables,
                "n_cells_total": n_cells_total,
                "workflow_hash": wf_hash,
                "timings_s": {
                    "wall_s": dur,
                    **timings_acc,
                    "segment_measure_s": timings_acc["segment_s"] + timings_acc["measure_s"],
                },
                "throughput_fov_per_s": throughput,
                "peak_rss_mb": peak_rss_mb,
                "peak_vram_allocated_mb": vram_alloc_mb,
                "peak_vram_reserved_mb": vram_resv_mb,
                "failed_fovs_path": str(failed_path) if existing_failed_by_fov else None,
            }
        },
    )


def validate(
    pipeline: Mapping[str, Any],
    *,
    project: str | Path | None = None,
) -> list[str]:
    """Statically validate a pipeline; returns a list of errors (empty = OK).

    Checks: ``steps`` structure, unique dot-free ids, op existence, params
    against the op's pydantic model, input-reference resolution and type
    compatibility, required inputs, output declarations (names + relative
    paths), and acyclicity. Dry-runnable — nothing is executed.

    Parameters
    ----------
    pipeline : mapping
        Parsed pipeline JSON object.

    Returns
    -------
    list of str
        Validation errors; empty when the pipeline is valid.
    """
    errors: list[str] = []
    if not isinstance(pipeline, Mapping):
        return ["pipeline must be a JSON object"]
    if "workspace" in pipeline and not isinstance(pipeline["workspace"], str):
        errors.append("'workspace' must be a string path")
    if "project" in pipeline and not isinstance(pipeline["project"], str):
        errors.append("'project' must be a string path")

    from momia3.pipeline.plugins import load_external_plugins, verify_external_plugins_lock

    proj_root = Path(project).resolve() if project is not None else (
        Path(str(pipeline["project"])) if isinstance(pipeline.get("project"), str) else None
    )
    if is_dag_pipeline(pipeline):
        return _validate_dag_pipeline(pipeline, project=proj_root)
    load_external_plugins(proj_root if (proj_root is not None and proj_root.is_dir()) else None)
    errors.extend(verify_external_plugins_lock(pipeline))
    steps = pipeline.get("steps")
    if not isinstance(steps, list) or not steps:
        return errors + ["pipeline 'steps' must be a non-empty list"]

    ids: set[str] = set()
    specs: dict[str, OpSpec] = {}
    for i, step in enumerate(steps):
        where = f"steps[{i}]"
        if not isinstance(step, Mapping):
            errors.append(f"{where}: step must be an object")
            continue
        sid = step.get("id")
        if not isinstance(sid, str) or not sid:
            errors.append(f"{where}: 'id' must be a non-empty string")
            continue
        where = f"step {sid!r}"
        if "." in sid:
            errors.append(f"{where}: step ids must not contain '.'")
        if sid in ids:
            errors.append(f"{where}: duplicate step id")
        ids.add(sid)
        op_name = step.get("op")
        if not isinstance(op_name, str) or op_name not in REGISTRY:
            errors.append(
                f"{where}: unknown op {op_name!r}; "
                f"available: {sorted(REGISTRY)[:5]} ... ({len(REGISTRY)} total)"
            )
            continue
        spec = REGISTRY[op_name]
        specs[sid] = spec
        try:
            spec.params_model.model_validate(step.get("params", {}))
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                for e in exc.errors()
            )
            errors.append(f"{where}: params failed validation — {details}")
        inputs = step.get("inputs", {})
        if not isinstance(inputs, Mapping):
            errors.append(f"{where}: 'inputs' must be an object")
            inputs = {}
        for arg in inputs:
            if arg not in spec.inputs:
                errors.append(
                    f"{where}: unknown input {arg!r} for op {op_name!r} "
                    f"(declared: {sorted(spec.inputs)})"
                )
        for arg, kind in spec.inputs.items():
            if not kind.endswith("?") and arg not in inputs:
                errors.append(f"{where}: missing required input {arg!r}")
        outputs = step.get("outputs", {})
        if not isinstance(outputs, Mapping):
            errors.append(f"{where}: 'outputs' must be an object")
            continue
        for name, rel in outputs.items():
            if name not in spec.outputs:
                errors.append(
                    f"{where}: unknown output {name!r} for op {op_name!r} "
                    f"(declared: {sorted(spec.outputs)})"
                )
                continue
            rel_path = Path(str(rel))
            if rel_path.is_absolute() or ".." in rel_path.parts:
                errors.append(
                    f"{where}: output path for {name!r} must be workspace-relative "
                    f"without '..', got {rel!r}"
                )

    # Reference resolution + type compatibility (needs all specs first).
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        sid = step.get("id")
        op_name = step.get("op")
        if not isinstance(sid, str) or sid not in specs:
            continue
        spec = specs[sid]
        inputs = step.get("inputs", {})
        if not isinstance(inputs, Mapping):
            continue
        for arg, ref in inputs.items():
            if arg not in spec.inputs:
                continue
            try:
                producer, out_name = _split_ref(ref)
            except PipelineError as exc:
                errors.append(f"step {sid!r}: {exc}")
                continue
            if producer not in specs:
                errors.append(
                    f"step {sid!r}: input {arg!r} references unknown step {producer!r}"
                )
                continue
            producer_spec = specs[producer]
            if out_name not in producer_spec.outputs:
                errors.append(
                    f"step {sid!r}: step {producer!r} has no output {out_name!r} "
                    f"(declared: {sorted(producer_spec.outputs)})"
                )
                continue
            src_kind = producer_spec.outputs[out_name]
            dst_kind = spec.inputs[arg]
            if not _kinds_compatible(src_kind, dst_kind):
                errors.append(
                    f"step {sid!r}: type mismatch on input {arg!r}: "
                    f"{producer}.{out_name} is {src_kind!r}, expected {dst_kind!r}"
                )

    order, cyclic = _topo_order(_dependencies([s for s in steps if isinstance(s, Mapping)]))
    if cyclic:
        errors.append(f"dependency cycle detected involving: {sorted(cyclic)}")
    del order
    return errors


# ---------------------------------------------------------------------------
# artifact materialization / caching
# ---------------------------------------------------------------------------


def _resolve_out_paths(
    workspace: Path,
    step_id: str,
    spec: OpSpec,
    declared: Mapping[str, Any],
) -> dict[str, Path]:
    """Workspace-absolute path of every declared output of a step."""
    paths: dict[str, Path] = {}
    for name, kind in spec.outputs.items():
        if name in declared:
            rel = Path(str(declared[name]))
        else:
            rel = Path(step_id) / f"{name}{_DEFAULT_EXT.get(kind, '.bin')}"
        paths[name] = workspace / rel
    return paths


def _normalize_value(value: Any, kind: str) -> Any:
    """Canonical in-memory form of an output value."""
    if kind == "store":
        return Path(value)
    if kind in _TABLE_KINDS:
        if isinstance(value, pl.DataFrame):
            return value.to_arrow()
        if not isinstance(value, pa.Table):
            raise PipelineError(
                f"expected a table output, got {type(value).__name__}"
            )
        return value
    if kind == "array":
        return np.asarray(value)
    return value  # json / any


def _infer_channels(table: pa.Table) -> tuple[str, ...]:
    """Channel names of a cells table, inferred from intensity clusters.

    A column prefix only counts as a channel when the full
    ``{ch}_mean/max/min/std/p25/p75/integrated`` cluster is present, so
    scalar morphology columns such as ``curv_mean`` are not mistaken for
    channels.
    """
    names = set(table.column_names)
    channels: set[str] = set()
    for col in names:
        if not col.endswith("_mean"):
            continue
        ch = col[: -len("_mean")]
        if all(
            f"{ch}_{stat}" in names
            for stat in ("max", "min", "std", "p25", "p75", "integrated")
        ):
            channels.add(ch)
    return tuple(sorted(channels))


def _materialize(name: str, kind: str, value: Any, path: Path) -> None:
    """Write one step output to its workspace artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "store":
        if not Path(value).is_dir():
            raise PipelineError(
                f"store output {name!r} was not created at {value}"
            )
    elif kind == "table:cells":
        write_table(value, path, "cells", channels=_infer_channels(value))
    elif kind == "table:edges":
        write_table(value, path, "edges")
    elif kind == "table:tracks":
        write_table(value, path, "tracks")
    elif kind == "table:colonies":
        write_table(value, path, "colonies")
    elif kind == "table:colony_edges":
        write_table(value, path, "colony_edges")
    elif kind == "table":
        pq.write_table(value, str(path), compression="zstd")
    elif kind == "json":
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    elif kind == "array":
        with open(path, "wb") as fh:
            np.save(fh, value)
    else:
        raise PipelineError(f"cannot materialize output {name!r} of kind {kind!r}")


def _cache_store(
    cache: CacheStore,
    key: str,
    step_id: str,
    spec: OpSpec,
    params: BaseModel,
    upstream_keys: list[str],
    workspace: Path,
    out_paths: dict[str, Path],
    values: dict[str, Any],
) -> None:
    """Write a cache entry (manifest + blobs + provenance) for a computed step."""
    entry = cache.root / key
    blobs_dir = entry / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    manifest_outputs: dict[str, Any] = {}
    for name, kind in spec.outputs.items():
        rel = str(out_paths[name].relative_to(workspace))
        info: dict[str, Any] = {"kind": kind, "path": rel}
        if kind == "json":
            info["inline"] = values[name]
        elif kind == "store":
            pass  # stores are verified on disk at restore time
        else:
            blob_name = f"{name}{_DEFAULT_EXT.get(kind, '.bin')}"
            (blobs_dir / blob_name).write_bytes(out_paths[name].read_bytes())
            info["blob"] = blob_name
        manifest_outputs[name] = info
    manifest = {
        "step_id": step_id,
        "op": spec.name,
        "version": spec.version,
        "outputs": manifest_outputs,
    }
    cache.put(
        key,
        json.dumps(manifest, indent=2).encode("utf-8"),
        suffix=".json",
        provenance=make_provenance(spec.name, spec.version, params, upstream_keys),
    )


def _try_restore(
    cache: CacheStore,
    key: str,
    workspace: Path,
    spec: OpSpec,
) -> dict[str, Any] | None:
    """Restore a step's outputs from a cache entry; None on any miss."""
    try:
        manifest = json.loads(cache.get_bytes(key))
    except (KeyError, json.JSONDecodeError):
        return None
    entry = cache.root / key
    values: dict[str, Any] = {}
    for name, info in manifest.get("outputs", {}).items():
        kind = info["kind"]
        path = workspace / info["path"]
        if kind == "store":
            if not path.is_dir():
                return None
            for pattern in spec.verify:
                if not any(path.glob(pattern)):
                    logger.info(
                        "cache entry %s: store %s missing %r; treating as miss",
                        key[:12],
                        path,
                        pattern,
                    )
                    return None
            values[name] = path
        elif kind == "json":
            values[name] = info.get("inline")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(values[name], indent=2) + "\n", encoding="utf-8"
                )
        elif kind in _TABLE_KINDS or kind == "array":
            blob = entry / "blobs" / info.get("blob", "")
            if not blob.is_file():
                return None
            data = blob.read_bytes()
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            if kind in _TABLE_KINDS:
                values[name] = pq.read_table(io.BytesIO(data))
            else:
                values[name] = np.load(io.BytesIO(data))
        else:
            return None
    return values


def _write_step_provenance(
    workspace: Path,
    step_id: str,
    spec: OpSpec,
    params: BaseModel,
    upstream_keys: list[str],
    key: str,
    status: str,
    duration_s: float,
) -> None:
    """Human-readable per-step provenance copy under ``workspace/provenance/``."""
    record = make_provenance(spec.name, spec.version, params, upstream_keys)
    record.update(
        {"step_id": step_id, "cache_key": key, "status": status, "duration_s": duration_s}
    )
    prov_dir = workspace / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)
    (prov_dir / f"{step_id}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


def run(
    pipeline: Mapping[str, Any] | str | Path,
    workspace: str | Path | None = None,
    n_workers: int = 1,
    use_cache: bool = True,
    *,
    project: str | Path | None = None,
    resume: bool = False,
    chunk_size: int = 32,
    prefetch_workers: int = 4,
    cpu_workers: int = 8,
    cellsift_first: bool = True,
    cellsift_channel_map: Mapping[str, str | None] | str | None = None,
    fov_ids: Sequence[int] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Execute a pipeline in topological order.

    Parameters
    ----------
    pipeline : mapping or path
        Parsed pipeline object, or a path to a pipeline JSON file.
    workspace : str or pathlib.Path, optional
        Artifact root. Overrides the pipeline's ``workspace`` key; when
        both are absent, defaults to ``workspace/`` next to the pipeline
        file (or below the cwd for in-memory pipelines).
    n_workers : int
        Worker processes for frame/fov-sharded steps (1 = serial).
    use_cache : bool
        Honor and populate the content-addressed cache
        (``<workspace>/.momia3_cache/``).

    Returns
    -------
    RunResult
        Per-step records, aggregate stats and in-memory output values.

    Raises
    ------
    PipelineError
        On validation failures or step execution errors.
    """
    base_dir = Path.cwd()
    if isinstance(pipeline, (str, Path)):
        pipeline_path = Path(pipeline)
        pipeline = load_pipeline(pipeline_path)
        base_dir = pipeline_path.resolve().parent

    project_dir: Path | None = None
    if project is not None:
        project_dir = Path(project).resolve()
    elif pipeline.get("project"):
        project_dir = Path(str(pipeline["project"]))
        if not project_dir.is_absolute():
            project_dir = (base_dir / project_dir).resolve()

    parsed_cmap = parse_cellsift_channel_map(cellsift_channel_map)
    if parsed_cmap and is_dag_pipeline(pipeline):
        pipeline = _apply_cellsift_channel_map_to_pipeline(pipeline, parsed_cmap)

    errors = validate(pipeline, project=project_dir)
    if errors:
        raise PipelineError(errors)

    if is_dag_pipeline(pipeline):
        if project_dir is None:
            raise PipelineError(
                "DagWorkflow recipes require a momia3.Project (pass project=... or 'momia3 project run <proj> <recipe.json>')."
            )
        return _run_dag_on_project(
            pipeline,
            project_dir,
            n_workers=int(n_workers),
            cpu_workers=int(cpu_workers),
            cellsift_first=bool(cellsift_first),
            prefetch_workers=int(prefetch_workers),
            chunk_size=int(chunk_size),
            resume=bool(resume),
            fov_ids=fov_ids,
            progress_cb=progress_cb,
        )

    if workspace is not None:
        ws = Path(workspace).resolve()
    elif pipeline.get("workspace"):
        ws = Path(str(pipeline["workspace"]))
        if not ws.is_absolute():
            ws = (base_dir / ws).resolve()
    elif project_dir is not None:
        ws = project_dir
    else:
        ws = (base_dir / "workspace").resolve()
    ws.mkdir(parents=True, exist_ok=True)
    cache = CacheStore(ws / ".momia3_cache")

    steps = [s for s in pipeline["steps"] if isinstance(s, Mapping)]
    steps_by_id = {str(s["id"]): s for s in steps}
    order, _ = _topo_order(_dependencies(steps))

    values: dict[str, dict[str, Any]] = {}
    records: list[StepRecord] = []
    stats = {"computed": 0, "cached": 0}

    for sid in order:
        step = steps_by_id[sid]
        spec = REGISTRY[str(step["op"])]
        params = spec.params_model.model_validate(step.get("params", {}))
        declared_inputs = step.get("inputs", {})
        declared_outputs = step.get("outputs", {})

        input_values: dict[str, Any] = {}
        upstream_keys: list[str] = []
        for arg, ref in sorted(declared_inputs.items()):
            producer, out_name = _split_ref(ref)
            input_values[arg] = values[producer][out_name]
            producer_record = next(r for r in records if r.step_id == producer)
            upstream_keys.append(producer_record.cache_key)
        plugin_sha = spec.provenance.get("plugin_sha256", "")
        effective_version = f"{spec.version}+{plugin_sha[:12]}" if plugin_sha else spec.version
        key = cache_key(spec.name, effective_version, params, upstream_keys)

        out_paths = _resolve_out_paths(ws, sid, spec, declared_outputs)
        step_values: dict[str, Any] | None = None
        status = "computed"
        duration = 0.0
        if use_cache:
            step_values = _try_restore(cache, key, ws, spec)
        if step_values is not None:
            status = "cached"
        else:
            ctx = StepContext(
                step_id=sid,
                workspace=ws,
                outputs=out_paths,
                n_workers=max(1, int(n_workers)),
                cache=cache if use_cache else None,
                project_path=project_dir,
            )
            started = time.perf_counter()
            try:
                raw = spec.runner(input_values, params, ctx)
            except Exception as exc:
                raise PipelineError(
                    f"step {sid!r} (op {spec.name!r}) failed: {exc}"
                ) from exc
            duration = time.perf_counter() - started
            step_values = {}
            for name, kind in spec.outputs.items():
                if name not in raw:
                    raise PipelineError(
                        f"step {sid!r}: op {spec.name!r} did not return output {name!r}"
                    )
                value = _normalize_value(raw[name], kind)
                if kind == "store":
                    out_paths[name] = Path(value)  # runner chose the actual path
                _materialize(name, kind, value, out_paths[name])
                step_values[name] = value
            if use_cache:
                _cache_store(
                    cache, key, sid, spec, params, upstream_keys, ws, out_paths, step_values
                )
        stats[status] += 1
        _write_step_provenance(ws, sid, spec, params, upstream_keys, key, status, duration)
        values[sid] = step_values
        records.append(
            StepRecord(
                step_id=sid,
                op=spec.name,
                status=status,
                cache_key=key,
                duration_s=duration,
                outputs={n: str(p.relative_to(ws)) for n, p in out_paths.items()},
            )
        )
        logger.info("step %s (%s): %s", sid, spec.name, status)

    return RunResult(
        name=str(pipeline.get("name", "pipeline")),
        workspace=ws,
        steps=records,
        stats=stats,
        outputs=values,
    )
