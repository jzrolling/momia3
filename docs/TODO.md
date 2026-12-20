# `momia3` Development TODO & Roadmap

> Last updated: 2026-12-18
> Status: **P0–P3 Core Engine, Domain Ops, Tracking, Plate-Map & Screening Analytics Complete.** Active focus shifts to Agent Harness Engineering, GUI Workflow Polish, and Tile-Scan Stitching.

---

## Active Roadmap (What's Next)

### 1. Embedded Agent Harness Engineering (`momia3.agent`)
- [ ] **P0 Transactional Edit-Evaluate-Rollback Loop**:
  - Inject automatic Before/After QC Delta (`n_objects`, `clumps`, `fg_fraction`, `maskqc.segmentation_gate`) into `run_and_evaluate`.
  - Maintain a `best_checkpoint` DAG snapshot in `AgentSession` with regression warnings and automatic/one-click rollback when an edit degrades QC or hits `max_turns`.
- [ ] **P0 Context Compression & Loop Guard**:
  - Fold stale historical tool JSON payloads into 1-line summaries plus a rolling `Tried-Params` table.
  - Add duplicate `(tool_name, args)` and consecutive Pydantic validation-error circuit breakers with targeted self-healing prompts.
- [ ] **P1 Multi-ROI Cross-Check Gate & Domain-Split Toolsets**:
  - Add `verify_multi_roi=True` to `run_and_evaluate` (and pre-compile gate) sampling 2–3 representative regions (sparse/dense/edge or multi-FOV) with `measure.image_qc` + `segmentation_gate` to prevent single-ROI overfitting.
  - Add on-demand `analytics` toolset (Track B + P3 screening) and confirmation-gated `submit_batch_job` / `check_job_status` tools wrapping `controller.submit_job`.
  - On-demand vision attachment (skip redundant high-res snapshots on pure parameter tweaks/queries) + malformed tool-call JSON recovery.
- [ ] **P2 Offline Deterministic Eval Harness (`benchmarks/agent_eval/`)**:
  - 6–8 reproducible microscopy failure scenarios (inverted polarity, unsplit clumps, upstream over-blur root-cause, broken DAG template, multi-channel puncta wiring, defocused/low-contrast frame).
  - Dual runner: zero-cost scripted CI mode + live multi-model comparison mode (`DeepSeek · Flash`, `DeepSeek · V4 Pro`, `Gemini · 2.5 Flash`, local `Qwen-VL`) outputting JSONL traces and `Pass Rate / Avg Turns / Tool Error Rate / Latency`.

### 2. GUI Workflow & Interactive Polish
- [ ] **GUI Plate-Map & Filename Mapper Dialog**: Visual wrapper around `momia3.analytics.plate_map` (`FilenameRule` template preview + CSV/XLSX/2D matrix/range loader + live match-coverage table) directly inside `ProjectSidebar`.
- [ ] **GUI Screening & Calibration Wizards**: Interactive dialogs for `calibrate.picasso` (multi-channel unmixing fit & save to Project) and `analytics.rank_effect_sizes` / `normalize_batch` (plus optional volcano / 96-well plate heatmap presets in `ResultsPanel`).

### 3. Tile Scan Stitching & Microscope Co-Adaptation (Dual-Track, Deferred)
- [ ] **Lightweight Built-in (`momia3.stitch.torch_stitch`)**:
  - Remove forced 0.5–99.5% percentile rescaling in `_write_pyramid`, preserve real `PhysicalSizeX/Y`, reuse solved tile positions across channels, apply `max_shift_um` filtering + Project BaSiC `(C, H, W)` tensors, and connect `calibrations/alignment/tile_layout.parquet` with `StageMapWidget` live tile-scan navigation.
- [ ] **ASHLAR P2 External Plugin (`stitch.ashlar`)**:
  - Wrap full ASHLAR (multi-cycle `LayerAligner`, outlier regression, streaming tiled OME-TIFF output) as an isolated external plugin (avoiding JVM/`python-javabridge` conflicts in core) with automatic Project BaSiC `--ffp`/`--dfp` export.

### 4. Packaging, Remote Deployment & Onboarding
- [ ] **Clean Install Matrix & Student Onboarding Guide**: Document one-line `uv` / `pip` installation across `[gui]`, `[cv]`, `[inference]` + `momia3 models download bact_phase_omnitorch_0` + quickstart recipes.

---

## Completed Milestones (P0 – P3)

### Foundation & `momia3.Project` (P0)
- [x] **Multi-format Lazy IO & StageMap**: `.tif/.tiff/.ome.tif/.zarr` + optional `bioio` (`.nd2/.czi/.lif/...`), multi-scene selector, spatial/grid `StageMapWidget`, display-preserving FOV switching.
- [x] **Historical Workflow Audit**: Surveyed 208 `momia2` notebooks (178 unique) across 8 workflow families — see [momia2_historical_workflows_report.md](momia2_historical_workflows_report.md).
- [x] **`momia3.Project` Data Layer & CLI**: Relocatable read-only raw roots (`${RAW_ROOT}`), `fovs.parquet` registry, `calibrations/` (`BaSiC`, `PICASSO`, `Drift/Tile`) with on-the-fly replay, Zstd-5 `derived.zarr`, partitioned Parquet tables, `momia3 project create/info/verify/run`, `DagWorkflow` JSON batch execution, and GUI save-back.

### Tracking & Relational Tables (P1)
- [x] **Global MILP Cell & Colony Tracking (`momia3.ops.track_global`)**: HiGHS flow-conservation MILP solver with `GeometryGraphScorer`, `track.colonies`, `track.cells_global`, `track.reconcile` (backfilling `track_id`, `parent_track`, `generation`, `cell_age`, `clonal_root_id`, `spatial_colony_id`), and hierarchical `parent_key` / `object_class` support.

### External Plugin Framework (P2)
- [x] **JSON-Declared Hot-Pluggable Operators (`momia3.pipeline.plugins`)**: Project-local and user-global `plugin.json` loader synthesizing Pydantic schemas, DAG nodes, MCP exports, cache hashes, and provenance tracking.

### Domain Operators, Performance & Analytics (P3 — Completed)
- [x] **Calibration & Multi-Channel**: `calibrate.basic` (`basicpy_torch` + GUI `FitBasicDialog`), `calibrate.picasso` (`masked_mosaic_picasso` blind MI/correlation spectral unmixing), `calibrate.drift_corr_global` (all-pairs globally consistent least-squares registration).
- [x] **Accelerated Ops & Consolidated Families (`_fast_kernels.py`)**: Numba/FFT/optional-`cv2` accelerators (`convex_hull_object` 210×, `blur_effect` 51×, `find_boundaries` 43×, `denoise_tv` 10–15×, `threshold_li` 5.6×, `denoise_bilateral` 5.3×, `ridge_filter` 4.7×, `grey_morphology` 3.5×); consolidated `threshold_segment` (13 methods), `denoise`, `edge_filter` (`canny`), `label_morphology`, `find_puncta` (`blob_log`/`blob_dog`); added `preprocess.deconvolve` (Biggs-Andrews FFT RL + Deconwolf `dw` CLI), `segment.labels_to_mask`, `measure.image_qc`; `OpSpec.tier` (`core`/`advanced`) progressive disclosure in GUI & MCP `search_ops`.
- [x] **Segmentation, Geometry, FISH & AI Models**: Inference/reconstruction split (`int16 + scale` fields + CPU `segment.reconstruct`), named `label_layers/<name>` with `manual_fix` isolation, Two-Gate QC (`segmentation_gate`, `lineage_gate`), A-primary/B-assist single-cell editor (`label_edit`), vectorized curvature shape spectrum (InShaDe replacement), `characterize.spot_vs_donut` + `characterize.decode_barcodes` (Hungarian), unified `segment.ai_segment` (Omnipose-Lite + Probability U-Net/DINO-Omni), automatic Omnipose weight downloader (`momia3 models download` + GUI `Tools → Download Omnipose Weights…`).
- [x] **Downstream Analytics (Track B + Screening + Plate-Map)**: `RodFrame` Zarr tensors, `length_binned_localization` (Wilson 95% CI), `gematria_nmf`, `lineage_conservation`, `embed_pca_umap`, `PLOT_REGISTRY` + one-click static plots (`ResultsPanel`); user-configurable `plate_map.py` (`FilenameRule` presets/templates/regex + tidy/2D-matrix/range layouts + `Project.attach_plate_map`); `screening.py` (`remove_outliers_batch`, `aggregate_by_group`, `normalize_batch` with DMSO MAD-Z & Empirical Bayes ComBat, Numba `dose_trajectory_dtw`, `rank_effect_sizes` with Cohen's *d*, Cliff's *delta*, MWU + BH-FDR).

### Copilot & Workstation GUI Polish (Completed)
- [x] **DeepSeek V4 & API Security**: Updated defaults to `deepseek-flash` / `deepseek-v4-pro` (`https://api.deepseek.com`) with `reasoning_content` passback; Gemini key moved to `x-goog-api-key` header; `redact_secrets` across all errors; masked session-RAM / macOS Keychain key input + raw-key disk-write guard + `Test Connection`.
- [x] **Multilingual Rich Copilot & Workstation UX**: IME-safe multilingual prompt input + Markdown-to-HTML streaming chat cards; main viewport one-click **`Center`** button (`R` / `Cmd+0`); independent pop-out/dock-back floating windows for **Inspector Tools** and **Copilot**.
