# `momia3` Development TODO & Roadmap

> Last updated: 2026-12-16
> Context: Post-`momia3.Project`, Track B analytics, accelerated ops + progressive-disclosure UI tiers.

---

## Completed Foundation
- [x] **Multi-format Lazy IO & StageMap**: Default `.tif/.tiff/.ome.tif/.zarr` + optional `bioio` (`.nd2/.czi/.lif/...`), multi-scene selector, spatial/grid `StageMapWidget` with async thumbnails, and display-preserving FOV switching.
- [x] **Historical Workflow Audit**: Surveyed 208 `momia2` notebooks (178 unique) across 8 workflow families — see [momia2_historical_workflows_report.md](momia2_historical_workflows_report.md).
- [x] **`momia3.Project` Data Layer**: Relocatable read-only raw roots (`${RAW_ROOT}`), `fovs.parquet` metadata registry + external table join (`attach_metadata`), project-level `calibrations/` (`BaSiC`, `PICASSO`, `Drift/Tile`) with on-the-fly replay, Zstd-5 adaptive `uint16`/`uint32` compressed `labels` in `derived.zarr`, and atomic partitioned Parquet tables (`cells/`, `edges/`, `tracks/`, `custom/`).
- [x] **GUI `ProjectSidebar` Integration**: Dual-mode sidebar supporting both plain image folders (with one-click `Init Project`) and `.momia3` Projects (batch/well FOV tree, `[seg]` badge, `Raw / Calibrated` preview toggle, and automatic `Labels (Project)` overlay).

---

## P0 — Project Pipeline & CLI Integration (Completed)
- [x] **Wire `momia3.Project` into `pipeline.engine` & `StepContext`**:
  - `pipeline.json` supports `"project": "my_exp.momia3"` and `engine.run(..., project=...)` with `StepContext.project_path` / `ctx.open_project()`.
  - Registered Project-native steps (`project.open`, `project.segment_threshold`, `project.persist_tables`) that stream read-only raw FOVs -> replay calibrations in RAM -> write Zstd-5 compressed `labels` to `derived.zarr` -> persist per-FOV partitioned Parquet shards to `tables/`.
- [x] **CLI `momia3 project` Subcommands**:
  - `momia3 project create` (link read-only raw directory, register FOVs, attach optional `.csv`/`.xlsx` layout)
  - `momia3 project info [--json]` & `momia3 project verify` (check raw links, registered FOV files, labeled coverage, shard counts)
  - `momia3 project run <project_dir> <pipeline.json> --workers N` (headless resumable offline execution)
- [x] **GUI <-> Project Save-Back**:
  - `ProjectSidebar` (`save_labels_button`, `save_labels_to_project`, `save_pipeline_to_project`) + `MainShell.save_active_labels_to_project()` persist interactive label edits and DAG workflow JSONs directly back into the active `Project`.

---

## P1 — Cell Tracking, Colony Tracking & Relational Table Completeness (Completed)
- [x] **Decoupled & Optionally-Coupled Global MILP Tracking (`momia3.ops.track_global`)**:
  - Exact global flow-conservation MILP solver (`scipy.optimize.milp` / HiGHS) with pluggable `EdgeScorer` protocol (`GeometryGraphScorer` with 1-step k-NN neighborhood topology consistency and V-snapping-tolerant pole-aware division scoring).
  - Registered pipeline steps: `track.colonies`, `track.cells_global` (independent or optionally coupled with `colonies` + `colony_edges` advection prior), and `track.reconcile`.
- [x] **Tracking-to-Cells Reconciliation**:
  - Backfills `track_id`, `parent_track`, `generation`, `cell_age`, `birth_frame`, `division_frame`, `clonal_root_id`, and nullable `spatial_colony_id` directly onto `cells` tables (`reconcile_cells_tracking` / `track.reconcile`).
- [x] **Colony Tracking Data Model & Operators**:
  - Canonical `colonies.parquet` and `colony_edges.parquet` schemas (`continue`, `merge`, `split`, `gap`, `appear`, `disappear` + `(dx, dy, radial_scale)`), integrated into `Project` (`write_colonies`, `write_colony_edges`, `scan_colonies`, `scan_colony_edges`) and `pipeline.engine`.
  - Dual colony identities on `cells`: spatial physical microcolony (`spatial_colony_id`) and lineage-derived clonal root (`clonal_root_id`).
- [x] **Hierarchical / Multi-Compartment Object Support**:
  - Optional nullable `parent_key` (uint64) and `object_class` (utf8) columns supported in `cells_schema(include_hierarchy=True)` & `validate_cells()`, plus `assign_parent_objects()` in `momia3.ops.track_global` for arbitrary multi-level hierarchies (Chain -> Cell, Host Cell -> Nucleus -> IB -> IBAG).

---

## P2 — Hot-Pluggable `external/plugin` Operator Framework (Completed)
- [x] **JSON-Declared External Operator Loader** (`momia3.pipeline.plugins` / `registry.py`):
  - Load project-local (`<project>/plugins/<name>/`) and user-global (`~/.momia3/plugins/`) operators declared via `plugin.json` (`op`, `version`, `entrypoint`, `shard`, `inputs`/`outputs`, JSON-Schema `params`) + pure-Python `.py` runner.
  - Dynamically synthesize Pydantic parameter models so external ops share identical GUI DAG forms, cache hashing, `to_mcp()` export, and `ProcessPoolExecutor` offline sharding without updating the app.
  - Record `external_plugins` hashes in `pipeline.json` for strict offline reproducibility.

---

## P3 — High-Value Domain Operators & Downstream Non-Image Analytics
- [ ] **Remaining High-Priority Image / Geometry Ops from `momia2`**:
  - [x] Register `basicpy_torch` flatfield fitting as a `calibrate.basic` pipeline step.
  - [x] Migrate `masked_mosaic_picasso` (`calibrate.picasso`, blind MI/correlation spectral unmixing compatible with `Project.save_picasso_calibration`) & multi-channel `drift_corr_global` (`calibrate.drift_corr_global`, all-pairs globally consistent least-squares registration).
  - [x] Replace legacy `InShaDe` with vectorized multi-scale signed curvature spectrum (`characterize.curvature_shape_space` / `outline.curvature_shape_descriptors`) + contour geometry (`contour_roughness`, `bending_energy`, `mirror_symmetry`).
  - [x] **Inference/Reconstruction Split + Multi-Layer Labels + Two-Gate QC + A/B Cell Editor**: `segment.omnipose` `save_mode='fields'|'both'` (`int16 + scale` under `fov_N/fields/`) + CPU `segment.reconstruct` / `segment.reconstruct_store`; named `label_layers/<name>` with `manual_fix` isolation; CellProfiler-style `OpSpec` contracts (`persistence`, `requires_columns`, `provides_columns`, `channel_role`); `segmentation_gate` & `lineage_gate`; O(1) `label_edit` + `ROIVispyOverlay` selective contour projection.
  - [x] **GEMATRIA / `RodFrame` Standard Cell Coordinate Tensors + Track B Analytics + One-Click Static Plots**: Persisted `(N_cells, L, D)` tensors (`derived.zarr/fov_N/tensors/rod.<ch>`), `analytics.length_binned_localization` (Wilson 95% CI), `analytics.gematria_nmf`, `analytics.lineage_conservation`, `analytics.embed_pca_umap` (PCA + optional UMAP), `PLOT_REGISTRY` + `analytics.render_plots`, and GUI `ResultsPanel` checklist one-click export.
  - [x] **Accelerated Ops (`_fast_kernels`) + Family Consolidation + `core/advanced` UI Tiers**: Numba/FFT/optional-`cv2` accelerators for `convex_hull_object` (210×), `blur_effect` (51×), `find_boundaries` (43×), `denoise_tv` (10–15×), `threshold_li` (5.6×), `denoise_bilateral` (5.3×), `ridge_filter` (4.7×), `grey_morphology` (`decomposition="sequence"`, 3.5×); consolidated `threshold_segment` (13 methods), `denoise`, `edge_filter` (`canny`), `label_morphology`, `find_puncta` (`blob_log`/`blob_dog`); added `preprocess.deconvolve` (Biggs-Andrews FFT RL + Deconwolf `dw` CLI bridge), `segment.labels_to_mask`, `measure.image_qc`; `OpSpec.tier` (`core`/`advanced`) progressive disclosure in GUI DAG browser & MCP `search_ops`.
  - [x] Add **Spot-vs-Donut** local aperture photometry (`characterize.spot_vs_donut`) + Hungarian round-linking & barcode decoding (`characterize.decode_barcodes`) for FISH / puncta workflows, plus unified `segment.ai_segment` (Omnipose-Lite + Probability U-Net/DINO-Omni) and GUI one-click Omnipose weight downloader (`Tools → Download Omnipose Weights…`).
- [x] **Non-Image Tabular Analytics & Plate-Map Metadata Layer (built on `Project.scan_cells(with_fov_meta=True)`)**:
  - User-configurable filename parser (`FilenameRule`: presets / human-friendly `{batch}_{plate}_{well}_Pos{pos}` token templates / custom regex) + multi-format 96/384-well plate mapper (`load_plate_map`: tidy CSV/XLSX, 2D plate matrix melting, declarative range rules) + `Project.attach_plate_map()` with match coverage diagnostics.
  - Screening statistics (`momia3.analytics.screening` + `analytics.*` steps): `remove_outliers_batch` (MAD/IQR/Z-score), `aggregate_by_group` (`MEAN/MEDIAN/STD/IQR/CV/SKEW`), `normalize_batch` (DMSO Robust MAD Z-score, Z-score, log2 fold-change, pure-NumPy Empirical Bayes ComBat), Numba `dose_trajectory_dtw`, and `rank_effect_sizes` (`Cohen's d`, `Cliff's delta`, Mann-Whitney U + BH-FDR).

---

## P4 — Agent-Native GUI, Harness Engineering & Microscope Tile-Scan Co-Adaptation
- [ ] **Embedded Agent Harness Engineering (`momia3.agent.harness` / `context` / `tools`)**:
  - **Transactional Edit-Evaluate-Rollback Loop**: Inject automatic Before/After QC Delta (`n_objects`, `clumps`, `fg_fraction`, `maskqc.segmentation_gate`) into `run_and_evaluate`; maintain a `best_checkpoint` DAG snapshot in `AgentSession` with regression warnings and one-click rollback when an edit degrades QC or hits `max_turns`.
  - **Context Compression & Loop Guard**: Fold stale historical tool JSON payloads into 1-line summaries plus a rolling `Tried-Params` table; add duplicate `(tool_name, args)` and consecutive validation-error circuit breakers with targeted self-healing prompts.
  - **On-Demand Vision & Provider Resilience**: Attach high-res ROI snapshots only on initial diagnosis or post-mutation visual change (skip redundant images on pure param tweaks/queries); add malformed tool-call JSON repair and text-only fallback for non-VLM models.
  - **Multi-ROI Cross-Check Gate**: Add `verify_multi_roi=True` to `run_and_evaluate` (and pre-compile gate) sampling 2–3 representative regions (sparse/dense/edge or multi-FOV) with `measure.image_qc` + `segmentation_gate` to prevent single-ROI overfitting.
  - **Domain-Split Toolsets**: Keep `image_dag` lean; add on-demand `analytics` toolset (Track B PCA/UMAP/localization/plots) and confirmation-gated `submit_batch_job` / `check_job_status` tools wrapping `controller.submit_job`.
  - **Offline Deterministic Eval Harness (`benchmarks/agent_eval/`)**: 6–8 reproducible microscopy failure scenarios (inverted polarity, unsplit clumps, upstream over-blur root-cause, broken DAG template, multi-channel puncta wiring, defocused/low-contrast frame) with JSONL trace replay and automated metrics (`Two-Gate PASS rate`, `Avg Turns`, `Tool Error Rate`, `Token/Latency`).
- [ ] **Constrained In-App Agent + `GuiActionController` + MCP Bridge**:
  - Let students describe their organism/assay -> Agent inspects `Project.summary()`, proposes a recipe/parameter preset, runs live ROI/FOV verification in GUI, optionally synthesizes a project-local `external/plugin`, and compiles a deterministic `pipeline.json` for offline batch execution.
  - Optional MCP server wrapping `registry.to_mcp()` + `Project` inspection tools.
- [ ] **Tile Scan Stitching & Microscope Co-Adaptation (Dual-Track: Lightweight Built-in + ASHLAR Plugin)**:
  - **Lightweight built-in (`momia3.stitch.torch_stitch`)**: Retain as the zero-JVM fast/lightweight stitcher; remove forced 0.5–99.5% percentile rescaling in `_write_pyramid`, preserve real `PhysicalSizeX/Y`, reuse solved tile positions across channels, apply `max_shift_um` filtering + Project BaSiC `(C, H, W)` tensors, and connect `calibrations/alignment/tile_layout.parquet` with `StageMapWidget` live tile-scan navigation.
  - **ASHLAR P2 External Plugin (`stitch.ashlar`)**: Wrap full ASHLAR (multi-cycle `LayerAligner`, outlier regression, streaming tiled OME-TIFF output) as an external P2 plugin supporting isolated `ashlar` CLI/env execution (avoiding `python-bioformats`/`python-javabridge`/JVM dependency conflicts in core) and automatic Project BaSiC `--ffp`/`--dfp` export.
