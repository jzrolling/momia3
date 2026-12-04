# Historical `momia2` Workflow Taxonomy & Architectural Implications for `momia3`

> **Scope of survey:** Scan of `/Users/jzrolling/Desktop/Projects` covering **459** Jupyter notebooks (`.ipynb`, 1 read error), of which **208** reference `momia2` and **178** represent unique notebook contents after MD5 deduplication of source cells.
> **Date:** 2026-12-03

---

## 1. Quantitative Usage Landscape

Across the **178 unique notebooks**, the recurring technical building blocks highlight where real-world microbiology image analysis spends most of its effort:

### 1.1 Input Formats & Data Sources
| Extension / Source | Notebook Hits | Primary Role in Workflows |
|---|---:|---|
| `.tif` / `.tiff` | 109 | Single-FOV multichannel stacks, pre-projected tiles, crop thumbnails, ImageJ multilabel stacks |
| `.xlsx` / `.csv` | 87 | Sample reference tables, 96-well layouts, drug/MIC annotations, FISH probe barcode sheets, COG tables |
| `.npy` / `.npz` | 47 | Precomputed BaSiC flatfield arrays, pre-segmented masks, spectral unmixing matrices (`mosaicP.npy`), peak coordinates |
| `.ome.tif` | 18 | Automated HT microscopy exports (e.g., Nikon/MD plate acquisitions) |
| `.nd2` | 14 | Nikon multi-position / Z-stack / time-lapse raw files |
| `.lif` / `.czi` | 9 | Confocal multi-channel / viral / streptococcal microscopy |
| `.h5` | 1 | Auxiliary HDF5 / model/data storage |
| ImageJ ROIs (`roifile` / `read_roi`) | 45 | Manual ground-truth masks, valid-FOV inclusion gates, crop demo overlays, FISH/viral region extraction |

### 1.2 Most-Used `momia2` Symbols & Downstream Ecosystem
- **Core `momia2` symbols:** `mo.pickle_load` (93), `mo.pickle_save` (71), `mo.Patch` (65), `mo.utils.measure_along_strip` (38), `mo.utils.normalize_image` (31), `mo.plot.demograph` (27), `mo.segment.Patchifier` (25), `mo.utils.dual_bandpass` (24), `mo.utils.subtract_background` (22), `mo.utils.spline_approximation` (20), `mo.utils.simplify_polygon` (13), `mo.utils.rolling_ball_bg_subtraction` (12), `ImageLoader` (16 combined variants), `mo.utils.remove_outliers_batch` (7), `mo.segment.BinarizeLegend` (5), `mo.utils.measure_length` (5), `BaSiC` (3), `drift_corr_global` (3), `InShaDe` (3), `Unet` / `AttResUNet` (3).
- **External scientific stack:** `matplotlib` (177), `tifffile` (156), `skimage` (138), `seaborn` (116), `scipy` (112), `sklearn` (54), `umap` (46), `cv2` (39), `edt` (37), `tensorflow` / `keras` (31 / 19), `torch` (21), `dtw` (11), `aicsimageio` (7), `omnipose` (5), `plotly` (1).
- **Also prominent in inspected notebooks (via imports/utilities):** `joblib` (`Parallel`/`delayed`), `microfilm.microplot.microshow`, `pycombat`, `pacmap`, `hdbscan`, `magic`, `fastdtw`/`dtw`, `linear_sum_assignment` (Hungarian matching), `scipy.spatial.KDTree` / `cKDTree`.

---

## 2. The Eight Workflow Categories

While individual projects vary in organism, stain, and plate layout, nearly all 178 notebooks follow one (or a chained sequence) of **8 distinct workflow topologies**.

---

### Category 1: Core Single-Cell Segmentation & Multichannel Morphological Profiling

**Biological goal:** High-throughput extraction of per-cell morphology and fluorescence intensity distributions across strains, drugs, growth media, or osmotic/chemical perturbations (e.g., PMM, BCG/BCP, *Klebsiella pneumoniae*, *Staphylococcus aureus*, *Bacillus subtilis*, yeast).

**Canonical pipeline topology:**
1. **Discovery & metadata join setup:** Parse well/position tokens from filenames (`Well-A01_Pos-4`, `SampleID`, folder prefixes) and match against a master `.xlsx` layout.
2. **Preprocessing:** Apply precomputed BaSiC flatfield division, optional channel-to-channel drift correction (`drift_corr_global`), edge cropping, and background subtraction (`rolling_ball_bg_subtraction` / `dual_bandpass` / `subtract_background`).
3. **Segmentation / mask loading:** Load precomputed external masks (`*_seg.pk` from Omnipose/Cellpose, `*_seg.npy`) or run `Unet` / `BinarizeLegend` / `shape_index` + watershed.
4. **Object & geometry extraction (`mo.Patch`):** Initialize `Patch(image_dict=..., ref_channel=...)` -> `locate_particles()` -> `find_outline(...)` -> `extract_midlines(...)` -> `get_morphology_stats()` -> `get_intensity_stats()`.
5. **QC & domain-specific scalar enrichment:** Filter by length, width, area, `branched == 0`, or ImageJ `_valid.roi` spatial inclusion masks; compute specialized ratios such as peripheral outline vs. eroded cytoplasmic core fluorescence (`Halo_Core_Ratio = C0_outline_mean / C0_core_mean`) or parent chain vs. daughter cell pairs.
6. **Persist & batch-merge:** Drop heavy array columns (`$mask`, `$coords`, `$outline`, `$midlines`) when needed and serialize per-well/sample tables as `.pk` / `.csv`.

**Representative notebooks:**
- `GHDDI/20240923_Omnipose-momia.ipynb` (minimal standard end-to-end `Patch` profiling + demograph)
- `GHDDI/BCG_BCP/notebooks/20260831_FtsZ_BCG_momia.ipynb` (BaSiC + global drift correction + `Parallel` well batching + `InShaDe` contour descriptors)
- `SZU/XueLiu/SP_image_analysis/20240110_FinalOutput.ipynb` (*S. pneumoniae* dual-level `Patch` analysis for both chains and segmented individual cells + nucleoid masking)
- `SZU/KP_LC/20260428_Batch2_redo.ipynb` (`_valid.roi` gating, halo-to-core KDE peak normalization, Cliff's delta effect sizes)
- `HT_imaging/tutorial/tutorial_1.ipynb`, `HT_imaging/tutorial/tutorial_2.ipynb`, `SZU/XueLiu/20240727_momia2_tutorial_01.ipynb`

---

### Category 2: Subcellular Coordinate Mapping, Pulse-Chase & Demograph Analysis

**Biological goal:** Resolve intracellular spatial localization along the longitudinal cell axis or cell envelope — especially FtsZ ring positioning, peptidoglycan synthesis pulse-chase (HADA/NADA/TDL/RADA), nucleoid segregation, and electron-microscopy envelope thickness.

**Canonical pipeline topology:**
1. **Coordinate extraction:** Run Category 1 through `find_outline` and `extract_midlines`. For coccoid/near-round cells (e.g., *S. aureus*), override orientation perpendicularly to the FtsZ fluorescence principal axis (`get_perpendicular_angle`) before midline fitting.
2. **1D strip sampling:** Sample fluorescence along each cell's midline or closed outline using `mo.utils.measure_along_strip(..., width=3..7, mode='mean'|'max')`, generating 1D length-indexed signal vectors per channel.
3. **Subcellular structure quantification:**
   - **Septal / polar enrichment:** Smooth/sharpen 1D profiles, run `scipy.signal.find_peaks`, compute `peak_valley_ratio`, `asymmetry`, mid-cell septal ratio (`a1[:, 50:70].max(axis=1) / a1.mean(axis=1)`), or polar outgrowth estimation (`est_outgrowth`).
   - **Nucleoid morphometry:** Per-cell Otsu thresholding inside cell coordinates -> `regionprops_table` (nucleoid area, circularity, CV, skewness, centroid offset normalized by cell major axis).
4. **Demograph synthesis & stratified rate curves:** Sort cells by `length [um]`, assemble aligned demographs via `mo.plot.demograph(..., reorient=..., forced_reorientation=..., reorientation_sequence=...)`, bin cells into length quantiles, and compute positive-septum fractions with Wilson 95% confidence intervals.
5. **Non-light-microscopy extension (EM):** Extract orthogonal membrane intensity profiles across manually seeded EM contours (`optimize_curve_constrained`), align adjacent strip rows by subpixel phase correlation + L-BFGS regularization, and measure nanometer envelope thickness between peaks.

**Representative notebooks:**
- `NYC/Kyu_FtsZ/20260408_reanalysis.ipynb` (BaSiC fitting, FtsZ-perpendicular orientation, nucleoid + membrane + FtsZ multi-feature extraction, multi-condition demograph grids)
- `NYC/Kyu_FtsZ/manuscript/Junhao_update-202609/code_and_source_data/20260910_Bsu_HADApulseRevisit.ipynb` (TDL/FtsZ-GFP demographs + quantile length-binned Wilson CI septal localization curves + `microshow` thumbnails)
- `IMCAS/FISH_IMCAS/notebooks/20230606_msm_diffCarb_pulseChase.ipynb` (1D sharpening + asymmetric outgrowth estimation)
- `NCSC/Ken/20260508_RADA_analysis.ipynb` (multichannel HADA/NADA/RADA staining area and ratio dynamics)
- `NCSC/Rongfeng/20260122_EM_analysis.ipynb` (EM cell wall normal strip extraction and phase-correlation row alignment)

---

### Category 3: High-Throughput Phenotypic Profiling, Batch Normalization & Downstream ML

**Biological goal:** Treat large collections of segmented bacteria/yeast across 96-well chemical libraries (BCP) or arrayed CRISPRi genetic knockdowns as high-dimensional phenotypic vectors for mechanism-of-action (MoA) clustering, dose-trajectory comparison, and biomarker discovery.

**Canonical pipeline topology:**
1. **Feature table curation & QC:** Concatenate per-sample pickled DataFrames; drop out-of-focus fields (e.g., phase-contrast `std` below top-3 threshold), apply batch z-score/MAD outlier removal (`remove_outliers_batch`), and enforce cell count minima.
2. **Contour shape descriptor augmentation:** Append scale-invariant Fourier curvature descriptors (`InShaDe`, typically 32 harmonics) and/or custom contour geometry (`Fractal_dim`, `Mirror_symmetry`, `Roughness`, `Bending_energy`, `Angularity`).
3. **Sample/well aggregation or stratified sampling:** Either aggregate each condition/well into summary statistics (`MEAN`, `MEDIAN`, `STD`, `CV`, `IQR`, `IPR`, `SKEW` + pairwise channel correlations) or draw stratified subsamples (e.g., <= 5,000 cells/group).
4. **Batch-effect & control normalization:** Apply `pycombat` sequentially across imaging batch, sample plate, and date — or compute per-plate Robust Z-scores (`(x - median_DMSO) / (1.4826 * MAD_DMSO)`).
5. **Embedding, trajectory alignment & statistical inference:**
   - **Unsupervised manifold & clustering:** `StandardScaler`/`RobustScaler` -> optional `MAGIC` denoising -> `PCA` / `UMAP` / `PaCMAP` -> `HDBSCAN` / `DBSCAN` -> spatial enrichment on the neighborhood graph (`miniSAFE` against COG functional categories).
   - **Dose-response trajectories:** Build compound x concentration x UMAP/PC tensors, impute missing concentrations (`KNN`), compute pairwise **Dynamic Time Warping (`dtw`)** distances across dose trajectories, then hierarchically cluster (`clustermap`) or re-embed.
   - **Supervised models & effect size ranking:** Train `SupervisedVAE`, `RandomForestRegressor`, or `Lasso` feature selectors; rank discriminative features via `cohens_d` or Mann-Whitney U (`top_discrim`).
6. **Plate QC & publication figure synthesis:** 96-well spatial scatter heatmaps, BCP Z-score heatmaps, PCA dose-arrow trajectories, and paired box/strip/Cliff's-delta figures.

**Representative notebooks:**
- `GHDDI/20250121_scBatchNorm.ipynb` (`pycombat` single-cell batch normalization + 96-well QC spatial plots)
- `GHDDI/20250105_grouped_analysis2.ipynb` (`pycombat` + `MAGIC` + `PaCMAP` + PyTorch `SupervisedVAE` MoA latent space)
- `GHDDI/BCG_BCP/notebooks_archived/20250914_DTW_analysis.ipynb` (KNN imputation + DTW compound dose-trajectory similarity matrix + precomputed-metric UMAP)
- `GHDDI/KP/20260902/07_downstream.ipynb` (stratified cell atlas UMAP, `cohens_d` feature ranking, BCP Robust-Z heatmap, PCA dose trajectory arrows)
- `SZU/XueLiu/20241018_clustering.ipynb` (CRISPRi essential-gene `PaCMAP` + `HDBSCAN` + `miniSAFE` COG enrichment)
- `SZU/KP_LC/20260320_KP_morph_analysis.ipynb` (Numba-JIT advanced contour geometry + vector-shift morphospace plots)
- `IMCAS/YuBo_lab_collab/20251022_analysis.ipynb` (yeast morphology + KMeans-segmented nucleus features -> RF/Lasso regression to L-malate & residual sugar)

---

### Category 4: Computational Preprocessing — Illumination, Spectral Unmixing, Drift & Self-Supervised Denoising

**Biological goal:** Suppress optical artifacts (vignetting, channel bleed-through, inter-channel/Z-plane shift, shot noise) upstream of quantitative measurement in 3–5+ color fluorescence experiments.

**Canonical pipeline topology:**
- **Flatfield estimation:** Fit `BaSiC(get_darkfield=False)` per batch/channel across sampled FOVs and save `basic.npy`.
- **Mutual-information blind spectral unmixing (`masked_mosaic_picasso` / `mosaic_picasso_torch`):**
  1. Split multichannel images (with optional foreground masks) into small patches (`patch_size=32`), filter background patches, and subpixel-register channels (`drift_corr`).
  2. Iteratively optimize unmixing matrix `P` (via Powell/mutual-information minimization or PyTorch gradient descent) to minimize inter-channel mutual information / SSIM leakage.
  3. Apply `P` block-wise across full FOVs or large stitched canvases.
- **Self-supervised denoising prep & evaluation:** Crop clean foreground microcolony patches to train/evaluate Zero-Shot Noise2Noise (`ZSN2N`) / Noise2Fast (`N2F_net`).
- **Z-stack / channel alignment:** Compute cumulative inter-plane and inter-channel subpixel shifts (`drift_detection` / `phase_cross_correlation`), apply shifts, ratio-normalize bleed-through channels, and compute Z-Max projections.

**Representative notebooks:**
- `GHDDI/Untitled3.ipynb` (`masked_mosaic_picasso` training patch extraction + batch unmixing matrix estimation)
- `GHDDI/20241226_ZSN2N.ipynb` (microcolony foreground patch export for ZSN2N denoising)
- `HT_imaging/momia2-gui/momia2-gui/notebooks/FISH/3.20230527_FFPE_pilot.ipynb` (per-Z drift alignment + ratio unmixing + rolling ball + `microshow`)

---

### Category 5: Large-Area Tile Scan Stitching, Multiplexed FISH Puncta Decoding & Spatial Mapping

**Biological goal:** Survey centimeter-scale FFPE tissue sections or multi-cycle imaging runs to localize single bacterial RNA/FISH puncta, suppress autofluorescence, decode combinatorial color barcodes, and map species back onto tissue architecture.

**Canonical pipeline topology:**
1. **Tile acquisition -> projection -> stitching:** Z-max project tiles, divide by flatfields, extract nominal neighbor overlaps (`~3%`), compute pairwise edge shifts (`get_xydrift`), build a tile neighbor graph and propagate global canvas offsets via **BFS traversal**, then blend onto a full-resolution canvas with downsampled overview Pyramids.
2. **Macroscopic tissue gating:** Downsample DAPI/autofluorescence canvas (e.g. `0.05x`), threshold + close/fill holes to mask valid tissue regions.
3. **Tiled puncta detection & deduplication:** Run `Patchifier` across large tiles/canvases -> morphological `white_tophat` + `h_maxima` OR `-LoG` + `peak_local_max` -> convert local coordinates to global space -> deduplicate overlapping boundary detections with `KDTree.query_ball_point` (`merge_points_kdtree`).
4. **Spot-vs-donut local photometry:** Sample pixels in an inner circular aperture (`r <= 1.8 px`) and an outer annular background ring (`2 <= r <= 3 px`) per spot; filter SNR and normalize across fluorophore channels.
5. **Combinatorial barcode decoding:** Transform channel log-ratios with `UMAP` -> discover density clusters with `HDBSCAN` -> compute cluster centroids -> assign clusters to theoretical probe barcodes via **bipartite Hungarian matching (`scipy.optimize.linear_sum_assignment`)** -> plot spatial species maps and multi-scale inset figures (`microshow`).

**Representative notebooks:**
- `IMCAS/FISH_IMCAS/FFPE/20240916_FFPE_Mtb.ipynb` (tile overlap `get_xydrift` + `Tile` BFS graph stitching + multi-zoom ROI figure layout)
- `IMCAS/FISH_IMCAS/FFPE/20260315_dataAnalysis/20260315_fishAnalysis_T1.ipynb` (`Patchifier` + `white_tophat` + `h_maxima` + `KDTree` merge + Spot/Donut measurement + `UMAP` + `HDBSCAN` + `linear_sum_assignment` barcode decoding)
- `IMCAS/WangLiangLiangLab/20260213_lung.ipynb` (`mosaic_picasso_torch` + DAPI macro-mask + LoG peak detection)

---

### Category 6: Hierarchical Host-Pathogen / Subcellular Compartment Spatial Analysis

**Biological goal:** Quantify intracellular pathogen/viral factories or stress granules inside eukaryotic host cells — focusing on **hierarchical containment** (`Cell -> Inclusion Body -> Granule`), **nuclear proximity**, and **local cytoplasmic ring enrichment** across infection MOIs and time points.

**Canonical pipeline topology:**
1. **Common-grid harmonization & QC:** Read multi-channel `.nd2`/`.tif`, optionally block-average/nearest-neighbor resample FOVs of different pixel spacings to a common physical grid (`um/px`), exclude border cells and cells with insufficient cytoplasm (`cyt_area_um2 < 10`), and mask out invalid nuclei.
2. **Two-stage hysteresis object calling inside parent compartments:** Within each eligible host cytoplasm mask, compute MAD-scaled cytoplasmic baseline; seed & propagate primary objects (e.g., M2-1 Inclusion Bodies) via `ndimage.binary_propagation`, then within each primary object seed & grow nested secondary objects (e.g., PABP granules) using neighborhood-subtracted residual contrast.
3. **Hierarchical relational tables & sensitivity sweeps:** Construct linked entity tables (`cells`, `ib`, `ibag`, `field_calls`) enforcing strict foreign-key invariants (`ib_id -> cell_id`, `ibag_id -> ib_id`) and evaluate `loose` / `primary` / `strict` threshold tiers.
4. **Spatial microenvironment & distance metrics:**
   - Use `mo.Patch` (`momia_regions`) for per-object shape/intensity props.
   - Build `cKDTree` on each parent cell's valid nucleus boundary to measure exact `d_centroid_nucleus_um` and `d_edge_nucleus_um` (and proximal nuclear envelope curvature).
   - Construct distance-transform cytoplasmic shell rings (`0.35 < edt <= 1.70 um` outside object, excluding nuclei/other objects) to compute paired `log2` local enrichment vs. surrounding cytosol.
5. **Field-matched inference:** Field-level paired contrasts (IBAG+ vs. IBAG- within the same FOV), size-adjusted regressions, and field-resampling bootstrap confidence intervals.

**Representative notebooks:**
- `SMART/WuChaoLab/20261124.ipynb` (canonical multi-level hierarchy: Host Cell -> Nucleus -> IB -> IBAG -> RNA cytoplasmic ring -> field-matched bootstrap stats)
- `IMCAS/virus_imager/Flu/张磊/20240416_NS2GFP_pilot.ipynb` (Z-max + ImageJ ROI/DAPI nuclear mask partitioning of viral nuclear vs. cytosolic fraction)
- `IMCAS/virus_imager/LY_SNAIL_analysis/20250327_confocal_plot.ipynb` (multi-condition confocal dual-marker kinetic scatter gating)

---

### Category 7: Time-Lapse Single-Cell Tracking & Dynamic Visualization

**Biological goal:** Reconstruct single-cell lineages, division timings, and subcellular protein dynamics (e.g., divisome response under antibiotic treatment) across time-lapse stacks.

**Canonical pipeline topology:**
1. **Per-frame drift correction & segmentation:** Load serialized frame `Patch` sequences (`pos*_drift_corrected.pk`), maintain label masks and `regionprops` per frame `t`.
2. **Multi-channel transition scoring (`transition_matrix`):** Compute `(n1, n2, 7)` transition tensors encoding IoU, forward overlap fraction, reverse overlap fraction, Hu-moment correlation, normalized morphological feature similarity, diffusion-kernel centroid distance probability, and area symmetry ratio.
3. **Lineage linking:** Run `Tracker.link_cells()` to stitch mother-daughter lineages across frames.
4. **Annotated time-lapse export:** Render smoothed multichannel composites (`microshow`) with timestamps and condition labels per frame (`movies/*.png` / video).

**Representative notebooks:**
- `NYC/Kyu_FtsZ/20240616_tracking.ipynb` (7-channel transition matrix + `Tracker.link_cells()`)
- `NYC/Kyu_FtsZ/20260320_render_video.ipynb` (time-stamped multichannel frame export for division/drug dynamics)

---

### Category 8: Deep Learning Segmentation Training, Colony Plate Counting & Optical/Hardware R&D

**Biological goal:** Build custom segmentation models, macro-scale agar plate colony counters, and microscopy hardware utilities.

**Sub-patterns observed:**
1. **ImageJ-to-U-Net Human-in-the-Loop Training:** Convert ImageJ `_RoiSet.zip` into multi-target training stacks (`raw normalized`, `mask`, `edge`, `core EDT`, `outside background` via `roi2multilabel` / `roi2multilabelStack`) -> augment scale/rotation/gamma + `Patchifier` tiling -> train `mo.segment.unet.Unet` / `AttResUNet` -> predict on new data and export refined outlines back to `_RoiSet.zip`.
2. **Agar Plate Colony Counter (PySide6 Tool):** Draw rectangular/elliptical ROI wells on plate images -> HSV color thresholding or PyTorch U-Net shape-index + watershed -> count colonies per ROI overlay.
3. **Deep Autofocus Prototype:** Patchify Z-stacks, compute radial FFT power spectra profiles (`axial_profile_optimized`), or train `MobileNetV3Small` to regress focal Z-offset directly from raw patches.
4. **Geometry Algorithm R&D:** Test Voronoi / medial-axis / contour-cut centerline algorithms (`CenterlineGenerator`) and shape descriptor prototypes (`InShaDe`).

**Representative notebooks:**
- `SZU/XueLiu/KP_image_analysis/20240216_attResUnet.ipynb` (`roi2multilabelStack` -> augmentation -> `AttResUNet` -> ROI zip export)
- `SZU/XueLiu/Erica/20240109_Training.ipynb` (`roi2multilabel` -> `Unet` -> `Patch` verification)
- `HT_imaging/PlateScan/Untitled4.ipynb` (PySide6 ROI colony counter with CV HSV + U-Net watershed backends)
- `HT_imaging/Design_misc/20240720_autofocus.ipynb` (FFT radial power profile + `MobileNetV3Small` Z-offset regressor)
- `HT_imaging/momia2/assets/20260105_midline_optimization.ipynb`, `HT_imaging/Design_misc/20241019_InShaDe.ipynb`

---

## 3. Mapping to Current `momia3` & Strategic Gaps for Agentic Automation

| Workflow Category | Already in `momia3` | Key Gaps / High-Value Additions |
|---|---|---|
| **1. Core Single-Cell Profiling** | `io.py`, `Patch`/`Field`, `preprocess.py`, `segment.py`, `outline.py`, `midline.py`, `measure.py`, `features.py`, `steps.py` | Metadata layout joiner (filename regex + `.xlsx` plate maps), outlier QC step (`remove_outliers_batch`), multi-hierarchy (Chain -> Cell, Cell -> Halo/Core) preset templates |
| **2. Midline & Demograph Profiling** | `rod_frame.py`, `ops.measure` strip/profile ops | End-to-end **Demograph + Wilson-CI Length-Binning + Septal/Polar Peak Calling** operator & interactive result view |
| **3. HT Screening & Downstream Stats** | `schema.py` + `tables.py` (`cells.parquet`), partial `InShaDe`-adjacent contour metrics | **`ExperimentStore` Table & Metadata Layer**, condition aggregation, `pycombat` / DMSO Robust-Z normalization, UMAP/HDBSCAN, DTW dose trajectories, `cohens_d`/MWU stats, optional `InShaDe` parity |
| **4. Computational Preprocessing** | `basic_correction.py` (`vendor/basicpy_torch`), `drift_correct`, `wavelet_background` | Register **`basicpy_torch` flatfield fitting** as a clean DAG/CLI pipeline step; migrate **`masked_mosaic_picasso`** spectral unmixing & Z-stack inter-channel alignment |
| **5. Tile Scan & Spatial FISH** | `stitch/torch_stitch.py`, `localization.py`, `localization_steps.py` | Integrate tile-graph BFS stitching + StageMap GUI; Spot-vs-Donut local aperture quantification & Hungarian barcode decoder |
| **6. Host-Pathogen Hierarchy** | `Patch` / `Field` + `cKDTree` dependencies available in env | Relational **`parent_key` / `compartment`** modeling in `cells.parquet` + reusable spatial ring (`edt` shell) and nearest-nucleus distance ops |
| **7. Cell & Colony Tracking** | `ops/track.py` (`link_timelapse`, `refine_lineage`, `ctc_metrics`), `core/lineage.py` (`edges_to_nx`), `track.link` step | Backfill `track_id`/`parent_track`/`colony_id` directly into `cells.parquet`; **Colony / Microcolony tracking & lineage inheritance** (`colonies.parquet` or colony graph); GUI interactive lineage/track inspector |
| **8. External / Custom Ops** | `REGISTRY` (`to_mcp`, `to_json`), `DagWorkflow` JSON, `GuiPluginSpec` (UI-only) | **JSON-declared `external/plugin` Operator Loader** in `momia3.pipeline.registry` + workspace plugin sandbox so AI-synthesized operators plug straight into DAG/CLI/offline runner without updating the app |

---

## 4. Design Takeaways for Agentic `momia3`

1. **Design Online with AI, Execute Offline at Scale:** Interactive Agent sessions should compile validated parameters, schema bindings, and external plugin manifests into deterministic `Pipeline JSON` artifacts (`momia3.pipeline.engine`), runnable headlessly over thousands of FOVs via CLI/workers with content-addressed caching.
2. **Hot-Pluggable External Operator Layer (`external/plugin`):** Keep core `momia3.ops` stable and minimal; load workspace- or user-scoped JSON-declared custom operators dynamically into `REGISTRY` and the GUI DAG catalog with uniform `OpSpec` / Pydantic validation and provenance hashing.
3. **Unify `ExperimentStore` Across Images + Metadata + Relational Tables First:** Before adding AI-driven downstream analysis (UMAP, DTW, dose-response, stats), formalize how `ExperimentStore` owns and synchronizes `metadata`, `cells.parquet`, `edges.parquet`, `tracks.parquet`, and `colonies` under consistent relational keys (`fov_id`, `frame`, `cell_key`, `track_id`, `colony_id`).
4. **Cell + Colony Tracking as First-Class Citizens:** Both single-cell lineages (`edges.parquet` / `tracks.parquet`) and spatial microcolony lineage/grouping (`colony_id`, emergence, merging, fragmentation) must propagate back into `cells.parquet` and `ExperimentStore` views so downstream temporal and population analyses work seamlessly.
