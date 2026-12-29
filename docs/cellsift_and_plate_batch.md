# CellSift v5 质量筛选与高通量多孔板批处理

本文档说明 `momia3` 中 CellSift v5 质量评估算子、多文件分通道零拷贝项目注册、96/384 孔板批处理加速以及 GUI 多孔板与 Patch 热图检查器的标准用法。

## 1. 统一 GUI 启动与环境配置

### 统一启动命令

`momia3` 提供统一的桌面工作台入口，可直接打开空工作区、单张图像、图像目录或 `.momia3` 项目目录：

```bash
momia3 gui
momia3 gui /path/to/plate_project.momia3
```

加载万级 FOV 多孔板项目时，左侧项目树按 `Plate -> Well -> FOV` 惰性展开，启动时不预读单视野图像，可结合顶栏 `Plate Map` 直接导航。

### 核心安装与 CUDA 版 PyTorch 配置

`momia3` 核心包与 GUI 基础安装不强制依赖 PyTorch，未安装 `torch` 时 `segment.cellsift_filter` 会在算子目录中降级标记为不可用，不影响其余无头或桌面功能：

```bash
pip install -e .
pip install -e ".[gui]"
```

如需在 NVIDIA GPU 上启用 CellSift v5 加速推理与批量处理，请在目标 Python/Conda 环境中安装与本机 CUDA 驱动匹配的 PyTorch（示例为 CUDA 12.6，可按本机驱动替换为对应 wheel 索引）：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CellSift 推理默认自动选择可用设备（`device=None` 时优先 `cuda`，其次 `mps`，否则回退 `cpu`）。CUDA 环境下默认开启 FP16 autocast（`half=True`）及 GPU 向量化预处理；无 GPU 时自动回退到 CPU 路径。

## 2. CellSift v5 权重解析优先级

权重文件（约 130 MB）不随仓库分发。`momia3.models.cellsift.weights.resolve_cellsift_weights` 按以下优先级解析本地 `.pth` 权重：

1. 显式传入的 `weights_path` 参数（支持指向具体 `.pth` 文件，或包含 `cellsift_v5_trained.pth` 的目录）；
2. 环境变量 `MOMIA3_CELLSIFT_WEIGHTS`（文件或目录路径）；
3. 默认本地缓存路径 `~/.momia3/models/cellsift_v5_trained.pth`。

可通过无加载检查函数确认权重是否就绪：

```python
from momia3.models.cellsift.weights import inspect_cellsift_weights

print(inspect_cellsift_weights())
```

若三处均未找到权重，算子会抛出包含排查路径与环境变量提示的 `FileNotFoundError`。

## 3. 多文件分通道零拷贝注册与高通量批处理

### 多文件分通道零拷贝注册与 `zeiss_ht_block_well` 预设

对于每个通道保存为独立 `.tif` 文件的高通量采集目录（如 `*_C00(Bright)_M0000_ORG.tif`、`*_C01(AF594)_M0000_ORG.tif`、`*_C02(DAPI)_M0000_ORG.tif`），可使用 `Project.register_multichannel_fovs` 将同一视野的多通道文件聚合为 `tables/fovs.parquet` 中的一条虚拟多通道记录（`channel_uris` JSON 字段），按需读取而不复制原始像素：

```python
from pathlib import Path
from momia3.project import Project

raw_root = Path("/path/to/raw_plates")
proj = Project.create(
    Path("/path/to/screen.momia3"),
    pixel_microns=0.065,
    raw_roots={"RAW_ROOT": raw_root},
)
fovs, skipped = proj.register_multichannel_fovs(
    raw_root,
    required_channels=("Bright", "AF594", "DAPI"),
    channel_order=("Bright", "AF594", "DAPI"),
    channel_roles={
        "Bright": "brightfield",
        "AF594": "fluorescence",
        "DAPI": "fluorescence",
    },
    filename_rule="zeiss_ht_block_well",
    plate_format="96-well",
)
```

注册阶段的工程保障：

- 坏文件隔离：0 字节文件、缺失必需通道、无法匹配通道正则或头部损坏的文件会记录到 `tables/skipped_fovs.csv`，不会中断整批注册。
- 96 孔转置子扫描解析（`zeiss_ht_block_well`）：针对 Zeiss HT 将 96 孔板拆分为 3 个 4×8 转置子扫描的命名方式，自动将 `row1-4`/`rowA-D`（列偏移 0）、`row5-8`（列偏移 +4）、`row9-12`（列偏移 +8）与局部孔位 `[A-D][1-8]` 映射回物理 96 孔坐标 `A01`–`H12`（其中局部字母 `A..D` 对应块内 4 列，局部数字 `1..8` 对应物理行 `A..H`，例如 `("row5-8", "B3") -> "C06"`）。
- 多板目录消歧：当不同板目录（如 `#4`、`#5`）内出现重名或误命名的文件前缀时，依据父级 `#N` 目录（`plate_dir`）区分 `plate_id`，避免跨板孔位碰撞。

注册与批处理完成后，可直接通过无头接口查询板/孔聚合统计与孔内视野：

```python
plates = proj.list_plates()
well_df = proj.well_summary(plate_id="plate7")
fov_df = proj.fovs_in_well("plate7", "C06")
```

### 高通量加速批处理 CLI

`momia3 project run` 对包含 `segment.cellsift_filter` 门控节点的 DAG 流程默认启用 CellSift-first GPU/CPU 解耦加速：异步线程预读 TIFF，GPU 端优先批量跑完 CellSift 评分；全视野无通过 Patch 时直接早退跳过分割与测量；通过视野仅对通过区域 ROI 执行分割并派发至无 PyTorch 导入的 CPU 进程池，同时主线程流式写入 Zarr 与分块 Parquet。

标准 3 通道批处理与断点续跑示例：

```bash
momia3 project run /path/to/screen.momia3 workflow_cellsift.json \
  --cpu-workers 8 \
  --chunk-size 32 \
  --prefetch 4 \
  --resume
```

常用参数说明：

- `--cpu-workers N`（默认 `8`）：CellSift-first 解耦模式下用于分割与测量的 CPU 进程数。
- `--resume`：跳过 `qc_status == "done"` 的已完成 FOV，支持中断后断点续跑。
- `--no-cellsift-first`：关闭 CellSift-first 早退与 GPU/CPU 解耦，按标准单线程顺序逐节点执行。
- `--cellsift-channels`：显式指定 CellSift 语义通道映射（支持 `key=val` 逗号分隔或 JSON 对象；键名支持 `bright`/`phase`/`bf`、`nilered`/`membrane`/`af594`、`dapi`/`dna`；值设为 `None`/`none` 表示该可选通道置零填充）。

不同通道数项目的 `--cellsift-channels` 示例：

```bash
# <3 通道（仅相差/明场，缺失的膜染色与核染色自动零填充）
momia3 project run /path/to/phase_only.momia3 workflow.json \
  --cpu-workers 8 --resume \
  --cellsift-channels "bright=Phase,nilered=None,dapi=None"

# <3 通道（明场 + 膜染色，无 DAPI）
momia3 project run /path/to/two_ch.momia3 workflow.json \
  --cpu-workers 8 --resume \
  --cellsift-channels "bright=Phase,nilered=FM464,dapi=None"

# >3 通道（5 通道数据仅映射 3 路语义通道给 CellSift，其余通道原样保留给下游测量）
momia3 project run /path/to/five_ch.momia3 workflow.json \
  --cpu-workers 8 --resume \
  --cellsift-channels "bright=Phase,nilered=AF594,dapi=DAPI"
```

## 4. GUI 交互入口与 `segment.cellsift_filter` 算子

### `Plate Map` 多孔板四级钻取

打开包含孔位元数据（`well_id` / `well`）的 `.momia3` 项目后，点击顶栏 `Plate Map` 按钮（多板项目自动显示板数提示，如 `Plate Map (12 plates)`），打开非模态 `PlateViewerDialog`：

- 自动识别 96 孔（8×12）或 384 孔（16×24）版式，直接基于 `Project.well_summary()` 与 `Project.fovs_in_well()` 渲染，不重扫原始磁盘目录。
- 支持按 5 项孔级指标切换着色：`cellsift_mean_score`（均值越低越好）、`cellsift_high_frac`、`cellsift_pass_frac`、`cellsift_n_cells_kept`、`cellsift_n_cells_raw`。
- 四级交互钻取：`Plate`（切换板）-> `Well`（点击孔查看孔内 FOV 列表与统计）-> `FOV`（双击或点击加载至主视窗画布）-> `CellSift Patch Heatmap`（一键打开当前视野的 Patch 质量热图）。

### `Open Patch Heatmap` 检查器

入口位于右侧检查器 `Analyze` 标签页顶部的 `Open Patch Heatmap` 按钮，也可从 `PlateViewerDialog` 直接钻取进入。若当前画布尚未执行 CellSift 评分，打开时会自动触发评分并展示非模态 `CellSiftPatchInspector`：

- 224×224 Patch 热图与四联图：主图以绿（`HIGH`）/ 黄（`MID`）/ 红（`LOW`）叠加展示缺陷分值，点击任意 Patch 在右侧查看 4 通道裁切（`Bright`、`AF594`、`DAPI`、`Edge`；单通道数据自动降级为 `Bright` + `Edge`），并支持定位到主画布。
- 实时阈值调优：通过 `HIGH <`（`threshold_high`，默认 `0.30`）与 `LOW >=`（`threshold_low`，默认 `0.60`）滑块/微调框在内存中即时重算分级与通过率，不重跑神经网络推理。
- 回写工作流：点击 `Apply Thresholds to Workflow` 将当前调定的 `threshold_high` 与 `threshold_low` 回写至活动 Workflow DAG 的 `segment.cellsift_filter` 节点。
- 通道映射重评：顶部通道映射栏（`Bright/Phase`、`Membrane/AF594`、`DNA/DAPI`）支持在 `<3` 通道零填充与 `>3` 通道选择性映射之间切换，点击 `Re-score` 重新评分。
- 显式导出 Patch：点击 `Export Patches...` 后由用户显式选择目录，仅按需导出所选或筛选后的 224×224 Patch PNG 及 CSV 清单，避免隐式产生磁盘冗余文件。

### `segment.cellsift_filter` 算子入口

`segment.cellsift_filter` 注册在 `core` 算子层，可在 Workflow DAG、Pipeline JSON、CLI 与 Python API 中统一调用：

```bash
momia3 describe segment.cellsift_filter
```

- 输入端口：`image`（必需，明场/相差，映射至网络 G 通道），可选 `labels`（上游分割标签）、`nilered`（膜染色/AF594，映射至 R 通道）、`dapi`（核染色/DAPI，映射至 B 通道）。缺失的可选荧光通道自动零填充，第 4 通道由网络侧实时计算 Laplacian 边缘图。
- 输出端口：`labels`（过滤后实例标签；未提供输入 `labels` 时为 Patch 通过二值掩膜）、`qc_table`（单细胞或单 Patch 质控表，提供 `cellsift_score`、`cellsift_tier`、`cellsift_accepted`）、`score_map`（逐像素连续缺陷分热图）、`summary`（视野级汇总统计）。
- 核心参数：`threshold_high`（默认 `0.30`）、`threshold_low`（默认 `0.60`）、`filter_mode`（`keep_high` / `keep_high_mid` / `score_only`）、`cell_assign_mode`（`centroid` / `overlap_mean`）、`patch_size`（默认 `224`）、`cover_edges`（默认 `True`）、`enable_bouncer`（默认 `False`）、`batch_size`（默认 `128`）、`device`、`half`、`weights_path`。

Python 无头调用示例：

```python
from momia3.ops.cellsift import CellSiftParams, cellsift_filter

params = CellSiftParams(
    threshold_high=0.30,
    threshold_low=0.60,
    filter_mode="keep_high_mid",
    cell_assign_mode="centroid",
)
result = cellsift_filter(
    image=bright,
    labels=raw_labels,
    nilered=af594,
    dapi=dapi,
    params=params,
)
filtered_labels = result.labels
qc_table = result.qc_table
score_map = result.score_map
```
