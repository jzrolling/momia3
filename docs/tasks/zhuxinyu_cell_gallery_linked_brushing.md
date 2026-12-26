# 协作任务说明：散点图 ↔ 单细胞画廊双向联动（Interactive Cell Gallery & Linked Brushing）

**负责人**：`@Zhuxinyu111`  
**分支**：`feat/cell-gallery-linked-brushing`（基于最新 `main`）

---

## 目标
在 `momia3` 中打通**单细胞测量表 / 降维散点图（UMAP / PCA / 任意二维特征） ↔ 单细胞缩略图画廊（Cell Gallery / Montage） ↔ 主视窗 FOV 居中高亮与 QC 标记**的双向联动闭环，解决微生物表型分析中最核心的“看到离群点/亚群，立刻核验到底是真表型还是分割垃圾”痛点。

---

## 核心功能拆分

### 1. 交互式散点图与框选（Linked Brushing）
- **入口位置**：集成到 `src/momia3/gui/results.py`（`ResultsPanel`）或独立可弹出子面板（复用 `shell.py` 现有 Pop-out 风格）。
- **基础交互**：
  - 下拉选择 X / Y 轴（自动支持 `umap_1` / `umap_2`、`pca_1` / `pca_2` 或测量表中的任意数值列）以及着色列（按特征值连续着色或按 `condition` / `well_id` / `cluster` / `qc_flag` 离散着色）。
  - 支持**点选**单个细胞与**矩形框选 / 套索框选**（Lasso / Box Select）一批细胞，实时高亮所选细胞集合，并与 `ResultsPanel` 表格选中行联动。
  - **性能要求**：单帧 / 多 FOV 合并表在 5,000–20,000 个细胞时，散点渲染与框选响应保持流畅（建议优先用 `pyqtgraph` / VisPy 或高效降采样 + 空间索引，避免纯 matplotlib 全量重绘卡顿）。

### 2. 单细胞缩略图画廊（Cell Gallery / Montage）
- 选中一批细胞（例如框选 UMAP 上的某个小簇，或在表格中多选）后，自动生成**单细胞裁切缩略图拼图（Cell Montage）**：
  - 基于细胞 `bbox` / `centroid`（可复用你在 PR #1 做的 `LabelBBoxCache`）从当前帧或 `momia3.Project` 懒加载裁切出带 padding 的小图，支持可选叠加细胞轮廓（outline）或切换显示通道（相差 / 荧光 / 合成图）。
  - 支持按任意指标**排序**（如 `area`、`length_um`、`eccentricity`、`geoecc_sqrt2`、某通道荧光均值）以及分页 / 虚拟滚动，防止一次框选几千个细胞爆内存。
  - 缩略图下方显示简短标签（`label` / `fov_id` / 排序字段值）。

### 3. 画廊 ↔ 主视窗跳转与一键 QC 标记回写
- **点击任意缩略图** → 主视窗自动切换（若跨 FOV）并**居中缩放聚焦到该细胞**，同时触发你在 PR #1 完善的 VisPy 选中高亮叠层，方便直接用 A/B 单细胞编辑器进一步查看或修正。
- **一键质控标记（Artifact / Exclude）**：
  - 支持在画廊或框选结果中将选中的细胞批量标记为 `artifact` / `exclude`（或恢复 `valid`），写入细胞表的 `qc_flag`（或 `is_artifact`）列，并在散点图与画廊中实时更新视觉状态（例如灰化/隐藏已排除细胞），且不破坏原始只读图像数据。

---

## 相关参考文件
- 结果与静态图面板：`src/momia3/gui/results.py`、`src/momia3/analytics/plots.py`
- 主视窗、单细胞选中与居中控制：`src/momia3/gui/shell.py`、`src/momia3/gui/roi_overlay.py`
- 缓存与无头编辑原语：`src/momia3/ops/label_edit.py`（`LabelBBoxCache` 等）
- 降维与下游数据：`src/momia3/analytics/track_b.py`、`src/momia3/analytics/screening.py`
- 项目数据懒加载：`src/momia3/project.py`

---

## 工程约束与验收标准
1. **无头核心分离**：裁切采样、排序、索引与 QC 状态过滤等纯数据逻辑放独立无头模块（如 `src/momia3/analytics/gallery.py` 或类似路径，禁止导入 `qtpy` / `napari` / `vispy`）；UI 组件放 `src/momia3/gui/`。
2. **明/暗主题一致**：遵守 `src/momia3/gui/theme.py` 的 `Tokens` 配色体系。
3. **测试覆盖**：
   - 新增无头单测（裁切边界/padding、跨 FOV 索引、排序/分页、批量 QC 标记回写）；
   - 新增离线 Qt GUI 测试（参考 `tests/test_cell_preview.py`，用 `HOME=/tmp/napari_home QT_QPA_PLATFORM=offscreen pytest -p no:napari` 验证散点框选 → 画廊刷新 → 点击跳转居中 → QC 标记闭环）。

```bash
# 拉取分支并开发
git fetch origin
git checkout feat/cell-gallery-linked-brushing

# 运行回归测试
HOME=/tmp/napari_home QT_QPA_PLATFORM=offscreen pytest -p no:napari -q tests/test_cell_preview.py tests/test_gui_shell.py tests/test_gui_project.py
```

> 完成后直接 push 到本分支并将 PR 转为 **Ready for review**，合入前移除本任务说明文档即可。
