# 协作任务说明：几何算子整合 + 单细胞交互预览优化

**负责人**：`@Zhuxinyu111`  
**分支**：`feat/geometry-ops-and-cell-preview`（基于 `main`）

---

## 任务 1：整合自定义几何算子（Geometry Ops）

### 目标
将现有的几何分析算子整合进 `momia3` 的统一算子体系，确保同时支持 **Python API / Pipeline DAG / GUI 节点浏览器 / Agent Copilot `search_ops`**。

### 代码落点与规范
1. **算子实现与注册**
   - 优先放在 `src/momia3/ops/`（参考现有模块：[midline.py](../../src/momia3/ops/midline.py)、[outline.py](../../src/momia3/ops/outline.py)、[polygon.py](../../src/momia3/ops/polygon.py)、[rod_frame.py](../../src/momia3/ops/rod_frame.py)、[characterize.py](../../src/momia3/ops/characterize.py)）。
   - 使用 `@register_op(OpSpec(...))` 注册，参数必须采用 **Pydantic `BaseModel`**（所有可选/默认字段给合理默认值，避免 DAG 目录构建时校验失败）。
   - 合理设置 `tier="core"` 或 `tier="advanced"`（核心常用几何算子放 `core`，小众/衍生放 `advanced`），并补齐清晰的中英文关键词/描述。
   - **严格保持无头核心不变量**：`src/momia3/ops/` 下禁止导入 `qtpy` / `napari` / `vispy`，禁止顶层 eager import `torch` 或 `matplotlib`。
2. **DAG 与节点可见性检查**
   - 检查 `build_dag_catalog()`（`src/momia3/pipeline/dag.py`）中新增算子能否正常枚举（输入输出类型对齐 `labels` / `mask` / `image` / `table` / `json`）。
   - 如涉及新几何输出格式，确认在 `WorkflowDAG` 节点列表中可见且能连接到上下游节点。
3. **单元测试**
   - 在 `tests/` 新增测试文件（例如 `tests/test_geometry_ops.py`），覆盖：
     - 合成细胞 mask（直杆、弯杆、分支、空 mask / 边界接触等边界情况）；
     - 数值正确性、形状/类型契约、以及 `REGISTRY` & `build_dag_catalog()` 可发现性。

---

## 任务 2：测试与优化单细胞交互预览方案（Single-Cell Interactive Preview）

### 目标
实测当前 **A 主 B 辅（Label 直接编辑 + 选中单细胞转 ROI 轮廓微调再回写）** 的单细胞交互预览链路，定位交互卡顿、视觉反馈不清或状态同步问题并优化。

### 相关核心文件
- **主视窗与单细胞交互入口**：`src/momia3/gui/shell.py`（点击/右键单细胞、A/B 模式切换、Label 实时编辑与回写）
- **无头 Label 编辑原语**：`src/momia3/ops/label_edit.py`（`split` / `merge` / `delete` / `relabelling` / ROI 局部回写）
- **ROI 管理器与草稿会话**：`src/momia3/gui/roi_manager.py`（`ROISession` 草稿/提交/回滚）
- **高性能 Vispy 叠层渲染**：`src/momia3/gui/roi_overlay.py`（`ROIVispyOverlay` 批量网格/轮廓/悬停/选中高亮）
- **魔棒预览**：`src/momia3/gui/magic_wand.py`

### 重点测试与优化清单
1. **交互流畅度与大数据量表现**
   - 测试单帧 500–2000+ 细胞时：悬停高亮、点击选中、多选合并、划切拆分、删除、Undo/Redo 的响应延迟。
   - 检查是否存在每次点击触发整张 label 全量重建或重复重绘的问题，尽量收窄到局部 bbox / 增量更新。
2. **视觉预览清晰度**
   - 核查选中态、悬停态、草稿编辑态（未提交 vs 已提交）在明/暗主题与不同通道叠加下的可辨识度。
   - 检查单细胞编辑后与 `ROI Manager`、单细胞几何轮廓（如中轴线/外轮廓预览）以及多 `labels/<name>` 图层的联动是否一致，无残留幽灵轮廓。
3. **边界与异常处理**
   - 空图层、缩放/平移后坐标拾取精度（配合视窗 `Center` 重置）、快速连续撤销/重做、弹出右侧面板（Pop-out）时的交互焦点。
4. **记录测试反馈与基准**
   - 可将实测发现的问题与优化前后耗时/帧率直接记录在本 PR 的评论区或更新本文档。

---

## 本地开发与测试命令

```bash
# 拉取本分支
git fetch origin
git checkout feat/geometry-ops-and-cell-preview

# 运行核心无头单测（macOS 建议加 -p no:napari）
pytest -p no:napari -q tests/test_fast_ops_and_tiers.py tests/test_gui_shell.py tests/test_gui_project.py

# 启动 GUI 实测单细胞交互
momia3 gui
```

> 完成后直接向本分支 `git push`，并将本 PR 从 **Draft** 切换为 **Ready for review**，合入前可移除本任务说明文档。
