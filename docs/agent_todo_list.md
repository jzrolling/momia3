# `momia3` Embedded Agent & Vision-First Harness TODO List

> Created: 2026-12-04  
> Status: Draft Specification (Ready for review & refinement before implementation)  
> Target Runtime: Lightweight Multimodal Flash / MoE Models (e.g. Qwen-VL 27B, DeepSeek Flash, Gemini Flash) + Optional Pro Models

---

## 1. 核心交互思想（Interaction Philosophy）

让“小白/学生用户”与“低成本多模态 Agent”围绕**显微图像视野与可微调 DAG 节点**高效协作，而非让 Agent 盲写底层代码：

1. **Magic Wand 取框即感知（ROI-First Vision Loop）**
   - 用户在 Napari 画布用 `Magic Wand` 框选代表性局部视野（ROI）后，可一键触发 `Perceive ROI`（或在底部输入框输入实验目的，如“相衬链球菌计数+极点斑点共定位”）；
   - Agent 首先通过多模态视觉同时审视**逐通道独立增强图（Per-Channel Normalized Views）**与**当前输出叠图（Overlay）**，结合像素尺度（`µm/px`）与样本需求，直接推荐一套初始分析框架（Workflow DAG）并试跑 ROI。
2. **节点级焦点对话（Node-Scoped `✦ Node Prompt`）**
   - 每个 `DagNodeItem`（头部微星按钮 `✦` 与右键菜单 `✦ Ask Agent about this node`）均可作为独立会话上下文锚点；
   - 激活后，输入框自动挂载焦点胶囊（例如 `[✦ declump · Input/Output]`），将 Agent 注意力锁定在**该节点的功能定位、输入信号、当前输出效果、可调参数与 1-Hop 邻域**上，实现精准单步排障与调参。
3. **保留人工精细控制 + 一切围绕 Workflow DAG**
   - 放弃维护独立的线性 `PipelineComposer`（Simple 模式），避免线性列表与分支 DAG 的双向同步复杂度；**一切分析流程统一以 `DagWorkflow` 为单一事实源（SSOT）**，通过预置模板降低小白上手门槛；
   - 右侧 `_InspectorPanel` 适度放宽（默认约 `420–450 px`），通过垂直分割保留：
     - **上方（~62%–68%）**：原有的 `Analyze`（`NodeParamInspector` / 模板快捷入口）与 `Results`、`Plugins`；
     - **下方（~32%–38%，可折叠）**：精简 `Agent Copilot` 停靠区（触发按钮、动作卡片、一键 `Apply / Undo`、流式输出与单行输入框）。
4. **局部验证 → 项目级固化（Human-in-the-Loop）**
   - Agent 可自动修改当前工作流/参数并在 ROI 预览（全过程可随时用 DAG 撤销栈 `Undo` 回退）；
   - 涉及**覆盖 `Project` 已有标签/表**或**启动全量 FOV 批处理（`momia3 project run`）**时，必须经人工确认。

---

## 2. 面向稀疏注意力 & MoE 轻量模型的设计原则（Harness Principles）

针对 **27B / MoE / Flash 级 VLM** 的视觉 Token 开销大、长距离跨图空间对齐弱、工具过多易幻觉、历史多图易串层的特点，严格遵守以下 5 条约束：

1. **视觉对比拼图优于零散多图（Before → After Diptych & Grid）**
   - 逐通道感知默认合成 **1 张带清晰角标与比例尺的网格拼图（如 2×2 Grid，总宽 `≤ 768 px`）**，同时在 `AgentProfile` 保留 `vision_pack_mode: "grid" | "separate" | "auto"` 配置项；单轮发送图像数硬性封顶在 **≤ 2 张**；
   - 单节点诊断合成 **1 张并排对齐对比拼图**（左半 `[INPUT]` 叠在原图底片上，右半 `[OUTPUT]` 叠在同底片上，总宽 `≤ 768 px`），让同一物理坐标 `(x, y)` 处于稀疏注意力相邻位置窗口内，以最小视觉 Token 完成前后因果对比；
   - 若 ROI 较大导致细菌细节过细，按需附带 **1 张局部 2× 放大细节裁片**（由端侧 QC 自动锚定最大疑似未分裂/粘连或异常区域质心）；
   - **视觉 Token 与 Grid 封顶**：输入图像的分辨率/长边与 Patch 步长（如 `28 px`）做严格上限控制，杜绝无意传入 `2048×2048` 撑爆显存或上下文；所有视觉拼图与节点微缩略图均采用 **纯 `NumPy + Pillow` 渲染**，与 Qt 彻底解耦。
2. **两级文本渐进披露（L0 紧凑核心 + L1 按需 Tool 拉取）+ 显式端侧 QC**
   - **L0（每轮 ≤ ~350 tokens）**：只包含本节点名称与一句话作用描述、当前参数 + 精简范围 `[min..max]` / 枚举、**1-Hop 上下游节点名与关键参数摘要**、以及端侧预计算出的 **显式定量 QC 遥测与预警标志**（弥补 27B 轻量 VLM 视觉计数与面积估计短板）；
   - **L1（按需 Tool）**：绝不一次性展开 109 个算子的完整 Pydantic JSON-Schema；只有模型需要向上溯源或换算子时，再调 `inspect_node(upstream_id)`（默认允许上溯最多 2 跳）或 `search_ops(query)`；允许 Agent 跨节点修正上游根因参数，但 UI 动作卡片须显式标出 `[Upstream Fix]` 并支持单步 `Undo Agent Step`。
3. **滑动视觉窗口与上下文隔离（Visual Window Pruning）**
   - 多轮对话中上下文窗口内**最多仅保留当前最近 1–2 轮的图像**（默认仅保留焦点节点最新图像 + 可选紧邻上一轮改参对比）；
   - 更早轮次的图片在历史消息里自动剥离并压缩为 1 句纯文本摘要（例如 `[Image pruned: inspected threshold_ph, tuned local_offset 0.06 -> 0.04, 8 -> 14 cells]`）；
   - 用户切换不同节点 `✦` 时插入显式上下文分割锚点，防止旧图干扰当前节点判断。
4. **受控 Action Space + 自动参数校验回传**
   - 严禁 Agent 直接生成自由 Python 代码去操纵 Qt / Napari / 磁盘文件；所有写操作收敛至不到 10 个高内聚原子工具；
   - 工具端执行严格端口类型兼容与 Pydantic 范围校验，报错时返回人类/小模型可读的精准纠错提示（含合法字段名与边界），支持 Flash 模型 1 轮自修正；
   - 单次任务默认设置硬性步数预算（如 `max_turns = 5~6`），防止死循环烧 Token。
5. **模型推理先验引导（Structured CoT Template）**
   - 通过领域 System Prompt 与模板，强制小模型按三段推进：**`① Visual Observation（左/右图看到了什么）→ ② Root Cause（本节点参数 vs 上游输入原因）→ ③ Minimal Action（仅修改必要参数或基于模板建链）`**。

---

## 3. 模块规划（Module Architecture）

建议**先将核心 DAG 引擎与 Qt/napari 解耦**，再新建零 Qt 依赖的 `src/momia3/agent/` 包，支撑**本地 GUI、无头云端批量 JSON、外挂 TUI 编排与 MCP Server** 四种形态共用同一套底座：

### 3.0 `src/momia3/pipeline/dag.py` — 无 Qt 依赖的纯核心 DAG 引擎（前置解耦）
- **核心职责**：将当前位于 `src/momia3/gui/dag_engine.py` 中的纯数据结构与执行内核（`DagPort`、`DagOpDescriptor`、`DagNodeSpec`、`DagEdgeSpec`、`DagWorkflow`、`DagNodeOutput`、`DagExecutionResult`、`BoundedDagCache`、`build_dag_catalog`、`build_dag_template`、`execute_dag`、`export_workflow_json`、`load_workflow_json`、`topological_sort_dag`）抽离至 `momia3.pipeline.dag`，彻底移除对 `qtpy` / `napari` 的顶层依赖。
- **缩略图渲染解耦**：节点微缩略图（`render_micro_thumbnail`）改为纯 **`NumPy + Pillow`** 生成 RGBA/PNG 字节，GUI 层按需包装为 `QImage`，实现云端/无头环境零 GUI 依赖运行。
- `src/momia3/gui/dag_engine.py` 退化为薄适配层（仅保留 `DagWorker(QRunnable)`、`QImage` 转换与向后兼容 re-export）。

### 3.1 `src/momia3/agent/snapshots.py` — 纯 `NumPy + Pillow` 多模态视觉打包器
- **核心职责**：从 ROI/DAG 执行结果生成高对比度、低 Token、强空间对齐的诊断图像与遥测元数据。
- **规划接口**：
  - `PerChannelPacket` / `render_roi_per_channel(sources, bounds, pixel_microns, max_edge=512)`:
    - 对每个成像通道做 `1%–99.5%` 分位数拉伸，自动探测极性提示（`dark_foreground_hint` vs `bright_foreground_hint`）、SNR 与对比度、绘制比例尺标牌；
    - 支持输出**多通道网格拼图（2×2 等，省图片槽位）**或独立通道 PNG 列表（供支持多图对比的接口切换）。
  - `render_node_diptych(node_id, result, sources, bounds, max_width=768)`:
    - 根据节点类型自动渲染左 `[INPUT]` + 右 `[OUTPUT]` 并排对比图：
      - `image -> mask`：左原始/滤波图 vs 右半透明蓝色分割轮廓；
      - `mask -> labels`（如 `declump`）：左蓝色连通 mask vs 右多色独立实例标签 + 质心 label ID；
      - `labels -> outlines / midlines`：左标签边界 vs 右绿色亚像素轮廓 / 黄绿色主干中心线；
      - 异常/报错节点自动绘制错误横幅与定位框。
  - `render_detail_crop(...)`: 按需截取高密度/最大疑似未分裂粘连区的 2× 局部放大切片。
  - 统一输出 `VisionAttachment(mime="image/png", data_b64=..., width=..., height=..., caption=...)` 与 `PixelBudgetPolicy`。

### 3.2 `src/momia3/agent/context.py` — L0/L1 分层上下文与显式端侧 QC 遥测提取器
- **核心职责**：把 `Project`、`DagWorkflow`、`DagNodeOutput` 与 `cells_table` 压成高密度的紧凑上下文，显式补足轻量 VLM 的定量计数与异常定位能力。
- **规划接口**：
  - `compute_cells_qc_flags(cells_df, label_stack, mask=None)`:
    - 显式计算并输出紧凑 QC 遥测字典 + 一句话告警标签：
      - `n_objects`、`fg_fraction`（前景全空 `0%` 或过曝 `> 60%` 立即告警）；
      - `area_px` 分位数（`P10 / P50 / P90`）、疑似未分裂/粘连大团块计数（`area > 2.4 × P50`）及其**最大异常对象质心 `(y, x)`**（直接供给 `render_detail_crop` 自动锚定 2× 放大框）；
      - `small_debris_count`（`< min_area`）、`touching_edge_ratio`；
      - 若存在中线/几何表，补充 `branched_ratio`、`failed_midline_count`、`length_um` 异常值。
  - `build_roi_l0_context(project, sources_meta, workflow, last_result)`（约 250–350 tokens）。
  - `build_node_l0_context(node_id, workflow, catalog, last_result)`：
    - Focal node 描述 + 参数当前值/范围 + **仅 1-Hop 上下游血缘摘要** + 节点耗时/摘要/报错与显式 QC 提示。
  - `prune_conversation_images(messages, keep_recent_turns=1)`: 滑动窗口剥离旧图像为纯文本摘要。

### 3.3 `src/momia3/agent/providers.py` — 统一 Flash/MoE 多模态模型适配层
- **核心职责**：零重依赖、轻量可切换的多后端 Client，支持工具调用与多图输入。
- **支持后端**：
  - `OpenAICompatBackend`：覆盖本地 Ollama / vLLM / SGLang（**Qwen-VL 27B / Qwen3-VL**）以及云端 OpenAI 兼容端点（DeepSeek 等），使用标准 `httpx`/`urllib` 请求 + `image_url` (`data:image/png;base64,...`) + `tools`。
  - `GeminiBackend`：支持 Gemini OpenAI-compat 端点或原生 `google-genai`（**Gemini Flash / Pro**），封装 `inline_data` 图像与 function calling。
- **配置管理**：
  - `AgentProfile`（`name`, `provider`, `base_url`, `model`, `api_key_env`, `max_vision_edge`, `max_turns`, `temperature`）；
  - 配置文件保存于用户配置目录（仅存环境变量名或本机密钥管理，**绝不写入 `Project` 共享文件**）。

### 3.4 `src/momia3/agent/tools.py` & `harness.py` — 原子工具集与受控运行循环
- **工具集清单（严格控制数量 ≤ 10 个）**：
  1. `inspect_project()` — 获取 `Project.summary()`、通道列表/角色、像素尺度、可用校准（`BaSiC/PICASSO/Drift`）与已分割覆盖率。
  2. `perceive_roi(include_per_channel=True, include_overlay=True)` — 对当前 Magic Wand 选区抓取多通道图 + 当前叠图 + 强度/尺度元数据。
  3. `inspect_node(node_id, zoom_crop=False)` — 获取指定节点的功能、参数范围、1-Hop 邻接及 `Input → Output` 并排对比图（支持上溯 1 跳排障）。
  4. `search_ops(query="", category="", limit=8)` — 检索 `build_dag_catalog()` / `registry` 算子摘要与精简参数提示（带分页/限流防上下文爆炸）。
  5. `select_starter_framework(template_name, channel_mapping)` — 基于模板快速建立初步 DAG 骨架并自动匹配当前通道与极性。
  6. `patch_node_params(node_id, params)` — 仅修改目标节点参数（经 Pydantic 校验与范围提示，自动入 Undo 栈）。
  7. `edit_workflow_graph(add_nodes=..., remove_nodes=..., wire_edges=..., set_bypass=...)` — 增删/替换/连线局部节点，自动校验端口兼容性与无环拓扑，失败时返回明确字段级纠错说明，成功自动 `auto_layout`。
  8. `run_and_evaluate(scope="roi", focus_node_id=None)` — 触发当前 DAG 在 ROI（默认）或全帧（需注意预算）运行，并立即返回最新 QC 指标与对比叠图。
  9. `compile_project_pipeline(name, overwrite=False)` — **(高权限/需人工确认)** 将验证通过的 DAG 转化为 `pipeline.json` 写入 `Project.pipelines/`（自动接入 `project.segment_threshold` → `measure.cells` → 可选 `track.*` → `project.persist_tables`）。
- **Harness Loop（`AgentSession`）**：
  - 原生基于 **`Iterator[AgentEvent]` 流式事件接口**（`status / text_delta / tool_call / tool_result / vision_attached / workflow_mutated / confirm_required / done / error`）与线程安全 **`CancelToken`**，支持本地慢首 Token 模型流式输出与随时中断；
  - 管理工具调用轮次上限（`max_turns`）、上游修改标注（`[Upstream Fix]`）与滑动视觉窗清理。

### 3.5 `src/momia3/agent/controller.py` — 执行器桥接（`GuiActionController` vs `HeadlessController`）
- **设计目标**：同一套 `tools.py` 可无缝运行在两种执行器后端上：
  - **`HeadlessController`**：直接操作内存 `DagWorkflow`、`BoundedDagCache`、`execute_dag()` 与 `Project`（供单测、CLI 调试与外部 `momia3 mcp` 使用）；
  - **`GuiActionController`（线程安全主线程代理）**：通过 Qt Signal / `QMetaObject.invokeMethod` 把 Agent 后台线程发起的视图操作安全投递到 UI 主线程，与 `MainShell`、`ProjectSidebar`、`WorkflowDagPanel` 实时同步：
    - 同步更新画布上的节点、连线、Undo 栈（`push_undo`）与 Napari 预览图层；
    - 协调 `Magic Wand` 选区读取/设置、焦点节点高亮跳转与上游修改卡片展示；
    - 实现 **Human-in-the-Loop 确认钩子**（如编译写入覆盖或触发全项目批处理时挂起等待用户点击确认）。
  - **预留执行作用域与异步任务接口**：在控制器基类协议中定义 `ExecutionScope`（`roi | fov | batch_group | project_table`）与可选异步任务句柄（`submit_job -> job_id` + 进度事件），为后续跨 FOV 校准、Tile Scan 拼接与全项目大规模表分析留出接缝。

### 3.6 `src/momia3/agent/mcp_server.py` — 一等公民标准 MCP 暴露
- 复用 `tools.py` + `HeadlessController`（及后续可选本地 IPC 附着到运行中 GUI），提供 `momia3 mcp` stdio 入口，第一时间支撑**外挂 TUI 编排、云端无头部署与外部前沿 Agent（Antigravity / Claude / Cursor）**实战打磨整套 Harness。

---

## 4. GUI 界面改造需求（UI Integration Plan）

1. **右侧 `_InspectorPanel` 宽度与上下分区（[shell.py](file:///Users/jzrolling/Desktop/Projects/Playground_kimi/momia3/src/momia3/gui/shell.py)）**：
   - 将右侧默认最小/初始宽度适度放宽至 **`380–440 px`**；
   - 内部改为垂直 `QSplitter`：
     - 上区（~65%）：`InspectorTabs`（`Analyze` 中的 `NodeParamInspector` / DAG 模板快捷入口 + `Results` + 插件 Tab），**完整保留全部手动参数表单**；
     - 下区（~35%，支持折叠条一键收起）：新组件 **`AgentCopilotPanel`**（[src/momia3/gui/agent_panel.py](file:///Users/jzrolling/Desktop/Projects/Playground_kimi/momia3/src/momia3/gui/agent_panel.py)），遵循 `theme.py` 三套主题（Obsidian / Graphite / Classic）与无边框明度分层规范，支持流式输出与 `Stop` 中断。
2. **DAG 节点上的 `✦` 入口（[workflow_dag.py](file:///Users/jzrolling/Desktop/Projects/Playground_kimi/momia3/src/momia3/gui/workflow_dag.py)）**：
   - 在 `DagNodeItem` 右上角（焦点/悬停时明显点亮）加入微型 `✦` 按钮，同时节点右键菜单新增 **`✦ Ask Agent about this node`**；
   - 点击触发 `node_agent_requested(node_id)` -> 自动展开/聚焦底部 `AgentCopilotPanel`，并在输入框前挂上节点上下文胶囊 `[✦ node_id]`；
   - 支持节点/工作流改动历史回退（`Undo Agent Step`）、上游改动 `[Upstream Fix]` 显式标识与模型 Profile 快速切换弹窗（`Ollama Qwen-27B / Cloud Flash / Gemini`）。

---

## 5. 建议实施里程碑（三步走执行计划）

- **Step 1：DAG 引擎解耦 + 无 Qt 视觉/QC/工具内核（核心底座 — 已完成）**
  - [x] 抽离 `src/momia3/pipeline/dag.py`（零 Qt/napari 依赖），并将微缩略图改为 `NumPy + Pillow` 渲染，`gui/dag_engine.py` 保留薄 Qt 适配层；
  - [x] 实现 `snapshots.py`（纯 `NumPy + Pillow`，采用多模态统一 `VisionAttachment` + `SnapshotKind` 协议；已落地 `roi_channels` 2×2 Grid、`node_diptych`、`detail_crop` 与 `PixelBudgetPolicy`）；
  - [x] 实现 `context.py`（可插拔 `ContextProvider` 组装机制、显式端侧 QC 遥测 `compute_cells_qc_flags`、L0 紧致上下文、1-Hop 血缘摘要、滑动视觉窗修剪）；
  - [x] 实现 `controller.py`（`HeadlessController` + `ExecutionScope`/异步任务预留协议）与 `tools.py`（按 `Toolset` 分域注册，已落地 Project + Image DAG 10 个原子工具与 Pydantic 纠错回传），补全无头单元测试（`tests/test_agent_harness.py`）。
- **Step 2：优先暴露 `momia3 mcp`（先于 GUI 完成实战打磨与云端/TUI 验证 — 已完成）**
  - [x] 实现 `src/momia3/agent/mcp_server.py` 与 `momia3 mcp` CLI 子命令（纯标准库 JSON-RPC 2.0 stdio，支持 `--project` / `--image` / `--bounds` 与动态 `select_scope`）；
  - [x] 使用真实数据（`data/SP_003.tif`）通过 `momia3 mcp` stdio 子进程实测完整闭环（`perceive_roi → Diptych 诊断 → [Upstream Fix] 上游调参 → 编译 pipeline.json`），基于真实图片验证并校准极性探测与 QC 告警边界。
- **Step 3：内嵌模型适配 + GUI `AgentCopilotPanel` & `✦ Node Prompt`（核心已落地，P2 联动预留）**
  - [x] 实现 `providers.py`（纯标准库 OpenAI-compatible SSE 流式 + Gemini SSE 适配器、`AgentProfile` 与 `vision_pack_mode`，密钥仅走环境变量）与 `harness.py`（`Iterator[AgentEvent]` + `CancelToken` + `[Upstream Fix]` 标记 + 滑动视觉窗）；
  - [x] 实现 `src/momia3/gui/agent_controller.py`（`GuiActionController` 主线程安全桥接 + Human-in-the-Loop 确认流）；
  - [x] 放宽 `_InspectorPanel` 并接入底部可折叠流式 `AgentCopilotPanel`（`src/momia3/gui/agent_panel.py`，支持 `Perceive ROI`、`[✦ node_id]` 胶囊、`[Upstream Fix]` 徽章、预览图、`Stop` 中断与模型配置弹窗，适配三套主题），并在 `DagNodeItem` 增加 `✦` 按钮与右键菜单 `✦ Ask Agent about this node`；
  - [ ] （后续扩展）支持 `momia3 mcp` 通过本地 IPC 附着到运行中的 GUI，以及待 P2 外部插件加载器就绪后增开受控的 `propose_external_plugin`。

---

## 6. 产品定位与未来大板块扩展提前量（Forward-Compatible Seams）

### 6.1 相对 Fiji MCP 的核心定位
- **不做“通用图像工具箱遥控器”**，而是**“面向微生物高通量实验的 Visual-DAG 编译器与深度分析平台”**：
  - 强类型可逆 DAG + 局部增量缓存 + `Before→After Diptych` 视觉归因 + 细菌定量 QC；
  - **所见即批处理**：单 ROI 交互调通 → 确定性 `pipeline.json` → 本地多核 / 云端无头批处理 → OME-Zarr + Arrow/Parquet 关系表；
  - **三栖共享底座**：85% 的无 Qt Harness 底座同时服务 **GUI 内嵌 Copilot（生物小白零配置开箱即用）**、**`momia3 mcp` / 外挂 TUI（高阶用户与云端强模型编排）** 与 **离线批处理**。

### 6.2 面向未整合板块的 5 个轻量提前量（只留接口契约，不提前写重实现）
针对尚未全量整合的 **Batch / 多孔板分析**、**Tile Scan 拼接与扫描可视化**、以及未来重点亮点板块 **In-Depth Single-Microbe Data Analysis & Plotting**，在框架层预先保留以下 5 条接缝以规避后期重构大坑：

1. **按域分治的 `Toolset` 机制（防 Tool 数量爆炸）**：
   - 控制面工具始终按当前任务域动态激活（每域暴露给模型的工具 **≤ 10–12 个**），能力面统一由注册表动态发现（图像算子走 `REGISTRY`，未来表级分析与出图走平行的 `ANALYSIS_REGISTRY` / `PLOT_REGISTRY`）。
   - 未来下游分析与出图不按图表类型拆几十个工具，而是收口为少量通用原语（如 `inspect_tables` / `run_analysis` / `render_plot`），具体分析算子与出图模板随团队演进自由扩充。
2. **多模态统一的 `VisionAttachment` & `SnapshotKind` 协议**：
   - 视觉渲染与预算控制不绑定“单帧 2D ROI”，统一抽象为 `SnapshotKind`：
     - Step 1 落地：`roi_channels`、`node_diptych`、`detail_crop`；
     - 预留同协议扩展类型：`spatial_overview`（多孔板 96-well QC 热图 / Tile Scan 降采样拼接总览）、`figure_preview`（统计图/Demograph/UMAP 视觉自检预览）、**`cell_montage`（`Table ↔ Image` 双向闭环：按任意 `cell_key` 集合从 `Project` 原图反查裁切对齐的单细菌拼版图）**。
3. **多粒度 `ExecutionScope` 与异步任务协议**：
   - 显式区分 `roi` / `fov` / `batch_group`（跨 FOV 平场、光谱解混、Tile 拼接）/ `project_table`（全项目表级分析与绘图），并为耗时任务预留 `submit_job` 异步句柄与 `AgentEvent` 进度流。
   - 在 `Project` 目录规范中预留 `analyses/`（声明式分析/出图配方 JSON）与 `figures/`（矢量图 + 审稿用 Source Data），保证图像管线与下游分析全链路可复现。
4. **大数据量 Lazy 扫描与“分层抽样预览 → 全量导出”对称模式**：
   - 表级分析接口统一基于 `polars.LazyFrame`（`Project.scan_cells(with_fov_meta=True)`）按需投影与下推过滤；
   - 交互探索期默认自动分层抽样预览（显式标注样本量），确认后再全量渲染导出——与图像侧的“ROI 试参 → 全量批处理”形成对称体验。
5. **声明式 `PlotSpec` + 视觉自检 + 可导出脚本**：
   - 微生物高频深度图表（Demograph、长度分箱定位曲线、多孔板热图、BCP Z-score 热图、Morphospace/UMAP + `cell_montage`、剂量轨迹、效应量图）采用 Pydantic 声明式 `PlotSpec` 支持 Agent 看图迭代微调；同时允许导出独立可运行的干净 Python 绘图脚本供高度定制化论文拼图。

---

## 7. 面向后续子 Agent 的演进自由度与反硬编码原则（Non-Hardcoding Guardrails）

为了保证后续接手开发新模块（Batch、Tile Scan、Single-Microbe Analysis & Plotting、P2 外部插件等）的子 Agent **既不破坏 Harness 稳定性，又拥有充分的架构与创新自由度**，必须严格遵守以下双向边界：

1. **运行时上下文注入禁止硬编码领域逻辑**：
   - `context.py` 与 `harness.py` **禁止**在静态 System Prompt 或 `if/elif` 分支中写死具体算子名单、固定实验流程或分析图表枚举；
   - 改为 **注册表驱动发现 + 可插拔 `ContextProvider` / `SnapshotRenderer` / `Toolset` 协议**：任何新模块只需注册自身的元数据、L0 摘要提供函数、QC 钩子或视觉渲染器，Harness 即可自动发现并按当前上下文按需装配，**无需修改 Harness 核心代码**。
2. **区分“硬不变量（Hard Invariants）”与“开放扩展区（Open Extension Seams）”**：
   - **必须守住的硬不变量**：
     - `momia3.pipeline.dag` 与 `momia3.agent` 核心零 Qt/napari 顶层依赖；
     - 视觉输出统一走 `NumPy + Pillow` 与 `PixelBudgetPolicy`（控制分辨率与单轮图片数上限）；
     - 面向模型的工具按 `Toolset` 控量，参数错误返回字段级可自修正提示；
     - 涉及大规模表数据时走 `LazyFrame` / 摘要优先，涉及持久化写盘或全量批处理时走显式确认/可追溯配方。
   - **有意留白的开放扩展区（供后续子 Agent 自由设计）**：
     - 具体未整合板块（多孔板可视化、Tile Scan 调度策略、`In-Depth Single-Microbe Analysis & Plotting` 的具体统计方法、配色体系、图表交互与多子图排版）的内部实现、子模块划分与专属数据结构**不在此文档中预先写死**；后续负责该板块的子 Agent 只需满足上述协议接口即可自由演进。

---

## 8. 已拍板设计决策记录（2026-12-04）

1. **三步走推进顺序**：`Step 1（DAG 解耦 + 无 Qt Harness 内核）→ Step 2（先通 momia3 mcp 实战打磨）→ Step 3（内嵌 providers/harness + GUI ✦ Copilot）`。
2. **视觉拼图格式**：默认 `2×2 Grid` + `Before→After Diptych`，单轮图像 `≤ 2` 张；保留 `vision_pack_mode: "grid" | "separate" | "auto"` 配置。
3. **统一 Workflow DAG**：抛弃维护 `PipelineComposer` 与 DAG 的双向同步，一切围绕 `DagWorkflow` 展开。
4. **Node Prompt 上溯深度**：默认注入 `1-Hop` 邻域摘要，允许按需 `inspect_node` 上溯最多 2 跳并允许跨节点修改上游根因，UI 动作卡片显式标出 `[Upstream Fix]` 并支持单步撤销。
5. **流式与渲染底座**：`AgentSession` 原生采用 `Iterator[AgentEvent]` + `CancelToken`；视觉拼图与节点微缩略图全面采用 `NumPy + Pillow`；将 `dag_engine` 抽离为无 Qt 依赖的 `momia3.pipeline.dag`。
6. **端侧显式 QC 遥测**：作为一等公民进入 L0 上下文，并驱动 2× 局部异常放大切片的自动定位。
7. **反硬编码与前瞻扩展**：预留 `Toolset`、`SnapshotKind`（含 `cell_montage`）、`ExecutionScope`、`ContextProvider` 与 `ANALYSIS_REGISTRY` / `PLOT_REGISTRY` 接缝，运行时杜绝硬编码上下文注入，为后续子 Agent 留足演进自由度。
