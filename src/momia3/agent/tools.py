"""Domain-scoped atomic toolset for the ``momia3`` Agent Harness.

Design principles (``docs/agent_todo_list.md`` §2, §3.4, §6.2, §7):
- Tools are grouped into orthogonal ``toolsets`` (``"workspace"``,
  ``"image_dag"``, plus future ``"analysis"``) so the active tool count exposed
  to lightweight models stays ``<= 10`` even as capabilities grow.
- All write tools validate strictly against Pydantic schemas and return concise,
  field-level self-correction hints on error.
- Graph/parameter mutations support undo and automatically annotate
  ``[Upstream Fix]`` when modifying an upstream ancestor of the focal node.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from momia3.agent.context import (
    build_node_l0_context,
    build_roi_l0_context,
    compact_param_hints,
    compute_cells_qc_flags,
)
from momia3.agent.controller import AgentController, ExecutionScope
from momia3.agent.snapshots import (
    PixelBudgetPolicy,
    VisionAttachment,
    render_detail_crop,
    render_node_diptych,
    render_roi_overlay,
    render_roi_per_channel,
)
from momia3.pipeline.dag import (
    DagEdgeSpec,
    DagExecutionResult,
    DagNodeSpec,
    DagWorkflow,
    build_dag_template,
    topological_sort_dag,
    validate_dag,
)

__all__ = [
    "TOOL_REGISTRY",
    "ToolOutcome",
    "ToolSpec",
    "dispatch_tool",
    "get_tools_for_toolsets",
    "register_tool",
    "to_gemini_tools",
    "to_openai_tools",
]


@dataclass
class ToolOutcome:
    """Structured result returned by an atomic Harness tool."""

    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    attachments: list[VisionAttachment] = field(default_factory=list)
    workflow_mutated: bool = False
    edited_nodes: list[str] = field(default_factory=list)
    upstream_fix_nodes: list[str] = field(default_factory=list)
    confirmation_required: bool = False
    error: str | None = None

    def to_text_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": self.ok}
        if self.data:
            out["data"] = self.data
        if self.workflow_mutated:
            out["workflow_mutated"] = True
            out["edited_nodes"] = list(self.edited_nodes)
        if self.upstream_fix_nodes:
            out["upstream_fix_nodes"] = list(self.upstream_fix_nodes)
        if self.confirmation_required:
            out["confirmation_required"] = True
        if self.error:
            out["error"] = self.error
        return out


@dataclass(frozen=True)
class ToolSpec:
    """Descriptor for one atomic tool in :data:`TOOL_REGISTRY`."""

    name: str
    toolset: str
    description: str
    params_model: type[BaseModel]
    handler: Callable[[AgentController, Any], ToolOutcome]
    requires_confirmation: bool = False


TOOL_REGISTRY: dict[str, ToolSpec] = {}


def register_tool(
    name: str,
    *,
    toolset: str,
    description: str,
    params_model: type[BaseModel],
    requires_confirmation: bool = False,
) -> Callable[[Callable[[AgentController, Any], ToolOutcome]], Callable[[AgentController, Any], ToolOutcome]]:
    """Decorator registering an atomic Harness tool under ``name``."""

    def _decorator(fn: Callable[[AgentController, Any], ToolOutcome]) -> Callable[[AgentController, Any], ToolOutcome]:
        TOOL_REGISTRY[name] = ToolSpec(
            name=name,
            toolset=toolset,
            description=description,
            params_model=params_model,
            handler=fn,
            requires_confirmation=requires_confirmation,
        )
        return fn

    return _decorator


def get_tools_for_toolsets(
    toolsets: Sequence[str] | None = ("workspace", "image_dag"),
) -> list[ToolSpec]:
    """Return tools belonging to the requested ``toolsets`` (or all when None)."""
    if toolsets is None:
        return list(TOOL_REGISTRY.values())
    allowed = set(toolsets)
    return [spec for spec in TOOL_REGISTRY.values() if spec.toolset in allowed]


def to_openai_tools(
    toolsets: Sequence[str] | None = ("workspace", "image_dag"),
) -> list[dict[str, Any]]:
    """Export active tools in OpenAI/Qwen/DeepSeek function-calling JSON schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.params_model.model_json_schema(),
            },
        }
        for spec in get_tools_for_toolsets(toolsets)
    ]


def to_gemini_tools(
    toolsets: Sequence[str] | None = ("workspace", "image_dag"),
) -> list[dict[str, Any]]:
    """Export active tools as Gemini ``function_declarations`` dictionaries."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.params_model.model_json_schema(),
        }
        for spec in get_tools_for_toolsets(toolsets)
    ]


def _format_validation_error(exc: ValidationError, model: type[BaseModel]) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {err.get('msg')}")
    valid_fields = list(model.model_fields.keys())
    return f"Parameter validation failed ({'; '.join(parts)}). Valid fields: {valid_fields}"


def dispatch_tool(
    controller: AgentController,
    name: str,
    raw_args: Mapping[str, Any] | None = None,
) -> ToolOutcome:
    """Validate arguments and execute a registered tool with self-correcting errors."""
    spec = TOOL_REGISTRY.get(name)
    if spec is None:
        return ToolOutcome(
            ok=False,
            error=f"Unknown tool {name!r}. Available: {sorted(TOOL_REGISTRY.keys())}",
        )
    try:
        parsed = spec.params_model.model_validate(dict(raw_args or {}))
    except ValidationError as exc:
        return ToolOutcome(ok=False, error=_format_validation_error(exc, spec.params_model))

    try:
        return spec.handler(controller, parsed)
    except PermissionError as exc:
        return ToolOutcome(ok=False, confirmation_required=True, error=str(exc))
    except Exception as exc:
        return ToolOutcome(ok=False, error=f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ancestors_of(workflow: DagWorkflow, target_id: str) -> set[str]:
    parents: dict[str, list[str]] = {n.id: [] for n in workflow.nodes}
    for e in workflow.edges:
        if e.dst_node in parents and e.src_node in parents:
            parents[e.dst_node].append(e.src_node)
    seen: set[str] = set()
    stack = list(parents.get(target_id, []))
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(parents.get(cur, []))
    return seen


def _evaluate_qc(
    result: DagExecutionResult,
    focus_node_id: str | None = None,
    *,
    pixel_microns: float | None = None,
) -> dict[str, Any]:
    fid = focus_node_id or result.focused_node_id
    fout = result.node_outputs.get(fid) if fid else None
    lbl = fout.data if (fout is not None and fout.kind == "labels") else None
    mask = fout.data if (fout is not None and fout.kind == "mask") else None
    if lbl is None and mask is None:
        # Fall back to the latest labels/mask output in execution result
        for out in reversed(list(result.node_outputs.values())):
            if out.kind == "labels" and isinstance(out.data, np.ndarray):
                lbl = out.data
                break
            if out.kind == "mask" and isinstance(out.data, np.ndarray) and mask is None:
                mask = out.data
    qc = compute_cells_qc_flags(
        result.cells_table,
        lbl,
        mask=mask,
        pixel_microns=pixel_microns,
    )
    return qc.to_dict()


def _auto_layout_nodes(workflow: DagWorkflow) -> None:
    """Assign deterministic left-to-right coordinates by topological depth."""
    try:
        order = topological_sort_dag(workflow)
    except ValueError:
        return
    nmap = workflow.node_map()
    incoming: dict[str, list[str]] = {nid: [] for nid in order}
    for e in workflow.edges:
        if e.src_node in nmap and e.dst_node in nmap:
            incoming[e.dst_node].append(e.src_node)
    depth: dict[str, int] = {}
    for nid in order:
        ups = incoming[nid]
        depth[nid] = (max(depth.get(u, 0) for u in ups) + 1) if ups else 0
    by_col: dict[int, list[str]] = {}
    for nid in order:
        by_col.setdefault(depth[nid], []).append(nid)
    for col, nids in by_col.items():
        for row, nid in enumerate(nids):
            nmap[nid].x = float(30 + col * 200)
            nmap[nid].y = float(40 + row * 140)


# ---------------------------------------------------------------------------
# Workspace & Navigation Tools
# ---------------------------------------------------------------------------


class InspectProjectParams(BaseModel):
    """Parameters for ``inspect_project``."""


@register_tool(
    "inspect_project",
    toolset="workspace",
    description="Inspect active project/workspace metadata, channels, pixel size, calibrations, and saved pipelines.",
    params_model=InspectProjectParams,
)
def _tool_inspect_project(controller: AgentController, _params: InspectProjectParams) -> ToolOutcome:
    summary = controller.get_project_summary()
    return ToolOutcome(ok=True, data=summary)


class SelectScopeParams(BaseModel):
    """Parameters for ``select_scope``."""

    project_path: str | None = Field(
        None, description="Optional path to a .momia3 Project directory to open"
    )
    image_path: str | None = Field(
        None, description="Optional path to a microscopy image (.tif, .ome.tif, .zarr) to open"
    )
    fov_id: int | None = Field(None, ge=0, description="Optional FOV index in Project")
    frame: int | None = Field(None, ge=0, description="Optional time frame index")
    bounds: tuple[int, int, int, int] | None = Field(
        None,
        description="ROI crop bounds as [y0, y1, x0, x1] in pixel coordinates",
    )


@register_tool(
    "select_scope",
    toolset="workspace",
    description="Open a Project/image or switch active FOV/frame/ROI crop bounds [y0, y1, x0, x1].",
    params_model=SelectScopeParams,
)
def _tool_select_scope(controller: AgentController, params: SelectScopeParams) -> ToolOutcome:
    info: dict[str, Any] = {}
    if params.project_path and hasattr(controller, "load_project"):
        info["loaded_project"] = controller.load_project(
            params.project_path,
            fov_id=params.fov_id or 0,
            frame=params.frame or 0,
        )
    elif params.image_path and hasattr(controller, "load_image"):
        info["loaded_image"] = controller.load_image(
            params.image_path,
            frame=params.frame or 0,
        )
    elif params.fov_id is not None or params.frame is not None:
        fov = params.fov_id if params.fov_id is not None else getattr(controller, "fov_id", 0)
        frm = params.frame if params.frame is not None else getattr(controller, "frame", 0)
        info.update(controller.select_fov(fov, frame=frm))
    if params.bounds is not None:
        y0, y1, x0, x1 = params.bounds
        if y1 <= y0 or x1 <= x0:
            return ToolOutcome(
                ok=False,
                error=f"Invalid bounds {params.bounds}: require y1 > y0 and x1 > x0.",
            )
        clamped = controller.set_bounds((y0, y1, x0, x1))
        info["bounds"] = list(clamped)
    if not info:
        info["bounds"] = list(controller.get_bounds())
    return ToolOutcome(ok=True, data=info)


# ---------------------------------------------------------------------------
# Image DAG & ROI Perception Tools
# ---------------------------------------------------------------------------


class PerceiveRoiParams(BaseModel):
    """Parameters for ``perceive_roi``."""

    include_per_channel: bool = Field(True, description="Include contrast-normalized per-channel view(s)")
    include_overlay: bool = Field(True, description="Include current DAG output overlay when available")
    pack_mode: Literal["grid", "separate", "auto"] = Field(
        "grid",
        description="How to pack multiple channels ('grid' combines 2-4 channels into one aligned image)",
    )


@register_tool(
    "perceive_roi",
    toolset="image_dag",
    description="Capture normalized per-channel ROI image(s), optional current DAG overlay, channel polarity/SNR, and L0 QC.",
    params_model=PerceiveRoiParams,
)
def _tool_perceive_roi(controller: AgentController, params: PerceiveRoiParams) -> ToolOutcome:
    sources = controller.get_sources()
    if not sources:
        return ToolOutcome(ok=False, error="No source images are loaded.")
    bounds = controller.get_bounds()
    px = controller.get_pixel_microns()
    budget = PixelBudgetPolicy(vision_pack_mode=params.pack_mode)

    attachments: list[VisionAttachment] = []
    packet = render_roi_per_channel(
        sources,
        bounds,
        pixel_microns=px,
        budget=budget,
        pack_mode=params.pack_mode,
    )
    if params.include_per_channel:
        attachments.extend(packet.attachments)

    last_res = controller.get_last_result()
    if params.include_overlay and last_res is not None and len(attachments) < budget.max_images_per_turn:
        attachments.append(
            render_roi_overlay(
                sources,
                bounds,
                last_res,
                pixel_microns=px,
                budget=budget,
            )
        )

    l0 = build_roi_l0_context(
        bounds=bounds,
        channel_stats=packet.channels,
        pixel_microns=px,
        workflow=controller.get_workflow(),
        last_result=last_res,
        project_summary=controller.get_project_summary(),
    )
    return ToolOutcome(ok=True, data=l0, attachments=attachments[: budget.max_images_per_turn])


class InspectNodeParams(BaseModel):
    """Parameters for ``inspect_node``."""

    node_id: str = Field(..., description="Target node ID in the current DAG workflow")
    zoom_crop: bool = Field(
        False,
        description="If true, attach a 2x zoomed crop centered on the largest detected QC anomaly",
    )
    hops: int = Field(
        1,
        ge=1,
        le=2,
        description="Upstream/downstream neighborhood depth (1 default, max 2 for upstream attribution)",
    )


@register_tool(
    "inspect_node",
    toolset="image_dag",
    description="Inspect a DAG node's parameters, 1-2 hop lineage, QC flags, and side-by-side Input -> Output diptych.",
    params_model=InspectNodeParams,
)
def _tool_inspect_node(controller: AgentController, params: InspectNodeParams) -> ToolOutcome:
    wf = controller.get_workflow()
    if params.node_id not in wf.node_map():
        return ToolOutcome(
            ok=False,
            error=f"Unknown node_id {params.node_id!r}. Available nodes: {[n.id for n in wf.nodes]}",
        )
    res = controller.get_last_result()
    if res is None or params.node_id not in res.node_outputs:
        res = controller.execute(scope="roi", focus_node_id=params.node_id)

    sources = controller.get_sources()
    bounds = controller.get_bounds()
    catalog = controller.get_catalog()
    px = controller.get_pixel_microns()

    l0 = build_node_l0_context(
        params.node_id,
        wf,
        catalog,
        res,
        max_hops=params.hops,
        pixel_microns=px,
    )
    attachments: list[VisionAttachment] = [
        render_node_diptych(
            params.node_id,
            wf,
            res,
            sources,
            bounds,
            catalog=catalog,
            pixel_microns=px,
        )
    ]

    if params.zoom_crop:
        anomaly = l0.get("qc", {}).get("largest_anomaly_yx")
        if anomaly and sources:
            first_ch = next(iter(sources))
            y0, y1, x0, x1 = bounds
            roi_img = np.asarray(sources[first_ch])[..., y0:y1, x0:x1]
            while roi_img.ndim > 2:
                roi_img = roi_img[0]
            nout = res.node_outputs.get(params.node_id)
            attachments.append(
                render_detail_crop(
                    roi_img,
                    (float(anomaly[0]), float(anomaly[1])),
                    overlay_kind=nout.kind if nout else None,
                    overlay_data=nout.data if nout else None,
                    bounds=bounds,
                    pixel_microns=px,
                )
            )

    return ToolOutcome(ok=True, data=l0, attachments=attachments)


# Bilingual (English + Chinese) domain synonym map so models searching by
# generic CV terms or Chinese microbiology terms reliably discover specialized
# momia3 operators (e.g. "skeleton"/"中轴" -> midline.extract_midlines).
_DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "centerline": ("midline", "extract_midlines"),
    "skeleton": ("midline", "extract_midlines", "skeletonize"),
    "skeletonize": ("midline", "extract_midlines"),
    "axis": ("midline", "extract_midlines", "rod"),
    "length": ("midline", "extract_midlines", "length_binned"),
    "width": ("midline", "extract_midlines"),
    "pole": ("midline", "assign_pole_age"),
    "中轴": ("midline", "extract_midlines"),
    "中线": ("midline", "extract_midlines"),
    "骨架": ("midline", "extract_midlines", "skeletonize"),
    "长度": ("midline", "extract_midlines", "length_binned"),
    "宽度": ("midline", "extract_midlines"),
    "contour": ("outline", "extract_outlines", "curvature"),
    "boundary": ("outline", "find_boundaries", "extract_outlines"),
    "轮廓": ("outline", "extract_outlines"),
    "边界": ("outline", "find_boundaries"),
    "clump": ("declump", "watershed"),
    "touching": ("declump", "watershed"),
    "split": ("declump", "watershed"),
    "粘连": ("declump", "watershed"),
    "拆分": ("declump", "watershed"),
    "spot": ("puncta", "find_puncta", "spot_vs_donut"),
    "spots": ("puncta", "find_puncta", "spot_vs_donut"),
    "foci": ("puncta", "find_puncta", "spot_vs_donut"),
    "blob": ("find_puncta", "blob_log", "blob_dog"),
    "fish": ("spot_vs_donut", "decode_barcodes", "find_puncta"),
    "donut": ("spot_vs_donut",),
    "photometry": ("spot_vs_donut", "intensity_stats"),
    "斑点": ("find_puncta", "spot_vs_donut"),
    "荧光点": ("find_puncta", "spot_vs_donut"),
    "测光": ("spot_vs_donut", "intensity_stats"),
    "inshade": ("curvature_shape_space", "curvature_shape_descriptors"),
    "shape": ("curvature_shape_space", "efd_shape_space", "outline"),
    "曲率": ("curvature_shape_space", "curvature_shape_descriptors", "curvature_propagation"),
    "形状": ("curvature_shape_space", "efd_shape_space"),
    "intrinsic": ("intrinsic_fields", "w4_repaired", "geometry"),
    "geodesic": ("mask_position_fields", "intrinsic_fields", "geoecc_sqrt2", "w4_repaired"),
    "eccentricity": ("mask_position_fields", "geoecc_sqrt2"),
    "geoecc": ("mask_position_fields", "geoecc_sqrt2"),
    "reldepth": ("mask_position_fields",),
    "fill": ("mask_position_fields",),
    "midarc": ("mask_position_fields", "canonical_coordinates"),
    "canonical": ("canonical_coordinates", "mask_position_fields"),
    "divergence": ("intrinsic_fields",),
    "w4": ("intrinsic_fields",),
    "w1": ("intrinsic_fields",),
    "内禀": ("intrinsic_fields", "geometry"),
    "内禀几何": ("intrinsic_fields", "mask_position_fields"),
    "几何场": ("intrinsic_fields", "mask_position_fields"),
    "测地": ("mask_position_fields", "intrinsic_fields", "geoecc_sqrt2"),
    "偏心率": ("mask_position_fields", "geoecc_sqrt2"),
    "相对深度": ("mask_position_fields",),
    "填充率": ("mask_position_fields",),
    "曲率传播": ("curvature_propagation", "intrinsic_fields"),
    "规范坐标": ("canonical_coordinates", "mask_position_fields"),
    "弧长中点": ("canonical_coordinates", "mask_position_fields"),
    "几何特征": ("extract_geometry_table", "intrinsic_fields", "mask_position_fields"),
    "deconv": ("deconvolve", "richardson_lucy", "deconwolf"),
    "deconvolution": ("deconvolve",),
    "psf": ("deconvolve",),
    "反卷积": ("deconvolve",),
    "去卷积": ("deconvolve",),
    "flatfield": ("apply_basic", "vignetting_correct", "background"),
    "平场": ("apply_basic", "vignetting_correct"),
    "去背景": ("background_correct", "rolling_ball_background_fft", "wavelet_background"),
    "背景": ("background_correct", "rolling_ball_background_fft"),
    "unmix": ("picasso",),
    "bleedthrough": ("picasso",),
    "解混": ("picasso",),
    "串色": ("picasso",),
    "drift": ("drift_corr_global", "drift_correct"),
    "align": ("drift_corr_global", "drift_correct"),
    "漂移": ("drift_corr_global", "drift_correct"),
    "配准": ("drift_corr_global", "drift_correct"),
    "binarize": ("threshold_segment",),
    "阈值": ("threshold_segment",),
    "二值化": ("threshold_segment",),
    "分割": ("threshold_segment", "ai_segment", "omnipose", "declump"),
    "去噪": ("denoise", "gaussian_blur", "median_filter"),
    "滤波": ("denoise", "gaussian_blur", "ridge_filter", "edge_filter"),
    "反色": ("invert_intensity", "invert_mask"),
    "连通域": ("mask_to_labels",),
    "掩膜": ("labels_to_mask", "mask_to_labels", "binary_morphology"),
    "质控": ("image_qc", "mask_qc"),
    "清晰度": ("image_qc",),
    "离焦": ("image_qc",),
    "模型": ("ai_segment", "omnipose_frame"),
    "降维": ("embed_pca_umap",),
    "聚类": ("embed_pca_umap",),
}


def _expand_query_terms(query: str) -> tuple[list[str], list[str]]:
    """Split a query into direct tokens and expanded domain synonym tokens."""
    import re

    q = query.strip().lower()
    if not q:
        return [], []
    # Split on whitespace/punctuation while preserving CJK phrases and ASCII words
    raw_tokens = [t for t in re.split(r"[\s,;/|+]+", q) if t]
    direct: list[str] = []
    expanded: list[str] = []
    for tok in raw_tokens:
        direct.append(tok)
        if tok in _DOMAIN_SYNONYMS:
            expanded.extend(_DOMAIN_SYNONYMS[tok])
        # Also match CJK substrings inside longer Chinese queries (e.g. "提取细胞中轴")
        for key, syns in _DOMAIN_SYNONYMS.items():
            if not key.isascii() and key in tok and key != tok:
                expanded.extend(syns)
    # Deduplicate preserving order
    direct = list(dict.fromkeys(direct))
    expanded = [t for t in dict.fromkeys(expanded) if t not in direct]
    return direct, expanded


class SearchOpsParams(BaseModel):
    """Parameters for ``search_ops``."""

    query: str = Field(
        "",
        description="English or Chinese keywords matching op name, subgroup, synonyms, or description",
    )
    category: str = Field("", description="Optional category filter (enhance, segment, geometry, measure, characterize)")
    tier: Literal["all", "core", "advanced"] = Field(
        "all", description="Filter by progressive-disclosure tier (core operators are always ranked first)"
    )
    limit: int = Field(10, ge=1, le=20, description="Maximum results to return")


@register_tool(
    "search_ops",
    toolset="image_dag",
    description="Search registered DAG operators by English/Chinese keywords, domain synonyms, category, or tier (L1 lookup).",
    params_model=SearchOpsParams,
)
def _tool_search_ops(controller: AgentController, params: SearchOpsParams) -> ToolOutcome:
    catalog = controller.get_catalog()
    direct_tokens, syn_tokens = _expand_query_terms(params.query)
    cat = params.category.strip().lower()

    scored: list[tuple[float, int, str, Any]] = []
    for desc in catalog.values():
        if not desc.available:
            continue
        if params.tier != "all" and desc.tier != params.tier:
            continue
        if cat and str(desc.category).lower() != cat:
            continue

        op_low = desc.op.lower()
        short_low = desc.short_name.lower()
        hay = f"{op_low} {short_low} {desc.group} {desc.subgroup} {desc.origin} {desc.tier} {desc.description}".lower()

        if direct_tokens or syn_tokens:
            score = 0.0
            for tok in direct_tokens:
                if tok == op_low or tok == short_low:
                    score += 8.0
                elif tok in op_low or tok in short_low:
                    score += 5.0
                elif tok in hay:
                    score += 3.0
            for syn in syn_tokens:
                if syn in op_low or syn in short_low:
                    score += 4.5
                elif syn in hay:
                    score += 2.0
            if score <= 0.0:
                continue
            # Prefer specialized core & momia3 ops over generic approximations
            if desc.tier == "core":
                score += 1.5
            if "momia3" in desc.origin.lower():
                score += 0.5
        else:
            score = 1.5 if desc.tier == "core" else 0.0

        scored.append((score, 0 if desc.tier == "core" else 1, desc.op, desc))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    matches: list[dict[str, Any]] = []
    for _score, _t, _op, desc in scored[: params.limit]:
        matches.append(
            {
                "op": desc.op,
                "category": desc.category,
                "tier": desc.tier,
                "inputs": [f"{p.name}:{p.kind}{'' if p.required else '?'}" for p in desc.inputs],
                "outputs": [f"{p.name}:{p.kind}" for p in desc.outputs],
                "description": desc.description[:120],
                "params": compact_param_hints(desc.params_model, desc.default_params),
            }
        )
    return ToolOutcome(
        ok=True,
        data={"count": len(matches), "ops": matches},
    )


class SelectStarterFrameworkParams(BaseModel):
    """Parameters for ``select_starter_framework``."""

    template_name: Literal["Phase Bacteria", "Dual-Channel Blobs"] = Field(
        "Phase Bacteria",
        description="Starter DAG template name",
    )
    primary_channel: str | None = Field(
        None,
        description="Primary segmentation channel name (defaults to first source channel)",
    )
    secondary_channel: str | None = Field(
        None,
        description="Optional secondary fluorescence channel name",
    )
    dark_foreground: bool | None = Field(
        None,
        description="Override foreground polarity on primary threshold node (true for dark phase cells)",
    )


@register_tool(
    "select_starter_framework",
    toolset="image_dag",
    description="Instantiate a starter DAG workflow wired to active channels and run an initial ROI evaluation.",
    params_model=SelectStarterFrameworkParams,
)
def _tool_select_starter_framework(
    controller: AgentController,
    params: SelectStarterFrameworkParams,
) -> ToolOutcome:
    sources = controller.get_sources()
    ch_names = list(sources.keys()) or ["Phase"]
    p_ch = params.primary_channel if (params.primary_channel and params.primary_channel in ch_names) else ch_names[0]
    s_ch = (
        params.secondary_channel
        if (params.secondary_channel and params.secondary_channel in ch_names)
        else (ch_names[1] if len(ch_names) > 1 else p_ch)
    )

    wf = build_dag_template(params.template_name, [p_ch, s_ch])
    px = controller.get_pixel_microns()
    for node in wf.nodes:
        if node.op == "gui.multi_measure" and px is not None:
            node.params["pixel_microns"] = float(px)
        if params.dark_foreground is not None and node.op == "segment.threshold_segment":
            if node.id in ("thresh", "seg_ph"):
                node.params["dark_foreground"] = bool(params.dark_foreground)
                if not params.dark_foreground and float(node.params.get("local_offset", 0.0)) > 0:
                    node.params["local_offset"] = -abs(float(node.params["local_offset"]))

    rec = controller.set_workflow(
        wf,
        description=f"Starter framework: {params.template_name}",
        edited_nodes=[n.id for n in wf.nodes],
    )
    res = controller.execute(scope="roi", focus_node_id=wf.active_node)
    qc = _evaluate_qc(res, wf.active_node, pixel_microns=px)
    atts: list[VisionAttachment] = []
    if sources:
        atts.append(
            render_roi_overlay(
                sources,
                controller.get_bounds(),
                res,
                focus_node_id=wf.active_node,
                pixel_microns=px,
            )
        )
    return ToolOutcome(
        ok=True,
        workflow_mutated=True,
        edited_nodes=rec.edited_nodes,
        attachments=atts,
        data={
            "workflow_name": wf.name,
            "active_node": wf.active_node,
            "nodes": [{"id": n.id, "op": n.op} for n in wf.nodes],
            "qc": qc,
        },
    )


class PatchNodeParamsInput(BaseModel):
    """Parameters for ``patch_node_params``."""

    node_id: str = Field(..., description="ID of the node whose parameters will be patched")
    params: dict[str, Any] = Field(..., description="Partial parameter dictionary to merge and validate")
    auto_run: bool = Field(True, description="Re-run ROI preview immediately and return QC + diptych")


@register_tool(
    "patch_node_params",
    toolset="image_dag",
    description="Update parameters on one DAG node with Pydantic validation, undo tracking, and instant ROI re-evaluation.",
    params_model=PatchNodeParamsInput,
)
def _tool_patch_node_params(controller: AgentController, params: PatchNodeParamsInput) -> ToolOutcome:
    wf = controller.get_workflow()
    nmap = wf.node_map()
    node = nmap.get(params.node_id)
    if node is None:
        return ToolOutcome(
            ok=False,
            error=f"Unknown node_id {params.node_id!r}. Available: {[n.id for n in wf.nodes]}",
        )
    catalog = controller.get_catalog()
    desc = catalog.get(node.op)
    if desc is None:
        return ToolOutcome(ok=False, error=f"Operator {node.op!r} is not in the DAG catalog.")

    merged = dict(node.params)
    merged.update(params.params)
    try:
        validated = desc.params_model.model_validate(merged)
    except ValidationError as exc:
        hints = compact_param_hints(desc.params_model, node.params)
        return ToolOutcome(
            ok=False,
            error=f"{_format_validation_error(exc, desc.params_model)} | Constraints: {hints}",
        )

    node.params = validated.model_dump(mode="json")
    focal_before = controller.get_focus_node_id()
    upstream_fix: list[str] = []
    if focal_before and params.node_id != focal_before and params.node_id in _ancestors_of(wf, focal_before):
        upstream_fix.append(params.node_id)

    tag = (
        f"[Upstream Fix] Patched {params.node_id} ({node.op})"
        if upstream_fix
        else f"Patched {params.node_id} ({node.op})"
    )
    controller.set_workflow(
        wf,
        description=tag,
        edited_nodes=[params.node_id],
        upstream_fix_nodes=upstream_fix,
    )

    out_data: dict[str, Any] = {
        "node_id": params.node_id,
        "op": node.op,
        "params": node.params,
        "upstream_fix": bool(upstream_fix),
    }
    atts: list[VisionAttachment] = []
    if params.auto_run and controller.get_sources():
        res = controller.execute(scope="roi", focus_node_id=params.node_id)
        out_data["summary"] = res.node_outputs[params.node_id].summary if params.node_id in res.node_outputs else ""
        out_data["qc"] = _evaluate_qc(
            res,
            params.node_id,
            pixel_microns=controller.get_pixel_microns(),
        )
        atts.append(
            render_node_diptych(
                params.node_id,
                wf,
                res,
                controller.get_sources(),
                controller.get_bounds(),
                catalog=catalog,
                pixel_microns=controller.get_pixel_microns(),
            )
        )

    return ToolOutcome(
        ok=True,
        data=out_data,
        attachments=atts,
        workflow_mutated=True,
        edited_nodes=[params.node_id],
        upstream_fix_nodes=upstream_fix,
    )


class GraphNodeAdd(BaseModel):
    """Node addition spec for ``edit_workflow_graph``."""

    id: str = Field(..., description="Unique node ID")
    op: str = Field(..., description="Registered DAG operator name from search_ops")
    title: str | None = Field(None, description="Optional display title")
    params: dict[str, Any] = Field(default_factory=dict, description="Initial parameter overrides")


class GraphEdgeWire(BaseModel):
    """Edge wiring spec for ``edit_workflow_graph``."""

    src_node: str
    src_port: str
    dst_node: str
    dst_port: str


class EditWorkflowGraphParams(BaseModel):
    """Parameters for ``edit_workflow_graph``."""

    add_nodes: list[GraphNodeAdd] = Field(default_factory=list)
    remove_nodes: list[str] = Field(default_factory=list)
    add_edges: list[GraphEdgeWire] = Field(default_factory=list)
    remove_edges: list[GraphEdgeWire] = Field(default_factory=list)
    set_bypass: dict[str, bool] = Field(default_factory=dict)
    active_node: str | None = Field(None, description="Optional node ID to focus after edit")
    auto_run: bool = Field(True, description="Re-run ROI preview if graph is valid")


@register_tool(
    "edit_workflow_graph",
    toolset="image_dag",
    description="Atomically add/remove nodes, wire/unwire edges, or toggle bypass with strict port & cycle validation.",
    params_model=EditWorkflowGraphParams,
)
def _tool_edit_workflow_graph(controller: AgentController, params: EditWorkflowGraphParams) -> ToolOutcome:
    wf = controller.get_workflow()
    catalog = controller.get_catalog()
    edited: list[str] = []

    for item in params.add_nodes:
        if item.id in wf.node_map():
            return ToolOutcome(ok=False, error=f"Node id {item.id!r} already exists in workflow.")
        desc = catalog.get(item.op)
        if desc is None:
            return ToolOutcome(
                ok=False,
                error=f"Unknown operator {item.op!r}. Use search_ops() to find valid operators.",
            )
        merged = dict(desc.default_params)
        merged.update(item.params)
        try:
            validated = desc.params_model.model_validate(merged)
        except ValidationError as exc:
            return ToolOutcome(ok=False, error=_format_validation_error(exc, desc.params_model))
        wf.nodes.append(
            DagNodeSpec(
                id=item.id,
                op=item.op,
                title=item.title or desc.short_name,
                params=validated.model_dump(mode="json"),
            )
        )
        edited.append(item.id)

    remove_set = set(params.remove_nodes)
    if remove_set:
        wf.nodes = [n for n in wf.nodes if n.id not in remove_set]
        wf.edges = [e for e in wf.edges if e.src_node not in remove_set and e.dst_node not in remove_set]
        edited.extend(sorted(remove_set))

    for re_edge in params.remove_edges:
        wf.edges = [
            e
            for e in wf.edges
            if not (
                e.src_node == re_edge.src_node
                and e.src_port == re_edge.src_port
                and e.dst_node == re_edge.dst_node
                and e.dst_port == re_edge.dst_port
            )
        ]

    for ae in params.add_edges:
        # Replace any existing edge connected to the same destination port
        wf.edges = [
            e for e in wf.edges if not (e.dst_node == ae.dst_node and e.dst_port == ae.dst_port)
        ]
        wf.edges.append(DagEdgeSpec(ae.src_node, ae.src_port, ae.dst_node, ae.dst_port))
        if ae.dst_node not in edited:
            edited.append(ae.dst_node)

    nmap = wf.node_map()
    for nid, flag in params.set_bypass.items():
        if nid not in nmap:
            return ToolOutcome(ok=False, error=f"set_bypass references missing node {nid!r}.")
        nmap[nid].bypass = bool(flag)
        if nid not in edited:
            edited.append(nid)

    if params.active_node is not None:
        if params.active_node not in nmap:
            return ToolOutcome(ok=False, error=f"active_node {params.active_node!r} not found.")
        wf.active_node = params.active_node
    elif wf.active_node not in nmap:
        wf.active_node = wf.nodes[-1].id if wf.nodes else None

    errors = validate_dag(wf, catalog)
    if errors:
        return ToolOutcome(
            ok=False,
            error="Workflow edit rejected (graph unchanged): " + " | ".join(errors),
        )

    _auto_layout_nodes(wf)
    controller.set_workflow(wf, description="Edited workflow graph", edited_nodes=edited)

    data: dict[str, Any] = {
        "nodes": [{"id": n.id, "op": n.op, "bypass": n.bypass} for n in wf.nodes],
        "edges": [
            f"{e.src_node}.{e.src_port}->{e.dst_node}.{e.dst_port}" for e in wf.edges
        ],
        "active_node": wf.active_node,
    }
    atts: list[VisionAttachment] = []
    if params.auto_run and controller.get_sources() and wf.nodes:
        res = controller.execute(scope="roi", focus_node_id=wf.active_node)
        data["qc"] = _evaluate_qc(
            res,
            wf.active_node,
            pixel_microns=controller.get_pixel_microns(),
        )
        atts.append(
            render_roi_overlay(
                controller.get_sources(),
                controller.get_bounds(),
                res,
                focus_node_id=wf.active_node,
                pixel_microns=controller.get_pixel_microns(),
            )
        )
    return ToolOutcome(
        ok=True,
        data=data,
        attachments=atts,
        workflow_mutated=True,
        edited_nodes=edited,
    )


class RunAndEvaluateParams(BaseModel):
    """Parameters for ``run_and_evaluate``."""

    scope: ExecutionScope = Field("roi", description="Execution scope ('roi' fast preview or 'fov' full frame)")
    focus_node_id: str | None = Field(None, description="Optional node ID to focus and overlay")
    include_overlay: bool = Field(True, description="Attach rendered overlay image")


@register_tool(
    "run_and_evaluate",
    toolset="image_dag",
    description="Execute current DAG over the active ROI (or full FOV) and return deterministic QC telemetry and overlay.",
    params_model=RunAndEvaluateParams,
)
def _tool_run_and_evaluate(controller: AgentController, params: RunAndEvaluateParams) -> ToolOutcome:
    res = controller.execute(scope=params.scope, focus_node_id=params.focus_node_id)
    fid = params.focus_node_id or res.focused_node_id
    node_summaries = {
        nid: {
            "op": out.op,
            "summary": out.summary,
            "elapsed_ms": round(out.elapsed_ms, 2),
            "cached": out.cached,
        }
        for nid, out in res.node_outputs.items()
    }
    data = {
        "scope": params.scope,
        "bounds_yxyx": list(res.bounds),
        "total_ms": round(res.total_ms, 2),
        "focused_node_id": fid,
        "nodes": node_summaries,
        "qc": _evaluate_qc(res, fid, pixel_microns=controller.get_pixel_microns()),
    }
    atts: list[VisionAttachment] = []
    if params.include_overlay and controller.get_sources():
        atts.append(
            render_roi_overlay(
                controller.get_sources(),
                res.bounds,
                res,
                focus_node_id=fid,
                pixel_microns=controller.get_pixel_microns(),
            )
        )
    return ToolOutcome(ok=True, data=data, attachments=atts)


class CompileProjectPipelineParams(BaseModel):
    """Parameters for ``compile_project_pipeline``."""

    name: str = Field(..., min_length=1, description="Pipeline identifier (stored under Project/pipelines/<name>.json)")
    overwrite: bool = Field(False, description="Whether to overwrite an existing saved pipeline")


@register_tool(
    "compile_project_pipeline",
    toolset="image_dag",
    requires_confirmation=True,
    description="Compile the validated DAG workflow into deterministic JSON and save it to Project/pipelines/ (requires confirmation).",
    params_model=CompileProjectPipelineParams,
)
def _tool_compile_project_pipeline(
    controller: AgentController,
    params: CompileProjectPipelineParams,
) -> ToolOutcome:
    payload = controller.compile_pipeline(params.name, overwrite=params.overwrite)
    saved_path = payload.get("saved_path")
    base_data = {
        "name": params.name,
        "n_steps": len(payload.get("steps", [])),
        "saved_path": saved_path,
        "pipeline_preview": payload,
    }
    if not saved_path:
        return ToolOutcome(
            ok=False,
            error=(
                "No momia3.Project is attached, so the pipeline was NOT saved to disk. "
                "Open a Project via select_scope(project_path=...) before calling "
                "compile_project_pipeline (see data.pipeline_preview or resource "
                "'momia3://workflow/current' for the in-memory JSON)."
            ),
            data=base_data,
        )
    return ToolOutcome(ok=True, data=base_data)
