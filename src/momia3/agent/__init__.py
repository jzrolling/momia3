"""Headless, Qt-free Vision-First Agent Harness for ``momia3``.

Provides multimodal snapshot rendering (:mod:`momia3.agent.snapshots`),
tiered L0/L1 context & explicit QC telemetry (:mod:`momia3.agent.context`),
headless/GUI-bridged execution controllers (:mod:`momia3.agent.controller`),
and domain-scoped atomic tools (:mod:`momia3.agent.tools`).
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    # context
    "CONTEXT_PROVIDERS": ("momia3.agent.context", "CONTEXT_PROVIDERS"),
    "ContextProvider": ("momia3.agent.context", "ContextProvider"),
    "QcTelemetry": ("momia3.agent.context", "QcTelemetry"),
    "build_node_l0_context": ("momia3.agent.context", "build_node_l0_context"),
    "build_roi_l0_context": ("momia3.agent.context", "build_roi_l0_context"),
    "compact_param_hints": ("momia3.agent.context", "compact_param_hints"),
    "compute_cells_qc_flags": ("momia3.agent.context", "compute_cells_qc_flags"),
    "prune_conversation_images": ("momia3.agent.context", "prune_conversation_images"),
    "register_context_provider": ("momia3.agent.context", "register_context_provider"),
    # controller
    "ActionRecord": ("momia3.agent.controller", "ActionRecord"),
    "AgentController": ("momia3.agent.controller", "AgentController"),
    "AsyncJobHandle": ("momia3.agent.controller", "AsyncJobHandle"),
    "ExecutionScope": ("momia3.agent.controller", "ExecutionScope"),
    "HeadlessController": ("momia3.agent.controller", "HeadlessController"),
    # harness
    "AgentEvent": ("momia3.agent.harness", "AgentEvent"),
    "AgentSession": ("momia3.agent.harness", "AgentSession"),
    "CancelToken": ("momia3.agent.harness", "CancelToken"),
    "build_system_prompt": ("momia3.agent.harness", "build_system_prompt"),
    # mcp_server
    "McpServer": ("momia3.agent.mcp_server", "McpServer"),
    "serve_stdio": ("momia3.agent.mcp_server", "serve_stdio"),
    # providers
    "AgentProfile": ("momia3.agent.providers", "AgentProfile"),
    "GeminiBackend": ("momia3.agent.providers", "GeminiBackend"),
    "LLMBackend": ("momia3.agent.providers", "LLMBackend"),
    "OpenAICompatBackend": ("momia3.agent.providers", "OpenAICompatBackend"),
    "ProviderToolCall": ("momia3.agent.providers", "ProviderToolCall"),
    "StreamChunk": ("momia3.agent.providers", "StreamChunk"),
    "build_backend": ("momia3.agent.providers", "build_backend"),
    "default_agent_profiles": ("momia3.agent.providers", "default_agent_profiles"),
    "load_agent_profiles": ("momia3.agent.providers", "load_agent_profiles"),
    "save_agent_profiles": ("momia3.agent.providers", "save_agent_profiles"),
    # snapshots
    "SNAPSHOT_RENDERERS": ("momia3.agent.snapshots", "SNAPSHOT_RENDERERS"),
    "ChannelStats": ("momia3.agent.snapshots", "ChannelStats"),
    "PerChannelPacket": ("momia3.agent.snapshots", "PerChannelPacket"),
    "PixelBudgetPolicy": ("momia3.agent.snapshots", "PixelBudgetPolicy"),
    "SnapshotKind": ("momia3.agent.snapshots", "SnapshotKind"),
    "VisionAttachment": ("momia3.agent.snapshots", "VisionAttachment"),
    "analyze_channel_slice": ("momia3.agent.snapshots", "analyze_channel_slice"),
    "register_snapshot_renderer": ("momia3.agent.snapshots", "register_snapshot_renderer"),
    "render_detail_crop": ("momia3.agent.snapshots", "render_detail_crop"),
    "render_node_diptych": ("momia3.agent.snapshots", "render_node_diptych"),
    "render_roi_overlay": ("momia3.agent.snapshots", "render_roi_overlay"),
    "render_roi_per_channel": ("momia3.agent.snapshots", "render_roi_per_channel"),
    # tools
    "TOOL_REGISTRY": ("momia3.agent.tools", "TOOL_REGISTRY"),
    "ToolOutcome": ("momia3.agent.tools", "ToolOutcome"),
    "ToolSpec": ("momia3.agent.tools", "ToolSpec"),
    "dispatch_tool": ("momia3.agent.tools", "dispatch_tool"),
    "get_tools_for_toolsets": ("momia3.agent.tools", "get_tools_for_toolsets"),
    "register_tool": ("momia3.agent.tools", "register_tool"),
    "to_gemini_tools": ("momia3.agent.tools", "to_gemini_tools"),
    "to_openai_tools": ("momia3.agent.tools", "to_openai_tools"),
}

__all__ = sorted(_LAZY_ATTRS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
