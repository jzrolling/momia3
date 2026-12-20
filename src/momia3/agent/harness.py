"""Streaming Agent Harness loop (``AgentSession``) with ``Iterator[AgentEvent]``.

Designed for lightweight VLM / MoE models:
- Guides reasoning via a compact 3-step Structured CoT system prompt
  (Visual Observation -> Root Cause -> Minimal Action), without hardcoding
  operator names or domain logic.
- Streams real-time ``AgentEvent`` items (``status``, ``text_delta``,
  ``tool_call``, ``tool_result``, ``vision_attached``, ``workflow_mutated``,
  ``confirm_required``, ``done``, ``error``) and respects ``CancelToken``.
- Enforces turn budgets and sliding-window visual pruning.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Mapping, Sequence

from momia3.agent.context import prune_conversation_images
from momia3.agent.controller import AgentController
from momia3.agent.providers import AgentProfile, LLMBackend, ProviderToolCall, redact_secrets
from momia3.agent.snapshots import VisionAttachment
from momia3.agent.tools import dispatch_tool, to_openai_tools

__all__ = [
    "AgentEvent",
    "AgentSession",
    "CancelToken",
    "build_system_prompt",
]

EventKind = Literal[
    "status",
    "text_delta",
    "tool_call",
    "tool_result",
    "vision_attached",
    "workflow_mutated",
    "confirm_required",
    "done",
    "error",
]


class CancelToken:
    """Thread-safe cancellation flag shared between UI/caller and AgentSession."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


@dataclass
class AgentEvent:
    """One streaming event yielded by :meth:`AgentSession.run_turn`."""

    kind: EventKind
    text: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    attachments: list[VisionAttachment] = field(default_factory=list)
    edited_nodes: list[str] = field(default_factory=list)
    upstream_fix_nodes: list[str] = field(default_factory=list)


def build_core_capability_map(catalog: Mapping[str, Any] | None) -> str:
    """Build a compact (~350-token) grouped directory of available ``core`` operators.

    Dynamically generated from the live catalog so specialized ``momia3`` ops
    (e.g. ``midline.extract_midlines``, ``outline.extract_outlines``,
    ``characterize.spot_vs_donut``) and external plugins are visible on turn 1
    without hardcoding.
    """
    if not catalog:
        return ""
    by_sub: dict[str, list[str]] = {}
    for desc in catalog.values():
        if not getattr(desc, "available", True):
            continue
        if getattr(desc, "tier", "core") != "core":
            continue
        op_name = str(getattr(desc, "op", ""))
        if not op_name or op_name == "gui.channel_source":
            continue
        sub = str(getattr(desc, "subgroup", "General"))
        by_sub.setdefault(sub, []).append(op_name)
    if not by_sub:
        return ""
    lines = ["Core momia3 Operator Map (call search_ops() for full params or advanced ops):"]
    for sub, ops in by_sub.items():
        lines.append(f"- {sub}: {', '.join(ops)}")
    return "\n".join(lines)


def build_system_prompt(
    toolsets: Sequence[str] = ("workspace", "image_dag"),
    *,
    catalog: Mapping[str, Any] | None = None,
) -> str:
    """Build compact domain-guided system instructions with dynamic core operator map."""
    scope_desc = ", ".join(toolsets)
    cap_map = build_core_capability_map(catalog)
    cap_section = f"\n\n{cap_map}" if cap_map else ""
    return (
        "You are the momia3 Microbial Microscopy Workflow Copilot.\n"
        f"Active toolsets: [{scope_desc}].\n\n"
        "Follow this strict 3-step reasoning discipline on every turn:\n"
        "1. Visual Observation: Describe what you observe in the left/right panels or per-channel grid "
        "(foreground polarity, debris, unsplit cell clumps, scale) alongside host QC telemetry.\n"
        "2. Root Cause: Diagnose whether the issue lies in the focused node's parameters or in an "
        "upstream node (e.g. threshold/blur feeding declump/midline). Use inspect_node(hops=2) or "
        "search_ops() only when needed.\n"
        "3. Minimal Action: Make the smallest targeted parameter/graph edit, re-evaluate on the ROI, "
        "and clearly report any upstream fixes.\n\n"
        "Rules:\n"
        "- Prefer momia3's specialized microscopy operators over generic approximations "
        "(e.g. use `midline.extract_midlines` / `outline.extract_outlines` for cell centerlines, "
        "contours, length/width/poles instead of raw `skeletonize`; use `segment.declump` for "
        "touching rods; use `characterize.spot_vs_donut` for puncta photometry).\n"
        "- Never invent operator names or parameter fields; check the Core Operator Map below and "
        "query search_ops() (supports English & Chinese keywords) for exact parameter schemas.\n"
        "- Respect host QC metrics (n_objects, fg_fraction, clumps) rather than guessing counts.\n"
        "- Respond in the same language as the user's request (e.g. Chinese, English, Japanese, etc.), "
        "while keeping operator names and parameter keys exact.\n"
        "- Format replies with clean Markdown (short headings, bullets, inline `code`) and stay concise."
        f"{cap_section}"
    )


class AgentSession:
    """Stateful multi-turn Harness session orchestrating tools, vision pruning, and streaming."""

    def __init__(
        self,
        controller: AgentController,
        backend: LLMBackend,
        profile: AgentProfile | None = None,
        *,
        toolsets: Sequence[str] = ("workspace", "image_dag"),
        keep_recent_vision_turns: int = 1,
    ) -> None:
        self.controller = controller
        self.backend = backend
        self.profile = profile or AgentProfile()
        self.toolsets = tuple(toolsets)
        self.keep_recent_vision_turns = max(1, int(keep_recent_vision_turns))
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_prompt()}
        ]

    def _build_prompt(self) -> str:
        try:
            catalog = self.controller.get_catalog()
        except Exception:
            catalog = None
        return build_system_prompt(self.toolsets, catalog=catalog)

    def reset(self) -> None:
        self.messages = [
            {"role": "system", "content": self._build_prompt()}
        ]

    def undo_last_step(self) -> bool:
        return self.controller.undo()

    def run_turn(
        self,
        user_text: str,
        *,
        focus_node_id: str | None = None,
        auto_perceive: bool = True,
        cancel_token: CancelToken | None = None,
    ) -> Iterator[AgentEvent]:
        """Run one user request through up to ``profile.max_turns`` tool-use iterations."""
        token = cancel_token or CancelToken()
        initial_attachments: list[VisionAttachment] = []
        preface_blocks: list[str] = []

        if focus_node_id:
            self.controller.set_focus_node_id(focus_node_id)

        if auto_perceive:
            yield AgentEvent(
                kind="status",
                text=f"Capturing {'node ' + focus_node_id if focus_node_id else 'ROI'} snapshot…",
            )
            if focus_node_id:
                pre_out = dispatch_tool(
                    self.controller,
                    "inspect_node",
                    {"node_id": focus_node_id, "zoom_crop": True, "hops": 1},
                )
            else:
                pre_out = dispatch_tool(
                    self.controller,
                    "perceive_roi",
                    {
                        "include_per_channel": True,
                        "include_overlay": self.controller.get_last_result() is not None,
                        "pack_mode": self.profile.vision_pack_mode,
                    },
                )
            if pre_out.ok:
                initial_attachments.extend(pre_out.attachments)
                preface_blocks.append(
                    f"[Host Snapshot Context]\n{json.dumps(pre_out.data, ensure_ascii=False)}"
                )
                if pre_out.attachments:
                    yield AgentEvent(
                        kind="vision_attached",
                        text=pre_out.attachments[0].caption,
                        attachments=list(pre_out.attachments),
                    )

        prompt_text = user_text.strip()
        if preface_blocks:
            prompt_text = f"{prompt_text}\n\n" + "\n".join(preface_blocks)
        if focus_node_id:
            prompt_text = f"[Focused Node: {focus_node_id}]\n{prompt_text}"

        self.messages.append(
            {
                "role": "user",
                "content": prompt_text,
                "attachments": initial_attachments,
            }
        )

        tools = to_openai_tools(self.toolsets)
        max_turns = max(1, int(self.profile.max_turns))

        for step_idx in range(max_turns):
            if token.is_cancelled:
                yield AgentEvent(kind="status", text="Cancelled by user.")
                yield AgentEvent(kind="done", text="")
                return

            yield AgentEvent(kind="status", text=f"Thinking (step {step_idx + 1}/{max_turns})…")
            pruned_msgs = prune_conversation_images(
                self.messages,
                keep_recent_turns=self.keep_recent_vision_turns,
            )

            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls: list[ProviderToolCall] = []

            try:
                for chunk in self.backend.stream_chat(pruned_msgs, tools, cancel_check=token):
                    if token.is_cancelled:
                        yield AgentEvent(kind="status", text="Cancelled by user.")
                        yield AgentEvent(kind="done", text="")
                        return
                    if chunk.reasoning_delta:
                        reasoning_parts.append(chunk.reasoning_delta)
                    if chunk.text_delta:
                        text_parts.append(chunk.text_delta)
                        yield AgentEvent(kind="text_delta", text=chunk.text_delta)
                    if chunk.tool_calls:
                        tool_calls.extend(chunk.tool_calls)
            except Exception as exc:
                yield AgentEvent(kind="error", text=redact_secrets(str(exc)))
                return

            full_text = "".join(text_parts)
            full_reasoning = "".join(reasoning_parts)
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": full_text}
            if full_reasoning:
                assistant_msg["reasoning_content"] = full_reasoning
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in tool_calls
                ]
            self.messages.append(assistant_msg)

            if not tool_calls:
                yield AgentEvent(kind="done", text=full_text)
                return

            for tc in tool_calls:
                if token.is_cancelled:
                    yield AgentEvent(kind="status", text="Cancelled by user.")
                    yield AgentEvent(kind="done", text="")
                    return
                yield AgentEvent(
                    kind="tool_call",
                    text=f"Running {tc.name}",
                    tool_name=tc.name,
                    tool_args=dict(tc.arguments),
                )
                outcome = dispatch_tool(self.controller, tc.name, tc.arguments)
                payload_json = json.dumps(outcome.to_text_payload(), ensure_ascii=False)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": payload_json,
                        "attachments": list(outcome.attachments),
                    }
                )
                yield AgentEvent(
                    kind="tool_result",
                    text=payload_json,
                    tool_name=tc.name,
                    data=outcome.to_text_payload(),
                    attachments=list(outcome.attachments),
                    edited_nodes=list(outcome.edited_nodes),
                    upstream_fix_nodes=list(outcome.upstream_fix_nodes),
                )
                if outcome.attachments:
                    yield AgentEvent(
                        kind="vision_attached",
                        text=outcome.attachments[0].caption,
                        tool_name=tc.name,
                        attachments=list(outcome.attachments),
                    )
                if outcome.workflow_mutated:
                    yield AgentEvent(
                        kind="workflow_mutated",
                        text=f"Updated {', '.join(outcome.edited_nodes) or 'workflow'}",
                        tool_name=tc.name,
                        edited_nodes=list(outcome.edited_nodes),
                        upstream_fix_nodes=list(outcome.upstream_fix_nodes),
                    )
                if outcome.confirmation_required:
                    yield AgentEvent(
                        kind="confirm_required",
                        text=outcome.error or "Confirmation required.",
                        tool_name=tc.name,
                        tool_args=dict(tc.arguments),
                    )

        yield AgentEvent(
            kind="done",
            text="Reached turn budget limit; review current ROI preview or continue.",
        )
