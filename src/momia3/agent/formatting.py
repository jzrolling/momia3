"""Lightweight Markdown-to-HTML and tool-call formatting for the Copilot chat UI.

Pure Python (strictly Qt-free) so it can be tested headless and shared across
GUI themes without external Markdown dependencies.
"""

from __future__ import annotations

import html
import re
from typing import Any, Mapping

__all__ = [
    "format_tool_call_summary",
    "render_markdown_html",
]

_FENCE_RE = re.compile(r"^```([A-Za-z0-9_+-]*)\s*$")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_UL_RE = re.compile(r"^\s*[-*•]\s+(.+)$")
_OL_RE = re.compile(r"^\s*(\d+)[.)]\s+(.+)$")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")


def _format_inline(text: str, *, code_bg: str, code_fg: str) -> str:
    """Escape HTML and render inline code, bold, and italic spans."""
    placeholders: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        inner = html.escape(m.group(1))
        span = (
            f"<code style='background:{code_bg};color:{code_fg};"
            f"padding:1px 4px;border-radius:3px;font-family:monospace;font-size:92%;'>"
            f"{inner}</code>"
        )
        idx = len(placeholders)
        placeholders.append(span)
        return f"\x00CODE{idx}\x00"

    work = _INLINE_CODE_RE.sub(_stash_code, text)
    work = html.escape(work)
    work = _BOLD_RE.sub(r"<b>\1</b>", work)
    work = _ITALIC_RE.sub(r"<i>\1</i>", work)
    for idx, span in enumerate(placeholders):
        work = work.replace(f"\x00CODE{idx}\x00", span)
    return work


def render_markdown_html(
    text: str,
    *,
    dark: bool = True,
    accent: str = "#38bdf8",
) -> str:
    """Convert streaming/final Markdown (including CJK/multilingual text) to clean Qt HTML."""
    if not text:
        return ""
    code_bg = "rgba(148,163,184,0.18)" if dark else "rgba(15,23,42,0.08)"
    code_fg = "#e2e8f0" if dark else "#0f172a"
    pre_bg = "#0f172a" if dark else "#f1f5f9"
    pre_border = "#334155" if dark else "#cbd5e1"
    heading_fg = accent

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    in_code = False
    code_lines: list[str] = []
    list_tag: str | None = None

    def _close_list() -> None:
        nonlocal list_tag
        if list_tag is not None:
            out.append(f"</{list_tag}>")
            list_tag = None

    for raw in lines:
        fence = _FENCE_RE.match(raw.strip())
        if fence:
            if not in_code:
                _close_list()
                in_code = True
                code_lines = []
            else:
                escaped = html.escape("\n".join(code_lines))
                out.append(
                    f"<pre style='background:{pre_bg};border:1px solid {pre_border};"
                    f"border-radius:4px;padding:6px 8px;margin:4px 0;"
                    f"font-family:monospace;font-size:90%;white-space:pre-wrap;'>{escaped}</pre>"
                )
                in_code = False
                code_lines = []
            continue

        if in_code:
            code_lines.append(raw)
            continue

        stripped = raw.strip()
        if not stripped:
            _close_list()
            continue

        h_m = _HEADING_RE.match(stripped)
        if h_m:
            _close_list()
            level = len(h_m.group(1))
            size_pct = {1: 112, 2: 106, 3: 102, 4: 98}.get(level, 100)
            body = _format_inline(h_m.group(2), code_bg=code_bg, code_fg=code_fg)
            out.append(
                f"<div style='font-weight:600;font-size:{size_pct}%;color:{heading_fg};"
                f"margin:6px 0 2px 0;'>{body}</div>"
            )
            continue

        ul_m = _UL_RE.match(raw)
        if ul_m:
            if list_tag != "ul":
                _close_list()
                out.append("<ul style='margin:2px 0 4px 16px;padding:0;'>")
                list_tag = "ul"
            body = _format_inline(ul_m.group(1), code_bg=code_bg, code_fg=code_fg)
            out.append(f"<li style='margin:1px 0;'>{body}</li>")
            continue

        ol_m = _OL_RE.match(raw)
        if ol_m:
            if list_tag != "ol":
                _close_list()
                out.append("<ol style='margin:2px 0 4px 18px;padding:0;'>")
                list_tag = "ol"
            body = _format_inline(ol_m.group(2), code_bg=code_bg, code_fg=code_fg)
            out.append(f"<li style='margin:1px 0;'>{body}</li>")
            continue

        _close_list()
        body = _format_inline(raw, code_bg=code_bg, code_fg=code_fg)
        out.append(f"<div style='margin:2px 0;line-height:1.45;'>{body}</div>")

    if in_code and code_lines:
        escaped = html.escape("\n".join(code_lines))
        out.append(
            f"<pre style='background:{pre_bg};border:1px solid {pre_border};"
            f"border-radius:4px;padding:6px 8px;margin:4px 0;"
            f"font-family:monospace;font-size:90%;white-space:pre-wrap;'>{escaped}</pre>"
        )
    _close_list()
    return "".join(out)


def format_tool_call_summary(tool_name: str, tool_args: Mapping[str, Any] | None = None) -> str:
    """Format a compact, human-readable single-line tool invocation summary."""
    args = dict(tool_args or {})
    if not args:
        return tool_name
    parts: list[str] = []
    for k, v in list(args.items())[:4]:
        s = str(v)
        if len(s) > 36:
            s = s[:33] + "…"
        parts.append(f"{k}={s}")
    if len(args) > 4:
        parts.append(f"+{len(args) - 4} more")
    return f"{tool_name} ({', '.join(parts)})"
