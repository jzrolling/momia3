"""Tests for Copilot Markdown rendering, tool-call summary formatting, and multilingual prompt."""

from __future__ import annotations

from momia3.agent.formatting import format_tool_call_summary, render_markdown_html
from momia3.agent.harness import build_system_prompt


def test_markdown_renderer_handles_multilingual_rich_elements_and_escapes_html():
    md = (
        "### 1. 视觉观察 (Visual Observation)\n"
        "当前视野有 **128 个细胞**，其中 `threshold_segment` 参数偏高导致粘连。\n\n"
        "- 建议将 `sauvola_k` 调整为 *0.08*\n"
        "- 检查上游 `gaussian_blur`\n\n"
        "1. 第一步：修改参数\n"
        "2. 第二步：重新评估\n\n"
        "```json\n"
        '{"sigma": 1.2, "note": "<script>alert(1)</script>"}\n'
        "```\n"
    )
    rendered = render_markdown_html(md, dark=True, accent="#38bdf8")
    assert "视觉观察" in rendered
    assert "<b>128 个细胞</b>" in rendered
    assert "<code " in rendered and "threshold_segment</code>" in rendered
    assert "<i>0.08</i>" in rendered
    assert "<ul " in rendered and "</ul>" in rendered
    assert "<ol " in rendered and "</ol>" in rendered
    assert "<pre " in rendered and "</pre>" in rendered
    # XSS / raw HTML must be escaped
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_tool_call_summary_compact_and_truncated():
    assert format_tool_call_summary("inspect_project", {}) == "inspect_project"
    s = format_tool_call_summary(
        "patch_node_params",
        {"node_id": "thresh", "params": {"method": "otsu", "min_size": 15, "extra": "a" * 50}},
    )
    assert s.startswith("patch_node_params (node_id=thresh, params=")
    assert "…" in s


def test_system_prompt_instructs_multilingual_matching():
    prompt = build_system_prompt()
    assert "same language as the user" in prompt
    assert "Chinese" in prompt
