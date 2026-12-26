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


def test_system_prompt_core_capability_map_and_bilingual_search_ops():
    from momia3.agent.harness import build_core_capability_map
    from momia3.agent.tools import dispatch_tool
    from momia3.pipeline.dag import build_dag_catalog

    catalog = build_dag_catalog()
    cap_map = build_core_capability_map(catalog)
    assert "midline.extract_midlines" in cap_map
    assert "outline.extract_outlines" in cap_map
    assert "characterize.spot_vs_donut" in cap_map
    assert "segment.declump" in cap_map
    assert "preprocess.deconvolve" in cap_map
    # Must stay compact (~350-450 tokens)
    assert len(cap_map) < 2500

    prompt = build_system_prompt(catalog=catalog)
    assert "Core momia3 Operator Map" in prompt
    assert "midline.extract_midlines" in prompt

    class _StubCtrl:
        def get_catalog(self):
            return catalog

    ctrl = _StubCtrl()

    # English generic terms & Chinese queries must surface specialized momia3 ops first
    for q, expected in (
        ("skeleton", "midline.extract_midlines"),
        ("centerline", "midline.extract_midlines"),
        ("提取细胞中轴", "midline.extract_midlines"),
        ("粘连拆分", "segment.declump"),
        ("foci photometry", "characterize.spot_vs_donut"),
        ("反卷积", "preprocess.deconvolve"),
        ("轮廓", "outline.extract_outlines"),
        ("FISH", "characterize.spot_vs_donut"),
        ("FISH", "characterize.decode_barcodes"),
        ("BCP", "analytics.normalize_batch"),
        ("BCP", "analytics.rank_effect_sizes"),
        ("GEMATRIA", "analytics.length_binned_localization"),
        ("药敏", "analytics.dose_trajectory_dtw"),
        ("QC", "measure.image_qc"),
    ):
        out = dispatch_tool(ctrl, "search_ops", {"query": q, "limit": 12})
        assert out.ok, out.error
        op_names = [item["op"] for item in out.data["ops"]]
        assert expected in op_names[:8], f"query={q!r} returned {op_names[:8]}"
