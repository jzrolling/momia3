"""Tests for DeepSeek V4 multimodal/thinking support and API key leak prevention."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from momia3.agent import providers as prov
from momia3.agent.providers import (
    AgentProfile,
    GeminiBackend,
    OpenAICompatBackend,
    _normalize_openai_messages,
    api_key_source,
    clear_session_api_key,
    default_agent_profiles,
    load_agent_profiles,
    looks_like_api_key,
    redact_secrets,
    save_agent_profiles,
    set_session_api_key,
)


def test_default_profiles_use_current_deepseek_v4_models():
    profiles = default_agent_profiles()
    models = {p.model for p in profiles}
    assert "deepseek-flash" in models
    assert "deepseek-v4-pro" in models
    assert "deepseek-chat" not in models
    assert "deepseek-reasoner" not in models
    ds_profiles = [p for p in profiles if "deepseek" in p.model]
    for p in ds_profiles:
        assert p.base_url == "https://api.deepseek.com"
        assert p.api_key_env == "DEEPSEEK_API_KEY"


def test_secret_detection_redaction_and_disk_guard(tmp_path: Path):
    fake_gem = "AIza" + "SyD1234567890abcdef123456789"
    assert looks_like_api_key("sk-1234567890abcdef123456")
    assert looks_like_api_key(fake_gem)
    assert looks_like_api_key("Bearer sk-abcdef1234567890")
    assert not looks_like_api_key("DEEPSEEK_API_KEY")
    assert not looks_like_api_key("GEMINI_API_KEY")
    assert not looks_like_api_key("")

    raw_err = (
        f"HTTP 401 from https://api.example.com/v1?alt=sse&key={fake_gem}: "
        "Authorization: Bearer sk-abcdef1234567890xyz"
    )
    redacted = redact_secrets(raw_err)
    assert "AIzaSyD" not in redacted
    assert "sk-abcdef" not in redacted
    assert "[REDACTED]" in redacted

    # save_agent_profiles must refuse raw secrets
    cfg = tmp_path / "agent_profiles.json"
    bad_profile = AgentProfile(
        name="bad",
        provider="openai_compat",
        base_url="https://api.deepseek.com",
        model="deepseek-flash",
        api_key_env="sk-1234567890abcdef123456",
    )
    with pytest.raises(ValueError, match="Refusing to write raw API secret"):
        save_agent_profiles([bad_profile], path=cfg)
    assert not cfg.exists()

    # Valid profile saves with 0o600 permissions
    good = default_agent_profiles()
    save_agent_profiles(good, path=cfg)
    mode = stat.S_IMODE(cfg.stat().st_mode)
    assert mode == 0o600

    # Legacy file with leaked secret gets scrubbed automatically on load
    leaked_data = [{"name": "legacy", "provider": "openai_compat", "base_url": "https://api.deepseek.com",
                    "model": "deepseek-flash", "api_key_env": "sk-leaked1234567890abcdef"}]
    cfg.write_text(json.dumps(leaked_data), encoding="utf-8")
    loaded = load_agent_profiles(path=cfg)
    assert loaded[0].api_key_env == ""
    assert "sk-leaked" not in cfg.read_text(encoding="utf-8")


def test_session_key_resolution_and_gemini_header_auth(monkeypatch: pytest.MonkeyPatch):
    env_name = "MOMIA3_TEST_FAKE_KEY"
    monkeypatch.delenv(env_name, raising=False)
    clear_session_api_key(env_name)
    assert api_key_source(env_name) == "missing"

    set_session_api_key(env_name, "sk-session-only-1234567890")
    try:
        assert api_key_source(env_name) == "session"
        p = AgentProfile(
            name="gem",
            provider="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            model="gemini-2.5-flash",
            api_key_env=env_name,
        )
        assert p.resolve_api_key() == "sk-session-only-1234567890"

        captured: dict[str, object] = {}

        def fake_sse(url, payload, headers, timeout_s):
            captured["url"] = url
            captured["headers"] = dict(headers)
            yield json.dumps({"candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}]})

        monkeypatch.setattr(prov, "_open_sse_lines", fake_sse)
        chunks = list(GeminiBackend(p).stream_chat([{"role": "user", "content": "hi"}], []))
        assert any(c.text_delta == "OK" for c in chunks)
        # Key MUST be in header, NEVER in URL
        assert "key=" not in str(captured["url"])
        assert "sk-session-only" not in str(captured["url"])
        assert captured["headers"]["x-goog-api-key"] == "sk-session-only-1234567890"
    finally:
        clear_session_api_key(env_name)


def test_deepseek_v4_reasoning_content_passback_and_thinking_mode(monkeypatch: pytest.MonkeyPatch):
    env_name = "MOMIA3_TEST_DS_KEY"
    set_session_api_key(env_name, "sk-ds-test-1234567890abcdef")
    try:
        # 1. Verify _normalize_openai_messages preserves reasoning_content on assistant turns
        msgs = [
            {"role": "user", "content": "check ROI"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let me inspect the threshold node first.",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "inspect_node", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "inspect_node", "content": "{}"},
        ]
        norm = _normalize_openai_messages(msgs)
        assert norm[1]["reasoning_content"] == "Let me inspect the threshold node first."

        # 2. Verify OpenAICompatBackend streams reasoning_delta + sends thinking payload
        p = AgentProfile(
            name="DeepSeek · Flash",
            provider="openai_compat",
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            api_key_env=env_name,
            thinking_mode="enabled",
        )
        captured: dict[str, object] = {}

        def fake_sse(url, payload, headers, timeout_s):
            captured["url"] = url
            captured["payload"] = payload
            captured["headers"] = dict(headers)
            yield json.dumps({"choices": [{"delta": {"reasoning_content": "step 1 "}}]})
            yield json.dumps({"choices": [{"delta": {"content": "Done"}, "finish_reason": "stop"}]})
            yield "[DONE]"

        monkeypatch.setattr(prov, "_open_sse_lines", fake_sse)
        chunks = list(OpenAICompatBackend(p).stream_chat([{"role": "user", "content": "hi"}], []))
        assert captured["url"] == "https://api.deepseek.com/chat/completions"
        assert captured["payload"]["thinking"] == {"type": "enabled"}
        assert any(c.reasoning_delta == "step 1 " for c in chunks)
        assert any(c.text_delta == "Done" for c in chunks)
    finally:
        clear_session_api_key(env_name)
