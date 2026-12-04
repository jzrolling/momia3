"""Lightweight, zero-heavy-dependency multimodal LLM providers for ``momia3``.

Uses only Python stdlib (``urllib.request``, ``json``) to stream tokens and
tool calls from:
- :class:`OpenAICompatBackend` — local Ollama / vLLM / SGLang (e.g. Qwen-VL 27B)
  and OpenAI-compatible cloud APIs (DeepSeek, OpenRouter, etc.)
- :class:`GeminiBackend` — Google Gemini REST SSE streaming (``streamGenerateContent``)
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Protocol, Sequence

from momia3.agent.snapshots import VisionAttachment, VisionPackMode

__all__ = [
    "AgentProfile",
    "CancelCheck",
    "GeminiBackend",
    "LLMBackend",
    "OpenAICompatBackend",
    "ProviderToolCall",
    "StreamChunk",
    "build_backend",
    "default_agent_profiles",
    "load_agent_profiles",
    "profiles_config_path",
    "save_agent_profiles",
]

ProviderKind = Literal["openai_compat", "gemini", "mock"]
CancelCheck = Any  # Callable[[], bool] or CancelToken


@dataclass
class AgentProfile:
    """User-local runtime profile for embedded Agent Copilot."""

    name: str = "ollama-qwen-vl"
    provider: ProviderKind = "openai_compat"
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5vl:27b"
    api_key_env: str = "OPENAI_API_KEY"
    vision_pack_mode: VisionPackMode = "grid"
    max_vision_edge: int = 512
    max_turns: int = 6
    temperature: float = 0.2
    timeout_s: float = 90.0

    def resolve_api_key(self) -> str:
        env = (self.api_key_env or "").strip()
        if not env:
            return ""
        return os.environ.get(env, "")


@dataclass
class ProviderToolCall:
    """Normalized tool/function invocation emitted by an LLM backend."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class StreamChunk:
    """Incremental chunk yielded by :meth:`LLMBackend.stream_chat`."""

    text_delta: str = ""
    tool_calls: list[ProviderToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


class LLMBackend(Protocol):
    """Streaming chat + tool-calling protocol."""

    def stream_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        cancel_check: Any | None = None,
    ) -> Iterator[StreamChunk]: ...


def _is_cancelled(cancel_check: Any | None) -> bool:
    if cancel_check is None:
        return False
    if hasattr(cancel_check, "is_cancelled"):
        return bool(cancel_check.is_cancelled)
    if callable(cancel_check):
        return bool(cancel_check())
    return False


def _open_sse_lines(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    timeout_s: float,
) -> Iterator[str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    yield line[5:].strip()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection failed to {url}: {exc.reason}") from exc


def _normalize_openai_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal messages (with ``attachments``) to OpenAI multimodal format."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        item: dict[str, Any] = {"role": role}
        if "tool_call_id" in msg:
            item["tool_call_id"] = msg["tool_call_id"]
        if "name" in msg and role == "tool":
            item["name"] = msg["name"]
        if "tool_calls" in msg:
            item["tool_calls"] = msg["tool_calls"]

        atts = msg.get("attachments") or []
        content = msg.get("content", "")
        if atts and role in ("user", "tool"):
            # OpenAI tool messages must remain text; attach images in a follow-up user turn when needed,
            # or inline on user messages directly.
            if role == "user":
                parts: list[dict[str, Any]] = []
                if isinstance(content, list):
                    parts.extend(content)
                elif content:
                    parts.append({"type": "text", "text": str(content)})
                for att in atts:
                    url = att.to_data_url() if isinstance(att, VisionAttachment) else att.get("url", "")
                    cap = att.caption if isinstance(att, VisionAttachment) else att.get("caption", "")
                    if url:
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": url},
                                "caption": cap,
                            }
                        )
                item["content"] = parts
            else:
                item["content"] = str(content)
                out.append(item)
                img_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": f"Visual output from {msg.get('name', 'tool')}:"}
                ]
                for att in atts:
                    url = att.to_data_url() if isinstance(att, VisionAttachment) else att.get("url", "")
                    cap = att.caption if isinstance(att, VisionAttachment) else att.get("caption", "")
                    if url:
                        img_parts.append({"type": "image_url", "image_url": {"url": url}, "caption": cap})
                out.append({"role": "user", "content": img_parts})
                continue
        else:
            item["content"] = content
        out.append(item)

    # Strip non-standard metadata keys like 'caption' before sending over wire
    cleaned: list[dict[str, Any]] = []
    for m in out:
        c = m.get("content")
        if isinstance(c, list):
            m = dict(m)
            m["content"] = [
                (
                    {"type": "image_url", "image_url": p["image_url"]}
                    if isinstance(p, Mapping) and p.get("type") == "image_url"
                    else p
                )
                for p in c
            ]
        cleaned.append(m)
    return cleaned


class OpenAICompatBackend:
    """OpenAI-compatible SSE streaming client (Ollama, vLLM, DeepSeek, etc.)."""

    def __init__(self, profile: AgentProfile) -> None:
        self.profile = profile

    def stream_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        cancel_check: Any | None = None,
    ) -> Iterator[StreamChunk]:
        base = self.profile.base_url.rstrip("/")
        url = f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = self.profile.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": self.profile.model,
            "messages": _normalize_openai_messages(messages),
            "temperature": float(self.profile.temperature),
            "stream": True,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"

        tc_acc: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None

        for data_str in _open_sse_lines(url, payload, headers, self.profile.timeout_s):
            if _is_cancelled(cancel_check):
                return
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = str(ch0["finish_reason"])
            delta = ch0.get("delta") or {}
            text = delta.get("content")
            if text:
                yield StreamChunk(text_delta=str(text))

            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["arguments"] += str(fn["arguments"])

        parsed_calls: list[ProviderToolCall] = []
        for idx in sorted(tc_acc):
            slot = tc_acc[idx]
            raw_args = slot["arguments"].strip() or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            if not isinstance(args, dict):
                args = {"value": args}
            parsed_calls.append(
                ProviderToolCall(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    arguments=args,
                )
            )
        if parsed_calls or finish_reason:
            yield StreamChunk(tool_calls=parsed_calls, finish_reason=finish_reason)


def _normalize_gemini_payload(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    temperature: float,
) -> dict[str, Any]:
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        atts = msg.get("attachments") or []
        if role == "system":
            if content:
                system_texts.append(str(content))
            continue

        if role == "tool":
            try:
                resp_obj = json.loads(str(content)) if isinstance(content, str) else {"result": content}
            except json.JSONDecodeError:
                resp_obj = {"result": str(content)}
            parts: list[dict[str, Any]] = [
                {
                    "functionResponse": {
                        "name": str(msg.get("name", "tool")),
                        "response": resp_obj if isinstance(resp_obj, dict) else {"result": resp_obj},
                    }
                }
            ]
            for att in atts:
                if isinstance(att, VisionAttachment):
                    parts.append({"inlineData": {"mimeType": att.mime, "data": att.data_b64}})
            contents.append({"role": "user", "parts": parts})
            continue

        gemini_role = "model" if role == "assistant" else "user"
        parts = []
        if isinstance(content, list):
            for p in content:
                if isinstance(p, Mapping) and p.get("type") == "text":
                    parts.append({"text": str(p.get("text", ""))})
                elif isinstance(p, Mapping) and p.get("type") == "image_url":
                    url = str((p.get("image_url") or {}).get("url", ""))
                    if url.startswith("data:") and ";base64," in url:
                        header, b64 = url.split(";base64,", 1)
                        mime = header.replace("data:", "")
                        parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        elif content:
            parts.append({"text": str(content)})

        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_a = fn.get("arguments", "{}")
            args = json.loads(raw_a) if isinstance(raw_a, str) else dict(raw_a)
            parts.append({"functionCall": {"name": str(fn.get("name", "")), "args": args}})

        for att in atts:
            if isinstance(att, VisionAttachment):
                parts.append({"inlineData": {"mimeType": att.mime, "data": att.data_b64}})

        if parts:
            contents.append({"role": gemini_role, "parts": parts})

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": float(temperature)},
    }
    if system_texts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
    if tools:
        decls = [
            t["function"] if ("function" in t and isinstance(t["function"], Mapping)) else t
            for t in tools
        ]
        payload["tools"] = [{"functionDeclarations": decls}]
    return payload


class GeminiBackend:
    """Google Gemini REST SSE client (``streamGenerateContent?alt=sse``)."""

    def __init__(self, profile: AgentProfile) -> None:
        self.profile = profile

    def stream_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        cancel_check: Any | None = None,
    ) -> Iterator[StreamChunk]:
        api_key = self.profile.resolve_api_key()
        if not api_key:
            raise RuntimeError(
                f"Missing API key environment variable {self.profile.api_key_env!r} for Gemini profile {self.profile.name!r}."
            )
        base = self.profile.base_url.rstrip("/")
        url = f"{base}/models/{self.profile.model}:streamGenerateContent?alt=sse&key={api_key}"
        headers = {"Content-Type": "application/json"}
        payload = _normalize_gemini_payload(messages, tools, self.profile.temperature)

        calls: list[ProviderToolCall] = []
        finish_reason: str | None = None
        call_idx = 0

        for data_str in _open_sse_lines(url, payload, headers, self.profile.timeout_s):
            if _is_cancelled(cancel_check):
                return
            chunk = json.loads(data_str)
            for cand in chunk.get("candidates") or []:
                if cand.get("finishReason"):
                    finish_reason = str(cand["finishReason"])
                for part in (cand.get("content") or {}).get("parts") or []:
                    if "text" in part and part["text"]:
                        yield StreamChunk(text_delta=str(part["text"]))
                    if "functionCall" in part:
                        fc = part["functionCall"]
                        calls.append(
                            ProviderToolCall(
                                id=f"gem_call_{call_idx}",
                                name=str(fc.get("name", "")),
                                arguments=dict(fc.get("args") or {}),
                            )
                        )
                        call_idx += 1

        if calls or finish_reason:
            yield StreamChunk(tool_calls=calls, finish_reason=finish_reason)


def build_backend(profile: AgentProfile) -> LLMBackend:
    """Instantiate the matching streaming backend for ``profile``."""
    if profile.provider == "gemini":
        return GeminiBackend(profile)
    if profile.provider == "openai_compat":
        return OpenAICompatBackend(profile)
    raise ValueError(f"Unsupported provider kind: {profile.provider!r}")


def default_agent_profiles() -> list[AgentProfile]:
    """Return curated default profiles for local 27B/MoE and cloud Flash models."""
    return [
        AgentProfile(
            name="Ollama · Qwen-VL 27B",
            provider="openai_compat",
            base_url="http://localhost:11434/v1",
            model="qwen2.5vl:27b",
            api_key_env="",
            vision_pack_mode="grid",
        ),
        AgentProfile(
            name="Gemini · 2.5 Flash",
            provider="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            model="gemini-2.5-flash",
            api_key_env="GEMINI_API_KEY",
            vision_pack_mode="grid",
        ),
        AgentProfile(
            name="DeepSeek / OpenAI-Compat",
            provider="openai_compat",
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
            api_key_env="DEEPSEEK_API_KEY",
            vision_pack_mode="grid",
        ),
    ]


def profiles_config_path() -> Path:
    """User-local config file path (never stored inside shared Project folders)."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".momia3")
    if xdg:
        base = base / "momia3"
    return base / "agent_profiles.json"


def load_agent_profiles(path: Path | None = None) -> list[AgentProfile]:
    target = path or profiles_config_path()
    if not target.is_file():
        return default_agent_profiles()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            return default_agent_profiles()
        return [AgentProfile(**item) for item in raw]
    except Exception:
        return default_agent_profiles()


def save_agent_profiles(profiles: Sequence[AgentProfile], path: Path | None = None) -> Path:
    target = path or profiles_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(p) for p in profiles]
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
