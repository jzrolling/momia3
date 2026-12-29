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
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Literal, Mapping, Protocol, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from momia3.agent.snapshots import VisionAttachment, VisionPackMode

__all__ = [
    "AgentProfile",
    "CancelCheck",
    "GeminiBackend",
    "LLMBackend",
    "OpenAICompatBackend",
    "ProviderToolCall",
    "StreamChunk",
    "api_key_source",
    "build_backend",
    "clear_session_api_key",
    "default_agent_profiles",
    "delete_keychain_api_key",
    "load_agent_profiles",
    "looks_like_api_key",
    "profiles_config_path",
    "redact_secrets",
    "save_agent_profiles",
    "set_session_api_key",
    "store_keychain_api_key",
    "test_profile_connection",
]

ProviderKind = Literal["openai_compat", "gemini", "mock"]
ThinkingMode = Literal["auto", "enabled", "disabled"]
CancelCheck = Any  # Callable[[], bool] or CancelToken

_KEYCHAIN_SERVICE = "momia3.agent.api_key"
_SESSION_KEYS: dict[str, str] = {}

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE),
    re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE),
    re.compile(r"(x-goog-api-key[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]+", re.IGNORECASE),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{12,})\b"),
    re.compile(r"\b(AIza[0-9A-Za-z_\-]{20,})\b"),
)


def looks_like_api_key(value: str) -> bool:
    """Return True if ``value`` looks like a raw API secret rather than an env-var name."""
    s = (value or "").strip()
    if not s:
        return False
    low = s.lower()
    if low.startswith(("sk-", "aiza", "bearer ", "key-", "ds-", "gsk_", "xai-")):
        return True
    if not _ENV_NAME_RE.match(s):
        return True
    return False


def redact_secrets(text: str) -> str:
    """Scrub API keys, Bearer tokens, and query-string keys from error/log text."""
    out = str(text)
    for pat in _SECRET_PATTERNS:
        if pat.groups == 1 and not pat.pattern.startswith(r"\b"):
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def set_session_api_key(env_name: str, secret: str) -> None:
    """Store an API key in process memory only (never written to disk)."""
    key = (env_name or "").strip()
    val = (secret or "").strip()
    if not key:
        return
    if val:
        _SESSION_KEYS[key] = val
    else:
        _SESSION_KEYS.pop(key, None)


def clear_session_api_key(env_name: str) -> None:
    """Remove an in-memory session API key."""
    _SESSION_KEYS.pop((env_name or "").strip(), None)


def _read_keychain_api_key(env_name: str) -> str:
    if sys.platform != "darwin" or not env_name:
        return ""
    try:
        proc = subprocess.run(
            ["security", "find-generic-password", "-s", _KEYCHAIN_SERVICE, "-a", env_name, "-w"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def store_keychain_api_key(env_name: str, secret: str) -> bool:
    """Persist an API key in macOS Keychain (never in JSON files)."""
    key = (env_name or "").strip()
    val = (secret or "").strip()
    if sys.platform != "darwin" or not key or not val:
        return False
    try:
        proc = subprocess.run(
            ["security", "add-generic-password", "-U", "-s", _KEYCHAIN_SERVICE, "-a", key, "-w", val],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def delete_keychain_api_key(env_name: str) -> bool:
    """Delete an API key from macOS Keychain."""
    key = (env_name or "").strip()
    if sys.platform != "darwin" or not key:
        return False
    try:
        proc = subprocess.run(
            ["security", "delete-generic-password", "-s", _KEYCHAIN_SERVICE, "-a", key],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def api_key_source(env_name: str) -> Literal["session", "env", "keychain", "missing"]:
    """Report where ``env_name`` resolves from without exposing the secret value."""
    key = (env_name or "").strip()
    if not key or looks_like_api_key(key):
        return "missing"
    if _SESSION_KEYS.get(key):
        return "session"
    if os.environ.get(key):
        return "env"
    if _read_keychain_api_key(key):
        return "keychain"
    return "missing"


@dataclass
class AgentProfile:
    """User-local runtime profile for embedded Agent Copilot."""

    name: str = "ollama-qwen-vl"
    provider: ProviderKind = "openai_compat"
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5vl:27b"
    api_key_env: str = "OPENAI_API_KEY"
    vision_pack_mode: VisionPackMode = "grid"
    thinking_mode: ThinkingMode = "auto"
    max_vision_edge: int = 512
    max_turns: int = 6
    temperature: float = 0.2
    timeout_s: float = 90.0

    def resolve_api_key(self) -> str:
        env = (self.api_key_env or "").strip()
        if not env or looks_like_api_key(env):
            return ""
        if env in _SESSION_KEYS and _SESSION_KEYS[env]:
            return _SESSION_KEYS[env]
        val = os.environ.get(env, "").strip()
        if val:
            return val
        return _read_keychain_api_key(env)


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
    reasoning_delta: str = ""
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
    req_headers = {"User-Agent": "momia3-agent/0.1", **dict(headers)}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    safe_url = redact_secrets(url)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    yield line[5:].strip()
    except urllib.error.HTTPError as exc:
        detail = redact_secrets(exc.read().decode("utf-8", errors="replace")[:400])
        raise RuntimeError(f"HTTP {exc.code} from {safe_url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection failed to {safe_url}: {redact_secrets(str(exc.reason))}") from exc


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
        if role == "assistant" and "reasoning_content" in msg and msg["reasoning_content"] is not None:
            item["reasoning_content"] = str(msg["reasoning_content"])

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
                    is_att = hasattr(att, "to_data_url")
                    url = att.to_data_url() if is_att else att.get("url", "")
                    cap = getattr(att, "caption", "") if is_att else att.get("caption", "")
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
                    is_att = hasattr(att, "to_data_url")
                    url = att.to_data_url() if is_att else att.get("url", "")
                    cap = getattr(att, "caption", "") if is_att else att.get("caption", "")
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
        is_local = any(h in base.lower() for h in ("localhost", "127.0.0.1", "0.0.0.0"))
        if self.profile.api_key_env and not api_key and not is_local:
            if looks_like_api_key(self.profile.api_key_env):
                raise RuntimeError(
                    "Invalid API Key Env Var: enter an environment variable name (e.g. DEEPSEEK_API_KEY) "
                    "and paste your secret in the masked API Key field instead."
                )
            raise RuntimeError(
                f"Missing API key for {self.profile.name!r} (env var {self.profile.api_key_env!r} not set "
                "in session, environment, or macOS Keychain)."
            )
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": self.profile.model,
            "messages": _normalize_openai_messages(messages),
            "temperature": float(self.profile.temperature),
            "stream": True,
        }
        if self.profile.thinking_mode in ("enabled", "disabled"):
            payload["thinking"] = {"type": self.profile.thinking_mode}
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
            reasoning = delta.get("reasoning_content")
            if reasoning:
                yield StreamChunk(reasoning_delta=str(reasoning))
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
                if hasattr(att, "data_b64") and hasattr(att, "mime"):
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
                f"Missing API key for Gemini profile {self.profile.name!r} "
                f"(env var {self.profile.api_key_env!r} not set in session, environment, or Keychain)."
            )
        base = self.profile.base_url.rstrip("/")
        # Pass Gemini key via HTTP header (never in URL query string to prevent log/error leaks)
        url = f"{base}/models/{self.profile.model}:streamGenerateContent?alt=sse"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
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
    """Return curated default profiles for local 27B/MoE and current cloud multimodal models."""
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
            name="DeepSeek · Flash (V4.1)",
            provider="openai_compat",
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            api_key_env="DEEPSEEK_API_KEY",
            vision_pack_mode="grid",
            thinking_mode="auto",
        ),
        AgentProfile(
            name="DeepSeek · V4 Pro",
            provider="openai_compat",
            base_url="https://api.deepseek.com",
            model="deepseek-v4-pro",
            api_key_env="DEEPSEEK_API_KEY",
            vision_pack_mode="grid",
            thinking_mode="auto",
        ),
        AgentProfile(
            name="Gemini · 2.5 Flash",
            provider="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            model="gemini-2.5-flash",
            api_key_env="GEMINI_API_KEY",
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


def _sanitize_profile(p: AgentProfile) -> tuple[AgentProfile, bool]:
    """Strip any accidentally pasted raw API secret from ``api_key_env``."""
    changed = False
    if p.api_key_env and looks_like_api_key(p.api_key_env):
        p = AgentProfile(**{**asdict(p), "api_key_env": ""})
        changed = True
    return p, changed


def load_agent_profiles(path: Path | None = None) -> list[AgentProfile]:
    target = path or profiles_config_path()
    if not target.is_file():
        return default_agent_profiles()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            return default_agent_profiles()
        valid_fields = set(AgentProfile.__dataclass_fields__.keys())
        profiles: list[AgentProfile] = []
        dirty = False
        for item in raw:
            if not isinstance(item, dict):
                continue
            filtered = {k: v for k, v in item.items() if k in valid_fields}
            p, scrubbed = _sanitize_profile(AgentProfile(**filtered))
            if scrubbed:
                dirty = True
            profiles.append(p)
        if not profiles:
            return default_agent_profiles()
        if dirty:
            try:
                save_agent_profiles(profiles, path=target)
            except Exception:
                pass
        return profiles
    except Exception:
        return default_agent_profiles()


def save_agent_profiles(profiles: Sequence[AgentProfile], path: Path | None = None) -> Path:
    target = path or profiles_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    sanitized: list[dict[str, Any]] = []
    for p in profiles:
        if p.api_key_env and looks_like_api_key(p.api_key_env):
            raise ValueError(
                f"Refusing to write raw API secret into {target.name!r} for profile {p.name!r}. "
                "Store only an environment variable name in api_key_env."
            )
        sanitized.append(asdict(p))
    target.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def test_profile_connection(profile: AgentProfile, *, timeout_s: float = 15.0) -> tuple[bool, str]:
    """Run a minimal connectivity + auth check for ``profile`` with secret redaction."""
    probe = AgentProfile(**{**asdict(profile), "timeout_s": min(float(profile.timeout_s), timeout_s)})
    try:
        backend = build_backend(probe)
        reply: list[str] = []
        for chunk in backend.stream_chat(
            [{"role": "user", "content": "Reply with OK."}],
            tools=[],
        ):
            if chunk.text_delta:
                reply.append(chunk.text_delta)
                if len("".join(reply)) >= 8:
                    break
        preview = "".join(reply).strip() or "(connected)"
        return True, f"Connected to {probe.model} — {preview[:60]}"
    except Exception as exc:
        return False, redact_secrets(str(exc))
