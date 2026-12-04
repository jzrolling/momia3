"""Tests for Step 3: streaming LLM providers, AgentSession harness, and GUI Copilot."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import io
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from napari.components import LayerList
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import QPointF, QThreadPool, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from momia3.agent import (
    AgentProfile,
    AgentSession,
    CancelToken,
    GeminiBackend,
    HeadlessController,
    OpenAICompatBackend,
    ProviderToolCall,
    StreamChunk,
    load_agent_profiles,
    save_agent_profiles,
)
from momia3.gui.hyperview import demo_volume
from momia3.gui.shell import MainShell


_APP = None


def _app():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


class _DummySignal:
    def __init__(self) -> None:
        self._cbs = []

    def connect(self, cb) -> None:
        self._cbs.append(cb)

    def emit(self, *args, **kwargs) -> None:
        for cb in list(self._cbs):
            cb(*args, **kwargs)


class _DummyDims:
    def __init__(self, step=(0, 0, 0, 0)) -> None:
        self.current_step = tuple(step)
        self.events = type("Events", (), {"current_step": _DummySignal()})()


class _FakeViewer:
    def __init__(self, step=(0, 0, 0, 0)) -> None:
        self.layers = LayerList()
        self.dims = _DummyDims(step)

    def add_layer(self, layer):
        self.layers.append(layer)
        return layer

    def add_image(self, data, **kwargs):
        layer = Image(data, **kwargs)
        self.layers.append(layer)
        return layer

    def add_labels(self, data, **kwargs):
        layer = Labels(data, **kwargs)
        self.layers.append(layer)
        return layer

    def add_shapes(self, data, **kwargs):
        layer = Shapes(data, **kwargs)
        self.layers.append(layer)
        return layer

    def add_points(self, data, **kwargs):
        layer = Points(data, **kwargs)
        self.layers.append(layer)
        return layer


def _synth_sources() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    phase = rng.normal(1.0, 0.02, size=(128, 128)).astype(np.float32)
    fl = rng.normal(0.05, 0.01, size=(128, 128)).astype(np.float32)
    for y0, y1, x0, x1 in [(20, 34, 24, 50), (50, 66, 62, 90), (80, 108, 30, 68)]:
        phase[y0:y1, x0:x1] -= 0.45
        fl[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2] += 0.8
    return {"Phase": phase, "Fluorescence": fl}


class _ScriptedBackend:
    """Deterministic multi-turn LLMBackend mock for testing AgentSession & GUI."""

    def __init__(self, turns: list[list[StreamChunk]]) -> None:
        self.turns = list(turns)
        self.calls: list[list[dict[str, Any]]] = []

    def stream_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        cancel_check: Any | None = None,
    ) -> Iterator[StreamChunk]:
        self.calls.append([dict(m) for m in messages])
        if not self.turns:
            yield StreamChunk(text_delta="Done.", finish_reason="stop")
            return
        for chunk in self.turns.pop(0):
            if cancel_check is not None and getattr(cancel_check, "is_cancelled", False):
                return
            yield chunk


def test_agent_package_still_has_zero_qt_imports() -> None:
    code = (
        "import sys; "
        "import momia3.agent as a; "
        "bad = [m for m in ('qtpy', 'PyQt6', 'PySide6', 'napari') if m in sys.modules]; "
        "assert not bad, f'GUI modules leaked into momia3.agent: {bad}'; "
        "assert hasattr(a, 'AgentSession') and hasattr(a, 'OpenAICompatBackend')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_openai_and_gemini_sse_streaming_and_profile_roundtrip(tmp_path: Path, monkeypatch) -> None:
    import urllib.request

    captured_requests: list[tuple[str, dict[str, Any]]] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    def _fake_urlopen(req, timeout=90.0):
        url = req.full_url
        body = json.loads(req.data.decode("utf-8"))
        captured_requests.append((url, body))
        if url.endswith("/chat/completions"):
            events = [
                {"choices": [{"delta": {"content": "Hello "}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {"name": "inspect_", "arguments": "{"},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"name": "project", "arguments": "}"}}
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            ]
            raw = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"
            return _FakeResp(raw.encode("utf-8"))

        events = [
            {"candidates": [{"content": {"parts": [{"text": "Gem "}]}}]},
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"functionCall": {"name": "inspect_project", "args": {}}}]
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        ]
        raw = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events)
        return _FakeResp(raw.encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    oa_prof = AgentProfile(
        name="test-oa",
        provider="openai_compat",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen-vl",
        api_key_env="",
    )
    oa = OpenAICompatBackend(oa_prof)
    oa_chunks = list(oa.stream_chat([{"role": "user", "content": "hi"}], []))
    assert "".join(c.text_delta for c in oa_chunks) == "Hello "
    assert oa_chunks[-1].tool_calls[0].name == "inspect_project"
    assert captured_requests[0][0].endswith("/v1/chat/completions")

    monkeypatch.setenv("TEST_GEM_KEY", "dummy-key")
    gem_prof = AgentProfile(
        name="test-gem",
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
        api_key_env="TEST_GEM_KEY",
    )
    gem = GeminiBackend(gem_prof)
    gem_chunks = list(gem.stream_chat([{"role": "user", "content": "hi"}], []))
    assert "".join(c.text_delta for c in gem_chunks) == "Gem "
    assert gem_chunks[-1].tool_calls[0].name == "inspect_project"
    assert "streamGenerateContent?alt=sse" in captured_requests[1][0]

    cfg = tmp_path / "profiles.json"
    save_agent_profiles([oa_prof, gem_prof], cfg)
    loaded = load_agent_profiles(cfg)
    assert [p.model for p in loaded] == ["qwen-vl", "gemini-2.5-flash"]
    assert "dummy-key" not in cfg.read_text(encoding="utf-8")


def test_agent_session_streaming_upstream_fix_and_cancellation() -> None:
    ctrl = HeadlessController(sources=_synth_sources(), pixel_microns=0.065)
    ctrl.set_focus_node_id("measure")

    backend = _ScriptedBackend(
        turns=[
            [
                StreamChunk(text_delta="Checking upstream threshold. "),
                StreamChunk(
                    tool_calls=[
                        ProviderToolCall(
                            id="t1",
                            name="patch_node_params",
                            arguments={"node_id": "thresh", "params": {"local_offset": 0.05}},
                        )
                    ],
                    finish_reason="tool_calls",
                ),
            ],
            [
                StreamChunk(text_delta="Observed cleaner segmentation."),
                StreamChunk(finish_reason="stop"),
            ],
        ]
    )
    session = AgentSession(ctrl, backend, AgentProfile(max_turns=4))
    events = list(session.run_turn("Fix clumping on measure", focus_node_id="measure", auto_perceive=True))
    kinds = [e.kind for e in events]
    assert "vision_attached" in kinds
    assert "text_delta" in kinds
    assert "workflow_mutated" in kinds
    assert "done" in kinds

    mut_ev = next(e for e in events if e.kind == "workflow_mutated")
    assert mut_ev.upstream_fix_nodes == ["thresh"]

    # Turn 2 checks visual window pruning kept only recent image
    backend.turns.append([StreamChunk(text_delta="All good.", finish_reason="stop")])
    list(session.run_turn("Follow-up check", auto_perceive=True))
    sent_msgs = backend.calls[-1]
    img_msgs = [
        m for m in sent_msgs
        if (isinstance(m.get("attachments"), list) and m["attachments"])
        or (isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"]))
    ]
    assert len(img_msgs) <= 1

    # CancelToken aborts cleanly
    token = CancelToken()
    token.cancel()
    cancelled_events = list(
        session.run_turn("Should stop immediately", auto_perceive=False, cancel_token=token)
    )
    assert cancelled_events[-1].kind == "done"


def test_gui_copilot_panel_dag_node_sparkle_and_thread_safe_bridge() -> None:
    _app()
    shell = MainShell()
    try:
        vol = demo_volume()
        fake_viewer = _FakeViewer()
        fake_viewer.add_image(vol[:, 0, 0], name="Phase")
        fake_viewer.add_image(vol[:, 1, 0], name="Fluorescence")
        fake_hv = type("_FakeHyperView", (), {"viewer": fake_viewer, "layers": list(fake_viewer.layers)})()
        shell._viewer_panel._hyperview = fake_hv
        shell._viewer_panel.ensure_hyperview = lambda: fake_hv

        # Copilot panel is present in widened right inspector and supports collapse
        shell.show()
        shell.resize(1200, 760)
        QApplication.processEvents()
        copilot = shell._inspector.copilot_panel
        assert copilot is not None
        assert shell._inspector.minimumWidth() >= 380

        copilot.set_collapsed(True)
        QApplication.processEvents()
        assert copilot._body.isVisible() is False

        # Enable Workflow mode and click ✦ button on a DagNodeItem
        shell.set_workflow_mode(True)
        QApplication.processEvents()
        dag = shell._workflow_dag
        assert dag is not None
        node_item = dag.graph_view.node_items["declump"]
        assert node_item._agent_btn_rect().width() > 10.0
        # Simulate clicking the ✦ micro-button on the DAG node header
        node_item.agent_requested.emit("declump")
        QApplication.processEvents()
        assert copilot._body.isVisible() is True
        assert "declump" in copilot.node_pill.text()

        # Inject scripted backend and run a real background QThread turn via GuiActionController
        backend = _ScriptedBackend(
            turns=[
                [
                    StreamChunk(text_delta="Tuning upstream threshold. "),
                    StreamChunk(
                        tool_calls=[
                            ProviderToolCall(
                                id="g1",
                                name="patch_node_params",
                                arguments={"node_id": "seg_ph", "params": {"local_offset": 0.05}},
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                ],
                [
                    StreamChunk(text_delta="Updated seg_ph cleanly."),
                    StreamChunk(finish_reason="stop"),
                ],
            ]
        )
        copilot._backend_factory = lambda _prof: backend
        copilot._session = None

        copilot.submit_prompt("Fix clumps on declump")
        deadline = time.monotonic() + 8.0
        while copilot._worker is not None and time.monotonic() < deadline:
            QApplication.processEvents()
            QTest.qWait(20)
        QApplication.processEvents()

        assert dag.workflow.node_map()["seg_ph"].params["local_offset"] == 0.05
        assert "[Upstream Fix: seg_ph]" in copilot.upstream_badge.text()
        assert "Updated seg_ph cleanly." in copilot.transcript.toPlainText()
        assert copilot.preview_label.pixmap() is not None

        # Undo via Copilot reverts DAG parameter cleanly
        copilot.undo_btn.click()
        QApplication.processEvents()
        assert dag.workflow.node_map()["seg_ph"].params["local_offset"] == 0.06
    finally:
        shell._viewer_panel._hyperview = None
        shell.close()
        QThreadPool.globalInstance().waitForDone(5000)
        QApplication.processEvents()
