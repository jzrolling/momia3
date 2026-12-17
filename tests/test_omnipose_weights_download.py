"""Tests for Omnipose-Lite weight downloader, mirror fallback, and CLI."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path

import pytest
from typer.testing import CliRunner

from momia3.models.omnipose_lite import weights as wmod
from momia3.pipeline.cli import app


class _FakeHTTPResp:
    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHTTPResp:
        return self

    def __exit__(self, *args) -> None:
        return None


def test_download_with_mirror_fallback_and_atomic_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    payload = b"OMNIPOSE_WEIGHTS" * 1024  # 16 KB synthetic checkpoint
    attempts: list[str] = []

    def fake_urlopen(req, timeout=120.0):
        attempts.append(req.full_url)
        if len(attempts) == 1:
            raise urllib.error.URLError("mirror 1 down")
        return _FakeHTTPResp(payload)

    monkeypatch.setattr(wmod.urllib.request, "urlopen", fake_urlopen)

    progress_events: list[tuple[int, int | None]] = []
    out = wmod.download_omnipose_weights(
        "bact_phase_omni",
        dest_dir=tmp_path,
        urls=["https://mirror1.example/m", "https://mirror2.example/m"],
        min_bytes=1024,
        progress_cb=lambda d, t: progress_events.append((d, t)),
    )
    assert out == tmp_path / "bact_phase_omnitorch_0"
    assert out.read_bytes() == payload
    assert not out.with_name(out.name + ".part").exists()
    assert len(attempts) == 2
    assert progress_events and progress_events[-1] == (len(payload), len(payload))

    # Second call without force=True skips network
    attempts.clear()
    out2 = wmod.download_omnipose_weights(
        "bact_phase_omni",
        dest_dir=tmp_path,
        urls=["https://mirror1.example/m"],
        min_bytes=1024,
    )
    assert out2 == out
    assert attempts == []


def test_rejects_tiny_html_error_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        wmod.urllib.request,
        "urlopen",
        lambda req, timeout=120.0: _FakeHTTPResp(b"<html>404 Not Found</html>"),
    )
    with pytest.raises(RuntimeError, match="Failed to download"):
        wmod.download_omnipose_weights(
            "bact_phase_omnitorch_0",
            dest_dir=tmp_path,
            urls=["https://mirror.example/404"],
            min_bytes=1024,
        )
    assert not (tmp_path / "bact_phase_omnitorch_0").exists()
    assert not (tmp_path / "bact_phase_omnitorch_0.part").exists()


def test_resolve_auto_download_and_cli_models_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wmod, "default_weights_dir", lambda: tmp_path)
    monkeypatch.setattr(wmod, "_candidate_paths", lambda name: [tmp_path / name])
    monkeypatch.setattr(
        wmod,
        "download_omnipose_weights",
        lambda model, progress_cb=None: (
            (tmp_path / model).write_bytes(b"X" * 2048) and (tmp_path / model)
        ),
    )

    with pytest.raises(FileNotFoundError, match="momia3 models download"):
        wmod.resolve_omnipose_weights(model="bact_phase_omnitorch_0", auto_download=False)

    resolved = wmod.resolve_omnipose_weights(model="bact_phase_omnitorch_0", auto_download=True)
    assert Path(resolved).is_file()

    runner = CliRunner()
    res = runner.invoke(app, ["models", "list"])
    assert res.exit_code == 0
    assert "bact_phase_omnitorch_0" in res.output
