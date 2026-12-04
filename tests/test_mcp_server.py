"""Tests for the zero-dependency ``momia3`` MCP stdio server."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from momia3.agent import HeadlessController, McpServer
from momia3.project import Project

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SP003_TIF = _REPO_ROOT / "data" / "SP_003.tif"


def _synthetic_stack() -> np.ndarray:
    rng = np.random.default_rng(7)
    phase = rng.normal(1.0, 0.02, size=(128, 128)).astype(np.float32)
    fl = rng.normal(0.05, 0.01, size=(128, 128)).astype(np.float32)
    for y0, y1, x0, x1 in [(20, 34, 24, 52), (48, 62, 60, 88), (76, 100, 30, 62)]:
        phase[y0:y1, x0:x1] -= 0.45
        fl[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2] += 0.75
    return np.stack([phase, fl], axis=0)


def test_mcp_server_protocol_and_resources(tmp_path: Path) -> None:
    tif_path = tmp_path / "sample.tif"
    tifffile.imwrite(tif_path, _synthetic_stack(), metadata={"axes": "CYX"})
    ctrl = HeadlessController.from_image(tif_path, pixel_microns=0.065)
    srv = McpServer(ctrl)

    # 1. Initialize + notification + ping
    init = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        }
    )
    assert init is not None and init["result"]["protocolVersion"] == "2025-03-26"
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert srv.initialized is True
    assert srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {},
    }

    # 2. tools/list
    tlist = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert tlist is not None
    names = [t["name"] for t in tlist["result"]["tools"]]
    assert len(names) == 10
    assert {"inspect_project", "select_scope", "perceive_roi", "inspect_node"}.issubset(names)

    # 3. perceive_roi -> returns MCP text + valid PNG image
    roi_resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "perceive_roi", "arguments": {"pack_mode": "grid"}},
        }
    )
    assert roi_resp is not None and roi_resp["result"]["isError"] is False
    blocks = roi_resp["result"]["content"]
    assert blocks[0]["type"] == "text"
    assert blocks[1]["type"] == "image" and blocks[1]["mimeType"] == "image/png"
    png_img = Image.open(io.BytesIO(base64.b64decode(blocks[1]["data"])))
    assert png_img.width <= 768

    # 4. resources/list + resources/read
    rlist = srv.handle_message({"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
    assert rlist is not None
    uris = [r["uri"] for r in rlist["result"]["resources"]]
    assert "momia3://workflow/current" in uris
    rread = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "resources/read",
            "params": {"uri": "momia3://workflow/current"},
        }
    )
    wf_json = json.loads(rread["result"]["contents"][0]["text"])
    assert "steps" in wf_json and len(wf_json["steps"]) >= 3

    # 5. Error handling
    bad_method = srv.handle_message({"jsonrpc": "2.0", "id": 7, "method": "unknown/op"})
    assert bad_method is not None and bad_method["error"]["code"] == -32601


def test_mcp_cli_stdio_subprocess_full_workflow(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    tif_path = raw_dir / "fov0.tif"
    tifffile.imwrite(tif_path, _synthetic_stack(), metadata={"axes": "CYX"})

    proj_dir = tmp_path / "exp.momia3"
    proj = Project.create(proj_dir, pixel_microns=0.065)
    proj.register_fovs([tif_path])

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "inspect_project", "arguments": {}}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "select_starter_framework",
                "arguments": {"template_name": "Phase Bacteria", "dark_foreground": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "inspect_node", "arguments": {"node_id": "declump", "zoom_crop": True}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "patch_node_params",
                "arguments": {"node_id": "declump", "params": {"min_distance": 3}},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "compile_project_pipeline", "arguments": {"name": "mcp_demo"}},
        },
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "momia3.pipeline.cli", "mcp", "--project", str(proj_dir), "--auto-confirm"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(responses) == 6  # notification produces no response

    by_id = {r["id"]: r for r in responses}
    proj_payload = json.loads(by_id[2]["result"]["content"][0]["text"])
    assert proj_payload["data"]["n_fovs"] == 1

    insp_blocks = by_id[4]["result"]["content"]
    assert any(b["type"] == "image" for b in insp_blocks)  # diptych (+ optional zoom crop)

    compiled_payload = json.loads(by_id[6]["result"]["content"][0]["text"])
    assert compiled_payload["ok"] is True
    assert (proj_dir / "pipelines" / "mcp_demo.json").is_file()


@pytest.mark.skipif(not _SP003_TIF.is_file(), reason="data/SP_003.tif not available")
def test_mcp_live_sp003_roi_and_diptych() -> None:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "perceive_roi", "arguments": {"pack_mode": "grid"}}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "select_starter_framework", "arguments": {"template_name": "Phase Bacteria", "dark_foreground": True}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "inspect_node", "arguments": {"node_id": "declump", "zoom_crop": True}},
        },
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "momia3.pipeline.cli",
            "mcp",
            "--image",
            str(_SP003_TIF),
            "--bounds",
            "400,656,400,656",
            "--pixel-microns",
            "0.0497",
        ],
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_id = {r["id"]: r for r in responses}
    roi_text = json.loads(by_id[2]["result"]["content"][0]["text"])
    assert roi_text["ok"] is True
    assert len(roi_text["data"]["channels"]) >= 1
    diptych_text = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert diptych_text["ok"] is True
    assert diptych_text["data"]["qc"]["n_objects"] > 0
