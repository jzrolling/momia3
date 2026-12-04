"""Zero-dependency stdio MCP (Model Context Protocol) server for ``momia3``.

Implements JSON-RPC 2.0 over newline-delimited stdio covering:
- ``initialize``, ``notifications/initialized``, ``ping``
- ``tools/list``, ``tools/call`` (emitting MCP ``text`` + ``image`` content blocks)
- ``resources/list``, ``resources/read`` (exposing workspace summary & current DAG)

Operates on :class:`~momia3.agent.controller.AgentController` (headless or
Project-backed) with zero Qt/napari or external ``mcp`` SDK dependencies.
"""

from __future__ import annotations

import json
import sys
from typing import Any, IO, Mapping, Sequence

from momia3.agent.controller import AgentController
from momia3.agent.tools import dispatch_tool, get_tools_for_toolsets
from momia3.pipeline.dag import export_workflow_json

__all__ = [
    "McpServer",
    "serve_stdio",
]

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class McpServer:
    """In-process and stdio JSON-RPC 2.0 handler for the ``momia3`` Agent Harness."""

    def __init__(
        self,
        controller: AgentController,
        *,
        toolsets: Sequence[str] | None = ("workspace", "image_dag"),
        server_name: str = "momia3-mcp",
        server_version: str = "0.1.0",
    ) -> None:
        self.controller = controller
        self.toolsets = tuple(toolsets) if toolsets is not None else None
        self.server_name = server_name
        self.server_version = server_version
        self.initialized = False

    def handle_message(self, msg: Mapping[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request/notification; return response or None."""
        if msg.get("jsonrpc") != "2.0" or "method" not in msg:
            if "id" in msg:
                return _jsonrpc_error(msg.get("id"), -32600, "Invalid JSON-RPC 2.0 request")
            return None

        method = str(msg["method"])
        params = msg.get("params") or {}
        req_id = msg.get("id")
        is_notification = "id" not in msg

        if method == "notifications/initialized":
            self.initialized = True
            return None
        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or "2024-11-05")
            proto = (
                client_ver
                if client_ver in SUPPORTED_PROTOCOL_VERSIONS
                else SUPPORTED_PROTOCOL_VERSIONS[-1]
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": proto,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version,
                    },
                    "instructions": (
                        "momia3 Vision-First Microbial DAG Harness. Start with inspect_project "
                        "and perceive_roi, use inspect_node for Input->Output diptych debugging, "
                        "and search_ops for L1 operator lookup."
                    ),
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            tools = [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": spec.params_model.model_json_schema(),
                }
                for spec in get_tools_for_toolsets(self.toolsets)
            ]
            return _jsonrpc_result(req_id, {"tools": tools})

        if method == "tools/call":
            if not isinstance(params, Mapping) or "name" not in params:
                return _jsonrpc_error(req_id, -32602, "tools/call requires 'name'")
            name = str(params["name"])
            args = params.get("arguments") or {}
            if not isinstance(args, Mapping):
                return _jsonrpc_error(req_id, -32602, "tools/call 'arguments' must be an object")

            outcome = dispatch_tool(self.controller, name, args)
            payload = outcome.to_text_payload()
            if outcome.attachments:
                payload["attachments"] = [
                    {
                        "kind": att.kind,
                        "width": att.width,
                        "height": att.height,
                        "caption": att.caption,
                        "metadata": att.metadata,
                    }
                    for att in outcome.attachments
                ]

            content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": json.dumps(payload, ensure_ascii=False, indent=2),
                }
            ]
            for att in outcome.attachments:
                content.append(
                    {
                        "type": "image",
                        "data": att.data_b64,
                        "mimeType": att.mime,
                    }
                )
            return _jsonrpc_result(
                req_id,
                {"content": content, "isError": not outcome.ok},
            )

        if method == "resources/list":
            return _jsonrpc_result(
                req_id,
                {
                    "resources": [
                        {
                            "uri": "momia3://workspace/summary",
                            "name": "Workspace Summary",
                            "description": "Active Project/image metadata, channels, and ROI bounds",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "momia3://workflow/current",
                            "name": "Current DAG Workflow",
                            "description": "Current DagWorkflow serialized as momia3 pipeline JSON",
                            "mimeType": "application/json",
                        },
                    ]
                },
            )

        if method == "resources/read":
            uri = str(params.get("uri") or "")
            if uri == "momia3://workspace/summary":
                text = json.dumps(self.controller.get_project_summary(), ensure_ascii=False, indent=2)
            elif uri == "momia3://workflow/current":
                text = json.dumps(
                    export_workflow_json(self.controller.get_workflow()),
                    ensure_ascii=False,
                    indent=2,
                )
            else:
                return _jsonrpc_error(req_id, -32602, f"Unknown resource URI: {uri!r}")
            return _jsonrpc_result(
                req_id,
                {
                    "contents": [
                        {"uri": uri, "mimeType": "application/json", "text": text}
                    ]
                },
            )

        if is_notification:
            return None
        return _jsonrpc_error(req_id, -32601, f"Method not found: {method!r}")

    def serve_streams(self, stdin: IO[str], stdout: IO[str]) -> None:
        """Read newline-delimited JSON-RPC messages from ``stdin`` until EOF."""
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
                continue
            if not isinstance(msg, Mapping):
                resp = _jsonrpc_error(None, -32600, "JSON-RPC message must be an object")
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
                continue
            try:
                resp = self.handle_message(msg)
            except Exception as exc:
                resp = _jsonrpc_error(msg.get("id"), -32603, f"Internal error: {exc}")
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()


def serve_stdio(
    controller: AgentController,
    *,
    toolsets: Sequence[str] | None = ("workspace", "image_dag"),
) -> None:
    """Run the blocking stdio MCP server on ``sys.stdin`` / ``sys.stdout``."""
    server = McpServer(controller, toolsets=toolsets)
    server.serve_streams(sys.stdin, sys.stdout)
