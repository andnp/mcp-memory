from __future__ import annotations

import logging

import pytest

from mcp_memory.daemon_models import DaemonMetadata
from mcp_memory.server import MCPServer

pytestmark = pytest.mark.medium


def test_mcp_server_session_hook_failure_logs_transport_health_snapshot(monkeypatch, caplog) -> None:
    """
    A hook that keeps timing out is logged with what the daemon reports about its transport.
    """
    server = MCPServer(workspace_root="demo-workspace")
    server._daemon = DaemonMetadata(
        host="127.0.0.1",
        port=4242,
        pid=1,
        started_at=0.0,
        status="ready",
        socket_path="/tmp/mcp-memory-test.sock",
    )
    server._session_id = "session-123"
    calls: list[tuple[str, dict | None, float | None]] = []
    health_snapshot = {
        "status": "ready",
        "transport": "zmq",
        "transport_diagnostics": {
            "queued_waiter_count": 2,
            "request_slots_available": 0,
        },
    }

    def _fake_request_daemon_json(metadata, path: str, payload: dict | None, *, timeout_seconds=None):
        del metadata
        calls.append((path, payload, timeout_seconds))
        if path == "/api/hooks/session-start":
            raise TimeoutError("daemon_request_timed_out")
        if path == "/internal/health":
            return health_snapshot
        raise AssertionError(f"unexpected path: {path}")

    monkeypatch.setattr("mcp_memory.server.request_daemon_json", _fake_request_daemon_json)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", lambda: server._daemon)

    with caplog.at_level(logging.WARNING, logger="mcp_memory.server"):
        server._send_session_hook("session-start")

    assert [path for path, _payload, _timeout in calls] == [
        "/api/hooks/session-start",
        "/api/hooks/session-start",
        "/api/hooks/session-start",
        "/internal/health",
    ]
    assert calls[-1][2] == 0.2
    record = caplog.records[-1]
    assert record.session_id == "session-123"
    assert record.event_name == "session-start"
    assert record.transport_health_snapshot == health_snapshot
    assert "Failed to send session-start hook for session session-123" in record.getMessage()
