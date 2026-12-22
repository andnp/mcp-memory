import asyncio
import json
import threading
from pathlib import Path
from typing import Any, cast

import pytest
from click.testing import CliRunner
from mcp import types
from mcp.types import TextContent

from mcp_memory.cli import main
from mcp_memory.mcp.handlers import call_memory_tool
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.mcp.tools import get_memory_tools
from mcp_memory.server import MCPServer
from tests.sdk.mcp import FakeAsyncContextManager

pytestmark = pytest.mark.medium


@pytest.mark.asyncio
async def test_call_memory_tool_returns_placeholder_payload() -> None:
    result = await call_memory_tool(None, "record_thought", {"content": "auth"})

    assert len(result) == 1
    assert isinstance(result[0], TextContent)
    payload = json.loads(result[0].text)
    assert payload["status"] == "error"
    assert payload["error"] == "runtime_not_initialized"


def test_get_memory_tools_returns_expected_names() -> None:
    """Expose only the minimal public memory surface."""
    tools = get_memory_tools()
    names = [tool.name for tool in tools]

    assert names == [
        "record_thought",
        "update_memory_record",
        "search_memory_records",
        "read_memory_records",
    ]

    update_tool = next(tool for tool in tools if tool.name == "update_memory_record")
    assert update_tool.input_schema["required"] == ["memory_ref"]
    assert update_tool.input_schema["properties"]["status"] == {"type": "string", "enum": ["archived"]}

    search_tool = next(tool for tool in tools if tool.name == "search_memory_records")
    assert search_tool.description is not None
    assert "read_memory_records" in search_tool.description
    assert set(search_tool.input_schema["properties"]) == {"query", "limit", "memory_type"}
    read_tool = next(tool for tool in tools if tool.name == "read_memory_records")
    assert read_tool.description is not None
    assert read_tool.input_schema == {
        "type": "object",
        "properties": {
            "memory_refs": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 20,
            },
        },
        "required": ["memory_refs"],
    }


def test_mcp_server_initializes_with_workspace_root() -> None:
    server = MCPServer(workspace_root="demo-workspace")

    assert server.workspace_root == "demo-workspace"


def test_mcp_server_defaults_to_current_workspace_root(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("mcp_memory.server.resolve_workspace_root", lambda: tmp_path)
    captured: dict[str, object] = {}

    server = MCPServer()
    server._daemon = object()

    def capture_request(_metadata, _path, payload, *, timeout_seconds=None):
        del timeout_seconds
        captured["payload"] = payload
        return {"status": "ok"}

    monkeypatch.setattr("mcp_memory.server.request_daemon_json", capture_request)

    assert server._request_json("/internal/tools", None) == {"status": "ok"}
    assert captured["payload"] == {"__workspace_root": str(tmp_path)}


def test_mcp_server_tool_requests_retry_once_after_transport_timeout(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    initial_daemon = object()
    refreshed_daemon = object()
    request_calls: list[tuple[object, str, dict | None]] = []
    ensure_calls: list[bool] = []

    def fake_request_daemon_json(metadata, path: str, payload: dict | None, *, timeout_seconds=None):
        request_calls.append((metadata, path, payload))
        if len(request_calls) == 1:
            raise TimeoutError("daemon_request_timed_out")
        return {"contents": [{"type": "text", "text": '{"status": "recorded"}'}]}

    def fake_ensure_daemon_started():
        ensure_calls.append(True)
        return refreshed_daemon

    monkeypatch.setattr("mcp_memory.server.request_daemon_json", fake_request_daemon_json)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", fake_ensure_daemon_started)

    server._daemon = initial_daemon

    payload = server._request_json_with_recovery(
        "/internal/tools/record_thought",
        {"content": "retry after timeout"},
    )

    assert payload == {"contents": [{"type": "text", "text": '{"status": "recorded"}'}]}
    assert ensure_calls == [True]
    assert request_calls == [
        (
            initial_daemon,
            "/internal/tools/record_thought",
            {"content": "retry after timeout", "__workspace_root": "demo-workspace"},
        ),
        (
            refreshed_daemon,
            "/internal/tools/record_thought",
            {"content": "retry after timeout", "__workspace_root": "demo-workspace"},
        ),
    ]


def test_mcp_server_tool_requests_retry_twice_after_transient_timeouts(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    initial_daemon = object()
    refreshed_daemon_first = object()
    refreshed_daemon_second = object()
    request_calls: list[tuple[object, str, dict | None]] = []
    ensure_calls: list[bool] = []
    refreshed_daemons = iter((refreshed_daemon_first, refreshed_daemon_second))

    def fake_request_daemon_json(metadata, path: str, payload: dict | None, *, timeout_seconds=None):
        request_calls.append((metadata, path, payload))
        if len(request_calls) < 3:
            raise TimeoutError("daemon_request_timed_out")
        return {"contents": [{"type": "text", "text": '{"status": "recorded"}'}]}

    def fake_ensure_daemon_started():
        ensure_calls.append(True)
        return next(refreshed_daemons)

    monkeypatch.setattr("mcp_memory.server.request_daemon_json", fake_request_daemon_json)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", fake_ensure_daemon_started)

    server._daemon = initial_daemon

    payload = server._request_json_with_recovery(
        "/internal/tools/record_thought",
        {"content": "retry after multiple timeouts"},
    )

    assert payload == {"contents": [{"type": "text", "text": '{"status": "recorded"}'}]}
    assert ensure_calls == [
        True,
        True,
    ]
    assert request_calls == [
        (
            initial_daemon,
            "/internal/tools/record_thought",
            {"content": "retry after multiple timeouts", "__workspace_root": "demo-workspace"},
        ),
        (
            refreshed_daemon_first,
            "/internal/tools/record_thought",
            {"content": "retry after multiple timeouts", "__workspace_root": "demo-workspace"},
        ),
        (
            refreshed_daemon_second,
            "/internal/tools/record_thought",
            {"content": "retry after multiple timeouts", "__workspace_root": "demo-workspace"},
        ),
    ]


def test_mcp_server_request_json_recovers_when_daemon_metadata_is_missing(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    refreshed_daemon = object()
    request_calls: list[tuple[object, str, dict | None]] = []
    ensure_calls: list[bool] = []

    def fake_request_daemon_json(metadata, path: str, payload: dict | None, *, timeout_seconds=None):
        request_calls.append((metadata, path, payload))
        return {"contents": [{"type": "text", "text": '{"status": "recorded"}'}]}

    def fake_ensure_daemon_started():
        ensure_calls.append(True)
        return refreshed_daemon

    monkeypatch.setattr("mcp_memory.server.request_daemon_json", fake_request_daemon_json)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", fake_ensure_daemon_started)

    server._daemon = None

    payload = server._request_json_with_recovery(
        "/internal/tools/record_thought",
        {"content": "recover after daemon metadata reset"},
    )

    assert payload == {"contents": [{"type": "text", "text": '{"status": "recorded"}'}]}
    assert ensure_calls == [True]
    assert request_calls == [
        (
            refreshed_daemon,
            "/internal/tools/record_thought",
            {"content": "recover after daemon metadata reset", "__workspace_root": "demo-workspace"},
        ),
    ]


def test_mcp_server_tool_requests_raise_after_exhausting_retry_budget(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    initial_daemon = object()
    refreshed_daemon_first = object()
    refreshed_daemon_second = object()
    request_calls: list[tuple[object, str, dict | None]] = []
    ensure_calls: list[bool] = []
    refreshed_daemons = iter((refreshed_daemon_first, refreshed_daemon_second))

    def fake_request_daemon_json(metadata, path: str, payload: dict | None, *, timeout_seconds=None):
        request_calls.append((metadata, path, payload))
        raise TimeoutError("daemon_request_timed_out")

    def fake_ensure_daemon_started():
        ensure_calls.append(True)
        return next(refreshed_daemons)

    monkeypatch.setattr("mcp_memory.server.request_daemon_json", fake_request_daemon_json)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", fake_ensure_daemon_started)

    server._daemon = initial_daemon

    with pytest.raises(TimeoutError, match="daemon_request_timed_out"):
        server._request_json_with_recovery(
            "/internal/tools/record_thought",
            {"content": "retry budget exhausted"},
        )

    assert ensure_calls == [
        True,
        True,
    ]
    assert request_calls == [
        (
            initial_daemon,
            "/internal/tools/record_thought",
            {"content": "retry budget exhausted", "__workspace_root": "demo-workspace"},
        ),
        (
            refreshed_daemon_first,
            "/internal/tools/record_thought",
            {"content": "retry budget exhausted", "__workspace_root": "demo-workspace"},
        ),
        (
            refreshed_daemon_second,
            "/internal/tools/record_thought",
            {"content": "retry budget exhausted", "__workspace_root": "demo-workspace"},
        ),
    ]


@pytest.mark.asyncio
async def test_public_proxy_serves_only_public_tools() -> None:
    """Keep other tools off the public surface even when the daemon offers them."""
    server = MCPServer(workspace_root="demo-workspace")
    server._daemon = object()

    def every_tool(_path: str, _payload: dict | None) -> dict[str, object]:
        extra = [types.Tool(name="internal_archive_memory_record", input_schema={"type": "object"})]
        tools = extra + get_memory_tools()
        return {
            "tools": [
                {"name": tool.name, "description": tool.description, "inputSchema": tool.input_schema}
                for tool in tools
            ]
        }

    server._request_json_with_recovery = every_tool  # type: ignore[method-assign]

    handler = server.server.get_request_handler("tools/list")
    assert handler is not None
    result = cast(
        types.ListToolsResult,
        await handler.handler(cast(Any, None), types.PaginatedRequestParams()),
    )

    names = {tool.name for tool in result.tools}
    assert names == {tool.name for tool in get_memory_tools()}


async def _join_background_work() -> None:
    background = asyncio.all_tasks() - {asyncio.current_task()}
    await asyncio.gather(*background, return_exceptions=True)
    await asyncio.get_running_loop().shutdown_default_executor()


def _stalled_server(monkeypatch, released: threading.Event, recoveries: list[str]) -> MCPServer:
    server = MCPServer(workspace_root="demo-workspace")
    server._daemon = object()

    def blocking_request(_path: str, _payload: dict | None) -> dict[str, object]:
        released.wait(5.0)
        return {"tools": [], "contents": []}

    monkeypatch.setattr("mcp_memory.server._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", lambda: recoveries.append("recovered"))
    monkeypatch.setattr(server, "_request_json_with_recovery", blocking_request)
    return server


@pytest.mark.asyncio
async def test_mcp_server_list_tools_times_out_when_sync_request_stalls(monkeypatch) -> None:
    """
    A stalled tool listing fails at the client budget and starts daemon recovery.
    """
    released = threading.Event()
    recoveries: list[str] = []
    server = _stalled_server(monkeypatch, released, recoveries)
    handler = server.server.get_request_handler("tools/list")
    assert handler is not None

    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await handler.handler(cast(Any, None), types.PaginatedRequestParams())

    released.set()
    await _join_background_work()
    assert recoveries == ["recovered"]


@pytest.mark.asyncio
async def test_mcp_server_call_tool_times_out_when_sync_request_stalls(monkeypatch) -> None:
    """
    A stalled tool call returns a timeout error at the client budget and starts daemon recovery.
    """
    released = threading.Event()
    recoveries: list[str] = []
    server = _stalled_server(monkeypatch, released, recoveries)
    handler = server.server.get_request_handler("tools/call")
    assert handler is not None

    result = cast(
        types.CallToolResult,
        await handler.handler(
            cast(Any, None),
            types.CallToolRequestParams(name="record_thought", arguments={"content": "auth"}),
        ),
    )

    released.set()
    await _join_background_work()
    assert result.is_error is True
    assert cast(TextContent, result.content[0]).text == "mcp_client_request_timed_out"
    assert recoveries == ["recovered"]


def test_mcp_server_client_timeout_budget_defaults_to_sixty_seconds() -> None:
    from mcp_memory import server as server_module

    assert server_module._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS == 60.0


@pytest.mark.asyncio
async def test_mcp_server_call_tool_surfaces_daemon_timeout_error_payload(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    server._daemon = object()
    def _timed_out_request(_path: str, _payload: dict | None) -> dict[str, object]:
        return {"status": "error", "error": "daemon_request_timed_out"}

    monkeypatch.setattr(server, "_request_json_with_recovery", _timed_out_request)

    handler = server.server.get_request_handler("tools/call")
    assert handler is not None
    result = cast(
        types.CallToolResult,
        await handler.handler(
            cast(Any, None),
            types.CallToolRequestParams(name="record_thought", arguments={"content": "auth"}),
        ),
    )
    result_content = cast(TextContent, result.content[0])

    assert result.is_error is True
    assert result_content.text == "daemon_request_timed_out"


@pytest.mark.asyncio
async def test_mcp_server_client_timeout_clears_cached_daemon_and_schedules_recovery(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    server._daemon = object()
    request_stall = threading.Event()
    recovery_started = threading.Event()
    allow_recovery = threading.Event()

    def blocking_request(_path: str, _payload: dict | None) -> dict[str, object]:
        request_stall.wait(0.05)
        return {"tools": []}

    def blocking_recovery():
        recovery_started.set()
        allow_recovery.wait(1)
        return object()

    monkeypatch.setattr(
        "mcp_memory.server._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(server, "_request_json_with_recovery", blocking_request)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", blocking_recovery)

    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    assert server._daemon is None
    assert server._daemon_recovery_task is not None
    assert await asyncio.to_thread(recovery_started.wait, 1)

    allow_recovery.set()
    await asyncio.wait_for(cast(asyncio.Task[None], server._daemon_recovery_task), timeout=1)


@pytest.mark.asyncio
async def test_mcp_server_repeated_client_timeouts_do_not_spawn_duplicate_recovery_tasks(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    request_stall = threading.Event()
    recovery_started = threading.Event()
    allow_recovery = threading.Event()
    recovery_call_count = 0

    def blocking_request(_path: str, _payload: dict | None) -> dict[str, object]:
        request_stall.wait(0.05)
        return {"tools": []}

    def blocking_recovery():
        nonlocal recovery_call_count
        recovery_call_count += 1
        recovery_started.set()
        allow_recovery.wait(1)
        return object()

    monkeypatch.setattr(
        "mcp_memory.server._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(server, "_request_json_with_recovery", blocking_request)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", blocking_recovery)

    server._daemon = object()
    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    assert await asyncio.to_thread(recovery_started.wait, 1)

    server._daemon = object()
    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    assert recovery_call_count == 1

    allow_recovery.set()
    await asyncio.wait_for(cast(asyncio.Task[None], server._daemon_recovery_task), timeout=1)


@pytest.mark.asyncio
async def test_mcp_server_successful_background_recovery_updates_cached_daemon(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    server._daemon = object()
    request_stall = threading.Event()
    refreshed_daemon = object()

    def blocking_request(_path: str, _payload: dict | None) -> dict[str, object]:
        request_stall.wait(0.05)
        return {"tools": []}

    def successful_recovery():
        return refreshed_daemon

    monkeypatch.setattr(
        "mcp_memory.server._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(server, "_request_json_with_recovery", blocking_request)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", successful_recovery)

    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    await asyncio.wait_for(cast(asyncio.Task[None], server._daemon_recovery_task), timeout=1)

    assert server._daemon is refreshed_daemon


@pytest.mark.asyncio
async def test_mcp_server_successful_request_after_timeout_succeeds(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    request_stall = threading.Event()
    recovered_daemon = object()
    request_count = 0

    def sometimes_blocking_request(_path: str, _payload: dict | None) -> dict[str, object]:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            request_stall.wait(0.05)
        return {"tools": []}

    def successful_recovery():
        return recovered_daemon

    monkeypatch.setattr(
        "mcp_memory.server._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(server, "_request_json_with_recovery", sometimes_blocking_request)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", successful_recovery)

    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    await asyncio.wait_for(cast(asyncio.Task[None], server._daemon_recovery_task), timeout=1)

    payload = await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    assert payload == {"tools": []}


@pytest.mark.asyncio
async def test_mcp_server_sync_timeout_does_not_count_as_client_timeout(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    daemon = object()

    def timed_out_request(_path: str, _payload: dict | None) -> dict[str, object]:
        raise TimeoutError("daemon_request_timed_out")

    monkeypatch.setattr(server, "_request_json_with_recovery", timed_out_request)

    server._daemon = daemon

    with pytest.raises(TimeoutError, match="daemon_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    assert server._daemon is daemon
    assert server._daemon_recovery_task is None


@pytest.mark.asyncio
async def test_mcp_server_repeated_client_timeouts_refresh_without_stopping_daemon(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    request_stall = threading.Event()
    ensure_calls: list[bool] = []
    refreshed_daemons = [object(), object()]

    def blocking_request(_path: str, _payload: dict | None) -> dict[str, object]:
        request_stall.wait(0.05)
        return {"tools": []}

    def successful_recovery():
        ensure_calls.append(True)
        return refreshed_daemons[len(ensure_calls) - 1]

    monkeypatch.setattr(
        "mcp_memory.server._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(server, "_request_json_with_recovery", blocking_request)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", successful_recovery)

    server._daemon = object()
    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    await asyncio.wait_for(cast(asyncio.Task[None], server._daemon_recovery_task), timeout=1)

    assert ensure_calls == [True]

    server._daemon = object()
    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    await asyncio.wait_for(cast(asyncio.Task[None], server._daemon_recovery_task), timeout=1)

    assert ensure_calls == [
        True,
        True,
    ]
    assert server._daemon is refreshed_daemons[-1]


@pytest.mark.asyncio
async def test_mcp_server_recovery_coalesces_inflight_timeout(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    request_stall = threading.Event()
    first_recovery_started = threading.Event()
    allow_first_recovery = threading.Event()
    ensure_calls: list[bool] = []
    recovered_daemon = object()

    def blocking_request(_path: str, _payload: dict | None) -> dict[str, object]:
        request_stall.wait(0.05)
        return {"tools": []}

    def staged_recovery():
        ensure_calls.append(True)
        first_recovery_started.set()
        allow_first_recovery.wait(1)
        return recovered_daemon

    monkeypatch.setattr(
        "mcp_memory.server._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(server, "_request_json_with_recovery", blocking_request)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", staged_recovery)

    server._daemon = object()
    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    assert await asyncio.to_thread(first_recovery_started.wait, 1)
    first_recovery_task = server._daemon_recovery_task

    server._daemon = object()
    with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
        await server._request_daemon_json_with_client_timeout("/internal/tools", None)

    assert server._daemon_recovery_task is first_recovery_task

    allow_first_recovery.set()
    await asyncio.wait_for(cast(asyncio.Task[None], first_recovery_task), timeout=1)

    assert ensure_calls == [True]
    assert server._daemon is recovered_daemon


@pytest.mark.asyncio
async def test_mcp_server_failed_background_recovery_logs_warning(monkeypatch, caplog: pytest.LogCaptureFixture) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    server._daemon = object()
    request_stall = threading.Event()

    def blocking_request(_path: str, _payload: dict | None) -> dict[str, object]:
        request_stall.wait(0.05)
        return {"tools": []}

    def failing_recovery():
        raise RuntimeError("recovery failed for demo-workspace")

    monkeypatch.setattr(
        "mcp_memory.server._DAEMON_BACKED_MCP_CLIENT_TIMEOUT_SECONDS",
        0.01,
    )
    monkeypatch.setattr(server, "_request_json_with_recovery", blocking_request)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", failing_recovery)

    with caplog.at_level("WARNING"):
        with pytest.raises(TimeoutError, match="mcp_client_request_timed_out"):
            await server._request_daemon_json_with_client_timeout("/internal/tools", None)

        while server._daemon_recovery_task is not None:
            await asyncio.sleep(0)

    assert server._daemon is None
    assert "Background daemon metadata recovery failed after client timeout" in caplog.text
    warning_record = next(
        record
        for record in caplog.records
        if record.message == "Background daemon metadata recovery failed after client timeout"
    )
    assert warning_record.__dict__["workspace_root"] == "demo-workspace"
    assert warning_record.__dict__["error"] == "recovery failed for demo-workspace"


@pytest.mark.asyncio
async def test_mcp_server_suspend_monitor_clears_daemon_and_starts_recovery(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    sentinel_daemon = object()
    server._daemon = sentinel_daemon

    recovery_started = threading.Event()
    allow_recovery = threading.Event()
    refreshed_daemon = object()

    def fake_recovery():
        recovery_started.set()
        allow_recovery.wait(2)
        return refreshed_daemon

    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", fake_recovery)

    # Simulate a large CLOCK_BOOTTIME jump on the second call (machine slept for 60s).
    boottime_calls = [0]
    mono_calls = [0]

    def fake_boottime() -> float:
        boottime_calls[0] += 1
        return 0.0 if boottime_calls[0] == 1 else 61.0

    def fake_monotonic() -> float:
        mono_calls[0] += 1
        return 0.0 if mono_calls[0] == 1 else 0.001

    monkeypatch.setattr("mcp_memory.server.suspend_aware_now", fake_boottime)
    monkeypatch.setattr("mcp_memory.server._time_module", type("_t", (), {"monotonic": staticmethod(fake_monotonic)})())
    monkeypatch.setattr("mcp_memory.server._SUSPEND_RESUME_CHECK_INTERVAL_SECONDS", 0.01)

    task = asyncio.create_task(server._monitor_suspend_resume())
    try:
        # Wait for recovery to start (confirms monitor fired and invalidated the daemon).
        assert await asyncio.to_thread(recovery_started.wait, 1)
        # While recovery is in-flight, daemon is cleared.
        assert server._daemon is None
        # A recovery task was scheduled.
        assert server._daemon_recovery_task is not None
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        allow_recovery.set()
        if server._daemon_recovery_task is not None:
            await asyncio.wait_for(server._daemon_recovery_task, timeout=2)


@pytest.mark.asyncio
async def test_mcp_server_suspend_monitor_does_not_trigger_without_sleep(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    sentinel_daemon = object()
    server._daemon = sentinel_daemon

    recovery_started = threading.Event()

    def fake_recovery():
        recovery_started.set()
        return object()

    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", fake_recovery)

    # Both boottime and monotonic advance by ~1s per call (no sleep occurred).
    call_count = [0]

    def fake_boottime() -> float:
        call_count[0] += 1
        return float(call_count[0])

    def fake_monotonic() -> float:
        return float(call_count[0])

    monkeypatch.setattr("mcp_memory.server.suspend_aware_now", fake_boottime)
    monkeypatch.setattr("mcp_memory.server._time_module", type("_t", (), {"monotonic": staticmethod(fake_monotonic)})())
    monkeypatch.setattr("mcp_memory.server._SUSPEND_RESUME_CHECK_INTERVAL_SECONDS", 0.01)

    task = asyncio.create_task(server._monitor_suspend_resume())
    try:
        await asyncio.sleep(0.05)
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    assert server._daemon is sentinel_daemon
    assert not recovery_started.is_set()


@pytest.mark.asyncio
async def test_mcp_server_tool_handlers_succeed_with_client_timeout_wrapper(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    server._daemon = object()

    def fake_request(path: str, payload: dict | None) -> dict[str, object]:
        if path == "/internal/tools":
            assert payload is None
            return {
                "tools": [
                    {
                        "name": "record_thought",
                        "description": "Record a durable memory.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"content": {"type": "string"}},
                            "required": ["content"],
                        },
                    }
                ]
            }
        assert path == "/internal/tools/record_thought"
        assert payload == {"content": "auth"}
        return {"contents": [{"text": '{"status": "recorded"}'}]}

    monkeypatch.setattr(server, "_request_json_with_recovery", fake_request)

    list_tools_handler = server.server.get_request_handler("tools/list")
    assert list_tools_handler is not None
    list_result = cast(
        types.ListToolsResult,
        await list_tools_handler.handler(cast(Any, None), types.PaginatedRequestParams()),
    )

    assert [tool.name for tool in list_result.tools] == ["record_thought"]
    assert list_result.tools[0].description == "Record a durable memory."

    call_tool_handler = server.server.get_request_handler("tools/call")
    assert call_tool_handler is not None
    call_result = cast(
        types.CallToolResult,
        await call_tool_handler.handler(
            cast(Any, None),
            types.CallToolRequestParams(name="record_thought", arguments={"content": "auth"}),
        ),
    )
    call_result_content = cast(TextContent, call_result.content[0])

    assert call_result.is_error is False
    assert call_result_content.text == '{"status": "recorded"}'


@pytest.mark.asyncio
async def test_call_memory_tool_records_real_journal_entry(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    runtime = create_runtime(workspace_root_override=None, cwd=tmp_path / "workspace")
    try:
        result = await call_memory_tool(runtime, "record_thought", {"content": "wire up mcp handlers"})
        payload = json.loads(result[0].text)

        assert payload == {"status": "recorded"}
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_mcp_server_run_autostarts_daemon_and_invokes_stdio(monkeypatch) -> None:
    read_stream = object()
    write_stream = object()
    captured: dict[str, object] = {}
    hook_calls: list[tuple[str, dict[str, object]]] = []
    events: list[str] = []

    server = MCPServer(workspace_root="demo")

    async def fake_run(read_arg, write_arg, init_options) -> None:
        events.append("stdio-run")
        captured["read_stream"] = read_arg
        captured["write_stream"] = write_arg
        captured["init_options"] = init_options

    class FakeMetadata:
        base_url = "http://127.0.0.1:8123"

    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", lambda: FakeMetadata())
    monkeypatch.setattr(
        server,
        "_request_json",
        lambda path, payload: events.append(path) or hook_calls.append((path, payload)) or {"status": "ok"},
    )
    monkeypatch.setattr(
        "mcp_memory.server.stdio_server",
        lambda: FakeAsyncContextManager((read_stream, write_stream)),
    )
    monkeypatch.setattr(server.server, "run", fake_run)

    await server.run()

    assert captured["read_stream"] is read_stream
    assert captured["write_stream"] is write_stream
    assert captured["init_options"] is not None
    assert [path for path, _ in hook_calls] == ["/api/hooks/session-start", "/api/hooks/session-end"]
    assert events.index("/api/hooks/session-start") < events.index("/api/hooks/session-end")
    start_payload = hook_calls[0][1]
    end_payload = hook_calls[1][1]
    assert start_payload["session_id"] == end_payload["session_id"]
    assert start_payload["source"] == "mcp-stdio"


@pytest.mark.asyncio
async def test_mcp_server_run_still_sends_session_end_hook_on_failure(monkeypatch) -> None:
    hook_calls: list[tuple[str, dict[str, object]]] = []
    server = MCPServer(workspace_root="demo")

    class FakeMetadata:
        base_url = "http://127.0.0.1:8123"

    async def fake_run(*_args) -> None:
        raise RuntimeError("stdio disconnected")

    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", lambda: FakeMetadata())
    monkeypatch.setattr(
        server,
        "_request_json",
        lambda path, payload: hook_calls.append((path, payload)) or {"status": "ok"},
    )
    monkeypatch.setattr(
        "mcp_memory.server.stdio_server",
        lambda: FakeAsyncContextManager((object(), object())),
    )
    monkeypatch.setattr(server.server, "run", fake_run)

    with pytest.raises(RuntimeError, match="stdio disconnected"):
        await server.run()

    assert [path for path, _ in hook_calls] == ["/api/hooks/session-start", "/api/hooks/session-end"]
    assert hook_calls[0][1]["session_id"] == hook_calls[1][1]["session_id"]


@pytest.mark.asyncio
async def test_mcp_server_run_does_not_start_daemon_only_for_session_end(monkeypatch) -> None:
    hook_calls: list[str] = []
    server = MCPServer(workspace_root="demo")

    def _daemon_unavailable(*_args, **_kwargs):
        raise RuntimeError("daemon unavailable")

    async def fake_run(*_args) -> None:
        return None

    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", _daemon_unavailable)
    monkeypatch.setattr(
        server,
        "_request_json",
        lambda path, payload: hook_calls.append(path) or {"status": "ok"},
    )
    monkeypatch.setattr(
        "mcp_memory.server.stdio_server",
        lambda: FakeAsyncContextManager((object(), object())),
    )
    monkeypatch.setattr(server.server, "run", fake_run)

    await server.run()

    assert hook_calls == []


def test_cli_help_lists_grouped_public_commands() -> None:
    runner = CliRunner()

    result = runner.invoke(main, ["--help"])
    help_lines = result.output.splitlines()
    command_lines = [line.strip() for line in help_lines if line.startswith("  ")]

    assert result.exit_code == 0
    assert "run" in result.output
    assert "daemon" in result.output
    assert "memory" in result.output
    assert "admin" in result.output
    assert not any(line.startswith("log") for line in command_lines)
    assert not any(line.startswith("install") for line in command_lines)
    assert not any(line.startswith("agents") for line in command_lines)
    assert not any(line.startswith("stats") for line in command_lines)
    assert not any(line.startswith("stash") for line in command_lines)
    assert not any(line.startswith("import-markdown") for line in command_lines)
    assert "daemon-status" not in result.output
    assert "daemon-stop" not in result.output
    assert "daemon-restart" not in result.output
    assert "dashboard" not in result.output
    assert not any(line.strip().startswith("logs") for line in help_lines)
    assert not any(line.strip().startswith("log-summary") for line in help_lines)
    assert not any(line.strip().startswith("log-prune") for line in help_lines)


def test_daemon_help_lists_nested_management_commands() -> None:
    runner = CliRunner()

    result = runner.invoke(main, ["daemon", "--help"])

    assert result.exit_code == 0
    assert "status" in result.output
    assert "stop" in result.output
    assert "restart" in result.output
    assert "dashboard" not in result.output


def test_admin_log_help_lists_nested_log_commands() -> None:
    runner = CliRunner()

    result = runner.invoke(main, ["admin", "log", "--help"])

    assert result.exit_code == 0
    assert "list" in result.output
    assert "summary" in result.output
    assert "prune" in result.output


@pytest.mark.asyncio
async def test_mcp_server_health_monitor_clears_daemon_and_starts_recovery_on_probe_failure(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    sentinel_daemon = object()
    server._daemon = sentinel_daemon

    recovery_started = threading.Event()
    allow_recovery = threading.Event()
    refreshed_daemon = object()

    def fake_recovery():
        recovery_started.set()
        allow_recovery.wait(2)
        return refreshed_daemon

    def fake_probe(metadata, path: str, payload, *, timeout_seconds=None):
        raise TimeoutError("daemon_request_timed_out")

    monkeypatch.setattr("mcp_memory.server.request_daemon_json", fake_probe)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", fake_recovery)
    monkeypatch.setattr("mcp_memory.server._DAEMON_HEALTH_POLL_INTERVAL_SECONDS", 0.01)

    task = asyncio.create_task(server._monitor_daemon_health())
    try:
        assert await asyncio.to_thread(recovery_started.wait, 1)
        assert server._daemon is None
        assert server._daemon_recovery_task is not None
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        allow_recovery.set()
        if server._daemon_recovery_task is not None:
            await asyncio.wait_for(server._daemon_recovery_task, timeout=2)


@pytest.mark.asyncio
async def test_mcp_server_health_monitor_does_not_trigger_when_probe_succeeds(monkeypatch) -> None:
    server = MCPServer(workspace_root="demo-workspace")
    sentinel_daemon = object()
    server._daemon = sentinel_daemon

    recovery_started = threading.Event()

    def fake_recovery():
        recovery_started.set()
        return object()

    def fake_probe(metadata, path: str, payload, *, timeout_seconds=None):
        return {"status": "ready"}

    monkeypatch.setattr("mcp_memory.server.request_daemon_json", fake_probe)
    monkeypatch.setattr("mcp_memory.server.ensure_daemon_started", fake_recovery)
    monkeypatch.setattr("mcp_memory.server._DAEMON_HEALTH_POLL_INTERVAL_SECONDS", 0.01)

    task = asyncio.create_task(server._monitor_daemon_health())
    try:
        await asyncio.sleep(0.05)
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    assert server._daemon is sentinel_daemon
    assert not recovery_started.is_set()
