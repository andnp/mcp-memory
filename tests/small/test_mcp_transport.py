from __future__ import annotations

import json

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.mcp import transport


def _payload(response):
    return json.loads(response[0].text)


@pytest.mark.asyncio
async def test_dispatch_memory_tool_rejects_uninitialized_context() -> None:
    payload = _payload(await transport.dispatch_memory_tool(object(), "record_thought", {}))

    assert payload == {
        "error": "runtime_not_initialized",
        "status": "error",
        "tool": "record_thought",
    }


@pytest.mark.asyncio
async def test_dispatch_memory_tool_rejects_unknown_tool_name() -> None:
    payload = _payload(await transport.dispatch_memory_tool(ApplicationContext(), "typo_tool", {"query": "auth"}))

    assert payload == {
        "error": "unknown_tool",
        "status": "error",
        "tool": "typo_tool",
    }


@pytest.mark.asyncio
async def test_dispatch_memory_tool_omits_success_status() -> None:
    def _ok_service(_ctx: ApplicationContext, _arguments: dict) -> dict:
        return {"status": "ok", "results": []}

    payload = _payload(
        await transport._dispatch_tool(
            ApplicationContext(),
            "search_memory_records",
            {},
            service_resolver=lambda: {"search_memory_records": _ok_service},
            compact_success=True,
        )
    )

    assert payload == {"results": []}


@pytest.mark.parametrize(
    ("error", "exception"),
    [
        ("invalid_arguments", ValueError("bad arguments")),
        ("file_not_found", FileNotFoundError("missing memory.md")),
    ],
)
def test_call_service_sync_maps_common_service_errors(error: str, exception: Exception) -> None:
    def _failing_service(_ctx: ApplicationContext, _arguments: dict) -> dict:
        raise exception

    payload = _payload(transport._call_service_sync(_failing_service, ApplicationContext(), {"path": "demo"}))

    assert payload == {
        "detail": str(exception),
        "error": error,
        "status": "error",
    }


@pytest.mark.asyncio
async def test_internal_mutation_dispatch_persists_independent_evidence() -> None:
    class EvidenceStore:
        def __init__(self) -> None:
            self.items = []

        def save(self, evidence) -> None:
            self.items.append(evidence)

    store = EvidenceStore()
    ctx = ApplicationContext(session_id="session-123", direct_mutation_evidence=store, repository=object())

    def _service(_ctx: ApplicationContext, _arguments: dict) -> dict:
        return {"status": "ok", "record": {"id": "memory-1", "updated_at": "after"}}

    payload = _payload(await transport._dispatch_tool(
        ctx, "internal_update_memory_record", {"memory_id": "memory-1"},
        service_resolver=lambda: {"internal_update_memory_record": _service},
        record_evidence=True,
    ))

    assert payload["record"]["id"] == "memory-1"
    assert len(store.items) == 1
    assert store.items[0].outcome == "applied_verified"
    assert store.items[0].session_id == "session-123"


@pytest.mark.asyncio
async def test_internal_mutation_dispatch_reports_evidence_persistence_failure() -> None:
    class FailingEvidenceStore:
        def save(self, evidence) -> None:
            raise RuntimeError("database write failed")

    ctx = ApplicationContext(direct_mutation_evidence=FailingEvidenceStore(), repository=object())

    def _service(_ctx: ApplicationContext, _arguments: dict) -> dict:
        return {"status": "ok", "record": {"id": "memory-1", "updated_at": "after"}}

    with pytest.raises(RuntimeError, match="database write failed"):
        await transport._dispatch_tool(
            ctx, "internal_update_memory_record", {"memory_id": "memory-1"},
            service_resolver=lambda: {"internal_update_memory_record": _service},
            record_evidence=True,
        )
