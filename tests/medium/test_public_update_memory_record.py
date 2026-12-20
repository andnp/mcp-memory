from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_memory.core.direct_mutation_evidence import DirectMutationEvidence
from mcp_memory.core.ports.memory import format_memory_ref
from mcp_memory.mcp import transport
from mcp_memory.mcp.runtime import create_runtime

pytestmark = [pytest.mark.medium, pytest.mark.usefixtures("postgres_runtime")]


def _payload(response) -> dict:
    return json.loads(response[0].text)


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    context = create_runtime(cwd=workspace)
    try:
        yield context
    finally:
        context.close()


def _seed_memory(runtime, title: str = "Stale claim"):
    record = runtime.repository.create_memory(
        title=title,
        content="The deploy pipeline runs on the legacy runner.",
        summary="Legacy runner claim.",
        workspace_ids=[runtime.workspace_id or "global"],
        memory_type="fact",
    )
    assert record is not None
    stored = runtime.repository.get_memory(record.id)
    assert stored is not None and stored.memory_ref is not None
    return stored


@pytest.mark.asyncio
async def test_public_update_applies_requested_fields_and_records_evidence(
    runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: list[DirectMutationEvidence] = []
    store = runtime.direct_mutation_evidence
    original_save = store.save

    def capture(evidence: DirectMutationEvidence) -> DirectMutationEvidence:
        saved.append(evidence)
        return original_save(evidence)

    monkeypatch.setattr(store, "save", capture)
    record = _seed_memory(runtime)

    payload = _payload(
        await transport.dispatch_memory_tool(
            runtime,
            "update_memory_record",
            {"memory_ref": format_memory_ref(record.memory_ref), "title": "Current claim", "summary": "Runner moved."},
        )
    )

    assert payload["status"] == "ok", payload
    updated = runtime.repository.get_memory(record.id)
    assert updated is not None
    assert updated.title == "Current claim"
    assert updated.summary == "Runner moved."
    assert updated.content == record.content
    assert [item.tool_name for item in saved] == ["internal_update_memory_record"]


@pytest.mark.asyncio
async def test_public_status_only_request_retires_record(runtime) -> None:
    record = _seed_memory(runtime)

    payload = _payload(
        await transport.dispatch_memory_tool(
            runtime,
            "update_memory_record",
            {"memory_ref": format_memory_ref(record.memory_ref), "status": "archived"},
        )
    )

    assert payload["status"] == "ok", payload
    retired = runtime.repository.get_memory(record.id)
    assert retired is not None
    assert retired.status == "archived"


@pytest.mark.asyncio
async def test_public_update_rejects_unknown_and_legacy_identifiers(runtime) -> None:
    record = _seed_memory(runtime)

    unknown = _payload(
        await transport.dispatch_memory_tool(
            runtime, "update_memory_record", {"memory_ref": "mem-999999", "title": "Anything"}
        )
    )
    legacy_uuid = _payload(
        await transport.dispatch_memory_tool(
            runtime, "update_memory_record", {"memory_ref": record.id, "title": "Anything"}
        )
    )

    assert unknown == {"status": "error", "error": "memory_not_found"}
    assert legacy_uuid == {"status": "error", "error": "memory_not_found"}
    untouched = runtime.repository.get_memory(record.id)
    assert untouched is not None
    assert untouched.title == "Stale claim"


@pytest.mark.asyncio
async def test_public_update_rejects_requests_without_a_change(runtime) -> None:
    record = _seed_memory(runtime)

    payload = _payload(
        await transport.dispatch_memory_tool(
            runtime,
            "update_memory_record",
            {"memory_ref": format_memory_ref(record.memory_ref)},
        )
    )

    assert payload["status"] == "error"
    assert payload["error"] == "invalid_arguments"
