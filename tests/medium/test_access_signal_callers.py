from __future__ import annotations

import asyncio
from pathlib import Path

from mcp_memory.mcp.internal_read_services import (
    internal_read_memory_record_service,
    internal_search_memory_records_service,
)
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.mcp.services import (
    read_memory_record_service,
    search_memory_records_async_service,
    search_memory_records_service,
)
from mcp_memory.storage.shared_read_cache import SharedReadCache


def _runtime_with_memory(monkeypatch, tmp_path: Path, phrase: str):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.repository is not None
    assert runtime.workspace_id is not None
    record = runtime.repository.create_memory(
        title=f"{phrase} memory",
        content=f"{phrase} content for access signal tests",
        workspace_ids=[runtime.workspace_id],
        memory_type="fact",
    )
    assert record is not None
    return runtime, record.id


def test_internal_search_does_not_mark_results_surfaced(monkeypatch, tmp_path: Path) -> None:
    runtime, memory_id = _runtime_with_memory(monkeypatch, tmp_path, "internalsearch")

    payload = internal_search_memory_records_service(runtime, {"query": "internalsearch", "limit": 5})

    assert payload["status"] == "ok"
    assert payload["results"], "internal search should still return the seeded record"
    assert runtime.repository.get_memory(memory_id).last_surfaced_at is None


def test_external_search_marks_results_surfaced(monkeypatch, tmp_path: Path) -> None:
    runtime, memory_id = _runtime_with_memory(monkeypatch, tmp_path, "externalsearch")

    payload = search_memory_records_service(runtime, {"query": "externalsearch", "limit": 5})

    assert payload["status"] == "ok"
    assert payload["results"], "external search should return the seeded record"
    runtime.repository.flush()
    assert runtime.repository.get_memory(memory_id).last_surfaced_at is not None


def test_async_external_search_marks_results_surfaced(monkeypatch, tmp_path: Path) -> None:
    runtime, memory_id = _runtime_with_memory(monkeypatch, tmp_path, "asyncsearch")

    payload = asyncio.run(
        search_memory_records_async_service(runtime, {"query": "asyncsearch", "limit": 5})
    )

    assert payload["status"] == "ok"
    assert payload["results"], "async external search should return the seeded record"
    runtime.repository.flush()
    assert runtime.repository.get_memory(memory_id).last_surfaced_at is not None


def test_async_internal_search_does_not_mark_results_surfaced(monkeypatch, tmp_path: Path) -> None:
    runtime, memory_id = _runtime_with_memory(monkeypatch, tmp_path, "asyncinternal")

    payload = asyncio.run(
        search_memory_records_async_service(
            runtime, {"query": "asyncinternal", "limit": 5}, caller_kind="internal"
        )
    )

    assert payload["status"] == "ok"
    assert payload["results"], "async internal search should return the seeded record"
    assert runtime.repository.get_memory(memory_id).last_surfaced_at is None


def _access_signals(runtime, memory_id: str) -> tuple[int, float, str | None]:
    record = runtime.repository.get_memory(memory_id)
    assert record is not None
    return record.read_count, record.access_score, record.last_accessed_at


def test_internal_read_leaves_access_signals_unchanged(monkeypatch, tmp_path: Path) -> None:
    runtime, memory_id = _runtime_with_memory(monkeypatch, tmp_path, "internalread")

    payload = internal_read_memory_record_service(runtime, {"memory_id": memory_id})

    assert payload["status"] == "ok"
    assert _access_signals(runtime, memory_id) == (0, 0.0, None)


def test_external_read_records_access_signals(monkeypatch, tmp_path: Path) -> None:
    runtime, memory_id = _runtime_with_memory(monkeypatch, tmp_path, "externalread")

    payload = read_memory_record_service(runtime, {"memory_id": memory_id})

    assert payload["status"] == "ok"
    read_count, access_score, last_accessed_at = _access_signals(runtime, memory_id)
    assert read_count == 1
    assert access_score > 0
    assert last_accessed_at is not None


def test_internal_read_payload_matches_external_relationships(monkeypatch, tmp_path: Path) -> None:
    runtime, memory_id = _runtime_with_memory(monkeypatch, tmp_path, "relatedread")
    old = runtime.repository.create_memory(
        title="relatedread old memory",
        content="relatedread superseded content",
        workspace_ids=[runtime.workspace_id],
        memory_type="fact",
    )
    assert old is not None
    runtime.repository.add_link(memory_id, old.id, "SUPERSEDES")
    arguments = {"memory_id": memory_id, "include_relationships": True, "include_superseded": True}

    internal = internal_read_memory_record_service(runtime, arguments)
    external = read_memory_record_service(runtime, arguments)

    assert internal["status"] == external["status"] == "ok"
    assert internal.keys() == external.keys()
    for key in internal.keys() - {"record"}:
        assert internal[key] == external[key], key


def test_cached_external_read_still_records_access(monkeypatch, tmp_path: Path) -> None:
    runtime, memory_id = _runtime_with_memory(monkeypatch, tmp_path, "cachedread")
    runtime.read_cache = SharedReadCache(tmp_path / "shared_read_cache.sqlite3")

    first = read_memory_record_service(runtime, {"memory_id": memory_id})
    second = read_memory_record_service(runtime, {"memory_id": memory_id})

    assert first["status"] == second["status"] == "ok"
    assert _access_signals(runtime, memory_id)[0] == 2
