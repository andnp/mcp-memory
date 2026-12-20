from __future__ import annotations

from pathlib import Path

from mcp_memory.mcp.internal_services import internal_search_memory_records_service
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.mcp.services import search_memory_records_service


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
    assert runtime.repository.get_memory(memory_id).last_surfaced_at is not None
