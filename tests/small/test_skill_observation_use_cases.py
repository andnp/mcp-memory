from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.application.memory_use_cases import RecordSkillObservationUseCase
from mcp_memory.application.ports import MemoryMutationDependencies
from mcp_memory.core.ports.memory import MemoryRecord

pytestmark = pytest.mark.small


def _observation(
    memory_id: str = "observation-1",
    *,
    memory_type: str = "observation",
    status: str = "active",
    title: str = "Observation title",
    content: str = "Observation content.",
    summary: str = "Observation summary.",
    workspace_ids: list[str] | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, object] | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id,
        title=title,
        content=content,
        summary=summary,
        type=memory_type,
        status=status,
        created_at="2026-08-08T12:00:00+00:00",
        updated_at="2026-08-08T12:00:00+00:00",
        read_count=0,
        access_score=0.0,
        last_accessed_at=None,
        last_surfaced_at=None,
        metadata=metadata or {},
        workspace_ids=workspace_ids or ["workspace-context"],
        tags=tags or ["skill-observation"],
        memory_ref=42,
    )


class _MemoryRepository:
    def __init__(self, records: list[MemoryRecord] | None = None) -> None:
        self.records = {record.id: record for record in records or []}

    def create_memory(
        self,
        *,
        title: str,
        content: str,
        summary: str,
        workspace_ids: list[str],
        tags: list[str],
        memory_type: str,
        status: str,
        metadata: dict[str, object],
    ) -> MemoryRecord:
        record = _observation(
            title=title,
            content=content,
            summary=summary,
            workspace_ids=workspace_ids,
            tags=tags,
            metadata=metadata,
        )
        self.records[record.id] = record
        return record

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self.records.get(memory_id)


def _context(
    repository: object = None, workspace_id: str | None = None
) -> MemoryMutationDependencies:
    return cast(
        MemoryMutationDependencies,
        SimpleNamespace(
            config=None,
            journal=None,
            repository=repository,
            task_queue=None,
            workspace_id=workspace_id,
        ),
    )


def _record_arguments(**overrides: object) -> dict[str, object]:
    arguments: dict[str, object] = {
        "title": "A useful observation",
        "content": "The skill produced a useful result.",
        "summary": "Useful skill observation",
        "skill": "write-good-tests",
        "observation_kind": "improvement",
        "privacy_classification": "private",
    }
    arguments.update(overrides)
    return arguments


def test_record_skill_observation_uses_explicit_workspace_and_persists_tags_metadata() -> None:
    repository = _MemoryRepository()
    context = _context(repository, "workspace-context")

    result = RecordSkillObservationUseCase(context).execute(
        _record_arguments(workspace_id="  workspace-explicit  ")
    )

    assert result == {
        "status": "ok",
        "record": {
            "memory_id": next(iter(repository.records)),
            "memory_ref": 42,
            "title": "A useful observation",
            "summary": "Useful skill observation",
            "status": "active",
            "memory_type": "observation",
            "tags": [
                "skill-observation",
                "skill:write-good-tests",
                "kind:improvement",
                "privacy:private",
            ],
        },
    }
    record = next(iter(repository.records.values()))
    assert record.workspace_ids == ["workspace-explicit"]
    assert record.tags == [
        "skill-observation",
        "skill:write-good-tests",
        "kind:improvement",
        "privacy:private",
    ]
    assert record.metadata == {
        "skill": "write-good-tests",
        "observation_kind": "improvement",
        "privacy_classification": "private",
        "review_status": "open",
    }


def test_record_skill_observation_reports_missing_repository() -> None:
    context = _context(workspace_id="workspace-context")

    result = RecordSkillObservationUseCase(context).execute(_record_arguments())

    assert result == {"status": "error", "error": "repository_not_initialized"}


def test_record_skill_observation_reports_missing_workspace() -> None:
    context = _context(_MemoryRepository())

    result = RecordSkillObservationUseCase(context).execute(_record_arguments())

    assert result == {"status": "error", "error": "workspace_not_initialized"}
