from __future__ import annotations

import pytest

from mcp_memory.config import Config
from mcp_memory.context import ApplicationContext
from mcp_memory.mcp.internal_read_services import internal_read_memory_records_service
from mcp_memory.mcp.services import (
    read_memory_records_service,
    search_memory_records_service,
)
from mcp_memory.relational.search import RelationalMemorySearchService
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.small.recording_retrieval_telemetry import RecordingRetrievalTelemetry

pytestmark = pytest.mark.medium


def _context(postgres_manager) -> tuple[ApplicationContext, PostgresRelationalMemoryRepository]:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    return (
        ApplicationContext(
            db_manager=postgres_manager,
            workspace_id="workspace-alpha",
            repository=repository,
            relational_search=RelationalMemorySearchService(repository, Config()),
            retrieval_telemetry=RecordingRetrievalTelemetry(),
        ),
        repository,
    )


def test_agent_search_read_batch_workflow_uses_stable_references(postgres_manager) -> None:
    context, repository = _context(postgres_manager)
    first = repository.create_memory(
        title="Stable reference workflow alpha",
        content="Agents can read this stable reference workflow memory.",
        workspace_ids=["workspace-alpha"],
    )
    second = repository.create_memory(
        title="Stable reference workflow beta",
        content="Batch reads can retrieve this stable reference workflow memory.",
        workspace_ids=["workspace-alpha"],
    )
    assert first is not None and second is not None

    search = search_memory_records_service(
        context,
        {"query": "stable reference workflow", "limit": 5},
    )
    assert search["status"] == "ok"
    references = [result["memory_ref"] for result in search["results"]]
    assert references
    assert all(reference.startswith("mem-") for reference in references)
    assert all("memory_id" not in result for result in search["results"])

    batch = read_memory_records_service(
        context,
        {"memory_refs": references + ["mem-999999"]},
    )
    assert batch["status"] == "ok"
    assert {record["memory_ref"] for record in batch["records"]} == set(references)
    assert batch["missing"] == ["mem-999999"]

    single = read_memory_records_service(context, {"memory_refs": [references[0]]})
    assert single["status"] == "ok"
    assert single["records"][0]["memory_ref"] == references[0]

    legacy = read_memory_records_service(context, {"memory_refs": [first.id]})
    assert legacy["status"] == "ok"
    assert legacy["records"][0]["memory_ref"] == f"mem-{first.memory_ref}"

    read_ids = {memory_id for kind, _caller, memory_id in context.retrieval_telemetry.events if kind == "read"}
    expected_read_ids = {
        repository.resolve_memory_id(reference) for reference in references
    } | {first.id}
    assert read_ids == expected_read_ids


def test_batch_read_deduplicates_references_and_enforces_bound(postgres_manager) -> None:
    context, repository = _context(postgres_manager)
    record = repository.create_memory(
        title="Bounded batch reference",
        content="Bounded batch reference content.",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None
    reference = f"mem-{record.memory_ref}"

    batch = read_memory_records_service(
        context,
        {"memory_refs": [reference, reference]},
    )
    assert batch["status"] == "ok"
    assert len(batch["records"]) == 1
    assert "missing" not in batch

    with pytest.raises(ValueError, match="at most 20"):
        read_memory_records_service(
            context,
            {"memory_refs": [f"mem-{index}" for index in range(1, 22)]},
        )


def test_read_supports_summary_and_bounded_content_projections(postgres_manager) -> None:
    context, repository = _context(postgres_manager)
    record = repository.create_memory(
        title="Projection memory",
        content="0123456789" * 20,
        summary="Compact projection summary.",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None

    summary = internal_read_memory_records_service(
        context,
        {"memory_refs": [f"mem-{record.memory_ref}"], "summary_only": True},
    )
    chunk = internal_read_memory_records_service(
        context,
        {
            "memory_refs": [f"mem-{record.memory_ref}"],
            "content_offset": 5,
            "content_limit": 10,
        },
    )

    assert summary["records"][0] == {
        "memory_ref": f"mem-{record.memory_ref}",
        "title": "Projection memory",
        "summary": "Compact projection summary.",
    }
    assert chunk["records"][0]["content"] == "5678901234"
    assert chunk["records"][0]["content_has_more"] is True
