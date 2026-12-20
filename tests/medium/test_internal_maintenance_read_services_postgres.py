from __future__ import annotations

from collections.abc import Sequence

import pytest

from mcp_memory.config import Config
from mcp_memory.context import ApplicationContext
from mcp_memory.mcp.internal_read_services import (
    internal_bounded_adjacency_service,
    internal_list_relationships_service,
    internal_maintenance_search_service,
    internal_peek_record_service,
)
from mcp_memory.relational.search import RelationalMemorySearchService
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.small.maintenance_read_repository_contract import assert_maintenance_read_preserves_telemetry
from tests.small.recording_retrieval_telemetry import RecordingRetrievalTelemetry
from tests.support.postgres_queries import query_postgres

pytestmark = pytest.mark.medium


def _postgres_telemetry_snapshot(
    manager: PostgresConnectionManager,
    memory_ids: Sequence[str],
) -> dict[str, tuple[object, ...]]:
    normalized_ids = list(dict.fromkeys(memory_ids))
    rows = query_postgres(
        manager,
        """
        SELECT id, read_count, access_score, last_accessed_at, last_surfaced_at
        FROM memories
        WHERE id = ANY(%s)
        """,
        (normalized_ids,),
    )
    return {str(row[0]): tuple(row[1:]) for row in rows}


class _ExplodingReadCache:
    def __getattr__(self, name: str):
        raise AssertionError(f"maintenance read unexpectedly touched shared cache: {name}")


def _context(postgres_manager) -> tuple[ApplicationContext, PostgresRelationalMemoryRepository]:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    context = ApplicationContext(
        db_manager=postgres_manager,
        workspace_id="workspace-alpha",
        repository=repository,
        relational_search=RelationalMemorySearchService(repository, Config()),
        read_cache=_ExplodingReadCache(),
        retrieval_telemetry=RecordingRetrievalTelemetry(),
    )
    return context, repository


def test_internal_maintenance_reads_are_bounded_authoritative_and_instrumented(postgres_manager) -> None:
    context, repository = _context(postgres_manager)
    root = repository.create_memory(
        title="Maintenance root",
        content="Authoritative maintenance search phrase.",
        workspace_ids=["workspace-alpha"],
    )
    neighbor = repository.create_memory(
        title="Maintenance neighbor",
        content="Neighbor content.",
        workspace_ids=["workspace-alpha"],
    )
    assert root is not None and neighbor is not None
    repository.add_link(root.id, neighbor.id, "DEPENDS_ON", "maintenance edge")
    repository.record_access(
        root.id,
        access_score=3.5,
        accessed_at="2026-07-14T12:00:00+00:00",
        increment_read_count=True,
    )
    repository.touch_last_surfaced([root.id], "2026-07-14T12:01:00+00:00")

    peek = assert_maintenance_read_preserves_telemetry(
        repository,
        [root.id, neighbor.id],
        lambda: internal_peek_record_service(context, {"memory_id": root.id}),
        telemetry_snapshot=lambda ids: _postgres_telemetry_snapshot(postgres_manager, ids),
    )
    search = internal_maintenance_search_service(
        context,
        {"query": "authoritative maintenance", "limit": 1},
    )
    relationships = internal_list_relationships_service(
        context,
        {"memory_id": root.id, "direction": "outgoing", "limit": 1},
    )
    adjacency = internal_bounded_adjacency_service(
        context,
        {"memory_id": root.id, "direction": "outgoing", "limit": 1},
    )

    assert peek["status"] == "ok"
    assert peek["record"]["memory_ref"] == f"mem-{root.memory_ref}"
    assert "budget" not in peek
    assert search["status"] == "ok"
    assert [item["record"]["memory_ref"] for item in search["results"]] == [
        f"mem-{root.memory_ref}"
    ]
    assert "budget" not in search
    assert relationships["relationships"][0]["link"]["target_id"] == neighbor.id
    assert adjacency["neighbors"][0]["record"]["memory_ref"] == f"mem-{neighbor.memory_ref}"
    assert "budget" not in adjacency

    internal_events = [event for event in context.retrieval_telemetry.events if event[1] == "internal"]
    assert {kind for kind, _caller, _memory_id in internal_events} == {"read", "search"}
    assert len(internal_events) == len(context.retrieval_telemetry.events)

    after = repository.get_memory(root.id)
    assert after is not None
    assert (after.read_count, after.access_score, after.last_accessed_at, after.last_surfaced_at) == (
        1,
        3.5,
        "2026-07-14T12:00:00+00:00",
        "2026-07-14T12:01:00+00:00",
    )
