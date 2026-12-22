from datetime import UTC, datetime, timedelta

import pytest

from mcp_memory.config import Config
from mcp_memory.relational.search import RelationalMemorySearchService
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


def test_ranking_ladder_orders_working_and_fresh_above_stale_generic_match(postgres_manager) -> None:
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    now = datetime.now(UTC)

    evergreen = repository.create_memory(
        title="Platform design note",
        content="Generic platform note for the search overhaul.",
        summary="Evergreen fact.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
        tags=["generic", "search"],
        created_at=(now - timedelta(days=240)).isoformat(),
        updated_at=(now - timedelta(days=240)).isoformat(),
    )
    fresh = repository.create_memory(
        title="Platform journal update",
        content="Generic platform note capturing the newest search work.",
        summary="Fresh journal.",
        memory_type="journal",
        workspace_ids=["workspace-alpha"],
        tags=["generic", "search"],
        created_at=now.isoformat(),
        updated_at=now.isoformat(),
    )
    obsolete = repository.create_memory(
        title="Platform stale plan",
        content="Generic platform note for an obsolete search plan.",
        summary="Obsolete plan.",
        memory_type="plan",
        status="stale",
        workspace_ids=["workspace-alpha"],
        tags=["generic", "search"],
        created_at=(now - timedelta(days=30)).isoformat(),
        updated_at=(now - timedelta(days=30)).isoformat(),
    )
    working = repository.create_memory(
        title="Platform working thread",
        content="Generic platform note for the currently active search task.",
        summary="Working memory.",
        memory_type="observation",
        workspace_ids=["workspace-alpha"],
        tags=["generic", "search"],
        created_at=(now - timedelta(days=2)).isoformat(),
        updated_at=(now - timedelta(days=2)).isoformat(),
    )
    assert evergreen is not None and fresh is not None and obsolete is not None and working is not None

    repository.record_access(
        working.id,
        access_score=64.0,
        accessed_at=now.isoformat(),
    )
    repository.add_link(fresh.id, evergreen.id, "DEPENDS_ON")
    repository.add_link(working.id, evergreen.id, "DEPENDS_ON")

    results = service.search_memories("generic platform note", workspace_id="workspace-alpha", limit=4)

    assert results[-1].memory_id == obsolete.id
    positions = {result.memory_id: index for index, result in enumerate(results)}
    assert positions[evergreen.id] < positions[obsolete.id]
    assert positions[fresh.id] < positions[obsolete.id]
    assert results[0].score >= results[1].score >= results[2].score >= results[3].score

def test_recently_used_memory_ranks_first_between_otherwise_equivalent_memories(postgres_manager) -> None:
    """
    Memories that differ only by recorded use are ordered by that use, most recent first.
    """
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    service = RelationalMemorySearchService(repository, Config())
    now = datetime.now(UTC)
    stamp = (now - timedelta(days=3)).isoformat()
    twin = {
        "title": "Platform search note",
        "content": "Generic platform note for the search overhaul.",
        "summary": "Search note.",
        "memory_type": "fact",
        "workspace_ids": ["workspace-alpha"],
        "tags": ["generic", "search"],
        "created_at": stamp,
        "updated_at": stamp,
    }
    unused = repository.create_memory(**twin)
    used = repository.create_memory(**twin)
    assert unused is not None and used is not None

    repository.record_access(used.id, access_score=15.0, accessed_at=now.isoformat())

    results = service.search_memories("generic platform note", workspace_id="workspace-alpha", limit=2)

    assert [result.memory_id for result in results] == [used.id, unused.id]
    assert results[0].score > results[1].score
