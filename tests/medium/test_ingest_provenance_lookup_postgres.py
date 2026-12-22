import time

import pytest

from mcp_memory.core.ingest_provenance import build_ingest_appended_metadata, build_ingest_created_metadata
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


def _create(
    repository: PostgresRelationalMemoryRepository,
    memory_id: str,
    metadata: dict[str, object],
    status: str = "active",
):
    repository.create_memory(
        title=memory_id,
        content="Body",
        workspace_ids=["ws"],
        status=status,
        metadata=metadata,
        memory_id=memory_id,
    )


def test_lookup_finds_active_memories_written_from_a_thought(postgres_manager) -> None:
    """
    Created and appended lineage both mark a thought as already written; archived memories do not.
    """
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    recorded_at = time.time() - 60
    _create(repository, "created", build_ingest_created_metadata(task_id="t", entry_ids=[1]))
    _create(repository, "appended", build_ingest_appended_metadata(task_id="t", entry_ids=[2]))
    _create(repository, "archived", build_ingest_created_metadata(task_id="t", entry_ids=[3]), status="archived")

    found = repository.find_ingested_memory_ids(dict.fromkeys((1, 2, 3, 4), recorded_at))

    assert found == {1: "created", 2: "appended"}


def test_lookup_ignores_memories_older_than_the_thought(postgres_manager) -> None:
    """
    A memory untouched since before the thought existed carries a reused journal id.
    """
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    _create(repository, "stale-id", build_ingest_created_metadata(task_id="t", entry_ids=[1]))

    assert repository.find_ingested_memory_ids({1: time.time() + 60}) == {}
