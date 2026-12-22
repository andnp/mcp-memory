
import pytest

from mcp_memory.core.ports.memory import MemoryCreateRequest
from mcp_memory.storage.postgres_connection import load_postgres_driver_modules
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from mcp_memory.storage.postgres_vector_store import PostgresVectorStore

pytestmark = pytest.mark.medium

psycopg, _ = load_postgres_driver_modules()


def test_create_memories_commits_records_and_fts_together(postgres_manager) -> None:
    """A batch create persists records, mappings, and keyword search rows."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)

    created = repository.create_memories(
        [
            MemoryCreateRequest(
                title="Batch alpha",
                content="Postgres batch indexing",
                workspace_ids=["workspace-a"],
                tags=["batch"],
                memory_id="batch-alpha",
            ),
            MemoryCreateRequest(
                title="Batch beta",
                content="Postgres transaction boundary",
                workspace_ids=["workspace-b"],
                memory_id="batch-beta",
            ),
        ]
    )

    assert [record.id for record in created] == ["batch-alpha", "batch-beta"]
    assert [record.memory_ref for record in created] == [1, 2]
    assert repository.search_keyword_memory_ids("indexing", limit=10) == ["batch-alpha"]
    alpha = repository.get_memory("batch-alpha")
    assert alpha is not None
    assert alpha.workspace_ids == ["workspace-a"]


def test_create_memories_rolls_back_the_entire_batch_on_insert_failure(postgres_manager) -> None:
    """A failed batch leaves no earlier records or FTS rows committed."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    request = MemoryCreateRequest(
        title="Duplicate batch",
        content="Will roll back",
        workspace_ids=["workspace"],
        memory_id="duplicate-batch",
    )

    with pytest.raises(psycopg.IntegrityError):
        repository.create_memories([request, request])

    assert repository.get_memory("duplicate-batch") is None
    assert repository.search_keyword_memory_ids("roll back", limit=10) == []


def test_search_epochs_are_persistent_and_lane_specific(postgres_manager):
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    initial = repository.get_search_epochs()

    record = repository.create_memory(
        "Epoch title",
        "Epoch content",
        ["workspace-1"],
        memory_id="epoch-memory",
    )
    after_memory = repository.get_search_epochs()
    assert after_memory["keyword"] > initial["keyword"]
    assert after_memory["vector"] == initial["vector"]
    assert after_memory["graph"] == initial["graph"]

    repository.add_link("epoch-memory", "epoch-memory", "DEPENDS_ON")
    after_link = repository.get_search_epochs()
    assert after_link["graph"] > after_memory["graph"]

    assert record is not None
    PostgresVectorStore(postgres_manager).upsert(
        source_kind="memory",
        source_id=record.id,
        workspace_id="workspace-1",
        model_name="test-model",
        embedding=[1.0, 0.0],
        source_updated_at=record.updated_at,
    )
    after_embedding = repository.get_search_epochs()
    assert after_embedding["vector"] > after_link["vector"]


def test_update_memory_accepts_a_stable_reference_when_replacing_tags(postgres_manager) -> None:
    """Agents name memories by reference, so a tagged update by reference must reach the same record."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    [created] = repository.create_memories(
        [
            MemoryCreateRequest(
                title="Reference update", content="Original content", workspace_ids=["workspace-a"], tags=["old"]
            )
        ]
    )

    updated = repository.update_memory(f"mem-{created.memory_ref}", content="Appended content", tags=["new"])

    assert updated is not None
    assert (updated.id, updated.content, updated.tags) == (created.id, "Appended content", ["new"])


def test_links_named_by_stable_reference_connect_the_referenced_records(postgres_manager) -> None:
    """A link added by reference is stored under record ids, and can be removed by reference."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    source, target = repository.create_memories(
        [
            MemoryCreateRequest(title="Source", content="Source content", workspace_ids=["workspace-a"]),
            MemoryCreateRequest(title="Target", content="Target content", workspace_ids=["workspace-a"]),
        ]
    )
    source_ref, target_ref = f"mem-{source.memory_ref}", f"mem-{target.memory_ref}"

    repository.add_link(source_ref, target_ref, "SUPPORTS")

    assert [link.source_id for link in repository.get_links(target.id, direction="incoming")] == [source.id]
    assert repository.remove_link(source_ref, target_ref, "SUPPORTS") is True
    assert repository.get_links(source.id, direction="outgoing") == []


def test_add_link_rejects_an_unknown_reference(postgres_manager) -> None:
    """A reference to no record must not be stored as a dangling link."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    [source] = repository.create_memories(
        [MemoryCreateRequest(title="Source", content="Source content", workspace_ids=["workspace-a"])]
    )

    with pytest.raises(ValueError, match="unknown memory reference"):
        repository.add_link(source.id, "mem-999999", "SUPPORTS")
