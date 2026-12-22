from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from uuid import UUID

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.ports.memory import MemoryRecord
from mcp_memory.core.task_handlers.curator_gather import gather_curator_group
from mcp_memory.storage.postgres_vector_store import PostgresVectorStore
from tests.support.curator_candidate_fixtures import BackendRepository, ProtectionHistory, make_record, make_task

pytestmark = pytest.mark.medium

MODEL = "test-model"


def _record(number: int, *, status: str = "active") -> MemoryRecord:
    record = make_record(str(UUID(int=number)), updated_at="2026-01-01T00:00:00+00:00")
    record.status = status
    return record


def _store(store: PostgresVectorStore, record: MemoryRecord, embedding: list[float]) -> None:
    store.upsert(
        source_kind="memory",
        source_id=record.id,
        workspace_id="workspace-other",
        model_name=MODEL,
        embedding=embedding,
    )


def _members(store: PostgresVectorStore, records: list[MemoryRecord], anchor: MemoryRecord) -> list[str]:
    ctx = cast(
        ApplicationContext,
        SimpleNamespace(
            repository=BackendRepository({"seeded-random": records}),
            embedder=SimpleNamespace(model_name=MODEL),
            vector_store=store,
            mutation_history=ProtectionHistory(),
            db_manager=None,
            workspace_id=None,
        ),
    )
    group = gather_curator_group(ctx, make_task(), [anchor])
    assert group is not None
    return [memory.memory_id for memory in group.memories]


def test_a_similar_memory_joins_the_anchor_and_an_unrelated_one_does_not(postgres_manager) -> None:
    """
    Neighbours are chosen by the similarity of stored embeddings, so only the close vector joins.
    """
    anchor, similar, unrelated = _record(1), _record(2), _record(3)
    store = PostgresVectorStore(postgres_manager)
    _store(store, anchor, [1.0, 0.0])
    _store(store, similar, [0.99, 0.14])
    _store(store, unrelated, [0.0, 1.0])

    assert _members(store, [anchor, similar, unrelated], anchor) == [anchor.id, similar.id]


def test_archived_memories_are_not_neighbours_and_do_not_crowd_out_an_active_one(postgres_manager) -> None:
    """
    Archived memories keep their embeddings and can outrank an active neighbour, which must still be found.
    """
    anchor, active = _record(1), _record(2)
    archived = [_record(number, status="archived") for number in range(10, 20)]
    store = PostgresVectorStore(postgres_manager)
    _store(store, anchor, [1.0, 0.0])
    _store(store, active, [0.99, 0.14])
    for memory in archived:
        _store(store, memory, [1.0, 0.0])

    assert _members(store, [anchor, active, *archived], anchor) == [anchor.id, active.id]


def test_an_anchor_without_a_stored_embedding_is_judged_alone(postgres_manager) -> None:
    """
    With no vector for the anchor there is nothing to compare, so a similar memory does not join.
    """
    anchor, other = _record(1), _record(2)
    store = PostgresVectorStore(postgres_manager)
    _store(store, other, [1.0, 0.0])

    assert _members(store, [anchor, other], anchor) == [anchor.id]
