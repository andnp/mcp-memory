"""Restore of each curator operation, including refusal once anything affected has changed."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from mcp_memory.core.curation_identity import record_token
from mcp_memory.core.mutation_restore import RestoreExecutor
from mcp_memory.curation_action_uow import CurationTransaction, MutationResult
from mcp_memory.curation_records import CurationRun, CurationRunState
from mcp_memory.mutation_history import RestoreRequest, RestoreResult, RestoreResultStatus
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_action_store import PostgresCurationActionStore
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from mcp_memory.storage.postgres_mutation_history_store import PostgresMutationHistoryStore
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.support.postgres_queries import query_postgres

pytestmark = pytest.mark.medium


@pytest.fixture
def stores(postgres_storage_config) -> Iterator[SimpleNamespace]:
    ensure_postgres_schema(postgres_storage_config)
    manager = PostgresConnectionManager(postgres_storage_config)
    yield SimpleNamespace(
        manager=manager,
        repository=PostgresRelationalMemoryRepository(manager),
        history=PostgresMutationHistoryStore(manager),
        curation=PostgresCurationStore(manager),
        actions=PostgresCurationActionStore(manager),
    )
    manager.close()


def _memory(stores: SimpleNamespace, name: str):
    memory_id = str(uuid4())
    record = stores.repository.create_memory(
        f"{name} title",
        f"{name} content",
        ["workspace"],
        memory_id=memory_id,
        summary=f"{name} summary",
        tags=[name],
        memory_type="observation",
    )
    assert record is not None
    return record


def _apply(
    stores: SimpleNamespace,
    operation: str,
    target_ids: Sequence[str],
    apply: Callable[[CurationTransaction], MutationResult],
):
    run = CurationRun(
        run_id=uuid4(),
        frontier_key="restore-operations",
        context_fingerprint="restore-operations",
        state=CurationRunState.EXECUTING,
    )
    stores.curation.create_run(run)
    receipt = stores.actions.execute_action(
        run_id=run.run_id,
        action_id=uuid4(),
        target_ids=target_ids,
        expected_tokens={},
        apply=apply,
        operation=operation,
    )
    assert receipt.mutation_event_id is not None
    return receipt.mutation_event_id


def _restore(stores: SimpleNamespace, event_id: UUID) -> RestoreResult:
    tokens = {}
    for revision in stores.history.get_record_revisions(event_id):
        record = stores.repository.get_memory(str(revision.memory_id))
        assert record is not None
        tokens[revision.memory_id] = record_token(record)
    return RestoreExecutor(stores.actions, stores.history, curation_store=stores.curation).execute(
        RestoreRequest(
            target_event_id=event_id,
            expected_record_tokens=tokens,
            reason="undo the curator action",
            idempotency_key=f"restore-{event_id}",
        )
    )


def _state(stores: SimpleNamespace, event_id: UUID):
    memory_ids = {str(revision.memory_id) for revision in stores.history.get_record_revisions(event_id)}
    for revision in stores.history.get_link_revisions(event_id):
        memory_ids.update((str(revision.source_id), str(revision.target_id)))
    records = {memory_id: record_token(stores.repository.get_memory(memory_id)) for memory_id in memory_ids}
    links = {
        (link.source_id, link.target_id, link.link_type, link.context)
        for memory_id in memory_ids
        for link in stores.repository.get_links(memory_id)
    }
    return records, links


def _rewrite(stores: SimpleNamespace):
    record = _memory(stores, "rewrite")

    def apply(transaction: CurationTransaction) -> MutationResult:
        transaction.update_memory(record.id, title="New title", content="New content", summary="New", tags=["new"])
        return MutationResult("rewrite_memory", [record.id])

    return _apply(stores, "rewrite_memory", [record.id], apply), [record]


def _archive(stores: SimpleNamespace):
    record = _memory(stores, "archive")

    def apply(transaction: CurationTransaction) -> MutationResult:
        transaction.update_memory(record.id, status="archived")
        return MutationResult("archive_memory", [record.id])

    return _apply(stores, "archive_memory", [record.id], apply), [record]


OPERATIONS = {"rewrite": _rewrite, "archive": _archive}


@pytest.mark.parametrize("operation", OPERATIONS)
def test_restore_returns_every_affected_record_and_link(stores, operation: str) -> None:
    """Restore puts the semantic state of each original record and its links back."""
    event_id, originals = OPERATIONS[operation](stores)

    result = _restore(stores, event_id)

    assert result.status is RestoreResultStatus.APPLIED
    for original in originals:
        current = stores.repository.get_memory(original.id)
        assert record_token(current) == record_token(original)
        assert stores.repository.get_links(original.id) == []


@pytest.mark.parametrize("operation", OPERATIONS)
def test_restore_refuses_after_any_affected_record_changes(stores, operation: str) -> None:
    """One later edit to any affected record refuses the whole restore and writes nothing."""
    event_id, _originals = OPERATIONS[operation](stores)
    for revision in stores.history.get_record_revisions(event_id):
        record = stores.repository.get_memory(str(revision.memory_id))
        stores.repository.update_memory(record.id, title="Later edit")
        edited = _state(stores, event_id)

        result = _restore(stores, event_id)

        assert result.status is RestoreResultStatus.CONFLICT
        assert _state(stores, event_id) == edited
        stores.repository.update_memory(record.id, title=record.title)


def test_restore_of_an_archive_clears_the_retention_clock(stores) -> None:
    """A restored memory is no longer a candidate for archived-memory GC."""
    event_id, (original,) = _archive(stores)

    _restore(stores, event_id)

    rows = query_postgres(stores.manager, "SELECT archived_at FROM memories WHERE id = %s", (original.id,))
    assert rows[0][0] is None
