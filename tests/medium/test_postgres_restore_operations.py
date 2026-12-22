"""Restore of each curator operation, including refusal once anything affected has changed."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from types import SimpleNamespace
from typing import cast
from uuid import UUID, uuid4

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_identity import record_token
from mcp_memory.core.mutation_restore import RestoreExecutor
from mcp_memory.curation_action_uow import CurationTransaction, MutationResult
from mcp_memory.curation_records import CurationRun, CurationRunState
from mcp_memory.daemon_ports import ManagementControllerPort
from mcp_memory.management.service import ManagementService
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
            idempotency_key=f"restore-{uuid4()}",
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


def _merge(stores: SimpleNamespace):
    canonical = _memory(stores, "canonical")
    source = _memory(stores, "source")

    def apply(transaction: CurationTransaction) -> MutationResult:
        transaction.update_memory(
            canonical.id,
            title="Merged title",
            content="Merged content",
            tags=["canonical", "source"],
            metadata={**canonical.metadata, "merged_source_ids": [source.id]},
        )
        transaction.add_link(canonical.id, source.id, "SUPERSEDES", "merged")
        transaction.update_memory(source.id, status="archived")
        return MutationResult("merge_memories", [canonical.id, source.id])

    return _apply(stores, "merge_memories", [canonical.id, source.id], apply), [canonical, source]


def _split(stores: SimpleNamespace):
    original = _memory(stores, "original")
    part_ids = [str(uuid4()), str(uuid4())]

    def apply(transaction: CurationTransaction) -> MutationResult:
        for part_id in part_ids:
            transaction.create_memory(
                memory_id=part_id,
                title="Part title",
                content="Part content",
                workspace_ids=["workspace"],
                memory_type="observation",
            )
            transaction.add_link(part_id, original.id, "DEPENDS_ON", "split")
        transaction.update_memory(
            original.id,
            status="archived",
            metadata={**original.metadata, "split_child_memory_ids": part_ids},
        )
        return MutationResult("split_memory", [original.id, *part_ids])

    return _apply(stores, "split_memory", [original.id], apply), [original]


OPERATIONS = {"rewrite": _rewrite, "archive": _archive, "merge": _merge, "split": _split}
LINKING_OPERATIONS = {"merge": _merge, "split": _split}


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


@pytest.mark.parametrize("operation", LINKING_OPERATIONS)
@pytest.mark.parametrize("change", ["removed", "reworded"])
def test_restore_refuses_after_any_affected_link_changes(stores, operation: str, change: str) -> None:
    """A removed or reworded edge from the event refuses the whole restore and writes nothing."""
    event_id, _originals = LINKING_OPERATIONS[operation](stores)
    for revision in stores.history.get_link_revisions(event_id):
        source_id, target_id = str(revision.source_id), str(revision.target_id)
        stores.repository.remove_link(source_id, target_id, revision.link_type)
        if change == "reworded":
            stores.repository.add_link(source_id, target_id, revision.link_type, "a later reason")
        edited = _state(stores, event_id)

        result = _restore(stores, event_id)

        assert result.status is RestoreResultStatus.CONFLICT
        assert _state(stores, event_id) == edited
        stores.repository.add_link(source_id, target_id, revision.link_type, revision.context)


def test_management_restore_of_a_merge_requires_confirmation(stores, tmp_path) -> None:
    """Compound restores are offered only once an operator confirms them."""
    event_id, (canonical, source) = _merge(stores)
    service = ManagementService(
        ApplicationContext(
            db_manager=None,
            memory_path=tmp_path,
            repository=stores.repository,
            mutation_history=stores.history,
            curation=stores.curation,
            curation_action_store=stores.actions,
        ).management_view(),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )
    eligibility = service.get_restore_eligibility(str(event_id))
    tokens = {
        "expected_record_tokens": eligibility.current_record_tokens,
        "expected_link_tokens": eligibility.current_link_tokens,
        "reason": "undo the merge",
    }

    unconfirmed = service.request_restore(event_id=str(event_id), idempotency_key="unconfirmed", **tokens)
    confirmed = service.request_restore(
        event_id=str(event_id), idempotency_key="confirmed", confirmation=True, **tokens
    )

    assert eligibility.requires_confirmation is True
    assert eligibility.risk == "high"
    assert unconfirmed.status == "rejected"
    assert confirmed.status == "applied"
    assert record_token(stores.repository.get_memory(source.id)) == record_token(source)
    assert record_token(stores.repository.get_memory(canonical.id)) == record_token(canonical)


def test_restore_of_a_split_archives_the_parts(stores) -> None:
    """Undoing a split keeps the parts as archived records instead of deleting them."""
    event_id, (original,) = _split(stores)
    part_ids = [
        str(revision.memory_id)
        for revision in stores.history.get_record_revisions(event_id)
        if not revision.before_exists
    ]

    _restore(stores, event_id)

    assert len(part_ids) == 2
    assert {stores.repository.get_memory(part_id).status for part_id in part_ids} == {"archived"}
