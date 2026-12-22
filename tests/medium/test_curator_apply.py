from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mcp_memory.core.curation_identity import record_token
from mcp_memory.core.curation_reconciliation import CurationReconciler
from mcp_memory.core.mutation_restore import RestoreExecutor
from mcp_memory.curation_records import CurationReceiptState, CurationRunOutcome
from mcp_memory.mutation_history import Protection, ProtectionMode, RestoreRequest, RestoreResultStatus
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue
from tests.support.curator_corpus import curator_stores, decide_and_apply, new_text, seed_memories

pytestmark = pytest.mark.medium

REWRITE = [{"action": "rewrite", "memory_ref": 0, "reason": "r", **new_text("rewritten")}]
ARCHIVE = [{"action": "archive", "memory_ref": 0, "reason": "r"}]
MERGE = [{"action": "merge", "memory_ref": 0, "source_refs": [1], "reason": "r", **new_text("merged")}]
SPLIT = [{"action": "split", "memory_ref": 0, "reason": "r", "parts": [new_text("first"), new_text("second")]}]


@pytest.fixture
def stores(postgres_storage_config) -> Iterator[SimpleNamespace]:
    yield from curator_stores(postgres_storage_config)


def _keep(index: int) -> dict[str, object]:
    return {"action": "keep", "memory_ref": index, "reason": "focused"}


def _state(stores: SimpleNamespace, records):
    current = [stores.repository.get_memory(record.id) for record in records]
    links = [link for record in records for link in stores.repository.get_links(record.id)]
    return [record_token(record) for record in current], links


@pytest.mark.parametrize("decisions", [REWRITE, ARCHIVE, MERGE, SPLIT], ids=["rewrite", "archive", "merge", "split"])
def test_an_applied_action_verifies_and_restores(stores, decisions: list[dict[str, object]]) -> None:
    """Each action leaves a receipt and history that pass verification and undo cleanly."""
    records = seed_memories(stores, 2)
    before = _state(stores, records)
    keeps = [] if decisions is MERGE else [_keep(1)]

    run, _decision_set, outcomes = decide_and_apply(stores, records, [*decisions, *keeps])
    CurationReconciler(stores.curation, stores.repository).reconcile_run(run)
    receipts = stores.curation.list_receipts(run.run_id)

    assert [outcome.applied for outcome in outcomes] == [True]
    assert [(receipt.status, receipt.error_code) for receipt in receipts] == [(CurationReceiptState.VERIFIED, None)]
    assert stores.curation.get_run(run.run_id).outcome is CurationRunOutcome.APPLIED
    assert _state(stores, records) != before

    event_id = receipts[0].mutation_event_id
    tokens = {
        revision.memory_id: record_token(stores.repository.get_memory(str(revision.memory_id)))
        for revision in stores.history.get_record_revisions(event_id)
    }
    restored = RestoreExecutor(stores.actions, stores.history, curation_store=stores.curation).execute(
        RestoreRequest(
            target_event_id=event_id,
            expected_record_tokens=tokens,
            reason="undo the curator action",
            idempotency_key=f"restore-{uuid4()}",
        )
    )

    assert restored.status is RestoreResultStatus.APPLIED
    assert _state(stores, records) == before


def test_every_applied_mutation_has_one_receipt_and_one_history_event(stores) -> None:
    """A run that reports N mutations leaves N receipts and N history events."""
    records = seed_memories(stores, 5)
    decisions = [
        {**REWRITE[0]},
        {"action": "archive", "memory_ref": 1, "reason": "r"},
        {"action": "merge", "memory_ref": 2, "source_refs": [3], "reason": "r", **new_text("merged")},
        {"action": "split", "memory_ref": 4, "reason": "r", "parts": SPLIT[0]["parts"]},
    ]

    run, _decision_set, outcomes = decide_and_apply(stores, records, decisions)
    receipts = stores.curation.list_receipts(run.run_id)
    events = stores.history.list_events(limit=50)

    assert sum(outcome.applied for outcome in outcomes) == 4
    assert len(receipts) == 4
    assert {receipt.mutation_event_id for receipt in receipts} == {
        event.id for event in events if event.curation_run_id == run.run_id
    }
    assert len([event for event in events if event.curation_run_id == run.run_id]) == 4


def test_a_memory_edited_after_gathering_is_left_alone(stores) -> None:
    """A stale target writes nothing and does not stop the other decisions."""
    records = seed_memories(stores, 2)
    decisions = [*REWRITE, {"action": "archive", "memory_ref": 1, "reason": "r"}]

    _run, _decision_set, outcomes = decide_and_apply(
        stores,
        records,
        decisions,
        edit_after_gather=lambda: stores.repository.update_memory(records[0].id, title="Human edit"),
    )

    assert [outcome.applied for outcome in outcomes] == [False, True]
    assert stores.repository.get_memory(records[0].id).title == "Human edit"
    assert stores.repository.get_memory(records[1].id).status == "archived"


def test_a_merge_unions_workspaces_and_tags(stores) -> None:
    """The canonical memory keeps the provenance of every source."""
    records = seed_memories(stores, 2)

    decide_and_apply(stores, records, MERGE)

    canonical = stores.repository.get_memory(records[0].id)
    assert set(canonical.workspace_ids) == {"workspace-0", "workspace-1"}
    assert {"tag-0", "tag-1", "merged"} <= set(canonical.tags)
    assert canonical.metadata["merged_source_ids"] == [records[1].id]


@pytest.mark.parametrize("decisions", [REWRITE, ARCHIVE, MERGE, SPLIT], ids=["rewrite", "archive", "merge", "split"])
def test_a_memory_protected_after_gathering_is_left_alone(stores, decisions: list[dict[str, object]]) -> None:
    """A late protection refuses the whole change and records nothing."""
    records = seed_memories(stores, 2)
    protection = Protection(memory_id=records[0].id, mode=ProtectionMode.NO_AUTONOMOUS_MUTATION, reason="test")
    before = _state(stores, records)

    run, _decision_set, outcomes = decide_and_apply(
        stores, records, decisions, edit_after_gather=lambda: stores.history.set_protection(protection)
    )

    assert [(outcome.applied, outcome.reason) for outcome in outcomes] == [(False, "a target memory is protected")]
    assert _state(stores, records) == before
    assert stores.curation.list_receipts(run.run_id) == []


def test_the_sweep_leaves_a_running_tasks_run_to_its_handler(stores) -> None:
    """Closing a run mid-write would make the handler's next action fail."""
    records = seed_memories(stores, 1)
    queue = PostgresTaskQueue(stores.manager)
    queued = queue.enqueue("memory-curator", task_id=str(uuid4()))
    claimed = queue.claim_next()
    assert claimed is not None
    run, _decision_set, _outcomes = decide_and_apply(stores, records, REWRITE, task_id=queued.id)
    reconciler = CurationReconciler(stores.curation, stores.repository, task_queue=queue)

    assert reconciler.reconcile() == []
    [receipt] = stores.curation.list_receipts(run.run_id)
    assert receipt.status is CurationReceiptState.APPLIED_UNVERIFIED

    queue.complete(queued.id, execution_epoch=claimed.execution_epoch)
    reconciler.reconcile()
    closed = stores.curation.get_run(run.run_id)
    assert closed is not None and closed.outcome is CurationRunOutcome.APPLIED


def test_the_owner_of_a_run_names_its_applied_outcome(stores) -> None:
    """A run that skipped some decisions must not be recorded as fully applied."""
    records = seed_memories(stores, 1)
    run, _decision_set, _outcomes = decide_and_apply(stores, records, REWRITE)

    CurationReconciler(stores.curation, stores.repository).reconcile_run(
        run, applied_outcome=CurationRunOutcome.PARTIALLY_APPLIED
    )

    closed = stores.curation.get_run(run.run_id)
    assert closed is not None and closed.outcome is CurationRunOutcome.PARTIALLY_APPLIED
