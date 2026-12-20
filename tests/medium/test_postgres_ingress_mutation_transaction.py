"""Real-Postgres coverage for the ingress mutation transaction primitive."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import uuid4

import pytest

from mcp_memory.core.ports.ingress import IngressActionReceiptIdentityConflictError
from mcp_memory.storage.ingress_mutation_uow import IngressMutationResult
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_ingress_mutation_transaction import (
    IngressMutationInjectedFailure,
    PostgresIngressMutationStore,
)

pytestmark = pytest.mark.medium


def _run(manager: PostgresConnectionManager, sql: str, params: tuple[object, ...] = ()) -> None:
    with manager.open_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
        connection.commit()


def _rows(manager: PostgresConnectionManager, sql: str, params: tuple[object, ...] = ()) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    with manager.open_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = list(cursor.fetchall())
    return rows


def _store(
    manager: PostgresConnectionManager,
    *,
    embedding_model: str = "default",
    fault_stage: str | None = None,
    fault_injector: Callable[[str], None] | None = None,
) -> PostgresIngressMutationStore:
    return PostgresIngressMutationStore(
        manager,
        embedding_model=embedding_model,
        fault_stage=fault_stage,
        fault_injector=fault_injector,
    )


def _seed_batch(manager: PostgresConnectionManager) -> None:
    _run(
        manager,
        """
        INSERT INTO ingress_batch_evidence (
            batch_id, task_id, execution_epoch, batch_sequence, source_fingerprint,
            provider_route, execution_mode, policy_version, schema_version, claimed_at
        ) VALUES (%s, 'task-a', 1, 1, 'fingerprint', 'route', 'direct', 'policy', '1', '2026-01-01T00:00:00+00:00')
        """,
        ("batch-1",),
    )


def _count(manager: PostgresConnectionManager, table: str) -> int:
    return int(_rows(manager, f"SELECT COUNT(*) FROM {table}")[0][0])


def _seed_memory(manager: PostgresConnectionManager, memory_id: str) -> None:
    _run(
        manager,
        """
        INSERT INTO memories (
            id, title, content, summary, type, status, created_at, updated_at,
            metadata
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (memory_id, "Existing", "Before", "Existing", "observation", "active", "created", "updated", "{}"),
    )
    _run(
        manager,
        "INSERT INTO memory_workspaces (memory_id, workspace_id) VALUES (%s, %s)",
        (memory_id, "workspace"),
    )


def _seed_claimed_journal_entry(manager: PostgresConnectionManager, entry_id: int, task_id: str) -> None:
    _run(
        manager,
        """
        INSERT INTO system1_journal (id, content, timestamp, status, claim_task_id, claimed_at)
        VALUES (%s, %s, %s, 'claimed', %s, %s)
        """,
        (entry_id, f"journal-{entry_id}", float(entry_id), task_id, float(entry_id)),
    )


def test_create_commits_domain_evidence_and_repair_together(postgres_manager: PostgresConnectionManager) -> None:
    """A create commits the memory and all ingress artifacts together."""
    _seed_batch(postgres_manager)
    store = _store(postgres_manager, embedding_model="test-model")
    memory_id = str(uuid4())

    receipt = store.execute(
        batch_id="batch-1",
        operation="create",
        entry_ids=["entry-2", "entry-1"],
        target_ids=[],
        payload={"content": "Important context"},
        apply=lambda transaction: IngressMutationResult(
            "create",
            [transaction.create_memory(
                memory_id=memory_id,
                title="A durable note",
                content="Important context",
                workspace_ids=["workspace"],
            ).id],
        ),
    )

    assert receipt.status.value == "applied_unverified"
    assert receipt.mutation_evidence_id is not None
    assert _count(postgres_manager, "memories") == 1
    assert _count(postgres_manager, "ingress_action_receipts") == 1
    assert _count(postgres_manager, "ingress_source_coverage") == 2
    assert _count(postgres_manager, "memory_mutation_events") == 1
    assert _count(postgres_manager, "memory_record_revisions") == 1
    assert _count(postgres_manager, "embedding_repair_queue") == 1


def test_exact_replay_returns_receipt_without_running_callback(postgres_manager: PostgresConnectionManager) -> None:
    """A replay returns the original receipt and skips domain work."""
    _seed_batch(postgres_manager)
    store = _store(postgres_manager)
    calls = 0

    def apply(transaction: Any) -> IngressMutationResult:
        nonlocal calls
        calls += 1
        record = transaction.create_memory(
            memory_id=str(uuid4()), title="Replayable", content="Only once", workspace_ids=["workspace"]
        )
        return IngressMutationResult("create", [record.id])

    arguments = {
        "batch_id": "batch-1",
        "operation": "create",
        "entry_ids": ["entry-1"],
        "target_ids": [],
        "payload": {"content": "Only once"},
        "apply": apply,
    }
    first = store.execute(**arguments)
    replay = store.execute(**arguments)

    assert replay == first
    assert calls == 1
    assert _count(postgres_manager, "memories") == 1
    assert _count(postgres_manager, "ingress_action_receipts") == 1


def test_payload_collision_is_rejected_before_replay_callback(postgres_manager: PostgresConnectionManager) -> None:
    """A changed payload for one action identity fails before callback entry."""
    _seed_batch(postgres_manager)
    store = _store(postgres_manager)
    applied = store.execute(
        batch_id="batch-1",
        operation="create",
        entry_ids=["entry-1"],
        target_ids=[],
        payload={"content": "original"},
        apply=lambda transaction: IngressMutationResult(
            "create",
            [transaction.create_memory(title="Original", content="original", workspace_ids=["workspace"]).id],
        ),
    )
    called = False

    def unexpected_apply(transaction: Any) -> IngressMutationResult:
        nonlocal called
        called = True
        raise AssertionError("collision callback must not run")

    with pytest.raises(IngressActionReceiptIdentityConflictError):
        store.execute(
            batch_id="batch-1",
            operation="create",
            entry_ids=["entry-1"],
            target_ids=[],
            payload={"content": "changed"},
            apply=unexpected_apply,
        )

    assert not called
    assert store.execute(
        batch_id="batch-1",
        operation="create",
        entry_ids=["entry-1"],
        target_ids=[],
        payload={"content": "original"},
        apply=unexpected_apply,
    ) == applied


@pytest.mark.parametrize("fault_stage", ["after_domain_mutation", "before_receipt_coverage_commit"])
def test_fault_stages_roll_back_domain_and_ingress_artifacts(
    fault_stage: str,
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Failures after mutation leave no committed domain or evidence rows."""
    _seed_batch(postgres_manager)
    memory_id = str(uuid4())
    store = _store(postgres_manager, fault_stage=fault_stage)

    with pytest.raises(IngressMutationInjectedFailure):
        store.execute(
            batch_id="batch-1",
            operation="create",
            entry_ids=["entry-1"],
            target_ids=[],
            payload={"content": "rolled back"},
            apply=lambda transaction: IngressMutationResult(
                "create",
                [transaction.create_memory(
                    memory_id=memory_id,
                    title="Rolled back",
                    content="rolled back",
                    workspace_ids=["workspace"],
                ).id],
            ),
        )

    assert _count(postgres_manager, "memories") == 0
    for table in (
        "ingress_action_receipts",
        "ingress_source_coverage",
        "memory_mutation_events",
        "memory_record_revisions",
        "embedding_repair_queue",
    ):
        assert _count(postgres_manager, table) == 0


def test_append_updates_memory_and_assigns_appended_coverage_atomically(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """An append updates one target and writes its terminal coverage."""
    _seed_batch(postgres_manager)
    memory_id = str(uuid4())
    _seed_memory(postgres_manager, memory_id)
    store = _store(postgres_manager)

    receipt = store.execute(
        batch_id="batch-1",
        operation="append",
        entry_ids=["entry-1"],
        target_ids=[memory_id],
        payload={"content": "After"},
        apply=lambda transaction: IngressMutationResult(
            "append", [transaction.append_memory(memory_id, "After").id]
        ),
    )

    rows = _rows(postgres_manager, "SELECT content FROM memories WHERE id = %s", (memory_id,))
    assert rows == [("Before\n\nAfter",)]
    coverage = _rows(
        postgres_manager,
        "SELECT outcome, action_id FROM ingress_source_coverage WHERE entry_id = %s",
        ("entry-1",),
    )
    assert coverage == [("appended", receipt.action_id)]
    assert _count(postgres_manager, "memory_record_revisions") == 1


def test_journal_reconciliation_moves_only_owned_claims(postgres_manager: PostgresConnectionManager) -> None:
    """The transaction updates only journal claims owned by its task."""
    _seed_batch(postgres_manager)
    _seed_claimed_journal_entry(postgres_manager, 101, "task-a")
    _seed_claimed_journal_entry(postgres_manager, 102, "task-b")

    _store(postgres_manager).execute(
        batch_id="batch-1",
        operation="create",
        entry_ids=["101", "102"],
        target_ids=[],
        payload={"content": "journal-backed"},
        journal_task_id="task-a",
        apply=lambda transaction: IngressMutationResult(
            "create",
            [
                transaction.create_memory(
                    title="Journal-backed", content="journal-backed", workspace_ids=["workspace"]
                ).id
            ],
        ),
    )

    rows = _rows(postgres_manager, "SELECT id, status, claim_task_id FROM system1_journal ORDER BY id")
    assert rows == [
        (101, "recoverable", None),
        (102, "claimed", "task-b"),
    ]


@pytest.mark.parametrize("entry_ids", [[], ["0"], ["-1"], ["not-an-id"]])
def test_journal_reconciliation_rejects_invalid_entry_ids(
    entry_ids: list[str],
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Invalid journal IDs fail before the domain callback runs."""
    _seed_batch(postgres_manager)
    called = False

    def apply(transaction: Any) -> IngressMutationResult:
        nonlocal called
        called = True
        raise AssertionError("invalid journal IDs must fail before domain mutation")

    with pytest.raises(ValueError, match="positive integer IDs"):
        _store(postgres_manager).execute(
            batch_id="batch-1",
            operation="create",
            entry_ids=entry_ids,
            target_ids=[],
            payload={"content": "invalid journal ID"},
            journal_task_id="task-a",
            apply=apply,
        )
    assert not called
    assert _count(postgres_manager, "memories") == 0


def test_journal_reconciliation_rolls_back_with_the_mutation(postgres_manager: PostgresConnectionManager) -> None:
    """A fault after reconciliation rolls back journal writes."""
    _seed_batch(postgres_manager)
    _seed_claimed_journal_entry(postgres_manager, 103, "task-a")
    store = _store(postgres_manager, fault_stage="journal_reconcile")

    with pytest.raises(IngressMutationInjectedFailure):
        store.execute(
            batch_id="batch-1",
            operation="create",
            entry_ids=["103"],
            target_ids=[],
            payload={"content": "rolled back journal"},
            journal_task_id="task-a",
            apply=lambda transaction: IngressMutationResult(
                "create",
                [
                    transaction.create_memory(
                        title="Rolled back", content="rolled back journal", workspace_ids=["workspace"]
                    ).id
                ],
            ),
        )

    rows = _rows(postgres_manager, "SELECT status, claim_task_id FROM system1_journal WHERE id = %s", (103,))
    assert rows == [("claimed", "task-a")]
    assert _count(postgres_manager, "memories") == 0
    assert _count(postgres_manager, "ingress_action_receipts") == 0
