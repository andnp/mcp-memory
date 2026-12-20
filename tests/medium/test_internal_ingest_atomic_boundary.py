from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from mcp_memory.core.ingress_evidence import IngressActionReceipt, IngressBatchEvidence, SourceCoverage
from mcp_memory.core.task_handlers import SYSTEM1_INGEST_TASK_NAME
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.mcp.transport import internal_tool_services
from mcp_memory.storage.ingress_mutation_uow import IngressDomainTransaction, IngressMutationResult
from mcp_memory.storage.postgres_ingress_mutation_transaction import PostgresIngressMutationStore
from tests.support.postgres_queries import query_postgres

pytestmark = pytest.mark.medium


class _CountingIngressMutationTransaction:
    def __init__(self, store: PostgresIngressMutationStore) -> None:
        self.store = store
        self.callback_calls = 0

    def execute(
        self,
        *,
        batch_id: str,
        operation: str,
        entry_ids: Sequence[str],
        target_ids: Sequence[str],
        payload: object,
        apply: Callable[[IngressDomainTransaction], IngressMutationResult],
        source_coverage: Sequence[SourceCoverage] | None = None,
        mutation_evidence_id: str | None = None,
        journal_task_id: str | None = None,
    ) -> IngressActionReceipt:
        def counted_apply(domain: IngressDomainTransaction) -> IngressMutationResult:
            self.callback_calls += 1
            return apply(domain)

        return self.store.execute(
            batch_id=batch_id,
            operation=operation,
            entry_ids=entry_ids,
            target_ids=target_ids,
            payload=payload,
            apply=counted_apply,
            source_coverage=source_coverage,
            mutation_evidence_id=mutation_evidence_id,
            journal_task_id=journal_task_id,
        )


def _make_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    return create_runtime(cwd=workspace)


def _enforce_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    runtime = _make_runtime(monkeypatch, tmp_path)
    assert runtime.config is not None
    runtime.config = dataclasses.replace(runtime.config, ingress_evidence_mode="enforce")
    return runtime


def _start_running_ingest_task(runtime: Any, task_id: str) -> None:
    runtime.task_queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id=runtime.workspace_id,
        available_at=0.0,
        task_id=task_id,
    )
    task = runtime.task_queue.claim_next(now=0.0)
    assert task is not None
    assert task.id == task_id


def _save_batch_evidence(runtime: Any, batch_id: str) -> None:
    runtime.ingress_batch_evidence.save(
        IngressBatchEvidence(
            batch_id=batch_id,
            task_id="ingest-task",
            execution_epoch=0,
            batch_sequence=1,
            claimed_entry_ids=("1",),
            source_fingerprint="source-fingerprint",
            source_entries=(),
            provider_route="provider/model",
            execution_mode="agentic_mcp",
            policy_version="policy-1",
            schema_version="schema-1",
            claimed_at="2026-08-08T12:00:01+00:00",
            finalized_at=None,
            grouping_strategy=None,
            grouping_fallback_reason=None,
        )
    )


def _claim_journal_entries(runtime: Any, task_id: str, texts: list[str]) -> list[int]:
    for text in texts:
        runtime.journal.record(text, workspace_id=runtime.workspace_id)
    claimed = runtime.journal.claim_pending(task_id=task_id, limit=len(texts))
    assert len(claimed) == len(texts)
    return [entry.id for entry in claimed]


def test_internal_ingest_create_enforce_commits_domain_and_ingress_evidence_together(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Enforce create commits the memory and returns the atomic receipt metadata."""
    runtime = _enforce_runtime(monkeypatch, tmp_path)
    _start_running_ingest_task(runtime, "ingest-atomic-create")
    _save_batch_evidence(runtime, "batch-atomic-create")
    claimed_entry_ids = _claim_journal_entries(
        runtime, "ingest-atomic-create", ["Atomic create journal one", "Atomic create journal two"]
    )

    payload = internal_tool_services()["internal_ingest_create_memory"](
        runtime,
        {
            "task_id": "ingest-atomic-create",
            "batch_id": "batch-atomic-create",
            "entry_ids": claimed_entry_ids,
            "title": "Atomic create",
            "content": "The service commits domain and ingress evidence together.",
            "tags": ["atomic"],
        },
    )

    assert payload["status"] == "ok"
    assert payload["handled_entry_ids"] == claimed_entry_ids
    assert payload["ingress_action_id"]
    assert payload["ingress_payload_digest"]
    assert runtime.repository.get_memory(payload["record"]["id"]) is not None
    assert query_postgres(runtime.db_manager, "SELECT COUNT(*) FROM ingress_source_coverage")[0][0] == 2
    assert query_postgres(runtime.db_manager, "SELECT COUNT(*) FROM memory_mutation_events")[0][0] == 1
    journal_rows = query_postgres(
        runtime.db_manager,
        "SELECT status, claim_task_id FROM system1_journal WHERE id = ANY(%s) ORDER BY id",
        (claimed_entry_ids,),
    )
    assert journal_rows == [("recoverable", None), ("recoverable", None)]


def test_internal_ingest_append_enforce_uses_atomic_boundary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Enforce append uses the transaction domain surface for its mutation."""
    runtime = _enforce_runtime(monkeypatch, tmp_path)
    cast(Any, runtime).ingress_mutation_transaction = PostgresIngressMutationStore(runtime.db_manager)
    _start_running_ingest_task(runtime, "ingest-atomic-append")
    _save_batch_evidence(runtime, "batch-atomic-append")
    (claimed_entry_id,) = _claim_journal_entries(runtime, "ingest-atomic-append", ["Atomic append journal"])
    target = runtime.repository.create_memory(
        title="Atomic append target",
        content="Before",
        workspace_ids=[runtime.workspace_id or "global"],
        tags=["existing"],
    )
    assert target is not None

    payload = internal_tool_services()["internal_ingest_append_memory"](
        runtime,
        {
            "memory_id": target.id,
            "content": "After",
            "task_id": "ingest-atomic-append",
            "batch_id": "batch-atomic-append",
            "entry_ids": [claimed_entry_id],
            "tags": ["new_tag"],
        },
    )

    assert payload["status"] == "ok"
    assert payload["handled_entry_ids"] == [claimed_entry_id]
    updated = runtime.repository.get_memory(target.id)
    assert updated is not None
    assert updated.content == "Before\n\nAfter"
    assert updated.metadata["appended_via_ingest"] is True
    assert updated.tags == ["existing", "new-tag"]
    journal = query_postgres(
        runtime.db_manager,
        "SELECT status, claim_task_id FROM system1_journal WHERE id = %s",
        (claimed_entry_id,),
    )
    assert journal == [("recoverable", None)]


def test_internal_ingest_enforce_exact_replay_skips_domain_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An exact enforce replay returns the same response without reapplying."""
    runtime = _enforce_runtime(monkeypatch, tmp_path)
    boundary = _CountingIngressMutationTransaction(PostgresIngressMutationStore(runtime.db_manager))
    cast(Any, runtime).ingress_mutation_transaction = boundary
    _start_running_ingest_task(runtime, "ingest-atomic-replay")
    _save_batch_evidence(runtime, "batch-atomic-replay")
    arguments = {
        "task_id": "ingest-atomic-replay",
        "batch_id": "batch-atomic-replay",
        "entry_ids": [64],
        "title": "Replayable atomic create",
        "content": "Only one domain callback should run.",
    }

    first = internal_tool_services()["internal_ingest_create_memory"](runtime, arguments)
    replay = internal_tool_services()["internal_ingest_create_memory"](runtime, arguments)

    assert first == replay
    assert boundary.callback_calls == 1


def test_internal_ingest_enforce_divergent_replay_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A divergent enforce replay returns a collision without another memory."""
    runtime = _enforce_runtime(monkeypatch, tmp_path)
    boundary = _CountingIngressMutationTransaction(PostgresIngressMutationStore(runtime.db_manager))
    cast(Any, runtime).ingress_mutation_transaction = boundary
    _start_running_ingest_task(runtime, "ingest-atomic-collision")
    _save_batch_evidence(runtime, "batch-atomic-collision")
    base_arguments = {
        "task_id": "ingest-atomic-collision",
        "batch_id": "batch-atomic-collision",
        "entry_ids": [65],
        "title": "Collision original",
        "content": "Original payload.",
    }
    first = internal_tool_services()["internal_ingest_create_memory"](runtime, base_arguments)
    assert first["status"] == "ok"
    before_ids = runtime.repository.list_memory_ids()

    collision = internal_tool_services()["internal_ingest_create_memory"](
        runtime,
        {**base_arguments, "content": "Divergent payload."},
    )

    assert collision["status"] == "error"
    assert collision["error"] == "ingress_action_identity_collision"
    assert runtime.repository.list_memory_ids() == before_ids
    assert boundary.callback_calls == 1


def test_internal_ingest_enforce_requires_batch_id_even_with_transaction_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Enforce mode rejects a mutation without a batch identity, even with a transaction boundary."""
    runtime = _enforce_runtime(monkeypatch, tmp_path)
    boundary = _CountingIngressMutationTransaction(PostgresIngressMutationStore(runtime.db_manager))
    cast(Any, runtime).ingress_mutation_transaction = boundary
    _start_running_ingest_task(runtime, "ingest-missing-batch")
    before = runtime.repository.list_memory_ids()

    payload = internal_tool_services()["internal_ingest_create_memory"](
        runtime,
        {
            "task_id": "ingest-missing-batch",
            "entry_ids": [66],
            "title": "Missing batch",
            "content": "This must not mutate.",
        },
    )

    assert payload == {"status": "error", "error": "atomic_boundary_required"}
    assert runtime.repository.list_memory_ids() == before
    assert boundary.callback_calls == 0


def test_journal_reconciliation_replay_does_not_reapply_claim_transition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An exact journal-backed replay returns the receipt without invoking the mutation callback."""
    runtime = _make_runtime(monkeypatch, tmp_path)
    (entry_id,) = _claim_journal_entries(runtime, "task-a", ["Replay journal"])
    _save_batch_evidence(runtime, "batch-1")
    store = PostgresIngressMutationStore(runtime.db_manager)
    arguments = {
        "batch_id": "batch-1",
        "operation": "create",
        "entry_ids": [str(entry_id)],
        "target_ids": [],
        "payload": {"content": "replay journal"},
        "journal_task_id": "task-a",
        "apply": lambda transaction: IngressMutationResult(
            "create",
            [
                transaction.create_memory(
                    title="Replay journal", content="replay journal", workspace_ids=["workspace"]
                ).id
            ],
        ),
    }
    first = store.execute(**arguments)

    def unexpected_apply(transaction: IngressDomainTransaction) -> IngressMutationResult:
        raise AssertionError("replay callback must not run")

    replay = store.execute(**{**arguments, "apply": unexpected_apply})

    assert replay == first
    journal = query_postgres(
        runtime.db_manager,
        "SELECT status, claim_task_id FROM system1_journal WHERE id = %s",
        (entry_id,),
    )
    assert journal == [("recoverable", None)]
