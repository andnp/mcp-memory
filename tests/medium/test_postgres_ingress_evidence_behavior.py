from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from mcp_memory.core.ingress_evidence import (
    IngressActionReceipt,
    IngressBatchEvidence,
    IngressReceiptStatus,
    IngressSourceSnapshot,
)
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_ingress_evidence_store import (
    PostgresIngressActionReceiptRepository,
    PostgresIngressBatchEvidenceRepository,
)
from tests.support.postgres_queries import query_postgres

pytestmark = pytest.mark.medium


def _batch(batch_id: str, sequence: int) -> IngressBatchEvidence:
    return IngressBatchEvidence(
        batch_id=batch_id,
        task_id="task-1",
        execution_epoch=4,
        batch_sequence=sequence,
        claimed_entry_ids=("entry-2", "entry-1"),
        source_fingerprint="source-fingerprint",
        source_entries=(
            IngressSourceSnapshot(
                entry_id="entry-1",
                workspace_ids=("workspace-b", "workspace-a"),
                timestamp="2026-08-08T12:00:00+00:00",
                content_digest="digest-1",
                snapshot={"z": 1, "a": "value"},
            ),
        ),
        provider_route="provider/model",
        execution_mode="agentic_mcp",
        policy_version="policy-1",
        schema_version="schema-1",
        claimed_at="2026-08-08T12:00:01+00:00",
        finalized_at=None,
        grouping_strategy=None,
        grouping_fallback_reason="fallback was not needed",
    )


def _receipt(action_id: str, batch_id: str = "batch-1") -> IngressActionReceipt:
    return IngressActionReceipt(
        action_id=action_id,
        batch_id=batch_id,
        operation="append",
        entry_ids=("entry-1",),
        target_ids=("memory-1",),
        canonical_payload_digest="payload-digest",
        status=IngressReceiptStatus.APPLIED_UNVERIFIED,
        mutation_evidence_id="mutation-1",
        created_at="2026-08-08T12:00:02+00:00",
        terminalized_at=None,
        error_code=None,
        before_revision_tokens={"memory-1": "before"},
        after_revision_tokens={"memory-1": "after"},
    )


def test_postgres_batch_evidence_lists_by_execution_sequence(postgres_storage_config) -> None:
    """Execution listing returns batches in committed sequence order and only for that execution."""
    ensure_postgres_schema(postgres_storage_config)

    with PostgresConnectionManager(postgres_storage_config) as manager:
        store = PostgresIngressBatchEvidenceRepository(manager)
        store.save(_batch("batch-2", sequence=2))
        store.save(_batch("batch-1", sequence=1))

        assert [item.batch_id for item in store.list_for_execution("task-1", 4)] == ["batch-1", "batch-2"]
        assert store.list_for_execution("missing", 4) == []


def test_postgres_receipt_concurrent_reservations_converge_on_one_row(postgres_storage_config) -> None:
    """Concurrent duplicate reservations converge on one committed receipt.

    Independent pooled connections race on the same action identity; both
    callers must receive the single committed receipt.
    """
    ensure_postgres_schema(postgres_storage_config)

    with PostgresConnectionManager(postgres_storage_config) as manager:
        PostgresIngressBatchEvidenceRepository(manager).save(_batch("batch-1", sequence=1))
        store = PostgresIngressActionReceiptRepository(manager)
        receipt = _receipt("action-race")
        barrier = Barrier(2)

        def reserve_after_barrier() -> IngressActionReceipt:
            barrier.wait()
            return store.reserve(receipt)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: reserve_after_barrier(), range(2)))

        assert results == [receipt, receipt]
        rows = query_postgres(
            manager,
            "SELECT COUNT(*) FROM ingress_action_receipts WHERE action_id = %s",
            ("action-race",),
        )
        assert rows[0][0] == 1
