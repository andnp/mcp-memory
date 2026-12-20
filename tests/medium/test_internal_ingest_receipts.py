from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import pytest

from mcp_memory.core.ingress_evidence import IngressBatchEvidence
from mcp_memory.core.task_handlers import SYSTEM1_INGEST_TASK_NAME
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.mcp.transport import internal_tool_services

pytestmark = pytest.mark.medium


def _make_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    return create_runtime(cwd=workspace)


def _batch_evidence(batch_id: str) -> IngressBatchEvidence:
    return IngressBatchEvidence(
        batch_id=batch_id,
        task_id="ingest-receipt-task",
        execution_epoch=0,
        batch_sequence=1,
        claimed_entry_ids=("31", "32"),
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


def _start_running_ingest_task(runtime: Any, task_id: str) -> None:
    assert runtime.task_queue is not None
    runtime.task_queue.enqueue(
        SYSTEM1_INGEST_TASK_NAME,
        workspace_id=runtime.workspace_id,
        available_at=0.0,
        task_id=task_id,
    )
    task = runtime.task_queue.claim_next(now=0.0)
    assert task is not None
    assert task.id == task_id


def test_internal_ingest_create_persists_shadow_action_receipt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Shadow mode returns stable action metadata backed by a persisted receipt."""
    runtime = _make_runtime(monkeypatch, tmp_path)
    assert runtime.config is not None
    runtime.config = dataclasses.replace(runtime.config, ingress_evidence_mode="shadow")
    _start_running_ingest_task(runtime, "ingest-receipt-task")
    assert runtime.ingress_batch_evidence is not None
    runtime.ingress_batch_evidence.save(_batch_evidence("batch-stable"))

    payload = internal_tool_services()["internal_ingest_create_memory"](
        runtime,
        {
            "task_id": "ingest-receipt-task",
            "batch_id": "batch-stable",
            "entry_ids": [31, 32],
            "title": "Receipt-backed ingest",
            "content": "The successful mutation emits stable ingress receipt metadata.",
        },
    )

    assert payload["ingress_action_id"]
    assert payload["ingress_payload_digest"]
    receipt = runtime.ingress_action_receipts.get(payload["ingress_action_id"])
    assert receipt is not None
    assert receipt.batch_id == "batch-stable"
    assert receipt.status.value == "applied_unverified"
    assert receipt.canonical_payload_digest == payload["ingress_payload_digest"]


def test_internal_ingest_create_enforce_rejects_before_domain_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Enforce mode rejects before creating a memory when no atomic boundary is configured."""
    runtime = _make_runtime(monkeypatch, tmp_path)
    assert runtime.config is not None
    runtime.config = dataclasses.replace(runtime.config, ingress_evidence_mode="enforce")
    cast(Any, runtime).ingress_mutation_transaction = None
    _start_running_ingest_task(runtime, "ingest-enforce-task")
    assert runtime.repository is not None
    before = runtime.repository.list_memory_ids()

    payload = internal_tool_services()["internal_ingest_create_memory"](
        runtime,
        {
            "task_id": "ingest-enforce-task",
            "batch_id": "batch-enforce",
            "entry_ids": [41],
            "title": "Rejected enforce mutation",
            "content": "This must not be written before atomic coordination exists.",
        },
    )

    assert payload == {"status": "error", "error": "atomic_boundary_required"}
    assert runtime.repository.list_memory_ids() == before
