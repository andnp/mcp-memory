from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.curation_records import CurationActionReceipt, CurationReceiptState, CurationRun
from mcp_memory.daemon_dispatch import dispatch_management_request
from mcp_memory.daemon_ports import ManagementControllerPort
from mcp_memory.management.service import ManagementService
from mcp_memory.mutation_history import (
    MutationActorKind,
    MutationEvent,
    MutationEventStatus,
    RecordRevision,
    RevisionRole,
)
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from mcp_memory.storage.postgres_mutation_history_store import PostgresMutationHistoryStore
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


@pytest.fixture
def runtime(postgres_storage_config) -> Iterator[SimpleNamespace]:
    ensure_postgres_schema(postgres_storage_config)
    manager = PostgresConnectionManager(postgres_storage_config)
    yield SimpleNamespace(
        repository=PostgresRelationalMemoryRepository(manager),
        mutation_history=PostgresMutationHistoryStore(manager),
        curation=PostgresCurationStore(manager),
    )
    manager.close()


def _service(runtime, tmp_path) -> ManagementService:
    return ManagementService(
        ApplicationContext(
            db_manager=None,
            memory_path=tmp_path,
            repository=runtime.repository,
            mutation_history=runtime.mutation_history,
            curation=runtime.curation,
        ).management_view(),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )


def _seed_event(runtime, *, created_at: datetime, with_receipt: bool = False) -> MutationEvent:
    event_id = uuid4()
    run_id = uuid4() if with_receipt else None
    action_id = uuid4() if with_receipt else None
    memory_id = uuid4()
    if run_id is not None:
        runtime.curation.create_run(
            CurationRun(
                run_id=run_id,
                frontier_key="frontier",
                context_fingerprint="fingerprint",
            )
        )
    runtime.repository.create_memory("Before title", "content", ["workspace"], memory_id=str(memory_id))
    event = runtime.mutation_history.append_event(
        MutationEvent(
            id=event_id,
            operation="rewrite_memory",
            actor_kind=MutationActorKind.MAINTENANCE,
            family="curator",
            curation_run_id=run_id,
            action_id=action_id,
            rationale="provider prose must not become audit history",
            status=MutationEventStatus.APPLIED,
            created_at=created_at,
        )
    )
    runtime.mutation_history.append_record_revisions(
        [
            RecordRevision(
                event_id=event.id,
                memory_id=memory_id,
                role=RevisionRole.TARGET,
                before_exists=True,
                before_snapshot={"title": "before", "content": "x" * 20_000},
                after_exists=True,
                after_snapshot={"title": "after"},
                before_token="before-token",
                after_token="after-token",
            )
        ]
    )
    if run_id is not None and action_id is not None:
        runtime.curation.put_receipt(
            CurationActionReceipt(
                run_id=run_id,
                action_id=action_id,
                operation=event.operation,
                affected_ids=[memory_id],
                status=CurationReceiptState.APPLIED_UNVERIFIED,
                before_token="before-token",
                after_token="after-token",
                intent_hash="intent-hash",
                mutation_event_id=event.id,
            )
        )
    return event


def test_management_history_is_paginated_filtered_and_receipt_linked(runtime, tmp_path) -> None:
    now = datetime.now(UTC)
    newest = _seed_event(runtime, created_at=now, with_receipt=True)
    _seed_event(runtime, created_at=now - timedelta(seconds=1))
    _seed_event(runtime, created_at=now - timedelta(seconds=2))
    service = _service(runtime, tmp_path)

    page = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        "/api/mutation-history",
        {"limit": 1, "family": "curator"},
    )

    assert page["has_more"] is True
    assert page["next_offset"] == 1
    assert page["events"][0]["id"] == str(newest.id)
    assert page["events"][0]["receipt"]["mutation_event_id"] == str(newest.id)


def test_management_history_detail_and_diff_use_bounded_authoritative_revisions(runtime, tmp_path) -> None:
    event = _seed_event(runtime, created_at=datetime.now(UTC), with_receipt=True)
    service = _service(runtime, tmp_path)

    detail = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        f"/api/mutation-history/{event.id}",
        {},
    )
    diff = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        f"/api/mutation-history/{event.id}/diff",
        {},
    )

    assert "rationale" not in detail["event"]
    assert detail["receipt"]["action_id"]
    assert detail["records"][0]["before_snapshot"]["truncated"] is True
    assert diff["records"][0]["before"]["sha256"]
    assert diff["records"][0]["after"]["title"] == "after"
