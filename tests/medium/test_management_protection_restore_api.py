from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_identity import record_token
from mcp_memory.core.curation_models import ActionPreconditions, NormalizeMemoryAction
from mcp_memory.curation_action_uow import MutationResult
from mcp_memory.curation_records import CurationRun, CurationRunState
from mcp_memory.daemon_dispatch import dispatch_management_request
from mcp_memory.daemon_ports import ManagementControllerPort
from mcp_memory.management.service import ManagementService
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_action_store import PostgresCurationActionStore
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from mcp_memory.storage.postgres_mutation_history_store import PostgresMutationHistoryStore
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.support.curation_executor import CurationExecutor

pytestmark = pytest.mark.medium


@pytest.fixture
def stores(postgres_storage_config) -> Iterator[SimpleNamespace]:
    ensure_postgres_schema(postgres_storage_config)
    manager = PostgresConnectionManager(postgres_storage_config)
    yield SimpleNamespace(
        repository=PostgresRelationalMemoryRepository(manager),
        history=PostgresMutationHistoryStore(manager),
        curation=PostgresCurationStore(manager),
        action_store=PostgresCurationActionStore(manager),
    )
    manager.close()


def _service(stores: SimpleNamespace, memory_path: Path) -> ManagementService:
    return ManagementService(
        ApplicationContext(
            db_manager=None,
            memory_path=memory_path,
            repository=stores.repository,
            mutation_history=stores.history,
            curation=stores.curation,
            curation_action_store=stores.action_store,
        ).management_view(),
        cast(ManagementControllerPort, SimpleNamespace(has_runtime=True, client_count=1)),
    )


def _seed_normalization(stores: SimpleNamespace):
    repository = stores.repository
    memory_id = uuid4()
    repository.create_memory(
        "Original title",
        "Stable content",
        ["workspace"],
        memory_id=str(memory_id),
        summary="Original summary",
        memory_type="observation",
    )
    before = repository.get_memory(str(memory_id))
    assert before is not None
    run = CurationRun(
        run_id=uuid4(),
        frontier_key="management-restore",
        context_fingerprint="management-context",
        state=CurationRunState.EXECUTING,
    )
    stores.curation.create_run(run)
    action = NormalizeMemoryAction(
        action_id=uuid4(),
        target_id=memory_id,
        confidence=1,
        rationale="specific title normalization",
        title="Normalized title",
        preconditions=ActionPreconditions(record_tokens={memory_id: record_token(before)}),
    )
    receipt = CurationExecutor(stores.action_store).execute_normalize(
        action,
        run_id=run.run_id,
        memory_type=before.type,
    )
    changed = repository.get_memory(str(memory_id))
    assert changed is not None and receipt.mutation_event_id is not None
    return repository, stores.history, stores.curation, memory_id, receipt.mutation_event_id, changed


def test_management_protection_api_crud_uses_typed_store_outcomes(stores, tmp_path) -> None:
    memory_id = uuid4()
    stores.repository.create_memory("Title", "Content", ["workspace"], memory_id=str(memory_id))
    service = _service(stores, tmp_path)

    applied = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        "/api/admin/protections",
        {
            "memory_id": str(memory_id),
            "mode": "manual_review_required",
            "reason": "operator review",
            "actor_id": "operator",
        },
    )
    listed = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        f"/api/memories/{memory_id}/protections",
        {},
    )
    removed = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        "/api/admin/protections/delete",
        {"memory_id": str(memory_id), "mode": "manual_review_required"},
    )

    assert applied["status"] == "applied"
    assert listed["protections"][0]["mode"] == "manual_review_required"
    assert removed == {
        "status": "removed",
        "memory_id": str(memory_id),
        "mode": "manual_review_required",
        "protection": None,
    }


def test_management_restore_api_eligibility_and_request_are_idempotent(stores, tmp_path) -> None:
    repository, history, curation, memory_id, event_id, changed = _seed_normalization(stores)
    service = _service(stores, tmp_path)

    eligibility = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        f"/api/mutation-history/{event_id}/restore-eligibility",
        {},
    )
    request_payload: dict[str, object] = {
        "expected_record_tokens": {str(memory_id): record_token(changed)},
        "reason": "restore the accepted normalization",
        "idempotency_key": "management-restore-1",
    }
    restored = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        f"/api/mutation-history/{event_id}/restore",
        request_payload,
    )
    replay = dispatch_management_request(
        SimpleNamespace(service=service),
        SimpleNamespace(),
        f"/api/mutation-history/{event_id}/restore",
        request_payload,
    )

    assert eligibility["eligible"] is True
    assert eligibility["current_record_tokens"][str(memory_id)] == record_token(changed)
    assert restored["status"] == "applied"
    assert replay["status"] == "already_applied"
    assert repository.get_memory(str(memory_id)).title == "Original title"  # type: ignore[union-attr]


def test_management_restore_api_returns_current_token_conflict_and_requires_confirmation(stores, tmp_path) -> None:
    repository, history, curation, memory_id, event_id, changed = _seed_normalization(stores)
    repository.update_memory(str(memory_id), title="Later human edit")
    service = _service(stores, tmp_path)

    eligibility = service.get_restore_eligibility(str(event_id))
    conflict = service.request_restore(
        event_id=str(event_id),
        expected_record_tokens={str(memory_id): record_token(repository.get_memory(str(memory_id)))},  # type: ignore[arg-type]
        reason="do not overwrite later edit",
        idempotency_key="management-restore-conflict",
    )
    assert eligibility.conflict_code == "stale_state"
    assert conflict.status == "conflict"
    assert conflict.conflict_details["code"] == "stale_state"

    # A separate fresh mutation demonstrates that manual-review protection gates
    # the request, while explicit confirmation satisfies that policy gate.
    repository.update_memory(str(memory_id), title=changed.title)
    fresh = _service(stores, tmp_path)
    fresh.set_protection(memory_id=str(memory_id), mode="manual_review_required", reason="review first")
    eligibility = fresh.get_restore_eligibility(str(event_id))
    assert eligibility.requires_confirmation is True
    assert eligibility.conflict_code == "confirmation_required"
    current_token = record_token(repository.get_memory(str(memory_id)))  # type: ignore[arg-type]
    blocked = fresh.request_restore(
        event_id=str(event_id),
        expected_record_tokens={str(memory_id): current_token},
        reason="review before restoring",
        idempotency_key="management-restore-confirmation-required",
    )
    confirmed = fresh.request_restore(
        event_id=str(event_id),
        expected_record_tokens={str(memory_id): current_token},
        reason="operator confirmed restore",
        idempotency_key="management-restore-confirmed",
        confirmation=True,
    )
    assert blocked.status == "rejected"
    assert blocked.conflict_details["code"] == "confirmation_required"
    assert confirmed.status == "applied"


def test_management_restore_removes_a_link_that_is_still_present(stores, tmp_path) -> None:
    """A link-creating event is eligible while its edge is unchanged and restore removes the edge."""
    source_id, target_id = str(uuid4()), str(uuid4())
    for memory_id in (source_id, target_id):
        stores.repository.create_memory("Title", "Content", ["workspace"], memory_id=memory_id)
    run = CurationRun(
        run_id=uuid4(),
        frontier_key="management-restore-link",
        context_fingerprint="management-link-context",
        state=CurationRunState.EXECUTING,
    )
    stores.curation.create_run(run)

    def apply(transaction):
        transaction.add_link(source_id, target_id, "SUPPORTS", "why")
        return MutationResult("create_link", [source_id, target_id])

    receipt = stores.action_store.execute_action(
        run_id=run.run_id,
        action_id=uuid4(),
        target_ids=[source_id, target_id],
        expected_tokens={},
        apply=apply,
        operation="create_link",
    )
    service = _service(stores, tmp_path)

    eligibility = service.get_restore_eligibility(str(receipt.mutation_event_id))
    restored = service.request_restore(
        event_id=str(receipt.mutation_event_id),
        expected_record_tokens=eligibility.current_record_tokens,
        expected_link_tokens=eligibility.current_link_tokens,
        reason="remove the edge",
        idempotency_key="management-restore-link",
    )

    assert eligibility.eligible is True
    assert restored.status == "applied"
    assert stores.repository.get_links(source_id) == []
