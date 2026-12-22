from __future__ import annotations

from collections.abc import Iterator
from uuid import UUID, uuid4

import pytest

from mcp_memory.core.curation_identity import link_token, record_token
from mcp_memory.core.curation_models import (
    AbsentLinkAssertion,
    ActionPreconditions,
    CreateLinkAction,
    EvidenceRef,
    LinkAssertion,
    NormalizeMemoryAction,
)
from mcp_memory.core.mutation_restore import RestoreExecutor
from mcp_memory.curation_records import CurationRun, CurationRunState
from mcp_memory.mutation_history import (
    MutationActorKind,
    RestoreRequest,
    RestoreResultStatus,
    RestoreScope,
)
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_action_store import PostgresCurationActionStore
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from mcp_memory.storage.postgres_mutation_history_store import PostgresMutationHistoryStore
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.support.curation_executor import CurationExecutor

pytestmark = pytest.mark.medium


@pytest.fixture
def manager(postgres_storage_config) -> Iterator[PostgresConnectionManager]:
    ensure_postgres_schema(postgres_storage_config)
    connection_manager = PostgresConnectionManager(postgres_storage_config)
    yield connection_manager
    connection_manager.close()


def _seed(manager: PostgresConnectionManager):
    repository = PostgresRelationalMemoryRepository(manager)
    memory_id = uuid4()
    repository.create_memory(
        "Original title",
        "Content that must survive restore.",
        ["workspace"],
        memory_id=str(memory_id),
        summary="Original summary",
        tags=["old"],
        memory_type="observation",
    )
    run = CurationRun(
        run_id=uuid4(),
        frontier_key="restore-test",
        context_fingerprint="restore-context",
        state=CurationRunState.EXECUTING,
    )
    PostgresCurationStore(manager).create_run(run)
    return repository, run, memory_id


def _normalize(memory_id: UUID, token: str) -> NormalizeMemoryAction:
    return NormalizeMemoryAction(
        action_id=uuid4(),
        target_id=memory_id,
        confidence=1,
        rationale="specific normalization",
        title="Changed title",
        preconditions=ActionPreconditions(record_tokens={memory_id: token}),
    )


class TestNormalizeRestore:
    def test_restore_preserves_telemetry_creates_event_and_replays(self, manager: PostgresConnectionManager) -> None:
        """Restoring a normalization keeps access telemetry and replays as already applied."""
        repository, run, memory_id = _seed(manager)
        before = repository.get_memory(str(memory_id))
        assert before is not None
        action = _normalize(memory_id, record_token(before))
        original = CurationExecutor(PostgresCurationActionStore(manager)).execute_normalize(
            action,
            run_id=run.run_id,
            memory_type=before.type,
        )
        changed = repository.get_memory(str(memory_id))
        assert changed is not None
        with manager.open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "UPDATE memories SET read_count = 7, access_score = 2.5, last_accessed_at = %s, "
                    "last_surfaced_at = %s WHERE id = %s",
                    ("access-time", "surface-time", str(memory_id)),
                )
            connection.commit()

        request = RestoreRequest(
            target_event_id=original.mutation_event_id,  # type: ignore[arg-type]
            expected_record_tokens={memory_id: record_token(changed)},
            reason="restore the accepted normalization",
            idempotency_key="restore-normalize-1",
        )
        history = PostgresMutationHistoryStore(manager)
        curation = PostgresCurationStore(manager)
        restored = RestoreExecutor(
            PostgresCurationActionStore(manager),
            history,
            curation_store=curation,
        ).execute(request)

        assert restored.status is RestoreResultStatus.APPLIED
        assert restored.event_id is not None
        restored_record = repository.get_memory(str(memory_id))
        assert restored_record is not None
        assert restored_record.title == before.title
        assert restored_record.read_count == 7
        assert restored_record.access_score == 2.5
        assert restored_record.last_accessed_at == "access-time"
        assert restored_record.last_surfaced_at == "surface-time"
        restore_event = history.get_event(restored.event_id)
        assert restore_event is not None
        assert restore_event.actor_kind is MutationActorKind.RESTORE
        assert restore_event.restores_event_id == original.mutation_event_id

        replay = RestoreExecutor(PostgresCurationActionStore(manager), history, curation_store=curation).execute(
            request
        )
        assert replay.status is RestoreResultStatus.ALREADY_APPLIED
        assert replay.event_id == restored.event_id
        assert len(history.list_events()) == 2

    def test_restore_preserves_lineage_and_mutation_metadata(self, manager: PostgresConnectionManager) -> None:
        """Restoring a normalization returns durable lineage and mutation metadata unchanged."""
        repository, run, memory_id = _seed(manager)
        durable_metadata: dict[str, object] = {
            "lineage": {"parent_id": "parent", "split_index": 1},
            "mutation_metadata": {"source": "import", "revision": 3},
        }
        repository.update_memory(str(memory_id), metadata=durable_metadata)
        before = repository.get_memory(str(memory_id))
        assert before is not None
        original = CurationExecutor(PostgresCurationActionStore(manager)).execute_normalize(
            _normalize(memory_id, record_token(before)),
            run_id=run.run_id,
            memory_type=before.type,
        )
        changed = repository.get_memory(str(memory_id))
        assert changed is not None
        result = RestoreExecutor(
            PostgresCurationActionStore(manager),
            PostgresMutationHistoryStore(manager),
            curation_store=PostgresCurationStore(manager),
        ).execute(
            RestoreRequest(
                target_event_id=original.mutation_event_id,  # type: ignore[arg-type]
                expected_record_tokens={memory_id: record_token(changed)},
                reason="restore durable metadata",
                idempotency_key="restore-normalize-metadata-1",
            )
        )

        assert result.status is RestoreResultStatus.APPLIED
        restored = repository.get_memory(str(memory_id))
        assert restored is not None
        assert restored.metadata == durable_metadata

    def test_restore_of_later_edited_normalization_is_a_typed_conflict(
        self,
        manager: PostgresConnectionManager,
    ) -> None:
        """A restore whose expected token is stale returns a typed conflict and leaves the later edit intact."""
        repository, run, memory_id = _seed(manager)
        before = repository.get_memory(str(memory_id))
        assert before is not None
        original = CurationExecutor(PostgresCurationActionStore(manager)).execute_normalize(
            _normalize(memory_id, record_token(before)),
            run_id=run.run_id,
            memory_type=before.type,
        )
        changed = repository.get_memory(str(memory_id))
        assert changed is not None
        repository.update_memory(str(memory_id), title="Later human edit")
        request = RestoreRequest(
            target_event_id=original.mutation_event_id,  # type: ignore[arg-type]
            expected_record_tokens={memory_id: record_token(changed)},
            reason="must not overwrite a later edit",
            idempotency_key="restore-conflict-1",
        )

        result = RestoreExecutor(
            PostgresCurationActionStore(manager),
            PostgresMutationHistoryStore(manager),
            curation_store=PostgresCurationStore(manager),
        ).execute(request)

        assert result.status is RestoreResultStatus.CONFLICT
        assert result.conflict_details["code"] == "stale_state"

    def test_restore_refuses_tokens_read_after_a_later_edit(self, manager: PostgresConnectionManager) -> None:
        """Fresh tokens for an edited record do not let restore overwrite the edit."""
        repository, run, memory_id = _seed(manager)
        before = repository.get_memory(str(memory_id))
        assert before is not None
        original = CurationExecutor(PostgresCurationActionStore(manager)).execute_normalize(
            _normalize(memory_id, record_token(before)),
            run_id=run.run_id,
            memory_type=before.type,
        )
        edited = repository.update_memory(str(memory_id), title="Later human edit")
        assert edited is not None

        result = RestoreExecutor(
            PostgresCurationActionStore(manager),
            PostgresMutationHistoryStore(manager),
            curation_store=PostgresCurationStore(manager),
        ).execute(
            RestoreRequest(
                target_event_id=original.mutation_event_id,  # type: ignore[arg-type]
                expected_record_tokens={memory_id: record_token(edited)},
                reason="must not overwrite a later edit",
                idempotency_key="restore-fresh-token-1",
            )
        )

        assert result.status is RestoreResultStatus.CONFLICT
        current = repository.get_memory(str(memory_id))
        assert current is not None
        assert current.title == "Later human edit"
        assert repository.get_memory(str(memory_id)).title == "Later human edit"  # type: ignore[union-attr]


class TestCreateLinkRestore:
    def test_restore_removes_only_the_exact_edge(self, manager: PostgresConnectionManager) -> None:
        """Restoring a created link removes exactly that edge and records a restore event."""
        repository, run, source_id = _seed(manager)
        target_id = uuid4()
        repository.create_memory(
            "Target",
            "Target content",
            ["workspace"],
            memory_id=str(target_id),
            memory_type="fact",
        )
        source = repository.get_memory(str(source_id))
        target = repository.get_memory(str(target_id))
        assert source is not None and target is not None
        edge = LinkAssertion(
            source_id=source_id,
            target_id=target_id,
            link_type="SUPPORTS",
            context="exact restore edge",
        )
        absent = AbsentLinkAssertion(source_id=source_id, target_id=target_id, link_type=edge.link_type)
        action = CreateLinkAction(
            action_id=uuid4(),
            source_id=source_id,
            target_id=target_id,
            confidence=1,
            rationale="exact relationship evidence",
            evidence=[EvidenceRef(link=edge)],
            preconditions=ActionPreconditions(
                record_tokens={source_id: record_token(source), target_id: record_token(target)},
                absent_links=[absent],
            ),
            link_type=edge.link_type,
            context=edge.context,
        )
        original = CurationExecutor(PostgresCurationActionStore(manager)).execute_create_link(
            action,
            run_id=run.run_id,
            source_type=source.type,
            target_type=target.type,
        )
        request = RestoreRequest(
            target_event_id=original.mutation_event_id,  # type: ignore[arg-type]
            scope=RestoreScope.LINKS,
            expected_record_tokens={source_id: record_token(source), target_id: record_token(target)},
            expected_link_tokens={
                f"{source_id}:{target_id}:SUPPORTS": link_token(
                    source_id,
                    target_id,
                    "SUPPORTS",
                    edge.context,
                )
            },
            reason="remove the accepted edge",
            idempotency_key="restore-link-1",
        )
        history = PostgresMutationHistoryStore(manager)
        result = RestoreExecutor(
            PostgresCurationActionStore(manager),
            history,
            curation_store=PostgresCurationStore(manager),
        ).execute(request)

        assert result.status is RestoreResultStatus.APPLIED
        assert repository.get_links(str(source_id)) == []
        assert result.event_id is not None
        restore_event = history.get_event(result.event_id)
        assert restore_event is not None
        assert restore_event.restores_event_id == original.mutation_event_id
