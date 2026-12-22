from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from mcp_memory.config import Config, MaintenanceConfig
from mcp_memory.context import ApplicationContext
from mcp_memory.core.maintenance_schedule import SWEEPER_TASK_NAME
from mcp_memory.core.task_handlers.maintenance_housekeeping import (
    gc_archived_memories,
    handle_sweeper_task,
)
from mcp_memory.core.tasks import TaskRecord
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_maintenance_housekeeping import PostgresMaintenanceHousekeeping
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.support.postgres_queries import execute_postgres, query_postgres

pytestmark = pytest.mark.medium


def _archive_old(
    repository: PostgresRelationalMemoryRepository,
    manager: PostgresConnectionManager,
    memory_id: str,
) -> None:
    updated = repository.update_memory(memory_id, status="archived")
    assert updated is not None
    old_timestamp = (datetime.now(UTC) - timedelta(days=120)).isoformat()
    execute_postgres(
        manager,
        "UPDATE memories SET archived_at = %s WHERE id = %s",
        (old_timestamp, memory_id),
    )


def _sweeper_task() -> TaskRecord:
    return TaskRecord(
        id="memory-gc-sweeper",
        task_name=SWEEPER_TASK_NAME,
        data={},
        workspace_id=None,
        status="running",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=0.0,
        updated_at=0.0,
        available_at=0.0,
        claimed_at=0.0,
        started_at=0.0,
        completed_at=None,
        last_error=None,
    )


def test_gc_reports_only_safe_archived_memories(postgres_manager: PostgresConnectionManager) -> None:
    """Reports protected and linked archives without deleting them."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    eligible = repository.create_memory("Eligible", "Old archived memory.", ["workspace-a"], memory_id="eligible")
    protected = repository.create_memory("Protected", "Keep this memory.", ["workspace-a"], memory_id="protected")
    linked = repository.create_memory("Linked", "Keep this relationship.", ["workspace-a"], memory_id="linked")
    superseded = repository.create_memory(
        "Superseded", "Safe lineage candidate.", ["workspace-a"], memory_id="superseded"
    )
    replacement = repository.create_memory(
        "Replacement", "Newer replacement.", ["workspace-a"], memory_id="replacement"
    )
    assert all(record is not None for record in (eligible, protected, linked, superseded, replacement))

    for memory_id in ("eligible", "protected", "linked", "superseded"):
        _archive_old(repository, postgres_manager, memory_id)
    execute_postgres(
        postgres_manager,
        "INSERT INTO memory_protections (memory_id, mode, reason, created_at) VALUES (%s, %s, %s, %s)",
        ("protected", "pinned_active", "test protection", datetime.now(UTC).isoformat()),
    )
    repository.add_link("linked", "replacement", "AMENDS")
    repository.add_link("replacement", "superseded", "SUPERSEDES")

    result = gc_archived_memories(
        PostgresMaintenanceHousekeeping(postgres_manager),
        cutoff=datetime.now(UTC) - timedelta(days=90),
        batch_size=10,
    )

    assert result["mode"] == "report-only"
    assert result["scanned"] == 4
    assert result["eligible"] == 2
    assert result["skipped_protected"] == 1
    assert result["skipped_linked"] == 1
    assert result["deleted"] == 0
    assert result["eligible_memory_examples"] == ["eligible", "superseded"]
    assert query_postgres(postgres_manager, "SELECT COUNT(*) FROM memories") == [(5,)]


def test_gc_delete_cleans_projections_embeddings_links_and_protection(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Deletes an eligible archive and all of its owned projections."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    candidate = repository.create_memory("Delete me", "Archived content.", ["workspace-a"], memory_id="delete-me")
    replacement = repository.create_memory(
        "Replacement", "Replacement content.", ["workspace-a"], memory_id="replacement"
    )
    assert candidate is not None
    assert replacement is not None
    _archive_old(repository, postgres_manager, candidate.id)
    repository.add_link(replacement.id, candidate.id, "SUPERSEDES")
    execute_postgres(
        postgres_manager,
        "INSERT INTO embeddings (source_kind, source_id, model_name, embedding_json, updated_at)"
        " VALUES (%s, %s, %s, '[0.1, 0.2]'::jsonb, %s)",
        ("memory", candidate.id, "test-model", 1.0),
    )
    execute_postgres(
        postgres_manager,
        "INSERT INTO memory_protections (memory_id, mode, reason, created_at, expires_at)"
        " VALUES (%s, %s, %s, %s, %s)",
        (
            candidate.id,
            "pinned_active",
            "expired protection",
            (datetime.now(UTC) - timedelta(days=2)).isoformat(),
            (datetime.now(UTC) - timedelta(days=1)).isoformat(),
        ),
    )

    result = gc_archived_memories(
        PostgresMaintenanceHousekeeping(postgres_manager),
        cutoff=datetime.now(UTC) - timedelta(days=90),
        batch_size=10,
        mode="delete",
    )

    assert result["deleted"] == 1
    assert result["deleted_memory_examples"] == [candidate.id]
    assert query_postgres(postgres_manager, "SELECT 1 FROM memories WHERE id = %s", (candidate.id,)) == []
    assert query_postgres(
        postgres_manager, "SELECT 1 FROM memory_search_documents WHERE memory_id = %s", (candidate.id,)
    ) == []
    assert query_postgres(postgres_manager, "SELECT 1 FROM embeddings WHERE source_id = %s", (candidate.id,)) == []
    assert query_postgres(
        postgres_manager,
        "SELECT 1 FROM links WHERE source_id = %s OR target_id = %s",
        (candidate.id, candidate.id),
    ) == []
    assert query_postgres(
        postgres_manager, "SELECT 1 FROM memory_protections WHERE memory_id = %s", (candidate.id,)
    ) == []


@pytest.mark.parametrize(
    ("expires_at", "kept"),
    [("", True), ("0 soon", True), ("2999-01-01T00:00:00+00:00", True), ("2020-01-01T00:00:00+00:00", False)],
    ids=["empty", "garbage", "unexpired", "expired"],
)
def test_gc_deletes_only_when_no_protection_is_in_force(
    postgres_manager: PostgresConnectionManager, expires_at: str, kept: bool
) -> None:
    """
    An expiry that cannot be read must never let a protected memory be deleted for good.
    """
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    assert repository.create_memory("Guarded", "Old archived memory.", ["workspace-a"], memory_id="guarded")
    _archive_old(repository, postgres_manager, "guarded")
    execute_postgres(
        postgres_manager,
        "INSERT INTO memory_protections (memory_id, mode, reason, created_at, expires_at) VALUES (%s, %s, %s, %s, %s)",
        ("guarded", "pinned_active", "test protection", datetime.now(UTC).isoformat(), expires_at),
    )

    result = PostgresMaintenanceHousekeeping(postgres_manager).execute(
        lambda transaction: transaction.gc_archived_memories(
            cutoff=datetime.now(UTC) - timedelta(days=90), batch_size=10, mode="delete"
        )
    )

    assert (result["skipped_protected"], result["deleted"]) == ((1, 0) if kept else (0, 1))
    assert (repository.get_memory("guarded") is not None) is kept


def test_sweeper_uses_configured_delete_mode(postgres_manager: PostgresConnectionManager) -> None:
    """Uses the configured memory GC mode through the storage port."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    candidate = repository.create_memory(
        "Delete via sweeper", "Archived content.", ["workspace-a"]
    )
    assert candidate is not None
    _archive_old(repository, postgres_manager, candidate.id)

    result = handle_sweeper_task(
        ApplicationContext(
            config=Config(maintenance=MaintenanceConfig(memory_gc_mode="delete")),
            db_manager=postgres_manager,
            repository=repository,
            housekeeping=PostgresMaintenanceHousekeeping(postgres_manager),
        ),
        _sweeper_task(),
    )

    assert result["memory_gc"]["mode"] == "delete"
    assert result["memory_gc"]["deleted"] == 1
    assert repository.get_memory(candidate.id) is None
