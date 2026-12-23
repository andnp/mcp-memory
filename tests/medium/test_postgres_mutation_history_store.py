from __future__ import annotations

from uuid import UUID

import pytest

from mcp_memory.mutation_history import Protection, ProtectionMode
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_migrations import POSTGRES_MIGRATIONS, POSTGRES_SCHEMA_VERSION
from mcp_memory.storage.postgres_mutation_history_store import PostgresMutationHistoryStore
from tests.small.mutation_history_repository_contract import assert_mutation_history_repository_contract

pytestmark = pytest.mark.medium


def test_postgres_mutation_history_repository_contract(postgres_manager: PostgresConnectionManager) -> None:
    assert_mutation_history_repository_contract(lambda: PostgresMutationHistoryStore(postgres_manager))


def test_postgres_protection_on_missing_memory_round_trips_and_removes(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Protection rows outlive deleted memories, so a missing target is a valid write."""
    repository = PostgresMutationHistoryStore(postgres_manager)
    memory_id = UUID("00000000-0000-0000-0000-000000000011")
    protection = Protection(
        memory_id=memory_id,
        mode=ProtectionMode.PINNED_ACTIVE,
        reason="retention test",
    )

    repository.set_protection(protection)
    assert [stored.mode for stored in repository.get_protections(memory_id)] == [ProtectionMode.PINNED_ACTIVE]

    repository.remove_protection(memory_id, ProtectionMode.PINNED_ACTIVE)
    assert repository.get_protections(memory_id) == []


def test_postgres_protection_with_an_unreadable_expiry_stays_in_force(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """
    A damaged expiry must not silently lift a protection.
    """
    repository = PostgresMutationHistoryStore(postgres_manager)
    memory_id = UUID("00000000-0000-0000-0000-000000000012")
    repository.set_protection(Protection(memory_id=memory_id, mode=ProtectionMode.PINNED_ACTIVE, reason="damaged"))
    with postgres_manager.open_connection() as connection, connection.cursor() as cursor:
        cursor.execute("UPDATE memory_protections SET expires_at = 'soon' WHERE memory_id = %s", (str(memory_id),))
        connection.commit()

    assert [stored.expires_at for stored in repository.get_protections(memory_id)] == [None]


def test_postgres_mutation_history_migration_remains_additive() -> None:
    migration = next(migration for migration in POSTGRES_MIGRATIONS if migration.version == 11)
    assert POSTGRES_SCHEMA_VERSION == 42
    assert migration.version == 11
    assert migration.name == "add_mutation_history_and_protections"
    statements = " ".join(migration.statements)
    for table in (
        "memory_mutation_events",
        "memory_record_revisions",
        "memory_link_revisions",
        "memory_protections",
        "memory_restore_requests",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in statements
