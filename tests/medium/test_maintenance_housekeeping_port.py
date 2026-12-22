from __future__ import annotations

import pytest

from mcp_memory.core.ports.maintenance import MaintenanceHousekeepingTransaction
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_maintenance_housekeeping import PostgresMaintenanceHousekeeping
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


def test_postgres_housekeeping_commits_provider_neutral_transaction(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Commits metadata cleanup made inside a housekeeping transaction."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    memory = repository.create_memory(
        "Note",
        "Note content.",
        ["workspace-a"],
        metadata={"scratch_key": "stale", "kept_key": "kept"},
    )
    assert memory is not None
    housekeeping = PostgresMaintenanceHousekeeping(postgres_manager)

    removed = housekeeping.execute(lambda transaction: transaction.gc_dead_metadata_keys(["scratch_key"]))

    assert removed == 1
    current = repository.get_memory(memory.id)
    assert current is not None
    assert current.metadata == {"kept_key": "kept"}


def test_postgres_housekeeping_rolls_back_failed_transaction(postgres_manager: PostgresConnectionManager) -> None:
    """Rolls back writes when a housekeeping transaction raises."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    memory = repository.create_memory(
        "Note",
        "Note content.",
        ["workspace-a"],
        metadata={"scratch_key": "stale"},
    )
    assert memory is not None
    housekeeping = PostgresMaintenanceHousekeeping(postgres_manager)

    def fail_after_update(transaction: MaintenanceHousekeepingTransaction) -> None:
        transaction.gc_dead_metadata_keys(["scratch_key"])
        raise RuntimeError("test failure")

    with pytest.raises(RuntimeError, match="test failure"):
        housekeeping.execute(fail_after_update)

    current = repository.get_memory(memory.id)
    assert current is not None
    assert current.metadata == {"scratch_key": "stale"}
