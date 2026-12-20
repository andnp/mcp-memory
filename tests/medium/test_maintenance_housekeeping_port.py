from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from mcp_memory.core.ports.maintenance import MaintenanceHousekeepingTransaction
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_maintenance_housekeeping import PostgresMaintenanceHousekeeping
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


def test_postgres_housekeeping_commits_provider_neutral_transaction(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Commits policy-driven stale-plan updates through the Postgres adapter."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    plan = repository.create_memory(
        "Old plan",
        "Plan content.",
        ["workspace-a"],
        memory_type="plan",
        updated_at=(datetime.now(UTC) - timedelta(days=30)).isoformat(),
    )
    assert plan is not None
    housekeeping = PostgresMaintenanceHousekeeping(postgres_manager)

    updated = housekeeping.execute(
        lambda transaction: transaction.mark_stale_plans(
            (datetime.now(UTC) - timedelta(days=7)).isoformat(),
            None,
        )
    )

    assert updated == 1
    current = repository.get_memory(plan.id)
    assert current is not None
    assert current.status == "stale"


def test_postgres_housekeeping_rolls_back_failed_transaction(postgres_manager: PostgresConnectionManager) -> None:
    """Rolls back writes when a housekeeping transaction raises."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    plan = repository.create_memory(
        "Old plan",
        "Plan content.",
        ["workspace-a"],
        memory_type="plan",
        updated_at=(datetime.now(UTC) - timedelta(days=30)).isoformat(),
    )
    assert plan is not None
    housekeeping = PostgresMaintenanceHousekeeping(postgres_manager)

    def fail_after_update(transaction: MaintenanceHousekeepingTransaction) -> None:
        transaction.mark_stale_plans(
            (datetime.now(UTC) - timedelta(days=7)).isoformat(),
            None,
        )
        raise RuntimeError("test failure")

    with pytest.raises(RuntimeError, match="test failure"):
        housekeeping.execute(fail_after_update)

    current = repository.get_memory(plan.id)
    assert current is not None
    assert current.status == "active"
