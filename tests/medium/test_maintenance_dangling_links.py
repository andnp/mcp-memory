from __future__ import annotations

import pytest

from mcp_memory.core.task_handlers.maintenance_housekeeping import reconcile_dangling_links
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_maintenance_housekeeping import PostgresMaintenanceHousekeeping
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.support.postgres_queries import query_postgres

pytestmark = pytest.mark.medium


def test_reconcile_dangling_links_is_bounded_deterministic_and_idempotent(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Deletes bounded dangling-link batches in stable order and then idles."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    source = repository.create_memory("Source", "Source content.", ["workspace-a"], memory_id="source")
    archived = repository.create_memory("Archived", "Archived content.", ["workspace-a"], memory_id="archived")
    assert source is not None
    assert archived is not None

    # Postgres enforces links.source_id -> memories; replica role simulates legacy rows that bypass the FK.
    with postgres_manager.open_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SET LOCAL session_replication_role = replica")
            cursor.executemany(
                "INSERT INTO links (source_id, target_id, type) VALUES (%s, %s, %s)",
                [
                    ("source", "missing-b", "RELATED_TO"),
                    ("source", "missing-a", "SUPPORTS"),
                    ("missing-source", "source", "DEPENDS_ON"),
                    ("source", "archived", "AMENDS"),
                    ("source", "ext:missing.txt", "RELATED_TO"),
                ],
            )
            cursor.execute("UPDATE memories SET status = 'archived' WHERE id = 'archived'")
        connection.commit()

    housekeeping = PostgresMaintenanceHousekeeping(postgres_manager)
    first = reconcile_dangling_links(housekeeping, batch_size=1)
    second = reconcile_dangling_links(housekeeping, batch_size=1)

    assert first == {
        "scanned": 3,
        "deleted": 3,
        "deleted_link_examples": [
            {"source_id": "missing-source", "target_id": "source", "type": "DEPENDS_ON"},
            {"source_id": "source", "target_id": "missing-a", "type": "SUPPORTS"},
            {"source_id": "source", "target_id": "missing-b", "type": "RELATED_TO"},
        ],
    }
    assert second == {"scanned": 0, "deleted": 0, "deleted_link_examples": []}
    assert query_postgres(postgres_manager, "SELECT COUNT(*) FROM links") == [(2,)]
    assert query_postgres(
        postgres_manager,
        "SELECT 1 FROM links WHERE target_id = %s",
        ("ext:missing.txt",),
    ) == [(1,)]


def test_reconcile_dangling_links_rejects_unbounded_batch_size(postgres_manager: PostgresConnectionManager) -> None:
    """Rejects a non-positive dangling-link batch before opening a transaction."""
    with pytest.raises(ValueError, match="batch_size must be positive"):
        reconcile_dangling_links(PostgresMaintenanceHousekeeping(postgres_manager), batch_size=0)
