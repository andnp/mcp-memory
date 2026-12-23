from __future__ import annotations

import psycopg
import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.core.ports.memory import VALID_LINK_TYPES
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


def _create_pair(manager: PostgresConnectionManager):
    repository = PostgresRelationalMemoryRepository(manager)
    pair = [
        repository.create_memory(
            title=title,
            content=f"{title} content",
            memory_type="fact",
            status="active",
            workspace_ids=["workspace-a"],
        )
        for title in ("older", "newer")
    ]
    with manager.open_connection() as connection, connection.cursor() as cursor:
        for memory, created_at in zip(pair, ("2026-01-01T00:00:00+00:00", "2026-02-01T00:00:00+00:00"), strict=True):
            assert memory is not None
            cursor.execute("UPDATE memories SET created_at = %s WHERE id = %s", (created_at, memory.id))
        connection.commit()
    return [memory.id for memory in pair if memory is not None]


@pytest.mark.parametrize("link_type", sorted(VALID_LINK_TYPES))
def test_the_database_accepts_every_supported_link_type(
    postgres_manager: PostgresConnectionManager, link_type: str
) -> None:
    """
    The database rule and the types the code allows are the same set.
    """
    older, newer = _create_pair(postgres_manager)

    link = PostgresRelationalMemoryRepository(postgres_manager).add_link(newer, older, link_type, "why")

    assert link.link_type == link_type


def test_the_database_rejects_an_unknown_link_type(postgres_manager: PostgresConnectionManager) -> None:
    """
    A write that bypasses the code's own check still cannot add a new link type.
    """
    older, newer = _create_pair(postgres_manager)

    with postgres_manager.open_connection() as connection, connection.cursor() as cursor:
        with pytest.raises(psycopg.errors.CheckViolation):
            cursor.execute(
                "INSERT INTO links (source_id, target_id, type, context) VALUES (%s, %s, 'RELATES_TO', '')",
                (newer, older),
            )


@pytest.mark.parametrize(
    ("source", "old_type", "context", "expected"),
    [
        ("newer", "SPLIT_FROM", "why", ("older", "SPLIT_INTO", "why")),
        ("newer", "SPLIT_INTO", "why", ("older", "SPLIT_INTO", "why")),
        ("older", "SPLIT_INTO", "", ("older", "SPLIT_INTO", "")),
        ("newer", "PARENT_OF", "why", ("older", "SPLIT_INTO", "why")),
        ("older", "SUPERSEDED_BY", "why", ("newer", "SUPERSEDES", "why")),
        ("newer", "CONSOLIDATES", "why", ("newer", "SUPERSEDES", "why")),
        ("newer", "REFINES", "why", ("newer", "AMENDS", "why")),
        ("newer", "HANDLES", "", ("newer", "RELATED_TO", "HANDLES")),
        ("newer", "DEPENDS_ON", "why", ("newer", "DEPENDS_ON", "why")),
    ],
)
def test_schema_upgrade_converts_free_form_link_types(
    postgres_storage_config: PostgresStorageConfig,
    source: str,
    old_type: str,
    context: str,
    expected: tuple[str, str, str],
) -> None:
    """
    Upgrading an older database converts every link to a supported type. Split links
    run from the older memory to its parts, and a dropped name survives as the
    context when the link had none.
    """
    ensure_postgres_schema(postgres_storage_config)
    with PostgresConnectionManager(postgres_storage_config) as manager:
        older, newer = _create_pair(manager)
        ids = {"older": older, "newer": newer}
        with manager.open_connection() as connection, connection.cursor() as cursor:
            cursor.execute("ALTER TABLE links DROP CONSTRAINT links_type_check")
            cursor.execute(
                "INSERT INTO links (source_id, target_id, type, context) VALUES (%s, %s, %s, %s)",
                (ids[source], older if source == "newer" else newer, old_type, context),
            )
            cursor.execute("UPDATE schema_metadata SET value = '42' WHERE key = 'schema_version'")
            connection.commit()

        ensure_postgres_schema(postgres_storage_config)

        with manager.open_connection() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT source_id, type, context FROM links")
            assert cursor.fetchall() == [(ids[expected[0]], *expected[1:])]
