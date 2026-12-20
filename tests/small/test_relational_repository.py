import sqlite3
from pathlib import Path

import pytest

from mcp_memory.utils.db import SCHEMA_VERSION, DatabaseManager
from mcp_memory.utils.db_schema import create_current_schema, finalize_schema_setup

pytestmark = pytest.mark.small


def test_database_manager_initializes_relational_memory_schema(db_manager):
    conn = db_manager.get_connection()

    table_rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    table_names = {row[0] for row in table_rows}

    assert {"memories", "memory_workspaces", "tags", "memory_tags", "links"} <= table_names

    memory_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()
    }
    assert {
        "id",
        "title",
        "content",
        "summary",
        "type",
        "status",
        "created_at",
        "updated_at",
        "access_score",
        "last_accessed_at",
        "last_surfaced_at",
        "metadata",
    } <= memory_columns

    journal_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(system1_journal)").fetchall()
    }
    assert {"workspace_id", "author", "claim_task_id", "claimed_at"} <= journal_columns
    assert db_manager.get_schema_version() == SCHEMA_VERSION


def test_current_schema_creation_bootstraps_fresh_db_without_legacy_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh-memory.db"
    conn = sqlite3.connect(db_path)
    try:
        create_current_schema(conn)
        finalize_schema_setup(conn)

        table_names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')"
            ).fetchall()
        }
        journal_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(system1_journal)").fetchall()
        }
        schema_version = conn.execute(
            "SELECT value FROM schema_metadata WHERE key = ?",
            ("schema_version",),
        ).fetchone()

        assert {"memories", "memories_fts", "idx_system1_journal_claim_task_id"} <= table_names
        assert {"claim_task_id", "claimed_at", "recoverable_until"} <= journal_columns
        assert schema_version == (str(SCHEMA_VERSION),)
    finally:
        conn.close()


def test_database_manager_migrates_legacy_journal_schema_without_claim_columns(tmp_path: Path) -> None:
    legacy_db_path = tmp_path / "legacy-memory.db"
    conn = sqlite3.connect(legacy_db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE system1_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                workspace_id TEXT,
                author TEXT,
                timestamp REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
            );
            CREATE INDEX idx_system1_journal_status ON system1_journal(status);
            CREATE TABLE schema_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            INSERT INTO schema_metadata (key, value) VALUES ('schema_version', '10');
            """
        )
        conn.commit()
    finally:
        conn.close()

    manager = DatabaseManager(legacy_db_path)
    try:
        migrated_conn = manager.get_connection()
        journal_columns = {
            row[1] for row in migrated_conn.execute("PRAGMA table_info(system1_journal)").fetchall()
        }
        journal_indexes = {
            row[1] for row in migrated_conn.execute("PRAGMA index_list(system1_journal)").fetchall()
        }

        assert {"claim_task_id", "claimed_at", "recoverable_until"} <= journal_columns
        assert "idx_system1_journal_claim_task_id" in journal_indexes
        assert "idx_system1_journal_recoverable_until" in journal_indexes
        assert manager.get_schema_version() == SCHEMA_VERSION
    finally:
        manager.close()


def test_database_manager_backfills_memory_references_in_creation_order(tmp_path: Path) -> None:
    legacy_db_path = tmp_path / "legacy-memory-refs.db"
    conn = sqlite3.connect(legacy_db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE memories (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                summary TEXT,
                type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                read_count INTEGER NOT NULL DEFAULT 0,
                access_score REAL NOT NULL DEFAULT 0,
                last_accessed_at TEXT,
                last_surfaced_at TEXT,
                metadata TEXT NOT NULL DEFAULT '{}'
            );
            INSERT INTO memories (id, title, content, type, created_at, updated_at)
            VALUES
                ('later', 'Later', 'Later content', 'fact', '2026-03-15', '2026-03-15'),
                ('earlier', 'Earlier', 'Earlier content', 'fact', '2026-03-14', '2026-03-14');
            """
        )
        conn.commit()
    finally:
        conn.close()

    manager = DatabaseManager(legacy_db_path)
    try:
        rows = manager.get_connection().execute(
            "SELECT id, memory_ref FROM memories ORDER BY memory_ref"
        ).fetchall()
        assert [(row[0], row[1]) for row in rows] == [("earlier", 1), ("later", 2)]
    finally:
        manager.close()


