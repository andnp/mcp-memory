import os
import sqlite3
from pathlib import Path

import pytest

from mcp_memory.backup_retention import (
    has_recent_backup,
    prune_old_backups,
)
from mcp_memory.sqlite_backup import (
    create_and_prune_sqlite_backup,
)

pytestmark = pytest.mark.small


def test_create_and_prune_sqlite_backup_creates_snapshot(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    backup_dir = tmp_path / "backups"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, title TEXT)")
        conn.execute("INSERT INTO memories (title) VALUES ('hello')")
        conn.commit()
    finally:
        conn.close()

    result = create_and_prune_sqlite_backup(db_path, backup_dir, max_snapshots=2, now=1_700_000_000)

    assert result.backup_path.exists()
    backup_conn = sqlite3.connect(result.backup_path)
    try:
        title = backup_conn.execute("SELECT title FROM memories").fetchone()[0]
    finally:
        backup_conn.close()
    assert title == "hello"
    assert result.pruned_paths == ()


def test_prune_old_backups_keeps_latest_files(tmp_path: Path) -> None:
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    first = backup_dir / "memory-20260320T000000Z.sqlite3"
    second = backup_dir / "memory-20260320T010000Z.sqlite3"
    third = backup_dir / "memory-20260320T020000Z.sqlite3"
    for index, path in enumerate((first, second, third), start=1):
        path.write_text(str(index), encoding="utf-8")

    pruned = prune_old_backups(backup_dir, max_snapshots=2)

    assert pruned == (first,)
    assert not first.exists()
    assert second.exists()
    assert third.exists()


def test_prune_old_backups_only_considers_the_requested_suffix(tmp_path: Path) -> None:
    """Keep each backup format on its own retention series."""
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    for name in ("memory-1.sqlite3", "memory-2.sqlite3", "memory-1.dump", "memory-2.dump"):
        (backup_dir / name).write_text(name)

    pruned = prune_old_backups(backup_dir, max_snapshots=1, suffix=".dump")

    assert {path.name for path in pruned} <= {"memory-1.dump", "memory-2.dump"}
    assert len(pruned) == 1
    assert (backup_dir / "memory-1.sqlite3").exists()
    assert (backup_dir / "memory-2.sqlite3").exists()


def test_has_recent_backup_prevents_repeated_startup_snapshots(tmp_path: Path) -> None:
    """
    A completed dump inside the interval suppresses another startup dump.

    The check still ignores snapshots from a different backend format.
    """
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    recent_dump = backup_dir / "memory-pg-recent.dump"
    recent_dump.write_text("dump")
    old_sqlite_snapshot = backup_dir / "memory-old.sqlite3"
    old_sqlite_snapshot.write_text("sqlite")
    os.utime(recent_dump, (1000.0, 1000.0))
    os.utime(old_sqlite_snapshot, (1.0, 1.0))

    assert has_recent_backup(backup_dir, interval_seconds=100.0, suffix=".dump", now=1050.0)
    assert not has_recent_backup(backup_dir, interval_seconds=10.0, suffix=".dump", now=1050.0)
