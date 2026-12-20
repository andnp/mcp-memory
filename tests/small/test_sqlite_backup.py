import os
import sqlite3
from pathlib import Path

import pytest

from mcp_memory.backup_retention import (
    detect_shared_storage_risks,
    has_recent_backup,
    log_shared_storage_risks,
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


def test_detect_shared_storage_risks_flags_syncthing_markers(tmp_path: Path) -> None:
    app_data_dir = tmp_path / "mcp-memory"
    indices_dir = app_data_dir / "memories" / "indices"
    indices_dir.mkdir(parents=True)
    (app_data_dir / ".stfolder").write_text("marker", encoding="utf-8")
    (indices_dir / "memory.sync-conflict-20260320.db").write_text("conflict", encoding="utf-8")

    warnings = detect_shared_storage_risks(app_data_dir)

    assert warnings == ("syncthing_marker_detected", "sqlite_sync_conflicts_detected:1")


def test_log_shared_storage_risks_aggregates_and_throttles_repeated_warnings(
    tmp_path: Path,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app_data_dir = tmp_path / "mcp-memory"
    indices_dir = app_data_dir / "memories" / "indices"
    indices_dir.mkdir(parents=True)
    (app_data_dir / ".stfolder").write_text("marker", encoding="utf-8")
    (indices_dir / "memory.sync-conflict-20260320.db").write_text("conflict", encoding="utf-8")

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    with caplog.at_level("WARNING"):
        first = log_shared_storage_risks(app_data_dir)
        second = log_shared_storage_risks(app_data_dir)

    assert first == ("syncthing_marker_detected", "sqlite_sync_conflicts_detected:1")
    assert second == first
    warnings = [record.message for record in caplog.records if "Shared-storage SQLite safety warning(s)" in record.message]
    assert warnings == [
        "Shared-storage SQLite safety warning(s) at "
        f"{app_data_dir}: syncthing_marker_detected, sqlite_sync_conflicts_detected:1. "
        "Prefer one writer, local DB ownership, and periodic logical backups instead of syncing a live SQLite store."
    ]


def test_log_shared_storage_risks_logs_again_when_warning_fingerprint_changes(
    tmp_path: Path,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app_data_dir = tmp_path / "mcp-memory"
    indices_dir = app_data_dir / "memories" / "indices"
    indices_dir.mkdir(parents=True)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    (app_data_dir / ".stfolder").write_text("marker", encoding="utf-8")

    with caplog.at_level("WARNING"):
        log_shared_storage_risks(app_data_dir)
        (indices_dir / "memory.sync-conflict-20260320.db").write_text("conflict", encoding="utf-8")
        log_shared_storage_risks(app_data_dir)

    warnings = [record.message for record in caplog.records if "Shared-storage SQLite safety warning(s)" in record.message]
    assert len(warnings) == 2
    assert "syncthing_marker_detected." in warnings[0]
    assert "syncthing_marker_detected, sqlite_sync_conflicts_detected:1." in warnings[1]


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
