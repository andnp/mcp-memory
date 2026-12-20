from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from mcp_memory.backup_retention import prune_old_backups


@dataclass(frozen=True)
class SQLiteBackupResult:
    backup_path: Path
    pruned_paths: tuple[Path, ...] = ()


def create_sqlite_backup(db_path: Path, backup_dir: Path, *, now: float | None = None) -> Path:
    if not db_path.exists():
        raise FileNotFoundError(db_path)

    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.fromtimestamp(time.time() if now is None else now, tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = backup_dir / f"memory-{timestamp}.sqlite3"
    temp_destination = destination.with_suffix(".sqlite3.tmp")
    if temp_destination.exists():
        temp_destination.unlink()

    source = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    target = sqlite3.connect(temp_destination)
    try:
        source.backup(target)
        target.commit()
    finally:
        target.close()
        source.close()

    temp_destination.replace(destination)
    return destination


def create_and_prune_sqlite_backup(
    db_path: Path,
    backup_dir: Path,
    *,
    max_snapshots: int,
    now: float | None = None,
) -> SQLiteBackupResult:
    backup_path = create_sqlite_backup(db_path, backup_dir, now=now)
    pruned_paths = prune_old_backups(backup_dir, max_snapshots=max_snapshots)
    return SQLiteBackupResult(backup_path=backup_path, pruned_paths=pruned_paths)
