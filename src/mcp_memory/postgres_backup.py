from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from mcp_memory.backup_retention import prune_old_backups

BACKUP_SUFFIX = ".dump"


@dataclass(frozen=True)
class PostgresBackupResult:
    backup_path: Path
    pruned_paths: tuple[Path, ...] = ()


def create_postgres_backup(dsn: str, backup_dir: Path, *, now: float | None = None) -> Path:
    """Write one compressed pg_dump snapshot of the memory database."""
    components = urlparse(dsn)
    database = components.path.lstrip("/")
    if not components.hostname or not database:
        raise ValueError("postgres_dsn_missing_host_or_database")

    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.fromtimestamp(time.time() if now is None else now, tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = backup_dir / f"memory-pg-{timestamp}{BACKUP_SUFFIX}"
    temp_destination = destination.with_suffix(f"{BACKUP_SUFFIX}.tmp")
    for orphaned_partial in backup_dir.glob(f"memory-pg-*{BACKUP_SUFFIX}.tmp"):
        orphaned_partial.unlink(missing_ok=True)

    environment = dict(os.environ)
    if components.password:
        environment["PGPASSWORD"] = components.password
    completed = subprocess.run(
        [
            "pg_dump",
            "--host",
            components.hostname,
            "--port",
            str(components.port or 5432),
            "--username",
            components.username or "",
            "--dbname",
            database,
            "--format",
            "custom",
            "--file",
            str(temp_destination),
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        temp_destination.unlink(missing_ok=True)
        raise RuntimeError(f"pg_dump_failed: {_redact(completed.stderr.strip(), components.password)}")

    temp_destination.replace(destination)
    return destination


def create_and_prune_postgres_backup(
    dsn: str,
    backup_dir: Path,
    *,
    max_snapshots: int,
    now: float | None = None,
) -> PostgresBackupResult:
    backup_path = create_postgres_backup(dsn, backup_dir, now=now)
    pruned_paths = prune_old_backups(backup_dir, max_snapshots=max_snapshots, suffix=BACKUP_SUFFIX)
    return PostgresBackupResult(backup_path=backup_path, pruned_paths=pruned_paths)


def _redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text
