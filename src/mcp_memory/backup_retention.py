from __future__ import annotations

import time
from pathlib import Path


def prune_old_backups(backup_dir: Path, *, max_snapshots: int, suffix: str = ".sqlite3") -> tuple[Path, ...]:
    if max_snapshots < 1:
        raise ValueError("max_snapshots must be >= 1")
    if not backup_dir.exists():
        return ()

    snapshots = sorted(
        (path for path in backup_dir.iterdir() if path.is_file() and path.name.startswith("memory-") and path.suffix == suffix),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    pruned_paths: list[Path] = []
    for path in snapshots[max_snapshots:]:
        path.unlink(missing_ok=True)
        pruned_paths.append(path)
    return tuple(pruned_paths)


def has_recent_backup(
    backup_dir: Path,
    *,
    interval_seconds: float,
    suffix: str,
    now: float | None = None,
) -> bool:
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be > 0")
    if not backup_dir.exists():
        return False

    latest_mtime = max(
        (
            path.stat().st_mtime
            for path in backup_dir.iterdir()
            if path.is_file() and path.name.startswith("memory-") and path.suffix == suffix
        ),
        default=None,
    )
    current_time = time.time() if now is None else now
    return latest_mtime is not None and current_time - latest_mtime < interval_seconds
