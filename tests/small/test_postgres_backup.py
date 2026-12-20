from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from mcp_memory.postgres_backup import (
    create_and_prune_postgres_backup,
    create_postgres_backup,
)

pytestmark = pytest.mark.small

DSN = "postgresql://memory_user:s3cret@db.example.test:5454/mcp_memory"


def _fake_pg_dump(tmp_path: Path, *, exit_code: int = 0, stderr: str = "") -> Path:
    """Install a pg_dump stand-in that records its arguments and writes the dump file."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "pg_dump"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "args = sys.argv[1:]\n"
        f"record = open({str(tmp_path / 'invocation.txt')!r}, 'w')\n"
        "record.write('\\n'.join(args) + '\\n')\n"
        "record.write('PGPASSWORD=' + os.environ.get('PGPASSWORD', '') + '\\n')\n"
        "record.close()\n"
        "target = args[args.index('--file') + 1]\n"
        f"sys.stderr.write({stderr!r})\n"
        f"if {exit_code} == 0:\n"
        "    open(target, 'wb').write(b'PGDMP-fake')\n"
        f"sys.exit({exit_code})\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return bin_dir


def test_create_postgres_backup_writes_a_timestamped_custom_format_dump(tmp_path, monkeypatch) -> None:
    """Produce one restorable snapshot named for the moment it was taken."""
    monkeypatch.setenv("PATH", f"{_fake_pg_dump(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    backup_dir = tmp_path / "backups"

    destination = create_postgres_backup(DSN, backup_dir, now=1_700_000_000.0)

    assert destination.name == "memory-pg-20231114T221320Z.dump"
    assert destination.read_bytes() == b"PGDMP-fake"
    invocation = (tmp_path / "invocation.txt").read_text().splitlines()
    assert "--format" in invocation and invocation[invocation.index("--format") + 1] == "custom"
    assert invocation[invocation.index("--dbname") + 1] == "mcp_memory"
    assert invocation[invocation.index("--host") + 1] == "db.example.test"
    assert invocation[invocation.index("--port") + 1] == "5454"
    assert "PGPASSWORD=s3cret" in invocation


def test_create_postgres_backup_leaves_no_partial_file_when_pg_dump_fails(tmp_path, monkeypatch) -> None:
    """Never leave a half-written dump that would look like a usable restore point."""
    fake_bin = _fake_pg_dump(tmp_path, exit_code=1, stderr="connection to db.example.test failed")
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    backup_dir = tmp_path / "backups"

    with pytest.raises(RuntimeError, match="pg_dump_failed"):
        create_postgres_backup(DSN, backup_dir, now=1_700_000_000.0)

    assert list(backup_dir.iterdir()) == []


def test_create_postgres_backup_sweeps_partial_dumps_orphaned_by_a_restart(tmp_path, monkeypatch) -> None:
    """Clear partial dumps a killed daemon left behind without touching finished snapshots."""
    monkeypatch.setenv("PATH", f"{_fake_pg_dump(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    orphan = backup_dir / "memory-pg-20200101T000000Z.dump.tmp"
    orphan.write_bytes(b"partial")
    finished = backup_dir / "memory-pg-20200101T000000Z.dump"
    finished.write_bytes(b"PGDMP-finished")

    create_postgres_backup(DSN, backup_dir, now=1_700_000_000.0)

    assert not orphan.exists()
    assert finished.read_bytes() == b"PGDMP-finished"


def test_create_postgres_backup_keeps_the_password_out_of_the_error(tmp_path, monkeypatch) -> None:
    """Keep the DSN password out of logs when pg_dump echoes it back."""
    fake_bin = _fake_pg_dump(tmp_path, exit_code=1, stderr="auth failed for s3cret")
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")

    with pytest.raises(RuntimeError) as failure:
        create_postgres_backup(DSN, tmp_path / "backups", now=1_700_000_000.0)

    assert "s3cret" not in str(failure.value)
    assert "***" in str(failure.value)


def test_create_postgres_backup_rejects_a_dsn_without_a_database(tmp_path) -> None:
    """Fail fast rather than dumping whatever database the environment defaults to."""
    with pytest.raises(ValueError, match="postgres_dsn_missing_host_or_database"):
        create_postgres_backup("postgresql://user@db.example.test:5454/", tmp_path / "backups")


def test_create_and_prune_postgres_backup_retains_only_the_newest_dumps(tmp_path, monkeypatch) -> None:
    """Bound the dump series without touching a SQLite snapshot series beside it."""
    monkeypatch.setenv("PATH", f"{_fake_pg_dump(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    (backup_dir / "memory-pg-20200101T000000Z.dump").write_text("old")
    (backup_dir / "memory-20200101T000000Z.sqlite3").write_text("sqlite")

    result = create_and_prune_postgres_backup(DSN, backup_dir, max_snapshots=1, now=1_700_000_000.0)

    assert result.backup_path.exists()
    assert [path.name for path in result.pruned_paths] == ["memory-pg-20200101T000000Z.dump"]
    assert (backup_dir / "memory-20200101T000000Z.sqlite3").exists()
