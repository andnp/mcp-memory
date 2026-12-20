"""Command-line guard for the search-quality benchmark's scratch database."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import tomlkit

from mcp_memory.config import ensure_default_config_exists, resolve_default_config_path

pytestmark = pytest.mark.small

_SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "search_quality.py"


def _configure_postgres_dsn(dsn: str) -> None:
    config_path = ensure_default_config_exists(resolve_default_config_path())
    document = tomlkit.parse(config_path.read_text(encoding="utf-8"))
    storage_table = document.setdefault("storage", tomlkit.table())
    postgres_table = storage_table.setdefault("postgres", tomlkit.table())
    postgres_table["dsn"] = dsn
    config_path.write_text(tomlkit.dumps(document), encoding="utf-8")


@pytest.mark.parametrize(
    "requested_dsn",
    [
        "postgresql://user:secret@127.0.0.1:1/live_store",
        "postgresql://other@localhost:1/live_store?sslmode=disable",
        "host=localhost port=1 dbname=live_store user=other",
    ],
    ids=["same-dsn", "equivalent-url", "equivalent-keywords"],
)
def test_cli_refuses_to_seed_the_configured_store(requested_dsn: str) -> None:
    """Exit non-zero before connecting when the DSN targets the live configured store.

    The benchmark seeds records, so pointing it at the configured store would
    write benchmark data into the live database, however the DSN is spelled.
    """
    configured_dsn = "postgresql://user:secret@127.0.0.1:1/live_store"
    _configure_postgres_dsn(configured_dsn)

    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--postgres-dsn", requested_dsn],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 2
    assert "names the configured mcp-memory store" in result.stderr
