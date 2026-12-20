"""Run the versioned search-quality benchmark against a scratch Postgres database.

The benchmark seeds its own records, so --postgres-dsn must name a scratch
database rather than the configured mcp-memory store.
"""

from __future__ import annotations

import argparse
import json

from psycopg.conninfo import conninfo_to_dict
from search_quality.runner import run_in_process

from mcp_memory.config import PostgresStorageConfig, load_config
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager

_LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1"})


def _database_target(dsn: str) -> tuple[str, str, str]:
    """Return the (host, port, database) a DSN connects to, whatever its spelling."""
    params = conninfo_to_dict(dsn)
    host = str(params.get("host") or "")
    if host in _LOCAL_HOSTS or host.startswith("/"):
        host = "local"
    database = str(params.get("dbname") or params.get("user") or "")
    return host, str(params.get("port") or "5432"), database


def main(argv: list[str] | None = None) -> None:
    """Print deterministic search-quality metrics as JSON."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--postgres-dsn",
        required=True,
        help="DSN of a scratch Postgres database the benchmark may seed",
    )
    args = parser.parse_args(argv)
    if _database_target(args.postgres_dsn) == _database_target(load_config().storage.postgres.dsn):
        parser.error("--postgres-dsn names the configured mcp-memory store; use a scratch database")
    config = PostgresStorageConfig(dsn=args.postgres_dsn)
    ensure_postgres_schema(config)
    with PostgresConnectionManager(config) as manager:
        metrics = run_in_process(connection_manager=manager)
        print(json.dumps(metrics.to_mapping(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
