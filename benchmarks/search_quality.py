"""Run the versioned search-quality benchmark against a scratch Postgres database.

The benchmark seeds its own records, so --postgres-dsn must name a scratch
database rather than the configured mcp-memory store.
"""

from __future__ import annotations

import argparse
import json

from search_quality.runner import run_in_process

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager


def main() -> None:
    """Print deterministic search-quality metrics as JSON."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--postgres-dsn",
        required=True,
        help="DSN of a scratch Postgres database the benchmark may seed",
    )
    args = parser.parse_args()
    config = PostgresStorageConfig(dsn=args.postgres_dsn)
    ensure_postgres_schema(config)
    with PostgresConnectionManager(config) as manager:
        metrics = run_in_process(connection_manager=manager)
        print(json.dumps(metrics.to_mapping(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
