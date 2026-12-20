from __future__ import annotations

import pytest

from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_runtime_log_store import PostgresRuntimeLogRepository

pytestmark = pytest.mark.medium


def test_postgres_runtime_log_queries_default_to_all_workspaces(postgres_storage_config) -> None:
    """Default log listing returns entries from every workspace, newest first."""
    ensure_postgres_schema(postgres_storage_config)

    with PostgresConnectionManager(postgres_storage_config) as manager:
        repository_a = PostgresRuntimeLogRepository(manager, workspace_id="workspace-a")
        repository_b = PostgresRuntimeLogRepository(manager, workspace_id="workspace-b")
        repository_a.write_log(
            source="daemon",
            logger_name="mcp_memory.a",
            level="INFO",
            message="workspace a",
            created_at=10.0,
            data={},
        )
        repository_b.write_log(
            source="daemon",
            logger_name="mcp_memory.b",
            level="INFO",
            message="workspace b",
            created_at=11.0,
            data={},
        )

        repository_a.flush()
        repository_b.flush()
        records = repository_a.list_logs(limit=10)
        assert [record.message for record in records] == ["workspace b", "workspace a"]
