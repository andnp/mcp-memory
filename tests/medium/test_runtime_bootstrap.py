from __future__ import annotations

from pathlib import Path

import pytest

from mcp_memory.config import Config, PostgresStorageConfig, StorageConfig
from mcp_memory.mcp.runtime import GlobalDaemonBootstrapSpec, create_runtime_from_spec

pytestmark = pytest.mark.medium


def test_create_runtime_from_spec_supports_global_daemon_context_without_workspace_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    postgres_storage_config: PostgresStorageConfig,
) -> None:
    """A global daemon runtime bootstraps on Postgres with no workspace id."""
    memory_path = tmp_path / "memories"
    (memory_path / "indices").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MCP_MEMORY_TEST_MODE", "1")

    runtime = create_runtime_from_spec(
        GlobalDaemonBootstrapSpec(
            memory_path=memory_path,
            config=Config(storage=StorageConfig(postgres=postgres_storage_config)),
            lock_path=tmp_path / "daemon.lock",
        )
    )
    try:
        assert runtime.workspace_id is None
        assert runtime.db_manager is not None
        assert runtime.provider_usage is not None
        assert runtime.runtime_logs is not None
        assert runtime.task_execution_attempts is not None
    finally:
        runtime.close()
