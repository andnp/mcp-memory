from __future__ import annotations

import pytest

from mcp_memory.core.maintenance_idle import drain_legacy_cleanup_tasks
from mcp_memory.core.task_handlers import (
    CURATOR_TASK_NAME,
    FACT_CHECKER_TASK_NAME,
    PROJECT_MANAGER_TASK_NAME,
)
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue
from tests.support.postgres_queries import execute_postgres

pytestmark = pytest.mark.medium


def test_drain_legacy_cleanup_tasks_merges_multiple_rows_across_workspaces(
    postgres_manager: PostgresConnectionManager,
) -> None:
    queue = PostgresTaskQueue(postgres_manager)

    task_specs = [
        ("legacy-project-manager-a", PROJECT_MANAGER_TASK_NAME, "workspace-a", "pending"),
        ("legacy-project-manager-b", PROJECT_MANAGER_TASK_NAME, "workspace-b", "pending"),
        ("legacy-fact-checker", FACT_CHECKER_TASK_NAME, "workspace-c", "running"),
    ]

    for task_id, task_name, workspace_id, status in task_specs:
        task = queue.enqueue(
            task_name,
            workspace_id=workspace_id,
            data={"workspace_id": workspace_id, "trigger": "recurring_follow_up"},
            available_at=0.0,
            task_id=task_id,
        )
        if status == "running":
            execute_postgres(
                postgres_manager,
                "UPDATE tasks SET status = 'running', started_at = 10.0, claimed_at = 10.0 WHERE id = %s",
                (task.id,),
            )

    drained = drain_legacy_cleanup_tasks(queue, now=200.0)
    canonical = queue.find_open_task(CURATOR_TASK_NAME, None)

    assert sorted(item.task_name for item in drained) == [
        FACT_CHECKER_TASK_NAME,
        PROJECT_MANAGER_TASK_NAME,
        PROJECT_MANAGER_TASK_NAME,
    ]
    assert all(item.status == "cancelled" for item in drained)
    assert queue.list_open_tasks_any_workspace(PROJECT_MANAGER_TASK_NAME) == []
    assert queue.list_open_tasks_any_workspace(FACT_CHECKER_TASK_NAME) == []
    assert canonical is not None
    assert canonical.data["trigger"] == "legacy_cleanup_migration"
    assert [source["task_id"] for source in canonical.data["migration_sources"]] == [
        "legacy-project-manager-a",
        "legacy-project-manager-b",
        "legacy-fact-checker",
    ]
    assert [run.task_name for run in queue.list_task_runs(task_name=PROJECT_MANAGER_TASK_NAME)] == [
        PROJECT_MANAGER_TASK_NAME,
        PROJECT_MANAGER_TASK_NAME,
    ]
    assert [run.task_name for run in queue.list_task_runs(task_name=FACT_CHECKER_TASK_NAME)] == [
        FACT_CHECKER_TASK_NAME,
    ]
