from __future__ import annotations

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.task_handlers.workspace_resolution import resolve_task_workspace_id as _resolve_workspace_id
from mcp_memory.core.tasks import (
    TaskRecord,
)

pytestmark = pytest.mark.small


def test_maintenance_task_workspace_resolution_falls_back_to_task_record_field() -> None:
    task = TaskRecord(
        id="scoped-task",
        task_name="memory-curator",
        data={},
        workspace_id="workspace-a",
        status="pending",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=1.0,
        updated_at=1.0,
        available_at=1.0,
        claimed_at=None,
        started_at=None,
        completed_at=None,
        last_error=None,
    )

    assert _resolve_workspace_id(ApplicationContext(), task) == "workspace-a"


def test_maintenance_task_workspace_resolution_prefers_task_data_override() -> None:
    task = TaskRecord(
        id="scoped-task-override",
        task_name="memory-curator",
        data={"workspace_id": "workspace-b"},
        workspace_id="workspace-a",
        status="pending",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=1.0,
        updated_at=1.0,
        available_at=1.0,
        claimed_at=None,
        started_at=None,
        completed_at=None,
        last_error=None,
    )

    assert _resolve_workspace_id(ApplicationContext(), task) == "workspace-b"
