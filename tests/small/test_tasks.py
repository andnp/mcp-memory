from __future__ import annotations

import sqlite3
import threading
import time

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.task_handlers.maintenance_housekeeping import _resolve_workspace_id
from mcp_memory.core.tasks import (
    TaskRecord,
)
from mcp_memory.storage.sqlite_task_queue import (
    SQLiteTaskQueue,
)
from mcp_memory.utils.sqlite_timeouts import SQLITE_BUSY_TIMEOUT_MILLISECONDS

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


def test_database_manager_waits_for_short_write_lock_release(db_manager) -> None:
    queue = SQLiteTaskQueue(db_manager)
    locker = sqlite3.connect(str(db_manager.db_path), check_same_thread=False, timeout=0.01)
    locker.execute("PRAGMA journal_mode=WAL;")
    locker.execute("BEGIN IMMEDIATE")

    def release_lock() -> None:
        time.sleep(0.1)
        locker.commit()
        locker.close()

    releaser = threading.Thread(target=release_lock)
    releaser.start()
    started_at = time.perf_counter()
    try:
        task = queue.enqueue("delayed-write", task_id="delayed-write")
    finally:
        releaser.join()
    elapsed_seconds = time.perf_counter() - started_at

    assert task.id == "delayed-write"
    assert elapsed_seconds >= 0.08
    assert elapsed_seconds < (SQLITE_BUSY_TIMEOUT_MILLISECONDS / 1000.0)

