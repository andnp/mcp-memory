from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium

_CALLERS = 4


def test_concurrent_unique_enqueues_create_exactly_one_open_task(postgres_manager: PostgresConnectionManager) -> None:
    """Concurrent callers for one recurring name must share a single open task.

    The open-task check and insert run under one advisory lock, so no caller
    can observe an empty slot while another caller is inserting into it.
    """
    queue = PostgresTaskQueue(postgres_manager)
    start = threading.Barrier(_CALLERS)

    def enqueue_once() -> tuple[str, bool]:
        start.wait()
        task, created = queue.enqueue_unique("unique-enqueue-probe", {"trigger": "probe"}, None, 100, 3, None)
        return task.id, created

    with ThreadPoolExecutor(max_workers=_CALLERS) as pool:
        results = list(pool.map(lambda _: enqueue_once(), range(_CALLERS)))

    assert len({task_id for task_id, _ in results}) == 1
    assert sum(1 for _, created in results if created) == 1
    assert len(queue.list_open_tasks_any_workspace("unique-enqueue-probe")) == 1
