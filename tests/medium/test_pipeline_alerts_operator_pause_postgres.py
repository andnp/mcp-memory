from __future__ import annotations

import pytest

from mcp_memory.core.task_handlers import CURATOR_TASK_NAME
from mcp_memory.management.pipeline_alerts import PIPELINE_ALERT_GRACE_SECONDS, collect_pipeline_alerts
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium

MISSING_CURATOR_ALERT = f"recurring_task_missing:{CURATOR_TASK_NAME}"


def _collect_keys(
    queue: PostgresTaskQueue,
    journal: PostgresSystem1Journal,
    *,
    now: float,
) -> set[str]:
    alerts = collect_pipeline_alerts(journal=journal, task_queue=queue, db_manager=None, now=now)
    return {alert.key for alert in alerts}


class TestOperatorPausedAgentAlerts:
    def test_paused_agent_with_no_open_run_raises_no_missing_run_alert(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """An operator-paused agent with no run is intentional, so it is not reported as missing."""
        queue = PostgresTaskQueue(postgres_manager)
        journal = PostgresSystem1Journal(postgres_manager)
        task = queue.enqueue(CURATOR_TASK_NAME, available_at=0.0, task_id="curator-run")
        claimed = queue.claim_next(now=1.0)
        assert claimed is not None and claimed.id == task.id
        queue.complete(task.id, completed_at=1.0, execution_epoch=claimed.execution_epoch)
        queue.pause_agent(CURATOR_TASK_NAME)

        keys = _collect_keys(queue, journal, now=1.0 + PIPELINE_ALERT_GRACE_SECONDS + 60.0)

        assert MISSING_CURATOR_ALERT not in keys

    def test_missing_run_alert_returns_after_resume(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Resuming an agent that still has no run reports the missing run again."""
        queue = PostgresTaskQueue(postgres_manager)
        journal = PostgresSystem1Journal(postgres_manager)
        task = queue.enqueue(CURATOR_TASK_NAME, available_at=0.0, task_id="curator-run")
        claimed = queue.claim_next(now=1.0)
        assert claimed is not None and claimed.id == task.id
        queue.complete(task.id, completed_at=1.0, execution_epoch=claimed.execution_epoch)
        queue.pause_agent(CURATOR_TASK_NAME)
        later = 1.0 + PIPELINE_ALERT_GRACE_SECONDS + 60.0
        assert MISSING_CURATOR_ALERT not in _collect_keys(queue, journal, now=later)

        queue.resume_agent(CURATOR_TASK_NAME)

        assert MISSING_CURATOR_ALERT in _collect_keys(queue, journal, now=later)
