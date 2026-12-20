from __future__ import annotations

import pytest

from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue


class TestClaimingOrderAndEpochs:
    def test_postgres_task_queue_enqueue_and_claim_order(self, postgres_manager: PostgresConnectionManager) -> None:
        """Claims pick the earliest available task and leave not-yet-available tasks pending."""
        queue = PostgresTaskQueue(postgres_manager)

        late = queue.enqueue(
            "late-task",
            priority=50,
            available_at=20.0,
            task_id="late-task",
        )
        early = queue.enqueue(
            "early-task",
            data={"kind": "ingest"},
            workspace_id="workspace-a",
            priority=10,
            available_at=10.0,
            task_id="early-task",
        )

        claimed = queue.claim_next(now=15.0)

        assert claimed is not None
        assert claimed.id == early.id
        assert claimed.task_name == "early-task"
        assert claimed.data == {"kind": "ingest"}
        assert claimed.workspace_id == "workspace-a"
        assert claimed.status == "running"
        assert claimed.execution_epoch == 1
        assert claimed.claimed_at == 15.0
        assert queue.claim_next(now=15.0) is None

        untouched = queue.get_task(late.id)
        assert untouched.status == "pending"
        assert untouched.execution_epoch == 0
        assert untouched.available_at == 20.0

    def test_postgres_task_queue_rejects_stale_execution_epoch_updates(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Updates carrying an execution epoch from a superseded claim are rejected."""
        queue = PostgresTaskQueue(postgres_manager)
        task = queue.enqueue("stale-epoch-task", task_id="stale-epoch-task", available_at=0.0, max_retries=3)

        first_claim = queue.claim_next(now=1.0)
        assert first_claim is not None
        queue.fail(
            task.id,
            "retry me",
            failed_at=2.0,
            retry_delay_seconds=0.0,
            execution_epoch=first_claim.execution_epoch,
        )

        second_claim = queue.claim_next(now=3.0)
        assert second_claim is not None
        assert second_claim.execution_epoch == 2

        with pytest.raises(ValueError, match="execution epoch 1"):
            queue.touch_running_task(task.id, updated_at=4.0, execution_epoch=1)

        with pytest.raises(ValueError, match="execution epoch 1"):
            queue.complete(task.id, completed_at=5.0, execution_epoch=1)

        running = queue.get_task(task.id)
        assert running.status == "running"
        assert running.execution_epoch == 2

    def test_postgres_task_queue_claim_next_can_filter_by_workspace(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A workspace-scoped claim ignores ready tasks belonging to other workspaces."""
        queue = PostgresTaskQueue(postgres_manager)

        task_a = queue.enqueue(
            "workspace-a-task",
            workspace_id="workspace-a",
            available_at=0.0,
            task_id="workspace-a-task",
        )
        task_b = queue.enqueue(
            "workspace-b-task",
            workspace_id="workspace-b",
            available_at=0.0,
            task_id="workspace-b-task",
        )

        claimed = queue.claim_next(now=1.0, workspace_id="workspace-a")

        assert claimed is not None
        assert claimed.id == task_a.id
        assert queue.get_task(task_b.id).status == "pending"
