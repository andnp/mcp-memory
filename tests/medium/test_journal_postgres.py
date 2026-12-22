from __future__ import annotations

import pytest

from mcp_memory.core.ports.journal import RepeatedClaimSummary
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue

pytestmark = pytest.mark.medium


def test_system1_journal_release_orphaned_claims_only_releases_non_running_tasks(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Orphaned claims are released only when their claiming task is no longer running."""
    queue = PostgresTaskQueue(postgres_manager)
    journal = PostgresSystem1Journal(postgres_manager)

    running_task = queue.enqueue("ingest-system1", available_at=0.0, task_id="running-ingest")
    orphaned_task = queue.enqueue("ingest-system1", available_at=0.0, task_id="orphaned-ingest")
    assert queue.claim_next(now=1.0) is not None
    assert queue.claim_next(now=2.0) is not None
    queue.fail_permanently(orphaned_task.id, "boom", failed_at=3.0)

    running_entry = journal.record("claimed by running task", workspace_id="workspace-a")
    orphaned_entry = journal.record("claimed by failed task", workspace_id="workspace-a")
    journal.claim_pending(task_id=running_task.id, limit=1, workspace_id="workspace-a", claimed_at=4.0)
    journal.claim_pending(task_id=orphaned_task.id, limit=1, workspace_id="workspace-a", claimed_at=5.0)

    released_ids = journal.release_orphaned_claims()

    assert released_ids == [orphaned_entry.id]
    assert [entry.id for entry in journal.get_pending(workspace_id="workspace-a")] == [orphaned_entry.id]
    assert journal.count_by_status(workspace_id="workspace-a") == {"claimed": 1, "pending": 1}
    assert running_entry.id not in released_ids


def test_system1_journal_counts_each_claim_across_releases(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Every claim increments the thought's count, and releasing a claim does not reset it."""
    journal = PostgresSystem1Journal(postgres_manager)
    entry = journal.record("thought returned to pending twice", workspace_id="workspace-a")

    for claimed_at in (1.0, 2.0):
        journal.claim_pending(task_id="claiming-ingest", limit=1, workspace_id="workspace-a", claimed_at=claimed_at)
        journal.release_claims("claiming-ingest")

    rows: list[tuple[object, ...]] = []
    with postgres_manager.open_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT claim_count FROM system1_journal WHERE id = %s", (entry.id,))
            rows = cursor.fetchall()
    assert rows == [(2,)]


def test_system1_journal_summarizes_only_pending_thoughts_claimed_past_limit(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Only pending thoughts claimed more than the limit count; a thought at the limit or already consumed does not."""
    journal = PostgresSystem1Journal(postgres_manager)
    looping = journal.record("claimed four times and returned", workspace_id="workspace-loop")
    at_limit = journal.record("claimed three times and returned", workspace_id="workspace-limit")
    consumed = journal.record("claimed four times then processed", workspace_id="workspace-consumed")

    for claimed_at in (1.0, 2.0, 3.0, 4.0):
        journal.claim_pending(task_id="loop-ingest", limit=1, workspace_id="workspace-loop", claimed_at=claimed_at)
        journal.release_claims("loop-ingest")
    for claimed_at in (1.0, 2.0, 3.0):
        journal.claim_pending(task_id="limit-ingest", limit=1, workspace_id="workspace-limit", claimed_at=claimed_at)
        journal.release_claims("limit-ingest")
    for claimed_at in (1.0, 2.0, 3.0):
        journal.claim_pending(
            task_id="consumed-ingest", limit=1, workspace_id="workspace-consumed", claimed_at=claimed_at
        )
        journal.release_claims("consumed-ingest")
    journal.claim_pending(task_id="consumed-ingest", limit=1, workspace_id="workspace-consumed", claimed_at=4.0)
    journal.mark_processed([consumed.id])

    summary = journal.summarize_repeated_claims(min_claim_count=3)

    assert summary == RepeatedClaimSummary(count=1, highest_claim_count=4)
    assert [entry.id for entry in journal.get_pending(workspace_id="workspace-loop")] == [looping.id]
    assert [entry.id for entry in journal.get_pending(workspace_id="workspace-limit")] == [at_limit.id]
