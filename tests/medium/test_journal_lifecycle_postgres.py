from __future__ import annotations

import pytest

from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from tests.support.postgres_queries import query_postgres

pytestmark = pytest.mark.medium


def test_system1_journal_record_and_lifecycle(postgres_manager: PostgresConnectionManager) -> None:
    """Recorded thoughts are trimmed, listed in order, and move through processed and archived states."""
    journal = PostgresSystem1Journal(postgres_manager)
    first = journal.record("  remember to fix imports  ", workspace_id="workspace-a")
    journal.record("write the first pytest suite", workspace_id="workspace-b")

    pending = journal.get_pending()
    assert [entry.content for entry in pending] == [
        "remember to fix imports",
        "write the first pytest suite",
    ]
    assert [entry.workspace_id for entry in pending] == ["workspace-a", "workspace-b"]

    assert journal.mark_processed([first.id]) == 1
    assert journal.mark_archived([first.id]) == 1

    counts = journal.count_by_status()
    assert counts["archived"] == 1
    assert counts["pending"] == 1


def test_system1_journal_rejects_empty_content(postgres_manager: PostgresConnectionManager) -> None:
    """Whitespace-only thoughts are rejected before they reach the journal."""
    journal = PostgresSystem1Journal(postgres_manager)

    with pytest.raises(ValueError, match="cannot be empty"):
        journal.record("   ")


def test_system1_journal_workspace_queries_are_scoped(postgres_manager: PostgresConnectionManager) -> None:
    """Pending lists, counts, and oldest timestamps only consider the requested workspace."""
    journal = PostgresSystem1Journal(postgres_manager)
    first = journal.record("first workspace-a thought", workspace_id="workspace-a")
    journal.record("workspace-b thought", workspace_id="workspace-b")
    second = journal.record("second workspace-a thought", workspace_id="workspace-a")

    workspace_a_pending = journal.get_pending(workspace_id="workspace-a")

    assert [entry.id for entry in workspace_a_pending] == [first.id, second.id]
    assert journal.count_by_status(workspace_id="workspace-a") == {"pending": 2}
    assert journal.get_oldest_pending_timestamp(workspace_id="workspace-a") == first.timestamp


def test_system1_journal_get_latest_thought_timestamp_tracks_most_recent_entry(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """The latest thought timestamp follows the newest entry globally and per workspace, regardless of status."""
    journal = PostgresSystem1Journal(postgres_manager)
    first = journal.record("first thought", workspace_id="workspace-a")
    journal.mark_processed([first.id])
    second = journal.record("second thought", workspace_id="workspace-b")

    assert journal.get_latest_thought_timestamp() == second.timestamp
    assert journal.get_latest_thought_timestamp(workspace_id="workspace-a") == first.timestamp
    assert journal.get_latest_thought_timestamp(workspace_id="workspace-b") == second.timestamp


def test_system1_journal_claims_release_and_delete_are_task_scoped(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Releasing or deleting claims only affects entries claimed by the named task."""
    journal = PostgresSystem1Journal(postgres_manager)
    first = journal.record("first claimed thought", workspace_id="workspace-a")
    second = journal.record("second claimed thought", workspace_id="workspace-a")
    third = journal.record("third pending thought", workspace_id="workspace-a")

    claimed = journal.claim_pending(task_id="ingest-a", limit=2, workspace_id="workspace-a", claimed_at=10.0)

    assert [entry.id for entry in claimed] == [first.id, second.id]
    assert [entry.status for entry in claimed] == ["claimed", "claimed"]
    assert [entry.id for entry in journal.get_pending(workspace_id="workspace-a")] == [third.id]
    assert journal.count_by_status(workspace_id="workspace-a") == {"claimed": 2, "pending": 1}

    released_ids = journal.release_claims("ingest-a")

    assert released_ids == [first.id, second.id]
    assert [entry.id for entry in journal.get_pending(workspace_id="workspace-a")] == [first.id, second.id, third.id]

    claimed_again = journal.claim_pending(task_id="ingest-b", limit=2, workspace_id="workspace-a", claimed_at=11.0)
    deleted_ids = journal.delete_claims("ingest-b")

    assert [entry.id for entry in claimed_again] == [first.id, second.id]
    assert deleted_ids == [first.id, second.id]
    assert [entry.id for entry in journal.get_pending(workspace_id="workspace-a")] == [third.id]


def test_system1_journal_moves_claimed_entries_to_recoverable_and_purges_expired_rows(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Claims moved to recoverable keep their deadline and are purged only once it has passed."""
    journal = PostgresSystem1Journal(postgres_manager)
    first = journal.record("first recoverable thought", workspace_id="workspace-a")
    second = journal.record("second recoverable thought", workspace_id="workspace-a")
    third = journal.record("still pending thought", workspace_id="workspace-a")

    claimed = journal.claim_pending(task_id="ingest-a", limit=2, workspace_id="workspace-a", claimed_at=10.0)
    recoverable_ids = journal.move_claims_to_recoverable("ingest-a", recoverable_until=100.0)

    assert [entry.id for entry in claimed] == [first.id, second.id]
    assert recoverable_ids == [first.id, second.id]
    assert journal.count_by_status(workspace_id="workspace-a") == {"pending": 1, "recoverable": 2}

    rows = query_postgres(
        postgres_manager,
        "SELECT status, claim_task_id, claimed_at, recoverable_until FROM system1_journal WHERE id = %s",
        (first.id,),
    )
    assert rows == [("recoverable", None, None, 100.0)]

    claimed_again = journal.claim_pending(
        task_id="ingest-b",
        limit=10,
        workspace_id="workspace-a",
        claimed_at=11.0,
    )
    assert [entry.id for entry in claimed_again] == [third.id]

    assert journal.purge_expired_recoverable(now=99.0) == []
    assert journal.purge_expired_recoverable(now=100.0) == [first.id, second.id]
    assert journal.count_by_status(workspace_id="workspace-a") == {"claimed": 1}
