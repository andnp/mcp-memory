from __future__ import annotations

import pytest

from benchmarks.replay_eval.extract import extract_labels
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


def _insert_event(
    manager,
    *,
    memory_id: str,
    caller_kind: str,
    event_kind: str,
    query_text: str | None,
    result_rank: int | None,
    created_at: float,
) -> None:
    with manager.open_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO memory_tool_events (
                    invocation_id, workspace_id, caller_kind, event_kind, memory_id,
                    query_text, result_rank, result_count, duration_ms, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    f"{caller_kind}-{event_kind}-{created_at}",
                    "workspace-alpha",
                    caller_kind,
                    event_kind,
                    memory_id,
                    query_text,
                    result_rank,
                    1,
                    5.0,
                    created_at,
                ),
            )
            connection.commit()


def test_only_agent_traffic_yields_labels(postgres_manager) -> None:
    """
    A background search that ran after an agent's search must not claim the agent's read,
    and a background read must not become a label.
    """
    memory = PostgresRelationalMemoryRepository(postgres_manager).create_memory(
        title="Ranking note",
        content="How the ranking pipeline orders results.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert memory is not None
    query = "how does ranking work"
    _insert_event(postgres_manager, memory_id=memory.id, caller_kind="external",
                  event_kind="search", query_text=query, result_rank=2, created_at=100.0)
    _insert_event(postgres_manager, memory_id=memory.id, caller_kind="internal",
                  event_kind="search", query_text="curator sweep", result_rank=1, created_at=150.0)
    _insert_event(postgres_manager, memory_id=memory.id, caller_kind="external",
                  event_kind="read", query_text=None, result_rank=None, created_at=160.0)
    _insert_event(postgres_manager, memory_id=memory.id, caller_kind="internal",
                  event_kind="read", query_text=None, result_rank=None, created_at=170.0)

    with postgres_manager.open_connection() as connection:
        with connection.cursor() as cursor:
            result = extract_labels(cursor, since=0.0)

    assert result.skipped == 0
    assert [(label.query, label.logged_rank) for label in result.labels] == [(query, 2)]
