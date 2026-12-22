from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from mcp_memory.core.task_handlers.ingest import handle_ingest_system1_task
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from tests.support.postgres_queries import query_postgres

pytestmark = [pytest.mark.medium, pytest.mark.asyncio]

WORKSPACE_ID = "workspace-a"


class _Repository:
    def __init__(self) -> None:
        self.created: list[str] = []

    def create_memory(self, *, title: str, **_: Any) -> SimpleNamespace:
        self.created.append(title)
        return SimpleNamespace(id=f"memory-{len(self.created)}", title=title)


class _ToolDispatch:
    def available_tools(self) -> dict[str, Any]:
        return {}


class _SilentProvider:
    def ask(self, prompt: str) -> str:
        return "I have no structured actions to return."


class _FailingProvider:
    def ask(self, prompt: str) -> str:
        raise RuntimeError("provider unavailable")


def _context(journal: PostgresSystem1Journal) -> tuple[SimpleNamespace, _Repository]:
    repository = _Repository()
    ctx = SimpleNamespace(
        config=None,
        journal=journal,
        repository=repository,
        tool_dispatch=_ToolDispatch(),
        workspace_id=WORKSPACE_ID,
    )
    return ctx, repository


def _task() -> SimpleNamespace:
    return SimpleNamespace(id="ingest-task-1", workspace_id=WORKSPACE_ID, execution_epoch=1, data={})


def _claim_count(manager: PostgresConnectionManager) -> int:
    rows = query_postgres(manager, "SELECT COALESCE(SUM(claim_count), 0) FROM system1_journal")
    return int(cast(int, rows[0][0]))


class TestThoughtsStayPendingWithoutUsableAnalysis:
    """Thoughts are never turned into memories by a fallback when analysis cannot run or yields nothing."""

    async def test_missing_provider_leaves_thoughts_pending_and_unclaimed(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """With no provider configured, the run claims nothing and writes no memory."""
        journal = PostgresSystem1Journal(postgres_manager)
        journal.record("first raw thought", workspace_id=WORKSPACE_ID)
        journal.record("second raw thought", workspace_id=WORKSPACE_ID)
        ctx, repository = _context(journal)
        claims_before = _claim_count(postgres_manager)

        result = await handle_ingest_system1_task(cast(Any, ctx), cast(Any, _task()), None)

        assert result["reason"] == "no_provider"
        assert repository.created == []
        assert journal.count_by_status(workspace_id=WORKSPACE_ID) == {"pending": 2}
        assert _claim_count(postgres_manager) == claims_before

    async def test_raising_provider_releases_thoughts_back_to_pending(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """A provider failure releases the claimed thoughts instead of storing them as memories."""
        journal = PostgresSystem1Journal(postgres_manager)
        journal.record("thought that survives a failure", workspace_id=WORKSPACE_ID)
        ctx, repository = _context(journal)

        result = await handle_ingest_system1_task(cast(Any, ctx), cast(Any, _task()), _FailingProvider())

        assert repository.created == []
        assert journal.count_by_status(workspace_id=WORKSPACE_ID) == {"pending": 1}
        assert result["recoverable_entry_ids"] == []

    async def test_provider_without_usable_actions_releases_thoughts(
        self,
        postgres_manager: PostgresConnectionManager,
    ) -> None:
        """Analysis that returns no usable actions leaves every thought pending."""
        journal = PostgresSystem1Journal(postgres_manager)
        journal.record("thought the provider ignores", workspace_id=WORKSPACE_ID)
        ctx, repository = _context(journal)

        result = await handle_ingest_system1_task(cast(Any, ctx), cast(Any, _task()), _SilentProvider())

        assert repository.created == []
        assert journal.count_by_status(workspace_id=WORKSPACE_ID) == {"pending": 1}
        assert result["recoverable_entry_ids"] == []
        assert result["pending_remaining"] == 1


class TestNoBacklogContinuationWithoutConsumedThoughts:
    """A run that consumes nothing reports no recoverable entries, so the worker queues no continuation."""

    @pytest.mark.parametrize(
        "provider",
        [None, _FailingProvider(), _SilentProvider()],
        ids=["missing", "raising", "silent"],
    )
    async def test_unconsumed_run_reports_no_recoverable_entries(
        self,
        postgres_manager: PostgresConnectionManager,
        provider: Any,
    ) -> None:
        """Backlog continuation keys on recoverable entries, which an unconsumed run never reports."""
        journal = PostgresSystem1Journal(postgres_manager)
        for index in range(3):
            journal.record(f"backlog thought {index}", workspace_id=WORKSPACE_ID)
        ctx, _ = _context(journal)

        result = await handle_ingest_system1_task(cast(Any, ctx), cast(Any, _task()), provider)

        assert result.get("recoverable_entry_ids", []) == []
        assert result.get("pending_remaining", 3) == 3
