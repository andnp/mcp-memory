from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.ingest_provenance import build_ingest_created_metadata
from mcp_memory.core.task_handlers.ingest import handle_ingest_system1_task
from mcp_memory.core.tasks import TaskRecord
from mcp_memory.management.pipeline_alerts import claim_loop_alert
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.support.postgres_queries import query_postgres

pytestmark = [pytest.mark.medium, pytest.mark.asyncio]

WORKSPACE_ID = "workspace-a"


class _Search:
    """Offers every active memory, recording which thread asked."""

    def __init__(self, repository: PostgresRelationalMemoryRepository) -> None:
        self._repository = repository
        self.threads: set[int] = set()

    def search_memories(
        self,
        query: str,
        *,
        limit: int,
        ranking_workspace_id: str | None,
        status: str,
        side_effect_free: bool,
    ):
        self.threads.add(threading.get_ident())
        ids = self._repository.search_keyword_memory_ids("retries", limit=limit)
        return [SimpleNamespace(memory_id=memory_id) for memory_id in ids]


class _Provider:
    def __init__(self, decide: Callable[[list[int], list[str]], Sequence[Mapping[str, object]]]) -> None:
        self._decide = decide
        self.calls = 0

    async def ask_json(self, prompt: str):
        self.calls += 1
        thoughts = json.loads(prompt.split("\nTHOUGHTS:\n")[1].split("\n")[0])
        candidates = json.loads(prompt.split("\nCANDIDATES:\n")[1].split("\n")[0])
        ids = [item["entry_id"] for item in thoughts]
        return {"decisions": self._decide(ids, [item["memory_ref"] for item in candidates])}


def _ignore_all(ids: list[int], refs: list[str]):
    return [{"action": "ignore", "entry_ids": ids, "reason": "status only"}]


def _silent(ids: list[int], refs: list[str]):
    return []


class _Ingest:
    def __init__(self, postgres_manager) -> None:
        self.journal = PostgresSystem1Journal(postgres_manager)
        self.repository = PostgresRelationalMemoryRepository(postgres_manager)
        self.search = _Search(self.repository)

    def record(self, *contents: str) -> list[int]:
        return [self.journal.record(content, workspace_id=WORKSPACE_ID).id for content in contents]

    async def run(self, provider: object, **data: object):
        ctx = SimpleNamespace(
            config=None,
            journal=self.journal,
            repository=self.repository,
            relational_search=self.search,
            workspace_id=WORKSPACE_ID,
            task_queue=None,
        )
        task = SimpleNamespace(id="ingest-task-1", workspace_id=WORKSPACE_ID, execution_epoch=1, data=data)
        return await handle_ingest_system1_task(cast(ApplicationContext, ctx), cast(TaskRecord, task), provider)

    def pending(self) -> int:
        return self.journal.count_by_status(workspace_id=WORKSPACE_ID).get("pending", 0)

    def memory_count(self) -> int:
        return len(self.repository.search_keyword_memory_ids("retries", limit=50))


@pytest.fixture
def ingest(postgres_manager) -> _Ingest:
    return _Ingest(postgres_manager)


async def test_missing_provider_leaves_thoughts_unclaimed(ingest: _Ingest) -> None:
    """
    With no provider the run claims nothing.
    """
    ingest.record("first raw thought")

    result = await ingest.run(None)

    assert result["reason"] == "no_provider"
    assert ingest.pending() == 1
    assert ingest.journal.summarize_repeated_claims(min_claim_count=0).count == 0


@pytest.mark.parametrize("error", [RuntimeError("provider unavailable"), asyncio.CancelledError()])
async def test_failed_decision_call_releases_every_claim(ingest: _Ingest, error: BaseException) -> None:
    """
    A provider failure or cancellation surfaces to the worker and loses no thought.
    """
    ingest.record("retries thought one", "retries thought two")

    class _Failing:
        async def ask_json(self, prompt: str):
            raise error

    with pytest.raises(type(error)):
        await ingest.run(_Failing())

    assert ingest.pending() == 2
    assert ingest.memory_count() == 0


async def test_each_verdict_is_applied_and_reported(ingest: _Ingest) -> None:
    """
    Terminal verdicts consume their thoughts; anything unusable stays pending with its reason.
    """
    target = ingest.repository.create_memory(
        title="Retries policy",
        content="Retries stop after three attempts.",
        workspace_ids=[WORKSPACE_ID],
    )
    assert target is not None
    quote = "Retries stop after three attempts."
    ids = ingest.record("retries one", "retries two", "retries three", "retries four", "retries five")

    def decide(claimed: list[int], refs: list[str]):
        return [
            {"action": "ignore", "entry_ids": [claimed[0]], "reason": "status only"},
            {"action": "match", "entry_ids": [claimed[1]], "memory_ref": refs[0], "reason": "same", "quote": quote},
            {"action": "append", "entry_ids": [claimed[2]], "memory_ref": refs[0], "content": "Backoff doubles."},
            {
                "action": "create",
                "entry_ids": [claimed[3]],
                "title": "Retries are logged",
                "summary": "Each of the retries is logged.",
                "content": "Each of the retries writes one log line.",
                "tags": ["retry"],
                "memory_type": "fact",
            },
        ]

    result = await ingest.run(_Provider(decide))

    dispositions = {item["entry_id"]: item for item in result["entry_dispositions"]}
    assert [dispositions[entry_id]["disposition"] for entry_id in ids] == [
        "ignored",
        "matched_existing",
        "appended",
        "created",
        "released_unhandled",
    ]
    assert dispositions[ids[1]]["quote"] == quote
    assert dispositions[ids[4]]["reason"] == "no decision returned"
    assert result["recoverable_entry_ids"] == ids[:4]
    assert result["released_entry_ids"] == ids[4:]
    assert result["appended_memory_ids"] == [target.id]
    assert result["created_memory_ids"] == [dispositions[ids[3]]["memory_id"]]
    assert (result["mutations"], result["meaningful_actions"], result["batches_processed"]) == (2, 2, 1)
    assert result["pending_remaining"] == 1
    assert threading.get_ident() not in ingest.search.threads


async def test_successive_runs_leave_each_thought_in_its_journal_state(ingest: _Ingest, postgres_manager) -> None:
    """
    Across successive runs, only thoughts with an applied verdict leave the queue.
    """
    target = ingest.repository.create_memory(
        title="Retries policy",
        content="Retries stop after three attempts.",
        workspace_ids=[WORKSPACE_ID],
    )
    assert target is not None

    async def step(thought: str, **decision: object):
        ingest.record(thought)

        def decide(ids: list[int], refs: list[str]):
            target_ref = {"memory_ref": refs[0]} if decision["action"] in {"append", "match"} else {}
            return [{"entry_ids": ids, **target_ref, **decision}]

        return await ingest.run(_Provider(decide))

    await step(
        "backoff logging",
        action="create",
        title="Backoff is logged",
        summary="Each backoff is logged.",
        content="Each backoff writes one log line.",
        tags=["backoff"],
        memory_type="fact",
    )
    await step("retries jitter", action="append", content="Jitter is added.")
    await step("retries limit", action="match", reason="same", quote="stop after three attempts.")
    await step("ran the tests", action="ignore", reason="status only")
    rejected = await step(
        "retries budget", action="match", reason="same", quote="a quote the memory never held"
    )
    ingest.record("retries timeout")

    class _Failing:
        async def ask_json(self, prompt: str):
            raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError):
        await ingest.run(_Failing())

    assert "quote" in rejected["entry_dispositions"][0]["reason"]
    rows = query_postgres(postgres_manager, "SELECT content, status, claim_count FROM system1_journal ORDER BY id")
    assert rows == [
        ("backoff logging", "recoverable", 1),
        ("retries jitter", "recoverable", 1),
        ("retries limit", "recoverable", 1),
        ("ran the tests", "recoverable", 1),
        ("retries budget", "pending", 2),
        ("retries timeout", "pending", 1),
    ]


async def test_thought_written_before_a_crash_is_not_written_again(ingest: _Ingest) -> None:
    """
    Lineage on a memory finalizes its thought without asking the provider.
    """
    [entry_id] = ingest.record("retries thought")
    written = ingest.repository.create_memory(
        title="Retries policy",
        content="Retries stop after three attempts.",
        workspace_ids=[WORKSPACE_ID],
        metadata=build_ingest_created_metadata(task_id="crashed", entry_ids=[entry_id]),
    )
    assert written is not None
    provider = _Provider(_ignore_all)

    result = await ingest.run(provider)

    assert provider.calls == 0
    assert result["recoverable_entry_ids"] == [entry_id]
    assert result["matched_memory_ids"] == [written.id]
    assert result["mutations"] == 0
    assert ingest.memory_count() == 1


async def test_thoughts_over_the_prompt_budget_return_to_the_queue(ingest: _Ingest) -> None:
    """
    A batch too large for one prompt consumes its head and releases the rest.
    """
    ids = ingest.record("x" * 40_000, "y" * 40_000)

    result = await ingest.run(_Provider(_ignore_all))

    assert result["recoverable_entry_ids"] == ids[:1]
    assert result["released_entry_ids"] == ids[1:]
    assert result["pending_remaining"] == 1


async def test_backlog_continues_only_while_thoughts_are_consumed(ingest: _Ingest) -> None:
    """
    Several batches run while verdicts arrive; an unproductive batch ends the run.
    """
    ingest.record("retries one", "retries two", "retries three")
    productive, silent = _Provider(_ignore_all), _Provider(_silent)

    unproductive = await ingest.run(silent, batch_size=1, max_batches_per_run=5)
    finished = await ingest.run(productive, batch_size=1, max_batches_per_run=5)

    assert (silent.calls, unproductive["recoverable_entry_ids"]) == (1, [])
    assert (productive.calls, finished["batches_processed"], finished["pending_remaining"]) == (3, 3, 0)


async def test_repeatedly_rejected_thought_raises_the_claim_loop_alert(ingest: _Ingest) -> None:
    """
    A thought no run can file must become visible instead of cycling silently.
    """
    ingest.record("retries thought nobody decides")
    provider = _Provider(_silent)
    for _ in range(3):
        await ingest.run(provider)
    assert claim_loop_alert(ingest.journal.summarize_repeated_claims(min_claim_count=3)) is None

    await ingest.run(provider)

    alert = claim_loop_alert(ingest.journal.summarize_repeated_claims(min_claim_count=3))
    assert alert is not None
    assert "claimed more than 3 times" in alert.message


async def test_memory_older_than_the_thought_does_not_count_as_written(ingest: _Ingest) -> None:
    """
    A reused journal id must not consume a new thought.
    """
    [entry_id] = ingest.record("retries thought")
    ingest.repository.create_memory(
        title="Retries policy",
        content="Retries stop after three attempts.",
        workspace_ids=[WORKSPACE_ID],
        metadata=build_ingest_created_metadata(task_id="old", entry_ids=[entry_id]),
        updated_at="2020-01-01T00:00:00+00:00",
    )
    provider = _Provider(_ignore_all)

    await ingest.run(provider)

    assert provider.calls == 1
