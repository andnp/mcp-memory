from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from mcp_memory.core.agent_runtime import build_runtime_task_worker
from mcp_memory.core.curation_identity import record_token
from mcp_memory.core.mutation_restore import RestoreExecutor
from mcp_memory.core.ports.work_items import EXECUTION_LANE_AGENTIC, WORK_FAMILY_MEMORY_CURATION_REVIEW
from mcp_memory.curation_records import CurationRunOutcome, CurationRunState
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.mutation_history import RestoreRequest, RestoreResultStatus
from mcp_memory.storage.postgres_work_item_store import PostgresWorkItemRepository
from tests.support.curator_corpus import CONTENT, curator_stores, new_text, seed_memories
from tests.support.curator_handler import (
    FakeProvider,
    curator_context,
    curator_task,
    keep_all,
    run_curator,
)

pytestmark = pytest.mark.medium

ALPHA, BETA = "Ingest backlog alpha", "Ingest backlog beta"


@pytest.fixture
def stores(postgres_storage_config) -> Iterator[SimpleNamespace]:
    yield from curator_stores(postgres_storage_config)


def _snapshot(stores: SimpleNamespace, records):
    snapshot = []
    for record in records:
        current = stores.repository.get_memory(record.id)
        links = [
            (link.source_id, link.link_type, link.target_id, link.context)
            for direction in ("outgoing", "incoming")
            for link in stores.repository.get_links(record.id, direction=direction)
        ]
        fields = (current.title, current.summary, current.content, sorted(current.tags), current.status)
        snapshot.append((fields, sorted(links)))
    return snapshot


def _restore(stores: SimpleNamespace, event_id: UUID):
    tokens = {
        revision.memory_id: record_token(stores.repository.get_memory(str(revision.memory_id)))
        for revision in stores.history.get_record_revisions(event_id)
    }
    return RestoreExecutor(stores.actions, stores.history, curation_store=stores.curation).execute(
        RestoreRequest(
            target_event_id=event_id,
            expected_record_tokens=tokens,
            reason="undo the curator action",
            idempotency_key=f"restore-{uuid4()}",
        )
    )


def _change_alpha(action: str):
    def decide(offered):
        alpha, beta = offered[ALPHA]["memory_ref"], offered[BETA]["memory_ref"]
        change = {"action": action, "memory_ref": alpha, "reason": "r"}
        if action == "rewrite":
            change |= new_text("rewritten")
        elif action == "merge":
            change |= new_text("merged") | {"source_refs": [beta]}
            return [change]
        elif action == "split":
            change |= {"parts": [new_text("first"), new_text("second")]}
        return [change, {"action": "keep", "memory_ref": beta, "reason": "focused"}]

    return decide


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["rewrite", "merge", "split", "archive"])
async def test_an_applied_action_has_history_under_its_run_and_restores(stores, action: str) -> None:
    """Whatever the curator changes can be traced to its run and put back."""
    records = seed_memories(stores, 2)
    stores.repository.add_link(records[1].id, records[0].id, "SUPPORTS", "kept across a restore")
    before = _snapshot(stores, records)
    task = curator_task()

    result = await run_curator(curator_context(stores), FakeProvider(_change_alpha(action)), task)

    [run] = stores.curation.list_runs()
    events = [event for event in stores.history.list_events(limit=50) if event.curation_run_id == run.run_id]
    assert (run.state, run.outcome, run.task_id) == (
        CurationRunState.TERMINAL,
        CurationRunOutcome.APPLIED,
        UUID(task.id),
    )
    assert (result["mutations"], len(events)) == (1, 1)
    assert _snapshot(stores, records) != before

    assert _restore(stores, events[0].id).status is RestoreResultStatus.APPLIED
    assert _snapshot(stores, records) == before


def _closed_outcome(stores: SimpleNamespace):
    [run] = stores.curation.list_runs()
    assert run.state is CurationRunState.TERMINAL
    return run.outcome


def _rewrite(offered, title: str, **changes: object) -> dict[str, object]:
    return {"action": "rewrite", "memory_ref": offered[title]["memory_ref"], "reason": "r"} | new_text("new") | changes


def _archive_both(offered):
    return [{"action": "archive", "memory_ref": offered[title]["memory_ref"], "reason": "r"} for title in (ALPHA, BETA)]


class FailingActionStore:
    """Fail the chosen write the way a lost database connection would."""

    def __init__(self, actions, *, fail_on: int) -> None:
        self.actions = actions
        self.remaining = fail_on

    def execute_action(self, **arguments):
        self.remaining -= 1
        if not self.remaining:
            raise ConnectionError("database write failed")
        return self.actions.execute_action(**arguments)


class UnusableProvider:
    async def ask_json(self, prompt: str) -> dict[str, object]:
        return {"answer": "I would keep them all."}


class TestTerminalRuns:
    @pytest.mark.asyncio
    async def test_a_kept_group_rests(self, stores) -> None:
        """
        Keeping everything is a no-op, after which there is no anchor to ask about again.
        """
        seed_memories(stores, 2)

        kept = await run_curator(curator_context(stores), FakeProvider(keep_all))
        assert (kept["curation_outcome"], kept["curation_no_op_reason"]) == ("no_op", "all_kept")

        rested = await run_curator(curator_context(stores), FakeProvider(keep_all))

        assert (rested["curation_outcome"], rested["provider_calls_used"]) == ("no_candidates", 0)
        assert [run.outcome for run in stores.curation.list_runs()] == [
            CurationRunOutcome.NO_CANDIDATES,
            CurationRunOutcome.NO_OP,
        ]

    @pytest.mark.asyncio
    async def test_a_sampled_run_reports_how_it_was_selected(self, stores) -> None:
        """
        Reporting reads the selection and campaign fields of every run.
        """
        seed_memories(stores, 2)

        result = await run_curator(curator_context(stores), FakeProvider(keep_all))

        reported = {
            "work_item_family": "memory_curation_review",
            "work_item_execution_lane": "agentic",
            "seed_source": "direct_sampling",
            "seed_record_count": 2,
            "claimed_work_item_count": 0,
            "campaign_key": "structural_review",
            "campaign_origin_family": "memory_curation_review",
            "campaign_family_keys": ["memory_curation_review"],
            "campaign_continuation_supported": True,
            "compatibility_group": "structural_review",
        }
        assert {key: result[key] for key in reported} == reported
        assert result["sampled_memory_ids"] and result["strategy_used"]

    @pytest.mark.asyncio
    async def test_a_provider_error_fails_the_task(self, stores) -> None:
        """
        The error reaches the worker, whose retry policy owns what happens next.
        """
        seed_memories(stores, 2)

        async def fail() -> None:
            raise RuntimeError("provider exploded")

        with pytest.raises(RuntimeError, match="provider exploded"):
            await run_curator(curator_context(stores), FakeProvider(keep_all, during_call=fail))

        assert _closed_outcome(stores) is CurationRunOutcome.PROVIDER_FAILED

    @pytest.mark.asyncio
    async def test_an_unusable_reply_fails_the_task(self, stores) -> None:
        """
        A reply without decisions is not mistaken for a decision to keep everything.
        """
        seed_memories(stores, 2)

        with pytest.raises(ValueError, match="no decisions list"):
            await run_curator(curator_context(stores), UnusableProvider())

        assert _closed_outcome(stores) is CurationRunOutcome.INVALID_PLAN

    @pytest.mark.asyncio
    async def test_rejected_decisions_are_reported_with_their_reasons(self, stores) -> None:
        """
        An operator can see why nothing changed.
        """
        records = seed_memories(stores, 1)

        def shrink(offered):
            return [_rewrite(offered, ALPHA, content="Too short.")]

        result = await run_curator(curator_context(stores), FakeProvider(shrink))

        assert _closed_outcome(stores) is CurationRunOutcome.QUALITY_REJECTED
        assert result["mutations"] == 0
        [rejection] = result["rejections"]
        assert rejection["memory_ids"] == [records[0].id]
        assert "content is shorter" in rejection["reason"]

    @pytest.mark.asyncio
    async def test_one_rejection_leaves_the_other_change_applied(self, stores) -> None:
        """
        A run that skipped a decision is not recorded as fully applied.
        """
        seed_memories(stores, 2)

        def decide(offered):
            return [_rewrite(offered, ALPHA), _rewrite(offered, BETA, content="Too short.")]

        result = await run_curator(curator_context(stores), FakeProvider(decide))

        assert _closed_outcome(stores) is CurationRunOutcome.PARTIALLY_APPLIED
        assert result["mutations"] == 1

    @pytest.mark.asyncio
    async def test_a_group_edited_during_the_call_is_left_alone(self, stores) -> None:
        """
        A decision about text that no longer exists writes nothing.
        """
        records = seed_memories(stores, 1)

        async def edit() -> None:
            stores.repository.update_memory(records[0].id, title="Human edit")

        provider = FakeProvider(lambda offered: [_rewrite(offered, ALPHA)], during_call=edit)
        result = await run_curator(curator_context(stores), provider)

        assert _closed_outcome(stores) is CurationRunOutcome.STALE_PLAN
        assert (result["mutations"], len(result["rejections"])) == (0, 1)
        assert stores.repository.get_memory(records[0].id).title == "Human edit"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("fail_on", "outcome"),
        [(1, CurationRunOutcome.DEFERRED), (2, CurationRunOutcome.PARTIALLY_APPLIED)],
    )
    async def test_a_write_error_still_closes_the_run(self, stores, fail_on: int, outcome) -> None:
        """
        What was written before the failure is verified, and the task fails.
        """
        seed_memories(stores, 2)
        actions = FailingActionStore(stores.actions, fail_on=fail_on)
        context = curator_context(stores, curation_action_store=actions)

        with pytest.raises(ConnectionError):
            await run_curator(context, FakeProvider(_archive_both))

        assert _closed_outcome(stores) is outcome

    @pytest.mark.asyncio
    async def test_a_cancelled_call_closes_the_run(self, stores) -> None:
        """
        A worker shutting down mid-call leaves no open run behind.
        """
        seed_memories(stores, 2)
        calling = asyncio.Event()

        async def hang() -> None:
            calling.set()
            await asyncio.Event().wait()

        running = asyncio.create_task(
            run_curator(curator_context(stores), FakeProvider(keep_all, during_call=hang))
        )
        await calling.wait()
        running.cancel()

        with pytest.raises(asyncio.CancelledError):
            await running

        assert _closed_outcome(stores) is CurationRunOutcome.CANCELLED


class TestQueuedReview:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("fails", "status"), [(False, "completed"), (True, "pending")])
    async def test_the_work_item_follows_the_provider_call(self, stores, fails: bool, status: str) -> None:
        """
        Queued review work is consumed by a decision and returned by a failure.
        """
        records = seed_memories(stores, 2)
        work_items = PostgresWorkItemRepository(stores.manager)
        item, _ = work_items.enqueue_unique(
            family_key=WORK_FAMILY_MEMORY_CURATION_REVIEW,
            execution_lane=EXECUTION_LANE_AGENTIC,
            workspace_id=None,
            payload={"seed_memory_ids": [records[1].id]},
            idempotency_key="review-beta",
        )
        context = curator_context(stores, work_items=work_items)

        async def answer() -> None:
            if fails:
                raise RuntimeError("provider exploded")

        try:
            result = await run_curator(context, FakeProvider(keep_all, during_call=answer))
        except RuntimeError:
            assert fails
        else:
            assert result["sampled_memory_ids"] == [records[1].id]

        assert str(work_items.get_item(item.id).status) == status



class TestRuntimeWorker:
    @pytest.mark.asyncio
    async def test_a_queued_curator_task_applies_the_decision(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """
        The worker hands the handler a JSON provider and every store it needs.
        """
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
        (tmp_path / "workspace").mkdir()
        runtime = create_runtime(cwd=tmp_path / "workspace")
        try:
            assert runtime.repository is not None and runtime.task_queue is not None
            runtime.ai_provider_registry = {}
            record = runtime.repository.create_memory(
                ALPHA,
                CONTENT,
                [runtime.workspace_id],
                summary="Embedding retries slow the ingest queue.",
                memory_type="observation",
            )
            assert record is not None
            task = runtime.task_queue.enqueue(
                "memory-curator", data={"strategy": "never-surfaced"}, priority=1000, task_id=str(uuid4())
            )
            provider = FakeProvider(lambda offered: [_rewrite(offered, ALPHA)])
            worker = build_runtime_task_worker(runtime, provider=provider)

            await worker.start()
            try:
                async with asyncio.timeout(30):
                    while runtime.task_queue.get_task(task.id).status in {"pending", "running"}:
                        await asyncio.sleep(0.05)
            finally:
                await worker.stop(grace_period_seconds=5)

            finished = runtime.task_queue.get_task(task.id)
            assert (finished.status, finished.last_error) == ("completed", None)
            rewritten = runtime.repository.get_memory(record.id)
            assert rewritten is not None and rewritten.title == "new title"
            assert runtime.curation is not None
            [run] = runtime.curation.list_runs()
            assert (run.outcome, run.task_id) == (CurationRunOutcome.APPLIED, UUID(task.id))
        finally:
            runtime.close()
