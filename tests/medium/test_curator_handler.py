from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from mcp_memory.core.curation_identity import record_token
from mcp_memory.core.mutation_restore import RestoreExecutor
from mcp_memory.curation_records import CurationRunOutcome, CurationRunState
from mcp_memory.mutation_history import RestoreRequest, RestoreResultStatus
from tests.support.curator_corpus import curator_stores, new_text, seed_memories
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
