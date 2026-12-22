from __future__ import annotations

import time
from collections.abc import Iterator
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mcp_memory.management.pipeline_alerts import collect_pipeline_alerts
from mcp_memory.storage.postgres_journal import PostgresSystem1Journal
from mcp_memory.storage.postgres_task_queue import PostgresTaskQueue
from tests.support.curator_corpus import curator_stores, decide_and_apply, seed_memories

pytestmark = pytest.mark.medium

ALERT = "curator_history_missing"


@pytest.fixture
def stores(postgres_storage_config) -> Iterator[SimpleNamespace]:
    yield from curator_stores(postgres_storage_config)


def _finish_curator_run(stores: SimpleNamespace, *, mutations: int) -> str:
    queue = PostgresTaskQueue(stores.manager)
    queued = queue.enqueue("memory-curator", task_id=str(uuid4()))
    claimed = queue.claim_next()
    assert claimed is not None and claimed.id == queued.id
    queue.complete(claimed.id, run_result={"mutations": mutations})
    return claimed.id


def _alerts(stores: SimpleNamespace) -> dict[str, str]:
    alerts = collect_pipeline_alerts(
        journal=PostgresSystem1Journal(stores.manager),
        task_queue=PostgresTaskQueue(stores.manager),
        db_manager=stores.manager,
        now=time.time(),
    )
    return {alert.key: alert.message for alert in alerts}


def test_reported_mutations_without_history_raise_the_alert(stores) -> None:
    """A run that claims writes no history backs up is reported with its counts."""
    _finish_curator_run(stores, mutations=3)

    assert _alerts(stores)[ALERT] == (
        "1 curator run(s) in the last 24 h reported 3 mutation(s) but wrote no history events"
    )


def test_a_run_without_mutations_is_not_reported(stores) -> None:
    """Keeping every memory is a healthy run."""
    _finish_curator_run(stores, mutations=0)

    assert ALERT not in _alerts(stores)


def test_a_run_whose_writes_are_in_history_is_not_reported(stores) -> None:
    """Mutations backed by history events are healthy."""
    task_id = _finish_curator_run(stores, mutations=1)
    records = seed_memories(stores, 2)
    decisions = [{"action": "archive", "memory_ref": 0, "reason": "r"}]
    decide_and_apply(stores, records, decisions, task_id=task_id)

    assert ALERT not in _alerts(stores)
