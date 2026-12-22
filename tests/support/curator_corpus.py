from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from types import SimpleNamespace
from typing import cast
from uuid import UUID, uuid4

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curator_apply import CuratorWriteContext, apply_decisions
from mcp_memory.core.curator_decision import parse_decision_set
from mcp_memory.core.task_handlers.curator_gather import gather_curator_group
from mcp_memory.curation_records import CurationRun, CurationRunState
from mcp_memory.storage.postgres import PostgresStorageConfig, ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_action_store import PostgresCurationActionStore
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from mcp_memory.storage.postgres_mutation_history_store import PostgresMutationHistoryStore
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from tests.support.curator_candidate_fixtures import make_task

CONTENT = "The ingest queue drains slowly because the embedding worker retries every request."


def curator_stores(config: PostgresStorageConfig) -> Iterator[SimpleNamespace]:
    ensure_postgres_schema(config)
    manager = PostgresConnectionManager(config)
    yield SimpleNamespace(
        manager=manager,
        repository=PostgresRelationalMemoryRepository(manager),
        history=PostgresMutationHistoryStore(manager),
        curation=PostgresCurationStore(manager),
        actions=PostgresCurationActionStore(manager),
    )
    manager.close()


def seed_memories(stores: SimpleNamespace, count: int):
    records = []
    for number, name in enumerate(("alpha", "beta", "gamma", "delta", "epsilon")[:count]):
        record = stores.repository.create_memory(
            f"Ingest backlog {name}",
            CONTENT,
            [f"workspace-{number}"],
            memory_id=str(uuid4()),
            summary="Embedding retries slow the ingest queue.",
            tags=["ingest", "queue", f"tag-{number}"],
            memory_type="observation",
        )
        assert record is not None
        records.append(record)
    return records


def new_text(label: str) -> dict[str, object]:
    return {"title": f"{label} title", "summary": f"{label} summary", "content": f"{label}: {CONTENT}", "tags": [label]}


def decide_and_apply(
    stores: SimpleNamespace,
    records,
    decisions: Sequence[Mapping[str, object]],
    *,
    edit_after_gather=None,
    task_id: str | None = None,
):
    """Run gather, parse and apply against the real store, naming memories by their position in `records`."""
    context = cast(
        ApplicationContext,
        SimpleNamespace(
            repository=stores.repository,
            relational_search=SimpleNamespace(search_memories=lambda *_args, **_options: []),
            db_manager=None,
            workspace_id=None,
            config=None,
        ),
    )
    group = gather_curator_group(context, make_task(), records)
    assert group is not None
    named = [
        {
            **decision,
            "memory_ref": records[cast(int, decision["memory_ref"])].id,
            "source_refs": [records[index].id for index in cast(list[int], decision.get("source_refs", []))],
        }
        for decision in decisions
    ]
    decision_set = parse_decision_set({"decisions": named}, group=group)
    if edit_after_gather is not None:
        edit_after_gather()
    run = CurationRun(
        run_id=uuid4(),
        task_id=None if task_id is None else UUID(task_id),
        frontier_key="curator-apply",
        context_fingerprint=group.packet_id,
        state=CurationRunState.EXECUTING,
    )
    stores.curation.create_run(run)
    outcomes = apply_decisions(CuratorWriteContext(stores.actions, run.run_id, group), decision_set.decisions)
    return run, decision_set, outcomes
