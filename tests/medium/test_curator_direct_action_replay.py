from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_memory.core.curation_direct_mcp import _direct_quality_run
from mcp_memory.core.curator_evidence import finalize_curator_execution, reset_curator_execution
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.curation_records import CurationRunState
from mcp_memory.mcp import transport
from mcp_memory.mcp.runtime import create_runtime
from mcp_memory.storage.postgres_direct_mutation_evidence_store import PostgresDirectMutationEvidenceStore
from tests.support.postgres_queries import query_postgres

pytestmark = pytest.mark.medium


def _make_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    return create_runtime(cwd=workspace)


def _task() -> TaskRecord:
    return TaskRecord(
        id="adapter-task",
        task_name="memory_curator",
        data={},
        workspace_id="workspace",
        status="running",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=0.0,
        updated_at=0.0,
        available_at=0.0,
        claimed_at=None,
        started_at=None,
        completed_at=None,
        last_error=None,
        execution_epoch=0,
    )


@pytest.mark.asyncio
async def test_dispatch_replay_reuses_direct_action_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Retrying one curator dispatch reuses its receipt without reapplying the write."""
    runtime = _make_runtime(monkeypatch, tmp_path)
    assert runtime.repository is not None
    record = runtime.repository.create_memory(
        title="Dispatch target",
        content="This record exercises dispatch-level replay.",
        workspace_ids=[runtime.workspace_id or "global"],
        summary="Dispatch target summary.",
        memory_type="fact",
    )
    assert record is not None
    task = _task()
    run = _direct_quality_run(task)
    runtime.curation.create_run(run)
    planning = run.model_copy(update={"state": CurationRunState.PLANNING})
    runtime.curation.transition_run(run.run_id, CurationRunState.CREATED, planning)
    executing = planning.model_copy(update={"state": CurationRunState.EXECUTING})
    runtime.curation.transition_run(run.run_id, CurationRunState.PLANNING, executing)
    arguments = {
        "memory_id": record.id,
        "summary": "A replayable dispatch conclusion.",
        "task_id": task.id,
    }

    async def dispatch_once() -> dict:
        reset_curator_execution(task.id, execution_epoch=task.execution_epoch, run_id=run.run_id)
        try:
            response = await transport.dispatch_internal_memory_tool(
                runtime,
                "internal_update_memory_record",
                arguments,
            )
        finally:
            finalize_curator_execution()
        return json.loads(response[0].text)

    first = await dispatch_once()
    replay = await dispatch_once()

    evidence_store = PostgresDirectMutationEvidenceStore(runtime.db_manager)
    assert replay["curation_receipt"] == first["curation_receipt"]
    assert len(evidence_store.list_for_execution(task.id, task.execution_epoch)) == 1
    mutation_rows = query_postgres(runtime.db_manager, "SELECT COUNT(*) FROM memory_mutation_events")
    assert mutation_rows[0][0] == 1
