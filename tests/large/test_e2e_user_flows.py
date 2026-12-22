from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from mcp_memory.core.agent_runtime import build_runtime_task_worker
from mcp_memory.mcp.handlers import call_memory_tool
from mcp_memory.mcp.runtime import create_runtime
from tests.sdk.providers import FakeAIProvider

pytestmark = pytest.mark.large


async def _wait_until(predicate, timeout_seconds: float = 2.0, interval_seconds: float = 0.02) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while asyncio.get_running_loop().time() < deadline:
        if await predicate():
            return
        await asyncio.sleep(interval_seconds)
    raise AssertionError("timed out waiting for expected end-to-end state")


def _payload_text(response) -> dict:
    return json.loads(response[0].text)


@pytest.mark.asyncio
async def test_e2e_record_thought_ingests_and_becomes_searchable(monkeypatch, tmp_path: Path) -> None:
    """
    Recorded thoughts become one searchable memory through the provider's structured ingest decision.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    thoughts = [
        "Capture sqlite journal progress",
        "Capture sqlite worker retries",
        "Capture sqlite search flow",
    ]
    runtime = create_runtime(workspace_root_override=None, cwd=workspace)
    assert runtime.task_queue is not None
    assert runtime.repository is not None
    assert runtime.journal is not None
    assert runtime.workspace_id is not None
    try:
        for thought in thoughts:
            await call_memory_tool(runtime, "record_thought", {"content": thought})
        entry_ids = [entry.id for entry in runtime.journal.get_pending(workspace_id=runtime.workspace_id)]
        decision = {
            "action": "create",
            "entry_ids": entry_ids,
            "title": "Sqlite worker search flow",
            "summary": "Journal progress, worker retries and search flow were captured.",
            "content": "The sqlite worker retries feed the journal and search flow.",
            "tags": ["sqlite", "worker", "search"],
            "memory_type": "observation",
        }
        provider = FakeAIProvider(responses=[{"decisions": [decision]}])
        runtime.ai_json_provider = provider

        ingest_task = runtime.task_queue.find_open_task_any_workspace("ingest-system1")
        assert ingest_task is not None
        assert ingest_task.data["workspace_id"] == runtime.workspace_id
        runtime.task_queue.update_pending_task(ingest_task.id, available_at=time.time())

        worker = build_runtime_task_worker(runtime)
        await worker.start()
        try:
            async def ingest_completed() -> bool:
                assert runtime.task_queue is not None
                return runtime.task_queue.get_task(ingest_task.id).status == "completed"

            await _wait_until(ingest_completed, timeout_seconds=10.0)
        finally:
            await worker.stop(0.1)

        assert all(thought in provider.prompts[0] for thought in thoughts)
        assert runtime.journal.count_by_status(workspace_id=runtime.workspace_id).get("pending", 0) == 0
        records = runtime.repository.list_memories(workspace_id=runtime.workspace_id)
        assert [record.title for record in records] == ["Sqlite worker search flow"]

        search_payload = _payload_text(
            await call_memory_tool(
                runtime,
                "search_memory_records",
                {"query": "sqlite worker search"},
            )
        )
        assert [result["memory_ref"] for result in search_payload["results"]] == [
            f"mem-{records[0].memory_ref}"
        ]
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_e2e_search_and_read_persist_across_runtime_recreation(monkeypatch, tmp_path: Path) -> None:
    home_path = tmp_path / "home"
    data_home_path = tmp_path / "data"
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)

    monkeypatch.setenv("HOME", str(home_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home_path))

    runtime_one = create_runtime(workspace_root_override=None, cwd=workspace)
    try:
        assert runtime_one.repository is not None
        assert runtime_one.workspace_id is not None
        record = runtime_one.repository.create_memory(
            title="Shared fact",
            content="Shared runtimes should see one relational store.",
            workspace_ids=[runtime_one.workspace_id],
            memory_type="fact",
        )
        assert record is not None
    finally:
        runtime_one.close()

    runtime_two = create_runtime(workspace_root_override=None, cwd=workspace)
    try:
        assert runtime_two.workspace_id is not None
        assert record.memory_ref is not None
        search_payload = _payload_text(
            await call_memory_tool(
                runtime_two,
                "search_memory_records",
                {"query": "shared fact"},
            )
        )
        read_payload = _payload_text(
            await call_memory_tool(
                runtime_two,
                "read_memory_records",
                {"memory_refs": [f"mem-{record.memory_ref}"]},
            )
        )
        assert [result["memory_ref"] for result in search_payload["results"]] == [
            f"mem-{record.memory_ref}"
        ]
        assert read_payload["records"][0]["memory_ref"] == f"mem-{record.memory_ref}"
    finally:
        runtime_two.close()
