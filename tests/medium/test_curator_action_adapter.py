from __future__ import annotations

import json
from uuid import uuid4

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curator_evidence import (
    begin_tool_call,
    current_curator_execution,
    finalize_curator_execution,
    finish_tool_call,
    reset_curator_execution,
)
from mcp_memory.mcp import transport

pytestmark = pytest.mark.medium


@pytest.mark.asyncio
async def test_non_curator_dispatch_allows_unpersisted_task_id() -> None:
    """Non-curator dispatches keep working for ad-hoc task identifiers."""
    class MissingTaskQueue:
        def get_task(self, task_id: str):
            raise ValueError(f"Task {task_id} was not found")

    ctx = ApplicationContext(task_queue=MissingTaskQueue())

    def service(_ctx: ApplicationContext, _arguments: dict) -> dict:
        return {"status": "ok"}

    result = await transport._dispatch_tool(
        ctx,
        "internal_peek_record",
        {"task_id": "adhoc-task"},
        service_resolver=lambda: {"internal_peek_record": service},
        on_success=transport._record_internal_tool_call,
    )

    assert json.loads(result[0].text) == {"status": "ok"}


@pytest.mark.asyncio
async def test_curator_dispatch_requires_epoch_for_missing_task() -> None:
    """Curator dispatches reject a task switch without authoritative identity."""
    class MissingTaskQueue:
        def get_task(self, task_id: str):
            raise ValueError(f"Task {task_id} was not found")

    reset_curator_execution("curator-task", execution_epoch=3)
    try:
        with pytest.raises(ValueError, match="execution_epoch_unavailable"):
            await transport._dispatch_tool(
                ApplicationContext(task_queue=MissingTaskQueue()),
                "internal_peek_record",
                {"task_id": "missing-task"},
                service_resolver=lambda: {"internal_peek_record": lambda _ctx, _args: {"status": "ok"}},
                on_success=transport._record_internal_tool_call,
            )
    finally:
        finalize_curator_execution()


def test_switching_curator_tasks_clears_run_and_sequence() -> None:
    """A task switch starts a fresh identity sequence without the old run."""
    run_id = uuid4()
    reset_curator_execution("first-task", execution_epoch=4, run_id=run_id)
    first_token = begin_tool_call()
    finish_tool_call(first_token)

    switched_token = begin_tool_call(task_id="second-task")
    switched = current_curator_execution()
    finish_tool_call(switched_token)
    finalize_curator_execution()

    assert switched is not None
    assert switched.run_id is None
    assert switched.sequence == 1
    assert switched.execution_epoch == 0
