from __future__ import annotations

from uuid import uuid4

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_direct_mcp import (
    _direct_run,
    _persist_direct_run,
)
from tests.support.direct_quality_fixtures import (
    make_direct_task,
)

pytestmark = pytest.mark.small


class _RacingCurationRepository:
    def __init__(self) -> None:
        self.run = None

    def get_run(self, run_id):
        if self.run is not None and self.run.run_id == run_id:
            return self.run
        return None

    def create_run(self, run):
        self.run = run
        raise RuntimeError("simulated concurrent insert")


def test_direct_run_recovers_from_concurrent_insert() -> None:
    repository = _RacingCurationRepository()
    run = _direct_run(make_direct_task())
    context = ApplicationContext(curation=repository)

    persisted = _persist_direct_run(context, run)

    assert persisted == run


def test_direct_run_preserves_uuid_task_execution_identity() -> None:
    """Carry UUID task identity and execution epoch into the durable quality run."""
    task = make_direct_task()
    task.id = str(uuid4())

    run = _direct_run(task)

    assert str(run.task_id) == task.id
    assert run.execution_epoch == task.execution_epoch
