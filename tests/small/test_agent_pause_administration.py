from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from mcp_memory.core.ports.tasks import PausedAgentRecord
from mcp_memory.core.task_handlers import SYSTEM1_INGEST_TASK_NAME, TRIGGERABLE_BACKGROUND_TASK_NAMES
from mcp_memory.management.task_administration import (
    TaskAdministrationService,
    TaskAdministrationServiceDependencies,
)


@dataclass
class _FakeTask:
    task_name: str


@dataclass
class _InMemoryAgentQueue:
    paused: dict[str, float] = field(default_factory=dict)
    clock: float = 100.0

    def pause_agent(self, task_name: str) -> bool:
        if task_name in self.paused:
            return False
        self.clock += 1.0
        self.paused[task_name] = self.clock
        return True

    def resume_agent(self, task_name: str) -> bool:
        return self.paused.pop(task_name, None) is not None

    def list_paused_agents(self) -> list[PausedAgentRecord]:
        return [PausedAgentRecord(task_name=name, paused_at=at) for name, at in sorted(self.paused.items())]

    def enqueue_unique(self, task_name: str, **_: object) -> tuple[_FakeTask, bool]:
        return _FakeTask(task_name=task_name), True


def _service(queue: _InMemoryAgentQueue) -> TaskAdministrationService:
    return TaskAdministrationService(
        TaskAdministrationServiceDependencies(
            task_queue=queue,
            terminate_process=lambda pid: False,
            task_payload=lambda task: {
                "id": f"task-{task.task_name}",
                "task_name": task.task_name,
                "status": "pending",
            },
        )
    )


class TestPausedAgentRuns:
    def test_run_on_paused_agent_is_refused_with_resume_instructions(self) -> None:
        """Running a paused agent fails and names the command that resumes it."""
        queue = _InMemoryAgentQueue()
        service = _service(queue)
        service.pause_agent(SYSTEM1_INGEST_TASK_NAME)

        with pytest.raises(ValueError, match="is paused by an operator") as error:
            service.enqueue_background_task(SYSTEM1_INGEST_TASK_NAME)

        assert f"mcp-memory admin agent resume {SYSTEM1_INGEST_TASK_NAME}" in str(error.value)

    def test_run_all_reports_paused_agents_and_queues_the_rest(self) -> None:
        """Running all agents skips a paused agent and still queues every other agent."""
        queue = _InMemoryAgentQueue()
        service = _service(queue)
        service.pause_agent(SYSTEM1_INGEST_TASK_NAME)

        results = service.enqueue_all_background_tasks()

        by_name = {result.get("task_name") or result["task"]["task_name"]: result for result in results}
        assert by_name[SYSTEM1_INGEST_TASK_NAME]["status"] == "paused"
        assert by_name[SYSTEM1_INGEST_TASK_NAME]["created"] is False
        other_names = [name for name in TRIGGERABLE_BACKGROUND_TASK_NAMES if name != SYSTEM1_INGEST_TASK_NAME]
        assert all(by_name[name]["status"] == "enqueued" for name in other_names)


class TestPauseOperations:
    def test_unknown_agent_name_is_rejected_by_every_operation(self) -> None:
        """Pause, resume and run reject a name that is not a triggerable background agent."""
        service = _service(_InMemoryAgentQueue())

        with pytest.raises(ValueError, match="unknown_background_task:no-such-agent"):
            service.pause_agent("no-such-agent")
        with pytest.raises(ValueError, match="unknown_background_task:no-such-agent"):
            service.resume_agent("no-such-agent")
        with pytest.raises(ValueError, match="unknown_background_task:no-such-agent"):
            service.enqueue_background_task("no-such-agent")

    def test_pause_then_resume_reports_each_state_change(self) -> None:
        """A first pause and a first resume report a change; repeats report no change."""
        service = _service(_InMemoryAgentQueue())

        assert service.pause_agent(SYSTEM1_INGEST_TASK_NAME)["status"] == "paused"
        assert service.pause_agent(SYSTEM1_INGEST_TASK_NAME)["status"] == "already_paused"
        assert service.resume_agent(SYSTEM1_INGEST_TASK_NAME)["status"] == "resumed"
        assert service.resume_agent(SYSTEM1_INGEST_TASK_NAME)["status"] == "not_paused"

    def test_resumed_agent_can_be_run_again(self) -> None:
        """Resuming lifts the run refusal so the agent can be queued once more."""
        service = _service(_InMemoryAgentQueue())
        service.pause_agent(SYSTEM1_INGEST_TASK_NAME)
        service.resume_agent(SYSTEM1_INGEST_TASK_NAME)

        result = service.enqueue_background_task(SYSTEM1_INGEST_TASK_NAME)

        assert result["status"] == "enqueued"


class TestAgentPauseListing:
    def test_listing_covers_every_triggerable_agent_with_pause_time_only_when_paused(self) -> None:
        """The list shows each triggerable agent and the pause time of the paused ones."""
        service = _service(_InMemoryAgentQueue())
        service.pause_agent(SYSTEM1_INGEST_TASK_NAME)

        listing = {entry["task_name"]: entry["paused_at"] for entry in service.list_agent_pauses()}

        assert set(listing) == set(TRIGGERABLE_BACKGROUND_TASK_NAMES)
        assert listing[SYSTEM1_INGEST_TASK_NAME] is not None
        assert all(paused_at is None for name, paused_at in listing.items() if name != SYSTEM1_INGEST_TASK_NAME)
