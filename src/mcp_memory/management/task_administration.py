from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mcp_memory.core.task_handlers import TRIGGERABLE_BACKGROUND_TASK_NAMES, task_priority
from mcp_memory.management.agent_run_reporting import build_agent_run_history_payload
from mcp_memory.management.models import TaskDetailPayload, TaskListPayload


def _require_triggerable_agent(task_name: str) -> None:
    if task_name not in TRIGGERABLE_BACKGROUND_TASK_NAMES:
        raise ValueError(f"unknown_background_task:{task_name}")


@dataclass(frozen=True)
class TaskAdministrationServiceDependencies:
    task_queue: Any
    terminate_process: Callable[[int], bool]
    task_payload: Callable[[Any], dict]


class TaskAdministrationService:
    def __init__(self, dependencies: TaskAdministrationServiceDependencies) -> None:
        self._dependencies = dependencies

    def pause_agent(self, task_name: str) -> dict:
        _require_triggerable_agent(task_name)
        created = self._dependencies.task_queue.pause_agent(task_name)
        return {"status": "paused" if created else "already_paused", "task_name": task_name}

    def resume_agent(self, task_name: str) -> dict:
        _require_triggerable_agent(task_name)
        resumed = self._dependencies.task_queue.resume_agent(task_name)
        return {"status": "resumed" if resumed else "not_paused", "task_name": task_name}

    def list_agent_pauses(self) -> list[dict]:
        paused_at_by_name = {
            record.task_name: record.paused_at for record in self._dependencies.task_queue.list_paused_agents()
        }
        return [
            {"task_name": task_name, "paused_at": paused_at_by_name.get(task_name)}
            for task_name in TRIGGERABLE_BACKGROUND_TASK_NAMES
        ]

    def enqueue_background_task(self, task_name: str, *, force: bool = False) -> dict:
        dependencies = self._dependencies
        _require_triggerable_agent(task_name)
        if any(record.task_name == task_name for record in dependencies.task_queue.list_paused_agents()):
            raise ValueError(
                f"agent_paused:{task_name} is paused by an operator; "
                f"resume it with 'mcp-memory admin agent resume {task_name}'"
            )

        payload = {"workspace_id": None}
        if force:
            task = dependencies.task_queue.enqueue(
                task_name=task_name,
                workspace_id=None,
                data=payload,
                priority=task_priority(task_name),
            )
            return {"status": "enqueued", "created": True, "task": dependencies.task_payload(task)}

        task, created = dependencies.task_queue.enqueue_unique(
            task_name=task_name,
            workspace_id=None,
            data=payload,
            priority=task_priority(task_name),
        )
        return {
            "status": "enqueued" if created else "already_pending",
            "created": created,
            "task": dependencies.task_payload(task),
        }

    def enqueue_all_background_tasks(self, *, force: bool = False) -> list[dict]:
        paused_names = {record.task_name for record in self._dependencies.task_queue.list_paused_agents()}
        results: list[dict] = []
        for task_name in TRIGGERABLE_BACKGROUND_TASK_NAMES:
            if task_name in paused_names:
                results.append({"status": "paused", "created": False, "task_name": task_name, "task": None})
            else:
                results.append(self.enqueue_background_task(task_name, force=force))
        return results

    def cancel_task(self, task_id: str, *, cancelled_by: str = "cli", reason: str = "cancelled_by_user") -> dict:
        dependencies = self._dependencies
        task = dependencies.task_queue.request_cancel(task_id, cancelled_by=cancelled_by, reason=reason)
        signal_sent = False
        if task.status == "running" and task.subprocess_pid is not None:
            signal_sent = dependencies.terminate_process(task.subprocess_pid)
        return {
            "status": "cancelled" if task.status == "cancelled" else "cancellation_requested",
            "signal_sent": signal_sent,
            "task": dependencies.task_payload(dependencies.task_queue.get_task(task_id)),
        }

    def list_tasks(self, status: str | None = None, workspace_id: str | None = None, limit: int = 20) -> TaskListPayload:
        tasks = self._dependencies.task_queue.list_tasks(status=status, workspace_id=workspace_id, limit=limit)
        return TaskListPayload(tasks=[self._dependencies.task_payload(task) for task in tasks])

    def get_task_detail(self, task_id: str) -> TaskDetailPayload:
        dependencies = self._dependencies
        task = dependencies.task_queue.get_task(task_id)
        runs = dependencies.task_queue.list_task_runs(task_id=task_id, limit=50)
        return TaskDetailPayload(
            task=dependencies.task_payload(task),
            runs=[
                build_agent_run_history_payload(
                    task_id=run.task_id,
                    task_name=run.task_name,
                    status=run.status,
                    started_at=run.started_at,
                    completed_at=run.completed_at,
                    duration_seconds=run.duration_seconds,
                    error_text=run.error_text,
                    result=run.result,
                    detail_level="full",
                )
                for run in runs
            ],
        )
