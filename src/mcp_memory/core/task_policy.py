from __future__ import annotations

from mcp_memory.config import Config
from mcp_memory.core.task_handlers.constants import (
    CURATOR_TASK_NAME,
    SWEEPER_TASK_NAME,
    SYSTEM1_INGEST_TASK_NAME,
)

TASK_CLASS_CHEAP_JSON = "cheap_json"
TASK_CLASS_DETERMINISTIC = "deterministic"

DEFAULT_TASK_CLASS_BY_NAME = {
    SYSTEM1_INGEST_TASK_NAME: TASK_CLASS_CHEAP_JSON,
    CURATOR_TASK_NAME: TASK_CLASS_CHEAP_JSON,
    SWEEPER_TASK_NAME: TASK_CLASS_DETERMINISTIC,
}


def task_class_for_task(config: Config | None, task_name: str) -> str:
    routing = None if config is None else config.provider_routing
    if routing is not None and task_name in routing.task_classes:
        return routing.task_classes[task_name]
    return DEFAULT_TASK_CLASS_BY_NAME.get(task_name, TASK_CLASS_CHEAP_JSON)


def is_deterministic_task(config: Config | None, task_name: str) -> bool:
    return task_class_for_task(config, task_name) == TASK_CLASS_DETERMINISTIC
