"""Compatibility exports for the task queue boundary.

Application code should import records and protocols from
``mcp_memory.core.ports.tasks`` and concrete repositories from storage.
"""

from __future__ import annotations

import json
from typing import Any

from mcp_memory.core.ports.tasks import TaskQueue, TaskRecord, TaskRunRecord, TaskRunSummary
from mcp_memory.core.ports.tasks import is_process_alive as _is_process_alive  # noqa: F401


def _decode_json_object(value: object) -> dict[str, Any]:
    if not isinstance(value, str) or not value:
        return {}
    decoded = json.loads(value)
    return decoded if isinstance(decoded, dict) else {}


__all__ = ["TaskQueue", "TaskRecord", "TaskRunRecord", "TaskRunSummary"]
