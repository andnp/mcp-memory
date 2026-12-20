from __future__ import annotations

import pytest

from mcp_memory.core.task_handlers.agentic_guardrails import ingest_memory_quality_error
from mcp_memory.mcp.internal_tools import get_internal_maintenance_tools
from mcp_memory.mcp.transport import internal_tool_services

pytestmark = pytest.mark.small


def test_ingest_quality_filter_rejects_dated_execution_residue() -> None:
    """Reject dated progress and test-status notes without a durable claim."""
    assert ingest_memory_quality_error(
        title="2026-08-23 refactor notes",
        content="I did a refactor. The test suite was already red when I started, so I didn't fix it.",
        summary="Progress update",
    ) == "routine progress and execution residue must be omitted unless it contains a durable claim"


def test_ingest_quality_filter_preserves_durable_dated_context() -> None:
    """Allow dated decisions and constraints even when execution details are present."""
    assert ingest_memory_quality_error(
        title="Migration decision",
        content="On 2026-08-23, the root cause was an incompatible schema; the migration must remain backward compatible.",
        summary="Durable decision and root cause",
    ) is None


def test_internal_tool_registry_keeps_ingest_names_and_aliases_stable() -> None:
    services = internal_tool_services()
    tool_names = {tool.name for tool in get_internal_maintenance_tools()}

    assert "task_complete" in tool_names
    assert "internal_task_complete" in tool_names
    assert "internal_get_next_ingest_batch" in tool_names
    assert "internal_get_next_curator_batch" in tool_names
    assert "internal_ingest_append_memory" in tool_names
    assert "internal_ingest_create_memory" in tool_names
    assert "internal_ingest_append_memory" in services
    assert "internal_ingest_create_memory" in services
    assert "task_complete" in services
    assert "internal_append_to_existing_memory_for_ingest" in services
    assert "internal_create_memory_record_for_ingest" in services
    assert services["internal_ingest_append_memory"] is services["internal_append_to_existing_memory_for_ingest"]
    assert services["internal_ingest_create_memory"] is services["internal_create_memory_record_for_ingest"]
