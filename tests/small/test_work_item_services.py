from __future__ import annotations

import pytest

from mcp_memory.mcp.internal_tools import get_internal_maintenance_tools

pytestmark = pytest.mark.small


def test_internal_get_work_batch_tool_is_exposed_for_maintenance_agents() -> None:
    tool_names = {tool.name for tool in get_internal_maintenance_tools()}
    assert "internal_get_work_batch" in tool_names
    assert "internal_heartbeat_work_item" in tool_names
    assert "internal_complete_work_item" in tool_names
    assert "internal_defer_work_item" in tool_names
    assert "internal_release_work_item" in tool_names
