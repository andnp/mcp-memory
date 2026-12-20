from __future__ import annotations

import pytest

from mcp_memory.internal_tool_call_tracking import internal_tool_is_mutating
from mcp_memory.mcp.internal_tools import get_internal_maintenance_tools

pytestmark = pytest.mark.small


def test_new_internal_maintenance_tools_are_read_only_to_tracking() -> None:
    names = {tool.name for tool in get_internal_maintenance_tools()}
    expected = {
        "internal_peek_record",
        "internal_maintenance_search",
        "internal_list_relationships",
        "internal_bounded_adjacency",
    }
    assert expected <= names
    assert all(not internal_tool_is_mutating(name) for name in expected)
