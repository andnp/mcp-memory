from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.application.ports import MemoryReadContext, MemorySearchPort
from mcp_memory.config import Config
from mcp_memory.context import MemoryReadCapabilities
from mcp_memory.mcp.adapters import parse_batch_read_arguments, parse_search_arguments
from mcp_memory.mcp.services import (
    _memory_read_dependencies,
)

pytestmark = pytest.mark.small


def test_public_read_and_search_parsers_reject_removed_controls() -> None:
    """Reject lifecycle, diagnostics, and legacy read controls at the public boundary."""
    with pytest.raises(ValueError, match="unsupported search arguments: status"):
        parse_search_arguments({"query": "memory", "status": "active"})

    with pytest.raises(ValueError, match="unsupported read arguments: memory_ids"):
        parse_batch_read_arguments({"memory_ids": ["legacy-id"]}, caller_kind="external")


@pytest.mark.parametrize(
    ("caller_kind", "expected_debug"),
    [("operator", True), ("internal", True), ("external", False)],
)
def test_search_parser_honors_debug_for_trusted_callers(caller_kind: str, expected_debug: bool) -> None:
    """Operator and internal callers can request diagnostics; external callers cannot."""
    arguments = {"query": "memory"} if caller_kind == "external" else {"query": "memory", "debug": True}

    assert parse_search_arguments(arguments, caller_kind=caller_kind)["debug"] is expected_debug


def test_services_prefer_composed_memory_read_capabilities() -> None:
    """Read services use typed memory capabilities before legacy context fields."""
    repository = object()
    relational_search = cast(MemorySearchPort, object())
    capabilities = MemoryReadCapabilities(
        config=Config(),
        workspace_id="typed-workspace",
        repository=repository,
        relational_search=relational_search,
    )
    context = cast(MemoryReadContext, SimpleNamespace(
        memory=capabilities,
        config=None,
        workspace_id="legacy-workspace",
        repository=None,
        relational_search=None,
        memory_retrieval="retrieval",
    ))

    dependencies = _memory_read_dependencies(context)

    assert dependencies.config is capabilities.config
    assert dependencies.workspace_id == "typed-workspace"
    assert dependencies.repository is repository
    assert dependencies.surface_tracker is repository
    assert dependencies.relational_search is relational_search
    assert dependencies.memory_retrieval == "retrieval"
