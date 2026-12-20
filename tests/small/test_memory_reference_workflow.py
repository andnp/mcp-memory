from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.application.ports import MemoryReadContext, MemorySearchPort
from mcp_memory.config import Config
from mcp_memory.context import ApplicationContext, MemoryReadCapabilities
from mcp_memory.mcp.adapters import parse_batch_read_arguments, parse_search_arguments
from mcp_memory.mcp.internal_read_services import internal_read_memory_records_service
from mcp_memory.mcp.services import (
    _memory_read_dependencies,
    read_memory_records_service,
    search_memory_records_service,
)
from mcp_memory.relational.repository import RelationalMemoryRepository
from mcp_memory.relational.search import RelationalMemorySearchService
from tests.small.recording_retrieval_telemetry import RecordingRetrievalTelemetry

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


def _context(db_manager) -> tuple[ApplicationContext, RelationalMemoryRepository]:
    repository = RelationalMemoryRepository(db_manager)
    return (
        ApplicationContext(
            db_manager=db_manager,
            workspace_id="workspace-alpha",
            repository=repository,
            relational_search=RelationalMemorySearchService(repository, Config()),
            retrieval_telemetry=RecordingRetrievalTelemetry(),
        ),
        repository,
    )


def test_agent_search_read_batch_workflow_uses_stable_references(db_manager) -> None:
    context, repository = _context(db_manager)
    first = repository.create_memory(
        title="Stable reference workflow alpha",
        content="Agents can read this stable reference workflow memory.",
        workspace_ids=["workspace-alpha"],
    )
    second = repository.create_memory(
        title="Stable reference workflow beta",
        content="Batch reads can retrieve this stable reference workflow memory.",
        workspace_ids=["workspace-alpha"],
    )
    assert first is not None and second is not None

    search = search_memory_records_service(
        context,
        {"query": "stable reference workflow", "limit": 5},
    )
    assert search["status"] == "ok"
    references = [result["memory_ref"] for result in search["results"]]
    assert references
    assert all(reference.startswith("mem-") for reference in references)
    assert all("memory_id" not in result for result in search["results"])

    batch = read_memory_records_service(
        context,
        {"memory_refs": references + ["mem-999999"]},
    )
    assert batch["status"] == "ok"
    assert {record["memory_ref"] for record in batch["records"]} == set(references)
    assert batch["missing"] == ["mem-999999"]

    single = read_memory_records_service(context, {"memory_refs": [references[0]]})
    assert single["status"] == "ok"
    assert single["records"][0]["memory_ref"] == references[0]

    legacy = read_memory_records_service(context, {"memory_refs": [first.id]})
    assert legacy["status"] == "ok"
    assert legacy["records"][0]["memory_ref"] == f"mem-{first.memory_ref}"

    read_ids = {memory_id for kind, _caller, memory_id in context.retrieval_telemetry.events if kind == "read"}
    expected_read_ids = {
        repository.resolve_memory_id(reference) for reference in references
    } | {first.id}
    assert read_ids == expected_read_ids


def test_batch_read_deduplicates_references_and_enforces_bound(db_manager) -> None:
    context, repository = _context(db_manager)
    record = repository.create_memory(
        title="Bounded batch reference",
        content="Bounded batch reference content.",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None
    reference = f"mem-{record.memory_ref}"

    batch = read_memory_records_service(
        context,
        {"memory_refs": [reference, reference]},
    )
    assert batch["status"] == "ok"
    assert len(batch["records"]) == 1
    assert "missing" not in batch

    with pytest.raises(ValueError, match="at most 20"):
        read_memory_records_service(
            context,
            {"memory_refs": [f"mem-{index}" for index in range(1, 22)]},
        )


def test_read_supports_summary_and_bounded_content_projections(db_manager) -> None:
    context, repository = _context(db_manager)
    record = repository.create_memory(
        title="Projection memory",
        content="0123456789" * 20,
        summary="Compact projection summary.",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None

    summary = internal_read_memory_records_service(
        context,
        {"memory_refs": [f"mem-{record.memory_ref}"], "summary_only": True},
    )
    chunk = internal_read_memory_records_service(
        context,
        {
            "memory_refs": [f"mem-{record.memory_ref}"],
            "content_offset": 5,
            "content_limit": 10,
        },
    )

    assert summary["records"][0] == {
        "memory_ref": f"mem-{record.memory_ref}",
        "title": "Projection memory",
        "summary": "Compact projection summary.",
    }
    assert chunk["records"][0]["content"] == "5678901234"
    assert chunk["records"][0]["content_has_more"] is True
