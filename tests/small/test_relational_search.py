from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pytest
from searchkernel.search.record_pipeline import RecordSearchResult

from mcp_memory.integrations.memory_retrieval import (
    MemoryRetrievalPort,
)
from mcp_memory.relational.search import (
    SearchExecutionDiagnostics,
    _to_relational_search_result,
)

pytestmark = pytest.mark.small


def test_search_operation_reuses_canonical_result_mapping() -> None:
    status = SimpleNamespace(value="active")
    record = SimpleNamespace(
        source_id="memory-id",
        storage_key="workspace:memory-id",
        title="Mapped result",
        body="Body fallback for a result without summary metadata.",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        updated_at=datetime(2026, 1, 2, tzinfo=UTC),
        status=status,
        metadata={
            "memory_ref": "mem-42",
            "summary": "",
            "memory_type": 123,
            "memory_status": None,
            "tags": ["useful", 123],
            "workspace_ids": ["workspace-a", 456],
        },
    )
    search_result = SimpleNamespace(
        record=record,
        score=0.1234567,
        provenance=SimpleNamespace(
            strategies=(),
            to_dict=lambda: {"matched_by_keyword": True},
        ),
    )

    class _Retrieval:
        def search_sync(self, request):
            return SimpleNamespace(results=[search_result])

    expected = _to_relational_search_result(cast(RecordSearchResult, search_result))
    outcome = cast(MemoryRetrievalPort, _Retrieval()).search_sync("mapped result")
    actual = _to_relational_search_result(outcome.results[0])

    assert actual == expected
    assert actual.memory_ref == 42
    assert actual.summary == record.body
    assert actual.memory_type == ""
    assert actual.status == "active"
    assert actual.created_at == "2026-01-01T00:00:00+00:00"
    assert actual.updated_at == "2026-01-02T00:00:00+00:00"
    assert actual.tags == ["useful"]
    assert actual.workspace_ids == ["workspace-a"]
    assert actual.ranking_debug == {
        "provenance": {"matched_by_keyword": True},
        "canonical_id": "workspace:memory-id",
        "duplicate_candidate": False,
        "multi_lane_provenance": False,
        "final_duplicate": False,
    }


def test_search_diagnostics_signal_multi_strategy_candidates_without_merging() -> None:
    record = SimpleNamespace(
        source_id="memory-a",
        storage_key="workspace:memory-a",
        title="Duplicate candidate",
        body="Body",
        status=SimpleNamespace(value="active"),
        metadata={"memory_type": "fact", "workspace_ids": []},
    )
    result = SimpleNamespace(
        record=record,
        score=0.5,
        provenance=SimpleNamespace(
            strategies=("keyword", "vector"),
            to_dict=lambda: {"strategies": ["keyword", "vector"]},
        ),
    )
    mapped = _to_relational_search_result(cast(RecordSearchResult, result))
    diagnostics = SearchExecutionDiagnostics(
        duplicate_candidate_ids=[],
        multi_lane_candidate_ids=["memory-a"],
    )

    assert mapped.ranking_debug is not None
    assert mapped.ranking_debug["duplicate_candidate"] is True
    assert mapped.ranking_debug["multi_lane_provenance"] is True
    assert mapped.ranking_debug["final_duplicate"] is False
    assert diagnostics.to_payload()["duplicate_candidate_ids"] == []
    assert diagnostics.to_payload()["multi_lane_candidate_ids"] == ["memory-a"]
    assert diagnostics.to_payload()["final_duplicate_ids"] == []


