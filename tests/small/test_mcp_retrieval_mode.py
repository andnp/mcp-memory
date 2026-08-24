from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.application.memory_use_cases import SearchMemoryRecordsUseCase
from mcp_memory.application.ports import (
    MemoryReadDependencies,
    MemorySearchPort,
    RetrievalTelemetryPort,
)
from mcp_memory.core.ports import SearchHealthPort
from mcp_memory.core.retrieval import RetrievalRequest, RetrievalResult

pytestmark = pytest.mark.small


class _DebugSemanticRetrieval:
    def search_sync_with_diagnostics(self, query: str, **kwargs: object) -> tuple[SimpleNamespace, SimpleNamespace]:
        _ = query, kwargs
        record = SimpleNamespace(
            source_id="memory-1",
            title="Semantic result",
            body="semantic body",
            metadata={
                "memory_ref": 1,
                "summary": "semantic summary",
                "memory_type": "fact",
                "memory_status": "active",
                "tags": [],
                "workspace_ids": [],
            },
            status=SimpleNamespace(value="active"),
            storage_key="memory:memory-1",
        )
        provenance = SimpleNamespace(
            strategies=("keyword", "vector"),
            to_dict=lambda: {"strategies": ["keyword", "vector"]},
        )
        result = SimpleNamespace(
            record=record,
            score=0.9,
            normalized_score=0.75,
            provenance=provenance,
            chunk_matches=(SimpleNamespace(score=0.8, content="x" * 400),),
        )
        outcome = SimpleNamespace(results=(result,))
        diagnostics = SimpleNamespace(
            timing_ms={"total": 1.0},
            final_duplicate_ids=[],
            to_payload=lambda: {"timing_ms": {"total": 1.0}},
        )
        return outcome, diagnostics


class _AsyncFacade:
    def __init__(self) -> None:
        self.calls: list[tuple[str, RetrievalRequest, dict[str, object]]] = []
        self.outcome = _DebugSemanticRetrieval().search_sync_with_diagnostics("query")[0]

    async def retrieve(
        self,
        request: RetrievalRequest,
        *,
        filters: dict[str, object],
    ) -> RetrievalResult[SimpleNamespace]:
        self.calls.append(("retrieve", request, filters))
        return RetrievalResult(items=(self.outcome,))

    async def search_with_diagnostics(
        self,
        request: RetrievalRequest,
        *,
        filters: dict[str, object],
        debug: bool,
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        self.calls.append(("search_with_diagnostics", request, filters))
        assert debug is True
        diagnostics = SimpleNamespace(
            timing_ms={"total": 1.0, "search": 0.5},
            to_payload=lambda: {
                "timing_ms": {"total": 1.0, "search": 0.5},
                "degraded": False,
            },
        )
        return self.outcome, diagnostics


def test_search_use_case_debug_includes_bounded_search_evidence() -> None:
    """Carry raw SearchKernel evidence into debug results without changing compact mode."""
    retrieval = _DebugSemanticRetrieval()
    ctx = MemoryReadDependencies(
        workspace_id="workspace-1",
        relational_search=cast(
            MemorySearchPort,
            SimpleNamespace(get_health=lambda: None),
        ),
        memory_retrieval=retrieval,
    )
    telemetry = cast(RetrievalTelemetryPort, SimpleNamespace(record_search=lambda **_: None))

    payload = SearchMemoryRecordsUseCase(ctx, telemetry).execute(
        {
            "query": "semantic retrieval",
            "workspace_id": None,
            "limit": 5,
            "adaptive_limit": True,
            "memory_type": None,
            "status": None,
            "tags": (),
            "include_superseded": False,
            "debug": True,
        }
    )

    evidence = payload["results"][0]["ranking_debug"]["evidence"]
    assert evidence["lanes"] == ["keyword", "semantic"]
    assert evidence["normalized_score"] == 0.75
    assert len(evidence["excerpts"]) == 1
    assert len(evidence["excerpts"][0]["content"]) == 240


@pytest.mark.asyncio
async def test_async_search_service_uses_typed_facade_for_compact_and_debug_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route both public async response modes through the typed facade contract."""
    facade = _AsyncFacade()
    monkeypatch.setattr(
        "mcp_memory.application.memory_use_cases.build_memory_retrieval_facade",
        lambda *args, **kwargs: facade,
    )
    typed_health = SimpleNamespace(
        get_health=lambda: SimpleNamespace(
            repair_wait_count=0,
            last_repair_wait_seconds=0.0,
        )
    )
    legacy_search = SimpleNamespace(
        get_health=lambda: pytest.fail("legacy search health should not be called")
    )
    ctx = cast(
        MemoryReadDependencies,
        SimpleNamespace(
            workspace_id="workspace-1",
            repository=object(),
            relational_search=cast(MemorySearchPort, legacy_search),
            search_health=cast(SearchHealthPort, typed_health),
            memory_retrieval=None,
            config=None,
            read_cache=None,
            read_cache_validation=None,
            memory_id_resolution=None,
            vector_store=None,
            embedder=None,
            embedding_maintenance=None,
            surface_tracker=None,
        ),
    )
    telemetry = cast(RetrievalTelemetryPort, SimpleNamespace(record_search=lambda **_: None))
    use_case = SearchMemoryRecordsUseCase(ctx, telemetry)
    arguments = {
        "query": "semantic retrieval",
        "workspace_id": None,
        "limit": 5,
        "adaptive_limit": True,
        "memory_type": None,
        "status": None,
        "tags": (),
        "include_superseded": False,
        "debug": False,
    }

    compact_payload = await use_case.execute_async(arguments)

    assert facade.calls[0][0] == "retrieve"
    assert facade.calls[0][1] == RetrievalRequest(
        query="semantic retrieval",
        limit=5,
        adaptive_limit=True,
    )
    assert facade.calls[0][2] == {
        "_ranking_workspace_id": "workspace-1",
    }
    assert compact_payload["results"][0]["summary"] == "semantic summary"
    assert "timing_ms" not in compact_payload

    arguments["debug"] = True
    debug_payload = await use_case.execute_async(arguments)

    assert facade.calls[1][0] == "search_with_diagnostics"
    assert debug_payload["search_diagnostics"]["degraded"] is False
    assert debug_payload["search_diagnostics"]["timing_ms"] == debug_payload["timing_ms"]
