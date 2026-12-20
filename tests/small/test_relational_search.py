from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pytest
from searchkernel.runtime import clear_query_embedding_cache
from searchkernel.search.record_pipeline import RecordSearchResult

from mcp_memory.config import Config
from mcp_memory.core.ports import (
    EmbeddingMaintenancePort,
    MemoryIDResolutionPort,
    ReadCacheValidationPort,
    SearchHealthPort,
    StartupHealthPort,
)
from mcp_memory.embeddings import SQLiteVectorStore
from mcp_memory.integrations.memory_retrieval import (
    MemoryRetrievalPort,
)
from mcp_memory.relational.repository import RelationalMemoryRepository
from mcp_memory.relational.search import (
    RelationalMemorySearchService,
    SearchExecutionDiagnostics,
    _to_relational_search_result,
)

pytestmark = pytest.mark.small


class _FakeEmbedder:
    model_name = "fake-model"
    dim = 2

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture(autouse=True)
def _clear_query_embedding_cache() -> Iterator[None]:
    clear_query_embedding_cache()
    yield
    clear_query_embedding_cache()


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


def test_service_satisfies_search_health_capability(db_manager) -> None:
    """Expose semantic health through the typed search health capability."""
    repository = RelationalMemoryRepository(db_manager)
    service = RelationalMemorySearchService(repository, Config())

    assert isinstance(service, SearchHealthPort)
    health = cast(SearchHealthPort, service).get_health()

    assert health.available is False


def test_service_satisfies_startup_health_capability(db_manager) -> None:
    """Expose startup integrity checks through the typed startup capability."""
    repository = RelationalMemoryRepository(db_manager)
    service = RelationalMemorySearchService(repository, Config())

    assert isinstance(service, StartupHealthPort)
    health = cast(StartupHealthPort, service).run_startup_health_check()

    assert health.available is False
    assert health.last_integrity_check_at is not None


def test_embedding_health_and_rebuild_remain_service_owned(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    vector_store = SQLiteVectorStore(db_manager)
    service = RelationalMemorySearchService(
        repository,
        Config(),
        embedder=_FakeEmbedder(),
        vector_store=vector_store,
    )
    record = repository.create_memory(
        title="Identity policy",
        content="Authentication token rotation and credential policy.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None

    assert isinstance(service, EmbeddingMaintenancePort)
    result = cast(EmbeddingMaintenancePort, service).rebuild_semantic_index()
    health = service.get_health()

    assert result["rebuilt"] is True
    records_indexed = result["records_indexed"]
    assert isinstance(records_indexed, int) and records_indexed >= 1
    assert vector_store.get(
        source_kind="memory",
        source_id=record.id,
        model_name=_FakeEmbedder.model_name,
    ) is not None
    assert health.rebuild_count == 1
    assert health.available is True


def test_service_resolves_ids_and_cache_tokens_through_authoritative_repository(
    db_manager,
) -> None:
    repository = RelationalMemoryRepository(db_manager)
    service = RelationalMemorySearchService(repository, Config())
    record = repository.create_memory(
        title="Cache token note",
        content="Read cache validation.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None

    assert isinstance(service, ReadCacheValidationPort)
    assert isinstance(service, MemoryIDResolutionPort)
    tokens = cast(ReadCacheValidationPort, service).get_read_cache_validation_tokens(
        [record.id]
    )

    assert cast(MemoryIDResolutionPort, service).resolve_memory_id(record.id) == record.id
    assert record.id in tokens
