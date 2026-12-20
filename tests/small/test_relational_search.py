from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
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
from tests.small.maintenance_read_repository_contract import (
    assert_maintenance_read_preserves_telemetry,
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


def test_read_memory_preserves_access_and_superseded_breadcrumbs(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    service = RelationalMemorySearchService(repository, Config())
    old_fact = repository.create_memory(
        title="SQLite fact",
        content="Use SQLite locally.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    current_fact = repository.create_memory(
        title="SQLite fact refined",
        content="Use SQLite locally with WAL mode.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert old_fact is not None and current_fact is not None
    repository.add_link(current_fact.id, old_fact.id, "SUPERSEDES")
    repository.record_access(
        current_fact.id,
        access_score=4.0,
        accessed_at=(datetime.now(UTC) - timedelta(days=7)).isoformat(),
    )

    result = service.read_memory(current_fact.id)

    assert result is not None
    assert result.record.id == current_fact.id
    assert result.record.access_score > 2.9
    assert result.record.read_count == 1
    assert [memory.id for memory in result.superseded] == [old_fact.id]


def test_maintenance_peek_preserves_telemetry(db_manager) -> None:
    repository = RelationalMemoryRepository(db_manager)
    service = RelationalMemorySearchService(repository, Config())
    record = repository.create_memory(
        title="Maintenance note",
        content="Authoritative maintenance content.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None
    repository.record_access(
        record.id,
        access_score=4.0,
        accessed_at="2026-07-14T12:00:00+00:00",
        increment_read_count=True,
    )
    repository.touch_last_surfaced([record.id], "2026-07-14T12:01:00+00:00")

    result = assert_maintenance_read_preserves_telemetry(
        repository,
        [record.id],
        lambda: service.peek_memory(record.id),
    )

    assert result is not None
    assert result.record == repository.get_memory(record.id)


def test_maintenance_search_returns_full_context_without_telemetry_changes(
    db_manager,
) -> None:
    repository = RelationalMemoryRepository(db_manager)
    service = RelationalMemorySearchService(repository, Config())
    record = repository.create_memory(
        title="Maintenance search candidate",
        content="Authoritative maintenance investigation content.",
        summary="Maintenance candidate summary.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None

    results = assert_maintenance_read_preserves_telemetry(
        repository,
        [record.id],
        lambda: service.search_memories_for_maintenance(
            "authoritative investigation",
            workspace_id="workspace-alpha",
            memory_type="fact",
            limit=10,
        ),
    )

    assert [result.record.id for result in results] == [record.id]
    assert results[0].relationships == {
        "outgoing": repository.get_links(record.id, "outgoing"),
        "incoming": repository.get_links(record.id, "incoming"),
    }


def test_maintenance_search_batches_context_hydration_and_preserves_filters(
    db_manager,
) -> None:
    repository = RelationalMemoryRepository(db_manager)
    old = repository.create_memory(
        title="Legacy batch maintenance fact",
        content="Legacy batch maintenance details.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
        tags=["legacy"],
        created_at="2026-07-14T12:01:00+00:00",
        updated_at="2026-07-14T12:01:00+00:00",
    )
    current = repository.create_memory(
        title="Current batch maintenance fact",
        content="Current batch maintenance details.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
        tags=["current", "maintenance"],
        created_at="2026-07-14T12:03:00+00:00",
        updated_at="2026-07-14T12:03:00+00:00",
    )
    peer = repository.create_memory(
        title="Peer batch maintenance fact",
        content="Peer batch maintenance details.",
        memory_type="fact",
        workspace_ids=["workspace-alpha", "workspace-beta"],
        tags=["maintenance", "peer"],
        created_at="2026-07-14T12:02:00+00:00",
        updated_at="2026-07-14T12:02:00+00:00",
    )
    cross_workspace = repository.create_memory(
        title="Cross workspace batch maintenance fact",
        content="This should be filtered out.",
        memory_type="fact",
        workspace_ids=["workspace-beta"],
    )
    other_type = repository.create_memory(
        title="Batch maintenance plan",
        content="This plan should be filtered out.",
        memory_type="plan",
        workspace_ids=["workspace-alpha"],
    )
    stale = repository.create_memory(
        title="Stale batch maintenance fact",
        content="This stale fact should be filtered out.",
        memory_type="fact",
        status="stale",
        workspace_ids=["workspace-alpha"],
    )
    supporter = repository.create_memory(
        title="Batch maintenance supporter",
        content="Supports the current fact.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert (
        old is not None
        and current is not None
        and peer is not None
        and cross_workspace is not None
        and other_type is not None
        and stale is not None
        and supporter is not None
    )
    repository.add_link(current.id, old.id, "SUPERSEDES", "Current replaces legacy")
    repository.add_link(supporter.id, current.id, "DEPENDS_ON", "Support for current")

    expected_ids = repository._search_keyword_memory_ids(
        "batch maintenance",
        workspace_id="workspace-alpha",
        memory_type="fact",
        status="active",
        include_superseded=True,
        limit=10,
    )
    queries: list[str] = []
    connection = db_manager.get_connection()
    connection.set_trace_callback(queries.append)
    try:
        contexts = repository.search_memories_for_maintenance(
            "batch maintenance",
            workspace_id="workspace-alpha",
            memory_type="fact",
            status="active",
            include_superseded=True,
            limit=10,
        )
    finally:
        connection.set_trace_callback(None)

    assert [context.record.id for context in contexts] == expected_ids
    assert cross_workspace.id not in expected_ids
    assert other_type.id not in expected_ids
    assert stale.id not in expected_ids
    assert contexts == [repository.peek_memory(memory_id) for memory_id in expected_ids]
    assert contexts[0].record.workspace_ids == ["workspace-alpha"]
    assert contexts[0].record.tags == ["current", "maintenance"]
    assert [record.id for record in contexts[0].superseded] == [old.id]
    assert contexts[0].superseded[0].workspace_ids == ["workspace-alpha"]
    assert contexts[0].superseded[0].tags == ["legacy"]
    assert contexts[0].relationships["incoming"] == repository.get_links(
        current.id,
        "incoming",
    )
    application_queries = [query for query in queries if not query.startswith("--")]
    assert len(application_queries) <= 8
    assert not any("WHERE memory_id = ?" in query for query in application_queries)


def test_maintenance_search_skips_missing_and_empty_hydration_ids(
    db_manager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = RelationalMemoryRepository(db_manager)
    record = repository.create_memory(
        title="Hydration presence check",
        content="A record used to check missing hydration rows.",
        memory_type="fact",
        workspace_ids=["workspace-alpha"],
    )
    assert record is not None

    monkeypatch.setattr(
        repository,
        "_search_keyword_memory_ids",
        lambda *args, **kwargs: ["missing-memory", record.id],
    )
    assert [context.record.id for context in repository.search_memories_for_maintenance("ignored")] == [
        record.id
    ]

    monkeypatch.setattr(repository, "_search_keyword_memory_ids", lambda *args, **kwargs: [])
    assert repository.search_memories_for_maintenance("ignored") == []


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
