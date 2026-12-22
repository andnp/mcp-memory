"""Experimental policy builders over a real Postgres scratch database."""

from __future__ import annotations

import pytest

from benchmarks.search_quality import (
    SearchQualityCorpus,
    build_local_policy_builders,
    load_corpus,
    run_policy_comparison,
    seed_search_quality_records,
)
from mcp_memory.config import Config, SearchKernelConfig
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository
from mcp_memory.storage.postgres_vector_store import PostgresVectorStore

pytestmark = pytest.mark.medium


def test_local_builders_default_to_baseline_and_stable_metadata(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Build only baseline by default with reproducible policy metadata."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    label_to_id = seed_search_quality_records(repository)
    builders = build_local_policy_builders(
        repository,
        label_to_id,
        vector_store=PostgresVectorStore(postgres_manager),
    )

    assert builders.calibrated_fusion_builder is None
    assert builders.query_expansion_builder is None
    assert builders.reranking_builder is None
    assert list(builders.identities) == ["baseline"]
    assert builders.metadata() == {
        "baseline": {
            "policy": "baseline",
            "identity": "mcp-memory-search-quality-v1:baseline",
            "fingerprint": "baseline",
        }
    }
    assert builders.baseline_builder() is not builders.baseline_builder()


def test_local_builders_apply_requested_config_overrides(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Construct requested experimental policies without changing the base config."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    label_to_id = seed_search_quality_records(repository)
    config = Config(
        searchkernel=SearchKernelConfig(query_expansion_policy="synonym")
    )
    builders = build_local_policy_builders(
        repository,
        label_to_id,
        vector_store=PostgresVectorStore(postgres_manager),
        config=config,
        requested_policies=("calibrated_fusion", "query_expansion"),
    )

    assert builders.calibrated_fusion_builder is not None
    assert builders.query_expansion_builder is not None
    assert set(builders.identities) == {
        "baseline",
        "calibrated_fusion",
        "query_expansion",
    }
    assert builders.identities["baseline"].fingerprint == "baseline"
    assert (
        builders.identities["calibrated_fusion"].fingerprint
        == "calibrated-fusion"
    )
    assert (
        builders.identities["query_expansion"].fingerprint
        == "query-expansion:synonym"
    )
    assert config.searchkernel.active_feature_fingerprint() == (
        "rerank:cross_encoder:10:cross-encoder/ms-marco-MiniLM-L-6-v2:blend0.75"
    )

    comparison = run_policy_comparison(
        load_corpus(),
        **builders.comparison_kwargs(),
    )
    assert all(
        report.status == "completed"
        for report in comparison.policies[:3]
    )
    assert all(
        report.metrics is not None
        for report in comparison.policies[:3]
    )
    assert [
        report.policy_fingerprint for report in comparison.policies[:3]
    ] == [
        builders.identities[policy].fingerprint
        for policy in ("baseline", "calibrated_fusion", "query_expansion")
    ]
    assert all(
        report.corpus_fingerprint == comparison.corpus_fingerprint
        for report in comparison.policies
    )
    assert all(
        report.diagnostics_complete for report in comparison.policies[:3]
    )


def test_local_builder_reranking_is_skipped_without_dependency(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Leave reranking unbuilt when the local adapter has no reranker."""
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    label_to_id = seed_search_quality_records(repository)
    builders = build_local_policy_builders(
        repository,
        label_to_id,
        vector_store=PostgresVectorStore(postgres_manager),
        requested_policies=("reranking",),
    )
    comparison = run_policy_comparison(
        SearchQualityCorpus(version="empty", entries=()),
        baseline_builder=builders.baseline_builder,
        calibrated_fusion_builder=builders.calibrated_fusion_builder,
        query_expansion_builder=builders.query_expansion_builder,
        reranking_builder=builders.reranking_builder,
    )

    reranking = comparison.by_policy["reranking"]
    assert builders.reranking_builder is None
    assert reranking.status == "skipped"
    assert reranking.skip_reason == "builder_not_supplied"
