"""In-process search-quality benchmark over a real Postgres scratch database."""

from __future__ import annotations

import pytest

from benchmarks.search_quality import load_corpus, run_in_process
from mcp_memory.config import Config, SearchKernelConfig
from mcp_memory.storage.postgres_connection import PostgresConnectionManager

pytestmark = pytest.mark.medium


def test_search_quality_in_process_runner_is_corpus_ordered(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Run the versioned corpus through the Postgres search path in corpus order."""
    corpus = load_corpus()

    metrics = run_in_process(corpus, connection_manager=postgres_manager)

    assert metrics.corpus_version == corpus.version
    assert [case.evaluation_label for case in metrics.cases] == [
        entry.evaluation_label for entry in corpus.entries
    ]
    assert metrics.hit_at_1 == 1.0
    assert metrics.hit_at_5 == 1.0


def test_search_quality_in_process_runner_uses_local_search_path(
    postgres_manager: PostgresConnectionManager,
) -> None:
    """Exercise the real local benchmark path without external services.

    Reranking is disabled here: this deterministic corpus is scored against
    a fake in-test scorer stub (see conftest.py), which has no real relevance
    judgment and would only degrade the labeled Hit@1/Hit@5 baseline. Real
    cross-encoder quality needs a live, model-backed run, not this suite.
    """
    metrics = run_in_process(
        load_corpus(),
        config=Config(searchkernel=SearchKernelConfig(rerank_policy="disabled", rerank_budget=0)),
        connection_manager=postgres_manager,
    )

    assert metrics.corpus_version == "search-quality-v1"
    assert metrics.query_count == 12
    assert metrics.hit_at_1 == 1.0
    assert metrics.hit_at_5 == 1.0
    assert all(case.latency_ms is not None for case in metrics.cases)
    assert metrics.semantic_abstention_rate is None
