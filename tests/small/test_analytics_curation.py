from __future__ import annotations

import pytest

from mcp_memory.management.analytics_curation import build_curation_metrics

pytestmark = pytest.mark.small


def test_curation_metrics_pass_explicit_query_adapter_to_runner() -> None:
    seen: list[object] = []

    class ExplicitAdapter:
        def adapt_query(self, query: str) -> str:
            return query

        def uses_sqlite_connection_api(self) -> bool:
            return False

        def fetchall(self, db_manager, query, params=None):
            seen.append(db_manager)
            return []

    db_manager = object()
    metrics = build_curation_metrics(db_manager, query_adapter=ExplicitAdapter(), now=0.0)

    assert metrics.run_states == {}
    assert len(seen) == 6
    assert all(manager is db_manager for manager in seen)
