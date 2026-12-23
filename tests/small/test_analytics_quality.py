from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from mcp_memory.management.analytics_quality import build_quality_drilldown
from mcp_memory.management.reporting_rows import ScopedMemoryRow

pytestmark = pytest.mark.small


def test_quality_drilldown_lists_records_for_each_quality_signal() -> None:
    """Each quality signal counts the memories that trip it and lists their records, which the quality-cleanup command reads."""
    now = datetime(2026, 4, 11, 12, 0, tzinfo=UTC)
    memory_rows = [
        ScopedMemoryRow(
            id="memory-trace",
            title="task_complete: deduplicator-1",
            summary="Concrete summary.",
            memory_type="fact",
            status="active",
            content_bytes=128,
            created_at=now - timedelta(hours=4),
            updated_at=now - timedelta(hours=3),
        ),
        ScopedMemoryRow(
            id="memory-observation",
            title="Broad observation",
            summary="Covers several related findings.",
            memory_type="observation",
            status="active",
            content_bytes=96,
            created_at=now - timedelta(hours=3),
            updated_at=now - timedelta(hours=2),
        ),
        ScopedMemoryRow(
            id="memory-oversized",
            title="Oversized durable memory",
            summary="Detailed but concrete summary.",
            memory_type="fact",
            status="active",
            content_bytes=4_200,
            tags=["durable"],
            has_split_lineage=True,
            created_at=now - timedelta(hours=2),
            updated_at=now - timedelta(hours=1),
        ),
        ScopedMemoryRow(
            id="memory-tagged-observation",
            title="Tagged observation",
            summary="Concrete summary.",
            memory_type="observation",
            status="active",
            content_bytes=128,
            tags=["tagged", "quality"],
            created_at=now - timedelta(minutes=45),
            updated_at=now - timedelta(minutes=30),
        ),
    ]

    drilldown = build_quality_drilldown(memory_rows)

    drilldown_counts = {signal.key: signal.count for signal in drilldown.signals}
    assert drilldown_counts == {
        "trace_like_memory_count": 1,
        "generic_summary_count": 1,
        "untagged_observation_count": 1,
        "oversized_memory_count": 1,
    }
    trace_like_records = next(signal.records for signal in drilldown.signals if signal.key == "trace_like_memory_count")
    oversized_records = next(signal.records for signal in drilldown.signals if signal.key == "oversized_memory_count")
    assert trace_like_records[0].title == "task_complete: deduplicator-1"
    assert oversized_records[0].tags == ["durable"]
