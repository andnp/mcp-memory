from __future__ import annotations

from mcp_memory.management.analytics_common import _datetime_to_timestamp
from mcp_memory.management.models import (
    NerdQualityDrilldownPayload,
    NerdQualityMemoryRowPayload,
    NerdQualitySignalDrilldownPayload,
)
from mcp_memory.management.reporting_rows import ScopedMemoryRow

_QUALITY_SIGNAL_DEFS: tuple[tuple[str, str], ...] = (
    ("trace_like_memory_count", "Trace-like memories"),
    ("generic_summary_count", "Generic summaries"),
    ("untagged_observation_count", "Untagged observations"),
    ("oversized_memory_count", "Oversized memories"),
)


def build_quality_drilldown(memory_rows: list[ScopedMemoryRow], *, limit_per_signal: int = 12) -> NerdQualityDrilldownPayload:
    if not memory_rows:
        return NerdQualityDrilldownPayload()

    signals: list[NerdQualitySignalDrilldownPayload] = []
    for key, label in _QUALITY_SIGNAL_DEFS:
        rows = [row for row in memory_rows if key in _quality_signal_keys_for_row(row)]
        rows.sort(
            key=lambda row: (
                -(_datetime_to_timestamp(row.updated_at) or 0.0),
                row.title.lower(),
                row.id,
            )
        )
        signals.append(
            NerdQualitySignalDrilldownPayload(
                key=key,
                label=label,
                count=len(rows),
                records=[_build_quality_memory_row(row) for row in rows[:limit_per_signal]],
            )
        )
    return NerdQualityDrilldownPayload(signals=signals)


def _normalize_quality_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().lower().split())


def _looks_like_trace_title(title: str) -> bool:
    return title.startswith("task_complete") or title.startswith("task complete") or title.startswith("task_complete_record")


def _quality_signal_keys_for_row(row: ScopedMemoryRow) -> list[str]:
    keys: list[str] = []
    if _looks_like_trace_title(_normalize_quality_text(row.title)):
        keys.append("trace_like_memory_count")
    if _normalize_quality_text(row.summary).startswith("covers "):
        keys.append("generic_summary_count")
    if row.memory_type == "observation" and not row.tags:
        keys.append("untagged_observation_count")
    if row.content_bytes >= 4_000:
        keys.append("oversized_memory_count")
    return keys


def _build_quality_memory_row(row: ScopedMemoryRow) -> NerdQualityMemoryRowPayload:
    return NerdQualityMemoryRowPayload(
        memory_id=row.id,
        title=row.title,
        summary=row.summary,
        memory_type=row.memory_type,
        status=row.status,
        updated_at="" if row.updated_at is None else row.updated_at.isoformat(),
        tags=list(row.tags),
    )


