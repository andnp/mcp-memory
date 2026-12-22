from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True, slots=True)
class IngestThought:
    entry_id: int
    content: str
    workspace_id: str | None
    timestamp: float

    @property
    def recorded(self):
        return datetime.fromtimestamp(self.timestamp, tz=UTC).strftime("%Y-%m-%d %H:%M")


@dataclass(frozen=True, slots=True)
class IngestCandidate:
    memory_id: str
    ref: str
    title: str
    summary: str
    memory_type: str
    tags: tuple[str, ...]
    content: str


@dataclass(frozen=True, slots=True)
class IngestBatch:
    thoughts: tuple[IngestThought, ...]
    candidates: tuple[IngestCandidate, ...]
    hits: Mapping[int, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class IgnoreDecision:
    entry_ids: tuple[int, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class MatchDecision:
    entry_ids: tuple[int, ...]
    memory_id: str
    reason: str
    quote: str


@dataclass(frozen=True, slots=True)
class AppendDecision:
    entry_ids: tuple[int, ...]
    memory_id: str
    content: str
    corrected_summary: str | None


@dataclass(frozen=True, slots=True)
class CreateDecision:
    entry_ids: tuple[int, ...]
    title: str
    summary: str
    content: str
    tags: tuple[str, ...]
    memory_type: str


IngestDecision = IgnoreDecision | MatchDecision | AppendDecision | CreateDecision


@dataclass(frozen=True, slots=True)
class IngestRejection:
    entry_ids: tuple[int, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class IngestDecisionSet:
    decisions: tuple[IngestDecision, ...]
    rejections: tuple[IngestRejection, ...]
