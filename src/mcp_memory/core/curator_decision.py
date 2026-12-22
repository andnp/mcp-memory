from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MemoryText:
    title: str
    summary: str
    content: str
    tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class KeepDecision:
    memory_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class RewriteDecision:
    memory_id: str
    text: MemoryText
    reason: str


@dataclass(frozen=True, slots=True)
class MergeDecision:
    canonical_id: str
    source_ids: tuple[str, ...]
    text: MemoryText
    reason: str


@dataclass(frozen=True, slots=True)
class SplitDecision:
    memory_id: str
    parts: tuple[MemoryText, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class ArchiveDecision:
    memory_id: str
    reason: str
    replaced_by: str | None = None


CuratorDecision = KeepDecision | RewriteDecision | MergeDecision | SplitDecision | ArchiveDecision


@dataclass(frozen=True, slots=True)
class CuratorRejection:
    memory_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class CuratorDecisionSet:
    decisions: tuple[CuratorDecision, ...]
    rejections: tuple[CuratorRejection, ...]
