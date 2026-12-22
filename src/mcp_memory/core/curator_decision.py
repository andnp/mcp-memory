from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mcp_memory.core.curator_group import CuratorGroup, CuratorMemory
from mcp_memory.core.ports.memory import parse_memory_ref
from mcp_memory.core.write_quality import memory_write_quality_error

MIN_CONTENT_RATIO = 0.6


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


def parse_decision_set(payload: Mapping[str, object], *, group: CuratorGroup):
    items = payload.get("decisions")
    if not isinstance(items, list):
        raise ValueError("provider response has no decisions list")
    offered = {key: memory for memory in group.memories for key in (memory.ref, memory.memory_id)}
    claimed = [(item, _named_memories(item, offered)) for item in items if isinstance(item, dict)]
    counts = Counter(memory.memory_id for _, named in claimed for memory in named if memory is not None)

    decisions: list[CuratorDecision] = []
    rejections: list[CuratorRejection] = []
    for item, named in claimed:
        known = [memory for memory in named if memory is not None]
        known_ids = tuple(dict.fromkeys(memory.memory_id for memory in known))
        if not named or len(known) != len(named):
            rejections.append(CuratorRejection(known_ids, "decision names no memory or one that was not offered"))
            continue
        if any(counts[memory_id] > 1 for memory_id in known_ids):
            rejections.append(CuratorRejection(known_ids, "memory decided more than once"))
            continue
        try:
            decisions.append(parse_decision(item, targets=known, offered=offered))
        except ValueError as error:
            rejections.append(CuratorRejection(known_ids, str(error)))

    removed = _removed_ids(decisions)
    for decision in [item for item in decisions if isinstance(item, ArchiveDecision) and item.replaced_by in removed]:
        decisions.remove(decision)
        reason = "replaced_by names a memory this response archives, merges away or splits"
        rejections.append(CuratorRejection((decision.memory_id,), reason))

    missing = tuple(memory.memory_id for memory in group.memories if not counts[memory.memory_id])
    if missing:
        rejections.append(CuratorRejection(missing, "no decision returned"))
    return CuratorDecisionSet(tuple(decisions), _release_once(rejections))


def parse_decision(
    item: Mapping[str, object],
    *,
    targets: Sequence[CuratorMemory],
    offered: Mapping[str, CuratorMemory],
):
    target = targets[0]
    action = item.get("action")
    if action == "keep":
        return KeepDecision(target.memory_id, _required_text(item, "reason"))
    if action == "archive":
        return ArchiveDecision(target.memory_id, _required_text(item, "reason"), _replacement(item, offered))
    if action == "rewrite":
        text = _memory_text(item)
        _require_content_floor(text, targets)
        return RewriteDecision(target.memory_id, text, _required_text(item, "reason"))
    raise ValueError(f"unknown action: {action}")


def _replacement(item: Mapping[str, object], offered: Mapping[str, CuratorMemory]):
    value = item.get("replaced_by")
    if value in (None, ""):
        return None
    memory = _offered_memory(value, offered)
    if memory is None:
        raise ValueError(f"replaced_by was not offered: {value}")
    return memory.memory_id


def _removed_ids(decisions: Sequence[CuratorDecision]):
    removed: set[str] = set()
    for decision in decisions:
        if isinstance(decision, ArchiveDecision | SplitDecision):
            removed.add(decision.memory_id)
        elif isinstance(decision, MergeDecision):
            removed.update(decision.source_ids)
    return removed


def _named_memories(item: Mapping[str, object], offered: Mapping[str, CuratorMemory]):
    raw = [item.get("memory_ref")]
    if item.get("action") == "merge":
        sources = item.get("source_refs")
        raw.extend(sources if isinstance(sources, list) else [None])
    return [_offered_memory(value, offered) for value in raw if value is not None]


def _offered_memory(value: object, offered: Mapping[str, CuratorMemory]):
    raw = str(value).strip()
    number = parse_memory_ref(raw)
    return offered.get(raw if number is None else f"mem-{number}")


def _release_once(rejections: Sequence[CuratorRejection]):
    released: set[str] = set()
    unique: list[CuratorRejection] = []
    for rejection in rejections:
        memory_ids = tuple(memory_id for memory_id in rejection.memory_ids if memory_id not in released)
        released.update(memory_ids)
        unique.append(CuratorRejection(memory_ids, rejection.reason))
    return tuple(unique)


def _required_text(item: Mapping[str, object], field: str):
    value = item.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _memory_text(item: Mapping[str, object]):
    tags = item.get("tags")
    if not isinstance(tags, list):
        raise ValueError("tags must be a list")
    text = MemoryText(
        title=_required_text(item, "title"),
        summary=_required_text(item, "summary"),
        content=_required_text(item, "content"),
        tags=tuple(tag.strip() for tag in tags if isinstance(tag, str) and tag.strip()),
    )
    quality_error = memory_write_quality_error(title=text.title, content=text.content, summary=text.summary)
    if quality_error is not None:
        raise ValueError(quality_error)
    return text


def _require_content_floor(text: MemoryText, targets: Sequence[CuratorMemory]):
    longest = max(len(memory.content.strip()) for memory in targets)
    if len(text.content) < MIN_CONTENT_RATIO * longest:
        raise ValueError(f"content is shorter than {MIN_CONTENT_RATIO:.0%} of the longest text it replaces")
