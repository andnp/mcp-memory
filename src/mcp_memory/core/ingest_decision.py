from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from mcp_memory.core.curator_preservation import straighten_quotes
from mcp_memory.core.ports.memory import parse_memory_ref

CREATE_MEMORY_TYPES = ("observation", "fact", "plan", "reflection")
MIN_QUOTE_CHARS = 20
_ISO_DATE_PATTERN = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")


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


def parse_decision_set(
    payload: Mapping[str, object],
    *,
    thoughts: Sequence[IngestThought],
    candidates: Sequence[IngestCandidate],
):
    items = payload.get("decisions")
    if not isinstance(items, list):
        raise ValueError("provider response has no decisions list")
    claimed = [(item, _entry_ids(item)) for item in items if isinstance(item, dict)]
    thoughts_by_id = {thought.entry_id: thought for thought in thoughts}
    counts = Counter(entry_id for _, entry_ids in claimed for entry_id in entry_ids)
    offered = {key: item for item in candidates for key in (item.ref, item.memory_id)}

    decisions: list[IngestDecision] = []
    rejections: list[IngestRejection] = []
    for item, entry_ids in claimed:
        known = tuple(entry_id for entry_id in entry_ids if entry_id in thoughts_by_id)
        if not entry_ids or any(type(value) is not int for value in item["entry_ids"]):
            rejections.append(IngestRejection(known, "entry_ids must be a non-empty list of integers"))
            continue
        if known != entry_ids:
            rejections.append(IngestRejection(known, "decision names an unclaimed entry id"))
            continue
        if any(counts[entry_id] > 1 for entry_id in entry_ids):
            rejections.append(IngestRejection(known, "entry id decided more than once"))
            continue
        try:
            sources = tuple(thoughts_by_id[entry_id] for entry_id in entry_ids)
            decisions.append(parse_decision(item, thoughts=sources, offered=offered))
        except ValueError as error:
            rejections.append(IngestRejection(known, str(error)))

    missing = tuple(entry_id for entry_id in thoughts_by_id if not counts[entry_id])
    if missing:
        rejections.append(IngestRejection(missing, "no decision returned"))
    return IngestDecisionSet(tuple(decisions), _release_once(rejections))


def _release_once(rejections: Sequence[IngestRejection]):
    released: set[int] = set()
    unique: list[IngestRejection] = []
    for rejection in rejections:
        entry_ids = tuple(entry_id for entry_id in rejection.entry_ids if entry_id not in released)
        released.update(entry_ids)
        unique.append(IngestRejection(entry_ids, rejection.reason))
    return tuple(unique)


def _entry_ids(item: Mapping[str, object]):
    values = item.get("entry_ids")
    if not isinstance(values, list):
        return ()
    return tuple(dict.fromkeys(value for value in values if type(value) is int))


def parse_decision(
    item: Mapping[str, object],
    *,
    thoughts: Sequence[IngestThought],
    offered: Mapping[str, IngestCandidate],
):
    entry_ids = tuple(thought.entry_id for thought in thoughts)
    sources = [text for thought in thoughts for text in (thought.content, thought.recorded)]
    action = item.get("action")
    if action == "ignore":
        return IgnoreDecision(entry_ids, _required_text(item, "reason"))
    if action == "create":
        memory_type = str(item.get("memory_type")).strip()
        decision = CreateDecision(
            entry_ids,
            title=_required_text(item, "title"),
            summary=_required_text(item, "summary"),
            content=_required_text(item, "content"),
            tags=_tags(item.get("tags")),
            # The type is only a label, not worth another model call.
            memory_type=memory_type if memory_type in CREATE_MEMORY_TYPES else "observation",
        )
        _require_known_dates((decision.title, decision.summary, decision.content), sources)
        return decision
    if action == "match":
        candidate = _offered_candidate(item, offered)
        return MatchDecision(
            entry_ids,
            candidate.memory_id,
            _required_text(item, "reason"),
            _stated_quote(item, candidate),
        )
    if action == "append":
        candidate = _offered_candidate(item, offered)
        corrected = item.get("corrected_summary")
        decision = AppendDecision(
            entry_ids,
            candidate.memory_id,
            _required_text(item, "content"),
            None if corrected in (None, "") else _required_text(item, "corrected_summary"),
        )
        _require_known_dates(
            (decision.content, decision.corrected_summary),
            [*sources, candidate.title, candidate.summary, candidate.content],
        )
        return decision
    raise ValueError(f"unknown action: {action}")


def _required_text(item: Mapping[str, object], field: str):
    value = item.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _tags(value: object):
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("tags must be a list")
    return tuple(tag.strip() for tag in value if isinstance(tag, str) and tag.strip())


def _offered_candidate(item: Mapping[str, object], offered: Mapping[str, IngestCandidate]):
    raw = str(item.get("memory_ref", "")).strip()
    number = parse_memory_ref(raw)
    candidate = offered.get(raw if number is None else f"mem-{number}")
    if candidate is None:
        raise ValueError(f"memory_ref was not offered as a candidate: {raw}")
    return candidate


def _stated_quote(item: Mapping[str, object], candidate: IngestCandidate):
    quote = _required_text(item, "quote")
    collapsed = " ".join(straighten_quotes(quote).split())
    if len(collapsed) < MIN_QUOTE_CHARS:
        raise ValueError(f"quote is shorter than {MIN_QUOTE_CHARS} characters")
    shown = (candidate.title, candidate.summary, candidate.content)
    if not any(collapsed in " ".join(straighten_quotes(text).split()) for text in shown):
        raise ValueError("quote is not in the candidate as shown")
    return quote


def _require_known_dates(written: Sequence[str | None], sources: Sequence[str]):
    known = {date for text in sources for date in _ISO_DATE_PATTERN.findall(text)}
    unknown = {date for text in written if text for date in _ISO_DATE_PATTERN.findall(text)} - known
    if unknown:
        raise ValueError(f"date not in the source thoughts or target memory: {', '.join(sorted(unknown))}")
