from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from mcp_memory.core.ingest_decision import IngestBatch, IngestCandidate, IngestThought
from mcp_memory.core.ports.memory import MemoryRecord, format_memory_ref
from mcp_memory.core.retrieval import MAX_RETRIEVAL_QUERY_LENGTH

CANDIDATES_PER_THOUGHT = 5
CANDIDATE_EXCERPT_CHARS = 2_000


class SearchHit(Protocol):
    @property
    def memory_id(self) -> str: ...


class CandidateSearch(Protocol):
    def search_memories(
        self,
        query: str,
        *,
        limit: int,
        ranking_workspace_id: str | None,
        status: str,
        side_effect_free: bool,
    ) -> Sequence[SearchHit]: ...


class CandidateReader(Protocol):
    def get_memory(self, memory_id: str) -> MemoryRecord | None: ...


def gather_candidates(search: CandidateSearch, reader: CandidateReader, thoughts: Sequence[IngestThought]):
    candidates: dict[str, IngestCandidate] = {}
    hits: dict[int, tuple[str, ...]] = {}
    for thought in thoughts:
        found = search.search_memories(
            thought.content[:MAX_RETRIEVAL_QUERY_LENGTH],
            limit=CANDIDATES_PER_THOUGHT,
            ranking_workspace_id=thought.workspace_id,
            status="active",
            side_effect_free=True,
        )
        refs: list[str] = []
        for hit in found:
            if hit.memory_id not in candidates:
                record = reader.get_memory(hit.memory_id)
                if record is None:
                    continue
                candidates[hit.memory_id] = _candidate(record)
            refs.append(candidates[hit.memory_id].ref)
        hits[thought.entry_id] = tuple(refs)
    return IngestBatch(tuple(thoughts), tuple(candidates.values()), hits)


def _candidate(record: MemoryRecord):
    content = record.content
    if len(content) > CANDIDATE_EXCERPT_CHARS:
        marker = f"[excerpt: first {CANDIDATE_EXCERPT_CHARS} of {len(content)} chars]"
        content = f"{content[:CANDIDATE_EXCERPT_CHARS]}\n{marker}"
    return IngestCandidate(
        memory_id=record.id,
        ref=format_memory_ref(record.memory_ref) or record.id,
        title=record.title,
        summary=record.summary or "",
        memory_type=record.type,
        tags=tuple(record.tags),
        content=content,
    )
