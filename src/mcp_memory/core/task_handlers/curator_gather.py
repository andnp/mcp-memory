from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import UUID

from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_identity import graph_token, record_token
from mcp_memory.core.curator_group import CuratorGroup, CuratorLink, CuratorMemory
from mcp_memory.core.ports.memory import MemoryRecord, format_memory_ref
from mcp_memory.core.sampling import COLD_STORAGE_STRATEGY
from mcp_memory.core.task_handlers import curator_support
from mcp_memory.core.task_handlers.maintenance_framework import sample_maintenance_candidates
from mcp_memory.core.tasks import TaskRecord

MAX_GROUP_SIZE = 5
NEIGHBOUR_SEARCH_LIMIT = 8
# 99.9% of unrelated pairs score below 0.65, and three quarters of past merges score above 0.75.
NEIGHBOUR_SIMILARITY_FLOOR = 0.75
# Archived memories keep their embeddings and the index cannot filter them by status, so search wider than the answer.
NEIGHBOUR_CANDIDATE_POOL = 4 * NEIGHBOUR_SEARCH_LIMIT


class SearchHit(Protocol):
    @property
    def memory_id(self) -> str: ...

    @property
    def score(self) -> float: ...


class NeighbourSearch(Protocol):
    def search_memories(
        self,
        query: str,
        *,
        limit: int,
        ranking_workspace_id: str | None,
        status: str,
        side_effect_free: bool,
    ) -> Sequence[SearchHit]: ...


def select_curator_anchor(ctx: ApplicationContext, task: TaskRecord):
    """Return the sampling batch narrowed to the first eligible memory, or to none."""
    candidates = curator_support.collect_curator_backend_candidates(
        ctx, task, frontier_limit=curator_support.CURATOR_MAX_SEED_RECORDS
    )
    batch = sample_maintenance_candidates(
        ctx,
        task,
        candidates,
        allowed_strategies=curator_support.CURATOR_ALLOWED_STRATEGIES,
        limit=len(candidates),
        support_counts=curator_support.build_support_counts(ctx, candidates),
    )
    records = batch.records
    if batch.strategy_used == COLD_STORAGE_STRATEGY:
        cutoff = datetime.now(UTC) - timedelta(seconds=curator_support.CURATOR_COLD_RETIREMENT_SECONDS)
        records = [record for record in records if curator_support.is_cold_retirable(record, cutoff.isoformat())]
    # Eligibility costs several reads per memory, so only walk as far down the ranking as needed.
    # Protection comes first, so a protected memory gets no candidate state written for it.
    anchor = next(
        (
            record
            for record in records
            if not curator_support.is_protected(ctx, record.id)
            and curator_support.filter_curator_candidates(ctx, [record])
        ),
        None,
    )
    return replace(batch, records=[] if anchor is None else [anchor])


def gather_curator_group(ctx: ApplicationContext, task: TaskRecord, anchors: list[MemoryRecord]):
    """Complete the anchors with related memories, up to the group limit."""
    if ctx.repository is None or not anchors:
        return None
    records = anchors[:MAX_GROUP_SIZE]
    chosen_ids = {record.id for record in records}
    for record in _neighbours(ctx, records[0]):
        if len(records) == MAX_GROUP_SIZE:
            break
        if record.id not in chosen_ids and _may_join(ctx, record):
            records.append(record)
            chosen_ids.add(record.id)
    return _build_group(ctx, records)


def _neighbours(ctx: ApplicationContext, anchor: MemoryRecord):
    """Yield the active memories whose stored embeddings sit closest to the anchor's, best first."""
    assert ctx.repository is not None
    if ctx.embedder is None or ctx.vector_store is None:
        return
    model_name = ctx.embedder.model_name
    stored = ctx.vector_store.get(source_kind="memory", source_id=anchor.id, model_name=model_name)
    if stored is None:
        return
    hits = ctx.vector_store.search(
        source_kind="memory",
        model_name=model_name,
        query_embedding=stored.embedding,
        limit=NEIGHBOUR_CANDIDATE_POOL,
    )
    yielded = 0
    for memory_id, similarity in hits:
        if similarity < NEIGHBOUR_SIMILARITY_FLOOR:
            break
        record = ctx.repository.get_memory(memory_id)
        if memory_id == anchor.id or record is None or record.status != "active":
            continue
        yield record
        yielded += 1
        if yielded == NEIGHBOUR_SEARCH_LIMIT:
            break


def _may_join(ctx: ApplicationContext, record: MemoryRecord):
    # A cooling-down memory may still be the anchor's merge partner; a freshly edited one is left to settle.
    assert ctx.repository is not None
    return (
        record.status == "active"
        and record.type != "journal"
        and not ctx.repository.has_incoming_link(record.id, "SUPERSEDES")
        and not curator_support.is_protected(ctx, record.id)
        and not curator_support.has_recent_stabilizing_edit(ctx, UUID(record.id), datetime.now(UTC))
    )


def _build_group(ctx: ApplicationContext, records: list[MemoryRecord]):
    assert ctx.repository is not None
    memories = tuple(_curator_memory(ctx, record) for record in records)
    refs = {memory.memory_id: memory.ref for memory in memories}
    links = tuple(
        CuratorLink(refs[link.source_id], link.link_type, refs[link.target_id], link.context)
        for memory in memories
        for link in ctx.repository.get_links(memory.memory_id, direction="outgoing")
        if link.target_id in refs
    )
    identity = "\n".join(sorted(f"{memory.token}:{memory.graph_token}" for memory in memories))
    return CuratorGroup(memories, links, hashlib.sha256(identity.encode()).hexdigest())


def _curator_memory(ctx: ApplicationContext, record: MemoryRecord):
    return CuratorMemory(
        memory_id=record.id,
        ref=format_memory_ref(record.memory_ref) or record.id,
        memory_type=record.type,
        title=record.title,
        summary=record.summary or "",
        content=record.content,
        tags=tuple(record.tags),
        recorded=record.created_at[:10],
        updated=record.updated_at[:10],
        token=record_token(record),
        graph_token=graph_token(record.id, curator_support.candidate_edges(ctx, record.id)),
        cooling=not curator_support.filter_curator_candidates(ctx, [record], suppress_destructive_actions=False),
    )
