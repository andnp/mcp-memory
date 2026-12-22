from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import cast
from uuid import UUID

import pytest

from mcp_memory.context import ApplicationContext
from mcp_memory.core.ports.memory import MemoryLink, MemoryRecord
from mcp_memory.core.task_handlers.curator_gather import gather_curator_group, select_curator_anchor
from mcp_memory.core.task_handlers.curator_support import curator_candidate_revision_token
from mcp_memory.mutation_history import Protection, ProtectionMode
from tests.support.curator_candidate_fixtures import BackendRepository, ProtectionHistory, make_record, make_task


class LinkedRepository(BackendRepository):
    def __init__(self, records: list[MemoryRecord], links: list[MemoryLink]) -> None:
        super().__init__({"seeded-random": records})
        self.links = links

    def get_links(self, _memory_id: str, direction: str = "outgoing") -> list[object]:
        if direction == "incoming":
            return [link for link in self.links if link.target_id == _memory_id]
        return [link for link in self.links if link.source_id == _memory_id]

    def has_incoming_link(self, _memory_id: str, _link_type: str) -> bool:
        return any(link.target_id == _memory_id and link.link_type == _link_type for link in self.links)

    def count_incoming_links(self, _memory_id: str) -> int:
        return len(self.get_links(_memory_id, direction="incoming"))


class SimilarityIndex:
    """Answer nearest-neighbour queries best first, as the vector store does, from fixed similarities."""

    def __init__(self, memory_ids: list[str], *, embedded_ids: set[str]) -> None:
        self.memory_ids = memory_ids
        self.embedded_ids = embedded_ids
        self.scores: dict[str, float] = {}
        self.requests: list[dict[str, object]] = []

    def get(self, *, source_kind: str, source_id: str, model_name: str) -> SimpleNamespace | None:
        return SimpleNamespace(embedding=[1.0, 0.0]) if source_id in self.embedded_ids else None

    def search(
        self, *, source_kind: str, model_name: str, query_embedding: list[float], limit: int
    ) -> list[tuple[str, float]]:
        self.requests.append({"model_name": model_name, "query_embedding": query_embedding})
        ranked = sorted(
            ((memory_id, self.scores.get(memory_id, 0.9)) for memory_id in self.memory_ids),
            key=lambda pair: -pair[1],
        )
        return ranked[:limit]


def _record(number: int, *, title: str | None = None, summary: str | None = None) -> MemoryRecord:
    memory_id = str(UUID(int=number))
    return make_record(memory_id, updated_at="2026-01-01T00:00:00+00:00", title=title, summary=summary)


def _context(records: list[MemoryRecord], *, hits=(), links=(), embedded=True, **stores: object) -> SimpleNamespace:
    stores.setdefault("mutation_history", ProtectionHistory())
    embedded_ids = {records[0].id} if embedded and records else set()
    return SimpleNamespace(
        repository=LinkedRepository(records, list(links)),
        embedder=SimpleNamespace(model_name="test-model"),
        vector_store=SimilarityIndex([record.id for record in hits], embedded_ids=embedded_ids),
        db_manager=None,
        workspace_id=None,
        **stores,
    )


def _gather(ctx: SimpleNamespace, anchor: MemoryRecord) -> list[str]:
    group = gather_curator_group(cast(ApplicationContext, ctx), make_task(), [anchor])
    assert group is not None
    return [memory.memory_id for memory in group.memories]


class TestNeighbours:
    def test_members_follow_similarity_order_and_carry_their_links(self) -> None:
        """
        A link alone brings no memory in, but links between members are reported.
        """
        anchor, first, second, unfound = _record(1), _record(2), _record(3), _record(4)
        links = [MemoryLink(first.id, anchor.id, "SUPPORTS", "why"), MemoryLink(unfound.id, anchor.id, "SUPPORTS", "")]
        ctx = _context([anchor, first, second, unfound], hits=[first, second, anchor], links=links)
        ctx.vector_store.scores = {second.id: 0.95, first.id: 0.85}

        group = gather_curator_group(cast(ApplicationContext, ctx), make_task(), [anchor])

        assert group is not None
        assert [memory.memory_id for memory in group.memories] == [anchor.id, second.id, first.id]
        assert [(found.source_ref, found.target_ref) for found in group.links] == [(first.id, anchor.id)]

    @pytest.mark.parametrize(("similarity", "joins"), [(0.75, True), (0.749, False)])
    def test_a_neighbour_below_the_similarity_floor_does_not_join(self, similarity: float, joins: bool) -> None:
        """
        A memory that is not similar enough is judged alone instead of beside unrelated ones.
        """
        anchor, other = _record(1), _record(2)
        ctx = _context([anchor, other], hits=[other])
        ctx.vector_store.scores = {other.id: similarity}

        assert _gather(ctx, anchor) == ([anchor.id, other.id] if joins else [anchor.id])

    def test_similarity_is_searched_with_the_anchors_stored_embedding(self) -> None:
        """
        The anchor's own vector is the query, so neighbours depend on stored content rather than a fresh text search.
        """
        anchor, other = _record(1, title="Queue backlog", summary="Retries stall it."), _record(2)
        ctx = _context([anchor, other], hits=[other])

        _gather(ctx, anchor)

        assert ctx.vector_store.requests == [{"model_name": "test-model", "query_embedding": [1.0, 0.0]}]

    def test_an_anchor_without_a_stored_embedding_has_no_neighbours(self) -> None:
        """
        Without a vector there is nothing to compare, so the anchor is judged alone.
        """
        anchor, other = _record(1), _record(2)
        ctx = _context([anchor, other], hits=[other], embedded=False)

        assert _gather(ctx, anchor) == [anchor.id]
        assert ctx.vector_store.requests == []

    def test_the_group_never_exceeds_five_memories(self) -> None:
        """
        A large neighbourhood is cut to the group limit, anchor first.
        """
        records = [_record(number) for number in range(1, 10)]

        members = _gather(_context(records, hits=records[1:]), records[0])

        assert members == [record.id for record in records[:5]]

    @pytest.mark.parametrize("kind", ["journal", "archived", "superseded"])
    def test_an_unsuitable_neighbour_is_left_out(self, kind: str) -> None:
        """
        Journals, inactive memories and replaced memories are not merge partners.
        """
        anchor, other = _record(1), _record(2)
        links = []
        if kind == "journal":
            other.type = "journal"
        elif kind == "archived":
            other.status = "archived"
        else:
            links = [MemoryLink(str(UUID(int=9)), other.id, "SUPERSEDES", "replaced")]

        assert _gather(_context([anchor, other], hits=[other], links=links), anchor) == [anchor.id]

    @pytest.mark.parametrize("mode", list(ProtectionMode))
    def test_a_protected_neighbour_is_never_offered(self, mode: ProtectionMode) -> None:
        """
        Every protection mode keeps a memory out of the group the model sees.
        """
        anchor, protected, free = _record(1), _record(2), _record(3)
        history = ProtectionHistory([Protection(memory_id=UUID(protected.id), mode=mode, reason="test")])
        ctx = _context([anchor, protected, free], hits=[protected, free], mutation_history=history)

        assert _gather(ctx, anchor) == [anchor.id, free.id]

    def test_a_freshly_edited_neighbour_is_left_to_settle(self) -> None:
        """
        A memory changed within the stabilization window does not join.
        """
        anchor, edited = _record(1), _record(2)

        event = SimpleNamespace(created_at=datetime.now(UTC) - timedelta(minutes=1), actor_kind="user", family="manual")
        ctx = _context([anchor, edited], hits=[edited], mutation_history=ProtectionHistory(events={edited.id: [event]}))

        assert _gather(ctx, anchor) == [anchor.id]

    def test_a_cooling_down_neighbour_joins_marked(self) -> None:
        """
        A recently examined memory is still offered, flagged so it is not reworked.
        """
        anchor, cooling = _record(1), _record(2)
        ctx = _context([anchor, cooling], hits=[cooling])
        token = curator_candidate_revision_token(cast(ApplicationContext, ctx), cooling)
        state = SimpleNamespace(cooldown_until=datetime.max.replace(tzinfo=UTC), last_observed_revision_token=token)
        ctx.curation = SimpleNamespace(
            get_candidate_state=lambda memory_id: state if str(memory_id) == cooling.id else None
        )

        group = gather_curator_group(cast(ApplicationContext, ctx), make_task(), [anchor])

        assert group is not None
        assert [(memory.memory_id, memory.cooling) for memory in group.memories] == [
            (anchor.id, False),
            (cooling.id, True),
        ]


def _protection(record: MemoryRecord, *, expires_at: datetime | None = None) -> Protection:
    return Protection(
        memory_id=UUID(record.id), mode=ProtectionMode.MANUAL_REVIEW_REQUIRED, reason="test", expires_at=expires_at
    )


class TestProtectedAnchors:
    def test_the_next_memory_is_chosen_without_reading_further_down(self) -> None:
        """
        A protected memory is passed over, and the rest of the backlog is not looked up.
        """
        protected, free, unread = _record(1), _record(2), _record(3)
        history = ProtectionHistory([_protection(protected)])
        ctx = _context([protected, free, unread], mutation_history=history)

        batch = select_curator_anchor(cast(ApplicationContext, ctx), make_task("seeded-random"))

        assert [record.id for record in batch.records] == [free.id]
        assert history.read_ids == [UUID(protected.id), UUID(free.id)]

    def test_an_expired_protection_is_ignored(self) -> None:
        """
        Protection stops applying once its expiry has passed.
        """
        record = _record(1)
        expired = _protection(record, expires_at=datetime(2020, 1, 1, tzinfo=UTC))
        ctx = _context([record], mutation_history=ProtectionHistory([expired]))

        batch = select_curator_anchor(cast(ApplicationContext, ctx), make_task("seeded-random"))

        assert [found.id for found in batch.records] == [record.id]


def test_no_anchor_means_no_group() -> None:
    """
    An empty corpus yields nothing to send to the provider.
    """
    ctx = cast(ApplicationContext, _context([]))

    assert select_curator_anchor(ctx, make_task()).records == []
    assert gather_curator_group(ctx, make_task(), []) is None
