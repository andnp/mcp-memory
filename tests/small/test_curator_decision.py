from __future__ import annotations

import pytest

from mcp_memory.core.curator_decision import (
    ArchiveDecision,
    KeepDecision,
    MergeDecision,
    RewriteDecision,
    SplitDecision,
    parse_decision_set,
)
from tests.support.curator_groups import SHARED_TEXT, curator_group, curator_memory

FIRST = curator_memory(1)
SECOND = curator_memory(2)
GROUP = curator_group(FIRST, SECOND)
TEXT = {"title": "Embedding retries", "summary": "Retries slow ingest.", "content": SHARED_TEXT, "tags": ["ingest"]}


def _keep(ref: object) -> dict[str, object]:
    return {"action": "keep", "memory_ref": ref, "reason": "focused"}


class TestAcceptedDecisions:
    def test_memory_ref_and_uuid_resolve_to_the_same_memory(self) -> None:
        """
        A provider may name a memory either way.
        """
        result = parse_decision_set({"decisions": [_keep(FIRST.memory_id), _keep("mem-2")]}, group=GROUP)

        assert result.decisions == (KeepDecision(FIRST.memory_id, "focused"), KeepDecision(SECOND.memory_id, "focused"))
        assert result.rejections == ()

    def test_each_action_parses_into_its_type(self) -> None:
        """
        Rewrite, merge, split and archive carry the fields needed to apply them.
        """
        group = curator_group(*(curator_memory(number) for number in range(1, 6)))
        decisions = [
            {"action": "rewrite", "memory_ref": "mem-1", "reason": "r", **TEXT},
            {"action": "merge", "memory_ref": "mem-2", "source_refs": ["mem-3"], "reason": "r", **TEXT},
            {"action": "split", "memory_ref": "mem-4", "parts": [TEXT, TEXT], "reason": "r"},
            {"action": "archive", "memory_ref": "mem-5", "reason": "r"},
        ]

        result = parse_decision_set({"decisions": decisions}, group=group)

        assert [type(decision) for decision in result.decisions] == [
            RewriteDecision,
            MergeDecision,
            SplitDecision,
            ArchiveDecision,
        ]
        assert result.rejections == ()


class TestRejectedDecisions:
    def test_a_response_without_a_decision_list_fails(self) -> None:
        """
        A malformed response is a provider failure, not an all-keep run.
        """
        with pytest.raises(ValueError, match="no decisions list"):
            parse_decision_set({"decisions": "keep"}, group=GROUP)

    @pytest.mark.parametrize("ref", [None, "", "mem-99"])
    def test_an_empty_or_unoffered_reference_is_rejected(self, ref: object) -> None:
        """
        Nothing is applied for a memory the provider was not shown.
        """
        result = parse_decision_set({"decisions": [_keep(ref), _keep("mem-2")]}, group=GROUP)

        assert result.decisions == (KeepDecision(SECOND.memory_id, "focused"),)
        assert any(FIRST.memory_id in rejection.memory_ids for rejection in result.rejections)

    def test_a_memory_named_twice_rejects_every_decision_naming_it(self) -> None:
        """
        Conflicting decisions are never resolved by order.
        """
        archive = {"action": "archive", "memory_ref": FIRST.memory_id, "reason": "r"}
        decisions = [_keep("mem-1"), archive, _keep("mem-2")]

        result = parse_decision_set({"decisions": decisions}, group=GROUP)

        assert result.decisions == (KeepDecision(SECOND.memory_id, "focused"),)
        assert [rejection.memory_ids for rejection in result.rejections] == [(FIRST.memory_id,), ()]

    def test_a_missing_decision_is_recorded(self) -> None:
        """
        Every offered memory ends up either decided or rejected.
        """
        result = parse_decision_set({"decisions": [_keep("mem-1")]}, group=GROUP)

        assert [rejection.memory_ids for rejection in result.rejections] == [(SECOND.memory_id,)]

    @pytest.mark.parametrize(
        ("item", "reason"),
        [
            ({"action": "rewrite", **TEXT, "content": "Too short."}, "shorter than"),
            ({"action": "rewrite", **TEXT, "summary": " "}, "summary"),
            ({"action": "rewrite", **TEXT, "title": "task_complete: ingest"}, "completion"),
            ({"action": "split", "parts": [TEXT]}, "2 to 4"),
            ({"action": "split", "parts": [TEXT] * 5}, "2 to 4"),
            ({"action": "delete"}, "unknown action"),
        ],
    )
    def test_an_unsafe_item_is_rejected_with_its_reason(self, item: dict[str, object], reason: str) -> None:
        """
        Lossy or malformed text never becomes a decision.
        """
        decisions = [{"memory_ref": "mem-1", "reason": "r", **item}, _keep("mem-2")]

        result = parse_decision_set({"decisions": decisions}, group=GROUP)

        assert reason in result.rejections[0].reason
        assert len(result.decisions) == 1


class TestReplacedArchives:
    def test_an_archive_records_the_memory_that_replaces_it(self) -> None:
        """
        A replacement claim is tied to an offered memory that stays.
        """
        archive = {"action": "archive", "memory_ref": "mem-1", "reason": "r", "replaced_by": "mem-2"}

        result = parse_decision_set({"decisions": [archive, _keep("mem-2")]}, group=GROUP)

        assert result.decisions[0] == ArchiveDecision(FIRST.memory_id, "r", SECOND.memory_id)
        assert result.rejections == ()

    @pytest.mark.parametrize(
        ("replaced_by", "other"),
        [
            ("mem-99", {"action": "keep"}),
            ("mem-1", {"action": "keep"}),
            ("mem-2", {"action": "archive"}),
            ("mem-2", {"action": "split", "parts": [TEXT, TEXT]}),
            ("mem-3", {"action": "keep"}),
        ],
        ids=["unoffered", "itself", "archived", "split", "merged away"],
    )
    def test_a_replacement_that_does_not_survive_rejects_the_archive(
        self, replaced_by: str, other: dict[str, object]
    ) -> None:
        """
        Nothing is archived in favour of a memory that is unknown or leaving too.
        """
        group = curator_group(FIRST, SECOND, curator_memory(3), curator_memory(4))
        decisions = [
            {"action": "archive", "memory_ref": "mem-1", "reason": "r", "replaced_by": replaced_by},
            {**other, "memory_ref": "mem-2", "reason": "r"},
            {"action": "merge", "memory_ref": "mem-4", "source_refs": ["mem-3"], "reason": "r", **TEXT},
        ]

        result = parse_decision_set({"decisions": decisions}, group=group)

        archives = [item for item in result.decisions if isinstance(item, ArchiveDecision)]
        assert FIRST.memory_id not in [item.memory_id for item in archives]
        assert any(FIRST.memory_id in rejection.memory_ids for rejection in result.rejections)


class TestMergeLimits:
    @pytest.mark.parametrize(
        ("canonical", "source", "reason"),
        [
            (FIRST, curator_memory(2, memory_type="fact"), "one type"),
            (curator_memory(1, memory_type="journal"), curator_memory(2, memory_type="journal"), "journal"),
            (
                FIRST,
                curator_memory(2, title="Dashboard colours", summary="Charts.", content="Legends overlap axis labels."),
                "too little text",
            ),
        ],
    )
    def test_unrelated_or_incompatible_memories_are_not_merged(self, canonical, source, reason: str) -> None:
        """
        Sharing a group is not enough to merge.
        """
        merge = {"action": "merge", "memory_ref": "mem-1", "source_refs": ["mem-2"], "reason": "r", **TEXT}

        result = parse_decision_set({"decisions": [merge]}, group=curator_group(canonical, source))

        assert result.decisions == ()
        assert reason in result.rejections[0].reason

    @pytest.mark.parametrize("sources", [[], None, ["mem-1"]])
    def test_a_merge_needs_a_distinct_offered_source(self, sources: object) -> None:
        """
        A merge of a memory with nothing, or with itself, is rejected.
        """
        merge = {"action": "merge", "memory_ref": "mem-1", "source_refs": sources, "reason": "r", **TEXT}

        result = parse_decision_set({"decisions": [merge, _keep("mem-2")]}, group=GROUP)

        assert result.decisions == (KeepDecision(SECOND.memory_id, "focused"),)


class TestCoolingDownMemories:
    @pytest.mark.parametrize(
        "item",
        [
            {"action": "rewrite", "memory_ref": "mem-2", **TEXT},
            {"action": "split", "memory_ref": "mem-2", "parts": [TEXT, TEXT]},
            {"action": "archive", "memory_ref": "mem-2"},
            {"action": "merge", "memory_ref": "mem-2", "source_refs": ["mem-3"], **TEXT},
        ],
    )
    def test_it_is_changed_only_alongside_the_anchor(self, item: dict[str, object]) -> None:
        """
        A memory reviewed recently is not reworked just because a neighbour brought it back.
        """
        group = curator_group(FIRST, curator_memory(2, cooling=True), curator_memory(3))

        result = parse_decision_set({"decisions": [{**item, "reason": "r"}]}, group=group)

        assert result.rejections[0].reason == "mem-2 is cooling down: it may only be merged with the anchor"

    @pytest.mark.parametrize(("canonical", "source"), [("mem-1", "mem-2"), ("mem-2", "mem-1")])
    def test_it_may_merge_with_the_anchor(self, canonical: str, source: str) -> None:
        """
        A new duplicate of an examined memory is still folded together with it.
        """
        group = curator_group(FIRST, curator_memory(2, cooling=True))
        merge = {"action": "merge", "memory_ref": canonical, "source_refs": [source], **TEXT, "reason": "r"}

        result = parse_decision_set({"decisions": [merge]}, group=group)

        assert not result.rejections

    def test_it_may_stay_or_replace_another(self) -> None:
        """
        Keeping it and naming it as the replacement change nothing about it.
        """
        group = curator_group(FIRST, curator_memory(2, cooling=True))
        archive = {"action": "archive", "memory_ref": "mem-1", "replaced_by": "mem-2", "reason": "r"}

        result = parse_decision_set({"decisions": [archive, _keep("mem-2")]}, group=group)

        assert not result.rejections
