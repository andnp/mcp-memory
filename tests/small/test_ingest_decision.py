from dataclasses import replace

import pytest

from mcp_memory.core.ingest_decision import (
    AppendDecision,
    CreateDecision,
    IgnoreDecision,
    IngestCandidate,
    IngestRejection,
    IngestThought,
    MatchDecision,
    parse_decision_set,
)

CANDIDATE = IngestCandidate(
    "uuid-12",
    "mem-12",
    "Retry policy since 2026-01-05",
    "Summary",
    "observation",
    (),
    "Retries stop after\nthree attempts, per the 2026-02-06 review.",
)
QUOTE = "Retries stop after three attempts"
RECORDED_AT = 1_797_840_000.0  # 2026-12-21 08:00 UTC
CREATE = {
    "action": "create",
    "title": "Retry budget",
    "summary": "Retries stop after three attempts.",
    "content": "Retries stop after three attempts.",
    "tags": ["retry", " "],
    "memory_type": "fact",
}


def _parse(*items: dict[str, object], thought_ids: tuple[int, ...] = (1,), text: str = "A thought."):
    thoughts = [IngestThought(entry_id, text, "ws", RECORDED_AT) for entry_id in thought_ids]
    return parse_decision_set({"decisions": list(items)}, thoughts=thoughts, candidates=(CANDIDATE,))


def test_each_action_becomes_its_typed_decision() -> None:
    """
    All four actions parse, with several thoughts able to share one decision.
    """
    result = _parse(
        {"action": "ignore", "entry_ids": [1], "reason": "status only"},
        {"action": "match", "entry_ids": [2], "memory_ref": "mem-12", "reason": "already stated", "quote": QUOTE},
        {"action": "append", "entry_ids": [3], "memory_ref": "mem-12", "content": "More."},
        {**CREATE, "entry_ids": [4, 5]},
        thought_ids=(1, 2, 3, 4, 5),
    )

    assert result.decisions == (
        IgnoreDecision((1,), "status only"),
        MatchDecision((2,), "uuid-12", "already stated", QUOTE),
        AppendDecision((3,), "uuid-12", "More.", None),
        CreateDecision((4, 5), CREATE["title"], CREATE["summary"], CREATE["content"], ("retry",), "fact"),
    )
    assert result.rejections == ()


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"corrected_summary": "Now five."}, "Now five."),
        ({"corrected_summary": ""}, None),
        ({"summary": "Only the new detail."}, None),
    ],
)
def test_append_replaces_the_summary_only_through_a_correction(
    fields: dict[str, object], expected: str | None
) -> None:
    """
    A summary of just the new text must not stand in for the whole memory's.
    """
    result = _parse({"action": "append", "entry_ids": [1], "memory_ref": "mem-12", "content": "More.", **fields})

    assert result.decisions == (AppendDecision((1,), "uuid-12", "More.", expected),)


@pytest.mark.parametrize("memory_ref", ["mem-12", "12", 12, "uuid-12"])
def test_offered_memory_is_accepted_by_ref_or_id(memory_ref: object) -> None:
    """
    Providers spell stable refs differently; all spellings name one memory.
    """
    item = {"action": "match", "entry_ids": [1], "memory_ref": memory_ref, "reason": "same", "quote": QUOTE}

    assert _parse(item).decisions == (MatchDecision((1,), "uuid-12", "same", QUOTE),)


@pytest.mark.parametrize(
    "quote",
    [
        QUOTE,
        "Retries  stop after\n three attempts",
        "Retry policy since 2026",
        "per the 2026-02-06 review.",
    ],
)
def test_match_quoting_the_shown_candidate_is_accepted(quote: str) -> None:
    """
    Title and content both count, and whitespace differences do not matter.
    """
    result = _parse({"action": "match", "entry_ids": [1], "memory_ref": "mem-12", "reason": "r", "quote": quote})

    assert result.decisions == (MatchDecision((1,), "uuid-12", "r", quote.strip()),)


@pytest.mark.parametrize(
    ("shown", "quoted"),
    [("\u2019", "'"), ("'", "\u2019"), ("\u201c", '"'), ('"', "\u201d")],
)
def test_match_quote_may_differ_from_the_candidate_in_quote_style(shown: str, quoted: str) -> None:
    """
    A model that retypes a quotation mark has still quoted the candidate.
    """
    candidate = replace(CANDIDATE, content=f"The worker{shown}s retries stop after three attempts.")
    quote = f"The worker{quoted}s retries stop"
    thoughts = [IngestThought(1, "A thought.", "ws", RECORDED_AT)]
    item = {"action": "match", "entry_ids": [1], "memory_ref": "mem-12", "reason": "r", "quote": quote}

    result = parse_decision_set({"decisions": [item]}, thoughts=thoughts, candidates=(candidate,))

    assert result.rejections == ()


@pytest.mark.parametrize(
    ("quote", "reason"),
    [
        (None, "quote must be"),
        ("", "quote must be"),
        ("Retries stop after ", "shorter than 20"),
        ("Retries stop after five attempts", "not in the candidate"),
    ],
)
def test_match_without_a_supporting_quote_is_rejected(quote: str | None, reason: str) -> None:
    """
    A match that cannot point at the text stating the finding would lose the thought.
    """
    result = _parse({"action": "match", "entry_ids": [1], "memory_ref": "mem-12", "reason": "r", "quote": quote})

    assert result.decisions == ()
    [rejection] = result.rejections
    assert rejection.entry_ids == (1,)
    assert reason in rejection.reason


@pytest.mark.parametrize(
    "item",
    [
        {**CREATE, "title": "Release of 2026-03-07"},
        {**CREATE, "summary": "Recorded 2026-12-21."},
        {**CREATE, "content": "At 2026-03-07T10:00 it failed."},
        {"action": "append", "memory_ref": "mem-12", "content": "Since 2026-01-05 and 2026-02-06."},
        {"action": "append", "memory_ref": "mem-12", "content": "x", "corrected_summary": "As of 2026-03-07."},
    ],
)
def test_dates_found_in_the_sources_are_accepted(item: dict[str, object]) -> None:
    """
    Thought text, its recorded day and an append target are all legitimate sources.
    """
    result = _parse({**item, "entry_ids": [1]}, text="Shipped on 2026-03-07.")

    assert result.rejections == ()


@pytest.mark.parametrize(
    "item",
    [
        {**CREATE, "title": "Release of 2025-03-07"},
        {**CREATE, "summary": "Shipped 2025-03-07."},
        {**CREATE, "content": "Shipped 2025-03-07."},
        {**CREATE, "content": "Since 2026-01-05."},
        {"action": "append", "memory_ref": "mem-12", "content": "Shipped 2025-03-07."},
        {"action": "append", "memory_ref": "mem-12", "content": "x", "corrected_summary": "As of 2025-03-07."},
    ],
)
def test_date_found_in_no_source_is_rejected(item: dict[str, object]) -> None:
    """
    A silently altered date must not be written; a create cannot borrow a candidate's dates.
    """
    result = _parse({**item, "entry_ids": [1]}, text="Shipped on 2026-03-07.")

    assert result.decisions == ()
    [rejection] = result.rejections
    assert rejection.entry_ids == (1,)
    assert "date not in the source" in rejection.reason


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        ({"action": "ignore", "reason": "  "}, "reason must be"),
        ({"action": "ignore"}, "reason must be"),
        ({"action": "match", "memory_ref": "mem-99", "reason": "same"}, "not offered"),
        ({"action": "append", "memory_ref": "mem-12", "content": ""}, "content must be"),
        ({**CREATE, "title": ""}, "title must be"),
        ({**CREATE, "tags": "retry"}, "tags must be"),
        ({"action": "delete"}, "unknown action"),
    ],
)
def test_invalid_decision_is_rejected_with_its_reason(item: dict[str, object], reason: str) -> None:
    """
    An unusable decision releases its thought and says why.
    """
    result = _parse({**item, "entry_ids": [1]})

    assert result.decisions == ()
    [rejection] = result.rejections
    assert rejection.entry_ids == (1,)
    assert reason in rejection.reason


@pytest.mark.parametrize("memory_type", ["decision", "journal", "", None, ["fact"]])
def test_create_with_an_unknown_memory_type_is_filed_as_an_observation(memory_type: object) -> None:
    """
    The type is only a label, so a sound decision is not sent back to the model over it.
    """
    result = _parse({**CREATE, "entry_ids": [1], "memory_type": memory_type})

    assert result.rejections == ()
    [decision] = result.decisions
    assert isinstance(decision, CreateDecision)
    assert decision.memory_type == "observation"


def test_entry_decided_twice_rejects_every_decision_naming_it() -> None:
    """
    Conflicting decisions cannot be resolved, so neither is applied.
    """
    result = _parse(
        {**CREATE, "entry_ids": [1, 2]},
        {"action": "ignore", "entry_ids": [2], "reason": "noise"},
        thought_ids=(1, 2),
    )

    assert result.decisions == ()
    assert sorted(entry_id for item in result.rejections for entry_id in item.entry_ids) == [1, 2]


def test_unclaimed_entry_id_rejects_the_whole_decision() -> None:
    """
    Content derived from a thought outside the batch must not be written.
    """
    result = _parse({**CREATE, "entry_ids": [1, 99]})

    assert result.decisions == ()
    assert result.rejections == (IngestRejection((1,), "decision names an unclaimed entry id"),)


def test_undecided_thoughts_are_rejected() -> None:
    """
    Silence about a thought is not a verdict.
    """
    result = _parse(
        {"action": "ignore", "entry_ids": [1], "reason": "noise"},
        {"action": "ignore", "entry_ids": "2", "reason": "noise"},
        thought_ids=(1, 2, 3),
    )

    assert result.rejections[-1] == IngestRejection((2, 3), "no decision returned")


@pytest.mark.parametrize(
    ("entry_ids", "released"),
    [
        (None, ()),
        ([], ()),
        ("1", ()),
        (["1"], ()),
        ([True], ()),
        ([1, "2"], (1,)),
        ([1, 2.0], (1,)),
    ],
)
def test_decision_without_usable_entry_ids_is_rejected(entry_ids: object, released: tuple[int, ...]) -> None:
    """
    A memory must never be written without a source thought, nor from a partly understood list.
    """
    result = _parse({**CREATE, "entry_ids": entry_ids}, thought_ids=(1, 2))

    assert result.decisions == ()
    assert result.rejections[0] == IngestRejection(released, "entry_ids must be a non-empty list of integers")
    assert sorted(entry_id for item in result.rejections for entry_id in item.entry_ids) == [1, 2]


@pytest.mark.parametrize("payload", [{}, {"decisions": "ignore all"}])
def test_payload_without_a_decision_list_fails_the_call(payload: dict[str, object]) -> None:
    """
    A response with no decision list is a failed call, not an empty verdict.
    """
    with pytest.raises(ValueError, match="no decisions list"):
        parse_decision_set(payload, thoughts=(), candidates=())
