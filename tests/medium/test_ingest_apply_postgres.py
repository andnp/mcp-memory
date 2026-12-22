import time

import pytest

from mcp_memory.core.ingest_apply import IngestWriteContext, apply_decisions
from mcp_memory.core.ingest_decision import (
    AppendDecision,
    CreateDecision,
    IgnoreDecision,
    IngestDecision,
    IngestDecisionSet,
    IngestRejection,
    IngestThought,
    MatchDecision,
)
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


@pytest.fixture
def repository(postgres_manager) -> PostgresRelationalMemoryRepository:
    return PostgresRelationalMemoryRepository(postgres_manager)


def _apply(repository: PostgresRelationalMemoryRepository, *decisions: IngestDecision, rejections=()):
    thoughts = [
        IngestThought(1, "one", "ws-b", time.time()),
        IngestThought(2, "two", "ws-a", time.time()),
        IngestThought(3, "three", None, time.time()),
    ]
    context = IngestWriteContext(repository, "task-1", {item.entry_id: item for item in thoughts}, "ws-fallback")
    return apply_decisions(context, IngestDecisionSet(decisions, rejections))


def _target(repository: PostgresRelationalMemoryRepository, status: str = "active"):
    record = repository.create_memory(
        title="Retry budget",
        content="Retries stop after three attempts.",
        summary="Three attempts.",
        workspace_ids=["ws-target"],
        tags=["retry"],
        status=status,
        metadata={"source_entry_ids": [9], "kept": True},
    )
    assert record is not None
    return record


def _create(entry_ids: tuple[int, ...], title: str = "Lease expiry"):
    return CreateDecision(entry_ids, title, "Leases expire.", "Leases expire after 30s.", ("lease",), "fact")


def test_create_writes_one_memory_for_its_thoughts(repository) -> None:
    """
    Merged thoughts share a memory carrying their lineage and workspaces.
    """
    outcomes = _apply(repository, _create((1, 2)))

    memory_id = outcomes[0]["memory_id"]
    record = repository.get_memory(memory_id)
    assert record is not None
    assert (record.type, record.tags, record.workspace_ids) == ("fact", ["lease"], ["ws-a", "ws-b"])
    assert record.metadata["source_entry_ids"] == [1, 2]
    assert record.metadata["ingest_task_id"] == "task-1"
    assert [(item["entry_id"], item["disposition"], item["memory_id"]) for item in outcomes] == [
        (1, "created", memory_id),
        (2, "created", memory_id),
    ]


def test_create_without_thought_workspace_uses_the_fallback(repository) -> None:
    """
    A memory always belongs to some workspace.
    """
    [outcome] = _apply(repository, _create((3,)))

    record = repository.get_memory(outcome["memory_id"])
    assert record is not None
    assert record.workspace_ids == ["ws-fallback"]


@pytest.mark.parametrize(("corrected_summary", "expected"), [(None, "Three attempts."), ("Now five.", "Now five.")])
def test_append_merges_into_the_target(repository, corrected_summary: str | None, expected: str) -> None:
    """
    Appending keeps existing content, lineage, tags and, unless corrected, the summary.
    """
    target = _target(repository)

    [outcome] = _apply(repository, AppendDecision((1,), target.id, "Backoff doubles.", corrected_summary))

    record = repository.get_memory(target.id)
    assert record is not None
    assert outcome["disposition"] == "appended"
    assert record.content == "Retries stop after three attempts.\n\nBackoff doubles."
    assert record.summary == expected
    assert record.tags == ["retry"]
    assert record.workspace_ids == ["ws-b", "ws-target"]
    assert record.metadata["kept"] is True
    assert record.metadata["source_entry_ids"] == [9]
    assert record.metadata["appended_entry_ids"] == [1]


@pytest.mark.parametrize("action", ["append", "match"])
def test_target_archived_after_deciding_releases_the_thought(repository, action: str) -> None:
    """
    A target that left the active set can neither absorb nor account for a thought.
    """
    target = _target(repository, status="archived")
    decision = (
        AppendDecision((1,), target.id, "Backoff doubles.", None)
        if action == "append"
        else MatchDecision((1,), target.id, "already stated", target.content)
    )

    [outcome] = _apply(repository, decision)

    assert outcome["disposition"] == "released_unhandled"
    assert "not active" in str(outcome["reason"])
    record = repository.get_memory(target.id)
    assert record is not None
    assert record.content == target.content


def test_match_and_ignore_write_nothing(repository) -> None:
    """
    Both are terminal verdicts that leave the store as it was.
    """
    target = _target(repository)

    outcomes = _apply(
        repository,
        MatchDecision((1,), target.id, "already stated", target.content),
        IgnoreDecision((2,), "status only"),
    )

    assert outcomes == [
        {
            "entry_id": 1,
            "disposition": "matched_existing",
            "memory_id": target.id,
            "memory_title": "Retry budget",
            "reason": "already stated",
            "quote": "Retries stop after three attempts.",
        },
        {"entry_id": 2, "disposition": "ignored", "reason": "status only"},
    ]
    record = repository.get_memory(target.id)
    assert record is not None
    assert record.updated_at == target.updated_at


def test_low_value_write_releases_the_thought_with_its_reason(repository) -> None:
    """
    The write-quality check still guards creates.
    """
    [outcome] = _apply(repository, _create((1,), title="Task complete: cleanup"))

    assert outcome["disposition"] == "released_unhandled"
    assert "task_complete" in str(outcome["reason"])
    assert repository.search_keyword_memory_ids("lease", limit=10) == []


def test_rejections_carry_their_reason(repository) -> None:
    """
    A released thought records why, so repeated releases can be diagnosed.
    """
    outcomes = _apply(repository, rejections=(IngestRejection((1, 2), "no decision returned"),))

    assert outcomes == [
        {"entry_id": entry_id, "disposition": "released_unhandled", "reason": "no decision returned"}
        for entry_id in (1, 2)
    ]
