from __future__ import annotations

import pytest

from mcp_memory.core.curator_decision import parse_decision_set
from mcp_memory.core.curator_preservation import missing_anchors
from tests.support.curator_groups import curator_group, curator_memory


class TestAnchors:
    @pytest.mark.parametrize(
        "anchor",
        [
            "`uv sync`",
            "src/core/apply.py",
            "~/.config",
            "./run",
            "record_token",
            "graphToken",
            "config.toml",
            "--force",
            "40_000",
            "1,000",
            "0.6",
            "2026-08-07",
            "ENG-123",
            "e275980b",
            "mem-42",
            '"stale plan"',
        ],
    )
    def test_an_exact_value_must_survive(self, anchor: str) -> None:
        """
        Each anchor shape is reported when the new text omits it and accepted when it stays.
        """
        before = f"The run used {anchor} yesterday."

        assert missing_anchors([before], ["The run used it yesterday."]) == (anchor.strip('`"'),)
        assert missing_anchors([before], [f"Yesterday, {anchor}: used."]) == ()

    @pytest.mark.parametrize(
        ("before", "after"),
        [
            ("Retried 3 times.", "Retried 30 times."),
            ("Retried 3 times.", "Version 3.5 retried."),
            ("See mem-4.", "See mem-42."),
        ],
    )
    def test_a_longer_value_does_not_satisfy_a_shorter_one(self, before: str, after: str) -> None:
        """
        A changed number is a lost number even when it contains the old digits.
        """
        assert missing_anchors([before], [after])

    @pytest.mark.parametrize(
        ("curly", "straight"),
        [
            ("038\u2019s", "038's"),
            ("W51\u2019s", "W51's"),
            ("mem-12\u2019s", "mem-12's"),
            ("\u2018record_token\u2019", "'record_token'"),
            ("\u201cstale plan\u201d", '"stale plan"'),
        ],
    )
    def test_quote_style_may_change_either_way(self, curly: str, straight: str) -> None:
        """
        Curly and straight quotes are the same punctuation, so neither direction drops anything.
        """
        assert missing_anchors([f"Check {curly} now."], [f"Check {straight} now."]) == ()
        assert missing_anchors([f"Check {straight} now."], [f"Check {curly} now."]) == ()

    @pytest.mark.parametrize(
        ("before", "lost"),
        [("W51\u2019s run failed.", "W51"), ("It said \u201cstale plan\u201d twice.", "stale plan")],
    )
    def test_a_value_dropped_from_beside_a_curly_quote_is_still_reported(self, before: str, lost: str) -> None:
        """
        Treating curly quotes as punctuation must not hide a real loss.
        """
        assert missing_anchors([before], ["The run failed."]) == (lost,)

    def test_prose_and_list_numbering_are_free_to_change(self) -> None:
        """
        Restructuring ordinary wording never counts as loss.
        """
        before = "1. The queue is slow.\n2. Workers, e.g. embedders, retry and/or stall."

        assert missing_anchors([before], ["Workers stall, so the queue is slow."]) == ()


class TestDecisionPreservation:
    def test_a_rejection_names_the_dropped_anchors(self) -> None:
        """
        The reason records what was lost so the rule can be tuned from real runs.
        """
        memory = curator_memory(1, content="The timeout of 30 s lives in worker.py and must stay.")
        rewrite = {
            "action": "rewrite",
            "memory_ref": "mem-1",
            "title": "Worker timeout",
            "summary": "The worker has a timeout.",
            "content": "The timeout lives in the worker module and must stay.",
            "tags": [],
            "reason": "r",
        }

        result = parse_decision_set({"decisions": [rewrite]}, group=curator_group(memory))

        assert result.rejections[0].reason == "new text drops: 30, worker.py"

    def test_a_summary_may_leave_a_value_to_the_content(self) -> None:
        """
        A summary that was a cut-off copy of the content can be replaced by a real one.
        """
        content = "Retries are capped at 5 in production, which keeps the queue draining."
        memory = curator_memory(1, content=content, summary="Retries are capped at 5 in produc")
        rewrite = {
            "action": "rewrite",
            "memory_ref": "mem-1",
            "title": "Production retry cap",
            "summary": "The retry cap keeps the queue draining.",
            "content": content,
            "tags": [],
            "reason": "r",
        }

        result = parse_decision_set({"decisions": [rewrite]}, group=curator_group(memory))

        assert not result.rejections

    def test_a_tag_does_not_keep_a_value(self) -> None:
        """
        A value moved out of the text into a tag is lost to a reader.
        """
        memory = curator_memory(1, content="The retry logic lives in worker.py and must stay there.")
        rewrite = {
            "action": "rewrite",
            "memory_ref": "mem-1",
            "title": "Retry logic",
            "summary": "The retry logic has a home.",
            "content": "The retry logic lives in the worker module and must stay there.",
            "tags": ["worker.py"],
            "reason": "r",
        }

        result = parse_decision_set({"decisions": [rewrite]}, group=curator_group(memory))

        assert result.rejections[0].reason == "new text drops: worker.py"
