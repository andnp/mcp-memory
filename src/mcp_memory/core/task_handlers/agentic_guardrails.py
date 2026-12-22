from __future__ import annotations

import re

_INGEST_TRANSIENT_MARKERS = (
    "work log",
    "worklog",
    "progress update",
    "task complete",
    "completed the task",
    "finished the task",
    "worked on",
    "did a refactor",
    "ran tests",
    "test suite",
    "changed files",
    "when i started",
    "still investigating",
    "next step",
    "in progress",
    "temporary workaround",
    "already red",
    "didn't fix",
    "did not fix",
)
_INGEST_DURABLE_MARKERS = (
    "decision",
    "policy",
    "root cause",
    "lesson",
    "reusable",
    "constraint",
    "deadline",
    "release",
    "incident",
    "postmortem",
    "failure mode",
    "required because",
    "must remain",
    "will break",
)
_INGEST_DATE_PATTERN = re.compile(
    r"\b(?:20\d{2}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]20\d{2})\b"
)


def ingest_memory_quality_error(
    *,
    title: str,
    content: str,
    summary: str | None,
) -> str | None:
    """Reject obvious execution residue unless it carries a durable claim."""
    normalized_title = " ".join(title.lower().split())
    normalized_summary = " ".join((summary or "").lower().split())
    normalized_content = " ".join(content.lower().split())
    normalized = " ".join((normalized_title, normalized_summary, normalized_content))
    content_has_completion_shape = (
        "task id:" in normalized_content
        and ("task name:" in normalized_content or normalized_content.startswith("task:"))
        and (
            "completion marker" in normalized_content
            or "completionrecorded" in normalized_content
            or "merged:" in normalized_content
            or "archived:" in normalized_content
            or "absorbed_observations:" in normalized_content
        )
    )
    if (
        normalized_title.startswith(("task_complete", "task complete"))
        or normalized_summary.startswith("task id:")
        or "completion marker" in normalized_summary
        or content_has_completion_shape
    ):
        return "routine completion/status traces must use task_complete instead of creating memories"
    if any(marker in normalized for marker in _INGEST_DURABLE_MARKERS):
        return None

    marker_count = sum(marker in normalized for marker in _INGEST_TRANSIENT_MARKERS)
    title_or_summary_is_status = normalized.startswith((
        "task complete",
        "task_complete",
        "work log",
        "progress update",
        "status update",
    ))
    dated_execution = bool(_INGEST_DATE_PATTERN.search(normalized)) and marker_count >= 2
    if title_or_summary_is_status or dated_execution:
        return "routine progress and execution residue must be omitted unless it contains a durable claim"
    return None
