from __future__ import annotations

import re

_WHITESPACE_RE = re.compile(r"\s+")


def is_generic_summary(summary: str) -> bool:
    """Return whether a summary uses the known non-distinguishing shape."""
    normalized = " ".join(summary.strip().lower().split())
    return normalized.startswith(("covers ", "added "))


def memory_write_quality_error(
    *,
    title: str,
    content: str,
    summary: str | None,
) -> str | None:
    normalized_title = _normalize_quality_text(title)
    normalized_summary = _normalize_quality_text(summary or "")
    normalized_content = _normalize_quality_text(content)

    title_like_completion = normalized_title.startswith("task_complete") or normalized_title.startswith("task complete")
    summary_like_completion = normalized_summary.startswith("task id:") or "completion marker" in normalized_summary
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

    if title_like_completion or summary_like_completion or content_has_completion_shape:
        return "routine completion/status traces must use task_complete instead of creating memories"
    return None


def _normalize_quality_text(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value.strip().lower())
