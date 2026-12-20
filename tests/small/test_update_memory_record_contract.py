from __future__ import annotations

import pytest

from mcp_memory.mcp.adapters import parse_update_memory_record_arguments


def test_parse_keeps_only_requested_changes() -> None:
    parsed = parse_update_memory_record_arguments(
        {"memory_ref": " mem-42 ", "title": "  Fixed title ", "summary": "", "content": None}
    )

    assert parsed == {"memory_ref": "mem-42", "title": "Fixed title"}


def test_parse_accepts_archive_as_only_status() -> None:
    parsed = parse_update_memory_record_arguments({"memory_ref": "mem-42", "status": "archived"})

    assert parsed == {"memory_ref": "mem-42", "status": "archived"}


@pytest.mark.parametrize(
    "arguments",
    [
        {"memory_ref": "mem-42"},
        {"memory_ref": "mem-42", "title": "   ", "status": ""},
        {"memory_ref": "mem-42", "status": "active"},
        {"title": "Fixed title"},
        {"memory_ref": "  ", "title": "Fixed title"},
    ],
)
def test_parse_rejects_requests_without_a_valid_change_and_ref(arguments: dict) -> None:
    with pytest.raises((ValueError, TypeError)):
        parse_update_memory_record_arguments(arguments)
