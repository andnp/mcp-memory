from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from mcp_memory.config import CurationConfig
from mcp_memory.context import ApplicationContext
from mcp_memory.core.curation_investigation import CURATOR_AGENT_TOOLS
from mcp_memory.core.task_handlers import CURATOR_TASK_NAME
from mcp_memory.core.tasks import TaskRecord

pytestmark = pytest.mark.medium


def _curator_task(task_id: str) -> TaskRecord:
    return TaskRecord(
        id=task_id,
        task_name=CURATOR_TASK_NAME,
        data={},
        workspace_id="workspace-a",
        status="running",
        priority=100,
        retries_count=0,
        max_retries=3,
        created_at=0.0,
        updated_at=0.0,
        available_at=0.0,
        claimed_at=0.0,
        started_at=0.0,
        completed_at=None,
        last_error=None,
        execution_epoch=7,
    )


def test_curator_config_has_no_legacy_execution_flags() -> None:
    config = CurationConfig()

    assert not hasattr(config, "shadow_mode_enabled")
    assert not hasattr(config, "normalize_execution_enabled")
    assert not hasattr(config, "create_link_execution_enabled")


def test_curator_requires_an_agentic_provider() -> None:
    from mcp_memory.core.curation_direct_mcp import _curator_agentic_provider

    task = _curator_task("curator-agentic-task")

    assert (
        _curator_agentic_provider(
            cast(ApplicationContext, SimpleNamespace(ai_agent_provider=None)),
            task,
            object(),
        )
        is None
    )


def test_curator_prompt_requires_direct_mcp_mutations() -> None:
    from mcp_memory.core.curation_direct_mcp import _direct_curator_prompt

    task = _curator_task("direct-mcp-task")

    prompt = _direct_curator_prompt(
        task=task,
        seed_records=[],
        campaign_hypothesis=None,
    )

    assert "no planning or submission stage" in prompt
    assert "submit_curation_plan" not in prompt
    assert all(tool_name.startswith("internal_") for tool_name in CURATOR_AGENT_TOOLS)


def test_curator_prompt_resolves_contradictions_by_supersession() -> None:
    """Let the newest record win a genuine contradiction, keeping durable detail."""
    from mcp_memory.core.curation_direct_mcp import _direct_curator_prompt

    prompt = _direct_curator_prompt(
        task=_curator_task("supersession-task"),
        seed_records=[],
        campaign_hypothesis=None,
    )

    assert "most recently updated record as canonical" in prompt
    assert "merge any durable detail" in prompt
    assert "archive the superseded record" in prompt
    assert "are not contradictions" in prompt


def test_curator_prompt_treats_access_as_supporting_durability_evidence() -> None:
    """Let access signals strengthen an archive decision without ever deciding it alone."""
    from mcp_memory.core.curation_direct_mcp import _direct_curator_prompt

    prompt = _direct_curator_prompt(
        task=_curator_task("durability-task"),
        seed_records=[],
        campaign_hypothesis=None,
    )

    assert "Archive a record when it carries no durable claim" in prompt
    assert "never sufficient reason on their own" in prompt
    assert "however old or unread" in prompt
    assert "Never archive or delete solely due to age" not in prompt

