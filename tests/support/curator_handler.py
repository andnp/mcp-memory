"""Run the curator handler against a real Postgres store with a fake provider and search."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

from mcp_memory.context import ApplicationContext
from mcp_memory.core.providers.interfaces import JSONTaskProvider
from mcp_memory.core.task_handlers.curator_handlers import handle_memory_curator_task
from tests.support.curator_candidate_fixtures import make_task

Decide = Callable[[dict[str, dict[str, Any]]], list[dict[str, object]]]


class FakeProvider:
    """Answer the one JSON call from the offered memories, keyed by title."""

    def __init__(self, decide: Decide, *, during_call: Callable[[], Awaitable[None]] | None = None) -> None:
        self.decide = decide
        self.during_call = during_call

    async def ask_json(self, prompt: str) -> dict[str, object]:
        offered = json.loads(prompt.rsplit("\nMEMORIES:\n", 1)[1].split("\nLINKS:\n")[0])
        if self.during_call is not None:
            await self.during_call()
        return {"decisions": self.decide({memory["title"]: memory for memory in offered})}


def keep_all(offered: dict[str, dict[str, Any]]) -> list[dict[str, object]]:
    return [{"action": "keep", "memory_ref": memory["memory_ref"], "reason": "focused"} for memory in offered.values()]


class AllActiveVectors:
    """Give every memory an embedding and rate every active memory as similar, so the group ignores geometry."""

    def __init__(self, repository: Any) -> None:
        self.repository = repository

    def get(self, *, source_kind: str, source_id: str, model_name: str) -> SimpleNamespace:
        return SimpleNamespace(embedding=[1.0])

    def search(
        self, *, source_kind: str, model_name: str, query_embedding: list[float], limit: int
    ) -> list[tuple[str, float]]:
        records = self.repository.list_memories(status="active", limit=50)
        return [(record.id, 1.0) for record in records][:limit]


def curator_context(stores: SimpleNamespace, **overrides: object) -> SimpleNamespace:
    fields: dict[str, object] = {
        "repository": stores.repository,
        "embedder": SimpleNamespace(model_name="test-model"),
        "vector_store": AllActiveVectors(stores.repository),
        "curation": stores.curation,
        "curation_action_store": stores.actions,
        "mutation_history": stores.history,
        "db_manager": stores.manager,
        "workspace_id": None,
        "config": None,
    }
    return SimpleNamespace(**(fields | overrides))


def curator_task():
    return replace(make_task("never-surfaced"), id=str(uuid4()), workspace_id=None)


async def run_curator(context: SimpleNamespace, provider: JSONTaskProvider, task=None) -> dict[str, Any]:
    return await handle_memory_curator_task(cast(ApplicationContext, context), task or curator_task(), provider)
