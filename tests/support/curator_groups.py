from __future__ import annotations

from mcp_memory.core.curator_group import CuratorGroup, CuratorMemory

SHARED_TEXT = "The ingest queue drains slowly because the embedding worker retries every request."


def curator_memory(
    number: int,
    *,
    content: str = SHARED_TEXT,
    title: str = "Ingest queue backlog",
    summary: str = "Embedding retries slow the ingest queue.",
    memory_type: str = "observation",
    cooling: bool = False,
) -> CuratorMemory:
    return CuratorMemory(
        memory_id=f"00000000-0000-0000-0000-{number:012d}",
        ref=f"mem-{number}",
        memory_type=memory_type,
        title=title,
        summary=summary,
        content=content,
        tags=("ingest",),
        recorded="2026-01-01",
        updated="2026-01-02",
        token=f"token-{number}",
        graph_token=f"graph-{number}",
        cooling=cooling,
    )


def curator_group(*memories: CuratorMemory) -> CuratorGroup:
    return CuratorGroup(memories=memories, links=(), packet_id="packet")
