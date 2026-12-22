from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CuratorLink:
    source_ref: str
    link_type: str
    target_ref: str
    context: str


@dataclass(frozen=True, slots=True)
class CuratorMemory:
    memory_id: str
    ref: str
    memory_type: str
    title: str
    summary: str
    content: str
    tags: tuple[str, ...]
    recorded: str
    updated: str
    token: str
    graph_token: str
    cooling: bool = False


@dataclass(frozen=True, slots=True)
class CuratorGroup:
    memories: tuple[CuratorMemory, ...]
    links: tuple[CuratorLink, ...]
    packet_id: str
