from __future__ import annotations

from uuid import NAMESPACE_URL, UUID, uuid5


def direct_action_id(evidence_id: str) -> UUID:
    """Return the stable action identity bridged from direct evidence."""
    return uuid5(NAMESPACE_URL, f"mcp-memory:direct-quality:{evidence_id}")
