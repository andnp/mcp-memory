from __future__ import annotations

from collections.abc import Sequence

from mcp_memory.storage.session import CursorLike


def replace_memory_tags(cursor: CursorLike, memory_id: str, tags: Sequence[str]):
    """Tag a memory, reusing existing tags that differ only in spelling, and return the names used."""
    cursor.execute("DELETE FROM memory_tags WHERE memory_id = %s", (memory_id,))
    if not tags:
        return []
    names = sorted(tags)
    cursor.execute("INSERT INTO tags (name) SELECT unnest(%s::text[]) ON CONFLICT DO NOTHING", (names,))
    cursor.execute(
        """
        WITH applied AS (
            INSERT INTO memory_tags (memory_id, tag_id)
            SELECT %s, id FROM tags WHERE key IN (SELECT memory_tag_key(name) FROM unnest(%s::text[]) AS name)
            RETURNING tag_id
        )
        SELECT name FROM tags WHERE id IN (SELECT tag_id FROM applied) ORDER BY name
        """,
        (memory_id, names),
    )
    return [str(row[0]) for row in cursor.fetchall()]
