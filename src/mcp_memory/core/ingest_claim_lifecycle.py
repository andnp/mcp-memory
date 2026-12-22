from __future__ import annotations

from mcp_memory.context import ApplicationContext


def _finalize_claimed_ingest_entries(
    ctx: ApplicationContext,
    *,
    task_id: str,
    handled_entry_ids: list[int],
) -> tuple[list[int], list[int], list[int]]:
    if ctx.journal is None:
        return [], [], []
    claimed_ids = ctx.journal.get_claimed_entry_ids(task_id)
    claimed_entry_id_set = set(claimed_ids)
    handled_claimed_entry_ids = [entry_id for entry_id in handled_entry_ids if entry_id in claimed_entry_id_set]
    recoverable_ids = ctx.journal.move_claimed_entry_ids_to_recoverable(task_id, handled_claimed_entry_ids)
    recoverable_entry_id_set = set(recoverable_ids)
    released_ids = ctx.journal.release_claimed_entry_ids(
        task_id,
        [entry_id for entry_id in claimed_ids if entry_id not in recoverable_entry_id_set],
    )
    return _ordered_unique(claimed_ids), recoverable_ids, released_ids


def _ordered_unique(entry_ids: list[int]) -> list[int]:
    return list(dict.fromkeys(entry_ids))
