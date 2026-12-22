from __future__ import annotations

from typing import Any

from mcp_memory.core.curation_policy import is_generic_summary

_OVERSIZED_MEMORY_WARNING_CHARS = 4_000


def _normalize_tags(tags: list[str]) -> list[str]:
    normalized = []
    seen: set[str] = set()
    for tag in tags:
        value = tag.strip().lower().replace("_", "-")
        if not value or value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    return sorted(normalized)


def _merge_memory_metadata(existing: dict[str, Any], override: dict[str, object] | None) -> dict[str, object] | None:
    if override is None:
        return None
    merged: dict[str, object] = dict(existing)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, list) and isinstance(value, list):
            merged[key] = _merge_metadata_lists(current, value)
        else:
            merged[key] = value
    return merged


def _merge_metadata_lists(existing: list[Any], override: list[Any]) -> list[Any]:
    int_values: set[int] = set()
    if all(isinstance(item, int) and not isinstance(item, bool) for item in [*existing, *override]):
        for item in [*existing, *override]:
            int_values.add(int(item))
        return sorted(int_values)
    str_values: set[str] = set()
    if all(isinstance(item, str) for item in [*existing, *override]):
        for item in [*existing, *override]:
            stripped = str(item).strip()
            if stripped:
                str_values.add(stripped)
        return sorted(str_values)
    return list(override)


def _memory_write_quality_warnings(
    *,
    summary: str | None,
    memory_type: str,
    tags: list[str],
    content: str | None = None,
) -> list[str]:
    warnings: list[str] = []
    normalized_memory_type = memory_type.strip().lower()

    if summary is not None and is_generic_summary(summary):
        warnings.append("generic_summary")
    if normalized_memory_type == "observation" and not tags:
        warnings.append("observation_missing_tags")
    if content is not None and len(content.strip()) >= _OVERSIZED_MEMORY_WARNING_CHARS:
        warnings.append("memory_needs_split")
    return warnings
