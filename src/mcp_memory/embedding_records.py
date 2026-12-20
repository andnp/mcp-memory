"""Embedding record and fallback model identity shared by vector store backends."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class EmbeddingRecord:
    source_kind: str
    source_id: str
    workspace_id: str | None
    model_name: str
    embedding: list[float]
    updated_at: float
    memory_updated_at: str | None = None


def is_fallback_embedding_model(model_name: str) -> bool:
    normalized_model_name = model_name.strip().lower()
    return normalized_model_name.startswith("hash:") or normalized_model_name == "hashing-local"
