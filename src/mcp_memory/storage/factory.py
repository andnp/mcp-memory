from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from mcp_memory.storage.postgres import build_postgres_runtime_components
from mcp_memory.storage.types import PostgresBackendNotImplementedError, StorageBackendResources, StorageBootstrapSpec

__all__ = [
    "PostgresBackendNotImplementedError",
    "StorageBackendResources",
    "build_storage_runtime_components",
]


def _validate_postgres_dsn(dsn: str) -> None:
    normalized_dsn = dsn.strip()
    if not normalized_dsn:
        raise ValueError("storage.postgres.dsn must be set to run the memory runtime")
    if urlsplit(normalized_dsn).scheme.lower() not in {"postgres", "postgresql"}:
        raise ValueError("storage.postgres.dsn must use the postgres:// or postgresql:// scheme")


def build_storage_runtime_components(
    spec: StorageBootstrapSpec,
    *,
    embedder: Any,
    enable_background_repair_queue: bool,
) -> StorageBackendResources:
    _validate_postgres_dsn(spec.config.storage.postgres.dsn)
    return build_postgres_runtime_components(
        spec,
        embedder=embedder,
        enable_background_repair_queue=enable_background_repair_queue,
    )
