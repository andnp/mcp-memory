from pathlib import Path

import pytest

from mcp_memory.relational.importer import (
    import_markdown_memory,
    import_markdown_memory_paths,
)
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


def test_import_markdown_memory_creates_relational_record(postgres_manager, tmp_path: Path) -> None:
    file_path = tmp_path / "search-ranking.md"
    file_path.write_text(
        "---\n"
        "type: fact\n"
        "status: active\n"
        "tags: search, ranking\n"
        "created_at: '2026-03-02T09:00:00+00:00'\n"
        "---\n"
        "\n"
        "Search should become summary-first.\n",
        encoding="utf-8",
    )

    repository = PostgresRelationalMemoryRepository(postgres_manager)
    imported = import_markdown_memory(repository, file_path, ["workspace-a"])

    assert imported is not None
    assert imported.type == "fact"
    assert imported.tags == ["ranking", "search"]
    assert imported.workspace_ids == ["workspace-a"]
    assert imported.created_at == "2026-03-02T09:00:00+00:00"
    assert imported.metadata["imported_source_name"] == "search-ranking"
    assert imported.content.strip() == "Search should become summary-first."


def test_import_markdown_memory_paths_imports_multiple_files(postgres_manager, tmp_path: Path) -> None:
    first = tmp_path / "alpha.md"
    second = tmp_path / "beta.md"
    first.write_text("---\ntype: fact\n---\n\nAlpha memory\n", encoding="utf-8")
    second.write_text("---\ntype: plan\n---\n\nBeta memory\n", encoding="utf-8")

    repository = PostgresRelationalMemoryRepository(postgres_manager)
    imported = import_markdown_memory_paths(repository, [str(tmp_path / "*.md")], ["workspace-a"])

    assert [record.title for record in imported if record is not None] == ["Alpha", "Beta"]
