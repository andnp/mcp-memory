from __future__ import annotations

import pytest

from mcp_memory.config import PostgresStorageConfig
from mcp_memory.storage.postgres import ensure_postgres_schema
from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_repository import PostgresRelationalMemoryRepository

pytestmark = pytest.mark.medium


def _create(repository: PostgresRelationalMemoryRepository, title: str, tags: list[str]):
    memory = repository.create_memory(
        title=title,
        content=f"{title} content",
        memory_type="fact",
        status="active",
        workspace_ids=["workspace-a"],
        tags=tags,
    )
    assert memory is not None
    return memory


@pytest.mark.parametrize(
    ("existing", "written"),
    [
        ("core-rl", "CoreRL"),
        ("uv.lock", "uv-lock"),
        ("worktree", "worktrees"),
        ("experiment-harness", "experiment harness"),
        ("python-3.13", "Python 3.13"),
        ("記憶", "記憶"),
    ],
)
def test_a_new_spelling_reuses_the_existing_tag(
    postgres_manager: PostgresConnectionManager, existing: str, written: str
) -> None:
    """
    A tag that differs from an existing one only in case, separators or a plural s
    is stored under the existing name, on both create and update.
    """
    repository = PostgresRelationalMemoryRepository(postgres_manager)
    _create(repository, "first", [existing])

    created = _create(repository, "second", [written])
    assert created.tags == [existing]

    updated = repository.update_memory(created.id, tags=[written, "other"])
    assert updated is not None
    assert updated.tags == sorted([existing, "other"])


@pytest.mark.parametrize(
    ("first", "second"),
    [("v3.1", "v31"), ("c", "c++"), ("analysis", "analysi"), ("redis", "redi"), ("class", "clas"), ("記憶", "検索")],
)
def test_tags_with_different_meanings_stay_apart(
    postgres_manager: PostgresConnectionManager, first: str, second: str
) -> None:
    """
    Version numbers, symbols, words that merely end in s, and non-Latin tags are not
    treated as spellings of each other.
    """
    repository = PostgresRelationalMemoryRepository(postgres_manager)

    assert _create(repository, "both", [first, second]).tags == sorted([first, second])


def test_two_spellings_written_together_become_one_tag(postgres_manager: PostgresConnectionManager) -> None:
    """
    One write that contains two spellings of a new tag stores a single tag.
    """
    repository = PostgresRelationalMemoryRepository(postgres_manager)

    assert len(_create(repository, "first", ["reward-model", "reward_models"]).tags) == 1


def test_schema_upgrade_merges_duplicate_tags(postgres_storage_config: PostgresStorageConfig) -> None:
    """
    Upgrading an older database keeps the most used spelling of each tag, moves every
    memory onto it, and refreshes the search text of the memories that changed.
    """
    ensure_postgres_schema(postgres_storage_config)
    with PostgresConnectionManager(postgres_storage_config) as manager:
        repository = PostgresRelationalMemoryRepository(manager)
        memories = [_create(repository, title, []) for title in ("one", "two", "three")]
        with manager.open_connection() as connection, connection.cursor() as cursor:
            cursor.execute("ALTER TABLE tags DROP COLUMN key")
            cursor.execute("INSERT INTO tags (name) VALUES ('core-rl'), ('CoreRL'), ('ale'), ('ALE'), ('kept')")
            for memory, tags in zip(
                memories, (["core-rl", "ALE"], ["core-rl", "CoreRL"], ["ale", "kept"]), strict=True
            ):
                cursor.execute(
                    "INSERT INTO memory_tags (memory_id, tag_id) SELECT %s, id FROM tags WHERE name = ANY(%s::text[])",
                    (memory.id, tags),
                )
            cursor.execute("UPDATE schema_metadata SET value = '41' WHERE key = 'schema_version'")
            connection.commit()

        ensure_postgres_schema(postgres_storage_config)

        upgraded = [repository.get_memory(memory.id) for memory in memories]
        assert [memory.tags for memory in upgraded if memory is not None] == [
            ["ale", "core-rl"],
            ["core-rl"],
            ["ale", "kept"],
        ]
        with manager.open_connection() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT name FROM tags ORDER BY name")
            assert cursor.fetchall() == [("ale",), ("core-rl",), ("kept",)]
            cursor.execute(
                "SELECT memory_id FROM memory_search_documents WHERE search_document @@ to_tsquery('simple', 'ale')"
            )
            assert cursor.fetchall() == [(memories[0].id,)]
