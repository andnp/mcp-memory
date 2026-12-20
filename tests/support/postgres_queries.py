from __future__ import annotations

from collections.abc import Sequence

from mcp_memory.storage.postgres_connection import PostgresConnectionManager


def execute_postgres(manager: PostgresConnectionManager, sql: str, params: tuple[object, ...] = ()) -> None:
    with manager.open_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
        connection.commit()


def executemany_postgres(
    manager: PostgresConnectionManager,
    sql: str,
    params_seq: Sequence[tuple[object, ...]],
) -> None:
    with manager.open_connection() as connection:
        with connection.cursor() as cursor:
            cursor.executemany(sql, params_seq)
        connection.commit()


def query_postgres(
    manager: PostgresConnectionManager,
    sql: str,
    params: tuple[object, ...] = (),
) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    with manager.open_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = list(cursor.fetchall())
        connection.commit()
    return rows
