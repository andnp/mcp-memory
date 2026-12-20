"""Workspace scope sentinel and log filter SQL shared by SQLite and Postgres runtime log stores."""

from __future__ import annotations


class AllWorkspacesSentinel:
    pass


ALL_WORKSPACES = AllWorkspacesSentinel()


def build_log_filters(
    *,
    workspace_id: str | None,
    level: str | None,
    logger_name: str | None,
    source: str | None,
    query: str | None,
    after: float | None,
    before: float | None,
):
    clauses: list[str] = []
    params: list[object] = []
    if workspace_id is not None:
        clauses.append("workspace_id = ?")
        params.append(workspace_id)
    if level is not None:
        clauses.append("level = ?")
        params.append(level)
    if logger_name is not None:
        clauses.append("logger_name = ?")
        params.append(logger_name)
    if source is not None:
        clauses.append("source = ?")
        params.append(source)
    if query is not None and query.strip():
        needle = f"%{query.strip()}%"
        clauses.append("(message LIKE ? OR logger_name LIKE ? OR source LIKE ?)")
        params.extend([needle, needle, needle])
    if after is not None:
        clauses.append("created_at >= ?")
        params.append(after)
    if before is not None:
        clauses.append("created_at <= ?")
        params.append(before)
    return ("" if not clauses else " WHERE " + " AND ".join(clauses)), params


def workspace_scope_clause(workspace_id: str | None):
    if workspace_id is None:
        return "", []
    return " WHERE workspace_id = ?", [workspace_id]
