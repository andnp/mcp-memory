from __future__ import annotations

import logging

from rich.console import Console
from rich.logging import RichHandler

from mcp_memory.mcp.runtime import resolve_global_daemon_bootstrap_spec
from mcp_memory.storage.postgres_runtime_log_store import PostgresStructuredLogHandler

_LOG_CONSOLE = Console(stderr=True)


def configure_cli_logging(debug: bool):
    _configure_root_logging(
        debug,
        handlers=[RichHandler(rich_tracebacks=True, console=_LOG_CONSOLE)],
    )


def configure_global_daemon_logging(
    debug: bool,
    *,
    console_output: bool,
    source: str,
):
    _configure_root_logging(debug, handlers=[logging.NullHandler()])
    spec = resolve_global_daemon_bootstrap_spec()
    handlers: list[logging.Handler] = []
    if console_output:
        handlers.append(RichHandler(rich_tracebacks=True, console=_LOG_CONSOLE))
    stored_logs = PostgresStructuredLogHandler(
        config=spec.config.storage.postgres,
        logging_config=spec.config.logging,
        workspace_id=None,
        source=source,
    )
    # The stored log is capped by row count, so routine messages would push out problems.
    stored_logs.setLevel(logging.WARNING)
    handlers.append(stored_logs)
    _configure_root_logging(debug, handlers=handlers)


def _configure_root_logging(debug: bool, *, handlers: list[logging.Handler]):
    level = logging.DEBUG if debug else logging.INFO
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)
    for handler in handlers or [logging.NullHandler()]:
        root.addHandler(handler)
