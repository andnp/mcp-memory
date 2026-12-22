from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

from mcp_memory.backup_retention import has_recent_backup
from mcp_memory.config import resolve_backup_dir
from mcp_memory.core.journal_operations import flush_record_thought_writeback_outbox
from mcp_memory.daemon_ports import (
    EmbeddingModelPort,
    SearchPreparationPort,
    WritebackDependencies,
    WritebackFlushPort,
)
from mcp_memory.management.frontend_build import ensure_dashboard_frontend_built
from mcp_memory.mcp.runtime import DaemonCapabilityBundle
from mcp_memory.postgres_backup import create_and_prune_postgres_backup

logger = logging.getLogger(__name__)
RECORD_THOUGHT_WRITEBACK_FLUSH_INTERVAL_SECONDS = 5.0


def ensure_dashboard_frontend_ready(static_root: Path) -> None:
    result = ensure_dashboard_frontend_built(static_root=static_root)
    if result.status == "up_to_date":
        logger.debug("Dashboard frontend bundle is up to date")
        return
    if result.status == "built":
        logger.info("Dashboard frontend rebuilt at startup from %s", result.frontend_root)
        return
    logger.warning(
        "Dashboard frontend build step did not complete cleanly: status=%s returncode=%s message=%s",
        result.status,
        result.returncode,
        result.message,
    )


async def warm_embedding_model(daemon: DaemonCapabilityBundle) -> bool:
    embedder = daemon.resources.embedder
    if not isinstance(embedder, EmbeddingModelPort):
        return False
    return bool(await asyncio.to_thread(embedder.cache_model))


async def prepare_search(daemon: DaemonCapabilityBundle) -> None:
    search = daemon.memory.relational_search
    if not isinstance(search, SearchPreparationPort):
        return
    try:
        await asyncio.to_thread(search.prepare_search)
    except Exception:
        logger.exception("search could not be prepared at startup, so the first search will retry")


def consume_embedding_warmup_result(task: asyncio.Task[bool]) -> None:
    with suppress(asyncio.CancelledError):
        task.result()


async def run_periodic_backup_loop(
    daemon: DaemonCapabilityBundle,
) -> None:
    config = daemon.memory.config
    if config is None:
        return

    backup_config = config.backups
    if not backup_config.enabled:
        return

    postgres_dsn = config.storage.postgres.dsn
    backup_dir = resolve_backup_dir()
    should_run_immediately = backup_config.create_startup_snapshot and not has_recent_backup(
        backup_dir,
        interval_seconds=backup_config.interval_seconds,
        suffix=".dump",
    )
    while True:
        if not should_run_immediately:
            await asyncio.sleep(backup_config.interval_seconds)
        should_run_immediately = False
        try:
            result = await asyncio.to_thread(
                create_and_prune_postgres_backup,
                postgres_dsn,
                backup_dir,
                max_snapshots=backup_config.max_snapshots,
            )
            logger.info(
                "Postgres backup snapshot created: %s pruned=%s",
                result.backup_path,
                len(result.pruned_paths),
            )
        except Exception as exc:
            logger.warning("Postgres backup snapshot failed: %s", exc)


def resolve_record_thought_writeback_flush_context(
    daemon: DaemonCapabilityBundle,
) -> WritebackDependencies | None:
    return daemon.writeback


def flush_record_thought_writeback_once(
    daemon: DaemonCapabilityBundle,
    *,
    flush_fn: WritebackFlushPort = flush_record_thought_writeback_outbox,
) -> int:
    writeback = resolve_record_thought_writeback_flush_context(daemon)
    if writeback is None:
        return 0
    result = flush_fn(
        writeback.journal,
        task_queue=writeback.task_queue,
        suppression_config=writeback.suppression_config,
        writeback_cache=writeback.writeback_cache,
    )
    if result.flushed_count > 0:
        logger.info(
            "Flushed %s queued record_thought writeback entr%s",
            result.flushed_count,
            "y" if result.flushed_count == 1 else "ies",
        )
    return result.flushed_count


async def run_record_thought_writeback_flush_loop(
    daemon: DaemonCapabilityBundle,
    *,
    executor: ThreadPoolExecutor,
    poll_seconds: float = RECORD_THOUGHT_WRITEBACK_FLUSH_INTERVAL_SECONDS,
) -> None:
    loop = asyncio.get_running_loop()
    while True:
        try:
            await loop.run_in_executor(executor, flush_record_thought_writeback_once, daemon)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Record-thought writeback flush loop failed", exc_info=True)
        await asyncio.sleep(poll_seconds)
