from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MaintenanceFamilyRegistryEntry:
    canonical_task_name: str
    recurring_interval_seconds: float
    autonomous_recurring: bool
    default_task_class: str
    default_priority: int


PROJECT_MANAGER_TASK_NAME = "project-manager"
FACT_CHECKER_TASK_NAME = "fact-checker"
DEDUPLICATOR_TASK_NAME = "deduplicator"
SWEEPER_TASK_NAME = "sweeper"
CURATOR_TASK_NAME = "memory-curator"

# Canonical family registry for the post-wrapper maintenance families.
MAINTENANCE_FAMILY_REGISTRY = {
    DEDUPLICATOR_TASK_NAME: MaintenanceFamilyRegistryEntry(
        canonical_task_name=DEDUPLICATOR_TASK_NAME,
        recurring_interval_seconds=21600.0,
        autonomous_recurring=True,
        default_task_class="deterministic",
        default_priority=70,
    ),
}

MAINTENANCE_TASK_NAMES = (
    PROJECT_MANAGER_TASK_NAME,
    FACT_CHECKER_TASK_NAME,
    DEDUPLICATOR_TASK_NAME,
    SWEEPER_TASK_NAME,
    CURATOR_TASK_NAME,
)

# All maintenance work shares one execution lane.  System1 ingestion is kept
# separate because it is user-facing capture rather than cleanup.
BACKGROUND_CLEANUP_TASK_NAMES = frozenset(MAINTENANCE_TASK_NAMES)

AUTONOMOUS_RECURRING_MAINTENANCE_TASK_NAMES = (
    SWEEPER_TASK_NAME,
    CURATOR_TASK_NAME,
)

DEFAULT_RECURRING_TASK_INTERVAL_SECONDS = 300.0

RECURRING_TASK_INTERVAL_SECONDS = {
    PROJECT_MANAGER_TASK_NAME: 1800.0,
    FACT_CHECKER_TASK_NAME: 1800.0,
    DEDUPLICATOR_TASK_NAME: MAINTENANCE_FAMILY_REGISTRY[DEDUPLICATOR_TASK_NAME].recurring_interval_seconds,
    SWEEPER_TASK_NAME: 21600.0,
    CURATOR_TASK_NAME: 1800.0,
}

# Active autonomous recurring entries only; legacy cleanup names are drained by
# startup migration and no longer participate in idle resume.
AUTONOMOUS_RECURRING_TASK_INTERVAL_SECONDS = {
    task_name: RECURRING_TASK_INTERVAL_SECONDS[task_name]
    for task_name in (
        SWEEPER_TASK_NAME,
        CURATOR_TASK_NAME,
    )
}
