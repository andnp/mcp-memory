"""Authoritative telemetry contracts for curator executions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from mcp_memory.operational_store_rows import ProviderUsageSample

QualityClassification = Literal["improved", "neutral", "regression"]


@dataclass(frozen=True, slots=True)
class CuratorTokenTotals:
    """Tokens observed on uniquely identified provider attempts."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class CuratorTokenEconomics:
    """Token denominators for comparing curator execution efficiency."""

    uncached_input_tokens: int = 0
    tokens_per_provider_attempt: float | None = None
    tokens_per_verified_mutation: float | None = None
    tokens_per_quality_evidence: float | None = None


@dataclass(frozen=True, slots=True)
class CuratorSessionTelemetry:
    """Session and turn counts derived from identified provider attempts."""

    session_count: int = 0
    turn_count: int = 0
    max_turns_per_session: int = 0


@dataclass(frozen=True, slots=True)
class CuratorTelemetryDiscrepancies:
    """Differences between independently persisted telemetry sources."""

    provider_attempts_without_identity: int = 0
    provider_attempts_without_task: int = 0
    provider_attempts_without_execution: int = 0
    reported_tool_calls_delta: int = 0
    reported_mutations_delta: int = 0
    verified_mutations_delta: int = 0


@dataclass(frozen=True, slots=True)
class CuratorEvidenceChain:
    """Observed links between action receipts and quality observations."""

    receipt_count: int = 0
    quality_evidence_count: int = 0
    matched_action_count: int = 0
    receipts_without_quality_evidence: int = 0
    quality_evidence_without_receipt: int = 0
    receipts_without_action_id: int = 0
    quality_evidence_without_action_id: int = 0


@dataclass(frozen=True, slots=True)
class CuratorTelemetry:
    """Reconciled curator telemetry, separated by evidence authority."""

    internal_tool_calls: int = 0
    provider_attempts: int = 0
    verified_mutations: int = 0
    productive_mutations: int = 0
    quality_evidence: int = 0
    quality_improvements: int = 0
    quality_neutral: int = 0
    quality_regressions: int = 0
    failures: int = 0
    retries: int = 0
    token_totals: CuratorTokenTotals = CuratorTokenTotals()
    token_economics: CuratorTokenEconomics = CuratorTokenEconomics()
    sessions: CuratorSessionTelemetry = CuratorSessionTelemetry()
    unattributed_calls: int = 0
    discrepancies: CuratorTelemetryDiscrepancies = CuratorTelemetryDiscrepancies()
    evidence_chain: CuratorEvidenceChain = CuratorEvidenceChain()

    @property
    def compatibility_mutations(self) -> int:
        """Legacy result projection; authoritative value is productive_mutations."""

        return self.productive_mutations

    @property
    def compatibility_provider_calls(self) -> int:
        """Legacy result projection; authoritative value is provider_attempts."""

        return self.provider_attempts


@dataclass(frozen=True, slots=True)
class CuratorProviderAggregation:
    """Deduplicated provider evidence for one curator reporting window."""

    provider_attempts: int = 0
    failures: int = 0
    retries: int = 0
    token_totals: CuratorTokenTotals = CuratorTokenTotals()
    sessions: CuratorSessionTelemetry = CuratorSessionTelemetry()
    unattributed_calls: int = 0


def aggregate_provider_attempts(
    samples: Iterable[ProviderUsageSample],
) -> CuratorProviderAggregation:
    """Reconcile provider rows by stable attempt identity.

    A provider row is authoritative only when it carries task, epoch, request,
    and attempt identity. Missing identity is surfaced, never grouped by name.
    """

    identified: dict[str, ProviderUsageSample] = {}
    unattributed_calls = 0
    for sample in samples:
        identity = sample.attempt_identity
        if not identity or not sample.task_id or sample.execution_epoch is None or not sample.request_id or sample.attempt is None:
            unattributed_calls += 1
            continue
        previous = identified.get(identity)
        if previous is None or _sample_precedence(sample) > _sample_precedence(previous):
            identified[identity] = sample

    retry_groups: dict[str, int] = {}
    session_turns: dict[str, int] = {}
    failures = 0
    tokens = CuratorTokenTotals()
    for sample in identified.values():
        group = f"{sample.task_id}:{sample.execution_epoch}"
        retry_groups[group] = retry_groups.get(group, 0) + 1
        session = f"{sample.task_id}:{sample.execution_epoch}:{sample.request_id}"
        session_turns[session] = session_turns.get(session, 0) + 1
        if sample.status not in {"success", "running"}:
            failures += 1
        tokens = _add_tokens(tokens, sample)

    return CuratorProviderAggregation(
        provider_attempts=len(identified),
        failures=failures,
        retries=sum(max(count - 1, 0) for count in retry_groups.values()),
        token_totals=tokens,
        sessions=CuratorSessionTelemetry(
            session_count=len(session_turns),
            turn_count=sum(session_turns.values()),
            max_turns_per_session=max(session_turns.values(), default=0),
        ),
        unattributed_calls=unattributed_calls,
    )


def _sample_precedence(sample: ProviderUsageSample) -> tuple[int, float]:
    return (int(sample.status != "running"), sample.created_at)


def _add_tokens(total: CuratorTokenTotals, sample: ProviderUsageSample) -> CuratorTokenTotals:
    return CuratorTokenTotals(
        input_tokens=total.input_tokens + (sample.input_tokens or 0),
        output_tokens=total.output_tokens + (sample.output_tokens or 0),
        cached_input_tokens=total.cached_input_tokens + (sample.cached_input_tokens or 0),
        cache_write_tokens=total.cache_write_tokens + (sample.cache_write_tokens or 0),
        reasoning_tokens=total.reasoning_tokens + (sample.reasoning_tokens or 0),
        total_tokens=total.total_tokens + (sample.total_tokens or 0),
    )


def project_curator_telemetry(
    payload: Mapping[str, object],
    *,
    provider: CuratorProviderAggregation | None = None,
) -> CuratorTelemetry:
    """Project a task result from persisted curator evidence.

    Provider-reported investigation counts are retained only as discrepancy
    inputs; mutation and tool totals come from the persisted evidence payload.
    """

    campaign = payload.get("curation_campaign_result")
    campaign_payload = campaign if isinstance(campaign, Mapping) else {}
    quality = campaign_payload.get("quality_evidence", payload.get("quality_evidence"))
    quality_count = len(quality) if isinstance(quality, list) else 0
    quality_counts = _classify_quality_evidence(quality)
    evidence_chain = _evidence_chain(
        campaign_payload.get("curation_receipts", payload.get("curation_receipts")),
        quality,
    )
    internal_tool_calls = _non_negative_int(
        campaign_payload.get("tool_calls_executed", payload.get("tool_calls_executed"))
    )
    verified_mutations = _non_negative_int(
        campaign_payload.get("verified_mutation_count", payload.get("verified_mutation_count"))
    )
    productive_mutations = _non_negative_int(
        campaign_payload.get("productive_mutation_count", payload.get("mutations"))
    )
    reported_tool_calls = _non_negative_int(campaign_payload.get("provider_reported_tool_calls"))
    reported_mutations = _non_negative_int(campaign_payload.get("provider_reported_mutations"))
    authoritative_provider = provider or CuratorProviderAggregation(
        provider_attempts=_non_negative_int(payload.get("provider_calls_used")),
        failures=_non_negative_int(payload.get("provider_failure_count")),
        retries=_non_negative_int(payload.get("retry_count")),
        unattributed_calls=_non_negative_int(payload.get("unattributed_provider_calls")),
    )
    token_economics = _token_economics(
        authoritative_provider.token_totals,
        provider_attempts=authoritative_provider.provider_attempts,
        verified_mutations=verified_mutations,
        quality_evidence=quality_count,
    )
    return CuratorTelemetry(
        internal_tool_calls=internal_tool_calls,
        provider_attempts=authoritative_provider.provider_attempts,
        verified_mutations=verified_mutations,
        productive_mutations=productive_mutations,
        quality_evidence=quality_count,
        quality_improvements=quality_counts["improved"],
        quality_neutral=quality_counts["neutral"],
        quality_regressions=quality_counts["regression"],
        failures=authoritative_provider.failures,
        retries=authoritative_provider.retries,
        token_totals=authoritative_provider.token_totals,
        token_economics=token_economics,
        sessions=authoritative_provider.sessions,
        unattributed_calls=authoritative_provider.unattributed_calls,
        discrepancies=CuratorTelemetryDiscrepancies(
            reported_tool_calls_delta=reported_tool_calls - internal_tool_calls,
            reported_mutations_delta=reported_mutations - productive_mutations,
            verified_mutations_delta=verified_mutations - productive_mutations,
        ),
        evidence_chain=evidence_chain,
    )


def _non_negative_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    return 0


def _token_economics(
    totals: CuratorTokenTotals,
    *,
    provider_attempts: int,
    verified_mutations: int,
    quality_evidence: int,
) -> CuratorTokenEconomics:
    return CuratorTokenEconomics(
        uncached_input_tokens=max(totals.input_tokens - totals.cached_input_tokens, 0),
        tokens_per_provider_attempt=_ratio(totals.total_tokens, provider_attempts),
        tokens_per_verified_mutation=_ratio(totals.total_tokens, verified_mutations),
        tokens_per_quality_evidence=_ratio(totals.total_tokens, quality_evidence),
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator < 1:
        return None
    return round(numerator / denominator, 3)


def classify_quality_utility(
    composite_utility: float | None,
    *,
    neutral_reason: object = None,
) -> QualityClassification:
    """Classify quality without treating zero utility as a regression."""

    if neutral_reason is not None or composite_utility is None or composite_utility == 0.0:
        return "neutral"
    return "regression" if composite_utility < 0.0 else "improved"


def _classify_quality_evidence(value: object) -> dict[QualityClassification, int]:
    counts: dict[QualityClassification, int] = {"improved": 0, "neutral": 0, "regression": 0}
    if not isinstance(value, list):
        return counts
    for item in value:
        if not isinstance(item, Mapping):
            continue
        components = [
            item.get("retrieval_utility_delta"),
            item.get("content_quality_delta"),
            item.get("engagement_utility_delta"),
        ]
        numeric = [number for number in components if isinstance(number, int | float) and not isinstance(number, bool)]
        classification = classify_quality_utility(
            sum(numeric) if numeric else None,
            neutral_reason=item.get("neutral_reason"),
        )
        counts[classification] += 1
    return counts


def _evidence_chain(receipts: object, quality: object) -> CuratorEvidenceChain:
    receipt_rows = receipts if isinstance(receipts, list) else []
    quality_rows = quality if isinstance(quality, list) else []
    receipt_ids = {
        str(row["action_id"])
        for row in receipt_rows
        if isinstance(row, Mapping) and row.get("action_id")
    }
    quality_ids = {
        str(row["action_id"])
        for row in quality_rows
        if isinstance(row, Mapping) and row.get("action_id")
    }
    matched = receipt_ids & quality_ids
    return CuratorEvidenceChain(
        receipt_count=len(receipt_rows),
        quality_evidence_count=len(quality_rows),
        matched_action_count=len(matched),
        receipts_without_quality_evidence=max(len(receipt_ids - quality_ids), 0),
        quality_evidence_without_receipt=max(len(quality_ids - receipt_ids), 0),
        receipts_without_action_id=sum(
            not isinstance(row, Mapping) or not row.get("action_id")
            for row in receipt_rows
        ),
        quality_evidence_without_action_id=sum(
            not isinstance(row, Mapping) or not row.get("action_id")
            for row in quality_rows
        ),
    )
