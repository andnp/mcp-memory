import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

from mcp_memory.core.curation_direct_mcp import (
    _curator_agentic_provider,
    _direct_curator_prompt,
    _direct_quality_run,
    _direct_receipt_summaries,
    run_curator_direct_mcp,
)
from mcp_memory.core.curation_feedback import (
    _feedback_termination_reason,
    _quality_feedback_payload,
)
from mcp_memory.core.curation_quality import (
    CurationQualityEvidence,
    quality_productive_mutation_count,
)
from mcp_memory.core.curation_reconciliation import (
    CurationProviderAttribution,
    ProviderAttemptIdentity,
    reconcile_provider_attempts,
)
from mcp_memory.core.ports.curation import CandidateDisposition
from mcp_memory.core.ports.tasks import TaskRecord
from mcp_memory.core.sampling import SamplingBatch
from mcp_memory.core.task_handlers.curator_support import build_curator_context_packet
from mcp_memory.curation_store import CurationRun


def _result(
    *evidence: dict[str, object],
    outcome: str = "applied",
    rejection_codes=(),
    receipts=(),
):
    return SimpleNamespace(
        result=SimpleNamespace(
            outcome=outcome,
            rejection_codes=rejection_codes,
            quality_evidence=list(evidence),
            receipts=list(receipts),
        )
    )


def _packet_record(memory_id: str, content: str = "Durable full content") -> SimpleNamespace:
    return SimpleNamespace(
        id=memory_id,
        title=f"Title {memory_id}",
        summary=f"Summary {memory_id}",
        content=content,
        type="fact",
        status="active",
        tags=[],
        workspace_ids=["workspace"],
        metadata={},
    )


def _packet_task(data: dict[str, object] | None = None) -> SimpleNamespace:
    return SimpleNamespace(id="packet-task", data=data or {}, execution_epoch=0)


def test_direct_receipt_summaries_are_bounded_and_compact() -> None:
    """Project canonical receipts into a compact direct-result summary.

    Full receipt content must not cross the direct result boundary.
    """
    run_id = uuid4()
    action_id = uuid4()
    memory_id = uuid4()
    mutation_event_id = uuid4()
    receipt = SimpleNamespace(
        action_id=action_id,
        operation="update_memory_record",
        affected_ids=[memory_id],
        status=SimpleNamespace(value="verified"),
        mutation_event_id=mutation_event_id,
        before_token="before",
        after_token="after",
        error_code=None,
        content="full mutation content must stay in the ledger",
    )
    calls: list[tuple[object, int]] = []

    def list_receipts(receipt_run_id: object, *, limit: int) -> list[object]:
        calls.append((receipt_run_id, limit))
        return [receipt]

    summaries, reason = _direct_receipt_summaries(
        cast(Any, SimpleNamespace(curation=SimpleNamespace(list_receipts=list_receipts))),
        run_id,
    )

    assert calls == [(run_id, 100)]
    assert reason is None
    assert summaries == [
        {
            "action_id": str(action_id),
            "operation": "update_memory_record",
            "affected_ids": [str(memory_id)],
            "status": "verified",
            "mutation_event_id": str(mutation_event_id),
            "before_token": "before",
            "after_token": "after",
            "error_code": None,
        }
    ]
    assert "content" not in summaries[0]


def test_direct_receipt_summaries_explain_reader_unavailability() -> None:
    """Return an explicit reconciliation reason when receipts cannot be read.

    Provider output is not a substitute for canonical action-store receipts.
    """
    summaries, reason = _direct_receipt_summaries(
        cast(Any, SimpleNamespace(curation=SimpleNamespace())),
        uuid4(),
    )

    assert summaries == []
    assert reason == "canonical_receipt_reader_unavailable"


def test_mixed_neutral_feedback_continues_after_measured_regression() -> None:
    result = _result(
        {
            "neutral_reason": None,
            "retrieval_regression_count": 1,
            "wave_status": "accepted",
        },
        {
            "neutral_reason": "no_trusted_query",
            "wave_status": "accepted",
        },
    )

    assert _quality_feedback_payload(result)["retryable"] is True
    assert _feedback_termination_reason(result) is None


def test_neutral_only_feedback_does_not_look_like_safety_failure() -> None:
    result = _result(
        {"neutral_reason": "no_trusted_query", "wave_status": "accepted"},
    )

    assert _quality_feedback_payload(result)["retryable"] is True
    assert _feedback_termination_reason(result) is None


def test_unsafe_rejection_does_not_stop_feedback() -> None:
    result = _result(
        {"neutral_reason": None, "wave_status": "accepted"},
        rejection_codes=("protected_target",),
    )

    assert _quality_feedback_payload(result)["retryable"] is True
    assert _feedback_termination_reason(result) is None


def test_policy_rejection_does_not_stop_feedback_without_quality_evidence() -> None:
    result = _result(
        outcome="deferred",
        rejection_codes=("contradictory_facts",),
    )

    assert _quality_feedback_payload(result)["retryable"] is True
    assert _feedback_termination_reason(result) is None


def test_all_accepted_positive_evidence_still_allows_another_wave() -> None:
    result = _result(
        {"neutral_reason": None, "wave_status": "accepted"},
    )

    assert _feedback_termination_reason(result) is None


def test_repairable_action_failure_retries_without_quality_evidence() -> None:
    action_id = uuid4()
    memory_id = uuid4()
    result = _result(
        outcome="deferred",
        receipts=(
            SimpleNamespace(
                action_id=action_id,
                operation="create_link",
                affected_ids=[memory_id],
                status="rejected",
                error_code="invalid_absent_link_precondition",
            ),
        ),
    )

    feedback = cast(dict[str, Any], _quality_feedback_payload(result))

    assert feedback["retryable"] is True
    assert _feedback_termination_reason(result) is None
    assert feedback["latest_failed_live_run"]["rejected_actions"] == [
        {
            "action_id": str(action_id),
            "operation": "create_link",
            "affected_ids": [str(memory_id)],
            "affected_id_count": 1,
            "error_code": "invalid_absent_link_precondition",
        }
    ]


def test_terminal_action_failure_stops_feedback() -> None:
    result = _result(
        outcome="deferred",
        receipts=(
            SimpleNamespace(
                action_id=uuid4(),
                operation="rewrite_memory",
                affected_ids=[uuid4()],
                status="rejected",
                error_code="action_fatal",
            ),
        ),
    )

    assert _quality_feedback_payload(result)["retryable"] is False
    assert _feedback_termination_reason(result) == "safety_termination"


def test_action_failure_feedback_is_bounded() -> None:
    receipts = tuple(
        SimpleNamespace(
            action_id=uuid4(),
            operation="merge_memories",
            affected_ids=[uuid4() for _ in range(10)],
            status="rejected",
            error_code="action_transient",
        )
        for _ in range(20)
    )

    feedback = cast(
        dict[str, Any],
        _quality_feedback_payload(_result(outcome="deferred", receipts=receipts)),
    )
    failures = cast(
        list[dict[str, Any]],
        feedback["latest_failed_live_run"]["rejected_actions"],
    )

    assert len(failures) == 12
    assert all(len(item["affected_ids"]) == 8 for item in failures)
    assert all(item["affected_id_count"] == 10 for item in failures)


def test_campaign_productive_count_requires_measured_quality_outcome() -> None:
    now = datetime.now(UTC)
    evidence = [
        CurationQualityEvidence(
            run_id=uuid4(),
            action_id=uuid4(),
            operation="rewrite_memory",
            policy_version="1",
            status=status,
            created_at=now,
        )
        for status in ("productive", "structural_only", "neutral", "unverified", "regressed")
    ]

    assert quality_productive_mutation_count(evidence) == 2


def test_direct_curator_prompt_contains_durability_retention_guardrails() -> None:
    prompt = _direct_curator_prompt(
        task=cast(TaskRecord, SimpleNamespace(id="curator-task")),
        seed_records=[],
        campaign_hypothesis=None,
    )

    assert "durable content" in prompt
    assert "transient content" in prompt
    assert "mixed content" in prompt
    assert "deadline, release, incident, historical, or decision meaning" in prompt
    assert "preserve meaningful dates and qualifiers" in prompt
    assert "work logs, status updates, task-complete summaries, and execution residue" in prompt
    assert "advisory cleanup candidates" in prompt
    assert "Never archive or delete solely due to age, date, or access" in prompt
    assert "preserve every durable claim and its meaningful qualifiers" in prompt
    assert "make each title conclusion-first" in prompt
    assert "independently distinguishable without the full record" in prompt
    assert "filenames, symbols, issue or commit IDs, error strings, dates" in prompt
    assert "tags as secondary metadata" in prompt


def test_curator_packet_identity_is_deterministic() -> None:
    """Give identical ordered candidate context the same stable packet identity."""
    records = [_packet_record("seed"), _packet_record("support")]
    batch = SamplingBatch(
        requested_strategy=None,
        strategy_used="semantic",
        strategy_fallback_reason=None,
        candidate_count=2,
        records=cast(Any, records),
        strategy_selection_reason="selected=semantic",
        strategy_selection_scores={"semantic": 0.8},
        selector_feature_snapshot={"strategy_signals": {"recency": 0.2}},
    )
    first = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)), cast(Any, _packet_task()), batch, records[:1], records
    )
    second = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)), cast(Any, _packet_task()), batch, records[:1], records
    )

    assert first.packet_id == second.packet_id
    assert first.to_mapping()["seeds"] == ["seed"]
    assert first.to_mapping()["support"] == ["support"]
    assert first.to_mapping()["record_tokens"]["seed"].startswith("v1:")


def test_curator_packet_exposes_bounded_record_evidence() -> None:
    """Expose advisory record signals without disclosing full record content."""
    record = _packet_record("seed", content="secret full record body")
    record.tags = ["one", "two"]
    batch = SamplingBatch(None, "semantic", None, 1, cast(Any, [record]))

    packet = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)),
        cast(Any, _packet_task()),
        batch,
        [record],
        [record],
    ).to_mapping()

    evidence = packet["records"][0]["evidence"]
    assert evidence["role"] == "seed"
    assert evidence["signals"]["tags"] == ["one", "two"]
    assert evidence["adjacency"] == []
    assert "secret full record body" not in str(evidence)


def test_curator_packet_bounds_adjacency_and_feedback() -> None:
    """Bound relationship descriptors and historical feedback in packet entries."""
    record_id = str(uuid4())
    record = _packet_record(record_id)
    edges: list[object] = [
        SimpleNamespace(source_id=record_id, target_id=memory_id, link_type="SUPPORTS", context="full context")
        for memory_id in ("z", "a", "b", "c")
    ]

    def get_links(_memory_id: str, *, direction: str) -> list[object]:
        return edges if direction == "outgoing" else []

    state = SimpleNamespace(
        disposition=CandidateDisposition.ESCALATED,
        last_disposition_reason="retrieval_regression",
        escalation_count=2,
        last_run_id=uuid4(),
        last_escalated_strategy="quality-signal",
        cooldown_until=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        consecutive_no_op_count=3,
        last_mutated_at=datetime(2026, 1, 1, 0, 2, tzinfo=UTC),
        coverage_evidence_json={"quality_regression": {"neutral_reason": "x" * 200}},
    )
    ctx = SimpleNamespace(
        repository=SimpleNamespace(get_links=get_links),
        curation=SimpleNamespace(get_candidate_state=lambda _memory_id: state),
    )
    batch = SamplingBatch(None, "semantic", None, 1, cast(Any, [record]))

    packet = build_curator_context_packet(
        cast(Any, ctx), cast(Any, _packet_task()), batch, [record], [record]
    ).to_mapping()

    evidence = packet["records"][0]["evidence"]
    assert [item["memory_id"] for item in evidence["adjacency"]] == ["a", "b", "c"]
    assert all(set(item) == {"memory_id", "direction", "type"} for item in evidence["adjacency"])
    assert evidence["prior_feedback"]["reason"] == "retrieval_regression"
    assert len(evidence["prior_feedback"]["neutral_reason"]) == 120
    assert evidence["scheduling_hints"] == {
        "cooldown_until": "2026-01-01T00:05:00+00:00",
        "consecutive_no_op_count": 3,
        "last_mutated_at": "2026-01-01T00:02:00+00:00",
        "last_disposition_reason": "retrieval_regression",
    }
    assert packet["portfolio"] == {
        "record_count": 1,
        "types": {"fact": 1},
        "retrieval_friction_count": 0,
        "history_hints_count": 1,
        "cooldown_tracked_count": 1,
        "recent_mutation_count": 1,
    }


def test_curator_packet_identity_includes_record_evidence() -> None:
    """Change provider-visible record evidence when calculating packet identity."""
    first_record = _packet_record("seed")
    second_record = _packet_record("seed")
    second_record.tags = ["new-anchor"]
    batch = SamplingBatch(None, "semantic", None, 1, cast(Any, [first_record]))

    first = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)), cast(Any, _packet_task()), batch, [first_record], [first_record]
    )
    second = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)), cast(Any, _packet_task()), batch, [second_record], [second_record]
    )

    assert first.packet_id != second.packet_id


def test_curator_packet_records_omit_overflow_with_bounds_metadata() -> None:
    """Enforce configured record and character bounds while explaining omissions."""
    records = [_packet_record("one"), _packet_record("two"), _packet_record("three")]
    batch = SamplingBatch(None, "semantic", None, 3, cast(Any, records))
    packet = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)),
        cast(Any, _packet_task({"packet_max_records": 2, "packet_max_chars": 30})),
        batch,
        records[:1],
        records,
    ).to_mapping()

    assert len(packet["records"]) == 1
    assert packet["limits"]["records"] == 2
    assert packet["limits"]["characters"] == 30
    assert packet["disclosure"]["content"] == "omitted"
    assert "character_limit" in {item["reason"] for item in packet["omissions"]}


def test_direct_curator_prompt_includes_packet_identity_and_summary_only_context() -> None:
    """Send the canonical packet to the provider without exposing full record content."""
    record = _packet_record("seed", content="secret full record body")
    batch = SamplingBatch(None, "semantic", None, 1, cast(Any, [record]))
    packet = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)), cast(Any, _packet_task()), batch, [record], [record]
    )
    prompt = _direct_curator_prompt(
        task=cast(TaskRecord, SimpleNamespace(id="curator-task")),
        seed_records=[record],
        campaign_hypothesis=None,
        context_packet=packet,
    )

    assert packet.packet_id in prompt
    assert '"context_packet"' in prompt
    assert '"content": "omitted"' in prompt
    assert "secret full record body" not in prompt
    assert '"seed_records"' not in prompt


def test_direct_run_persists_packet_identity_and_disclosure_audit() -> None:
    """Use the exact packet identity when constructing the durable curator run."""
    record = _packet_record("seed")
    batch = SamplingBatch(None, "semantic", None, 1, cast(Any, [record]))
    packet = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)),
        cast(Any, _packet_task({"policy_version": "policy-v2"})),
        batch,
        [record],
        [record],
    )
    task = cast(TaskRecord, _packet_task({"policy_version": "policy-v2"}))

    run = _direct_quality_run(task, packet)

    assert run.context_fingerprint == packet.packet_id
    assert run.policy_version == "policy-v2"
    assert run.disclosure_audit["packet_id"] == packet.packet_id
    assert run.disclosure_audit["disclosure"] == packet.to_mapping()["disclosure"]
    assert run.disclosure_audit["limits"] == packet.to_mapping()["limits"]


def test_direct_result_exposes_packet_identity_when_provider_route_is_unavailable() -> None:
    """Expose packet identity in curator results even when no provider session opens."""
    record = _packet_record("seed")
    batch = SamplingBatch(None, "semantic", None, 1, cast(Any, [record]))
    packet = build_curator_context_packet(
        cast(Any, SimpleNamespace(repository=None)), cast(Any, _packet_task()), batch, [record], [record]
    )

    result = asyncio.run(
        run_curator_direct_mcp(
            cast(Any, SimpleNamespace(ai_agent_provider=None)),
            cast(TaskRecord, _packet_task()),
            provider=object(),
            seed_batch=batch,
            sampled_records=[record],
            seed_records=[record],
            claimed_work_item=None,
            work_item_metadata={},
            context_packet=packet,
        )
    )

    assert result["packet_id"] == packet.packet_id


def test_curator_provider_binding_receives_packet_identity() -> None:
    """Bind the supplied packet identity to the direct curator provider context."""
    captured: dict[str, object] = {}

    class _Provider:
        def run_agent(self, prompt: str) -> None:
            del prompt

        def with_usage_context(self, **context: object):
            captured.update(context)
            return self

    task = SimpleNamespace(
        id="packet-binding-task",
        task_name="memory-curator",
        execution_epoch=4,
        workspace_id="workspace",
    )
    provider = _Provider()

    bound = _curator_agentic_provider(
        cast(Any, SimpleNamespace(ai_agent_provider=None)),
        cast(TaskRecord, task),
        provider,
        curation_packet_id="packet-456",
    )

    assert bound is provider
    assert captured["curation_packet_id"] == "packet-456"


def test_direct_curator_prompt_does_not_direct_blanket_date_deletion() -> None:
    prompt = _direct_curator_prompt(
        task=cast(TaskRecord, SimpleNamespace(id="curator-task")),
        seed_records=[],
        campaign_hypothesis=None,
    ).lower()

    assert "delete all dated memories" not in prompt
    assert "delete every dated memory" not in prompt
    assert "archive all dated memories" not in prompt


def test_provider_attempt_reconciliation_requires_exact_run_identity() -> None:
    """Accept provider attempts only when task and execution epoch agree."""
    task_id = uuid4()
    run = CurationRun(
        run_id=uuid4(),
        task_id=task_id,
        execution_epoch=4,
        frontier_key="direct",
        context_fingerprint="context",
    )

    result = reconcile_provider_attempts(
        run,
        [ProviderAttemptIdentity(str(task_id), 4, "task:4:req:1")],
    )

    assert result.disposition is CurationProviderAttribution.EXACT
    assert result.attempt_identities == ("task:4:req:1",)


def test_provider_attempt_reconciliation_fails_closed_for_missing_and_mismatched_rows() -> None:
    """Keep missing and conflicting provider attribution visible at run level."""
    task_id = uuid4()
    run = CurationRun(
        run_id=uuid4(),
        task_id=task_id,
        execution_epoch=4,
        frontier_key="direct",
        context_fingerprint="context",
    )

    missing = reconcile_provider_attempts(run, [SimpleNamespace(task_id=str(task_id), execution_epoch=4)])
    mismatched = reconcile_provider_attempts(
        run,
        [ProviderAttemptIdentity(str(uuid4()), 4, "other:4:req:1")],
    )

    assert missing.disposition is CurationProviderAttribution.MISSING
    assert mismatched.disposition is CurationProviderAttribution.MISMATCHED
