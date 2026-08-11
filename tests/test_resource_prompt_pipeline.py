from __future__ import annotations

from datetime import UTC, datetime

import pytest

from pathway_agent.clinical_plan.domain.clinical_handoff import (
    compute_clinical_plan_hash_v7,
)
from pathway_agent.resource_management.agents._shared.contracts import (
    CandidateResourceOption,
    CoordinatedRequirementChoice,
    ResourceDomainContribution,
)
from pathway_agent.resource_management.domain.models import (
    ResourceEvent,
    ResourceEventType,
    ResourcePlanningStatus,
)
from pathway_agent.resource_management.infrastructure.mcp import (
    ReadOnlyPlanningMCPService,
)
from pathway_agent.resource_management.infrastructure.mcp_context import (
    MCPContextAcquirer,
)
from pathway_agent.resource_management.orchestration.proposal_support import (
    proposal_from_contribution,
    public_contribution,
)
from tests.resource_graph_runner import ResourceGraphRunner
from tests.structured_llm_stub import StructuredLLMStub
from tests.test_resource_management_core import _activity, _handoff

ANCHOR = datetime(2026, 7, 28, tzinfo=UTC)
SCENARIO_ID = "baseline_dgh_7d"


def _planning_case(
    *activities: dict,
) -> tuple[dict, object, tuple, ReadOnlyPlanningMCPService]:
    handoff = _handoff(*activities)
    for activity in handoff["activities"]:
        activity["responsible_service_codes"] = ["MSC:810"]
    handoff["planning_anchor"] = ANCHOR.isoformat()
    digest = compute_clinical_plan_hash_v7(handoff)
    handoff["source_plan_hash"] = digest
    handoff["handoff_id"] = f"handoff-{digest[:20]}"
    planning_mcp = ReadOnlyPlanningMCPService(
        handoff,
        source_plan_hash=digest,
        scenario_id=SCENARIO_ID,
    )
    acquired = MCPContextAcquirer(planning_mcp).acquire(
        handoff,
        scenario_id=SCENARIO_ID,
    )
    return (
        handoff,
        acquired.snapshot,
        acquired.mapping_rules,
        planning_mcp,
    )


def _run_prompt_case(
    handoff: dict,
    snapshot: object,
    mapping_rules: tuple,
    planning_mcp: ReadOnlyPlanningMCPService,
    *,
    llm_client: object,
    idempotency_key: str,
    **pipeline_options: object,
):
    graph = ResourceGraphRunner(
        llm_client=llm_client,
        use_llm=True,
        repository=None,
        **pipeline_options,
    )
    result = graph.run(
        handoff,
        snapshot=snapshot,
        mapping_rules=mapping_rules,
        idempotency_key=idempotency_key,
        planning_anchor=ANCHOR,
        planning_mcp=planning_mcp,
    )
    return graph, result


def test_prompt_pipeline_keeps_ct_execution_and_turnaround_separate() -> None:
    handoff, snapshot, rules, planning_mcp = _planning_case(
        _activity("activity:ct", "diagnostic_imaging")
    )
    _pipeline, result = _run_prompt_case(
        handoff,
        snapshot,
        rules,
        planning_mcp,
        llm_client=StructuredLLMStub(),
        idempotency_key="prompt-ct-turnaround",
    )

    assert result.status in {
        ResourcePlanningStatus.COMPLETED,
        ResourcePlanningStatus.PARTIALLY_SCHEDULED,
    }
    entry = result.entries[0]
    decision = result.duration_decisions[0]
    assert decision.unconstrained_minutes_per_occurrence == 30
    assert entry.service_duration_minutes == 30
    assert entry.result_turnaround_minutes == 60
    assert entry.result_turnaround_evidence_id
    assert result.solver_candidate_proposals
    assert entry.planned_start is not None
    assert entry.planned_end is not None
    assert int((entry.planned_end - entry.planned_start).total_seconds() // 60) == 30
    assert "SOLVER_FACTS_SHA256:" not in entry.scheduling_rationale


def test_prompt_event_replan_forks_mcp_and_locks_duration_decisions() -> None:
    handoff, snapshot, rules, planning_mcp = _planning_case(
        _activity("activity:ct", "diagnostic_imaging")
    )
    pipeline, first = _run_prompt_case(
        handoff,
        snapshot,
        rules,
        planning_mcp,
        llm_client=StructuredLLMStub(),
        idempotency_key="prompt-before-event",
    )
    allocation = first.entries[0].allocations[0]
    event = ResourceEvent(
        event_id="event:scanner-capacity",
        event_type=ResourceEventType.CAPACITY_REDUCTION,
        resource_id=allocation.resource_id,
        effective_slot=allocation.start_slot,
        end_slot=allocation.start_slot + 1,
        capacity_delta=-1,
    )

    replanned = pipeline.replan_after_event(
        handoff,
        snapshot=snapshot,
        event=event,
        mapping_rules=rules,
        idempotency_key="prompt-after-event",
        previous_result=first,
        planning_anchor=ANCHOR,
        planning_mcp=planning_mcp,
    )

    assert replanned.status not in {
        ResourcePlanningStatus.INVALID_HANDOFF,
        ResourcePlanningStatus.RESOURCE_STATE_INCOMPATIBLE,
        ResourcePlanningStatus.AGENT_FAILURE,
    }
    assert replanned.clinical_plan_hash == first.clinical_plan_hash
    assert replanned.duration_decisions == first.duration_decisions
    assert replanned.snapshot_id.startswith(snapshot.snapshot_id + ":event:")
    assert replanned.mcp_calls
    assert all(
        trace.snapshot_id == replanned.snapshot_id for trace in replanned.mcp_calls
    )


def test_duration_ablations_do_not_leak_inputs_between_sources() -> None:
    resource_client = StructuredLLMStub()
    handoff, snapshot, rules, planning_mcp = _planning_case(
        _activity("activity:ct", "diagnostic_imaging")
    )
    _pipeline, resource_only = _run_prompt_case(
        handoff,
        snapshot,
        rules,
        planning_mcp,
        llm_client=resource_client,
        idempotency_key="resource-only-duration",
        duration_evidence_mode="resource_only",
        enable_domain_agents=False,
        enable_site_manager_agent=False,
        enable_explanation_agent=False,
    )
    duration_payload = next(
        call["user_payload"]
        for call in resource_client.calls
        if call["user_payload"]["stage"].startswith("unconstrained_duration")
    )
    exposed_duration = duration_payload["activity_context"]["activity_duration"]
    assert exposed_duration["minutes_per_occurrence"] is None
    assert "Clinical test estimate" not in (exposed_duration["estimation_rationale"])
    assert "ClinicalAgent rationale:" not in (
        resource_only.duration_decisions[0].rationale
    )
    assert (
        resource_only.duration_decisions[0].unconstrained_minutes_per_occurrence == 30
    )

    clinical_client = StructuredLLMStub()
    handoff, snapshot, rules, planning_mcp = _planning_case(
        _activity("activity:ct", "diagnostic_imaging")
    )
    _pipeline, clinical_only = _run_prompt_case(
        handoff,
        snapshot,
        rules,
        planning_mcp,
        llm_client=clinical_client,
        idempotency_key="clinical-only-duration",
        duration_evidence_mode="clinical_only",
        enable_domain_agents=False,
        enable_site_manager_agent=False,
        enable_explanation_agent=False,
    )
    assert not any(
        call["user_payload"]["stage"].startswith("unconstrained_duration")
        for call in clinical_client.calls
    )
    assert (
        clinical_only.duration_decisions[0].unconstrained_minutes_per_occurrence == 30
    )


def test_coordinator_none_really_removes_all_solver_candidates() -> None:
    option = CandidateResourceOption(
        option_id="option:ct:1",
        requirement_id="requirement:ct",
        resource_id="scanner:1",
        rank=1,
        rationale="Grounded scanner candidate.",
        evidence_ids=("mcp:evidence:1",),
    )
    contribution = ResourceDomainContribution(
        contribution_id="contribution:ct",
        activity_id="activity:ct",
        requirement_id="requirement:ct",
        agent_id="imaging_agent",
        resource_kind="imaging",
        options=(option,),
        professional_rationale="One grounded imaging candidate.",
    )
    choice = CoordinatedRequirementChoice(
        requirement_id="requirement:ct",
        contribution_id="contribution:ct",
        selected_option_id=None,
        alternate_option_ids=(),
        rationale="No cross-domain-safe option was selected.",
    )

    proposal = proposal_from_contribution(contribution, choice, "snapshot:1")
    public = public_contribution(contribution, choice)

    assert proposal.options == ()
    assert public.ranked_candidate_resource_ids == ()


def test_fanout_failure_keeps_successful_sibling_trace() -> None:
    class PartialFailureClient:
        model_id = "partial-failure-model"

        def complete_json(self, *, system_prompt: str, user_payload: dict) -> dict:
            if user_payload["activity_context"]["activity_id"] == "activity:bad":
                return {}
            return StructuredLLMStub._resource_duration(user_payload)

    handoff, snapshot, rules, planning_mcp = _planning_case(
        _activity("activity:good", "diagnostic_imaging"),
        _activity("activity:bad", "diagnostic_imaging"),
    )
    _pipeline, result = _run_prompt_case(
        handoff,
        snapshot,
        rules,
        planning_mcp,
        llm_client=PartialFailureClient(),
        idempotency_key="duration-sibling-failure",
        enable_domain_agents=False,
        enable_site_manager_agent=False,
        enable_explanation_agent=False,
    )

    assert result.status == ResourcePlanningStatus.AGENT_FAILURE
    assert len(result.agent_traces) == 2
    assert {trace.status for trace in result.agent_traces} == {
        "succeeded",
        "failed",
    }
    failed = next(trace for trace in result.agent_traces if trace.status == "failed")
    assert failed.attempts == 2


def test_agent_concurrency_is_bounded_and_changes_configuration_hash() -> None:
    handoff = _handoff(_activity("activity:ct", "diagnostic_imaging"))
    one = ResourceGraphRunner(
        llm_client=StructuredLLMStub(),
        max_agent_concurrency=1,
    )
    eight = ResourceGraphRunner(
        llm_client=StructuredLLMStub(),
        max_agent_concurrency=8,
    )

    assert one._configuration_hash(handoff) != eight._configuration_hash(handoff)
    with pytest.raises(ValueError, match="max_agent_concurrency"):
        ResourceGraphRunner(
            llm_client=StructuredLLMStub(),
            max_agent_concurrency=0,
        )
