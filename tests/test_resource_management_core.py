from __future__ import annotations

import importlib.util
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

from pathway_agent.clinical_plan.domain.clinical_handoff import (
    compute_clinical_plan_hash_v7,
)
from pathway_agent.resource_management import (
    ActivityDisposition,
    AuthorizedCapacityActionExecutor,
    CapacitySlot,
    ConditionActivationEvent,
    RequirementTemplate,
    ResourceDefinition,
    ResourceEvent,
    ResourceEventType,
    ResourceKind,
    ResourceMappingRule,
    ResourcePlanningMode,
    ResourcePlanningStatus,
    ResourceSnapshot,
    ScheduleBackend,
    SimulationStateRepository,
    SiteManagerActionDefinition,
    SiteManagerActionType,
)
from pathway_agent.resource_management.domain.compiler import OperationalPathwayCompiler
from pathway_agent.resource_management.domain.handoff_validation import (
    HandoffValidationError,
    HandoffValidator,
)
from pathway_agent.resource_management.domain.models import (
    ProposalOption,
    ResourcePlanningResult,
    ResourceProposal,
    ResultTurnaroundEstimate,
)
from pathway_agent.resource_management.domain.scheduler import GlobalScheduleSolver
from tests.resource_graph_runner import ResourceGraphRunner

ANCHOR = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)


def _activity(
    activity_id: str,
    activity_type: str,
    *,
    activation_status: str = "active",
    condition_id: str = "",
    earliest_offset: int = 0,
    latest_offset: int | None = 120,
) -> dict:
    return {
        "activity_id": activity_id,
        "source_activity_id": f"source:{activity_id}",
        "care_need_id": f"need:{activity_id}",
        "route_ids": ["route:main"],
        "phase_id": "phase:acute",
        "activity_name": activity_id.replace(":", " ").title(),
        "activity_type": activity_type,
        "treatment_option_id": "option:main",
        "responsible_agent_id": "clinical_agent",
        "responsible_service": "MSC100",
        "semantic_scope_key": activity_id,
        "clinical_priority": "urgent",
        "priority_provenance": ["service:MSC100"],
        "decision_status": "confirmed",
        "activation_status": activation_status,
        "condition_id": condition_id,
        "timing_text": "structured test timing",
        "clinical_window": {
            "status": "RELATIVE_DEADLINE",
            "source_text": "within two hours",
            "earliest_start_offset_minutes": earliest_offset,
            "latest_finish_offset_minutes": latest_offset,
        },
        "activity_duration": {
            "status": "estimated",
            "minutes_per_occurrence": 30,
            "occurrence_count": 1,
            "estimation_rationale": (
                "Clinical test estimate under ideal resource availability."
            ),
        },
        "clinical_setting_or_location_need": "hospital",
        "resource_requirements": [],
        "monitoring_requirements": [],
        "prerequisite_text": [],
    }


def _handoff(*activities: dict, condition: bool = False) -> dict:
    materialised = [deepcopy(activity) for activity in activities]
    if condition:
        for activity in materialised:
            if activity.get("activation_status") == "conditional":
                activity["route_ids"] = ["route:conditional"]
    route_ids = sorted(
        {route_id for activity in materialised for route_id in activity["route_ids"]}
    )
    conditions = (
        [
            {
                "condition_id": "condition:nonoperative",
                "source_route_ids": ["route:conditional"],
                "source_need_ids": [
                    activity["care_need_id"]
                    for activity in materialised
                    if activity.get("activation_status") == "conditional"
                ],
                "display_text": "Only if non-operative care is activated",
                "state": "inactive",
                "activation_source": "simulation_event",
            }
        ]
        if condition
        else []
    )
    routes = []
    for route_id in route_ids:
        route_activities = [
            activity for activity in materialised if route_id in activity["route_ids"]
        ]
        route_condition = (
            "condition:nonoperative" if route_id == "route:conditional" else ""
        )
        routes.append(
            {
                "route_id": route_id,
                "route_name": route_id,
                "route_type": "contingency" if route_condition else "primary",
                "route_status": ("conditional" if route_condition else "active"),
                "condition_id": route_condition,
                "disposition": "execute",
                "treatment_option_id": "option:main",
                "phase_ids": sorted(
                    {activity["phase_id"] for activity in route_activities}
                ),
                "care_need_ids": sorted(
                    {activity["care_need_id"] for activity in route_activities}
                ),
                "activity_ids": [
                    activity["activity_id"] for activity in route_activities
                ],
            }
        )
    handoff = {
        "handoff_id": "pending",
        "pseudonymous_case_id": "case:pseudo",
        "source_plan_hash": "0" * 64,
        "planning_anchor": ANCHOR.isoformat(),
        "timezone": "Europe/London",
        "freeze_mode": "simulation_auto_frozen",
        "simulation_only": True,
        "route_graph": routes,
        "activities": materialised,
        "temporal_edges": [],
        "conditions": conditions,
        "placement_envelopes": [],
        "unresolved_fields": [],
        "semantic_validation_digest": "b" * 64,
        "provenance": {"test": True},
        "schema_version": "7.0.0",
    }
    handoff["source_plan_hash"] = compute_clinical_plan_hash_v7(handoff)
    handoff["handoff_id"] = f"handoff-{handoff['source_plan_hash'][:20]}"
    return handoff


def _baseline_graph(
    *,
    repository: SimulationStateRepository | None = None,
) -> ResourceGraphRunner:
    return ResourceGraphRunner(
        mode=ResourcePlanningMode.DETERMINISTIC_BASELINE,
        use_llm=False,
        repository=repository,
    )


def _resource(
    resource_id: str,
    kind: ResourceKind,
    *,
    capacity: int = 1,
    capabilities: frozenset[str] = frozenset(),
) -> ResourceDefinition:
    return ResourceDefinition(
        resource_id=resource_id,
        resource_kind=kind,
        display_name=resource_id,
        site_id="DGH",
        total_capacity=capacity,
        capabilities=capabilities,
        care_level="inpatient_ward" if kind == ResourceKind.WARD_BED else None,
    )


def _snapshot(
    *resources: ResourceDefinition,
    capacity_calendar: tuple[CapacitySlot, ...] = (),
    action_catalog: tuple[SiteManagerActionDefinition, ...] = (),
    slots: int = 12,
) -> ResourceSnapshot:
    return ResourceSnapshot(
        hospital_model_id="DGH_AUTONOMOUS_SIM_V1",
        site_id="DGH",
        scenario_id="tiny_golden",
        snapshot_id="snapshot:test",
        as_of=ANCHOR,
        horizon_start_utc=ANCHOR,
        horizon_end_utc=ANCHOR + timedelta(minutes=15 * slots),
        slot_minutes=15,
        horizon_slots=slots,
        quality_status="validated",
        content_hash="snapshot-content",
        resources=resources,
        capacity_calendar=capacity_calendar,
        action_catalog=action_catalog,
    )


def _rule(activity_type: str, *kinds: ResourceKind) -> ResourceMappingRule:
    return ResourceMappingRule(
        mapping_id=f"mapping:{activity_type}",
        activity_types=frozenset({activity_type}),
        requirements=tuple(
            RequirementTemplate(
                resource_kind=kind,
                duration_minutes=30,
                required_capabilities=(
                    frozenset({"surgical"})
                    if kind == ResourceKind.WARD_BED
                    else frozenset()
                ),
            )
            for kind in kinds
        ),
        provenance="curated_test_mapping",
        version="1",
    )


class _PlanningMCPStub:
    def __init__(
        self,
        handoff: dict,
        snapshot: ResourceSnapshot,
        *,
        evidence_by_activity: dict[str, list[dict]] | None = None,
    ) -> None:
        self.handoff = handoff
        self.snapshot = snapshot
        self.source_plan_hash = handoff["source_plan_hash"]
        self.scenario_id = snapshot.scenario_id
        self.canonical_scenario_id = snapshot.scenario_id
        self.snapshot_id = snapshot.snapshot_id
        self.evidence_by_activity = evidence_by_activity or {}
        self.calls: tuple = ()
        self.invocations: list[tuple[str, dict]] = []
        self.forked_context: _PlanningMCPStub | None = None

    def invoke(self, tool_name: str, arguments: dict) -> dict:
        self.invocations.append((tool_name, arguments))
        metadata = {
            "scenario_id": self.scenario_id,
            "snapshot_id": self.snapshot_id,
        }
        if tool_name == "get_clinical_activity_context":
            by_id = {
                activity["activity_id"]: activity
                for activity in self.handoff["activities"]
            }
            return {
                "metadata": metadata,
                "activities": [
                    {
                        "activity_id": activity_id,
                        "activity_type": by_id[activity_id]["activity_type"],
                        "responsible_agent_id": by_id[activity_id][
                            "responsible_agent_id"
                        ],
                        "responsible_service": by_id[activity_id][
                            "responsible_service"
                        ],
                        "activity_duration": deepcopy(
                            by_id[activity_id]["activity_duration"]
                        ),
                    }
                    for activity_id in arguments["activity_ids"]
                ],
            }
        if tool_name == "get_activity_duration_evidence":
            return {
                "metadata": metadata,
                "activities": [
                    {
                        "activity_id": activity_id,
                        "duration_evidence": deepcopy(
                            self.evidence_by_activity.get(activity_id, [])
                        ),
                    }
                    for activity_id in arguments["activity_ids"]
                ],
            }
        if tool_name == "list_candidate_resources":
            return {
                "metadata": metadata,
                "candidates": [
                    {
                        "resource": {
                            "resource_id": resource.resource_id,
                        }
                    }
                    for resource in self.snapshot.resources
                ],
            }
        if tool_name in {
            "get_capacity_calendar",
            "get_existing_allocations",
        }:
            return {"metadata": metadata, "rows": []}
        if tool_name == "get_wait_distribution":
            return {"metadata": metadata, "statistics": []}
        raise AssertionError(f"unexpected planning MCP tool {tool_name}")

    def fork_for_snapshot(self, *, snapshot: ResourceSnapshot) -> _PlanningMCPStub:
        derived = _PlanningMCPStub(
            self.handoff,
            snapshot,
            evidence_by_activity=self.evidence_by_activity,
        )
        self.forked_context = derived
        return derived


def test_inactive_condition_uses_no_resource_and_bundle_is_atomic() -> None:
    handoff = _handoff(
        _activity("activity:surgery", "surgery"),
        _activity(
            "activity:conditional",
            "clinical_monitoring",
            activation_status="conditional",
            condition_id="condition:nonoperative",
        ),
        condition=True,
    )
    snapshot = _snapshot(
        _resource("theatre:1", ResourceKind.THEATRE),
        _resource("team:1", ResourceKind.WORKFORCE),
        _resource("pacu:1", ResourceKind.PACU_BAY),
        _resource(
            "ward:1",
            ResourceKind.WARD_BED,
            capabilities=frozenset({"surgical"}),
        ),
        _resource("monitor:1", ResourceKind.MONITORING),
    )
    result = _baseline_graph().run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(
            _rule(
                "surgery",
                ResourceKind.THEATRE,
                ResourceKind.WORKFORCE,
                ResourceKind.PACU_BAY,
                ResourceKind.WARD_BED,
            ),
            _rule("clinical_monitoring", ResourceKind.MONITORING),
        ),
        idempotency_key="conditional-and-bundle",
    )

    assert result.status == ResourcePlanningStatus.COMPLETED_WITH_CONDITIONALS
    assert result.solver_backend == (
        ScheduleBackend.CP_SAT
        if importlib.util.find_spec("ortools") is not None
        else ScheduleBackend.DETERMINISTIC_FALLBACK
    )
    surgery, conditional = result.entries
    assert surgery.disposition == ActivityDisposition.CONFIRMED
    assert len(surgery.allocations) == 4
    assert surgery.start_slot == 0
    assert surgery.end_slot == 2
    assert conditional.disposition == ActivityDisposition.INACTIVE_CONDITIONAL
    assert conditional.allocations == ()
    assert result.patient_journey[1].resource_ids == ()


def test_relative_window_offsets_and_patient_unary_are_enforced() -> None:
    handoff = _handoff(
        _activity("activity:ct", "diagnostic_imaging"),
        _activity("activity:mri", "diagnostic_imaging"),
    )
    snapshot = _snapshot(_resource("scanner:1", ResourceKind.IMAGING, capacity=2))
    result = _baseline_graph().run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(_rule("diagnostic_imaging", ResourceKind.IMAGING),),
        idempotency_key="unary",
    )

    assert result.status == ResourcePlanningStatus.COMPLETED
    first, second = result.entries
    assert first.end_slot <= second.start_slot
    assert first.planned_end <= ANCHOR + timedelta(minutes=120)


def test_patient_overlap_is_authorised_only_for_the_explicit_activity_pair() -> None:
    ct = _activity("activity:ct", "diagnostic_imaging")
    mri = _activity("activity:mri", "diagnostic_imaging")
    xray = _activity("activity:xray", "diagnostic_imaging")
    ct["parallel_activity_ids"] = [mri["activity_id"]]
    mri["parallel_activity_ids"] = [ct["activity_id"]]
    handoff = _handoff(ct, mri, xray)
    snapshot = _snapshot(_resource("scanner:1", ResourceKind.IMAGING, capacity=3))

    result = _baseline_graph().run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(_rule("diagnostic_imaging", ResourceKind.IMAGING),),
        idempotency_key="pairwise-parallelism",
    )

    entries = {entry.activity_id: entry for entry in result.entries}
    assert entries[ct["activity_id"]].start_slot == entries[mri["activity_id"]].start_slot
    assert entries[xray["activity_id"]].start_slot >= max(
        entries[ct["activity_id"]].end_slot,
        entries[mri["activity_id"]].end_slot,
    )


def test_unmapped_active_activity_fails_closed() -> None:
    result = _baseline_graph().run(
        _handoff(_activity("activity:unknown", "other")),
        snapshot=_snapshot(_resource("other:1", ResourceKind.OTHER)),
        mapping_rules=(),
        idempotency_key="unmapped",
    )

    assert result.status == ResourcePlanningStatus.MAPPING_INCOMPLETE
    assert result.entries[0].disposition == ActivityDisposition.UNMAPPED
    assert result.entries[0].allocations == ()


def test_configuration_blocked_status_precedes_hidden_unmapped_status() -> None:
    activity = _activity("activity:repeated-unknown", "other")
    activity["activity_duration"]["occurrence_count"] = None
    result = _baseline_graph().run(
        _handoff(activity),
        snapshot=_snapshot(_resource("other:1", ResourceKind.OTHER)),
        mapping_rules=(),
        idempotency_key="configuration-blocked-before-unmapped",
    )

    assert result.status == ResourcePlanningStatus.RESOURCE_CONFIGURATION_INCOMPLETE
    assert result.entries[0].disposition == ActivityDisposition.CONFIGURATION_BLOCKED
    assert "occurrence_count is unknown" in result.entries[0].reason


def test_unmapped_inactive_condition_is_not_treated_as_scheduled() -> None:
    result = _baseline_graph().run(
        _handoff(
            _activity(
                "activity:conditional-unmapped",
                "clinical_monitoring",
                activation_status="conditional",
                condition_id="condition:nonoperative",
            ),
            condition=True,
        ),
        snapshot=_snapshot(_resource("monitor:1", ResourceKind.MONITORING)),
        mapping_rules=(),
        idempotency_key="inactive-conditional-unmapped",
    )

    assert result.status == ResourcePlanningStatus.COMPLETED_WITH_CONDITIONALS
    assert result.entries[0].disposition == ActivityDisposition.INACTIVE_CONDITIONAL
    assert result.entries[0].allocations == ()
    assert result.warnings == ()


def test_prompt_mode_without_llm_fails_explicitly() -> None:
    result = ResourceGraphRunner().run(
        _handoff(_activity("activity:ct", "diagnostic_imaging")),
        snapshot=_snapshot(_resource("scanner:1", ResourceKind.IMAGING)),
        mapping_rules=(_rule("diagnostic_imaging", ResourceKind.IMAGING),),
        idempotency_key="missing-resource-llm",
    )

    assert result.status == ResourcePlanningStatus.AGENT_FAILURE
    assert result.entries == ()
    assert "requires use_llm=True" in result.warnings[0]
    assert result.agent_traces[0].status == "failed"


def test_site_manager_opens_only_catalogued_flex_capacity() -> None:
    ward = _resource(
        "ward:flex",
        ResourceKind.WARD_BED,
        capabilities=frozenset({"surgical"}),
    )
    rows = tuple(
        CapacitySlot(
            resource_id=ward.resource_id,
            slot_index=slot,
            open_capacity=0,
            staffed_capacity=0,
        )
        for slot in range(12)
    )
    action = SiteManagerActionDefinition(
        action_id="open-flex",
        action_type=SiteManagerActionType.OPEN_FLEX_CAPACITY,
        target_resource_ids=(ward.resource_id,),
        maximum_quantity=1,
        maximum_uses=1,
        start_slot=0,
        end_slot=12,
        priority=1,
    )
    handoff = _handoff(_activity("activity:placement", "nursing_care"))
    result = _baseline_graph().run(
        handoff,
        snapshot=_snapshot(ward, capacity_calendar=rows, action_catalog=(action,)),
        mapping_rules=(_rule("nursing_care", ResourceKind.WARD_BED),),
        idempotency_key="flex",
    )

    assert result.status == ResourcePlanningStatus.COMPLETED
    assert len(result.site_manager_actions) == 1
    assert result.site_manager_actions[0].definition_id == "open-flex"
    assert (
        result.site_manager_actions[0].clinical_plan_hash_before
        == handoff["source_plan_hash"]
    )
    assert (
        len(result.site_manager_actions) <= AuthorizedCapacityActionExecutor.max_rounds
    )


def test_sqlite_commit_is_idempotent_and_rejects_different_key_overbooking(
    tmp_path,
) -> None:
    repository = SimulationStateRepository(tmp_path / "resource-v2.sqlite")
    handoff = _handoff(_activity("activity:ct", "diagnostic_imaging"))
    snapshot = _snapshot(_resource("scanner:1", ResourceKind.IMAGING))
    rule = _rule("diagnostic_imaging", ResourceKind.IMAGING)

    first = _baseline_graph(repository=repository).run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(rule,),
        idempotency_key="same-request",
    )
    replay = _baseline_graph(repository=repository).run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(rule,),
        idempotency_key="same-request",
    )
    competing = _baseline_graph(repository=repository).run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(rule,),
        idempotency_key="different-request",
    )

    assert first == replay
    assert repository.allocation_count(first.run_id) == 1
    assert competing.status == ResourcePlanningStatus.TRANSACTION_CONFLICT
    assert any("overbook" in warning for warning in competing.warnings)


def test_resource_event_replans_phase_two_without_changing_clinical_hash() -> None:
    handoff = _handoff(_activity("activity:ct", "diagnostic_imaging"))
    snapshot = _snapshot(
        _resource("scanner:1", ResourceKind.IMAGING),
        _resource("scanner:2", ResourceKind.IMAGING),
    )
    rule = _rule("diagnostic_imaging", ResourceKind.IMAGING)
    pipeline = _baseline_graph()
    initial = pipeline.run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(rule,),
        idempotency_key="before-event",
    )
    event = ResourceEvent(
        event_id="event:scanner-outage",
        event_type=ResourceEventType.RESOURCE_OUTAGE,
        resource_id="scanner:1",
        effective_slot=0,
        end_slot=2,
        capacity_delta=-1,
    )
    replanned = pipeline.replan_after_event(
        handoff,
        snapshot=snapshot,
        event=event,
        mapping_rules=(rule,),
        idempotency_key="after-event",
        previous_result=initial,
    )

    assert replanned.status == ResourcePlanningStatus.COMPLETED
    assert replanned.clinical_plan_hash == initial.clinical_plan_hash
    assert replanned.snapshot_id != initial.snapshot_id
    assert replanned.entries[0].allocations[0].resource_id == "scanner:2"


def test_condition_activation_is_phase_two_only_and_fail_closed() -> None:
    handoff = _handoff(
        _activity(
            "activity:conditional",
            "clinical_monitoring",
            activation_status="conditional",
            condition_id="condition:nonoperative",
        ),
        condition=True,
    )
    snapshot = _snapshot(_resource("monitor:1", ResourceKind.MONITORING))
    rule = _rule("clinical_monitoring", ResourceKind.MONITORING)
    pipeline = _baseline_graph()
    initial = pipeline.run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(rule,),
        idempotency_key="condition-inactive",
    )
    event = ConditionActivationEvent(
        event_id="event:activate-nonoperative",
        condition_id="condition:nonoperative",
        activated_at=ANCHOR + timedelta(minutes=30),
    )
    activated = pipeline.replan_after_condition_activation(
        handoff,
        snapshot=snapshot,
        event=event,
        mapping_rules=(rule,),
        idempotency_key="condition-activated",
        previous_result=initial,
    )

    assert initial.entries[0].disposition == ActivityDisposition.INACTIVE_CONDITIONAL
    assert activated.status == ResourcePlanningStatus.COMPLETED
    assert activated.clinical_plan_hash == initial.clinical_plan_hash
    assert activated.entries[0].disposition == ActivityDisposition.CONFIRMED
    assert activated.entries[0].start_slot >= 2

    unknown = pipeline.replan_after_condition_activation(
        handoff,
        snapshot=snapshot,
        event={
            **event.model_dump(mode="python"),
            "condition_id": "condition:unknown",
        },
        mapping_rules=(rule,),
        idempotency_key="condition-unknown",
        previous_result=initial,
    )
    expired_handoff = {
        **handoff,
        "conditions": [{**handoff["conditions"][0], "state": "expired"}],
    }
    expired = pipeline.replan_after_condition_activation(
        expired_handoff,
        snapshot=snapshot,
        event=event,
        mapping_rules=(rule,),
        idempotency_key="condition-expired",
        previous_result=initial,
    )
    wrong_source = pipeline.replan_after_condition_activation(
        handoff,
        snapshot=snapshot,
        event={
            **event.model_dump(mode="python"),
            "activation_source": "free_text_llm",
        },
        mapping_rules=(rule,),
        idempotency_key="condition-wrong-source",
        previous_result=initial,
    )
    assert unknown.status == ResourcePlanningStatus.INVALID_HANDOFF
    assert expired.status == ResourcePlanningStatus.INVALID_HANDOFF
    assert wrong_source.status == ResourcePlanningStatus.INVALID_HANDOFF


def test_inactive_conditional_placement_envelope_does_not_constrain_active_route() -> (
    None
):
    active = _activity("activity:active-ward", "nursing_care")
    conditional = _activity(
        "activity:conditional-ward",
        "nursing_care",
        activation_status="conditional",
        condition_id="condition:nonoperative",
    )
    conditional["route_ids"] = ["route:conditional"]
    handoff = _handoff(active, conditional, condition=True)
    handoff["conditions"][0]["source_route_ids"] = ["route:conditional"]
    common_envelope = {
        "lead_service": "MSC:100",
        "secondary_services": [],
        "episode_priority": "urgent",
        "minimum_care_level": "inpatient_ward",
        "preferred_capabilities": [],
        "forbidden_capabilities": [],
        "isolation_required": False,
        "isolation_requirements": [],
        "monitoring_requirements": [],
        "specialist_response_requirements": [],
        "move_allowed": True,
        "step_down_trigger": "",
        "minimum_dwell_minutes": 0,
        "maximum_transfers": 2,
    }
    handoff["placement_envelopes"] = [
        {
            **common_envelope,
            "placement_episode_id": "placement:active",
            "source_route_ids": ["route:main"],
            "hard_capabilities": ["general_surgery"],
        },
        {
            **common_envelope,
            "placement_episode_id": "placement:conditional",
            "source_route_ids": ["route:conditional"],
            "hard_capabilities": ["negative_pressure"],
        },
    ]
    handoff["source_plan_hash"] = compute_clinical_plan_hash_v7(handoff)
    handoff["handoff_id"] = f"handoff-{handoff['source_plan_hash'][:20]}"
    snapshot = _snapshot(
        _resource(
            "ward:surgical",
            ResourceKind.WARD_BED,
            capabilities=frozenset({"surgical", "general_surgery"}),
        )
    )
    result = _baseline_graph().run(
        handoff,
        snapshot=snapshot,
        mapping_rules=(_rule("nursing_care", ResourceKind.WARD_BED),),
        idempotency_key="conditional-placement",
    )

    assert result.status == ResourcePlanningStatus.COMPLETED_WITH_CONDITIONALS
    assert result.entries[0].disposition == ActivityDisposition.CONFIRMED
    assert result.entries[1].disposition == ActivityDisposition.INACTIVE_CONDITIONAL


def test_real_baseline_surgery_uses_staggered_atomic_resource_intervals() -> None:
    from pathway_agent.resource_management.infrastructure.data.loader import (
        ResourceScenarioLoader,
    )

    loader = ResourceScenarioLoader()
    snapshot = loader.canonical_snapshot("baseline_dgh_7d")
    rules = loader.canonical_mapping_rules("baseline_dgh_7d")
    surgery = _activity("activity:surgery", "surgery", latest_offset=720)
    surgery["activity_name"] = "Emergency appendicectomy"
    surgery["responsible_agent_id"] = "general_surgeon_agent"
    surgery["responsible_service_codes"] = [
        "MSC:100",
        "SERVICE_ID:general_surgeon_agent",
    ]
    handoff = _handoff(surgery)
    handoff["planning_anchor"] = "2026-07-28T08:00:00+00:00"

    result = _baseline_graph().run(
        handoff,
        snapshot=snapshot,
        mapping_rules=rules,
        idempotency_key="real-baseline-surgery",
    )

    assert result.status == ResourcePlanningStatus.COMPLETED
    entry = result.entries[0]
    resources = {
        resource.resource_id: resource.resource_kind for resource in snapshot.resources
    }
    by_kind: dict[ResourceKind, list] = {}
    for allocation in entry.allocations:
        by_kind.setdefault(resources[allocation.resource_id], []).append(allocation)
    assert len(entry.allocations) == 5
    assert len(by_kind[ResourceKind.THEATRE]) == 1
    assert len(by_kind[ResourceKind.WORKFORCE]) == 2
    assert len(by_kind[ResourceKind.PACU_BAY]) == 1
    assert len(by_kind[ResourceKind.WARD_BED]) == 1
    theatre = by_kind[ResourceKind.THEATRE][0]
    pacu = by_kind[ResourceKind.PACU_BAY][0]
    ward = by_kind[ResourceKind.WARD_BED][0]
    assert entry.start_slot == theatre.start_slot
    assert entry.end_slot < theatre.end_slot
    assert entry.service_duration_minutes == 30
    assert (theatre.end_slot - theatre.start_slot) * snapshot.slot_minutes == 120
    assert all(
        (allocation.start_slot, allocation.end_slot)
        == (theatre.start_slot, theatre.end_slot)
        for allocation in by_kind[ResourceKind.WORKFORCE]
    )
    assert pacu.start_slot == theatre.end_slot
    assert ward.start_slot == pacu.end_slot
    assert ward.end_slot > entry.end_slot


def test_models_forbid_unknown_fields() -> None:
    with pytest.raises(ValueError):
        _resource("scanner:1", ResourceKind.IMAGING).model_copy(
            update={"invented_capacity": 100}
        ).model_validate(
            {
                **_resource("scanner:1", ResourceKind.IMAGING).model_dump(),
                "invented_capacity": 100,
            }
        )


@pytest.mark.parametrize(
    "duration",
    [
        {
            "status": "estimated",
            "minutes_per_occurrence": "30",
            "occurrence_count": 1,
            "estimation_rationale": "Invalid coerced minutes.",
        },
        {
            "status": "estimated",
            "minutes_per_occurrence": True,
            "occurrence_count": 1,
            "estimation_rationale": "Invalid boolean minutes.",
        },
        {
            "status": "estimated",
            "minutes_per_occurrence": None,
            "occurrence_count": 1,
            "estimation_rationale": "Missing estimated minutes.",
        },
        {
            "status": "unknown",
            "minutes_per_occurrence": 30,
            "occurrence_count": 1,
            "estimation_rationale": "Unknown cannot carry minutes.",
        },
        {
            "status": "not_applicable",
            "minutes_per_occurrence": None,
            "occurrence_count": 1,
            "estimation_rationale": "Not applicable cannot recur.",
        },
        {
            "status": "unknown",
            "minutes_per_occurrence": None,
            "occurrence_count": None,
            "estimation_rationale": "",
        },
        {
            "status": "unknown",
            "minutes_per_occurrence": None,
            "occurrence_count": None,
        },
        {
            "status": "unknown",
            "minutes_per_occurrence": None,
            "occurrence_count": None,
            "estimation_rationale": "No defensible estimate.",
            "invented_field": "forbidden",
        },
    ],
)
def test_v7_handoff_firewall_rejects_invalid_activity_duration(
    duration: dict,
) -> None:
    handoff = _handoff(_activity("activity:duration", "diagnostic_imaging"))
    handoff["activities"][0]["activity_duration"] = duration

    with pytest.raises(HandoffValidationError, match=r"activity_duration|duration"):
        HandoffValidator().validate(handoff)


def test_recurrence_pattern_never_silently_schedules_one_occurrence() -> None:
    activity = _activity("activity:repeat", "diagnostic_imaging")
    activity["activity_duration"]["occurrence_count"] = 3
    activity["recurrence_pattern"] = {
        "frequency": "every_8_hours",
        "count": 3,
    }
    handoff = _handoff(activity)
    handoff["source_plan_hash"] = compute_clinical_plan_hash_v7(handoff)
    handoff["handoff_id"] = f"handoff-{handoff['source_plan_hash'][:20]}"
    pathway = OperationalPathwayCompiler(
        (_rule("diagnostic_imaging", ResourceKind.IMAGING),)
    ).compile(handoff)

    compiled = pathway.activities[0]
    assert compiled.duration_minutes == 30
    assert "occurrence_count=3" in (compiled.configuration_blocked_reason or "")

    attempt = GlobalScheduleSolver(prefer_cp_sat=False).schedule(
        pathway,
        _snapshot(_resource("scanner:1", ResourceKind.IMAGING)),
        (),
    )
    entry = attempt.entries[0]
    assert entry.disposition == ActivityDisposition.CONFIGURATION_BLOCKED
    assert entry.planned_start is None
    assert entry.planned_end is None


def test_grounded_result_turnaround_is_projected_but_not_scheduled() -> None:
    activity = _activity("activity:ct", "diagnostic_imaging")
    handoff = _handoff(activity)
    rule = _rule("diagnostic_imaging", ResourceKind.IMAGING)
    estimate = ResultTurnaroundEstimate(
        activity_id="activity:ct",
        minutes=90,
        evidence_id="duration:ct:report:p50",
        provenance="DGH duration statistics v2",
        rationale="Grounded report turnaround p50.",
    )
    pathway = OperationalPathwayCompiler((rule,)).compile(
        handoff,
        result_turnaround_by_activity={"activity:ct": estimate},
    )
    snapshot = _snapshot(_resource("scanner:1", ResourceKind.IMAGING))
    requirement = pathway.activities[0].requirements[0]
    proposals = (
        ResourceProposal(
            proposal_id="proposal:ct",
            activity_id="activity:ct",
            agent_id="imaging_agent",
            options=(
                ProposalOption(
                    requirement_id=requirement.requirement_id,
                    resource_id="scanner:1",
                    earliest_available_slot=0,
                    capacity_proof="grounded candidate",
                    valid_until_snapshot_id=snapshot.snapshot_id,
                ),
            ),
        ),
    )

    attempt = GlobalScheduleSolver(prefer_cp_sat=False).schedule(
        pathway,
        snapshot,
        proposals,
    )
    entry = attempt.entries[0]
    assert entry.disposition == ActivityDisposition.CONFIRMED
    assert entry.service_duration_minutes == 30
    assert entry.result_turnaround_minutes == 90
    assert entry.result_turnaround_evidence_id == estimate.evidence_id
    assert entry.result_turnaround_measure == "result_turnaround_p50"
    assert entry.planned_start is not None
    assert entry.planned_end is not None
    assert int((entry.planned_end - entry.planned_start).total_seconds() // 60) == 30
    assert entry.end_slot - entry.start_slot == 2


def test_duration_coverage_is_exact_except_for_explicit_failure_states() -> None:
    result = _baseline_graph().run(
        _handoff(_activity("activity:coverage", "diagnostic_imaging")),
        snapshot=_snapshot(_resource("scanner:1", ResourceKind.IMAGING)),
        mapping_rules=(_rule("diagnostic_imaging", ResourceKind.IMAGING),),
        idempotency_key="duration-coverage",
    )
    payload = result.model_dump(mode="python")
    payload["duration_decisions"] = []
    with pytest.raises(ValueError, match="one duration decision"):
        ResourcePlanningResult.model_validate(payload)

    payload["status"] = ResourcePlanningStatus.AGENT_FAILURE
    payload["entries"] = []
    payload["patient_journey"] = []
    partial = ResourcePlanningResult.model_validate(payload)
    assert partial.duration_decisions == ()

    payload["duration_decisions"] = [
        item.model_dump(mode="python") for item in result.duration_decisions
    ]
    partial = ResourcePlanningResult.model_validate(payload)
    assert len(partial.duration_decisions) == 1
