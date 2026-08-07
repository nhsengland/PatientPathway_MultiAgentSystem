from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from pathway_agent import generate_treatment_plan
from pathway_agent.clinical_plan.agents.pathway_architect.validators import (
    _infer_route_type,
    _synchronise_pathway_routes,
)
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    FrozenClinicalPlanHandoffV7,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    validate_pathway_frame_semantics,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import PathwayRouteType
from tests.structured_llm_stub import StructuredLLMStub

ROOT = Path(__file__).resolve().parents[1]


def _case() -> dict:
    return json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text())


def test_nonoperative_route_is_not_misclassified_as_operative() -> None:
    route_type = _infer_route_type(
        "Non-operative fracture management",
        primary_archetype="emergency_surgical",
    )

    assert route_type == PathwayRouteType.NON_OPERATIVE_TREATMENT


def test_route_synchronisation_removes_cross_branch_need_membership() -> None:
    result = generate_treatment_plan(
        _case(),
        llm_client=StructuredLLMStub(),
        planning_anchor="2026-07-28T08:00:00+00:00",
    )
    frame = deepcopy(result.pathway_frame)
    active_route = next(
        route for route in frame.pathway_routes if route.route_status.value == "active"
    )
    conditional_route = next(
        route
        for route in frame.pathway_routes
        if route.route_status.value == "conditional"
    )
    required_need_id = active_route.care_need_ids[0]
    conditional_need_id = conditional_route.care_need_ids[0]
    active_route.care_need_ids.append(conditional_need_id)
    conditional_route.care_need_ids.append(required_need_id)

    _synchronise_pathway_routes(frame)

    assert conditional_need_id not in active_route.care_need_ids
    assert required_need_id not in conditional_route.care_need_ids
    assert validate_pathway_frame_semantics(frame).valid


def test_hard_blocked_activity_is_removed_from_all_executable_views() -> None:
    result = generate_treatment_plan(
        _case(),
        llm_client=StructuredLLMStub(hard_block_first_activity=True),
        planning_anchor="2026-07-28T08:00:00+00:00",
    )
    blocked_ids = {
        activity_id
        for conflict in result.final_plan.conflict_summaries
        if conflict["hard_safety_block"]
        for activity_id in conflict["affected_activity_ids"]
    }

    assert blocked_ids
    assert not blocked_ids.intersection(
        activity.activity_id for activity in result.final_plan.integrated_activities
    )
    assert not blocked_ids.intersection(
        activity_id
        for path in result.final_plan.treatment_paths
        for activity_id in path.activity_ids
    )
    assert not blocked_ids.intersection(
        activity_id
        for section in (
            result.final_plan.primary_treatment_plan,
            result.final_plan.monitoring_and_escalation,
            result.final_plan.post_treatment_or_follow_up_plan,
        )
        for item in section
        for activity_id in item["source_activity_ids"]
    )
    assert not blocked_ids.intersection(
        activity.source_activity_id
        for activity in result.frozen_resource_handoff.activities
    )
    assert result.final_validation.checks["hard_blocked_activities_excluded"]
    assert result.semantic_validation.checks["hard_blocked_activities_excluded"]


def test_v7_handoff_is_pseudonymous_stable_and_structurally_conditional() -> None:
    first = generate_treatment_plan(
        _case(),
        llm_client=StructuredLLMStub(),
        planning_anchor=datetime(2026, 7, 28, 8, tzinfo=UTC),
    )
    second = generate_treatment_plan(
        _case(),
        llm_client=StructuredLLMStub(),
        planning_anchor=datetime(2026, 7, 29, 8, tzinfo=UTC),
    )
    handoff = first.frozen_resource_handoff

    assert handoff.schema_version == "7.0.0"
    assert handoff.freeze_mode == "simulation_auto_frozen"
    assert handoff.simulation_only is True
    assert handoff.source_plan_hash == second.frozen_resource_handoff.source_plan_hash
    assert handoff.handoff_id == second.frozen_resource_handoff.handoff_id
    assert handoff.planning_anchor != second.frozen_resource_handoff.planning_anchor
    assert first.patient_state.case_id not in json.dumps(handoff.to_dict())
    assert handoff.pseudonymous_case_id.startswith("case-")
    assert handoff.semantic_validation_digest == first.semantic_validation.digest

    condition_ids = {condition.condition_id for condition in handoff.conditions}
    conditional = [
        activity
        for activity in handoff.activities
        if activity.activation_status == "conditional"
    ]
    assert conditional
    assert all(activity.condition_id in condition_ids for activity in conditional)
    assert all(
        condition.state == "inactive"
        and condition.activation_source == "simulation_event"
        for condition in handoff.conditions
    )
    assert all(activity.responsible_service_codes for activity in handoff.activities)
    source_by_id = {
        activity.activity_id: activity
        for activity in first.final_plan.integrated_activities
    }
    for activity in handoff.activities:
        source = source_by_id[activity.source_activity_id]
        assert activity.activity_duration.to_dict() == (
            source.activity_duration.to_dict()
        )
        assert "expected_duration_minutes" not in (activity.clinical_window.to_dict())
    surgery = next(
        activity
        for activity in handoff.activities
        if activity.activity_type == "surgery"
    )
    assert "MSC:100" in surgery.responsible_service_codes
    assert "100" not in surgery.responsible_service_codes
    assert all(
        "appropriate clinical capability" not in envelope.hard_capabilities
        for envelope in handoff.placement_envelopes
    )
    assert FrozenClinicalPlanHandoffV7.from_dict(handoff.to_dict()) == handoff


def test_semantic_firewall_rejects_dependency_cycles() -> None:
    result = generate_treatment_plan(
        _case(),
        llm_client=StructuredLLMStub(),
        planning_anchor="2026-07-28T08:00:00+00:00",
    )
    frame = deepcopy(result.pathway_frame)
    first, second = frame.care_needs[:2]
    first.dependencies = [second.need_id]
    second.dependencies = [first.need_id]

    validation = validate_pathway_frame_semantics(frame)

    assert validation.valid is False
    assert validation.checks["dependency_graph_acyclic"] is False
    assert any("dependency cycle" in error.lower() for error in validation.errors)
