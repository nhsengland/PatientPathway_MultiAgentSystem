"""Clinical integration, deterministic validation and frozen handoff nodes."""

from __future__ import annotations

from pathway_agent.clinical_plan.domain.clinical_handoff import (
    build_frozen_clinical_handoff,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    require_semantic_validation,
    validate_integrated_plan_semantics,
)
from pathway_agent.clinical_plan.graph.nodes.mdt_peer_review import (
    ordered_revised_contributions,
    review_route_inputs,
    review_task_key,
)
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState
from pathway_agent.clinical_plan.result import IntegratedTreatmentPlanResult


def semantic_firewall(state: ClinicalGraphState) -> dict:
    candidate_activities = [
        activity
        for contribution in ordered_revised_contributions(state)
        for activity in contribution.recommended_activities
    ]
    validation = require_semantic_validation(
        validate_integrated_plan_semantics(
            state["pathway_frame"],
            state["final_plan"],
            candidate_activities=candidate_activities,
            integration_inputs=state["route_integration_inputs"],
        )
    )
    return {"semantic_validation": validation}


def build_frozen_handoff(state: ClinicalGraphState) -> dict:
    handoff = build_frozen_clinical_handoff(
        pathway_frame=state["pathway_frame"],
        service_result=state["service_result"],
        final_plan=state["final_plan"],
        planning_anchor=state.get("planning_anchor"),
        semantic_validation=state["semantic_validation"],
    )
    return {"frozen_handoff": handoff}


def build_clinical_result(state: ClinicalGraphState) -> dict:
    route_inputs = review_route_inputs(state)
    warnings = _dedupe(state["final_plan"].clinician_review_items)
    result = IntegratedTreatmentPlanResult(
        patient_state=state["patient_state"],
        pathway_frame=state["pathway_frame"],
        service_identification=state["service_result"],
        team=state["team"],
        specialist_contributions=ordered_revised_contributions(state),
        mdt_review_snapshot=state["mdt_review_snapshot"],
        mdt_peer_review_panels=[
            state["mdt_peer_review_panels"][route.route_id]
            for route in state["pathway_frame"].routes
        ],
        clinical_agent_route_revisions=[
            state["mdt_route_revisions"][
                review_task_key(route_input.route_id, agent_id)
            ]
            for route_input in route_inputs
            for agent_id in route_input.reviewer_agent_ids
        ],
        route_integrations=[
            state["route_integrations"][route.route_id]
            for route in state["pathway_frame"].routes
        ],
        final_plan=state["final_plan"],
        semantic_validation=state["semantic_validation"],
        frozen_resource_handoff=state["frozen_handoff"],
        warnings=warnings,
    )
    return {"result": result, "warnings": warnings, "error": None}


def _dedupe(values) -> list[str]:
    return list(
        dict.fromkeys(str(item).strip() for item in values if str(item).strip())
    )
