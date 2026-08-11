"""ClinicalAgent fan-out and deterministic contribution validation."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import SpecialistContribution
from pathway_agent.clinical_plan.agents.clinical_agent.agent import ClinicalAgent
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    require_semantic_validation,
    validate_specialist_contributions_semantics,
)
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState


def ordered_contributions(state: ClinicalGraphState) -> list[SpecialistContribution]:
    by_id = state["contributions"]
    return [by_id[member.agent_id] for member in state["team"].members]


def run_specialist(state: ClinicalGraphState, llm_client, registry) -> dict:
    member = state["specialist_member"]
    contribution = ClinicalAgent(
        definition=registry.require_agent_for_code(member.agent_id),
        llm_client=llm_client,
    ).run_assigned_routes(
        state["patient_state"],
        member,
        state["team"],
        state["service_result"],
        state["pathway_frame"],
        registry,
    )
    return {"contributions": {contribution.agent_id: contribution}}


def correct_specialist(state: ClinicalGraphState, llm_client, registry) -> dict:
    """Audit-triggered regeneration; this is not an internal parser retry."""

    agent_id = state["specialist_agent_id"]
    member = next(item for item in state["team"].members if item.agent_id == agent_id)
    contribution = ClinicalAgent(
        definition=registry.require_agent_for_code(agent_id),
        llm_client=llm_client,
    ).run_assigned_routes(
        state["patient_state"],
        member,
        state["team"],
        state["service_result"],
        state["pathway_frame"],
        registry,
        audit_context={
            "findings": list(state["specialist_findings"]),
            "previous_activities": [
                activity.to_dict()
                for activity in state["contributions"][agent_id].activities
            ],
        },
    )
    return {"contributions": {agent_id: contribution}}


def validate_contributions(state: ClinicalGraphState) -> dict:
    require_semantic_validation(
        validate_specialist_contributions_semantics(
            state["pathway_frame"],
            ordered_contributions(state),
            allowed_agent_ids={member.agent_id for member in state["team"].members},
            allowed_service_codes={
                service.code for service in state["service_result"].selected_services
            },
        )
    )
    return {}
