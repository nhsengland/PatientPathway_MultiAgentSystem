"""Strict parser for ClinicalAgent generation-mode responses."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentProfile,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import PathwayRoute
from pathway_agent.clinical_plan.domain.services.schemas import (
    RouteServiceAssignment,
    SelectedService,
)
from pathway_agent.clinical_plan.domain.treatment.activity_builder import (
    activity_from_agent_output,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def parse_contribution(
    data: JsonDict,
    *,
    agent_id: str,
    agent_profile: ClinicalAgentProfile,
    service: SelectedService,
    route_assignment: RouteServiceAssignment,
    route: PathwayRoute,
) -> SpecialistContribution:
    """Validate once and fail; no correction, repair or clinical normalisation."""

    expected_fields = {"activities"}
    if set(data) != expected_fields:
        missing = sorted(expected_fields - set(data))
        unexpected = sorted(set(data) - expected_fields)
        raise LLMResponseError(
            "ClinicalAgent response has invalid contribution fields: "
            f"missing={missing}, unexpected={unexpected}"
        )
    proposals = data["activities"]
    if not isinstance(proposals, list):
        raise LLMResponseError("ClinicalAgent activities must be an array")
    if not proposals:
        raise LLMResponseError(
            f"ClinicalAgent {agent_id} must return at least one activity"
        )
    if any(not isinstance(item, dict) for item in proposals):
        raise LLMResponseError("ClinicalAgent activities must contain JSON objects")

    activities = []
    for position, proposal in enumerate(proposals, start=1):
        route_id = _proposal_route_id(proposal, position)
        if route_id != route.route_id:
            raise LLMResponseError(
                f"ClinicalAgent {agent_id} activity {position} references route "
                f"{route_id}, but this call is scoped to {route.route_id}"
            )
        try:
            activity = activity_from_agent_output(
                proposal,
                activity_id=f"{route.route_id}:{agent_id}:activity:{position}",
                sequence=position,
                expected_agent_id=agent_id,
                service=service,
                route_assignment=route_assignment,
                route=route,
                allowed_activity_types=set(agent_profile.allowed_activity_types),
            )
        except LLMResponseError as exc:
            raise LLMResponseError(
                f"ClinicalAgent {agent_id}, route {route.route_id}, "
                f"service {service.code}, "
                f"activity {position}: {exc}"
            ) from exc
        activities.append(activity)

    contribution = SpecialistContribution(
        agent_id=agent_id,
        activities=activities,
    )
    contribution.validate()
    return contribution


def _proposal_route_id(proposal: JsonDict, position: int) -> str:
    mapping: Any = proposal.get("pathway_mapping")
    if not isinstance(mapping, dict):
        raise LLMResponseError(
            f"ClinicalAgent activity {position} pathway_mapping must be an object"
        )
    route_id = mapping.get("route_id")
    if not isinstance(route_id, str) or not route_id.strip():
        raise LLMResponseError(
            f"ClinicalAgent activity {position} requires pathway_mapping.route_id"
        )
    return route_id.strip()


__all__ = ["parse_contribution"]
