"""Executable Registry-profiled ClinicalAgent."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
    TeamMember,
)
from pathway_agent.clinical_plan.agents.clinical_agent.output_schema import (
    REQUIRED_OUTPUT,
    build_output_schema,
)
from pathway_agent.clinical_plan.agents.clinical_agent.parser import (
    parse_contribution,
)
from pathway_agent.clinical_plan.agents.clinical_agent.prompt import SYSTEM_PROMPT
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    ClinicalPathwayFrame,
    PathwayRoute,
)
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    RouteServiceAssignment,
    SelectedService,
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
    RegistryAgentDefinition,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    complete_json_for_agent,
    ensure_json_object,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SchemaValidationError


class ClinicalAgent:
    """One unified agent dynamically scoped by frozen Registry knowledge."""

    AGENT_ID = "clinical_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "route-scoped-clinical-activity-generation-v13.1.0"

    def __init__(
        self,
        *,
        definition: RegistryAgentDefinition,
        llm_client: LLMClient,
    ) -> None:
        self.definition = definition
        self.llm_client = llm_client

    def run(
        self,
        patient_state: PatientState,
        route: PathwayRoute,
        service: SelectedService,
        route_assignment: RouteServiceAssignment,
        route_services: list[SelectedService],
        registry: ClinicalRegistry,
        *,
        audit_context: JsonDict | None = None,
    ) -> SpecialistContribution:
        """Generate one service contribution for exactly one independent route."""

        if service.agent_code != self.definition.code:
            raise SchemaValidationError(
                "ClinicalAgent service identity does not match the Registry definition"
            )
        if registry.require_agent_for_code(service.code) != self.definition:
            raise SchemaValidationError(
                "ClinicalAgent definition is not the frozen Registry mapping"
            )
        if route_assignment not in service.route_assignments:
            raise SchemaValidationError(
                f"Service {service.code} does not contain the supplied route assignment"
            )
        if route_assignment.route_id != route.route_id:
            raise SchemaValidationError(
                f"ClinicalAgent route {route.route_id} does not match service assignment "
                f"{route_assignment.route_id}"
            )
        route_service_codes = [item.code for item in route_services]
        if service.code not in route_service_codes:
            raise SchemaValidationError(
                f"ClinicalAgent service {service.code} is absent from route {route.route_id}"
            )
        if len(route_service_codes) != len(set(route_service_codes)):
            raise SchemaValidationError(
                f"ClinicalAgent route {route.route_id} contains duplicate services"
            )
        route_contexts = [
            _service_assignment_context(
                item,
                _assignment_for_route(item, route.route_id),
            )
            for item in route_services
        ]
        agent_profile = self.definition.agent_profile()
        payload: JsonDict = {
            "stage": (
                "clinical_activity_audit_regeneration"
                if audit_context
                else "clinical_activity_generation"
            ),
            "patient_context": patient_state.to_dict(),
            "agent_profile": agent_profile.to_dict(),
            "assignments": [_service_assignment_context(service, route_assignment)],
            "coordination_context": {
                "route": route.to_dict(),
                "selected_services": route_contexts,
                "other_agent_profiles": [
                    {
                        "service_code": item.code,
                        **registry.require_agent_for_code(item.agent_code)
                        .agent_profile()
                        .to_dict(),
                    }
                    for item in route_services
                    if item.code != service.code
                ],
            },
        }
        if audit_context:
            payload["audit_context"] = dict(audit_context)
        output_schema = build_output_schema(
            route_step_need_ids={
                route.route_id: {
                    step.step_id: [need.need_id for need in step.care_needs]
                    for step in route.steps
                }
            },
            allowed_activity_types=list(agent_profile.allowed_activity_types),
        )
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=output_schema,
                validation_retries=0,
            ),
            "clinical_activity_generation",
        )
        return parse_contribution(
            data,
            agent_id=self.definition.code,
            agent_profile=agent_profile,
            service=service,
            route_assignment=route_assignment,
            route=route,
        )

    def run_assigned_routes(
        self,
        patient_state: PatientState,
        member: TeamMember,
        team: ClinicalAgentTeam,
        service_result: ServiceIdentificationResult,
        pathway_frame: ClinicalPathwayFrame,
        registry: ClinicalRegistry,
        *,
        audit_context: JsonDict | None = None,
    ) -> SpecialistContribution:
        """Compatibility bridge for downstream graph stages not yet route-keyed.

        Every model call is still isolated to one route and one service. The returned
        contributions are combined only after parsing so existing Audit/Integration
        state can continue to consume one contribution per registry agent.
        """

        if member.agent_id != self.definition.code:
            raise SchemaValidationError(
                "ClinicalAgent team identity does not match the Registry definition"
            )
        if member.agent_profile != self.definition.agent_profile():
            raise SchemaValidationError(
                "ClinicalAgent team profile is not the frozen Registry profile"
            )
        assigned_services = [
            service
            for service in service_result.selected_services
            if service.code in set(member.service_codes)
            and service.agent_code == member.agent_id
        ]
        if len(assigned_services) != 1:
            raise SchemaValidationError(
                f"ClinicalAgent {member.agent_id} requires exactly one registry service"
            )
        service = assigned_services[0]
        route_by_id = pathway_frame.route_by_id()
        activities = []
        for route_assignment in service.route_assignments:
            route = route_by_id[route_assignment.route_id]
            contribution = self.run(
                patient_state,
                route,
                service,
                route_assignment,
                service_result.services_for_route(route.route_id),
                registry,
                audit_context=_audit_context_for_route(
                    audit_context,
                    route.route_id,
                ),
            )
            activities.extend(contribution.activities)
        combined = SpecialistContribution(
            agent_id=self.definition.code,
            activities=activities,
        )
        combined.validate()
        return combined


def _service_assignment_context(
    service: SelectedService,
    assignment: RouteServiceAssignment,
) -> JsonDict:
    return {
        "service": {
            "code": service.code,
            "title": service.title,
        },
        "route_assignments": [_route_assignment_context(assignment)],
    }


def _assignment_for_route(
    service: SelectedService,
    route_id: str,
) -> RouteServiceAssignment:
    assignments = [
        item for item in service.route_assignments if item.route_id == route_id
    ]
    if len(assignments) != 1:
        raise SchemaValidationError(
            f"Service {service.code} requires exactly one assignment for route {route_id}"
        )
    return assignments[0]


def _audit_context_for_route(
    audit_context: JsonDict | None,
    route_id: str,
) -> JsonDict | None:
    if audit_context is None:
        return None
    scoped = dict(audit_context)
    previous = scoped.get("previous_activities")
    if isinstance(previous, list):
        scoped["previous_activities"] = [
            item
            for item in previous
            if isinstance(item, dict)
            and isinstance(item.get("pathway_mapping"), dict)
            and item["pathway_mapping"].get("route_id") == route_id
        ]
    scoped["route_id"] = route_id
    return scoped


def _route_assignment_context(assignment: RouteServiceAssignment) -> JsonDict:
    return {
        "route_id": assignment.route_id,
        "team_role": assignment.team_role,
        "priority": assignment.priority,
        "involvement_status": assignment.involvement_status.value,
        "activation_condition": assignment.activation_condition,
        "supports_need_ids": list(assignment.supports_need_ids),
        "responsibility": assignment.responsibility,
        "selection_reason": assignment.selection_reason,
        "care_steps": list(assignment.care_steps),
    }


__all__ = ["SYSTEM_PROMPT", "ClinicalAgent"]
