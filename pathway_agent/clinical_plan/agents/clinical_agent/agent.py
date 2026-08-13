"""Executable Registry-profiled ClinicalAgent."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
    TeamMember,
)
from pathway_agent.clinical_plan.agents.clinical_agent.generation.output_schema import (
    REQUIRED_OUTPUT as GENERATION_REQUIRED_OUTPUT,
)
from pathway_agent.clinical_plan.agents.clinical_agent.generation.output_schema import (
    build_output_schema as build_generation_output_schema,
)
from pathway_agent.clinical_plan.agents.clinical_agent.generation.parser import (
    parse_contribution as parse_generation_contribution,
)
from pathway_agent.clinical_plan.agents.clinical_agent.generation.prompt import (
    PROMPT_VERSION as GENERATION_PROMPT_VERSION,
)
from pathway_agent.clinical_plan.agents.clinical_agent.generation.prompt import (
    SYSTEM_PROMPT as GENERATION_SYSTEM_PROMPT,
)
from pathway_agent.clinical_plan.agents.clinical_agent.peer_review.output_schema import (
    REQUIRED_OUTPUT as PEER_REVIEW_REQUIRED_OUTPUT,
)
from pathway_agent.clinical_plan.agents.clinical_agent.peer_review.output_schema import (
    build_output_schema as build_peer_review_output_schema,
)
from pathway_agent.clinical_plan.agents.clinical_agent.peer_review.parser import (
    parse_peer_review_opinion,
)
from pathway_agent.clinical_plan.agents.clinical_agent.peer_review.prompt import (
    PROMPT_VERSION as PEER_REVIEW_PROMPT_VERSION,
)
from pathway_agent.clinical_plan.agents.clinical_agent.peer_review.prompt import (
    SYSTEM_PROMPT as PEER_REVIEW_SYSTEM_PROMPT,
)
from pathway_agent.clinical_plan.agents.clinical_agent.revision.output_schema import (
    REQUIRED_OUTPUT as REVISION_REQUIRED_OUTPUT,
)
from pathway_agent.clinical_plan.agents.clinical_agent.revision.output_schema import (
    build_output_schema as build_revision_output_schema,
)
from pathway_agent.clinical_plan.agents.clinical_agent.revision.parser import (
    parse_route_revision,
)
from pathway_agent.clinical_plan.agents.clinical_agent.revision.prompt import (
    PROMPT_VERSION as REVISION_PROMPT_VERSION,
)
from pathway_agent.clinical_plan.agents.clinical_agent.revision.prompt import (
    SYSTEM_PROMPT as REVISION_SYSTEM_PROMPT,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    MDTPeerReviewOpinion,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_schemas import (
    ClinicalAgentRouteRevision,
    MDTRouteAgentRevisionInput,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.schemas import (
    MDTRouteReviewInput,
)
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
    GENERATION_PROMPT_VERSION = GENERATION_PROMPT_VERSION
    GENERATION_REQUIRED_OUTPUT = GENERATION_REQUIRED_OUTPUT
    GENERATION_SYSTEM_PROMPT = GENERATION_SYSTEM_PROMPT
    PEER_REVIEW_PROMPT_VERSION = PEER_REVIEW_PROMPT_VERSION
    PEER_REVIEW_REQUIRED_OUTPUT = PEER_REVIEW_REQUIRED_OUTPUT
    PEER_REVIEW_SYSTEM_PROMPT = PEER_REVIEW_SYSTEM_PROMPT
    REVISION_PROMPT_VERSION = REVISION_PROMPT_VERSION
    REVISION_REQUIRED_OUTPUT = REVISION_REQUIRED_OUTPUT
    REVISION_SYSTEM_PROMPT = REVISION_SYSTEM_PROMPT

    def __init__(
        self,
        *,
        definition: RegistryAgentDefinition,
        llm_client: LLMClient,
    ) -> None:
        self.definition = definition
        self.llm_client = llm_client

    def _generate_activities_for_route(
        self,
        patient_state: PatientState,
        route: PathwayRoute,
        service: SelectedService,
        route_assignment: RouteServiceAssignment,
        route_services: list[SelectedService],
        registry: ClinicalRegistry,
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
            "stage": "clinical_activity_generation",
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
        output_schema = build_generation_output_schema(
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
                system_prompt=GENERATION_SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=output_schema,
                validation_retries=0,
            ),
            "clinical_activity_generation",
        )
        return parse_generation_contribution(
            data,
            agent_id=self.definition.code,
            agent_profile=agent_profile,
            service=service,
            route_assignment=route_assignment,
            route=route,
        )

    def generate_activities(
        self,
        patient_state: PatientState,
        member: TeamMember,
        team: ClinicalAgentTeam,
        service_result: ServiceIdentificationResult,
        pathway_frame: ClinicalPathwayFrame,
        registry: ClinicalRegistry,
    ) -> SpecialistContribution:
        """Generate and combine this agent's route-scoped clinical activities.

        Every model call remains isolated to one route and one service. The parsed
        route contributions are then combined into one contribution for this
        registry-defined ClinicalAgent.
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
            contribution = self._generate_activities_for_route(
                patient_state,
                route,
                service,
                route_assignment,
                service_result.services_for_route(route.route_id),
                registry,
            )
            activities.extend(contribution.activities)
        combined = SpecialistContribution(
            agent_id=self.definition.code,
            activities=activities,
        )
        combined.validate()
        return combined

    def peer_review(
        self,
        review_input: MDTRouteReviewInput,
    ) -> MDTPeerReviewOpinion:
        """Review every service and activity in exactly one pathway route."""

        if not isinstance(review_input, MDTRouteReviewInput):
            raise SchemaValidationError(
                "ClinicalAgent.peer_review requires one MDTRouteReviewInput"
            )
        review_input.validate()
        review_payload = review_input.to_dict()
        reviewer = _reviewer_context_for_definition(
            review_payload,
            self.definition,
        )
        reviewer_services = [
            service
            for service in review_payload["selected_services"]
            if service["agent_code"] == reviewer["agent_id"]
        ]
        if {service["code"] for service in reviewer_services} != set(
            reviewer["service_codes"]
        ):
            raise SchemaValidationError(
                f"ClinicalAgent {reviewer['agent_id']} review services differ from "
                "its route input record"
            )
        payload: JsonDict = {
            "stage": "mdt_peer_review",
            "reviewer_context": {
                **reviewer,
                "selected_services": reviewer_services,
            },
            "review_input": review_payload,
        }
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=PEER_REVIEW_SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=build_peer_review_output_schema(review_input),
                validation_retries=0,
            ),
            "mdt_peer_review",
        )
        return parse_peer_review_opinion(
            data,
            review_input=review_input,
            reviewer_agent_id=self.definition.code,
            prompt_version=self.PEER_REVIEW_PROMPT_VERSION,
        )

    def revise_after_peer_review(
        self,
        revision_input: MDTRouteAgentRevisionInput,
    ) -> ClinicalAgentRouteRevision:
        """Revise this agent's service once for exactly one reviewed route."""

        if not isinstance(revision_input, MDTRouteAgentRevisionInput):
            raise SchemaValidationError(
                "ClinicalAgent.revise_after_peer_review requires one "
                "MDTRouteAgentRevisionInput"
            )
        revision_input.validate()
        revision_payload = revision_input.to_dict()
        reviser_context = revision_payload["reviser_context"]
        if reviser_context["agent_id"] != self.definition.code:
            raise SchemaValidationError(
                f"ClinicalAgent {self.definition.code} is not revision target "
                f"{reviser_context['agent_id']}"
            )
        if (
            reviser_context["agent_profile"]
            != self.definition.agent_profile().to_dict()
        ):
            raise SchemaValidationError(
                f"ClinicalAgent {self.definition.code} profile differs from the "
                "revision input"
            )
        payload: JsonDict = {
            "stage": "mdt_peer_review_revision",
            **revision_payload,
        }
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=REVISION_SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=build_revision_output_schema(revision_input),
                validation_retries=0,
            ),
            "mdt_peer_review_revision",
        )
        return parse_route_revision(
            data,
            revision_input=revision_input,
            prompt_version=self.REVISION_PROMPT_VERSION,
        )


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


def _reviewer_context_for_definition(
    review_payload: JsonDict,
    definition: RegistryAgentDefinition,
) -> JsonDict:
    matches = [
        reviewer
        for reviewer in review_payload["clinical_agents"]
        if reviewer["agent_id"] == definition.code
    ]
    if len(matches) != 1:
        raise SchemaValidationError(
            f"ClinicalAgent {definition.code} is not one selected peer reviewer"
        )
    reviewer = matches[0]
    if reviewer["agent_profile"] != definition.agent_profile().to_dict():
        raise SchemaValidationError(
            f"ClinicalAgent {definition.code} profile differs from the route input"
        )
    return reviewer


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


__all__ = ["ClinicalAgent"]
