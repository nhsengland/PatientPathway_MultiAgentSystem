"""Build deterministic route-level integration inputs from final revisions."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import ClinicalAgentTeam
from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
    compute_route_integration_content_hash,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_schemas import (
    ClinicalAgentRouteRevision,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SchemaValidationError


def build_mdt_route_integration_inputs(
    patient_state: PatientState,
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
    team: ClinicalAgentTeam,
    revisions_by_key: dict[str, ClinicalAgentRouteRevision],
) -> tuple[MDTRouteIntegrationInput, ...]:
    patient_state.validate()
    pathway_frame.validate()
    service_result.validate()
    team.validate()
    if not revisions_by_key:
        raise SchemaValidationError("Route integration requires final MDT revisions")

    member_by_id = {member.agent_id: member for member in team.members}
    unknown_revision_agents = {
        revision.agent_id
        for revision in revisions_by_key.values()
        if revision.agent_id not in member_by_id
    }
    if unknown_revision_agents:
        raise SchemaValidationError(
            "Route integration revisions reference unknown ClinicalAgents: "
            f"{sorted(unknown_revision_agents)}"
        )
    inputs: list[MDTRouteIntegrationInput] = []
    for route in pathway_frame.routes:
        route_revisions = sorted(
            (
                (key, revision)
                for key, revision in revisions_by_key.items()
                if revision.route_id == route.route_id
            ),
            key=lambda item: (
                member_by_id[item[1].agent_id].rank,
                item[1].agent_id,
                item[0],
            ),
        )
        if not route_revisions:
            raise SchemaValidationError(
                f"Route {route.route_id} has no final MDT revisions"
            )
        for _, revision in route_revisions:
            revision.validate()

        snapshot_ids = {revision.source_snapshot_id for _, revision in route_revisions}
        snapshot_hashes = {
            revision.source_snapshot_content_hash for _, revision in route_revisions
        }
        if len(snapshot_ids) != 1 or len(snapshot_hashes) != 1:
            raise SchemaValidationError(
                f"Route {route.route_id} revisions do not share one source snapshot"
            )

        activities = tuple(
            activity
            for _, revision in route_revisions
            if revision.service_disposition.decision == "retain"
            for activity in revision.activities
        )
        if not activities:
            raise SchemaValidationError(
                f"Route {route.route_id} has no revised activities to integrate"
            )
        owner_ids = {activity.responsible_agent_id for activity in activities}
        route_agents = tuple(
            _route_agent_context(
                agent_id,
                member_by_id=member_by_id,
                service_result=service_result,
                route_id=route.route_id,
            )
            for agent_id in sorted(
                owner_ids,
                key=lambda value: (member_by_id[value].rank, value),
            )
        )
        versions = tuple(
            (record.activity_id, record.version)
            for _, revision in route_revisions
            for record in revision.activity_revision_records
        )
        provisional = MDTRouteIntegrationInput(
            patient_state=patient_state,
            route=route,
            route_agents=route_agents,
            revised_activities=activities,
            source_activity_versions=versions,
            source_snapshot_id=next(iter(snapshot_ids)),
            source_snapshot_content_hash=next(iter(snapshot_hashes)),
            source_revision_keys=tuple(key for key, _ in route_revisions),
            revised_route_content_hash="pending",
        )
        integration_input = MDTRouteIntegrationInput(
            patient_state=patient_state,
            route=route,
            route_agents=route_agents,
            revised_activities=activities,
            source_activity_versions=versions,
            source_snapshot_id=provisional.source_snapshot_id,
            source_snapshot_content_hash=provisional.source_snapshot_content_hash,
            source_revision_keys=provisional.source_revision_keys,
            revised_route_content_hash=compute_route_integration_content_hash(
                provisional.content_dict()
            ),
        )
        integration_input.validate()
        inputs.append(integration_input)
    return tuple(inputs)


def _route_agent_context(
    agent_id: str,
    *,
    member_by_id,
    service_result: ServiceIdentificationResult,
    route_id: str,
) -> JsonDict:
    member = member_by_id.get(agent_id)
    if member is None:
        raise SchemaValidationError(
            f"Route integration references unknown ClinicalAgent {agent_id}"
        )
    assignments: list[JsonDict] = []
    for service in service_result.services_for_route(route_id):
        route_assignment = next(
            item for item in service.route_assignments if item.route_id == route_id
        )
        for agent_assignment in route_assignment.agent_assignments:
            if agent_assignment.agent_id != agent_id:
                continue
            assignments.append(
                {
                    "service_code": service.code,
                    "service_name": service.title,
                    "team_role": agent_assignment.team_role,
                    "clinical_priority": route_assignment.priority,
                    "involvement_status": route_assignment.involvement_status.value,
                    "activation_condition": route_assignment.activation_condition,
                    "assigned_care_need_ids": list(
                        agent_assignment.assigned_need_ids
                    ),
                    "accountable_care_need_ids": list(
                        agent_assignment.accountable_need_ids
                    ),
                    "responsibility": agent_assignment.responsibility,
                }
            )
    if not assignments:
        raise SchemaValidationError(
            f"Route {route_id} has no service assignment for ClinicalAgent {agent_id}"
        )
    return {
        "agent_id": agent_id,
        "agent_profile": member.agent_profile.to_dict(),
        "service_assignments": assignments,
    }


__all__ = ["build_mdt_route_integration_inputs"]
