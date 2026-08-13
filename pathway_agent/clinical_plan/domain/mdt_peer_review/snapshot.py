"""Deterministically build the immutable post-generation review snapshot."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.schemas import (
    MDT_REVIEW_SNAPSHOT_VERSION,
    MDTReviewActivityRecord,
    MDTReviewAgentRecord,
    MDTReviewContributionRecord,
    MDTReviewServiceRecord,
    MDTReviewSnapshot,
    MDTRouteReviewInput,
    compute_mdt_review_content_hash,
    freeze_review_json,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    SelectedService,
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import ClinicalActivity
from pathway_agent.shared.serialization import to_jsonable
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError


def build_mdt_review_snapshot(
    patient_state: PatientState,
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
    team: ClinicalAgentTeam,
    contributions: (
        Mapping[str, SpecialistContribution] | Iterable[SpecialistContribution]
    ),
) -> MDTReviewSnapshot:
    """Freeze one complete generation baseline for all peer-review participants."""

    patient_state.validate()
    pathway_frame.validate()
    service_result.validate()
    team.validate()
    if (
        patient_state.case_id != pathway_frame.case_id
        or patient_state.case_id != team.case_id
    ):
        raise SchemaValidationError(
            "MDT review snapshot requires one case across patient, pathway and team"
        )

    contributions_by_id = _normalise_contributions(contributions)
    expected_agent_ids = [member.agent_id for member in team.members]
    if set(contributions_by_id) != set(expected_agent_ids):
        missing = sorted(set(expected_agent_ids) - set(contributions_by_id))
        unknown = sorted(set(contributions_by_id) - set(expected_agent_ids))
        details: list[str] = []
        if missing:
            details.append(f"missing {missing}")
        if unknown:
            details.append(f"unknown {unknown}")
        raise SchemaValidationError(
            "MDT review snapshot requires exactly one completed contribution per "
            f"selected agent: {'; '.join(details)}"
        )

    patient_payload = _frozen_mapping(patient_state.to_dict())
    pathway_payload = _frozen_mapping(pathway_frame.to_dict())
    services = tuple(_service_record(item) for item in service_result.selected_services)
    agents = tuple(
        MDTReviewAgentRecord(
            rank=member.rank,
            agent_id=member.agent_id,
            team_role=member.team_role.value,
            clinical_priority=member.clinical_priority,
            service_codes=tuple(member.service_codes),
            agent_profile=_frozen_mapping(member.agent_profile.to_dict()),
        )
        for member in team.members
    )
    review_contributions = tuple(
        _contribution_record(contributions_by_id[agent_id])
        for agent_id in expected_agent_ids
    )

    content = {
        "case_id": patient_state.case_id,
        "patient_state": patient_payload,
        "pathway_frame": pathway_payload,
        "selected_services": [item.to_dict() for item in services],
        "clinical_agents": [item.to_dict() for item in agents],
        "contributions": [item.to_dict() for item in review_contributions],
        "snapshot_version": MDT_REVIEW_SNAPSHOT_VERSION,
        "schema_version": SCHEMA_VERSION,
    }
    content_hash = compute_mdt_review_content_hash(content)
    snapshot = MDTReviewSnapshot(
        snapshot_id=f"mdt-review-{content_hash[:20]}",
        content_hash=content_hash,
        case_id=patient_state.case_id,
        patient_state=patient_payload,
        pathway_frame=pathway_payload,
        selected_services=services,
        clinical_agents=agents,
        contributions=review_contributions,
    )
    snapshot.validate()
    return snapshot


def build_mdt_route_review_input(
    review_snapshot: MDTReviewSnapshot,
    route_id: str,
) -> MDTRouteReviewInput:
    """Build one non-owning route-local view over a complete review snapshot."""

    route_input = MDTRouteReviewInput(
        source_snapshot=review_snapshot,
        route_id=route_id,
    )
    route_input.validate()
    return route_input


def build_mdt_route_review_inputs(
    review_snapshot: MDTReviewSnapshot,
) -> tuple[MDTRouteReviewInput, ...]:
    """Build one deterministic peer-review input per frozen pathway route."""

    review_snapshot.validate()
    return tuple(
        build_mdt_route_review_input(review_snapshot, str(route["route_id"]))
        for route in review_snapshot.pathway_frame["routes"]
    )


def _normalise_contributions(
    contributions: Mapping[str, SpecialistContribution]
    | Iterable[SpecialistContribution],
) -> dict[str, SpecialistContribution]:
    values = list(
        contributions.values() if isinstance(contributions, Mapping) else contributions
    )
    for contribution in values:
        contribution.validate()
    agent_ids = [contribution.agent_id for contribution in values]
    if len(agent_ids) != len(set(agent_ids)):
        raise SchemaValidationError(
            "MDT review snapshot received duplicate ClinicalAgent contributions"
        )
    if not values:
        raise SchemaValidationError(
            "MDT review snapshot requires exactly one completed contribution per "
            "selected agent"
        )
    return {contribution.agent_id: contribution for contribution in values}


def _service_record(service: SelectedService) -> MDTReviewServiceRecord:
    service.validate()
    return MDTReviewServiceRecord(
        code=service.code,
        title=service.title,
        group_id=service.group_id,
        paediatric=service.paediatric,
        agent_code=service.agent_code,
        route_assignments=tuple(
            _frozen_mapping(assignment.to_dict())
            for assignment in service.route_assignments
        ),
    )


def _contribution_record(
    contribution: SpecialistContribution,
) -> MDTReviewContributionRecord:
    return MDTReviewContributionRecord(
        agent_id=contribution.agent_id,
        activities=tuple(_activity_record(item) for item in contribution.activities),
    )


def _activity_record(activity: ClinicalActivity) -> MDTReviewActivityRecord:
    activity.validate()
    public_payload = activity.to_dict()
    dependencies = cast(dict[str, Any], to_jsonable(activity.dependencies))
    return MDTReviewActivityRecord(
        activity_id=activity.activity_id,
        pathway_mapping=_frozen_mapping(public_payload["pathway_mapping"]),
        activity_name=activity.activity_name,
        activity_type=activity.activity_type.value,
        clinical_rationale=activity.clinical_rationale,
        responsibilities=_frozen_mapping_tuple(public_payload["responsibilities"]),
        clinical_timing=_frozen_mapping(public_payload["clinical_timing"]),
        delivery_requirements=_frozen_mapping(public_payload["delivery_requirements"]),
        dependencies=_frozen_mapping(dependencies),
        completion_and_safety=_frozen_mapping(public_payload["completion_and_safety"]),
        detail=_frozen_mapping(public_payload["detail"]),
        responsible_agent_id=activity.responsible_agent_id,
        responsible_service_code=activity.responsible_service_code,
        responsible_service_name=activity.responsible_service_name,
        clinical_priority=activity.clinical_priority,
        activation_status=activity.activation_status.value,
        activation_condition=activity.activation_condition,
        sequence=activity.sequence,
    )


def _frozen_mapping(value: Any) -> Mapping[str, Any]:
    frozen = freeze_review_json(value)
    if not isinstance(frozen, Mapping):
        raise TypeError("Expected a JSON object while building MDT review snapshot")
    return frozen


def _frozen_mapping_tuple(value: Any) -> tuple[Mapping[str, Any], ...]:
    frozen = freeze_review_json(value)
    if not isinstance(frozen, tuple) or any(
        not isinstance(item, Mapping) for item in frozen
    ):
        raise TypeError(
            "Expected a JSON object array while building MDT review snapshot"
        )
    return cast(tuple[Mapping[str, Any], ...], frozen)
