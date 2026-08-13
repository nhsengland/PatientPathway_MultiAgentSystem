"""Deterministically project one route panel for one revising ClinicalAgent."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    MDTPeerReviewOpinion,
    MDTPeerReviewPanel,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_schemas import (
    MDT_ROUTE_AGENT_REVISION_INPUT_VERSION,
    MDTRouteAgentRevisionInput,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.schemas import (
    MDTRouteReviewInput,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SchemaValidationError

_MODEL_ACTIVITY_FIELDS = (
    "pathway_mapping",
    "activity_name",
    "activity_type",
    "clinical_rationale",
    "responsibilities",
    "clinical_timing",
    "delivery_requirements",
    "completion_and_safety",
    "detail",
)


def build_mdt_route_agent_revision_input(
    route_review_input: MDTRouteReviewInput,
    peer_review_panel: MDTPeerReviewPanel,
    reviser_agent_id: str,
) -> MDTRouteAgentRevisionInput:
    """Build one route-local revision view containing only the reviser's targets."""

    revision_input = MDTRouteAgentRevisionInput(
        source_route_review_input=route_review_input,
        source_peer_review_panel=peer_review_panel,
        reviser_agent_id=reviser_agent_id,
    )
    revision_input.validate()
    return revision_input


def project_mdt_route_agent_revision_payload(
    revision_input: MDTRouteAgentRevisionInput,
) -> JsonDict:
    """Return the minimal source-attributed input for one route-agent revision."""

    if revision_input.input_version != MDT_ROUTE_AGENT_REVISION_INPUT_VERSION:
        raise SchemaValidationError("MDTRouteAgentRevisionInput has an unknown version")
    if not revision_input.reviser_agent_id:
        raise SchemaValidationError(
            "MDTRouteAgentRevisionInput.reviser_agent_id is required"
        )

    route_input = revision_input.source_route_review_input
    panel = revision_input.source_peer_review_panel
    route_input.validate()
    panel.validate()
    if (
        panel.snapshot_id != route_input.source_snapshot_id
        or panel.snapshot_content_hash != route_input.source_snapshot_content_hash
        or panel.route_id != route_input.route_id
        or panel.route_input_version != route_input.input_version
    ):
        raise SchemaValidationError(
            "MDTRouteAgentRevisionInput panel and route input provenance differ"
        )

    route_payload = route_input.to_dict()
    expected_reviewer_ids = list(route_input.reviewer_agent_ids)
    observed_reviewer_ids = [item.reviewer_agent_id for item in panel.opinions]
    if observed_reviewer_ids != expected_reviewer_ids:
        raise SchemaValidationError(
            "MDTRouteAgentRevisionInput requires the complete ordered route panel"
        )

    reviser = _single_match(
        route_payload["clinical_agents"],
        "agent_id",
        revision_input.reviser_agent_id,
        location="route ClinicalAgent",
    )
    service_codes = [str(item) for item in reviser["service_codes"]]
    if len(service_codes) != 1:
        raise SchemaValidationError(
            f"Revision ClinicalAgent {revision_input.reviser_agent_id} requires "
            "exactly one route service"
        )
    service_code = service_codes[0]
    service = _single_match(
        route_payload["selected_services"],
        "code",
        service_code,
        location="selected route service",
    )
    if service["agent_code"] != revision_input.reviser_agent_id:
        raise SchemaValidationError(
            f"Revision service {service_code} has another ClinicalAgent owner"
        )
    assignments = [
        item
        for item in service["route_assignments"]
        if item["route_id"] == route_input.route_id
    ]
    if len(assignments) != 1:
        raise SchemaValidationError(
            f"Revision service {service_code} requires one route assignment"
        )

    contribution = _single_match(
        route_payload["contributions"],
        "agent_id",
        revision_input.reviser_agent_id,
        location="route contribution",
    )
    source_activities = list(contribution["activities"])
    if not source_activities:
        raise SchemaValidationError(
            f"Revision ClinicalAgent {revision_input.reviser_agent_id} requires "
            "original route activities"
        )
    source_activity_ids = [str(item["activity_id"]) for item in source_activities]
    if len(source_activity_ids) != len(set(source_activity_ids)):
        raise SchemaValidationError(
            "MDTRouteAgentRevisionInput contains duplicate source activities"
        )

    service_thread = _service_review_thread(
        route_id=route_input.route_id,
        service_code=service_code,
        opinions=panel.opinions,
    )
    activity_threads = [
        _activity_review_thread(
            activity_id=activity_id,
            opinions=panel.opinions,
        )
        for activity_id in source_activity_ids
    ]
    gap_threads = _assigned_gap_threads(
        route_id=route_input.route_id,
        reviser_agent_id=revision_input.reviser_agent_id,
        opinions=panel.opinions,
    )

    routes = route_payload["pathway_frame"]["routes"]
    if len(routes) != 1 or routes[0]["route_id"] != route_input.route_id:
        raise SchemaValidationError(
            "MDTRouteAgentRevisionInput requires exactly one pathway route"
        )
    assignment = assignments[0]
    return {
        "reviser_context": {
            "agent_id": revision_input.reviser_agent_id,
            "agent_profile": _detached(reviser["agent_profile"]),
            "selected_service": {
                "code": service["code"],
                "title": service["title"],
                "route_assignment": {
                    key: _detached(assignment[key])
                    for key in (
                        "route_id",
                        "team_role",
                        "priority",
                        "involvement_status",
                        "activation_condition",
                        "supports_need_ids",
                        "responsibility",
                        "selection_reason",
                        "care_steps",
                    )
                },
            },
        },
        "revision_input": {
            "source_snapshot_id": route_input.source_snapshot_id,
            "source_snapshot_content_hash": route_input.source_snapshot_content_hash,
            "source_route_review_input_version": route_input.input_version,
            "case_id": route_input.case_id,
            "route_id": route_input.route_id,
            "patient_state": _detached(route_payload["patient_state"]),
            "pathway_route": _detached(routes[0]),
            "original_activities": [
                _model_activity_payload(item) for item in source_activities
            ],
            "review_threads": {
                "service_review_thread": service_thread,
                "activity_review_threads": activity_threads,
                "assigned_coverage_gap_threads": gap_threads,
            },
            "input_version": revision_input.input_version,
            "schema_version": route_payload["schema_version"],
        },
    }


def _service_review_thread(
    *,
    route_id: str,
    service_code: str,
    opinions: tuple[MDTPeerReviewOpinion, ...],
) -> JsonDict:
    assessments: list[JsonDict] = []
    for opinion in opinions:
        matches = [
            item
            for item in opinion.service_assessments
            if item.service_code == service_code
        ]
        if len(matches) != 1:
            raise SchemaValidationError(
                f"Reviewer {opinion.reviewer_agent_id} must assess revision service "
                f"{service_code} exactly once"
            )
        assessments.append(
            {
                "reviewer_agent_id": opinion.reviewer_agent_id,
                **matches[0].to_dict(),
            }
        )
    return {
        "thread_id": f"service:{route_id}:{service_code}",
        "service_code": service_code,
        "assessments": assessments,
    }


def _activity_review_thread(
    *,
    activity_id: str,
    opinions: tuple[MDTPeerReviewOpinion, ...],
) -> JsonDict:
    assessments: list[JsonDict] = []
    for opinion in opinions:
        matches = [
            item
            for item in opinion.activity_assessments
            if item.activity_id == activity_id
        ]
        if len(matches) != 1:
            raise SchemaValidationError(
                f"Reviewer {opinion.reviewer_agent_id} must assess revision activity "
                f"{activity_id} exactly once"
            )
        assessments.append(
            {
                "reviewer_agent_id": opinion.reviewer_agent_id,
                **matches[0].to_dict(),
            }
        )
    return {
        "thread_id": f"activity:{activity_id}",
        "activity_id": activity_id,
        "assessments": assessments,
    }


def _assigned_gap_threads(
    *,
    route_id: str,
    reviser_agent_id: str,
    opinions: tuple[MDTPeerReviewOpinion, ...],
) -> list[JsonDict]:
    grouped: dict[str, list[tuple[str, Any]]] = {}
    for opinion in opinions:
        for gap in opinion.coverage_gaps:
            if gap.gap_type != "missing_activity":
                continue
            grouped.setdefault(gap.signature(), []).append(
                (opinion.reviewer_agent_id, gap)
            )

    result: list[JsonDict] = []
    for signature in sorted(grouped):
        occurrences = grouped[signature]
        suggested_agent_ids = {
            agent_id for _, gap in occurrences for agent_id in gap.suggested_agent_ids
        }
        if suggested_agent_ids != {reviser_agent_id}:
            continue
        first = occurrences[0][1]
        digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()
        result.append(
            {
                "thread_id": f"gap:{route_id}:{digest[:20]}",
                "gap_signature": signature,
                "gap_type": first.gap_type,
                "step_id": first.step_id,
                "care_need_ids": list(first.care_need_ids),
                "reviewer_observations": [
                    {
                        "reviewer_agent_id": reviewer_agent_id,
                        "gap_id": gap.gap_id,
                        "missing_clinical_work": gap.missing_clinical_work,
                        "patient_evidence": list(gap.patient_evidence),
                        "recommendation": gap.recommendation,
                    }
                    for reviewer_agent_id, gap in occurrences
                ],
            }
        )
    return result


def _model_activity_payload(activity: Mapping[str, Any]) -> JsonDict:
    return {
        "activity_id": str(activity["activity_id"]),
        **{key: _detached(activity[key]) for key in _MODEL_ACTIVITY_FIELDS},
    }


def _single_match(
    values: list[JsonDict],
    field: str,
    expected: str,
    *,
    location: str,
) -> JsonDict:
    matches = [item for item in values if item[field] == expected]
    if len(matches) != 1:
        raise SchemaValidationError(
            f"MDTRouteAgentRevisionInput requires one {location} for {expected}"
        )
    return matches[0]


def _detached(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _detached(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_detached(child) for child in value]
    return value


__all__ = [
    "build_mdt_route_agent_revision_input",
    "project_mdt_route_agent_revision_payload",
]
