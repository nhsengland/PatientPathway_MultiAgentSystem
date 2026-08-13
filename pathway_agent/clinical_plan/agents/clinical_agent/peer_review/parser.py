"""Strict one-pass parser for source-attributed ClinicalAgent peer opinions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    ActivityPeerAssessment,
    MDTPeerReviewOpinion,
    PeerReviewCoverageGap,
    ServicePeerAssessment,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.schemas import (
    MDTRouteReviewInput,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError

OPINION_FIELDS = {
    "reviewer_summary",
    "service_assessments",
    "activity_assessments",
    "coverage_gaps",
}
SERVICE_FIELDS = {
    "service_code",
    "recommendation",
    "issue_types",
    "related_service_codes",
    "affected_care_need_ids",
    "reason",
    "suggested_change",
}
ACTIVITY_FIELDS = {
    "activity_id",
    "recommendation",
    "issue_types",
    "related_activity_ids",
    "reason",
    "suggested_change",
}
GAP_FIELDS = {
    "gap_type",
    "step_id",
    "care_need_ids",
    "missing_clinical_work",
    "patient_evidence",
    "suggested_agent_ids",
    "recommendation",
}


def parse_peer_review_opinion(
    data: JsonDict,
    *,
    review_input: MDTRouteReviewInput,
    reviewer_agent_id: str,
    prompt_version: str,
) -> MDTPeerReviewOpinion:
    """Validate once and fail; no repair, correction or review rerun."""

    review_input.validate()
    review_payload = review_input.to_dict()
    _require_exact_fields(data, OPINION_FIELDS, location="peer review opinion")
    reviewer = _reviewer_record(review_payload, reviewer_agent_id)
    known_service_codes = [
        str(item["code"]) for item in review_payload["selected_services"]
    ]
    known_activity_ids = [
        str(activity["activity_id"])
        for contribution in review_payload["contributions"]
        for activity in contribution["activities"]
    ]
    known_agent_ids = {
        str(item["agent_id"]) for item in review_payload["clinical_agents"]
    }
    known_step_ids, needs_by_step = _pathway_indexes(
        review_payload,
        route_id=review_input.route_id,
    )
    known_care_need_ids = {
        need_id for step_needs in needs_by_step.values() for need_id in step_needs
    }

    service_assessments = [
        _parse_service_assessment(item, position=index)
        for index, item in enumerate(
            _objects(data.get("service_assessments"), "service_assessments"),
            start=1,
        )
    ]
    _require_exact_ids(
        [item.service_code for item in service_assessments],
        known_service_codes,
        location="service_assessments",
    )
    service_by_code = {item.service_code: item for item in service_assessments}
    for assessment in service_assessments:
        unknown_related = set(assessment.related_service_codes) - set(
            known_service_codes
        )
        unknown_needs = set(assessment.affected_care_need_ids) - known_care_need_ids
        if unknown_related or unknown_needs:
            raise LLMResponseError(
                f"Service assessment {assessment.service_code} contains unknown IDs"
            )
        if (
            assessment.service_code in set(reviewer["service_codes"])
            and assessment.recommendation == "no_opinion"
        ):
            raise LLMResponseError(
                f"Reviewer {reviewer_agent_id} cannot use no_opinion for its service"
            )

    activity_assessments = [
        _parse_activity_assessment(item, position=index)
        for index, item in enumerate(
            _objects(
                data.get("activity_assessments"),
                "activity_assessments",
                allow_empty=not known_activity_ids,
            ),
            start=1,
        )
    ]
    _require_exact_ids(
        [item.activity_id for item in activity_assessments],
        known_activity_ids,
        location="activity_assessments",
    )
    activity_by_id = {item.activity_id: item for item in activity_assessments}
    activity_owner_by_id = {
        str(activity["activity_id"]): str(activity["responsible_agent_id"])
        for contribution in review_payload["contributions"]
        for activity in contribution["activities"]
    }
    for assessment in activity_assessments:
        if set(assessment.related_activity_ids) - set(known_activity_ids):
            raise LLMResponseError(
                f"Activity assessment {assessment.activity_id} references an unknown "
                "related activity"
            )
        if (
            activity_owner_by_id[assessment.activity_id] == reviewer_agent_id
            and assessment.recommendation == "no_opinion"
        ):
            raise LLMResponseError(
                f"Reviewer {reviewer_agent_id} cannot use no_opinion for its activity"
            )

    coverage_gaps = [
        _parse_gap(
            item,
            position=index,
            reviewer_agent_id=reviewer_agent_id,
            route_id=review_input.route_id,
            known_agent_ids=known_agent_ids,
            known_step_ids=known_step_ids,
            needs_by_step=needs_by_step,
        )
        for index, item in enumerate(
            _objects(data.get("coverage_gaps"), "coverage_gaps", allow_empty=True),
            start=1,
        )
    ]

    opinion = MDTPeerReviewOpinion(
        snapshot_id=review_input.source_snapshot_id,
        snapshot_content_hash=review_input.source_snapshot_content_hash,
        route_id=review_input.route_id,
        route_input_version=review_input.input_version,
        reviewer_agent_id=reviewer_agent_id,
        prompt_version=prompt_version,
        reviewer_summary=_required_text(data, "reviewer_summary"),
        service_assessments=tuple(
            service_by_code[service_code] for service_code in known_service_codes
        ),
        activity_assessments=tuple(
            activity_by_id[activity_id] for activity_id in known_activity_ids
        ),
        coverage_gaps=tuple(coverage_gaps),
    )
    try:
        opinion.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(
            f"ClinicalAgent {reviewer_agent_id} peer review is invalid: {exc}"
        ) from exc
    return opinion


def _parse_service_assessment(
    value: JsonDict,
    *,
    position: int,
) -> ServicePeerAssessment:
    location = f"service_assessments[{position}]"
    _require_exact_fields(value, SERVICE_FIELDS, location=location)
    assessment = ServicePeerAssessment(
        service_code=_required_text(value, "service_code"),
        recommendation=_required_text(value, "recommendation").lower(),
        issue_types=tuple(_strings(value.get("issue_types"), "issue_types")),
        related_service_codes=tuple(
            _strings(value.get("related_service_codes"), "related_service_codes")
        ),
        affected_care_need_ids=tuple(
            _strings(value.get("affected_care_need_ids"), "affected_care_need_ids")
        ),
        reason=_required_text(value, "reason"),
        suggested_change=_optional_text(value, "suggested_change"),
    )
    try:
        assessment.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(f"{location} is invalid: {exc}") from exc
    return assessment


def _parse_activity_assessment(
    value: JsonDict,
    *,
    position: int,
) -> ActivityPeerAssessment:
    location = f"activity_assessments[{position}]"
    _require_exact_fields(value, ACTIVITY_FIELDS, location=location)
    assessment = ActivityPeerAssessment(
        activity_id=_required_text(value, "activity_id"),
        recommendation=_required_text(value, "recommendation").lower(),
        issue_types=tuple(_strings(value.get("issue_types"), "issue_types")),
        related_activity_ids=tuple(
            _strings(value.get("related_activity_ids"), "related_activity_ids")
        ),
        reason=_required_text(value, "reason"),
        suggested_change=_optional_text(value, "suggested_change"),
    )
    try:
        assessment.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(f"{location} is invalid: {exc}") from exc
    return assessment


def _parse_gap(
    value: JsonDict,
    *,
    position: int,
    reviewer_agent_id: str,
    route_id: str,
    known_agent_ids: set[str],
    known_step_ids: set[str],
    needs_by_step: dict[str, set[str]],
) -> PeerReviewCoverageGap:
    location = f"coverage_gaps[{position}]"
    _require_exact_fields(value, GAP_FIELDS, location=location)
    gap_type = _required_text(value, "gap_type").lower()
    step_id = _optional_text(value, "step_id")
    care_need_ids = tuple(_strings(value.get("care_need_ids"), "care_need_ids"))
    suggested_agent_ids = tuple(
        _strings(value.get("suggested_agent_ids"), "suggested_agent_ids")
    )
    if step_id and step_id not in known_step_ids:
        raise LLMResponseError(f"{location} step is outside its route")
    route_need_ids = {
        need_id
        for step_needs in needs_by_step.values()
        for need_id in step_needs
    }
    if set(care_need_ids) - route_need_ids:
        raise LLMResponseError(f"{location} care needs are outside its route")
    if set(suggested_agent_ids) - known_agent_ids:
        raise LLMResponseError(f"{location} suggests an unknown agent")
    if gap_type == "missing_activity" and not suggested_agent_ids:
        raise LLMResponseError(
            f"{location} missing_activity requires an existing suggested agent"
        )
    canonical_content = {
        "reviewer_agent_id": reviewer_agent_id,
        "gap_type": gap_type,
        "route_id": route_id,
        "step_id": step_id,
        "care_need_ids": list(care_need_ids),
        "missing_clinical_work": _required_text(value, "missing_clinical_work"),
        "patient_evidence": _strings(
            value.get("patient_evidence"), "patient_evidence", require_non_empty=True
        ),
        "suggested_agent_ids": list(suggested_agent_ids),
        "recommendation": _required_text(value, "recommendation"),
    }
    digest = hashlib.sha256(
        json.dumps(
            canonical_content,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    gap = PeerReviewCoverageGap(
        gap_id=f"peer-gap-{digest[:20]}",
        gap_type=gap_type,
        route_id=route_id,
        step_id=step_id,
        care_need_ids=care_need_ids,
        missing_clinical_work=canonical_content["missing_clinical_work"],
        patient_evidence=tuple(canonical_content["patient_evidence"]),
        suggested_agent_ids=suggested_agent_ids,
        recommendation=canonical_content["recommendation"],
    )
    try:
        gap.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(f"{location} is invalid: {exc}") from exc
    return gap


def _reviewer_record(review_payload: JsonDict, reviewer_agent_id: str) -> JsonDict:
    matches = [
        item
        for item in review_payload["clinical_agents"]
        if item["agent_id"] == reviewer_agent_id
    ]
    if len(matches) != 1:
        raise LLMResponseError(
            f"ClinicalAgent {reviewer_agent_id} is not one review participant"
        )
    return matches[0]


def _pathway_indexes(
    review_payload: JsonDict,
    *,
    route_id: str,
) -> tuple[set[str], dict[str, set[str]]]:
    routes = review_payload["pathway_frame"]["routes"]
    if len(routes) != 1 or routes[0]["route_id"] != route_id:
        raise LLMResponseError("Peer review input does not contain exactly one route")
    step_ids: set[str] = set()
    needs_by_step: dict[str, set[str]] = {}
    for step in routes[0]["steps"]:
        step_id = str(step["step_id"])
        step_ids.add(step_id)
        needs_by_step[step_id] = {
            str(need["need_id"]) for need in step["care_needs"]
        }
    return step_ids, needs_by_step


def _require_exact_ids(
    received: list[str],
    expected: list[str],
    *,
    location: str,
) -> None:
    if len(received) != len(set(received)):
        raise LLMResponseError(f"{location} contains duplicate target IDs")
    if set(received) != set(expected) or len(received) != len(expected):
        missing = sorted(set(expected) - set(received))
        unknown = sorted(set(received) - set(expected))
        raise LLMResponseError(
            f"{location} must assess every target exactly once: "
            f"missing={missing}, unknown={unknown}"
        )


def _objects(value: Any, field: str, *, allow_empty: bool = False) -> list[JsonDict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            f"ClinicalAgent peer review {field} must be an object array"
        )
    if not allow_empty and not value:
        raise LLMResponseError(f"ClinicalAgent peer review {field} cannot be empty")
    return value


def _strings(
    value: Any,
    field: str,
    *,
    require_non_empty: bool = False,
) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise LLMResponseError(
            f"ClinicalAgent peer review {field} must be a string array"
        )
    result = [item.strip() for item in value]
    if require_non_empty and not result:
        raise LLMResponseError(f"ClinicalAgent peer review {field} cannot be empty")
    if len(result) != len(set(result)):
        raise LLMResponseError(f"ClinicalAgent peer review {field} has duplicates")
    return result


def _required_text(value: Mapping[str, Any], field: str) -> str:
    text = value.get(field)
    if not isinstance(text, str) or not text.strip():
        raise LLMResponseError(f"ClinicalAgent peer review requires {field}")
    return text.strip()


def _optional_text(value: Mapping[str, Any], field: str) -> str:
    text = value.get(field)
    if not isinstance(text, str):
        raise LLMResponseError(f"ClinicalAgent peer review {field} must be text")
    return text.strip()


def _require_exact_fields(
    data: Mapping[str, Any],
    expected: set[str],
    *,
    location: str,
) -> None:
    missing = sorted(expected - set(data))
    unexpected = sorted(set(data) - expected)
    if missing or unexpected:
        raise LLMResponseError(
            f"{location} has invalid fields: missing={missing}, unexpected={unexpected}"
        )


__all__ = ["parse_peer_review_opinion"]
