"""Strict route-local output contract for ClinicalAgent peer-review mode."""

from __future__ import annotations

from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    ACTIVITY_PEER_ISSUE_TYPES,
    PEER_REVIEW_GAP_TYPES,
    PEER_REVIEW_RECOMMENDATIONS,
    SERVICE_PEER_ISSUE_TYPES,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.schemas import (
    MDTRouteReviewInput,
)
from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_array_schema,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

REQUIRED_OUTPUT: JsonDict = {
    "reviewer_summary": "concise peer-review summary for the current route",
    "service_assessments": [
        {
            "service_code": "exact selected service code",
            "recommendation": "keep, revise, remove or no_opinion",
            "issue_types": [],
            "related_service_codes": [],
            "affected_care_need_ids": [],
            "reason": "concise evidence-based assessment",
            "suggested_change": "empty unless revision or removal is recommended",
        }
    ],
    "activity_assessments": [
        {
            "activity_id": "exact generated activity ID",
            "recommendation": "keep, revise, remove or no_opinion",
            "issue_types": [],
            "related_activity_ids": [],
            "reason": "concise evidence-based assessment",
            "suggested_change": "empty unless revision or removal is recommended",
        }
    ],
    "coverage_gaps": [
        {
            "gap_type": "missing_activity or missing_service_capability",
            "step_id": "exact step ID or empty for a route-level gap",
            "care_need_ids": [],
            "missing_clinical_work": "one atomic missing clinical function",
            "patient_evidence": [],
            "suggested_agent_ids": [],
            "recommendation": "bounded recommendation for the missing work",
        }
    ],
}


def build_output_schema(review_input: MDTRouteReviewInput) -> StrictJSONSchema:
    """Bind one response to every service and activity in one route input."""

    review_input.validate()
    payload = review_input.to_dict()
    service_codes = [str(item["code"]) for item in payload["selected_services"]]
    agent_ids = [str(item["agent_id"]) for item in payload["clinical_agents"]]
    activity_ids = [
        str(activity["activity_id"])
        for contribution in payload["contributions"]
        for activity in contribution["activities"]
    ]
    step_ids, care_need_ids = _pathway_ids(payload)

    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    add_string_enum_definition(schema, "service_code", service_codes)
    add_string_enum_definition(schema, "agent_id", agent_ids)
    add_string_enum_definition(schema, "care_need_id", care_need_ids)
    if activity_ids:
        add_string_enum_definition(schema, "activity_id", activity_ids)

    properties = schema["properties"]
    service_array = properties["service_assessments"]
    service_array["minItems"] = len(service_codes)
    service_array["maxItems"] = len(service_codes)
    service = service_array["items"]["properties"]
    service["service_code"] = schema_ref("service_code")
    service["recommendation"] = string_schema(enum=list(PEER_REVIEW_RECOMMENDATIONS))
    service["issue_types"] = string_array_schema(
        "Controlled material reasons why the selected service as a whole should be "
        "revised or removed",
        enum=list(SERVICE_PEER_ISSUE_TYPES),
    )
    service["related_service_codes"] = ref_array_schema(
        "service_code", "Selected services materially related to this concern"
    )
    service["affected_care_need_ids"] = ref_array_schema(
        "care_need_id", "Exact care needs affected by this service assessment"
    )

    activity_array = properties["activity_assessments"]
    activity_array["minItems"] = len(activity_ids)
    activity_array["maxItems"] = len(activity_ids)
    activity = activity_array["items"]["properties"]
    activity["recommendation"] = string_schema(enum=list(PEER_REVIEW_RECOMMENDATIONS))
    activity["issue_types"] = string_array_schema(
        "Controlled material reasons why the generated activity as a whole should be "
        "revised or removed",
        enum=list(ACTIVITY_PEER_ISSUE_TYPES),
    )
    if activity_ids:
        activity["activity_id"] = schema_ref("activity_id")
        activity["related_activity_ids"] = ref_array_schema(
            "activity_id", "Generated activities genuinely duplicated or conflicted"
        )
    else:
        activity["activity_id"] = string_schema(
            "No activity assessment is permitted for this route"
        )
        activity["related_activity_ids"] = string_array_schema(
            "No related activities are available in this route"
        )
        activity["related_activity_ids"]["maxItems"] = 0

    gap = properties["coverage_gaps"]["items"]["properties"]
    gap["gap_type"] = string_schema(enum=list(PEER_REVIEW_GAP_TYPES))
    gap["step_id"] = string_schema(enum=["", *step_ids])
    gap["care_need_ids"] = ref_array_schema(
        "care_need_id", "Existing care needs affected by the absent work"
    )
    gap["patient_evidence"] = string_array_schema(
        "Patient facts supporting the missing clinical work",
        min_items=1,
    )
    gap["suggested_agent_ids"] = ref_array_schema(
        "agent_id", "Existing selected agents able to own a missing activity"
    )
    return StrictJSONSchema(
        name="clinical_agent_mdt_peer_review",
        description=(
            "One complete source-attributed service, activity and gap review of one "
            "route-local MDT input"
        ),
        schema=schema,
    )


def _pathway_ids(
    review_payload: JsonDict,
) -> tuple[list[str], list[str]]:
    step_ids: list[str] = []
    care_need_ids: list[str] = []
    for route in review_payload["pathway_frame"]["routes"]:
        for step in route["steps"]:
            step_ids.append(str(step["step_id"]))
            care_need_ids.extend(str(need["need_id"]) for need in step["care_needs"])
    return step_ids, care_need_ids


__all__ = ["REQUIRED_OUTPUT", "build_output_schema"]
