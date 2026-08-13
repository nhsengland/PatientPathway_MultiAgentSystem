"""Strict model-facing output contract for peer-review revision mode."""

from __future__ import annotations

from copy import deepcopy

from pathway_agent.clinical_plan.agents.clinical_agent.generation.output_schema import (
    build_output_schema as build_generation_output_schema,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_schemas import (
    MDTRouteAgentRevisionInput,
)
from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.llm.structured_outputs import (
    strict_schema_from_example,
    string_array_schema,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

REQUIRED_OUTPUT: JsonDict = {
    "service_disposition": {
        "decision": "retain or remove",
        "reason": "concise route-local reason for the final service disposition",
    },
    "revision_summary": "concise summary of the complete revised contribution",
    "activities": [
        {
            "pathway_mapping": {
                "route_id": "exact assigned route ID",
                "step_id": "exact step ID within that route",
                "care_need_ids": [],
            },
            "activity_name": "one concrete clinical action",
            "activity_type": "one Registry-profile activity type",
            "clinical_rationale": "concise patient-specific rationale",
            "responsibilities": [
                {
                    "responsibility_name": "one concrete responsibility",
                    "responsible_personnel": ["specific professional or staff role"],
                }
            ],
            "clinical_timing": {
                "urgency": "time_critical, urgent, routine, flexible or unspecified",
                "clinical_window": "clinically meaningful timing or empty",
            },
            "delivery_requirements": {
                "clinical_setting": "unspecified_clinical_setting",
                "required_capabilities": [],
            },
            "completion_and_safety": {
                "completion_criteria": [],
                "monitoring": [],
                "escalation_criteria": [],
            },
            "detail": {"description": "activity-type-specific clinical detail"},
        }
    ],
    "activity_change_records": [
        {
            "output_activity_position": 1,
            "source_activity_id": "exact source activity ID or empty for an addition",
            "change_summary": "empty for unchanged; otherwise material change summary",
            "change_reason": "empty for unchanged; otherwise clinical reason",
            "basis_review_thread_ids": [],
        }
    ],
    "removed_activities": [
        {
            "source_activity_id": "exact removed source activity ID",
            "reason": "clinical reason for removal",
            "basis_review_thread_ids": [],
        }
    ],
}


def build_output_schema(
    revision_input: MDTRouteAgentRevisionInput,
) -> StrictJSONSchema:
    """Bind one full replacement to the reviser's own route-local evidence."""

    revision_input.validate()
    payload = revision_input.to_dict()
    context = payload["reviser_context"]
    revision = payload["revision_input"]
    route = revision["pathway_route"]
    route_id = str(revision["route_id"])
    route_step_need_ids = {
        route_id: {
            str(step["step_id"]): [str(need["need_id"]) for need in step["care_needs"]]
            for step in route["steps"]
        }
    }
    allowed_activity_types = [
        str(item) for item in context["agent_profile"]["allowed_activity_types"]
    ]
    generation_schema = build_generation_output_schema(
        route_step_need_ids=route_step_need_ids,
        allowed_activity_types=allowed_activity_types,
    ).schema

    source_activity_ids = [
        str(item["activity_id"]) for item in revision["original_activities"]
    ]
    thread_ids = _review_thread_ids(revision["review_threads"])

    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    properties["service_disposition"]["properties"]["decision"] = string_schema(
        "Final disposition of this service on this route",
        enum=["retain", "remove"],
    )
    properties["activities"] = {
        "type": "array",
        "description": (
            "Complete replacement activities for a retained service; empty only "
            "when the service disposition is remove"
        ),
        "items": deepcopy(generation_schema["properties"]["activities"]["items"]),
    }

    change_records = properties["activity_change_records"]
    change = change_records["items"]["properties"]
    change["output_activity_position"] = {
        "type": "integer",
        "minimum": 1,
        "description": "One-based position of the corresponding output activity",
    }
    change["source_activity_id"] = string_schema(
        "Exact source ID for retained work, or empty for a newly added activity",
        enum=["", *source_activity_ids],
    )
    change["basis_review_thread_ids"] = string_array_schema(
        "Distinct exact supplied review threads that justify a material change; "
        "include each thread ID at most once",
        enum=thread_ids,
    )

    removed = properties["removed_activities"]["items"]["properties"]
    removed["source_activity_id"] = string_schema(
        "Exact source activity deliberately removed from the replacement",
        enum=source_activity_ids,
    )
    removed["basis_review_thread_ids"] = string_array_schema(
        "Distinct exact supplied review threads that justify removal; include each "
        "thread ID at most once",
        enum=thread_ids,
    )
    return StrictJSONSchema(
        name="clinical_agent_mdt_peer_revision",
        description=(
            "One ClinicalAgent's complete post-review replacement for one service "
            "within one independent route"
        ),
        schema=schema,
    )


def _review_thread_ids(review_threads: JsonDict) -> list[str]:
    result = [str(review_threads["service_review_thread"]["thread_id"])]
    result.extend(
        str(item["thread_id"]) for item in review_threads["activity_review_threads"]
    )
    result.extend(
        str(item["thread_id"])
        for item in review_threads["assigned_coverage_gap_threads"]
    )
    if len(result) != len(set(result)):
        raise ValueError("Revision input contains duplicate review thread IDs")
    return result


__all__ = ["REQUIRED_OUTPUT", "build_output_schema"]
