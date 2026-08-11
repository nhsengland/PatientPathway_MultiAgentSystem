"""Structured output contract for MDTPlanIntegratorAgent."""

from __future__ import annotations

from pathway_agent.shared.llm.client import (
    StrictJSONSchema,
)
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    object_array_schema,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

REQUIRED_OUTPUT: JsonDict = {
    "patient_summary": "concise case summary",
    "mdt_summary": "how the MDT contributions combine",
    "included_activity_ids": ["exact candidate activity IDs"],
    "treatment_paths": [
        {
            "path_id": "stable path ID",
            "path_name": "path name",
            "when_to_use": "patient-specific indication or condition",
            "path_status": "active or conditional",
            "activation_condition": "empty for active; exact trigger for conditional",
            "activity_ids": ["exact included activity IDs for this path"],
            "advantages": [],
            "tradeoffs_or_limitations": [],
            "clinician_review_items": [],
        }
    ],
    "duplicate_activities": [],
    "primary_treatment_plan": [
        {
            "text": "concise action",
            "source_activity_ids": ["exact included activity IDs"],
        }
    ],
    "monitoring_and_escalation": [
        {
            "text": "concise monitoring/escalation action",
            "source_activity_ids": ["exact included activity IDs"],
        }
    ],
    "post_treatment_or_follow_up_plan": [
        {
            "text": "concise recovery/follow-up action",
            "source_activity_ids": ["exact included activity IDs"],
        }
    ],
    "clinician_review_items": [],
    "conflict_summaries": [],
}


def _build_output_schema(
    *,
    candidate_activity_ids: list[str],
    selected_agent_ids: list[str],
) -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    add_string_enum_definition(
        schema,
        "candidate_activity_id",
        candidate_activity_ids,
    )
    add_string_enum_definition(schema, "selected_agent_id", selected_agent_ids)

    properties["included_activity_ids"] = ref_array_schema(
        "candidate_activity_id",
        "Exact candidate activity IDs selected for integration",
        min_items=1,
    )
    properties["treatment_paths"]["minItems"] = 1
    path_properties = properties["treatment_paths"]["items"]["properties"]
    path_properties["path_status"] = string_schema(enum=["active", "conditional"])
    path_properties["activity_ids"] = ref_array_schema(
        "candidate_activity_id",
        "Exact included activity IDs assigned to this treatment path",
        min_items=1,
    )

    properties["duplicate_activities"] = object_array_schema(
        {
            "duplicate_activity_id": schema_ref("candidate_activity_id"),
            "canonical_activity_id": schema_ref("candidate_activity_id"),
            "reason": string_schema("Auditable duplicate decision"),
        },
        description="Genuine duplicate activity decisions; empty when none",
    )
    properties["conflict_summaries"] = object_array_schema(
        {
            "agents_involved": ref_array_schema(
                "selected_agent_id",
                "Exact selected agent IDs involved in the conflict",
            ),
            "clinical_issue": string_schema("Patient-specific clinical conflict"),
            "recommended_resolution": string_schema(
                "Bounded recommended resolution requiring clinician review"
            ),
            "hard_safety_block": {"type": "boolean"},
            "affected_activity_ids": ref_array_schema(
                "candidate_activity_id",
                "Exact candidate activity IDs affected by the conflict",
            ),
        },
        description="Genuine clinical conflicts; empty when none",
    )

    for section_name in (
        "primary_treatment_plan",
        "monitoring_and_escalation",
        "post_treatment_or_follow_up_plan",
    ):
        narrative_properties = properties[section_name]["items"]["properties"]
        narrative_properties["source_activity_ids"] = ref_array_schema(
            "candidate_activity_id",
            "Exact included activity IDs grounding this narrative",
            min_items=1,
        )
    properties["primary_treatment_plan"]["minItems"] = 1
    return StrictJSONSchema(
        name="mdt_plan_integration",
        description="Strict output contract for MDTPlanIntegratorAgent",
        schema=schema,
    )
