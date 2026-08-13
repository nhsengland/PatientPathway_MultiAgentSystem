"""Strict route-level output contract for MDTPlanIntegratorAgent."""

from __future__ import annotations

from copy import deepcopy

from pathway_agent.clinical_plan.agents.clinical_agent.generation.output_schema import (
    build_output_schema as build_generation_output_schema,
)
from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
)
from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    CROSS_STEP_RELATIONSHIPS,
    EXECUTION_RELATIONSHIPS,
    FIELD_CHANGE_OPERATIONS,
    FLOW_RELATIONS,
    FLOW_STRENGTHS,
    INTEGRATION_ISSUE_SEVERITIES,
    INTEGRATION_ISSUE_TYPES,
)
from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    object_array_schema,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

INTEGRATION_FIELD_PATHS = (
    "pathway_mapping.care_need_ids",
    "activity_name",
    "clinical_rationale",
    "responsibilities",
    "clinical_timing",
    "delivery_requirements",
    "completion_and_safety",
    "detail",
)

REQUIRED_OUTPUT: JsonDict = {
    "route_plan_summary": {
        "text": "concise route-level integration summary",
        "source_activity_ids": ["exact final activity IDs"],
    },
    "final_activities": [
        {
            "activity_id": "exact canonical revised activity ID",
            "source_activity_ids": ["exact revised activity IDs"],
            "activity": {
                "pathway_mapping": {
                    "route_id": "exact route ID",
                    "step_id": "exact route step ID",
                    "care_need_ids": [],
                },
                "activity_name": "one concrete clinical action",
                "activity_type": "controlled activity type",
                "clinical_rationale": "patient-specific rationale",
                "responsibilities": [
                    {
                        "responsibility_name": "one concrete responsibility",
                        "responsible_personnel": ["professional role"],
                    }
                ],
                "clinical_timing": {
                    "urgency": "urgency",
                    "clinical_window": "clinical timing window",
                },
                "delivery_requirements": {
                    "clinical_setting": "controlled clinical setting",
                    "required_capabilities": [],
                },
                "completion_and_safety": {
                    "completion_criteria": [],
                    "monitoring": [],
                    "escalation_criteria": [],
                },
                "detail": {"description": "activity-type-specific detail"},
            },
        }
    ],
    "integration_changes": [],
    "clinical_flow": {
        "flow_steps": [
            {
                "step_number": 1,
                "route_step_id": "exact route step ID",
                "step_name": "clinician-readable flow step name",
                "activity_groups": [
                    {
                        "execution_relationship": "single",
                        "activity_ids": ["exact final activity IDs"],
                        "parallelism_reason": "empty for single; reason for parallel",
                    }
                ],
                "entry_relations": [],
                "ordering_reason": "why these activities occupy this flow position",
            }
        ],
        "cross_step_parallel_groups": [],
        "ordering_summary": {
            "text": "summary of clinical sequencing and parallelism",
            "source_activity_ids": ["exact final activity IDs"],
        },
    },
    "unresolved_integration_issues": [],
}


def build_output_schema(
    integration_input: MDTRouteIntegrationInput,
) -> StrictJSONSchema:
    integration_input.validate()
    candidate_ids = [
        item.activity_id for item in integration_input.revised_activities
    ]
    step_need_ids = {
        integration_input.route_id: {
            step.step_id: [need.need_id for need in step.care_needs]
            for step in integration_input.route.steps
        }
    }
    allowed_activity_types = sorted(
        {
            value
            for agent in integration_input.route_agents
            for value in agent["agent_profile"]["allowed_activity_types"]
        }
    )
    generation_schema = build_generation_output_schema(
        route_step_need_ids=step_need_ids,
        allowed_activity_types=allowed_activity_types,
    )
    generation_activity_item = deepcopy(
        generation_schema.schema["properties"]["activities"]["items"]
    )

    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    add_string_enum_definition(schema, "candidate_activity_id", candidate_ids)
    add_string_enum_definition(
        schema,
        "route_step_id",
        [step.step_id for step in integration_input.route.steps],
    )
    add_string_enum_definition(
        schema,
        "care_need_id",
        list(integration_input.route.care_need_ids),
    )

    summary = properties["route_plan_summary"]["properties"]
    summary["source_activity_ids"] = ref_array_schema(
        "candidate_activity_id", min_items=1
    )

    final_item = properties["final_activities"]["items"]
    final_item["properties"]["activity_id"] = schema_ref(
        "candidate_activity_id"
    )
    final_item["properties"]["source_activity_ids"] = ref_array_schema(
        "candidate_activity_id", min_items=1
    )
    final_item["properties"]["activity"] = generation_activity_item
    properties["final_activities"]["description"] = (
        "Final route activities with exactly one entry per activity_id; do not repeat "
        "an activity_id"
    )
    properties["final_activities"]["minItems"] = 1

    properties["integration_changes"] = _integration_changes_schema()
    flow = properties["clinical_flow"]["properties"]
    flow["flow_steps"] = _flow_steps_schema()
    flow["cross_step_parallel_groups"] = _cross_step_parallel_schema()
    flow["ordering_summary"]["properties"]["source_activity_ids"] = (
        ref_array_schema("candidate_activity_id", min_items=1)
    )
    properties["unresolved_integration_issues"] = _issues_schema()
    return StrictJSONSchema(
        name="route_mdt_activity_integration",
        description=(
            "Final revised-activity integration and clinical flow for exactly one route"
        ),
        schema=schema,
    )


def _integration_changes_schema() -> JsonDict:
    field_change = {
        "type": "object",
        "properties": {
            "field_path": string_schema(enum=INTEGRATION_FIELD_PATHS),
            "operation": string_schema(enum=FIELD_CHANGE_OPERATIONS),
            "source_activity_ids": ref_array_schema(
                "candidate_activity_id", min_items=1
            ),
            "reason": string_schema("Source-grounded reason for this field change"),
        },
        "required": [
            "field_path",
            "operation",
            "source_activity_ids",
            "reason",
        ],
        "additionalProperties": False,
    }
    return object_array_schema(
        {
            "decision": string_schema(
                enum=["select_canonical", "consolidate_duplicates"]
            ),
            "canonical_activity_id": schema_ref("candidate_activity_id"),
            "source_activity_ids": ref_array_schema(
                "candidate_activity_id", min_items=2
            ),
            "suppressed_activity_ids": ref_array_schema(
                "candidate_activity_id", min_items=1
            ),
            "change_summary": string_schema("Concise integration change summary"),
            "decision_reason": string_schema(
                "Why these sources are true duplicates and this canonical source wins"
            ),
            "field_changes": {"type": "array", "items": field_change},
        },
        description="Only actual duplicate selection or consolidation decisions",
    )


def _flow_steps_schema() -> JsonDict:
    group = {
        "type": "object",
        "properties": {
            "execution_relationship": string_schema(
                enum=EXECUTION_RELATIONSHIPS
            ),
            "activity_ids": ref_array_schema(
                "candidate_activity_id", min_items=1
            ),
            "parallelism_reason": string_schema(
                "Empty for single; explicit clinical reason for parallel work"
            ),
        },
        "required": [
            "execution_relationship",
            "activity_ids",
            "parallelism_reason",
        ],
        "additionalProperties": False,
    }
    entry = {
        "type": "object",
        "properties": {
            "predecessor_activity_id": schema_ref("candidate_activity_id"),
            "successor_activity_ids": ref_array_schema(
                "candidate_activity_id", min_items=1
            ),
            "relation": string_schema(enum=FLOW_RELATIONS),
            "strength": string_schema(enum=FLOW_STRENGTHS),
            "reason": string_schema("Clinical dependency or readiness reason"),
        },
        "required": [
            "predecessor_activity_id",
            "successor_activity_ids",
            "relation",
            "strength",
            "reason",
        ],
        "additionalProperties": False,
    }
    return object_array_schema(
        {
            "step_number": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Consecutive route-local flow position starting at 1; position "
                    "1 is the entry step and has no entry relations"
                ),
            },
            "route_step_id": schema_ref("route_step_id"),
            "step_name": string_schema("Clinician-readable flow step name"),
            "activity_groups": {
                "type": "array",
                "items": group,
                "minItems": 1,
            },
            "entry_relations": {
                "type": "array",
                "description": (
                    "Must be empty when step_number is 1. When step_number is "
                    "greater than 1, must contain explicit entry relations whose "
                    "successor_activity_ids collectively cover every activity in "
                    "this flow step"
                ),
                "items": entry,
            },
            "ordering_reason": string_schema(
                "Why this flow position follows the preceding work"
            ),
        },
        min_items=1,
    )


def _cross_step_parallel_schema() -> JsonDict:
    return object_array_schema(
        {
            "activity_ids": ref_array_schema(
                "candidate_activity_id", min_items=2
            ),
            "relationship": string_schema(enum=CROSS_STEP_RELATIONSHIPS),
            "reason": string_schema(
                "Why background work can overlap activities in later flow steps"
            ),
        }
    )


def _issues_schema() -> JsonDict:
    return object_array_schema(
        {
            "issue_type": string_schema(enum=INTEGRATION_ISSUE_TYPES),
            "severity": string_schema(enum=INTEGRATION_ISSUE_SEVERITIES),
            "activity_ids": ref_array_schema("candidate_activity_id"),
            "care_need_ids": ref_array_schema("care_need_id"),
            "description": string_schema("Source-grounded unresolved issue"),
            "recommended_action": string_schema(
                "Bounded clinician or revision action; not a new clinical activity"
            ),
        }
    )


__all__ = [
    "INTEGRATION_FIELD_PATHS",
    "REQUIRED_OUTPUT",
    "build_output_schema",
]
