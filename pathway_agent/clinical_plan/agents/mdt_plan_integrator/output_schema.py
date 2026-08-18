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
    ACTIVITY_FLOW_RELATIONS,
    FIELD_CHANGE_OPERATIONS,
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
        "text": "concise final-activity and overall clinical-flow summary",
    },
    "activity_decisions": [
        {
            "integration_action": "retained",
            "activity_id": "exact canonical revised activity ID",
        }
    ],
    "activity_flow": {
        "edges": [],
        "parallel_groups": [],
    },
    "unresolved_integration_issues": [],
}


def build_output_schema(
    integration_input: MDTRouteIntegrationInput,
) -> StrictJSONSchema:
    integration_input.validate()
    candidate_ids = [item.activity_id for item in integration_input.revised_activities]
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
    properties["route_plan_summary"]["properties"]["text"] = _non_blank_string_schema(
        "Two to four source-grounded sentences covering the route entry, major "
        "required progression, meaningful parallel work, conditional branches and "
        "rejoins, and terminal activities without repeating an ID list"
    )
    add_string_enum_definition(schema, "candidate_activity_id", candidate_ids)
    add_string_enum_definition(
        schema,
        "care_need_id",
        list(integration_input.route.care_need_ids),
    )

    properties["activity_decisions"] = _activity_decisions_schema(
        generation_activity_item
    )

    flow = properties["activity_flow"]["properties"]
    flow["edges"] = _activity_edges_schema()
    flow["parallel_groups"] = _parallel_groups_schema()
    properties["unresolved_integration_issues"] = _issues_schema()
    return StrictJSONSchema(
        name="route_mdt_activity_integration",
        description=(
            "Final revised-activity integration and clinical flow for exactly one route"
        ),
        schema=schema,
    )


def _activity_decisions_schema(generation_activity_item: JsonDict) -> JsonDict:
    retained = {
        "type": "object",
        "properties": {
            "integration_action": string_schema(enum=["retained"]),
            "activity_id": schema_ref("candidate_activity_id"),
        },
        "required": ["integration_action", "activity_id"],
        "additionalProperties": False,
    }
    select_canonical = {
        "type": "object",
        "properties": {
            "integration_action": string_schema(enum=["select_canonical"]),
            "activity_id": schema_ref("candidate_activity_id"),
            "source_activity_ids": ref_array_schema(
                "candidate_activity_id", min_items=2
            ),
            "decision_reason": string_schema(
                "Why these sources are duplicates and this canonical source wins"
            ),
        },
        "required": [
            "integration_action",
            "activity_id",
            "source_activity_ids",
            "decision_reason",
        ],
        "additionalProperties": False,
    }
    consolidate = {
        "type": "object",
        "properties": {
            "integration_action": string_schema(enum=["consolidate_duplicates"]),
            "activity_id": schema_ref("candidate_activity_id"),
            "source_activity_ids": ref_array_schema(
                "candidate_activity_id", min_items=2
            ),
            "decision_reason": string_schema(
                "Why these sources are true duplicates and require consolidation"
            ),
            "field_changes": _field_changes_schema(),
            "activity": generation_activity_item,
        },
        "required": [
            "integration_action",
            "activity_id",
            "source_activity_ids",
            "decision_reason",
            "field_changes",
            "activity",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "array",
        "items": {"anyOf": [retained, select_canonical, consolidate]},
        "minItems": 1,
        "description": (
            "One decision per final canonical activity. retained emits only its ID; "
            "select_canonical emits IDs and its reason; only "
            "consolidate_duplicates emits changed clinical activity content"
        ),
    }


def _field_changes_schema() -> JsonDict:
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
    return {"type": "array", "items": field_change, "minItems": 1}


def _activity_edges_schema() -> JsonDict:
    def edge_variant(relation: str, condition: JsonDict) -> JsonDict:
        return {
            "type": "object",
            "properties": {
                "from_activity_id": schema_ref("candidate_activity_id"),
                "to_activity_id": schema_ref("candidate_activity_id"),
                "relation": string_schema(enum=[relation]),
                "condition": condition,
                "reason": _non_blank_string_schema(
                    "Why this directed activity relationship is clinically justified"
                ),
            },
            "required": [
                "from_activity_id",
                "to_activity_id",
                "relation",
                "condition",
                "reason",
            ],
            "additionalProperties": False,
        }

    required_condition = string_schema(
        "Required relationships carry no condition",
        enum=[""],
    )
    conditional_condition = _non_blank_string_schema(
        "Exact source-grounded condition under which this path applies"
    )
    return {
        "type": "array",
        "items": {
            "anyOf": [
                edge_variant(ACTIVITY_FLOW_RELATIONS[0], required_condition),
                edge_variant(ACTIVITY_FLOW_RELATIONS[1], conditional_condition),
            ]
        },
        "description": (
            "Source-grounded directed ordering relationships. required_before is a "
            "hard prerequisite; conditional_before is a possible path only when its "
            "condition applies"
        ),
    }


def _parallel_groups_schema() -> JsonDict:
    return object_array_schema(
        {
            "activity_ids": ref_array_schema("candidate_activity_id", min_items=2),
            "reason": string_schema(
                "Why these activities can safely overlap without a required order"
            ),
        },
        description=(
            "Explicit overlap authorisations; absence of a dependency alone does not "
            "authorise parallel execution"
        ),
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


def _non_blank_string_schema(description: str) -> JsonDict:
    schema = string_schema(description)
    schema["pattern"] = r"\S"
    return schema


__all__ = [
    "INTEGRATION_FIELD_PATHS",
    "REQUIRED_OUTPUT",
    "build_output_schema",
]
