"""Strict model-facing output contract for ClinicalAgent activity generation."""

from __future__ import annotations

from copy import deepcopy

from pathway_agent.clinical_plan.domain.treatment.detail_families import (
    ACTIVITY_TYPES_BY_DETAIL_FAMILY,
    detail_family_for_activity,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    CLINICAL_CAPABILITIES,
    CLINICAL_SETTINGS,
    CLINICAL_TIMING_URGENCIES,
    TreatmentActivityType,
)
from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.llm.structured_outputs import (
    strict_schema_from_example,
    string_array_schema,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

ACTIVITY_DETAIL_CONTRACTS: JsonDict = {
    "investigation": {
        "test_or_specimen": "specific investigation, result or specimen",
        "urgency": "clinical urgency",
        "result_action": "how the result will inform the next clinical action",
    },
    "medication": {
        "therapeutic_intent": "patient-specific treatment intent",
        "medicine_or_class": "supplied medicine or clinically justified class",
        "timing_window": "clinical timing",
        "adjustment_or_stop_rules": [],
    },
    "monitoring": {
        "parameters": [],
        "frequency": "monitoring frequency",
        "duration": "monitoring duration or review window",
        "targets": [],
    },
    "procedure": {
        "indication": "patient-specific indication",
        "approach": "clinically appropriate approach without invented local detail",
        "contingencies": [],
    },
    "nursing_care": {
        "care_components": [],
        "frequency": "delivery frequency",
        "handover_requirements": [],
    },
    "fluid_nutrition": {
        "indication": "patient-specific indication",
        "strategy": "clinical strategy without an invented exact order",
        "targets": [],
        "review_conditions": [],
    },
    "discharge_follow_up": {
        "readiness_criteria": [],
        "education_items": [],
        "follow_up_actions": [],
        "safety_netting": [],
    },
    "generic": {
        "description": "type-specific clinical detail",
    },
}


REQUIRED_OUTPUT: JsonDict = {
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
                    "responsibility_name": (
                        "one concrete responsibility within this activity"
                    ),
                    "responsible_personnel": ["specific professional or staff role"],
                }
            ],
            "clinical_timing": {
                "urgency": "time_critical, urgent, routine, flexible or unspecified",
                "clinical_window": (
                    "clinically meaningful timing requirement; empty when unspecified"
                ),
                "timing_rationale": ("why the timing matters; empty when unspecified"),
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
}


def build_output_schema(
    *,
    route_step_need_ids: dict[str, dict[str, list[str]]],
    allowed_activity_types: list[str],
) -> StrictJSONSchema:
    if not route_step_need_ids or any(
        not steps for steps in route_step_need_ids.values()
    ):
        raise ValueError("ClinicalAgent output schema requires assigned route steps")
    if not allowed_activity_types:
        raise ValueError("ClinicalAgent output schema requires allowed activity types")

    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    activities = properties["activities"]
    activities["minItems"] = 1
    activity = activities["items"]["properties"]
    activity["pathway_mapping"] = _pathway_mapping_schema(route_step_need_ids)
    activity["activity_type"] = string_schema(
        "Activity type allowed by the selected Registry profile",
        enum=allowed_activity_types,
    )
    activity["responsibilities"] = _responsibilities_schema()
    activity["clinical_timing"] = _clinical_timing_schema()
    delivery = activity["delivery_requirements"]["properties"]
    delivery["clinical_setting"] = string_schema(enum=list(CLINICAL_SETTINGS))
    delivery["required_capabilities"] = string_array_schema(
        "Controlled clinical capabilities required by the resource layer",
        enum=list(CLINICAL_CAPABILITIES),
    )
    activity["completion_and_safety"]["properties"]["completion_criteria"][
        "minItems"
    ] = 1
    activities["items"] = _activity_item_schema(
        activities["items"],
        allowed_activity_types=allowed_activity_types,
    )
    return StrictJSONSchema(
        name="clinical_activities",
        description=(
            "Lean activity-only output for one Registry ClinicalAgent service "
            "assignment within one independent route"
        ),
        schema=schema,
    )


def _pathway_mapping_schema(
    route_step_need_ids: dict[str, dict[str, list[str]]],
) -> JsonDict:
    """Constrain every mapping to a real route/step pair from the assignment."""

    branches: list[JsonDict] = []
    for route_id, steps in route_step_need_ids.items():
        for step_id, care_need_ids in steps.items():
            branch = strict_schema_from_example(
                {
                    "route_id": route_id,
                    "step_id": step_id,
                    "care_need_ids": [],
                }
            )
            properties = branch["properties"]
            properties["route_id"] = string_schema(
                "Exact assigned route ID", enum=[route_id]
            )
            properties["step_id"] = string_schema(
                "Exact step ID within that route", enum=[step_id]
            )
            properties["care_need_ids"] = string_array_schema(
                "Optional exact care-need mappings from this route step",
                enum=care_need_ids,
            )
            branches.append(branch)
    return {
        "description": "Exact assigned route/step mapping",
        "anyOf": branches,
    }


def _activity_item_schema(
    base_activity_schema: JsonDict,
    *,
    allowed_activity_types: list[str],
) -> JsonDict:
    """Bind each allowed activity type to its sole model-facing detail structure."""

    grouped_allowed_types: dict[str, list[str]] = {
        detail_family: [] for detail_family in ACTIVITY_DETAIL_CONTRACTS
    }
    for value in allowed_activity_types:
        try:
            activity_type = TreatmentActivityType(value)
        except ValueError as exc:
            raise ValueError(
                f"Unknown ClinicalAgent allowed activity type: {value}"
            ) from exc
        grouped_allowed_types[detail_family_for_activity(activity_type)].append(
            activity_type.value
        )

    branches: list[JsonDict] = []
    for detail_family in ACTIVITY_TYPES_BY_DETAIL_FAMILY:
        family_activity_types = grouped_allowed_types[detail_family]
        if not family_activity_types:
            continue
        branch = deepcopy(base_activity_schema)
        properties = branch["properties"]
        properties["activity_type"] = string_schema(
            f"Registry activity type using {detail_family} detail fields",
            enum=family_activity_types,
        )
        properties["detail"] = _detail_schema(detail_family)
        branches.append(branch)
    return {
        "description": (
            "One activity whose controlled activity_type determines its detail fields"
        ),
        "anyOf": branches,
    }


def _responsibilities_schema() -> JsonDict:
    item = strict_schema_from_example(
        {
            "responsibility_name": "one concrete responsibility",
            "responsible_personnel": ["specific professional or staff role"],
        }
    )
    item["properties"]["responsible_personnel"] = string_array_schema(
        "Specific professional or staff roles required for this responsibility",
        min_items=1,
    )
    return {
        "type": "array",
        "description": (
            "Responsibilities that form one coherent clinical activity; split work "
            "into separate activities when owner, timing or completion differs"
        ),
        "items": item,
        "minItems": 1,
    }


def _clinical_timing_schema() -> JsonDict:
    """Make urgency, clinical window and rationale one consistent choice."""

    unspecified = strict_schema_from_example(
        {
            "urgency": "unspecified",
            "clinical_window": "",
            "timing_rationale": "",
        }
    )
    unspecified_properties = unspecified["properties"]
    unspecified_properties["urgency"] = string_schema(
        "No defensible clinical timing requirement is established",
        enum=["unspecified"],
    )
    unspecified_properties["clinical_window"] = string_schema(
        "Must be empty when urgency is unspecified",
        enum=[""],
    )
    unspecified_properties["timing_rationale"] = string_schema(
        "Must be empty when urgency is unspecified",
        enum=[""],
    )

    specified = strict_schema_from_example(
        {
            "urgency": "urgent",
            "clinical_window": "clinically meaningful timing window",
            "timing_rationale": "why this timing matters clinically",
        }
    )
    specified_properties = specified["properties"]
    specified_properties["urgency"] = string_schema(
        "Clinical urgency intrinsic to this activity",
        enum=[
            value
            for value in CLINICAL_TIMING_URGENCIES
            if value != "unspecified"
        ],
    )
    specified_properties["clinical_window"] = _non_blank_string_schema(
        "Clinically meaningful timing window intrinsic to this activity"
    )
    specified_properties["timing_rationale"] = _non_blank_string_schema(
        "Why this timing matters clinically"
    )
    return {
        "description": (
            "Either unspecified timing with empty supporting fields, or a specified "
            "urgency with a non-blank clinical window and timing rationale"
        ),
        "anyOf": [unspecified, specified],
    }


def _non_blank_string_schema(description: str) -> JsonDict:
    schema = string_schema(description)
    schema["pattern"] = r"\S"
    return schema


def _detail_schema(detail_family: str) -> JsonDict:
    schema = strict_schema_from_example(ACTIVITY_DETAIL_CONTRACTS[detail_family])
    schema["description"] = (
        f"{detail_family} clinical detail; detail_type is derived by the application"
    )
    if detail_family == "monitoring":
        schema["properties"]["parameters"]["minItems"] = 1
    elif detail_family == "nursing_care":
        schema["properties"]["care_components"]["minItems"] = 1
    return schema


__all__ = [
    "ACTIVITY_DETAIL_CONTRACTS",
    "REQUIRED_OUTPUT",
    "build_output_schema",
]
