"""Strict output contracts for two-stage route-level service identification."""

from __future__ import annotations

from pathway_agent.clinical_plan.domain.pathway.schemas import PathwayRoute
from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

GROUP_REQUIRED_OUTPUT: JsonDict = {
    "route_id": "exact supplied route ID",
    "selected_groups": [
        {
            "group_id": "exact eligible service-group ID",
            "selection_reason": (
                "concise patient-and-route-grounded reason this group may contain "
                "a required or conditional service"
            ),
        }
    ],
}


SERVICE_REQUIRED_OUTPUT: JsonDict = {
    "route_id": "exact supplied route ID",
    "selected_services": [
        {
            "code": (
                "exact candidate service code; return this code at most once and "
                "consolidate all of its route contributions in this object"
            ),
            "title": "exact title paired with the candidate service code",
            "team_role": "lead, core or supporting",
            "priority": "critical, urgent or routine",
            "involvement_status": "required or conditional",
            "activation_condition": (
                "empty for required; exact service-local trigger for conditional "
                "after the supplied route is active"
            ),
            "supports_need_ids": [
                "de-duplicated union of care need IDs this service supports across "
                "the complete route"
            ],
            "responsibility": "concise complete route-level service responsibility",
            "selection_reason": (
                "why this exact registry service matches the route and its needs"
            ),
        }
    ],
}


def build_group_output_schema(
    groups: list[JsonDict],
    route: PathwayRoute,
) -> StrictJSONSchema:
    """Build the strict phase-1 schema from population-eligible groups."""

    schema = strict_schema_from_example(GROUP_REQUIRED_OUTPUT)
    properties = schema["properties"]
    group_ids = _distinct_required(groups, "group_id", "eligible service groups")

    add_string_enum_definition(schema, "route_id", [route.route_id])
    add_string_enum_definition(schema, "group_id", group_ids)

    properties["route_id"] = schema_ref("route_id")
    properties["selected_groups"]["minItems"] = 1
    properties["selected_groups"]["maxItems"] = len(group_ids)
    selected_group = properties["selected_groups"]["items"]["properties"]
    selected_group["group_id"] = schema_ref("group_id")

    return StrictJSONSchema(
        name="route_service_group_selection",
        description=(
            "Select population-eligible service groups that may contain services "
            "needed for one complete predicted treatment route"
        ),
        schema=schema,
    )


def build_service_output_schema(
    services: list[JsonDict],
    route: PathwayRoute,
) -> StrictJSONSchema:
    """Build the strict phase-2 schema from services in selected groups."""

    schema = strict_schema_from_example(SERVICE_REQUIRED_OUTPUT)
    properties = schema["properties"]
    need_ids = list(route.care_need_ids)
    service_codes = _distinct_required(services, "code", "candidate services")
    service_titles = _distinct_required(services, "title", "candidate services")

    add_string_enum_definition(schema, "route_id", [route.route_id])
    add_string_enum_definition(schema, "care_need_id", need_ids)
    add_string_enum_definition(schema, "service_code", service_codes)
    add_string_enum_definition(schema, "service_title", service_titles)

    properties["route_id"] = schema_ref("route_id")
    properties["selected_services"]["minItems"] = 1
    properties["selected_services"]["maxItems"] = len(service_codes)
    properties["selected_services"]["description"] = (
        "Canonical route roster with at most one object per candidate service code; "
        "combine every contribution from the same service into that one object"
    )
    service = properties["selected_services"]["items"]["properties"]
    service["code"] = schema_ref("service_code")
    service["title"] = schema_ref("service_title")
    service["team_role"] = string_schema(enum=["lead", "core", "supporting"])
    service["priority"] = string_schema(enum=["critical", "urgent", "routine"])
    service["involvement_status"] = string_schema(enum=["required", "conditional"])
    service["supports_need_ids"] = ref_array_schema(
        "care_need_id",
        (
            "Existing care needs accurately supported by this service; may be empty "
            "for a valid route-level contribution"
        ),
    )
    return StrictJSONSchema(
        name="route_service_selection",
        description=(
            "Perform comprehensive route-wide service discovery and allocate accurate "
            "care-need support without selecting agents"
        ),
        schema=schema,
    )


def _distinct_required(
    rows: list[JsonDict],
    field_name: str,
    collection_name: str,
) -> list[str]:
    values = [str(row.get(field_name) or "").strip() for row in rows]
    if not values or any(not value for value in values):
        raise ValueError(f"{collection_name} require non-empty {field_name} values")
    return list(dict.fromkeys(values))


# Compatibility aliases for callers migrating from the former one-stage contract.
REQUIRED_OUTPUT = SERVICE_REQUIRED_OUTPUT
build_output_schema = build_service_output_schema


__all__ = [
    "GROUP_REQUIRED_OUTPUT",
    "REQUIRED_OUTPUT",
    "SERVICE_REQUIRED_OUTPUT",
    "build_group_output_schema",
    "build_output_schema",
    "build_service_output_schema",
]
