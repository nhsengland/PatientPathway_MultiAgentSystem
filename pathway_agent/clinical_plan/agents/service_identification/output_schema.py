"""Structured output contract for ServiceIdentificationAgent."""

from __future__ import annotations

from collections.abc import Iterable

from pathway_agent.clinical_plan.domain.pathway.policy import (
    eligible_service_candidates,
    route_service_requirements,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    ClinicalPathwayFrame,
)
from pathway_agent.shared.llm.client import (
    StrictJSONSchema,
)
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

REQUIRED_OUTPUT: JsonDict = {
    "case_summary": "concise patient-specific service-routing summary",
    "selected_services": [
        {
            "candidate_id": "exact catalog candidate_id",
            "covers_need_ids": ["exact care need IDs"],
            "care_phases": ["future care phase"],
            "pathway_role": "primary, enabling, diagnostic, treatment, monitoring, recovery or follow-up role",
            "planned_responsibility": "concrete future responsibility",
            "trigger_evidence": "patient-state fact that makes this task necessary",
            "involvement_status": "required or conditional",
            "activation_condition": "empty when required; concrete trigger when conditional",
            "clinical_reason": "patient-specific reason",
            "severity": "patient-specific severity summary",
            "priority": "exactly critical, urgent or routine",
            "agent_assignments": [
                {
                    "agent_id": "exact mapped agent ID",
                    "owned_need_ids": ["exact subset of covers_need_ids"],
                    "accountable_need_ids": [
                        "subset for which this agent is the single accountable owner"
                    ],
                    "team_role": "lead, core or supporting",
                    "responsibility": "patient-specific accountable responsibility",
                }
            ],
        }
    ],
    "domain_coverage_assessment": [
        {
            "domain_id": "exact pathway domain ID",
            "care_need_ids": ["exact care need IDs"],
            "coverage_status": "covered, operational_owner, conditional, completed, not_applicable, information_missing or uncovered",
            "selected_service_ids": ["exact selected candidate IDs"],
            "assigned_agent_ids": ["exact assigned agent IDs"],
            "selection_rationale": "concise patient-specific auditable rationale",
        }
    ],
    "assumptions": [],
    "clinician_review_items": [],
    "coverage_gaps": [],
}


def _route_service_requirements_with_candidates(
    pathway_frame: ClinicalPathwayFrame,
    catalog: list[JsonDict],
) -> list[JsonDict]:
    """Add the exact registry choices that can satisfy each route requirement."""

    result: list[JsonDict] = []
    for requirement in route_service_requirements(pathway_frame):
        eligible, match_tier = eligible_service_candidates(
            catalog,
            str(requirement["service_capability"]),
        )
        result.append(
            {
                **requirement,
                "candidate_match_tier": match_tier,
                "eligible_candidates": [
                    {
                        "candidate_id": str(item["candidate_id"]),
                        "service_name": str(item["service_name"]),
                        "mapped_agent_ids": [
                            str(agent_id)
                            for agent_id in item.get("mapped_agent_ids", [])
                        ],
                    }
                    for item in eligible
                ],
            }
        )
    return result


def _candidate_summary(candidates: Iterable[JsonDict]) -> str:
    values = [f"{item['candidate_id']}/{item['service_name']}" for item in candidates]
    return ",".join(values) if values else "none"


def _build_output_schema(
    catalog: list[JsonDict],
    pathway_frame: ClinicalPathwayFrame,
) -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    candidate_ids = [str(item["candidate_id"]) for item in catalog]
    agent_ids = sorted(
        {str(agent_id) for item in catalog for agent_id in item["mapped_agent_ids"]}
    )
    all_need_ids = [need.need_id for need in pathway_frame.care_needs]
    active_need_ids = [need.need_id for need in pathway_frame.active_service_needs()]
    domain_ids = [item.domain_id for item in pathway_frame.pathway_domain_assessment]
    add_string_enum_definition(schema, "candidate_id", candidate_ids)
    add_string_enum_definition(schema, "agent_id", agent_ids)
    add_string_enum_definition(schema, "care_need_id", all_need_ids)
    add_string_enum_definition(schema, "active_care_need_id", active_need_ids)
    add_string_enum_definition(schema, "domain_id", domain_ids)

    properties["selected_services"]["minItems"] = 1
    service_properties = properties["selected_services"]["items"]["properties"]
    service_properties["candidate_id"] = schema_ref("candidate_id")
    service_properties["covers_need_ids"] = ref_array_schema(
        "active_care_need_id",
        "Exact active pathway care-need IDs covered by this service",
        min_items=1,
    )
    service_properties["care_phases"]["minItems"] = 1
    service_properties["pathway_role"] = string_schema(
        enum=[
            "primary",
            "enabling",
            "diagnostic",
            "treatment",
            "monitoring",
            "recovery",
            "follow-up",
        ]
    )
    service_properties["involvement_status"] = string_schema(
        enum=["required", "conditional"]
    )
    service_properties["priority"] = string_schema(
        enum=["critical", "urgent", "routine"]
    )
    service_properties["agent_assignments"]["minItems"] = 1
    assignment_properties = service_properties["agent_assignments"]["items"][
        "properties"
    ]
    assignment_properties["agent_id"] = schema_ref("agent_id")
    assignment_properties["owned_need_ids"] = ref_array_schema(
        "active_care_need_id",
        "Exact active care-need IDs contributed to by this agent",
        min_items=1,
    )
    assignment_properties["accountable_need_ids"] = ref_array_schema(
        "active_care_need_id",
        "Owned care-need IDs for which this agent is the single accountable owner",
    )
    assignment_properties["team_role"] = string_schema(
        enum=["lead", "core", "supporting"]
    )

    properties["domain_coverage_assessment"]["minItems"] = 1
    coverage_properties = properties["domain_coverage_assessment"]["items"][
        "properties"
    ]
    coverage_properties["domain_id"] = schema_ref("domain_id")
    coverage_properties["care_need_ids"] = ref_array_schema(
        "care_need_id",
        "Exact care-need IDs linked to the domain",
    )
    coverage_properties["coverage_status"] = string_schema(
        enum=[
            "covered",
            "operational_owner",
            "conditional",
            "completed",
            "not_applicable",
            "information_missing",
            "uncovered",
        ]
    )
    coverage_properties["selected_service_ids"] = ref_array_schema(
        "candidate_id",
        "Exact selected registry candidate IDs",
    )
    coverage_properties["assigned_agent_ids"] = ref_array_schema(
        "agent_id",
        "Exact assigned registry agent IDs",
    )
    properties["coverage_gaps"] = ref_array_schema(
        "active_care_need_id",
        "Exact uncovered active care-need IDs",
    )
    return StrictJSONSchema(
        name="service_identification_result",
        description="Strict output contract for ServiceIdentificationAgent",
        schema=schema,
    )
