"""Strict route-aware output contract for PathwayCoverageAuditAgent."""

from __future__ import annotations

from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

REQUIRED_OUTPUT: JsonDict = {
    "review_summary": "concise global route, service and activity coverage review",
    "audit_status": "passed or correction_required",
    "route_service_assessments": [
        {
            "route_id": "exact pathway route ID",
            "assessment_status": "complete, incomplete, over_selected or conditional",
            "service_ids": [],
            "agent_ids": [],
            "reason": "patient-specific assessment",
        }
    ],
    "agent_contribution_assessments": [
        {
            "agent_id": "exact selected agent ID",
            "service_ids": [],
            "assessment_status": "complete, incomplete, unsafe or review",
            "covered_route_ids": [],
            "missing_route_ids": [],
            "reason": "route and care-need coverage assessment",
        }
    ],
    "findings": [
        {
            "finding_id": "stable finding ID",
            "category": "route_gap, service_gap, service_overselection, activity_gap, activity_overreach, ownership_gap, status_mismatch or safety_issue",
            "severity": "blocking, warning or review",
            "target_stage": "service_identification, clinical_agent or clinician_review",
            "target_agent_ids": [],
            "affected_service_ids": [],
            "care_need_ids": [],
            "patient_evidence": "specific supplied evidence",
            "review_rule": "explicit route, registry, ownership or safety contract",
            "required_correction": "bounded correction request",
        }
    ],
    "clinician_review_items": [],
}


def build_output_schema(
    *,
    route_ids: set[str],
    service_ids: set[str],
    agent_ids: set[str],
    care_need_ids: set[str],
) -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    add_string_enum_definition(schema, "route_id", sorted(route_ids))
    add_string_enum_definition(schema, "service_id", sorted(service_ids))
    add_string_enum_definition(schema, "agent_id", sorted(agent_ids))
    add_string_enum_definition(schema, "care_need_id", sorted(care_need_ids))

    properties["audit_status"] = string_schema(enum=["passed", "correction_required"])
    properties["route_service_assessments"]["minItems"] = len(route_ids)
    properties["route_service_assessments"]["maxItems"] = len(route_ids)
    service_properties = properties["route_service_assessments"]["items"]["properties"]
    service_properties["route_id"] = schema_ref("route_id")
    service_properties["assessment_status"] = string_schema(
        enum=["complete", "incomplete", "over_selected", "conditional"]
    )
    service_properties["service_ids"] = ref_array_schema(
        "service_id", "Exact selected service IDs"
    )
    service_properties["agent_ids"] = ref_array_schema(
        "agent_id", "Exact selected agent IDs"
    )

    properties["agent_contribution_assessments"]["minItems"] = len(agent_ids)
    properties["agent_contribution_assessments"]["maxItems"] = len(agent_ids)
    agent_properties = properties["agent_contribution_assessments"]["items"][
        "properties"
    ]
    agent_properties["agent_id"] = schema_ref("agent_id")
    agent_properties["service_ids"] = ref_array_schema(
        "service_id", "Exact selected service IDs"
    )
    agent_properties["assessment_status"] = string_schema(
        enum=["complete", "incomplete", "unsafe", "review"]
    )
    agent_properties["covered_route_ids"] = ref_array_schema(
        "route_id", "Exact routes covered by this contribution"
    )
    agent_properties["missing_route_ids"] = ref_array_schema(
        "route_id", "Exact assigned routes not adequately covered"
    )

    finding = properties["findings"]["items"]["properties"]
    finding["category"] = string_schema(
        enum=[
            "route_gap",
            "service_gap",
            "service_overselection",
            "activity_gap",
            "activity_overreach",
            "ownership_gap",
            "status_mismatch",
            "safety_issue",
        ]
    )
    finding["severity"] = string_schema(enum=["blocking", "warning", "review"])
    finding["target_stage"] = string_schema(
        enum=[
            "service_identification",
            "clinical_agent",
            "clinician_review",
        ]
    )
    finding["target_agent_ids"] = ref_array_schema(
        "agent_id", "Exact selected agents targeted for correction"
    )
    finding["affected_service_ids"] = ref_array_schema(
        "service_id", "Exact selected services affected"
    )
    finding["care_need_ids"] = ref_array_schema(
        "care_need_id", "Exact affected pathway care needs"
    )
    return StrictJSONSchema(
        name="route_pathway_coverage_audit",
        description="Route-aware service and Clinical Agent coverage audit",
        schema=schema,
    )


__all__ = ["REQUIRED_OUTPUT", "build_output_schema"]
