"""Structured output contract for PathwayCoverageAuditAgent."""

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
    "review_summary": "concise global coverage and safety review",
    "audit_status": "passed or correction_required",
    "service_selection_assessment": [
        {
            "domain_id": "exact pathway domain ID",
            "assessment_status": "complete, incomplete, over_selected, conditional or not_applicable",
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
            "covered_domain_ids": [],
            "missing_domain_ids": [],
            "reason": "specialty-contract assessment",
        }
    ],
    "findings": [
        {
            "finding_id": "stable finding ID",
            "category": "pathway_need_gap, service_gap, service_overselection, activity_gap, activity_overreach, ownership_gap, status_mismatch or safety_issue",
            "severity": "blocking, warning or review",
            "target_stage": "clinical_pathway_architect, service_identification, clinical_agent or clinician_review",
            "target_agent_ids": [],
            "affected_service_ids": [],
            "care_need_ids": [],
            "patient_evidence": "specific supplied evidence",
            "review_rule": "versioned pathway/specialty/protocol rule",
            "required_correction": "bounded correction request",
        }
    ],
    "clinician_review_items": [],
}


def build_output_schema(
    *,
    domain_ids: set[str],
    service_ids: set[str],
    agent_ids: set[str],
    care_need_ids: set[str],
) -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    known_domains = sorted(domain_ids)
    known_services = sorted(service_ids)
    known_agents = sorted(agent_ids)
    known_needs = sorted(care_need_ids)
    add_string_enum_definition(schema, "domain_id", known_domains)
    add_string_enum_definition(schema, "service_id", known_services)
    add_string_enum_definition(schema, "agent_id", known_agents)
    add_string_enum_definition(schema, "care_need_id", known_needs)

    properties["audit_status"] = string_schema(enum=["passed", "correction_required"])
    properties["service_selection_assessment"]["minItems"] = 1
    service_properties = properties["service_selection_assessment"]["items"][
        "properties"
    ]
    service_properties["domain_id"] = schema_ref("domain_id")
    service_properties["assessment_status"] = string_schema(
        enum=[
            "complete",
            "incomplete",
            "over_selected",
            "conditional",
            "not_applicable",
        ]
    )
    service_properties["service_ids"] = ref_array_schema(
        "service_id",
        "Exact selected service IDs",
    )
    service_properties["agent_ids"] = ref_array_schema(
        "agent_id",
        "Exact selected agent IDs",
    )

    properties["agent_contribution_assessments"]["minItems"] = 1
    agent_properties = properties["agent_contribution_assessments"]["items"][
        "properties"
    ]
    agent_properties["agent_id"] = schema_ref("agent_id")
    agent_properties["service_ids"] = ref_array_schema(
        "service_id",
        "Exact selected service IDs",
    )
    agent_properties["assessment_status"] = string_schema(
        enum=["complete", "incomplete", "unsafe", "review"]
    )
    agent_properties["covered_domain_ids"] = ref_array_schema(
        "domain_id",
        "Exact covered pathway domain IDs",
    )
    agent_properties["missing_domain_ids"] = ref_array_schema(
        "domain_id",
        "Exact missing pathway domain IDs",
    )

    finding_properties = properties["findings"]["items"]["properties"]
    finding_properties["category"] = string_schema(
        enum=[
            "pathway_need_gap",
            "service_gap",
            "service_overselection",
            "activity_gap",
            "activity_overreach",
            "ownership_gap",
            "status_mismatch",
            "safety_issue",
        ]
    )
    finding_properties["severity"] = string_schema(
        enum=["blocking", "warning", "review"]
    )
    finding_properties["target_stage"] = string_schema(
        enum=[
            "clinical_pathway_architect",
            "service_identification",
            "clinical_agent",
            "clinician_review",
        ]
    )
    finding_properties["target_agent_ids"] = ref_array_schema(
        "agent_id",
        "Exact selected agents targeted for correction",
    )
    finding_properties["affected_service_ids"] = ref_array_schema(
        "service_id",
        "Exact selected services affected by the finding",
    )
    finding_properties["care_need_ids"] = ref_array_schema(
        "care_need_id",
        "Exact pathway care-need IDs affected by the finding",
    )
    return StrictJSONSchema(
        name="pathway_coverage_audit",
        description="Strict output contract for PathwayCoverageAuditAgent",
        schema=schema,
    )
