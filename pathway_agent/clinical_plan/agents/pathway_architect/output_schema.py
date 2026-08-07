"""Structured output contract for the clinical pathway architect."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    PATHWAY_DOMAIN_PACKS,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeedRequiredness,
    PathwayDisposition,
    PathwayDomainStatus,
    PathwayRouteStatus,
    PathwayRouteType,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import TreatmentActivityType
from pathway_agent.shared.llm.client import (
    StrictJSONSchema,
)
from pathway_agent.shared.llm.structured_outputs import (
    strict_schema_from_example,
    string_array_schema,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

REQUIRED_OUTPUT: JsonDict = {
    "care_context": "emergency_inpatient, ambulatory, critical_care or other setting",
    "primary_archetype": "one pathway prompt-pack key",
    "secondary_modules": [],
    "treatment_options": [
        {
            "option_id": "stable option ID",
            "option_name": "supported option",
            "decision_status": "recommended, pending confirmation/decision, confirmed or not applicable",
            "indication_or_condition": "patient-specific use condition",
        }
    ],
    "pathway_routes": [
        {
            "route_id": "stable route ID",
            "route_name": "clinically recognisable route name",
            "route_type": (
                "operative, non_operative_treatment, inpatient_care, "
                "diagnostic_observation, scheduled_follow_up, discharge_home, "
                "critical_care, rehabilitation, supportive_care or other"
            ),
            "route_status": "active or conditional",
            "activation_condition": "required only for a conditional route",
            "disposition": (
                "admit_inpatient, observe, discharge_home, outpatient_follow_up, "
                "critical_care, transfer or not_applicable"
            ),
            "treatment_option_id": "exact option ID or option_common",
            "phase_ids": ["exact phase IDs"],
            "care_need_ids": ["all executable care needs for this route"],
        }
    ],
    "phases": [
        {
            "phase_id": "stable phase ID",
            "phase_name": "phase name",
            "sequence": 1,
            "entry_criteria": [],
            "exit_criteria": [],
            "timing": "clinical timing",
        }
    ],
    "pathway_domain_assessment": [
        {
            "domain_id": "exact domain from an activated pathway_domain_pack",
            "status": "included, completed, conditional, not_applicable or information_missing",
            "evidence_or_reason": "patient-specific evidence or explicit reason",
            "care_need_ids": [
                "exact care need IDs, empty only when no active need applies"
            ],
            "activation_condition": "required only for conditional status",
        }
    ],
    "care_needs": [
        {
            "need_id": "stable unique need ID",
            "phase_id": "exact phase ID",
            "capability_type": "clinical capability",
            "clinical_intent": "patient-specific intent",
            "requiredness": "required",
            "activation_condition": "",
            "trigger_evidence": "patient-state evidence",
            "preferred_owner_type": "professional/service capability",
            "requires_distinct_service": True,
            "treatment_option_id": "option_common",
            "dependencies": [],
            "completion_expectation": "observable completion expectation",
            "domain_ids": ["exact pathway domain IDs"],
            "lifecycle_stage": "assessment, preparation, delivery, monitoring, recovery or transition",
            "expected_activity_types": ["one or more controlled activity type values"],
            "accountable_owner_type": "single accountable professional/service capability",
        }
    ],
    "missing_information": [],
    "clinician_review_items": [],
}


def _build_output_schema() -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    properties["care_context"] = string_schema(
        "Care setting for the framed episode",
        enum=["emergency_inpatient", "ambulatory", "critical_care", "other"],
    )
    pack_ids = list(PATHWAY_DOMAIN_PACKS)
    properties["primary_archetype"] = string_schema(
        "Primary pathway prompt-pack key",
        enum=pack_ids,
    )
    properties["secondary_modules"] = string_array_schema(
        "Additional pathway prompt-pack keys",
        enum=pack_ids,
    )

    option_properties = properties["treatment_options"]["items"]["properties"]
    option_properties["decision_status"] = string_schema(
        enum=[
            "recommended",
            "pending confirmation/decision",
            "confirmed",
            "not applicable",
        ]
    )
    route_properties = properties["pathway_routes"]["items"]["properties"]
    route_properties["route_type"] = string_schema(
        enum=[item.value for item in PathwayRouteType]
    )
    route_properties["route_status"] = string_schema(
        enum=[item.value for item in PathwayRouteStatus]
    )
    route_properties["disposition"] = string_schema(
        enum=[item.value for item in PathwayDisposition]
    )
    route_properties["phase_ids"]["minItems"] = 1
    route_properties["care_need_ids"]["minItems"] = 1
    properties["pathway_routes"]["minItems"] = 1

    phase_properties = properties["phases"]["items"]["properties"]
    phase_properties["sequence"] = {"type": "integer", "minimum": 1}
    properties["phases"]["minItems"] = 1

    domain_properties = properties["pathway_domain_assessment"]["items"]["properties"]
    domain_properties["domain_id"] = string_schema(
        "Exact domain from an activated pathway pack",
        enum=sorted(
            {domain for values in PATHWAY_DOMAIN_PACKS.values() for domain in values}
        ),
    )
    domain_properties["status"] = string_schema(
        enum=[item.value for item in PathwayDomainStatus]
    )
    properties["pathway_domain_assessment"]["minItems"] = 1

    need_properties = properties["care_needs"]["items"]["properties"]
    need_properties["requiredness"] = string_schema(
        enum=[item.value for item in CareNeedRequiredness]
    )
    need_properties["lifecycle_stage"] = string_schema(
        enum=[
            "assessment",
            "preparation",
            "delivery",
            "monitoring",
            "recovery",
            "transition",
        ]
    )
    need_properties["domain_ids"] = string_array_schema(
        "Exact activated pathway domain IDs",
        enum=sorted(
            {domain for values in PATHWAY_DOMAIN_PACKS.values() for domain in values}
        ),
        min_items=1,
    )
    need_properties["expected_activity_types"] = string_array_schema(
        "Controlled activity type values",
        enum=[item.value for item in TreatmentActivityType],
        min_items=1,
    )
    properties["care_needs"]["minItems"] = 1
    return StrictJSONSchema(
        name="clinical_pathway_frame",
        description="Strict output contract for ClinicalPathwayArchitectAgent",
        schema=schema,
    )


OUTPUT_SCHEMA = _build_output_schema()
