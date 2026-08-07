"""Structured output contract for one clinical specialist contribution."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    CareNeedCoverageStatus,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ActivityDecisionStatus,
    ActivityDurationStatus,
    TreatmentActivityType,
)
from pathway_agent.shared.llm.client import (
    StrictJSONSchema,
)
from pathway_agent.shared.llm.structured_outputs import (
    strict_schema_from_example,
    string_array_schema,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import (
    DRAFT_REQUIRES_CLINICIAN_VALIDATION,
)

ACTIVITY_DETAIL_CONTRACTS: JsonDict = {
    "investigation": {
        "detail_type": "investigation",
        "test_or_specimen": "",
        "urgency": "",
        "ordering_responsibility": "",
        "performance_responsibility": "",
        "interpretation_responsibility": "",
        "action_responsibility": "",
    },
    "medication": {
        "detail_type": "medication",
        "therapeutic_intent": "",
        "medicine_or_class": "",
        "prescribing_responsibility": "",
        "administration_responsibility": "",
        "timing_window": "",
        "adjustment_or_stop_rules": [],
        "order_specificity": "therapeutic_intent_or_class or exact_protocol_order",
        "protocol_reference_ids": [],
    },
    "monitoring": {
        "detail_type": "monitoring",
        "parameters": [],
        "frequency": "",
        "duration": "",
        "targets": [],
    },
    "procedure": {
        "detail_type": "procedure",
        "indication": "",
        "approach": "",
        "contingency_plan": [],
        "intraoperative_or_procedural_decisions": [],
        "specimen_disposition": [],
    },
    "nursing_care": {
        "detail_type": "nursing_care",
        "care_components": [],
        "frequency": "",
        "documentation_requirements": [],
        "handover_requirements": [],
    },
    "fluid_nutrition": {
        "detail_type": "fluid_nutrition",
        "indication": "",
        "strategy": "",
        "balance_or_nutrition_targets": [],
        "review_conditions": [],
        "order_specificity": "therapeutic_intent_or_class or exact_protocol_order",
        "protocol_reference_ids": [],
    },
    "discharge_follow_up": {
        "detail_type": "discharge_follow_up",
        "readiness_criteria": [],
        "education_items": [],
        "follow_up_actions": [],
        "safety_netting": [],
    },
    "generic": {
        "detail_type": "generic",
        "description": "",
        "delivery_requirements": [],
    },
}


def required_output(agent_id: str, service_names: list[str]) -> JsonDict:
    """Visible output contract for ClinicalAgent."""

    return {
        "specialist_summary": "concise specialty contribution",
        "clinical_reasoning": "patient-specific reasoning within registry scope",
        "recommended_activities": [
            {
                "activity_key": "optional unique key local to this response",
                "care_need_id": "exact assigned care need ID",
                "phase_id": "exact care need phase ID",
                "activity_name": "concrete clinical action",
                "activity_type": "one controlled_activity_type",
                "treatment_option_id": "option_common or a stable option-specific ID",
                "responsible_agent_id": agent_id,
                "responsible_service": "one exact assigned service name",
                "domain_ids": ["copied from the assigned care need"],
                "semantic_scope_key": "stable clinical scope used for duplicate review",
                "accountability_role": "decision, execution, interpretation, monitoring, education or coordination",
                "source_specificity": "patient_evidence, versioned_protocol, professional_standard or responsible_clinician_confirmation_required",
                "clinical_purpose": "",
                "clinical_rationale": "",
                "decision_status": "recommended",
                "activation_status": "active or conditional",
                "activation_condition": "",
                "sequence": 1,
                "timing": "clinical timing requirement",
                "activity_duration": {
                    "status": "estimated",
                    "minutes_per_occurrence": 30,
                    "occurrence_count": 1,
                    "estimation_rationale": (
                        "Patient- and specialty-specific rationale for the "
                        "resource-independent duration estimate"
                    ),
                },
                "clinical_setting_or_location_need": "clinical setting or capability",
                "patient_participation": [],
                "communication_or_consent_requirements": [],
                "prerequisites": [],
                "dependencies": [],
                "completion_criteria": [],
                "monitoring": [],
                "escalation_criteria": [],
                "evidence_references": [],
                "resource_needs_for_next_layer": [],
                "clinician_review_items": [],
                "activity_detail": {"detail_type": "matching typed detail"},
            }
        ],
        "coverage_assessment": [
            {
                "care_need_id": "exact assigned care need ID",
                "coverage_status": "included, already_completed, conditional, owned_by_other_service, information_missing or not_applicable",
                "activity_keys": [],
                "reason": "patient-specific coverage decision",
                "other_owner_agent_id": "",
                "other_owner_service": "",
            }
        ],
        "domain_coverage_assessment": [
            {
                "domain_id": "exact mandatory_coverage_domain from specialty_profile",
                "coverage_status": "included, already_completed, conditional, information_missing, not_applicable or owned_by_other_service",
                "activity_keys": [],
                "reason": "patient-specific domain coverage decision",
            }
        ],
        "risks_or_safety_points": [],
        "coordination_needs": [],
        "validation_status": DRAFT_REQUIRES_CLINICIAN_VALIDATION,
    }


def _build_output_schema(
    *,
    agent_id: str,
    service_names: list[str],
    assigned_needs: dict,
    known_need_ids: set[str],
    mandatory_domains: list[str],
    allowed_activity_types: set[str],
    allowed_protocol_ids: set[str],
    known_agent_ids: list[str],
) -> StrictJSONSchema:
    schema = strict_schema_from_example(required_output(agent_id, service_names))
    properties = schema["properties"]
    need_ids = list(assigned_needs)
    phase_ids = list(dict.fromkeys(need.phase_id for need in assigned_needs.values()))
    option_ids = list(
        dict.fromkeys(need.treatment_option_id for need in assigned_needs.values())
    )
    domain_ids = sorted(
        {domain_id for need in assigned_needs.values() for domain_id in need.domain_ids}
    )

    properties["recommended_activities"]["minItems"] = 1
    activity_properties = properties["recommended_activities"]["items"]["properties"]
    activity_properties["care_need_id"] = string_schema(
        "Exact assigned care-need ID",
        enum=need_ids,
    )
    activity_properties["phase_id"] = string_schema(
        "Exact phase ID from the assigned care need",
        enum=phase_ids,
    )
    activity_properties["activity_type"] = string_schema(
        "Controlled activity type within the specialty profile",
        enum=(
            sorted(allowed_activity_types)
            or [item.value for item in TreatmentActivityType]
        ),
    )
    activity_properties["treatment_option_id"] = string_schema(
        "Exact treatment option ID from the assigned care need",
        enum=option_ids,
    )
    activity_properties["responsible_agent_id"] = string_schema(
        "Exact selected agent ID",
        enum=[agent_id],
    )
    activity_properties["responsible_service"] = string_schema(
        "One exact assigned service name",
        enum=service_names,
    )
    activity_properties["domain_ids"] = string_array_schema(
        "Exact domains copied from the assigned care need",
        enum=domain_ids,
        min_items=1,
    )
    activity_properties["accountability_role"] = string_schema(
        enum=[
            "decision",
            "execution",
            "interpretation",
            "monitoring",
            "education",
            "coordination",
        ]
    )
    activity_properties["source_specificity"] = string_schema(
        enum=[
            "patient_evidence",
            "versioned_protocol",
            "professional_standard",
            "responsible_clinician_confirmation_required",
        ]
    )
    activity_properties["decision_status"] = string_schema(
        enum=[item.value for item in ActivityDecisionStatus]
    )
    activity_properties["activation_status"] = string_schema(
        enum=[item.value for item in ActivityActivationStatus]
    )
    activity_properties["sequence"] = {"type": "integer", "minimum": 1}
    activity_properties["dependencies"] = string_array_schema(
        "Exact care-need dependency IDs",
        enum=sorted(known_need_ids),
    )
    activity_properties["completion_criteria"]["minItems"] = 1
    activity_properties["activity_duration"] = _activity_duration_output_schema()
    activity_properties["activity_detail"] = _activity_detail_output_schema(
        allowed_protocol_ids
    )

    properties["coverage_assessment"]["minItems"] = 1
    coverage_properties = properties["coverage_assessment"]["items"]["properties"]
    coverage_properties["care_need_id"] = string_schema(
        "Exact assigned care-need ID",
        enum=need_ids,
    )
    coverage_properties["coverage_status"] = string_schema(
        enum=[item.value for item in CareNeedCoverageStatus]
    )
    coverage_properties["other_owner_agent_id"] = string_schema(
        enum=list(dict.fromkeys(["", *known_agent_ids]))
    )

    properties["domain_coverage_assessment"]["minItems"] = 1
    domain_properties = properties["domain_coverage_assessment"]["items"]["properties"]
    domain_properties["domain_id"] = string_schema(
        "Exact mandatory specialty domain",
        enum=mandatory_domains,
    )
    domain_properties["coverage_status"] = string_schema(
        enum=[
            "included",
            "already_completed",
            "conditional",
            "information_missing",
            "not_applicable",
            "owned_by_other_service",
        ]
    )
    properties["validation_status"] = string_schema(
        enum=[DRAFT_REQUIRES_CLINICIAN_VALIDATION]
    )
    return StrictJSONSchema(
        name="specialist_contribution",
        description="Strict output contract for one ClinicalAgent contribution",
        schema=schema,
    )


def _activity_detail_output_schema(
    allowed_protocol_ids: set[str],
) -> JsonDict:
    branches: list[JsonDict] = []
    for detail_type, example in ACTIVITY_DETAIL_CONTRACTS.items():
        branch = strict_schema_from_example(example)
        branch_properties = branch["properties"]
        branch_properties["detail_type"] = string_schema(enum=[detail_type])
        if "order_specificity" in branch_properties:
            branch_properties["order_specificity"] = string_schema(
                enum=(
                    ["therapeutic_intent_or_class", "exact_protocol_order"]
                    if allowed_protocol_ids
                    else ["therapeutic_intent_or_class"]
                )
            )
        if "protocol_reference_ids" in branch_properties:
            if allowed_protocol_ids:
                branch_properties["protocol_reference_ids"] = string_array_schema(
                    "Exact supplied protocol IDs",
                    enum=sorted(allowed_protocol_ids),
                )
            else:
                branch_properties["protocol_reference_ids"] = {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 0,
                }
        branches.append(branch)
    return {
        "description": "Typed detail matching the selected activity_type",
        "anyOf": branches,
    }


def _activity_duration_output_schema() -> JsonDict:
    branches: list[JsonDict] = []
    for status in ActivityDurationStatus:
        branch = strict_schema_from_example(
            {
                "status": status.value,
                "minutes_per_occurrence": None,
                "occurrence_count": None,
                "estimation_rationale": "Clinical, resource-independent rationale",
            }
        )
        branch_properties = branch["properties"]
        branch_properties["status"] = string_schema(enum=[status.value])
        if status == ActivityDurationStatus.ESTIMATED:
            branch_properties["minutes_per_occurrence"] = {
                "type": "integer",
                "minimum": 1,
            }
            branch_properties["occurrence_count"] = {
                "type": ["integer", "null"],
                "minimum": 1,
            }
        elif status == ActivityDurationStatus.UNKNOWN:
            branch_properties["occurrence_count"] = {
                "type": ["integer", "null"],
                "minimum": 1,
            }
        branches.append(branch)
    return {
        "description": "Resource-independent intrinsic activity duration",
        "anyOf": branches,
    }
