"""Deterministic assembly of independent route integrations."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import ClinicalAgentTeam
from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
)
from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    IntegratedRoutePlan,
)
from pathway_agent.clinical_plan.domain.mdt_integration.validation import (
    validate_integrated_route_plan,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ClinicalActivity,
    ClinicalRequirementsForResourceManagement,
    ClinicalTreatmentPlan,
    TreatmentActivityType,
)
from pathway_agent.shared.validation import SchemaValidationError


def assemble_clinical_treatment_plan(
    *,
    patient_state: PatientState,
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
    team: ClinicalAgentTeam,
    integration_inputs: dict[str, MDTRouteIntegrationInput],
    route_integrations: dict[str, IntegratedRoutePlan],
) -> ClinicalTreatmentPlan:
    expected_route_ids = [item.route_id for item in pathway_frame.routes]
    if set(integration_inputs) != set(expected_route_ids):
        raise SchemaValidationError(
            "Route integration inputs do not represent every Architect route"
        )
    if set(route_integrations) != set(expected_route_ids):
        missing = sorted(set(expected_route_ids) - set(route_integrations))
        unknown = sorted(set(route_integrations) - set(expected_route_ids))
        raise SchemaValidationError(
            f"Route integration results differ: missing={missing}, unknown={unknown}"
        )

    ordered_plans = [route_integrations[item] for item in expected_route_ids]
    for route_plan in ordered_plans:
        validate_integrated_route_plan(
            route_plan,
            integration_inputs[route_plan.route_id],
            reject_blocking_issues=True,
        )
    activity_ids = [
        activity.activity_id
        for route_plan in ordered_plans
        for activity in route_plan.final_activities
    ]
    if len(activity_ids) != len(set(activity_ids)):
        raise SchemaValidationError(
            "Independent route integrations produced duplicate global activity IDs"
        )
    activities = [
        activity for route_plan in ordered_plans for activity in route_plan.final_activities
    ]
    plan = ClinicalTreatmentPlan(
        case_id=patient_state.case_id,
        diagnosis_for_planning=list(patient_state.preliminary_diagnosis),
        selected_services=[item.to_dict() for item in service_result.selected_services],
        selected_agents=[item.to_dict() for item in team.members],
        route_plans=ordered_plans,
        clinical_requirements_for_next_layer=_resource_requirements(activities),
    )
    plan.validate()
    return plan


def _resource_requirements(
    activities: list[ClinicalActivity],
) -> ClinicalRequirementsForResourceManagement:
    active = [
        item
        for item in activities
        if item.activation_status == ActivityActivationStatus.ACTIVE
    ]
    conditional = [
        item
        for item in activities
        if item.activation_status == ActivityActivationStatus.CONDITIONAL
    ]
    procedure_types = {
        TreatmentActivityType.SURGERY,
        TreatmentActivityType.PROCEDURE,
        TreatmentActivityType.ANAESTHESIA,
    }
    diagnostic_types = {
        TreatmentActivityType.DIAGNOSTIC_TEST,
        TreatmentActivityType.LABORATORY_TEST,
        TreatmentActivityType.DIAGNOSTIC_IMAGING,
        TreatmentActivityType.DIAGNOSTIC_RESULT_REVIEW,
    }
    medication_types = {
        TreatmentActivityType.MEDICATION,
        TreatmentActivityType.MEDICATION_RECONCILIATION,
        TreatmentActivityType.MEDICATION_PRESCRIPTION,
        TreatmentActivityType.MEDICATION_ADMINISTRATION,
        TreatmentActivityType.MEDICATION_REVIEW,
        TreatmentActivityType.VTE_PROPHYLAXIS,
        TreatmentActivityType.PAIN_MANAGEMENT,
    }
    recovery_types = {
        TreatmentActivityType.POST_ANAESTHETIC_RECOVERY,
        TreatmentActivityType.POSTOPERATIVE_MONITORING,
        TreatmentActivityType.REHABILITATION,
        TreatmentActivityType.DISCHARGE,
    }
    return ClinicalRequirementsForResourceManagement(
        required_clinical_settings=_dedupe(
            item.clinical_setting_or_location_need for item in active
        ),
        required_procedure_capabilities=_dedupe(
            capability
            for item in active
            if item.activity_type in procedure_types
            for capability in item.resource_needs_for_next_layer
        ),
        required_diagnostics=_dedupe(
            item.activity_name
            for item in active
            if item.activity_type in diagnostic_types
        ),
        required_medication_support=_dedupe(
            item.responsible_service
            for item in active
            if item.activity_type in medication_types
        ),
        required_monitoring=_dedupe(
            value for item in active for value in item.monitoring
        ),
        required_recovery_support=_dedupe(
            value
            for item in active
            if item.activity_type in recovery_types
            for value in [
                item.clinical_setting_or_location_need,
                *item.resource_needs_for_next_layer,
            ]
        ),
        required_patient_support=_dedupe(
            value for item in active for value in item.patient_participation
        ),
        required_communication_or_consent_support=_dedupe(
            value
            for item in active
            for value in item.communication_or_consent_requirements
        ),
        timing_requirements=_dedupe(
            item.timing.clinical_window or item.timing.urgency for item in active
        ),
        dependencies=_dedupe(
            value for item in active for value in item.dependencies.clinical_prerequisites
        ),
        conditional_requirements=[
            {
                "activity_id": item.activity_id,
                "care_need_ids": list(item.pathway_mapping.care_need_ids),
                "activation_status": item.activation_status.value,
                "activation_condition": item.activation_condition,
                "clinical_setting_or_location_need": (
                    item.clinical_setting_or_location_need
                ),
                "resource_needs_for_next_layer": list(
                    item.resource_needs_for_next_layer
                ),
            }
            for item in conditional
        ],
    )


def _dedupe(values) -> list[str]:
    return list(
        dict.fromkeys(str(item).strip() for item in values if str(item).strip())
    )


__all__ = ["assemble_clinical_treatment_plan"]
