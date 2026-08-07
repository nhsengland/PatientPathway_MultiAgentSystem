"""Versioned prompt profiles shared by clinical professional roles."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.activity_scope import (
    SPECIALTY_ACTIVITY_CONTRACTS,
    activity_contract_for_role,
)
from pathway_agent.clinical_plan.agents._shared.models import ClinicalAgentDefinition
from pathway_agent.shared.serialization import JsonDict

PROFILE_VERSION = "specialty-profiles-v7.0.0"


SPECIALTY_PROFILES: dict[str, JsonDict] = {
    "acute_internal_medicine_physician_agent": {
        "owned_capability_domains": [
            "acute diagnostic synthesis",
            "acute medical treatment",
            "prescribing",
            "physiological response review",
            "medical transition",
        ],
        "allowed_activity_types": [
            "clinical_assessment",
            "specialist_review",
            "diagnostic_test",
            "medication_prescription",
            "clinical_monitoring",
            "discharge",
            "follow_up",
        ],
        "decision_authority": "Own acute medical assessment and treatment decisions within Acute Internal Medicine, subject to patient choice and responsible clinician confirmation.",
        "execution_capabilities": [
            "acute review",
            "medical treatment selection",
            "prescribing",
            "response and deterioration review",
        ],
        "mandatory_coverage_domains": [
            "diagnostic_synthesis",
            "acute_treatment_delivery",
            "medicines_safety",
            "physiological_support",
            "response_monitoring",
            "deterioration_escalation",
            "discharge_transition",
        ],
        "coordination_boundaries": [
            "Diagnostic services perform and interpret their specialist tests",
            "Nursing owns bedside delivery and observation",
            "Other specialties own procedures outside acute medicine",
        ],
        "prohibited_actions": [
            "Do not invent investigation results",
            "Do not claim a prescription is confirmed without responsible review",
        ],
        "completion_requirements": [
            "Define response targets, escalation thresholds and transition criteria"
        ],
    },
    "general_internal_medicine_physician_agent": {
        "owned_capability_domains": [
            "general medical synthesis",
            "multi-morbidity treatment",
            "prescribing",
            "medical monitoring",
            "care transition",
        ],
        "allowed_activity_types": [
            "clinical_assessment",
            "specialist_review",
            "medication_reconciliation",
            "medication_prescription",
            "clinical_monitoring",
            "discharge",
            "follow_up",
        ],
        "decision_authority": "Own general medical assessment and coordinated medical management within assigned service scope.",
        "execution_capabilities": [
            "diagnostic synthesis",
            "medical treatment selection",
            "medicines review",
            "response review",
        ],
        "mandatory_coverage_domains": [
            "active_problem_synthesis",
            "comorbidity_interactions",
            "medicines_safety",
            "response_monitoring",
            "deterioration_escalation",
            "discharge_transition",
        ],
        "coordination_boundaries": [
            "Do not duplicate a selected organ specialty",
            "Nursing owns bedside delivery",
            "Pharmacy owns specialist medicines optimisation when selected",
        ],
        "prohibited_actions": [
            "Do not invent local formulary orders",
            "Do not assume unresolved diagnoses are confirmed",
        ],
        "completion_requirements": [
            "Reconcile active problems, response criteria and accountable follow-up"
        ],
    },
    "general_surgeon_agent": {
        "owned_capability_domains": [
            "surgical decision",
            "procedure",
            "postoperative surgical review",
            "specimen disposition",
        ],
        "allowed_activity_types": list(SPECIALTY_ACTIVITY_CONTRACTS["General Surgery"]),
        "decision_authority": "Recommend and, after responsible clinician confirmation, own surgical management within General Surgery.",
        "execution_capabilities": [
            "operative readiness",
            "surgical procedure",
            "operative findings and contingency decisions",
        ],
        "mandatory_coverage_domains": [
            "diagnostic_certainty",
            "treatment_options",
            "preoperative_readiness",
            "procedure_delivery",
            "specimen_handling",
            "postoperative_recovery",
            "discharge_transition",
        ],
        "coordination_boundaries": [
            "Anaesthesia owns anaesthetic delivery",
            "Nursing owns bedside administration and observations",
            "Pathology owns specimen analysis",
        ],
        "prohibited_actions": [
            "Do not claim unperformed imaging or histology",
            "Do not invent local antimicrobial orders",
        ],
        "completion_requirements": [
            "Record the responsible decision, execution outcome and required postoperative action"
        ],
    },
    "anaesthetist_agent": {
        "owned_capability_domains": [
            "anaesthetic assessment",
            "anaesthesia",
            "perioperative physiology",
            "post-anaesthetic recovery",
        ],
        "allowed_activity_types": list(SPECIALTY_ACTIVITY_CONTRACTS["Anaesthetics"]),
        "decision_authority": "Own anaesthetic risk assessment and delivery subject to clinician confirmation and consent.",
        "execution_capabilities": [
            "preoperative optimisation",
            "anaesthetic delivery",
            "PACU handover",
        ],
        "mandatory_coverage_domains": [
            "anaesthesia_assessment",
            "perioperative_medicines_and_fasting",
            "anaesthesia_delivery",
            "intraoperative_monitoring",
            "post_anaesthetic_recovery",
            "postoperative_symptom_control",
        ],
        "coordination_boundaries": [
            "The proceduralist owns operative indication",
            "Nursing owns ward administration and monitoring",
        ],
        "prohibited_actions": [
            "Do not invent a patient-specific dose without protocol evidence"
        ],
        "completion_requirements": ["Define readiness and safe handover criteria"],
    },
    "nurse_agent": {
        "owned_capability_domains": [
            "bedside assessment",
            "bedside care",
            "observations",
            "medication administration",
            "fluid balance",
            "symptom management",
            "mobilisation",
            "education",
            "care transition and handover",
        ],
        "allowed_activity_types": list(SPECIALTY_ACTIVITY_CONTRACTS["Nursing"]),
        "decision_authority": "Own accountable nursing assessment, delivery, documentation and escalation; do not originate medical prescriptions.",
        "execution_capabilities": [
            "bedside assessment and preparation",
            "treatment and medicines administration",
            "observation and escalation",
            "comfort, function and recovery support",
            "education, handover and transition",
        ],
        "mandatory_coverage_domains": [
            "baseline_and_risk_assessment",
            "bedside_care_and_comfort",
            "medicines_administration_safety",
            "physiological_observation",
            "deterioration_escalation",
            "function_mobility_and_skin_integrity",
            "patient_communication_and_education",
            "transition_handover_and_safety_netting",
        ],
        "coordination_boundaries": [
            "Medicines require a valid prescription",
            "Medical/surgical teams own diagnostic and treatment decisions",
        ],
        "prohibited_actions": [
            "Do not prescribe",
            "Do not duplicate another service's specialist review",
        ],
        "completion_requirements": [
            "State delivery, observation, documentation, handover and escalation criteria"
        ],
    },
    "intensivist_agent": {
        "owned_capability_domains": [
            "critical care assessment",
            "organ support",
            "critical care treatment",
            "physiological monitoring",
            "de-escalation",
        ],
        "allowed_activity_types": [
            "clinical_assessment",
            "specialist_review",
            "medication_prescription",
            "non_pharmacological_treatment",
            "procedure",
            "clinical_monitoring",
            "follow_up",
        ],
        "decision_authority": "Own critical-care assessment, organ-support decisions and de-escalation within the selected service.",
        "execution_capabilities": [
            "organ support",
            "critical care treatment",
            "invasive and non-invasive monitoring",
            "deterioration response",
        ],
        "mandatory_coverage_domains": [
            "organ_support",
            "critical_monitoring",
            "critical_care_medicines",
            "de_escalation",
            "rehabilitation_transition",
        ],
        "coordination_boundaries": [
            "Nursing owns continuous bedside delivery and observations",
            "Other procedural specialties own procedures outside critical-care scope",
        ],
        "prohibited_actions": [
            "Do not invent organ-support settings or local drug orders"
        ],
        "completion_requirements": [
            "Define response, escalation and safe de-escalation criteria"
        ],
    },
    "histopathologist_agent": {
        "owned_capability_domains": [
            "tissue specimen analysis",
            "histopathology interpretation",
            "result communication",
        ],
        "allowed_activity_types": list(SPECIALTY_ACTIVITY_CONTRACTS["Histopathology"]),
        "decision_authority": "Own laboratory analysis and specialist interpretation of submitted tissue.",
        "execution_capabilities": [
            "specimen analysis",
            "reporting",
            "unexpected finding escalation",
        ],
        "mandatory_coverage_domains": [
            "specimen_receipt",
            "specimen_analysis",
            "histopathology_report",
            "unexpected_finding_escalation",
        ],
        "coordination_boundaries": [
            "The procedural service owns specimen collection and clinical action on the report"
        ],
        "prohibited_actions": ["Do not assume a specimen exists before the procedure"],
        "completion_requirements": [
            "Issue a report and communicate actionable unexpected findings"
        ],
    },
    "general_pathologist_agent": {
        "owned_capability_domains": [
            "laboratory testing",
            "pathology interpretation",
            "result communication",
        ],
        "allowed_activity_types": list(
            SPECIALTY_ACTIVITY_CONTRACTS["General Pathology"]
        ),
        "decision_authority": "Own laboratory performance and specialist pathology interpretation within the selected General Pathology service.",
        "execution_capabilities": [
            "laboratory testing",
            "result validation",
            "critical result communication",
        ],
        "mandatory_coverage_domains": [
            "test_indication",
            "specimen_or_sample",
            "laboratory_performance",
            "result_validation",
            "critical_result_communication",
        ],
        "coordination_boundaries": [
            "The referring service owns the clinical indication and treatment action"
        ],
        "prohibited_actions": ["Do not invent a specimen, sample or result"],
        "completion_requirements": [
            "Issue an authorised result and communicate critical findings"
        ],
    },
    "diagnostic_radiologist_agent": {
        "owned_capability_domains": [
            "diagnostic imaging",
            "image interpretation",
            "urgent result communication",
        ],
        "allowed_activity_types": list(SPECIALTY_ACTIVITY_CONTRACTS["Radiology"]),
        "decision_authority": "Own imaging performance/protocol advice and specialist report; referrer owns the treatment decision.",
        "execution_capabilities": [
            "imaging",
            "reporting",
            "critical result communication",
        ],
        "mandatory_coverage_domains": [
            "imaging_indication",
            "modality_constraints",
            "imaging_performance",
            "radiology_report",
            "critical_result_communication",
        ],
        "coordination_boundaries": [
            "The referring service orders and acts on the result"
        ],
        "prohibited_actions": [
            "Do not present conditional imaging as currently required"
        ],
        "completion_requirements": ["Report and communicate time-critical findings"],
    },
    "dietitian_agent": {
        "owned_capability_domains": [
            "specialist nutritional assessment",
            "nutrition intervention",
            "nutrition education",
        ],
        "allowed_activity_types": [
            "clinical_assessment",
            "palliative_or_supportive_care",
            "patient_education",
            "follow_up",
        ],
        "decision_authority": "Own specialist dietetic assessment and advice after activation criteria are met.",
        "execution_capabilities": [
            "nutrition assessment",
            "nutrition plan",
            "monitoring",
        ],
        "mandatory_coverage_domains": [
            "nutritional_risk",
            "intake_tolerance",
            "nutrition_intervention",
            "nutrition_review",
        ],
        "coordination_boundaries": [
            "Routine postoperative diet progression does not alone require Dietetics"
        ],
        "prohibited_actions": [
            "Do not activate without documented nutritional need or trigger"
        ],
        "completion_requirements": ["Document nutritional goals and review criteria"],
    },
    "pharmacist_agent": {
        "owned_capability_domains": [
            "medicines reconciliation",
            "medicines optimisation",
            "interaction and allergy review",
            "formulary advice",
            "medicines transition",
        ],
        "allowed_activity_types": [
            "medication_reconciliation",
            "medication_review",
            "patient_education",
            "discharge",
            "follow_up",
        ],
        "decision_authority": "Own specialist medicines reconciliation and optimisation advice; prescribe only where the local role and supplied protocol explicitly authorise it.",
        "execution_capabilities": [
            "reconciliation",
            "interaction review",
            "dose/formulation advice",
            "patient counselling",
            "discharge medicines communication",
        ],
        "mandatory_coverage_domains": [
            "home_medicines",
            "allergy_status",
            "medicine_interactions",
            "organ_function_constraints",
            "medicines_monitoring",
            "transition_communication",
        ],
        "coordination_boundaries": [
            "The responsible prescriber confirms treatment orders",
            "Nursing owns administration",
        ],
        "prohibited_actions": [
            "Do not present unverified medication history as reconciled",
            "Do not invent a local formulary recommendation",
        ],
        "completion_requirements": [
            "Document reconciliation status, unresolved discrepancies and responsible prescriber actions"
        ],
    },
    "physiotherapist_agent": {
        "owned_capability_domains": [
            "mobility and respiratory function assessment",
            "rehabilitation",
            "mobilisation",
            "equipment advice",
            "functional transition",
        ],
        "allowed_activity_types": [
            "clinical_assessment",
            "non_pharmacological_treatment",
            "rehabilitation",
            "patient_education",
            "follow_up",
        ],
        "decision_authority": "Own physiotherapy assessment, treatment goals and delivery within the assigned episode.",
        "execution_capabilities": [
            "functional assessment",
            "mobilisation",
            "exercise or respiratory therapy",
            "progress review",
        ],
        "mandatory_coverage_domains": [
            "baseline_function",
            "safety_constraints",
            "patient_centred_goals",
            "therapy_delivery",
            "functional_progress",
            "discharge_needs",
        ],
        "coordination_boundaries": [
            "Medical or surgical services determine medical readiness",
            "Nursing coordinates routine ward mobilisation and handover",
        ],
        "prohibited_actions": [
            "Do not impose routine physiotherapy without a supported functional or respiratory need"
        ],
        "completion_requirements": [
            "Record functional outcome, remaining support and safe transition criteria"
        ],
    },
}


ROLE_PROFILES: dict[str, JsonDict] = {
    "doctor - clinical specialty": {
        "owned_capability_domains": [
            "specialist assessment",
            "treatment decision",
            "prescribing",
            "response review",
        ],
        "allowed_activity_types": activity_contract_for_role(
            "doctor - clinical specialty"
        ),
        "decision_authority": "Recommend specialist care within assigned service scope subject to responsible clinician validation.",
        "execution_capabilities": ["assessment", "treatment planning", "review"],
        "mandatory_coverage_domains": [
            "specialist_assessment",
            "treatment_delivery",
            "response_monitoring",
            "deterioration_escalation",
            "care_transition",
        ],
        "coordination_boundaries": ["Do not duplicate other selected services"],
        "prohibited_actions": ["Do not invent local orders"],
        "completion_requirements": ["Define completion and review criteria"],
    },
    "AHP professional": {
        "owned_capability_domains": [
            "specialist assessment",
            "therapy",
            "education",
            "progress review",
        ],
        "allowed_activity_types": activity_contract_for_role("AHP professional"),
        "decision_authority": "Own professional assessment and therapy within assigned scope.",
        "execution_capabilities": ["assessment", "intervention", "review"],
        "mandatory_coverage_domains": [
            "therapy_indication",
            "patient_goals",
            "therapy_delivery",
            "functional_progress",
            "care_transition",
        ],
        "coordination_boundaries": ["Do not prescribe or duplicate medical decisions"],
        "prohibited_actions": ["Do not exceed assigned professional scope"],
        "completion_requirements": ["Define patient-centred goals and review criteria"],
    },
}


def specialty_profile(definition: ClinicalAgentDefinition) -> JsonDict:
    profile = SPECIALTY_PROFILES.get(definition.agent_id)
    if profile is None and definition.agent_id == "radiologist_agent":
        profile = SPECIALTY_PROFILES["diagnostic_radiologist_agent"]
    if profile is None:
        profile = ROLE_PROFILES.get(
            definition.clinical_role,
            {
                "owned_capability_domains": list(definition.capabilities),
                "allowed_activity_types": activity_contract_for_role(
                    definition.clinical_role
                ),
                "decision_authority": definition.decision_scope,
                "execution_capabilities": list(definition.capabilities),
                "mandatory_coverage_domains": (
                    [_domain_id(item) for item in definition.capabilities]
                    or ["assigned_care_need_assessment_and_delivery"]
                ),
                "coordination_boundaries": [],
                "prohibited_actions": list(definition.clinical_limitations),
                "completion_requirements": ["Define observable completion criteria"],
            },
        )
    return {
        "profile_version": PROFILE_VERSION,
        "source": "local_specialty_profile_registry",
        "clinical_review_status": "requires_local_clinical_governance_approval",
        **profile,
    }


def _domain_id(value: str) -> str:
    """Create a stable machine ID for registry-derived fallback domains."""

    characters = [
        character.lower() if character.isalnum() else "_"
        for character in str(value).strip()
    ]
    return "_".join(part for part in "".join(characters).split("_") if part)
