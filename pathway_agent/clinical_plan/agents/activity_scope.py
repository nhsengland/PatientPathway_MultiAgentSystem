"""Clinical professional activity-scope contracts.

These contracts are consumed both before service routing (when the Architect
declares an accountable owner type) and after routing (when the selected
ClinicalAgent generates activities). Keeping them here prevents the two stages
from maintaining contradictory activity allowlists.
"""

from __future__ import annotations

OWNER_ACTIVITY_CONTRACTS: dict[str, list[str]] = {
    "General Surgery": [
        "clinical_assessment",
        "specialist_review",
        "diagnostic_result_review",
        "preoperative_assessment",
        "medication_reconciliation",
        "medication_review",
        "medication_prescription",
        "non_pharmacological_treatment",
        "fluid_nutrition_management",
        "pain_management",
        "vte_prophylaxis",
        "surgery",
        "clinical_monitoring",
        "postoperative_monitoring",
        "consent_and_capacity",
        "shared_decision_making",
        "patient_education",
        "discharge",
        "safety_netting",
        "follow_up",
    ],
    "Anaesthetics": [
        "preoperative_assessment",
        "specialist_review",
        "anaesthesia",
        "medication_prescription",
        "clinical_monitoring",
        "post_anaesthetic_recovery",
        "pain_management",
        "consent_and_capacity",
        "shared_decision_making",
    ],
    "Nursing": [
        "nursing_care",
        "clinical_assessment",
        "specialist_review",
        "nursing_monitoring",
        "clinical_monitoring",
        "postoperative_monitoring",
        "medication_administration",
        "medication_reconciliation",
        "medication_review",
        "fluid_nutrition_management",
        "pain_management",
        "preoperative_preparation",
        "patient_education",
        "supported_self_management",
        "shared_decision_making",
        "discharge",
        "safety_netting",
        "follow_up",
    ],
    "Histopathology": ["laboratory_test", "diagnostic_result_review"],
    "General Pathology": ["laboratory_test", "diagnostic_result_review"],
    "Radiology": ["diagnostic_imaging", "diagnostic_result_review"],
}


OWNER_FORBIDDEN_ACTIVITY_TYPES: dict[str, list[str]] = {
    "General Surgery": [
        "laboratory_test",
        "diagnostic_imaging",
        "anaesthesia",
        "medication_administration",
        "nursing_care",
        "nursing_monitoring",
        "preoperative_preparation",
    ],
    "Anaesthetics": [
        "laboratory_test",
        "diagnostic_imaging",
        "surgery",
        "medication_administration",
        "nursing_care",
        "nursing_monitoring",
        "discharge",
    ],
    "Nursing": [
        "laboratory_test",
        "diagnostic_imaging",
        "surgery",
        "anaesthesia",
        "medication_prescription",
    ],
}
