"""Activity permissions shared by registry-defined clinical professional roles.

The pathway Architect describes care needs and accountable service capabilities;
it must not rewrite those needs to satisfy a short service-specific allowlist.
Activity permissions are therefore applied only after the registry has selected an
agent.  Every active registry role has a conservative contract here, while a small
number of clinically reviewed specialties can use a narrower override.

These lists state what a role may contribute when supported by the patient record
and an assigned care need.  They never imply that every listed activity is required.
"""

from __future__ import annotations

MEDICAL_ACTIVITY_TYPES = [
    "clinical_assessment",
    "specialist_review",
    "diagnostic_test",
    "diagnostic_result_review",
    "medication_reconciliation",
    "medication",
    "medication_review",
    "medication_prescription",
    "non_pharmacological_treatment",
    "clinical_monitoring",
    "pain_management",
    "vte_prophylaxis",
    "fluid_nutrition_management",
    "procedure",
    "discharge",
    "follow_up",
    "safety_netting",
    "palliative_or_supportive_care",
    "shared_decision_making",
    "consent_and_capacity",
    "patient_education",
    "supported_self_management",
    "other",
]

AHP_ACTIVITY_TYPES = [
    "clinical_assessment",
    "specialist_review",
    "diagnostic_test",
    "diagnostic_result_review",
    "non_pharmacological_treatment",
    "clinical_monitoring",
    "pain_management",
    "fluid_nutrition_management",
    "rehabilitation",
    "discharge",
    "follow_up",
    "safety_netting",
    "palliative_or_supportive_care",
    "shared_decision_making",
    "consent_and_capacity",
    "patient_education",
    "supported_self_management",
    "other",
]

NURSING_ACTIVITY_TYPES = [
    "nursing_care",
    "clinical_assessment",
    "specialist_review",
    "nursing_monitoring",
    "clinical_monitoring",
    "postoperative_monitoring",
    "medication_administration",
    "medication_reconciliation",
    "medication_review",
    "non_pharmacological_treatment",
    "fluid_nutrition_management",
    "pain_management",
    "preoperative_preparation",
    "rehabilitation",
    "patient_education",
    "supported_self_management",
    "shared_decision_making",
    "consent_and_capacity",
    "palliative_or_supportive_care",
    "discharge",
    "safety_netting",
    "follow_up",
    "other",
]


ROLE_ACTIVITY_CONTRACTS: dict[str, list[str]] = {
    "doctor - clinical specialty": list(MEDICAL_ACTIVITY_TYPES),
    "doctor - psychiatry": list(MEDICAL_ACTIVITY_TYPES),
    "doctor - surgeon": [
        *MEDICAL_ACTIVITY_TYPES,
        "preoperative_assessment",
        "surgery",
        "postoperative_monitoring",
    ],
    "procedural doctor": [
        *MEDICAL_ACTIVITY_TYPES,
        "diagnostic_imaging",
        "preoperative_assessment",
        "anaesthesia",
        "surgery",
        "post_anaesthetic_recovery",
        "postoperative_monitoring",
    ],
    "diagnostic doctor": [
        "clinical_assessment",
        "specialist_review",
        "diagnostic_test",
        "diagnostic_imaging",
        "diagnostic_result_review",
        "procedure",
        "clinical_monitoring",
        "follow_up",
        "shared_decision_making",
        "consent_and_capacity",
        "other",
    ],
    "pathology doctor": [
        "clinical_assessment",
        "specialist_review",
        "diagnostic_test",
        "laboratory_test",
        "diagnostic_result_review",
        "follow_up",
        "other",
    ],
    "pathology/infection doctor": [
        "clinical_assessment",
        "specialist_review",
        "diagnostic_test",
        "laboratory_test",
        "diagnostic_result_review",
        "medication_review",
        "medication_prescription",
        "clinical_monitoring",
        "follow_up",
        "other",
    ],
    "clinical physiology professional": [
        "clinical_assessment",
        "specialist_review",
        "diagnostic_test",
        "diagnostic_result_review",
        "clinical_monitoring",
        "patient_education",
        "follow_up",
        "other",
    ],
    "AHP professional": list(AHP_ACTIVITY_TYPES),
    "umbrella professional": list(AHP_ACTIVITY_TYPES),
    "psychology professional": [
        "clinical_assessment",
        "specialist_review",
        "non_pharmacological_treatment",
        "clinical_monitoring",
        "rehabilitation",
        "follow_up",
        "safety_netting",
        "palliative_or_supportive_care",
        "shared_decision_making",
        "consent_and_capacity",
        "patient_education",
        "supported_self_management",
        "other",
    ],
    "nursing professional": list(NURSING_ACTIVITY_TYPES),
    "midwifery professional": [*NURSING_ACTIVITY_TYPES, "procedure"],
    "dentist/dental specialist": [
        *MEDICAL_ACTIVITY_TYPES,
        "diagnostic_imaging",
        "preoperative_assessment",
        "surgery",
        "postoperative_monitoring",
    ],
    "clinical educator": [
        "clinical_assessment",
        "specialist_review",
        "patient_education",
        "supported_self_management",
        "safety_netting",
        "follow_up",
        "other",
    ],
    "clinical service specialist": [
        *AHP_ACTIVITY_TYPES,
        "medication_reconciliation",
        "medication_review",
    ],
    "clinical agent": [
        *MEDICAL_ACTIVITY_TYPES,
        "laboratory_test",
        "diagnostic_imaging",
    ],
}


SPECIALTY_ACTIVITY_CONTRACTS: dict[str, list[str]] = {
    "General Surgery": ROLE_ACTIVITY_CONTRACTS["doctor - surgeon"],
    "Anaesthetics": ROLE_ACTIVITY_CONTRACTS["procedural doctor"],
    "Nursing": ROLE_ACTIVITY_CONTRACTS["nursing professional"],
    "Histopathology": ROLE_ACTIVITY_CONTRACTS["pathology doctor"],
    "General Pathology": ROLE_ACTIVITY_CONTRACTS["pathology doctor"],
    "Radiology": ROLE_ACTIVITY_CONTRACTS["diagnostic doctor"],
}


def activity_contract_for_role(clinical_role: str) -> list[str]:
    """Return an explicit role contract; unknown registry roles fail closed."""

    try:
        return list(ROLE_ACTIVITY_CONTRACTS[clinical_role])
    except KeyError as exc:
        raise ValueError(
            f"No activity contract is defined for clinical role: {clinical_role}"
        ) from exc
