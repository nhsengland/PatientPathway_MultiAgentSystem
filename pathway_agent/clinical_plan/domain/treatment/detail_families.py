"""Canonical mapping from activity types to model-facing detail structures."""

from __future__ import annotations

from types import MappingProxyType

from pathway_agent.clinical_plan.domain.treatment.schemas import TreatmentActivityType

ACTIVITY_TYPES_BY_DETAIL_FAMILY = MappingProxyType(
    {
        "investigation": (
            TreatmentActivityType.DIAGNOSTIC_TEST,
            TreatmentActivityType.LABORATORY_TEST,
            TreatmentActivityType.DIAGNOSTIC_IMAGING,
            TreatmentActivityType.DIAGNOSTIC_RESULT_REVIEW,
        ),
        "medication": (
            TreatmentActivityType.MEDICATION,
            TreatmentActivityType.MEDICATION_RECONCILIATION,
            TreatmentActivityType.MEDICATION_PRESCRIPTION,
            TreatmentActivityType.MEDICATION_ADMINISTRATION,
            TreatmentActivityType.MEDICATION_REVIEW,
            TreatmentActivityType.PAIN_MANAGEMENT,
            TreatmentActivityType.VTE_PROPHYLAXIS,
        ),
        "monitoring": (
            TreatmentActivityType.CLINICAL_MONITORING,
            TreatmentActivityType.NURSING_MONITORING,
            TreatmentActivityType.POSTOPERATIVE_MONITORING,
            TreatmentActivityType.POST_ANAESTHETIC_RECOVERY,
        ),
        "procedure": (
            TreatmentActivityType.SURGERY,
            TreatmentActivityType.PROCEDURE,
            TreatmentActivityType.ANAESTHESIA,
        ),
        "nursing_care": (
            TreatmentActivityType.NURSING_CARE,
            TreatmentActivityType.PREOPERATIVE_PREPARATION,
        ),
        "fluid_nutrition": (TreatmentActivityType.FLUID_NUTRITION_MANAGEMENT,),
        "discharge_follow_up": (
            TreatmentActivityType.DISCHARGE,
            TreatmentActivityType.FOLLOW_UP,
            TreatmentActivityType.SAFETY_NETTING,
            TreatmentActivityType.PATIENT_EDUCATION,
            TreatmentActivityType.SUPPORTED_SELF_MANAGEMENT,
        ),
        "generic": (
            TreatmentActivityType.CLINICAL_ASSESSMENT,
            TreatmentActivityType.SPECIALIST_REVIEW,
            TreatmentActivityType.NON_PHARMACOLOGICAL_TREATMENT,
            TreatmentActivityType.PREOPERATIVE_ASSESSMENT,
            TreatmentActivityType.REHABILITATION,
            TreatmentActivityType.PALLIATIVE_OR_SUPPORTIVE_CARE,
            TreatmentActivityType.SHARED_DECISION_MAKING,
            TreatmentActivityType.CONSENT_AND_CAPACITY,
            TreatmentActivityType.OTHER,
        ),
    }
)

_ACTIVITY_DETAIL_FAMILY_ENTRIES = [
    (activity_type, detail_family)
    for detail_family, activity_types in ACTIVITY_TYPES_BY_DETAIL_FAMILY.items()
    for activity_type in activity_types
]
_ACTIVITY_DETAIL_FAMILY_BY_TYPE = dict(_ACTIVITY_DETAIL_FAMILY_ENTRIES)
if len(_ACTIVITY_DETAIL_FAMILY_ENTRIES) != len(_ACTIVITY_DETAIL_FAMILY_BY_TYPE) or set(
    _ACTIVITY_DETAIL_FAMILY_BY_TYPE
) != set(TreatmentActivityType):
    missing = sorted(
        item.value
        for item in set(TreatmentActivityType) - set(_ACTIVITY_DETAIL_FAMILY_BY_TYPE)
    )
    duplicate_values = sorted(
        {
            activity_type.value
            for activity_type, _ in _ACTIVITY_DETAIL_FAMILY_ENTRIES
            if sum(item == activity_type for item, _ in _ACTIVITY_DETAIL_FAMILY_ENTRIES)
            > 1
        }
    )
    raise RuntimeError(
        "Activity detail-family mapping must cover every TreatmentActivityType: "
        f"missing={missing}, duplicates={duplicate_values}"
    )


def detail_family_for_activity(activity_type: TreatmentActivityType) -> str:
    """Return the sole detail structure owned by one controlled activity type."""

    return _ACTIVITY_DETAIL_FAMILY_BY_TYPE[activity_type]


__all__ = [
    "ACTIVITY_TYPES_BY_DETAIL_FAMILY",
    "detail_family_for_activity",
]
