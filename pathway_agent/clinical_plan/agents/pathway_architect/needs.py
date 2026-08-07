"""Care-need parsing helpers for the clinical pathway architect."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    PATHWAY_DOMAIN_PACKS,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeed,
    CareNeedRequiredness,
    ClinicalPathwayFrame,
    PathwayDomainAssessment,
    PathwayDomainStatus,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import TreatmentActivityType
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError


def _validate_catalog_owner_activity_contracts(
    frame: ClinicalPathwayFrame,
    service_activity_contracts: dict[str, set[str]],
) -> None:
    """Require exact, routable owners and registry-role activity boundaries."""

    invalid_owners = [
        f"{need.need_id}={need.accountable_owner_type!r}"
        for need in frame.active_service_needs()
        if need.accountable_owner_type not in service_activity_contracts
    ]
    if invalid_owners:
        raise SchemaValidationError(
            "Active care needs must copy accountable_owner_type exactly from "
            "service_capability_catalog; invalid owners: " + ", ".join(invalid_owners)
        )
    invalid_activities = [
        (
            f"{need.need_id} assigns "
            f"{sorted(set(need.expected_activity_types) - service_activity_contracts[need.accountable_owner_type])} "
            f"to {need.accountable_owner_type}"
        )
        for need in frame.active_service_needs()
        if need.accountable_owner_type in service_activity_contracts
        and not set(need.expected_activity_types).issubset(
            service_activity_contracts[need.accountable_owner_type]
        )
    ]
    if invalid_activities:
        raise SchemaValidationError(
            "Care-need activity types exceed the selected registry service's "
            "professional role contract: " + "; ".join(invalid_activities)
        )


def _validate_activity_lifecycle_stages(frame: ClinicalPathwayFrame) -> None:
    """Reject one-owner needs that combine incompatible lifecycle stages."""

    lifecycle_by_activity = {
        "clinical_assessment": "assessment",
        "specialist_review": "assessment",
        "diagnostic_test": "assessment",
        "laboratory_test": "assessment",
        "diagnostic_imaging": "assessment",
        "diagnostic_result_review": "assessment",
        "preoperative_assessment": "preparation",
        "preoperative_preparation": "preparation",
        "medication": "delivery",
        "medication_prescription": "delivery",
        "medication_administration": "delivery",
        "non_pharmacological_treatment": "delivery",
        "pain_management": "delivery",
        "vte_prophylaxis": "delivery",
        "fluid_nutrition_management": "delivery",
        "anaesthesia": "delivery",
        "surgery": "delivery",
        "procedure": "delivery",
        "clinical_monitoring": "monitoring",
        "nursing_monitoring": "monitoring",
        "post_anaesthetic_recovery": "recovery",
        "postoperative_monitoring": "recovery",
        "rehabilitation": "recovery",
        "discharge": "transition",
        "follow_up": "transition",
        "safety_netting": "transition",
        "patient_education": "transition",
        "supported_self_management": "transition",
    }
    errors: list[str] = []
    for need in frame.active_service_needs():
        expected_stages = {
            lifecycle_by_activity[activity_type]
            for activity_type in need.expected_activity_types
            if activity_type in lifecycle_by_activity
        }
        if len(expected_stages) > 1:
            errors.append(
                f"{need.need_id} combines lifecycle stages {sorted(expected_stages)}"
            )
        elif expected_stages and need.lifecycle_stage not in expected_stages:
            errors.append(
                f"{need.need_id} uses lifecycle_stage={need.lifecycle_stage!r} but "
                f"its activity types require {next(iter(expected_stages))!r}"
            )
    if errors:
        raise SchemaValidationError(
            "Care needs must be atomic by lifecycle stage: " + "; ".join(errors)
        )


def _validate_domain_pack_coverage(frame: ClinicalPathwayFrame) -> None:
    expected: set[str] = set()
    for pack_id in [frame.primary_archetype, *frame.secondary_modules]:
        expected.update(PATHWAY_DOMAIN_PACKS.get(pack_id, []))
    returned = {item.domain_id for item in frame.pathway_domain_assessment}
    missing = expected - returned
    if missing:
        raise SchemaValidationError(
            f"ClinicalPathwayFrame omitted activated pathway domains: {sorted(missing)}"
        )


def _parse_need(data: JsonDict) -> CareNeed:
    try:
        requiredness = CareNeedRequiredness(_required_text(data, "requiredness"))
    except ValueError as exc:
        raise LLMResponseError("CareNeed has invalid requiredness") from exc
    distinct = data.get("requires_distinct_service")
    if not isinstance(distinct, bool):
        raise LLMResponseError("CareNeed requires_distinct_service must be boolean")
    capability_type = _required_text(data, "capability_type")
    clinical_intent = _required_text(data, "clinical_intent")
    lifecycle_stage = _required_text(data, "lifecycle_stage")
    return CareNeed(
        need_id=_required_text(data, "need_id"),
        phase_id=_required_text(data, "phase_id"),
        capability_type=capability_type,
        clinical_intent=clinical_intent,
        requiredness=requiredness,
        activation_condition=str(data.get("activation_condition") or "").strip(),
        trigger_evidence=(
            str(data.get("trigger_evidence") or "").strip()
            or "Architect clinical intent based on the supplied PatientState; "
            "specific evidence linkage requires clinician review: "
            + _required_text(data, "clinical_intent")
        ),
        preferred_owner_type=_required_text(data, "preferred_owner_type"),
        requires_distinct_service=distinct,
        treatment_option_id=_required_text(data, "treatment_option_id"),
        dependencies=_strings(data.get("dependencies"), "dependencies"),
        completion_expectation=_required_text(data, "completion_expectation"),
        domain_ids=_required_strings(data.get("domain_ids"), "domain_ids"),
        lifecycle_stage=lifecycle_stage,
        expected_activity_types=_normalise_expected_activity_types(
            _required_strings(
                data.get("expected_activity_types"), "expected_activity_types"
            ),
            lifecycle_stage=lifecycle_stage,
            capability_type=capability_type,
            clinical_intent=clinical_intent,
        ),
        accountable_owner_type=_required_text(data, "accountable_owner_type"),
    )


def _normalise_expected_activity_types(
    values: list[str],
    *,
    lifecycle_stage: str,
    capability_type: str = "",
    clinical_intent: str = "",
) -> list[str]:
    """Map common LLM phrases onto the controlled activity taxonomy."""

    allowed = {item.value for item in TreatmentActivityType}
    canonical: list[str] = []
    for raw in values:
        value = "_".join(
            part
            for part in "".join(
                character.lower() if character.isalnum() else "_" for character in raw
            ).split("_")
            if part
        )
        mapped: str | None
        if value == TreatmentActivityType.OTHER.value:
            mapped = _generic_activity_type_from_context(
                lifecycle_stage=lifecycle_stage,
                context=f"{capability_type} {clinical_intent}",
            )
        elif value in allowed:
            mapped = value
        elif "specimen" in value:
            mapped = TreatmentActivityType.LABORATORY_TEST.value
        elif "imaging" in value and any(
            term in value for term in ("interpret", "result", "report", "review")
        ):
            mapped = TreatmentActivityType.DIAGNOSTIC_RESULT_REVIEW.value
        elif "imaging" in value:
            mapped = TreatmentActivityType.DIAGNOSTIC_IMAGING.value
        elif any(
            term in value
            for term in (
                "laboratory_interpret",
                "laboratory_test_review",
                "result_interpret",
                "result_review",
            )
        ):
            mapped = TreatmentActivityType.DIAGNOSTIC_RESULT_REVIEW.value
        elif "laboratory" in value or value.startswith("test_"):
            mapped = TreatmentActivityType.LABORATORY_TEST.value
        elif "consent" in value or "capacity" in value:
            mapped = TreatmentActivityType.CONSENT_AND_CAPACITY.value
        elif "medication_recon" in value or "medicines_recon" in value:
            mapped = TreatmentActivityType.MEDICATION_RECONCILIATION.value
        elif "medication_admin" in value or "medicine_admin" in value:
            mapped = TreatmentActivityType.MEDICATION_ADMINISTRATION.value
        elif "patient_education" in value or value == "education":
            mapped = TreatmentActivityType.PATIENT_EDUCATION.value
        elif "safety_net" in value:
            mapped = TreatmentActivityType.SAFETY_NETTING.value
        elif "follow" in value:
            mapped = TreatmentActivityType.FOLLOW_UP.value
        elif "discharge" in value:
            mapped = TreatmentActivityType.DISCHARGE.value
        elif "mobil" in value or "rehabil" in value:
            mapped = TreatmentActivityType.REHABILITATION.value
        elif "pain" in value:
            mapped = TreatmentActivityType.PAIN_MANAGEMENT.value
        elif "wound" in value:
            mapped = TreatmentActivityType.POSTOPERATIVE_MONITORING.value
        elif any(term in value for term in ("vital", "observation", "monitor")):
            mapped = TreatmentActivityType.CLINICAL_MONITORING.value
        elif "intravenous" in value or "fluid" in value or "hydration" in value:
            mapped = TreatmentActivityType.FLUID_NUTRITION_MANAGEMENT.value
        elif "anaest" in value or "anest" in value:
            mapped = (
                TreatmentActivityType.PREOPERATIVE_ASSESSMENT.value
                if any(term in value for term in ("plan", "risk", "assess"))
                else TreatmentActivityType.ANAESTHESIA.value
            )
        elif "surg" in value or "operat" in value or "procedure" in value:
            mapped = TreatmentActivityType.SURGERY.value
        elif any(
            term in value
            for term in (
                "history",
                "physical_examination",
                "clinical_evaluation",
                "risk_evaluation",
                "risk_assessment",
                "risk_stratification",
            )
        ):
            mapped = TreatmentActivityType.CLINICAL_ASSESSMENT.value
        elif "clinical_review" in value or "specialist_review" in value:
            mapped = TreatmentActivityType.SPECIALIST_REVIEW.value
        elif any(
            term in value
            for term in ("documentation", "multidisciplinary_discussion", "handover")
        ):
            mapped = None
        elif "treatment" in value or "therapy" in value:
            mapped = TreatmentActivityType.NON_PHARMACOLOGICAL_TREATMENT.value
        else:
            mapped = TreatmentActivityType.OTHER.value
        if mapped == TreatmentActivityType.OTHER.value:
            mapped = _generic_activity_type_from_context(
                lifecycle_stage=lifecycle_stage,
                context=f"{capability_type} {clinical_intent}",
            )
        if mapped is not None and mapped not in canonical:
            canonical.append(mapped)
    if canonical:
        redundant_parent_types = {
            TreatmentActivityType.PROCEDURE.value: {
                TreatmentActivityType.SURGERY.value,
            },
            TreatmentActivityType.DIAGNOSTIC_TEST.value: {
                TreatmentActivityType.LABORATORY_TEST.value,
                TreatmentActivityType.DIAGNOSTIC_IMAGING.value,
            },
            TreatmentActivityType.CLINICAL_MONITORING.value: {
                TreatmentActivityType.NURSING_MONITORING.value,
                TreatmentActivityType.POSTOPERATIVE_MONITORING.value,
                TreatmentActivityType.POST_ANAESTHETIC_RECOVERY.value,
            },
            TreatmentActivityType.MEDICATION.value: {
                TreatmentActivityType.MEDICATION_PRESCRIPTION.value,
                TreatmentActivityType.MEDICATION_ADMINISTRATION.value,
                TreatmentActivityType.MEDICATION_REVIEW.value,
            },
        }
        present = set(canonical)
        return [
            item
            for item in canonical
            if not (
                item in redundant_parent_types
                and present.intersection(redundant_parent_types[item])
            )
        ]
    fallback = {
        "assessment": TreatmentActivityType.CLINICAL_ASSESSMENT.value,
        "preparation": TreatmentActivityType.PREOPERATIVE_PREPARATION.value,
        "delivery": TreatmentActivityType.OTHER.value,
        "monitoring": TreatmentActivityType.CLINICAL_MONITORING.value,
        "recovery": TreatmentActivityType.POSTOPERATIVE_MONITORING.value,
        "transition": TreatmentActivityType.DISCHARGE.value,
    }
    return [fallback.get(lifecycle_stage, TreatmentActivityType.OTHER.value)]


def _generic_activity_type_from_context(
    *,
    lifecycle_stage: str,
    context: str,
) -> str:
    """Resolve a generic model category without inventing clinical content."""

    text = " ".join(str(context).lower().replace("-", " ").split())
    if any(term in text for term in ("follow up", "appointment", "scheduled review")):
        return TreatmentActivityType.FOLLOW_UP.value
    if any(
        term in text
        for term in (
            "discharge",
            "transition of care",
            "transfer of care",
            "handover",
            "community support",
            "community care",
            "care coordination",
        )
    ):
        return TreatmentActivityType.DISCHARGE.value
    if "safety net" in text or "warning sign" in text:
        return TreatmentActivityType.SAFETY_NETTING.value
    if any(term in text for term in ("education", "advice", "teach")):
        return TreatmentActivityType.PATIENT_EDUCATION.value
    if any(term in text for term in ("medicine", "medication", "prescription")):
        return TreatmentActivityType.MEDICATION_REVIEW.value
    if any(term in text for term in ("monitor", "observation", "surveillance")):
        return TreatmentActivityType.CLINICAL_MONITORING.value
    if any(term in text for term in ("assessment", "evaluate", "evaluation")):
        return TreatmentActivityType.CLINICAL_ASSESSMENT.value
    fallback = {
        "assessment": TreatmentActivityType.CLINICAL_ASSESSMENT.value,
        "preparation": TreatmentActivityType.PREOPERATIVE_ASSESSMENT.value,
        "delivery": TreatmentActivityType.NON_PHARMACOLOGICAL_TREATMENT.value,
        "monitoring": TreatmentActivityType.CLINICAL_MONITORING.value,
        "recovery": TreatmentActivityType.POSTOPERATIVE_MONITORING.value,
        "transition": TreatmentActivityType.DISCHARGE.value,
    }
    return fallback.get(lifecycle_stage, TreatmentActivityType.OTHER.value)


def _parse_domain_assessment(data: JsonDict) -> PathwayDomainAssessment:
    try:
        status = PathwayDomainStatus(_required_text(data, "status"))
    except ValueError as exc:
        raise LLMResponseError("Pathway domain assessment has invalid status") from exc
    return PathwayDomainAssessment(
        domain_id=_required_text(data, "domain_id"),
        status=status,
        evidence_or_reason=_required_text(data, "evidence_or_reason"),
        care_need_ids=_strings(data.get("care_need_ids"), "care_need_ids"),
        activation_condition=str(data.get("activation_condition") or "").strip(),
    )


def _object_list(value: Any, field: str) -> list[JsonDict]:
    if not isinstance(value, list):
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must be an array"
        )
    if any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must contain objects"
        )
    return [dict(item) for item in value]


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(f"ClinicalPathwayArchitectAgent missing {field}")
    return value


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must be an array"
        )
    return [str(item).strip() for item in value if str(item).strip()]


def _required_strings(value: Any, field: str) -> list[str]:
    result = _strings(value, field)
    if not result:
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must not be empty"
        )
    return result


def _positive_int(data: JsonDict, field: str) -> int:
    value = data.get(field)
    if not isinstance(value, int) or value < 1:
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must be positive"
        )
    return value
