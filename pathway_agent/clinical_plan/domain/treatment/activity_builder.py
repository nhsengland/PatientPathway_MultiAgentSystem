"""Parse ClinicalAgent activity JSON into the canonical clinical schema."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeed,
    CareNeedRequiredness,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ActivityDecisionStatus,
    ActivityDuration,
    ActivityDurationStatus,
    ActivityIntegrationStatus,
    ClinicalActivity,
    DischargeFollowUpDetail,
    FluidNutritionDetail,
    GenericActivityDetail,
    InvestigationDetail,
    MedicationDetail,
    MonitoringDetail,
    NursingCareDetail,
    ProcedureDetail,
    TreatmentActivityType,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError

REQUIRED_ACTIVITY_FIELDS = (
    "activity_name",
    "care_need_id",
    "phase_id",
    "activity_type",
    "treatment_option_id",
    "responsible_agent_id",
    "responsible_service",
    "domain_ids",
    "semantic_scope_key",
    "accountability_role",
    "source_specificity",
    "clinical_purpose",
    "clinical_rationale",
    "decision_status",
    "activation_status",
    "activation_condition",
    "sequence",
    "timing",
    "activity_duration",
    "clinical_setting_or_location_need",
    "patient_participation",
    "communication_or_consent_requirements",
    "prerequisites",
    "dependencies",
    "completion_criteria",
    "monitoring",
    "escalation_criteria",
    "evidence_references",
    "resource_needs_for_next_layer",
    "clinician_review_items",
    "activity_detail",
)


def activity_from_agent_output(
    data: JsonDict,
    *,
    activity_id: str,
    expected_agent_id: str,
    allowed_services: set[str],
    assigned_needs: dict[str, CareNeed],
    allowed_protocol_ids: set[str],
) -> ClinicalActivity:
    """Parse one activity object using only audited, deterministic normalisation."""

    missing = [
        field
        for field in REQUIRED_ACTIVITY_FIELDS
        if field != "activity_detail" and field not in data
    ]
    if missing:
        raise LLMResponseError(
            f"ClinicalAgent activity missing fields: {', '.join(missing)}"
        )
    if str(data["responsible_agent_id"]) != expected_agent_id:
        raise LLMResponseError(
            f"Activity {activity_id} has the wrong responsible_agent_id"
        )
    service = str(data["responsible_service"]).strip()
    if service not in allowed_services:
        raise LLMResponseError(
            f"Activity {activity_id} references an unassigned service: {service}"
        )
    activity_type = _activity_type(data["activity_type"], activity_id)
    need_id = str(data["care_need_id"]).strip()
    need = assigned_needs.get(need_id)
    if need is None:
        raise LLMResponseError(
            f"Activity {activity_id} references unassigned care need: {need_id}"
        )
    # care_need_id is the authoritative assignment. Phase and treatment-option
    # references are copied from that reviewed need so a model transcription
    # error cannot move an activity across pathway branches.
    option_id = need.treatment_option_id
    decision_status = _decision_status(data["decision_status"])
    expected_activation = (
        ActivityActivationStatus.CONDITIONAL
        if need.requiredness == CareNeedRequiredness.CONDITIONAL
        else ActivityActivationStatus.ACTIVE
    )
    # The reviewed pathway frame is authoritative for activation. Do not let a
    # specialist contribution promote a conditional branch to active or
    # paraphrase its trigger.
    activation_status = expected_activation
    activation_condition = (
        need.activation_condition
        if expected_activation == ActivityActivationStatus.CONDITIONAL
        else ""
    )
    sequence = data["sequence"]
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise LLMResponseError(f"Activity {activity_id} sequence must be positive")
    patient_participation = _strings(
        data["patient_participation"], "patient_participation"
    )
    communication_requirements = _strings(
        data["communication_or_consent_requirements"],
        "communication_or_consent_requirements",
    )
    clinician_review_items = _strings(
        data["clinician_review_items"], "clinician_review_items"
    )
    patient_facing_types = {
        TreatmentActivityType.SHARED_DECISION_MAKING,
        TreatmentActivityType.CONSENT_AND_CAPACITY,
        TreatmentActivityType.PATIENT_EDUCATION,
        TreatmentActivityType.SUPPORTED_SELF_MANAGEMENT,
    }
    if activity_type in patient_facing_types and not patient_participation:
        patient_participation = [
            "Patient participation is required for this patient-facing activity: "
            + _required_text(data, "clinical_purpose")
        ]
        clinician_review_items.append(
            "Parser restored omitted patient-participation metadata from the "
            "activity's stated clinical purpose; clinician review is required."
        )
    activity_duration = _activity_duration(
        data["activity_duration"],
        activity_id=activity_id,
    )
    detail = _activity_detail(
        data.get("activity_detail") or {},
        activity_type,
        allowed_protocol_ids=allowed_protocol_ids,
        fallback_description=str(data["clinical_purpose"]).strip(),
        fallback_monitoring=_strings(data["monitoring"], "monitoring"),
        fallback_timing=str(data["timing"]).strip(),
        fallback_completion_criteria=_strings(
            data["completion_criteria"], "completion_criteria"
        ),
    )
    activity = ClinicalActivity(
        activity_id=activity_id,
        care_need_id=need_id,
        phase_id=need.phase_id,
        activity_name=str(data["activity_name"]).strip(),
        activity_type=activity_type,
        treatment_option_id=option_id,
        responsible_agent_id=expected_agent_id,
        responsible_service=service,
        domain_ids=list(need.domain_ids),
        semantic_scope_key=_required_text(data, "semantic_scope_key"),
        accountability_role=_required_text(data, "accountability_role"),
        source_specificity=_required_text(data, "source_specificity"),
        clinical_purpose=str(data["clinical_purpose"]).strip(),
        clinical_rationale=str(data["clinical_rationale"]).strip(),
        decision_status=decision_status,
        activation_status=activation_status,
        activation_condition=activation_condition,
        sequence=sequence,
        timing=str(data["timing"]).strip(),
        activity_duration=activity_duration,
        clinical_setting_or_location_need=str(
            data["clinical_setting_or_location_need"]
        ).strip(),
        patient_participation=patient_participation,
        communication_or_consent_requirements=communication_requirements,
        prerequisites=_strings(data["prerequisites"], "prerequisites"),
        dependencies=_strings(data["dependencies"], "dependencies"),
        completion_criteria=_strings(
            data["completion_criteria"], "completion_criteria"
        ),
        monitoring=_strings(data["monitoring"], "monitoring"),
        escalation_criteria=_strings(
            data["escalation_criteria"], "escalation_criteria"
        ),
        evidence_references=_strings(
            data["evidence_references"], "evidence_references"
        ),
        resource_needs_for_next_layer=_strings(
            data["resource_needs_for_next_layer"],
            "resource_needs_for_next_layer",
        ),
        clinician_review_items=clinician_review_items,
        activity_detail=detail,
        integration_status=ActivityIntegrationStatus.INCLUDED_WITH_CLINICIAN_REVIEW,
    )
    activity.validate()
    return activity


def _activity_duration(value: Any, *, activity_id: str) -> ActivityDuration:
    if not isinstance(value, dict):
        raise LLMResponseError(
            f"Activity {activity_id} activity_duration must be an object"
        )
    required = {
        "status",
        "minutes_per_occurrence",
        "occurrence_count",
        "estimation_rationale",
    }
    missing = sorted(required - set(value))
    if missing:
        raise LLMResponseError(
            f"Activity {activity_id} activity_duration missing fields: "
            + ", ".join(missing)
        )
    extra = sorted(set(value) - required)
    if extra:
        raise LLMResponseError(
            f"Activity {activity_id} activity_duration has unexpected fields: "
            + ", ".join(extra)
        )
    rationale = value["estimation_rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        raise LLMResponseError(
            f"Activity {activity_id} activity_duration.estimation_rationale "
            "must be non-empty text"
        )
    raw_status = str(value["status"] or "").strip().lower()
    try:
        status = ActivityDurationStatus(raw_status)
    except ValueError as exc:
        raise LLMResponseError(
            f"Activity {activity_id} activity_duration has invalid status"
        ) from exc
    duration = ActivityDuration(
        status=status,
        minutes_per_occurrence=_optional_positive_integer(
            value["minutes_per_occurrence"],
            activity_id=activity_id,
            field="minutes_per_occurrence",
        ),
        occurrence_count=_optional_positive_integer(
            value["occurrence_count"],
            activity_id=activity_id,
            field="occurrence_count",
        ),
        estimation_rationale=rationale.strip(),
    )
    try:
        duration.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(
            f"Activity {activity_id} has invalid activity_duration: {exc}"
        ) from exc
    return duration


def _optional_positive_integer(
    value: Any,
    *,
    activity_id: str,
    field: str,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise LLMResponseError(
            f"Activity {activity_id} activity_duration.{field} "
            "must be a positive integer or null"
        )
    return value


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(f"ClinicalAgent activity missing {field}")
    return value


def _activity_type(value: Any, activity_id: str) -> TreatmentActivityType:
    raw = str(value or "").strip().lower()
    aliases = {
        # Models occasionally copy a typed-detail discriminator into this field.
        # These mappings are structural synonyms and do not add clinical content.
        "investigation": TreatmentActivityType.DIAGNOSTIC_TEST,
        "monitoring": TreatmentActivityType.CLINICAL_MONITORING,
        "discharge_follow_up": TreatmentActivityType.FOLLOW_UP,
        "fluid_nutrition": TreatmentActivityType.FLUID_NUTRITION_MANAGEMENT,
        "generic": TreatmentActivityType.OTHER,
    }
    try:
        return TreatmentActivityType(raw)
    except ValueError as exc:
        canonical = aliases.get(raw)
        if canonical is not None:
            return canonical
        raise LLMResponseError(
            f"Activity {activity_id} has an unknown activity_type: {value}"
        ) from exc


def _decision_status(value: Any) -> ActivityDecisionStatus:
    raw = str(value or "").strip().lower()
    try:
        return ActivityDecisionStatus(raw)
    except ValueError as exc:
        if raw in {"conditional", "active", "planned", "pending", "required"}:
            return ActivityDecisionStatus.PENDING_RESPONSIBLE_CLINICIAN_CONFIRMATION
        raise LLMResponseError(
            f"ClinicalAgent has invalid decision_status: {value}"
        ) from exc


def _activity_detail(
    value: Any,
    activity_type: TreatmentActivityType,
    *,
    allowed_protocol_ids: set[str],
    fallback_description: str = "",
    fallback_monitoring: list[str] | None = None,
    fallback_timing: str = "",
    fallback_completion_criteria: list[str] | None = None,
):
    if not isinstance(value, dict):
        raise LLMResponseError("ClinicalAgent activity_detail must be an object")
    detail_type = str(value.get("detail_type") or "").strip()
    investigation_types = {
        TreatmentActivityType.DIAGNOSTIC_TEST,
        TreatmentActivityType.LABORATORY_TEST,
        TreatmentActivityType.DIAGNOSTIC_IMAGING,
        TreatmentActivityType.DIAGNOSTIC_RESULT_REVIEW,
    }
    medication_types = {
        TreatmentActivityType.MEDICATION,
        TreatmentActivityType.MEDICATION_PRESCRIPTION,
        TreatmentActivityType.MEDICATION_ADMINISTRATION,
        TreatmentActivityType.MEDICATION_REVIEW,
        TreatmentActivityType.MEDICATION_RECONCILIATION,
        TreatmentActivityType.PAIN_MANAGEMENT,
        TreatmentActivityType.VTE_PROPHYLAXIS,
    }
    fluid_nutrition_types = {
        TreatmentActivityType.FLUID_NUTRITION_MANAGEMENT,
    }
    monitoring_types = {
        TreatmentActivityType.CLINICAL_MONITORING,
        TreatmentActivityType.NURSING_MONITORING,
        TreatmentActivityType.POSTOPERATIVE_MONITORING,
        TreatmentActivityType.POST_ANAESTHETIC_RECOVERY,
    }
    procedure_types = {
        TreatmentActivityType.SURGERY,
        TreatmentActivityType.PROCEDURE,
        TreatmentActivityType.ANAESTHESIA,
    }
    nursing_types = {
        TreatmentActivityType.NURSING_CARE,
        TreatmentActivityType.PREOPERATIVE_PREPARATION,
    }
    discharge_types = {
        TreatmentActivityType.DISCHARGE,
        TreatmentActivityType.FOLLOW_UP,
        TreatmentActivityType.SAFETY_NETTING,
        TreatmentActivityType.PATIENT_EDUCATION,
        TreatmentActivityType.SUPPORTED_SELF_MANAGEMENT,
    }
    generic_types = {
        TreatmentActivityType.CLINICAL_ASSESSMENT,
        TreatmentActivityType.SPECIALIST_REVIEW,
        TreatmentActivityType.NON_PHARMACOLOGICAL_TREATMENT,
        TreatmentActivityType.PREOPERATIVE_ASSESSMENT,
        TreatmentActivityType.REHABILITATION,
        TreatmentActivityType.PALLIATIVE_OR_SUPPORTIVE_CARE,
        TreatmentActivityType.SHARED_DECISION_MAKING,
        TreatmentActivityType.CONSENT_AND_CAPACITY,
        TreatmentActivityType.OTHER,
    }
    expected = (
        "investigation"
        if activity_type in investigation_types
        else "medication"
        if activity_type in medication_types
        else "fluid_nutrition"
        if activity_type in fluid_nutrition_types
        else "monitoring"
        if activity_type in monitoring_types
        else "procedure"
        if activity_type in procedure_types
        else "nursing_care"
        if activity_type in nursing_types
        else "discharge_follow_up"
        if activity_type in discharge_types
        else "generic"
        if activity_type in generic_types
        else detail_type
    )
    if expected == "generic":
        return GenericActivityDetail(
            detail_type="generic",
            description=(
                str(value.get("description") or "").strip() or fallback_description
            ),
            delivery_requirements=_strings(
                value.get("delivery_requirements"),
                "delivery_requirements",
            ),
        )
    if expected == "monitoring":
        # Monitoring intent is duplicated in required top-level fields. When a
        # model mistakenly uses another detail contract, project only those
        # already supplied facts into MonitoringDetail; validation still fails
        # if parameters/frequency/duration remain absent.
        parameters_source = (
            value.get("parameters")
            or value.get("care_components")
            or fallback_monitoring
            or fallback_description
            or []
        )
        timing_fallback = fallback_timing.strip()
        return MonitoringDetail(
            detail_type="monitoring",
            parameters=_strings(parameters_source, "parameters"),
            frequency=str(value.get("frequency") or timing_fallback).strip(),
            duration=str(value.get("duration") or timing_fallback).strip(),
            targets=_strings(
                value.get("targets") or fallback_completion_criteria or [],
                "targets",
            ),
        )
    if expected == "nursing_care":
        return NursingCareDetail(
            detail_type="nursing_care",
            care_components=_strings(
                value.get("care_components") or fallback_description,
                "care_components",
            ),
            frequency=str(value.get("frequency") or fallback_timing).strip(),
            documentation_requirements=_strings(
                value.get("documentation_requirements")
                or fallback_completion_criteria
                or [],
                "documentation_requirements",
            ),
            handover_requirements=_strings(
                value.get("handover_requirements") or [],
                "handover_requirements",
            ),
        )
    if expected == "procedure" and detail_type != expected:
        # The activity_type and assigned care need are authoritative. Models
        # sometimes emit a generic/nursing discriminator for an otherwise
        # complete operative activity; project only text already present in
        # that activity rather than discarding it or inventing a procedure.
        description = (
            str(value.get("description") or value.get("approach") or "").strip()
            or fallback_description
        )
        return ProcedureDetail(
            detail_type="procedure",
            indication=(
                str(value.get("indication") or "").strip() or fallback_description
            ),
            approach=description,
            contingency_plan=_strings(
                value.get("contingency_plan"), "contingency_plan"
            ),
            intraoperative_or_procedural_decisions=_strings(
                value.get("intraoperative_or_procedural_decisions"),
                "intraoperative_or_procedural_decisions",
            ),
            specimen_disposition=_strings(
                value.get("specimen_disposition"), "specimen_disposition"
            ),
        )
    if detail_type != expected:
        detail_type = expected
    if detail_type == "investigation":
        return InvestigationDetail(
            detail_type=detail_type,
            test_or_specimen=_text_or(value, "test_or_specimen", fallback_description),
            urgency=_text_or(value, "urgency", fallback_timing),
            ordering_responsibility=_text_or(
                value,
                "ordering_responsibility",
                "Responsible requesting clinician to assess and confirm",
            ),
            performance_responsibility=_text_or(
                value,
                "performance_responsibility",
                "Authorised diagnostic professional or service",
            ),
            interpretation_responsibility=_text_or(
                value,
                "interpretation_responsibility",
                "Responsible diagnostic specialist or requesting clinician",
            ),
            action_responsibility=_text_or(
                value,
                "action_responsibility",
                "Responsible treating clinician",
            ),
        )
    if detail_type == "medication":
        protocol_reference_ids = _protocol_reference_ids(
            value,
            allowed_protocol_ids=allowed_protocol_ids,
        )
        supplied_medicine = str(value.get("medicine_or_class") or "").strip()
        order_specificity = _order_specificity(
            value,
            protocol_reference_ids=protocol_reference_ids,
        )
        if not supplied_medicine:
            order_specificity = "therapeutic_intent_or_class"
        return MedicationDetail(
            detail_type=detail_type,
            therapeutic_intent=_text_or(
                value, "therapeutic_intent", fallback_description
            ),
            medicine_or_class=(
                supplied_medicine
                or "Unspecified medicine or therapeutic class; responsible prescriber confirmation required"
            ),
            prescribing_responsibility=_text_or(
                value,
                "prescribing_responsibility",
                "Responsible authorised prescriber to assess and confirm",
            ),
            administration_responsibility=_text_or(
                value,
                "administration_responsibility",
                "Authorised administering professional after a valid prescription",
            ),
            timing_window=_text_or(value, "timing_window", fallback_timing),
            adjustment_or_stop_rules=_strings(
                value.get("adjustment_or_stop_rules"), "adjustment_or_stop_rules"
            ),
            order_specificity=order_specificity,
            protocol_reference_ids=protocol_reference_ids,
        )
    if detail_type == "procedure":
        return ProcedureDetail(
            detail_type=detail_type,
            indication=_text_or(value, "indication", fallback_description),
            approach=_text_or(
                value,
                "approach",
                "Procedure approach to be confirmed by the responsible procedural clinician",
            ),
            contingency_plan=_strings(
                value.get("contingency_plan"), "contingency_plan"
            ),
            intraoperative_or_procedural_decisions=_strings(
                value.get("intraoperative_or_procedural_decisions"),
                "intraoperative_or_procedural_decisions",
            ),
            specimen_disposition=_strings(
                value.get("specimen_disposition"), "specimen_disposition"
            ),
        )
    if detail_type == "nursing_care":
        return NursingCareDetail(
            detail_type=detail_type,
            care_components=_strings(
                value.get("care_components") or fallback_description,
                "care_components",
            ),
            frequency=_text_or(value, "frequency", fallback_timing),
            documentation_requirements=_strings(
                value.get("documentation_requirements")
                or fallback_completion_criteria
                or [],
                "documentation_requirements",
            ),
            handover_requirements=_strings(
                value.get("handover_requirements"), "handover_requirements"
            ),
        )
    if detail_type == "fluid_nutrition":
        protocol_reference_ids = _protocol_reference_ids(
            value,
            allowed_protocol_ids=allowed_protocol_ids,
        )
        supplied_strategy = str(value.get("strategy") or "").strip()
        order_specificity = _order_specificity(
            value,
            protocol_reference_ids=protocol_reference_ids,
        )
        if not supplied_strategy:
            # A generic confirmation placeholder must never be represented as
            # an exact protocol order, even when the model supplied a protocol
            # reference elsewhere in the detail object.
            order_specificity = "therapeutic_intent_or_class"
            protocol_reference_ids = []
        return FluidNutritionDetail(
            detail_type=detail_type,
            indication=_text_or(value, "indication", fallback_description),
            strategy=(
                supplied_strategy
                or "Patient-specific fluid or nutrition strategy to be confirmed by the responsible clinician"
            ),
            balance_or_nutrition_targets=_strings(
                value.get("balance_or_nutrition_targets")
                or fallback_monitoring
                or fallback_completion_criteria
                or [],
                "balance_or_nutrition_targets",
            ),
            review_conditions=_strings(
                value.get("review_conditions") or fallback_completion_criteria or [],
                "review_conditions",
            ),
            order_specificity=order_specificity,
            protocol_reference_ids=protocol_reference_ids,
        )
    if detail_type == "discharge_follow_up":
        readiness_criteria = _strings(
            value.get("readiness_criteria"), "readiness_criteria"
        )
        education_items = _strings(value.get("education_items"), "education_items")
        follow_up_actions = _strings(
            value.get("follow_up_actions"), "follow_up_actions"
        )
        safety_netting = _strings(value.get("safety_netting"), "safety_netting")
        if not any(
            [readiness_criteria, education_items, follow_up_actions, safety_netting]
        ):
            readiness_criteria = list(fallback_completion_criteria or [])
        return DischargeFollowUpDetail(
            detail_type=detail_type,
            readiness_criteria=readiness_criteria,
            education_items=education_items,
            follow_up_actions=follow_up_actions,
            safety_netting=safety_netting,
        )
    if detail_type == "generic":
        return GenericActivityDetail(
            detail_type=detail_type,
            description=_text(value, "description"),
            delivery_requirements=_strings(
                value.get("delivery_requirements"), "delivery_requirements"
            ),
        )
    raise LLMResponseError(f"Unknown ClinicalAgent activity detail type: {detail_type}")


def _text(value: dict[str, Any], field: str) -> str:
    text = str(value.get(field) or "").strip()
    if not text:
        raise LLMResponseError(f"ClinicalAgent activity_detail missing {field}")
    return text


def _text_or(value: dict[str, Any], field: str, fallback: str) -> str:
    text = str(value.get(field) or "").strip()
    return text or str(fallback).strip()


def _protocol_reference_ids(
    value: dict[str, Any],
    *,
    allowed_protocol_ids: set[str],
) -> list[str]:
    references = _strings(
        value.get("protocol_reference_ids"),
        "protocol_reference_ids",
    )
    unknown = set(references) - allowed_protocol_ids
    if unknown:
        raise LLMResponseError(
            "ClinicalAgent activity_detail references unavailable protocols: "
            f"{sorted(unknown)}"
        )
    return references


def _order_specificity(
    value: dict[str, Any],
    *,
    protocol_reference_ids: list[str],
) -> str:
    raw = str(value.get("order_specificity") or "").strip()
    if protocol_reference_ids:
        if raw not in {"", "exact_protocol_order"}:
            raise LLMResponseError(
                "Protocol-backed activity_detail must use exact_protocol_order"
            )
        return "exact_protocol_order"
    if raw == "exact_protocol_order":
        raise LLMResponseError(
            "Exact protocol order requires an available protocol reference"
        )
    return "therapeutic_intent_or_class"


def _strings(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if not isinstance(value, list):
        raise LLMResponseError(f"ClinicalAgent activity {field} must be an array")
    return [str(item).strip() for item in value if str(item).strip()]
