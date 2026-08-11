"""Strictly parse one ClinicalAgent activity without semantic repair."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.domain.pathway.schemas import PathwayRoute
from pathway_agent.clinical_plan.domain.services.schemas import (
    RouteServiceAssignment,
    SelectedService,
    ServiceInvolvementStatus,
)
from pathway_agent.clinical_plan.domain.treatment.detail_families import (
    detail_family_for_activity,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ActivityCompletionAndSafety,
    ActivityDeliveryRequirements,
    ActivityDependencies,
    ActivityDuration,
    ActivityDurationStatus,
    ActivityResponsibility,
    ActivityTiming,
    ClinicalActivity,
    DischargeFollowUpDetail,
    FluidNutritionDetail,
    GenericActivityDetail,
    InvestigationDetail,
    MedicationDetail,
    MonitoringDetail,
    NursingCareDetail,
    PathwayActivityMapping,
    ProcedureDetail,
    TreatmentActivityType,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError

ACTIVITY_FIELDS = {
    "pathway_mapping",
    "activity_name",
    "activity_type",
    "clinical_rationale",
    "responsibilities",
    "clinical_timing",
    "delivery_requirements",
    "completion_and_safety",
    "detail",
}


def activity_from_agent_output(
    data: JsonDict,
    *,
    activity_id: str,
    sequence: int,
    expected_agent_id: str,
    service: SelectedService,
    route_assignment: RouteServiceAssignment,
    route: PathwayRoute,
    allowed_activity_types: set[str],
) -> ClinicalActivity:
    """Validate one model activity and inject deterministic assignment metadata."""

    _require_exact_fields(data, ACTIVITY_FIELDS, location=f"activity {activity_id}")
    mapping_data = _object(data["pathway_mapping"], "pathway_mapping")
    _require_exact_fields(
        mapping_data,
        {"route_id", "step_id", "care_need_ids"},
        location="pathway_mapping",
    )
    route_id = _required_text(mapping_data, "route_id")
    if route_id != route_assignment.route_id:
        raise LLMResponseError(
            f"Activity {activity_id} references route {route_id} outside its assignment"
        )
    if route_id != route.route_id:
        raise LLMResponseError(
            f"Activity {activity_id} references route {route_id} outside "
            f"the current route {route.route_id}"
        )
    step_id = _required_text(mapping_data, "step_id")
    step = next((item for item in route.steps if item.step_id == step_id), None)
    if step is None:
        raise LLMResponseError(
            f"Activity {activity_id} step {step_id} is outside route {route_id}"
        )
    care_need_ids = _strings(mapping_data["care_need_ids"], "care_need_ids")
    step_need_ids = {need.need_id for need in step.care_needs}
    unknown_mapping_needs = set(care_need_ids) - step_need_ids
    if unknown_mapping_needs:
        raise LLMResponseError(
            f"Activity {activity_id} care needs are outside step {step_id}: "
            f"{sorted(unknown_mapping_needs)}"
        )

    activity_type = _activity_type(data["activity_type"], activity_id)
    if activity_type.value not in allowed_activity_types:
        raise LLMResponseError(
            f"Activity {activity_id} type {activity_type.value} is outside the "
            "selected Registry agent profile"
        )

    responsibilities = _responsibilities(data["responsibilities"])
    timing_data = _object(data["clinical_timing"], "clinical_timing")
    _require_exact_fields(
        timing_data,
        {"urgency", "clinical_window", "timing_rationale"},
        location="clinical_timing",
    )
    timing_urgency = _required_text(timing_data, "urgency").lower()
    clinical_window = _optional_text(timing_data, "clinical_window")
    timing_rationale = _optional_text(timing_data, "timing_rationale")
    delivery_data = _object(data["delivery_requirements"], "delivery_requirements")
    _require_exact_fields(
        delivery_data,
        {"clinical_setting", "required_capabilities"},
        location="delivery_requirements",
    )
    safety_data = _object(data["completion_and_safety"], "completion_and_safety")
    _require_exact_fields(
        safety_data,
        {"completion_criteria", "monitoring", "escalation_criteria"},
        location="completion_and_safety",
    )

    service_condition = (
        route_assignment.activation_condition
        if route_assignment.involvement_status == ServiceInvolvementStatus.CONDITIONAL
        else ""
    )
    activation_condition = _combine_activation_conditions(
        route.activation_condition,
        service_condition,
    )
    conditional = bool(activation_condition)
    activity = ClinicalActivity(
        activity_id=activity_id,
        pathway_mapping=PathwayActivityMapping(
            route_id=route_id,
            step_id=step_id,
            care_need_ids=care_need_ids,
        ),
        activity_name=_required_text(data, "activity_name"),
        activity_type=activity_type,
        clinical_rationale=_required_text(data, "clinical_rationale"),
        responsibilities=responsibilities,
        timing=ActivityTiming(
            urgency=timing_urgency,
            clinical_window=clinical_window,
            timing_rationale=timing_rationale,
            duration=ActivityDuration(
                status=ActivityDurationStatus.UNKNOWN,
                minutes_per_occurrence=None,
                occurrence_count=None,
                estimation_rationale=(
                    "Execution duration is intentionally not estimated by ClinicalAgent."
                ),
            ),
        ),
        delivery_requirements=ActivityDeliveryRequirements(
            clinical_setting=_required_text(delivery_data, "clinical_setting"),
            required_capabilities=_strings(
                delivery_data["required_capabilities"],
                "delivery_requirements.required_capabilities",
            ),
        ),
        dependencies=ActivityDependencies(
            care_need_ids=[],
            clinical_prerequisites=[],
        ),
        completion_and_safety=ActivityCompletionAndSafety(
            completion_criteria=_strings(
                safety_data["completion_criteria"],
                "completion_and_safety.completion_criteria",
            ),
            monitoring=_strings(
                safety_data["monitoring"], "completion_and_safety.monitoring"
            ),
            escalation_criteria=_strings(
                safety_data["escalation_criteria"],
                "completion_and_safety.escalation_criteria",
            ),
        ),
        detail=_activity_detail(data["detail"], activity_type),
        responsible_agent_id=expected_agent_id,
        responsible_service_code=service.code,
        responsible_service_name=service.title,
        clinical_priority=route_assignment.priority,
        activation_status=(
            ActivityActivationStatus.CONDITIONAL
            if conditional
            else ActivityActivationStatus.ACTIVE
        ),
        activation_condition=activation_condition,
        sequence=sequence,
    )
    try:
        activity.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(
            f"ClinicalAgent returned invalid activity {activity_id}: {exc}"
        ) from exc
    return activity


def _combine_activation_conditions(
    route_condition: str,
    service_condition: str,
) -> str:
    """Compose route and service-local gates without merging their identities."""

    route_gate = route_condition.strip()
    service_gate = service_condition.strip()
    if route_gate and service_gate:
        if route_gate.casefold() == service_gate.casefold():
            return route_gate
        return f"{route_gate}; within that route: {service_gate}"
    return route_gate or service_gate


def _activity_detail(value: Any, activity_type: TreatmentActivityType):
    data = _object(value, "detail")
    detail_type = detail_family_for_activity(activity_type)
    if detail_type == "investigation":
        _require_exact_fields(
            data,
            {"test_or_specimen", "urgency", "result_action"},
            location="detail",
        )
        return InvestigationDetail(
            detail_type=detail_type,
            test_or_specimen=_required_text(data, "test_or_specimen"),
            urgency=_required_text(data, "urgency"),
            result_action=_required_text(data, "result_action"),
        )
    if detail_type == "medication":
        _require_exact_fields(
            data,
            {
                "therapeutic_intent",
                "medicine_or_class",
                "timing_window",
                "adjustment_or_stop_rules",
            },
            location="detail",
        )
        return MedicationDetail(
            detail_type=detail_type,
            therapeutic_intent=_required_text(data, "therapeutic_intent"),
            medicine_or_class=_required_text(data, "medicine_or_class"),
            timing_window=_required_text(data, "timing_window"),
            adjustment_or_stop_rules=_strings(
                data["adjustment_or_stop_rules"], "adjustment_or_stop_rules"
            ),
        )
    if detail_type == "monitoring":
        _require_exact_fields(
            data,
            {"parameters", "frequency", "duration", "targets"},
            location="detail",
        )
        return MonitoringDetail(
            detail_type=detail_type,
            parameters=_strings(data["parameters"], "parameters"),
            frequency=_required_text(data, "frequency"),
            duration=_required_text(data, "duration"),
            targets=_strings(data["targets"], "targets"),
        )
    if detail_type == "procedure":
        _require_exact_fields(
            data,
            {"indication", "approach", "contingencies"},
            location="detail",
        )
        return ProcedureDetail(
            detail_type=detail_type,
            indication=_required_text(data, "indication"),
            approach=_required_text(data, "approach"),
            contingencies=_strings(data["contingencies"], "contingencies"),
        )
    if detail_type == "nursing_care":
        _require_exact_fields(
            data,
            {"care_components", "frequency", "handover_requirements"},
            location="detail",
        )
        return NursingCareDetail(
            detail_type=detail_type,
            care_components=_strings(data["care_components"], "care_components"),
            frequency=_required_text(data, "frequency"),
            handover_requirements=_strings(
                data["handover_requirements"], "handover_requirements"
            ),
        )
    if detail_type == "fluid_nutrition":
        _require_exact_fields(
            data,
            {"indication", "strategy", "targets", "review_conditions"},
            location="detail",
        )
        return FluidNutritionDetail(
            detail_type=detail_type,
            indication=_required_text(data, "indication"),
            strategy=_required_text(data, "strategy"),
            targets=_strings(data["targets"], "targets"),
            review_conditions=_strings(data["review_conditions"], "review_conditions"),
        )
    if detail_type == "discharge_follow_up":
        _require_exact_fields(
            data,
            {
                "readiness_criteria",
                "education_items",
                "follow_up_actions",
                "safety_netting",
            },
            location="detail",
        )
        return DischargeFollowUpDetail(
            detail_type=detail_type,
            readiness_criteria=_strings(
                data["readiness_criteria"], "readiness_criteria"
            ),
            education_items=_strings(data["education_items"], "education_items"),
            follow_up_actions=_strings(data["follow_up_actions"], "follow_up_actions"),
            safety_netting=_strings(data["safety_netting"], "safety_netting"),
        )
    _require_exact_fields(data, {"description"}, location="detail")
    return GenericActivityDetail(
        detail_type="generic",
        description=_required_text(data, "description"),
    )


def _activity_type(value: Any, activity_id: str) -> TreatmentActivityType:
    try:
        return TreatmentActivityType(str(value).strip().lower())
    except ValueError as exc:
        raise LLMResponseError(
            f"Activity {activity_id} has unknown activity_type: {value}"
        ) from exc


def _object(value: Any, field: str) -> JsonDict:
    if not isinstance(value, dict):
        raise LLMResponseError(f"ClinicalAgent {field} must be an object")
    return value


def _required_text(data: JsonDict, field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise LLMResponseError(f"ClinicalAgent missing non-empty text: {field}")
    return value.strip()


def _optional_text(data: JsonDict, field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str):
        raise LLMResponseError(f"ClinicalAgent {field} must be text")
    return value.strip()


def _responsibilities(value: Any) -> list[ActivityResponsibility]:
    if not isinstance(value, list) or not value:
        raise LLMResponseError(
            "ClinicalAgent responsibilities must be a non-empty array"
        )
    result: list[ActivityResponsibility] = []
    for index, raw in enumerate(value, start=1):
        data = _object(raw, f"responsibilities[{index}]")
        _require_exact_fields(
            data,
            {"responsibility_name", "responsible_personnel"},
            location=f"responsibilities[{index}]",
        )
        result.append(
            ActivityResponsibility(
                responsibility_name=_required_text(data, "responsibility_name"),
                responsible_personnel=_strings(
                    data["responsible_personnel"],
                    f"responsibilities[{index}].responsible_personnel",
                ),
            )
        )
    names = [item.responsibility_name for item in result]
    if len(names) != len(set(names)):
        raise LLMResponseError(
            "ClinicalAgent responsibilities contains duplicate responsibilities"
        )
    return result


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        if value == []:
            return []
        raise LLMResponseError(f"ClinicalAgent {field} must be a string array")
    result = [item.strip() for item in value]
    if len(result) != len(set(result)):
        raise LLMResponseError(f"ClinicalAgent {field} contains duplicate values")
    return result


def _require_exact_fields(data: JsonDict, expected: set[str], *, location: str) -> None:
    missing = sorted(expected - set(data))
    extra = sorted(set(data) - expected)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"unexpected={extra}")
        raise LLMResponseError(
            f"ClinicalAgent {location} has invalid fields: {'; '.join(details)}"
        )


__all__ = ["ACTIVITY_FIELDS", "activity_from_agent_output"]
