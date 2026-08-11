"""Parse and normalise MDTPlanIntegrator responses."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from pathway_agent.clinical_plan.agents._shared.models import (
    ActivityDuplicateDecision,
    ConflictSummary,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ClinicalActivity,
    ClinicalRequirementsForResourceManagement,
    TreatmentActivityType,
    TreatmentPath,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def _parse_duplicates(
    value: Any,
    candidates: dict[str, ClinicalActivity],
    included_ids: set[str],
) -> list[ActivityDuplicateDecision]:
    if not isinstance(value, list):
        raise LLMResponseError(
            "MDTPlanIntegratorAgent duplicate_activities must be an array"
        )
    result: list[ActivityDuplicateDecision] = []
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("duplicate_activities must contain JSON objects")
        duplicate_id = _required_text(item, "duplicate_activity_id")
        canonical_id = _required_text(item, "canonical_activity_id")
        _require_known_ids(
            [duplicate_id, canonical_id], candidates, "duplicate_activities"
        )
        if canonical_id not in included_ids:
            raise LLMResponseError(
                f"Duplicate canonical activity is not included: {canonical_id}"
            )
        if duplicate_id == canonical_id:
            raise LLMResponseError("Duplicate and canonical activity IDs must differ")
        result.append(
            ActivityDuplicateDecision(
                duplicate_activity_id=duplicate_id,
                canonical_activity_id=canonical_id,
                reason=_required_text(item, "reason"),
            )
        )
    return result


def _path_referenced_activity_ids(
    value: Any,
    candidates: dict[str, ClinicalActivity],
) -> list[str]:
    """Treat an exact path reference as authoritative inclusion evidence."""

    if not isinstance(value, list):
        raise LLMResponseError(
            "MDTPlanIntegratorAgent treatment_paths must be an array"
        )
    result: list[str] = []
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("treatment_paths must contain JSON objects")
        activity_ids = _strings(item.get("activity_ids"), "activity_ids")
        _require_known_ids(activity_ids, candidates, "treatment_paths.activity_ids")
        result.extend(activity_ids)
    return _dedupe(result)


def _parse_treatment_paths(
    value: Any,
    candidates: dict[str, ClinicalActivity],
    included_ids: set[str],
    *,
    excluded_ids: set[str] | None = None,
) -> list[TreatmentPath]:
    if not isinstance(value, list) or not value:
        raise LLMResponseError(
            "MDTPlanIntegratorAgent treatment_paths must be a non-empty array"
        )
    result: list[TreatmentPath] = []
    excluded_ids = excluded_ids or set()
    path_ids: set[str] = set()
    referenced_ids: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("treatment_paths must contain JSON objects")
        path_id = _required_text(item, "path_id")
        if path_id in path_ids:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent returned duplicate treatment path: {path_id}"
            )
        path_ids.add(path_id)
        activity_ids = _strings(item.get("activity_ids"), "activity_ids")
        if not activity_ids:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent treatment path {path_id} has no activities"
            )
        _require_known_ids(activity_ids, candidates, "treatment_paths.activity_ids")
        activity_ids = [
            activity_id
            for activity_id in activity_ids
            if activity_id not in excluded_ids
        ]
        if not activity_ids:
            continue
        unknown_included = set(activity_ids) - included_ids
        if unknown_included:
            raise LLMResponseError(
                f"Treatment path {path_id} references excluded activities: "
                f"{sorted(unknown_included)}"
            )
        path = TreatmentPath(
            path_id=path_id,
            path_name=_required_text(item, "path_name"),
            when_to_use=_required_text(item, "when_to_use"),
            path_status=_required_text(item, "path_status"),
            activation_condition=str(item.get("activation_condition") or "").strip(),
            activity_ids=activity_ids,
            advantages=_strings(item.get("advantages"), "advantages"),
            tradeoffs_or_limitations=_strings(
                item.get("tradeoffs_or_limitations"),
                "tradeoffs_or_limitations",
            ),
            clinician_review_items=_strings(
                item.get("clinician_review_items"),
                "clinician_review_items",
            ),
        )
        path.validate()
        result.append(path)
        referenced_ids.update(activity_ids)
    missing_ids = included_ids - referenced_ids
    if not result:
        active_ids = [
            activity_id
            for activity_id in sorted(included_ids)
            if candidates[activity_id].activation_status
            == ActivityActivationStatus.ACTIVE
        ]
        if active_ids:
            result.append(
                TreatmentPath(
                    path_id="path_active_frozen",
                    path_name="Active frozen clinical pathway",
                    when_to_use="The active clinical plan remains in force.",
                    path_status="active",
                    activation_condition="",
                    activity_ids=active_ids,
                )
            )
            referenced_ids.update(active_ids)
        conditional_by_trigger: dict[str, list[str]] = {}
        for activity_id in sorted(included_ids - referenced_ids):
            activity = candidates[activity_id]
            conditional_by_trigger.setdefault(
                activity.activation_condition,
                [],
            ).append(activity_id)
        for index, (condition, activity_ids) in enumerate(
            conditional_by_trigger.items(),
            start=1,
        ):
            result.append(
                TreatmentPath(
                    path_id=f"path_conditional_frozen_{index}",
                    path_name="Conditional frozen clinical pathway",
                    when_to_use=condition,
                    path_status="conditional",
                    activation_condition=condition,
                    activity_ids=activity_ids,
                )
            )
            referenced_ids.update(activity_ids)
        missing_ids = included_ids - referenced_ids
    for activity_id in sorted(missing_ids):
        activity = candidates[activity_id]
        target: TreatmentPath | None = None
        if activity.activation_status == ActivityActivationStatus.CONDITIONAL:
            target = next(
                (
                    path
                    for path in result
                    if path.path_status == "conditional"
                    and path.activation_condition == activity.activation_condition
                ),
                None,
            )
        else:
            target = next(
                (path for path in result if path.path_status == "active"),
                None,
            )
        # A later activation normalisation pass will split a conditional
        # activity out if no matching conditional path exists yet.
        target = target or result[0]
        target.activity_ids.append(activity_id)
    return result


def _parse_conflicts(
    value: Any,
    candidates: dict[str, ClinicalActivity],
) -> list[ConflictSummary]:
    if not isinstance(value, list):
        raise LLMResponseError(
            "MDTPlanIntegratorAgent conflict_summaries must be an array"
        )
    result: list[ConflictSummary] = []
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("conflict_summaries must contain JSON objects")
        agents = _strings(item.get("agents_involved", []), "agents_involved")
        affected = _strings(
            item.get("affected_activity_ids", []), "affected_activity_ids"
        )
        clinical_issue = str(item.get("clinical_issue") or "").strip()
        resolution = str(item.get("recommended_resolution") or "").strip()
        hard_safety_block = item.get("hard_safety_block", False)
        if not isinstance(hard_safety_block, bool):
            raise LLMResponseError(
                "MDTPlanIntegratorAgent hard_safety_block must be boolean"
            )
        if not any((agents, affected, clinical_issue, resolution, hard_safety_block)):
            continue
        _require_known_ids(affected, candidates, "affected_activity_ids")
        conflict = ConflictSummary(
            agents_involved=agents,
            clinical_issue=_required_text(item, "clinical_issue"),
            recommended_resolution=_required_text(item, "recommended_resolution"),
            hard_safety_block=hard_safety_block,
            affected_activity_ids=affected,
        )
        conflict.validate()
        result.append(conflict)
    return result


def _resource_requirements(
    activities: list[ClinicalActivity],
) -> ClinicalRequirementsForResourceManagement:
    active_activities = [
        activity
        for activity in activities
        if activity.activation_status == ActivityActivationStatus.ACTIVE
    ]
    conditional_activities = [
        activity
        for activity in activities
        if activity.activation_status == ActivityActivationStatus.CONDITIONAL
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
    }
    recovery_types = {
        TreatmentActivityType.POST_ANAESTHETIC_RECOVERY,
        TreatmentActivityType.POSTOPERATIVE_MONITORING,
        TreatmentActivityType.REHABILITATION,
    }
    return ClinicalRequirementsForResourceManagement(
        required_clinical_settings=_dedupe(
            activity.clinical_setting_or_location_need for activity in active_activities
        ),
        required_procedure_capabilities=_dedupe(
            item
            for activity in active_activities
            if activity.activity_type in procedure_types
            for item in activity.resource_needs_for_next_layer
        ),
        required_diagnostics=_dedupe(
            activity.activity_name
            for activity in active_activities
            if activity.activity_type in diagnostic_types
        ),
        required_medication_support=_dedupe(
            activity.responsible_service
            for activity in active_activities
            if activity.activity_type in medication_types
        ),
        required_monitoring=_dedupe(
            item for activity in active_activities for item in activity.monitoring
        ),
        required_recovery_support=_dedupe(
            item
            for activity in active_activities
            if activity.activity_type in recovery_types
            for item in [
                activity.clinical_setting_or_location_need,
                *activity.resource_needs_for_next_layer,
            ]
        ),
        required_patient_support=_dedupe(
            item
            for activity in active_activities
            for item in activity.patient_participation
        ),
        required_communication_or_consent_support=_dedupe(
            item
            for activity in active_activities
            for item in activity.communication_or_consent_requirements
        ),
        timing_requirements=_dedupe(activity.timing for activity in active_activities),
        dependencies=_dedupe(
            item for activity in active_activities for item in activity.dependencies
        ),
        conditional_requirements=[
            {
                "activity_id": activity.activity_id,
                "care_need_id": activity.care_need_id,
                "activation_status": activity.activation_status.value,
                "activation_condition": activity.activation_condition,
                "clinical_setting_or_location_need": activity.clinical_setting_or_location_need,
                "resource_needs_for_next_layer": list(
                    activity.resource_needs_for_next_layer
                ),
            }
            for activity in conditional_activities
        ],
    )


def _require_known_ids(
    values: list[str],
    candidates: dict[str, ClinicalActivity],
    field: str,
) -> None:
    unknown = set(values) - set(candidates)
    if unknown:
        raise LLMResponseError(
            f"MDTPlanIntegratorAgent {field} contains unknown IDs: {sorted(unknown)}"
        )


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(
            f"MDTPlanIntegratorAgent missing required field: {field}"
        )
    return value


def _required_strings(value: Any, field: str) -> list[str]:
    result = _strings(value, field)
    if not result:
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must not be empty")
    return result


def _narrative_strings(
    value: Any,
    field: str,
    activity_ids: set[str],
) -> list[str]:
    result = _strings(value, field)
    readable: list[str] = []
    for item in result:
        if item in activity_ids:
            continue
        for activity_id in sorted(activity_ids, key=len, reverse=True):
            item = item.replace(activity_id, "")
        item = re.sub(r"\(\s*\)", "", item)
        item = re.sub(r"\s+", " ", item).strip()
        if item:
            readable.append(item)
    return _dedupe(readable)


def _narrative_items(
    value: Any,
    field: str,
    activity_ids: set[str],
    *,
    excluded_activity_ids: set[str] | None = None,
) -> list[JsonDict]:
    if not isinstance(value, list):
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must be an array")
    result: list[JsonDict] = []
    excluded_activity_ids = excluded_activity_ids or set()
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent {field} must contain narrative objects"
            )
        text = str(item.get("text") or "").strip()
        source_ids = _strings(
            item.get("source_activity_ids"), f"{field}.source_activity_ids"
        )
        if not text or not source_ids:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent {field} narrative requires text and sources"
            )
        unknown = set(source_ids) - activity_ids - excluded_activity_ids
        if unknown:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent {field} references unavailable activities: {sorted(unknown)}"
            )
        source_ids = [
            activity_id for activity_id in source_ids if activity_id in activity_ids
        ]
        if source_ids:
            result.append({"text": text, "source_activity_ids": source_ids})
    return result


def _required_narrative_items(
    value: Any,
    field: str,
    activity_ids: set[str],
    *,
    excluded_activity_ids: set[str] | None = None,
    fallback: Iterable[JsonDict] = (),
) -> list[JsonDict]:
    result = _narrative_items(
        value,
        field,
        activity_ids,
        excluded_activity_ids=excluded_activity_ids,
    )
    if not result:
        result = [dict(item) for item in fallback]
    if not result:
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must not be empty")
    return result


def _required_narrative_strings(
    value: Any,
    field: str,
    activity_ids: set[str],
    *,
    fallback: Iterable[str] = (),
) -> list[str]:
    result = _narrative_strings(value, field, activity_ids)
    if not result:
        result = _dedupe(str(item).strip() for item in fallback if str(item).strip())
    if not result:
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must not be empty")
    return result


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must be an array")
    return _dedupe(str(item).strip() for item in value if str(item).strip())


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return result
