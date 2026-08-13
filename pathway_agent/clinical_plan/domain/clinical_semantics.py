"""Deterministic semantic firewall for clinical-plan generation.

The LLM-backed stages may propose clinical content, but branch activation,
identity, references, and safety exclusions are executable contracts.  This
module validates those contracts without making a model call or repairing
clinical meaning.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
)
from pathway_agent.clinical_plan.domain.mdt_integration.validation import (
    validate_integrated_route_plan,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ClinicalActivity,
    ClinicalTreatmentPlan,
)
from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import (
    SCHEMA_VERSION,
    ClinicalSemanticValidationError,
    SchemaValidationError,
)


@dataclass(frozen=True, slots=True)
class ClinicalSemanticValidationResult:
    """Auditable result from one deterministic semantic-validation boundary."""

    stage: str
    valid: bool
    checks: dict[str, bool]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    digest: str = ""
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> JsonDict:
        return to_jsonable(self)


def require_semantic_validation(
    result: ClinicalSemanticValidationResult,
) -> ClinicalSemanticValidationResult:
    """Return a valid result or stop before an unsafe downstream handoff."""

    if not result.valid:
        raise ClinicalSemanticValidationError(
            f"{result.stage} semantic validation failed: " + "; ".join(result.errors)
        )
    return result


def activity_covers_expected_type(
    expected_type: str,
    activities: Iterable[ClinicalActivity],
) -> bool:
    """Return whether need-scoped activities satisfy one controlled type hint.

    Exact controlled types are preferred.  The semantic families below are
    deliberately narrow so an equivalent structured activity can satisfy a care
    need without manufacturing a duplicate activity solely for another label.
    """

    activities = list(activities)
    returned = {activity.activity_type.value for activity in activities}
    if expected_type in returned:
        return True
    compatible = {
        "diagnostics": {
            "diagnostic_test",
            "laboratory_test",
            "diagnostic_imaging",
            "diagnostic_result_review",
        },
        "specialty_decision": {
            "specialist_review",
            "clinical_assessment",
            "shared_decision_making",
            "consent_and_capacity",
        },
        "medicines_treatment": {
            "medication",
            "medication_prescription",
            "medication_administration",
            "medication_review",
            "medication_reconciliation",
            "pain_management",
        },
        "monitoring": {
            "clinical_monitoring",
            "nursing_monitoring",
            "postoperative_monitoring",
            "post_anaesthetic_recovery",
        },
        "bedside_care": {
            "nursing_care",
            "nursing_monitoring",
            "medication_administration",
            "fluid_nutrition_management",
        },
        "supportive_care": {
            "palliative_or_supportive_care",
            "pain_management",
            "fluid_nutrition_management",
        },
        "transition_follow_up": {
            "discharge",
            "follow_up",
            "safety_netting",
            "patient_education",
            "supported_self_management",
        },
        "patient_decision_capacity": {
            "shared_decision_making",
            "consent_and_capacity",
        },
        "clinical_assessment": {
            "clinical_assessment",
            "preoperative_assessment",
            "specialist_review",
        },
        "specialist_review": {
            "specialist_review",
            "clinical_assessment",
            "diagnostic_result_review",
        },
        "shared_decision_making": {"shared_decision_making", "consent_and_capacity"},
        "diagnostic_test": {"diagnostic_test", "laboratory_test", "diagnostic_imaging"},
        "laboratory_test": {"laboratory_test", "diagnostic_test"},
        "diagnostic_result_review": {
            "diagnostic_result_review",
            "laboratory_test",
            "diagnostic_imaging",
        },
        "clinical_monitoring": {
            "clinical_monitoring",
            "nursing_monitoring",
            "postoperative_monitoring",
            "post_anaesthetic_recovery",
        },
        "nursing_monitoring": {
            "nursing_monitoring",
            "clinical_monitoring",
            "postoperative_monitoring",
            "nursing_care",
        },
        "postoperative_monitoring": {
            "postoperative_monitoring",
            "nursing_monitoring",
            "clinical_monitoring",
        },
        "surgery": {"surgery", "procedure"},
        "procedure": {"procedure", "surgery"},
        "fluid_nutrition_management": {
            "fluid_nutrition_management",
            "medication_administration",
        },
        "consent_and_capacity": {"consent_and_capacity", "shared_decision_making"},
        "medication_reconciliation": {
            "medication_reconciliation",
            "medication_review",
        },
        "patient_education": {
            "patient_education",
            "safety_netting",
            "supported_self_management",
            "discharge",
        },
        "safety_netting": {
            "safety_netting",
            "patient_education",
            "discharge",
            "follow_up",
        },
    }
    if returned.intersection(compatible.get(expected_type, set())):
        return True
    searchable = " ".join(
        " ".join(
            [
                activity.activity_name,
                activity.clinical_rationale,
                " ".join(activity.completion_and_safety.monitoring),
                " ".join(activity.completion_and_safety.escalation_criteria),
                " ".join(activity.completion_and_safety.completion_criteria),
            ]
        ).lower()
        for activity in activities
    )
    if expected_type == "rehabilitation" and any(
        term in searchable for term in ("mobil", "function", "rehabil")
    ):
        return True
    if expected_type == "pain_management" and "pain" in searchable:
        return True
    semantic_terms = {
        "clinical_assessment": ("assess", "evaluat", "review"),
        "specialist_review": ("specialist review", "clinical review", "review"),
        "diagnostic_result_review": ("result", "report", "interpret"),
        "medication_reconciliation": (
            "reconcil",
            "current medicine",
            "home medicine",
            "medication history",
        ),
        "medication_administration": (
            "administer",
            "administration",
            "medicine delivery",
            "medication delivery",
            "analgesi",
        ),
        "patient_education": ("educat", "advice", "instruction", "teach"),
        "shared_decision_making": (
            "shared decision",
            "preference",
            "option discussion",
        ),
        "consent_and_capacity": ("consent", "capacity"),
        "clinical_monitoring": (
            "monitor",
            "observation",
            "physiolog",
            "deteriorat",
        ),
        "nursing_monitoring": ("nursing observation", "vital", "monitor"),
        "safety_netting": (
            "safety net",
            "warning sign",
            "when to seek",
            "escalat",
        ),
    }
    if any(term in searchable for term in semantic_terms.get(expected_type, ())):
        return True
    return bool(expected_type == "other" and activities)


def validate_pathway_frame_semantics(
    frame: ClinicalPathwayFrame,
) -> ClinicalSemanticValidationResult:
    """Preserve the Architect boundary using its route-first schema contract."""

    errors: list[str] = []
    try:
        frame.validate()
    except SchemaValidationError as exc:
        errors.append(str(exc))

    route_ids = [route.route_id for route in frame.routes]
    step_ids = [
        step.step_id for route in frame.routes for step in route.steps
    ]
    need_ids = [need.need_id for need in frame.care_needs]
    checks = {
        "route_first_schema_valid": not errors,
        "route_ids_unique": len(route_ids) == len(set(route_ids)),
        "step_ids_unique": len(step_ids) == len(set(step_ids)),
        "care_need_ids_unique": len(need_ids) == len(set(need_ids)),
    }
    return _result("clinical_pathway_frame", checks, errors)


def validate_specialist_contributions_semantics(
    frame: ClinicalPathwayFrame,
    contributions: Iterable[Any],
    *,
    allowed_agent_ids: set[str] | None = None,
    allowed_service_codes: set[str] | None = None,
) -> ClinicalSemanticValidationResult:
    """Validate aggregate ClinicalAgent output against the authoritative frame."""

    activities = [
        activity
        for contribution in contributions
        for activity in contribution.activities
    ]
    errors = _activity_contract_errors(
        frame,
        activities,
        allowed_agent_ids=allowed_agent_ids,
        allowed_service_codes=allowed_service_codes,
    )
    activity_ids = [activity.activity_id for activity in activities]
    if len(activity_ids) != len(set(activity_ids)):
        errors.append("Specialist contributions contain duplicate activity IDs")

    mapped_need_ids = {
        need_id
        for activity in activities
        for need_id in activity.pathway_mapping.care_need_ids
    }
    unmapped_need_ids = {need.need_id for need in frame.care_needs} - mapped_need_ids

    checks = {
        "activity_ids_unique": len(activity_ids) == len(set(activity_ids)),
        "activity_references_known": not any(
            "unknown" in error.lower() for error in errors
        ),
        "activity_activation_matches_assignment": not any(
            "activation" in error.lower() for error in errors
        ),
        "activity_pathway_mapping_valid": not any(
            "mapping" in error.lower() for error in errors
        ),
    }
    warnings = (
        [
            "No ClinicalAgent activity mapped to these upstream care needs; this is "
            f"a validation signal, not a generation failure: {sorted(unmapped_need_ids)}"
        ]
        if unmapped_need_ids
        else []
    )
    return _result("specialist_contributions", checks, errors, warnings)


def validate_integrated_plan_semantics(
    frame: ClinicalPathwayFrame,
    plan: ClinicalTreatmentPlan,
    *,
    candidate_activities: Iterable[ClinicalActivity] = (),
    integration_inputs: Mapping[str, MDTRouteIntegrationInput] | None = None,
) -> ClinicalSemanticValidationResult:
    """Validate route isolation, source accounting, lineage and clinical flow."""

    errors = _activity_contract_errors(frame, plan.integrated_activities)
    expected_route_ids = [item.route_id for item in frame.routes]
    observed_route_ids = [item.route_id for item in plan.route_plans]
    if observed_route_ids != expected_route_ids:
        errors.append(
            "Integrated route order differs from the authoritative Architect routes"
        )

    activity_ids = [item.activity_id for item in plan.integrated_activities]
    if len(activity_ids) != len(set(activity_ids)):
        errors.append("Integrated plan contains duplicate final activity IDs")

    candidate_ids = {item.activity_id for item in candidate_activities}
    consumed_ids = [
        source_id
        for route_plan in plan.route_plans
        for lineage in route_plan.activity_lineage
        for source_id in lineage.source_activity_ids
    ]
    if candidate_ids and (
        set(consumed_ids) != candidate_ids
        or len(consumed_ids) != len(set(consumed_ids))
    ):
        errors.append("Integrated plan does not account exactly once for every revision")

    if integration_inputs is not None:
        if set(integration_inputs) != set(expected_route_ids):
            errors.append("Integration input set differs from Architect routes")
        for route_plan in plan.route_plans:
            route_input = integration_inputs.get(route_plan.route_id)
            if route_input is None:
                continue
            try:
                validate_integrated_route_plan(
                    route_plan,
                    route_input,
                    reject_blocking_issues=True,
                )
            except SchemaValidationError as exc:
                errors.append(str(exc))
    elif any(route_plan.blocking_issues for route_plan in plan.route_plans):
        errors.append("Integrated plan contains blocking route issues")

    checks = {
        "activity_contracts_valid": not any(
            "Activity" in error or "activity" in error for error in errors
        ),
        "architect_route_order_preserved": observed_route_ids == expected_route_ids,
        "activity_ids_globally_unique": len(activity_ids) == len(set(activity_ids)),
        "all_revised_sources_accounted_once": (
            not candidate_ids
            or (
                set(consumed_ids) == candidate_ids
                and len(consumed_ids) == len(set(consumed_ids))
            )
        ),
        "route_integrations_valid": not errors,
        "no_blocking_integration_issues": not any(
            route_plan.blocking_issues for route_plan in plan.route_plans
        ),
    }
    return _result("integrated_clinical_plan", checks, errors)


def _activity_contract_errors(
    frame: ClinicalPathwayFrame,
    activities: Iterable[ClinicalActivity],
    *,
    allowed_agent_ids: set[str] | None = None,
    allowed_service_codes: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    route_by_id = frame.route_by_id()
    for activity in activities:
        mapping = activity.pathway_mapping
        route = route_by_id.get(mapping.route_id)
        if route is None:
            errors.append(
                f"Activity {activity.activity_id} has unknown route mapping "
                f"{mapping.route_id}"
            )
            continue
        step = next((item for item in route.steps if item.step_id == mapping.step_id), None)
        if step is None:
            errors.append(
                f"Activity {activity.activity_id} has invalid step mapping "
                f"{mapping.step_id} for route {mapping.route_id}"
            )
            continue
        step_need_ids = {need.need_id for need in step.care_needs}
        unknown_mapping_needs = set(mapping.care_need_ids) - step_need_ids
        if unknown_mapping_needs:
            errors.append(
                f"Activity {activity.activity_id} has care-need mapping outside its "
                f"step: {sorted(unknown_mapping_needs)}"
            )
        unknown_dependencies = set(activity.dependencies.care_need_ids) - set(
            route.care_need_ids
        )
        if unknown_dependencies:
            errors.append(
                f"Activity {activity.activity_id} has cross-route or unknown dependencies: "
                f"{sorted(unknown_dependencies)}"
            )
        if (
            allowed_agent_ids is not None
            and activity.responsible_agent_id not in allowed_agent_ids
        ):
            errors.append(
                f"Activity {activity.activity_id} references unknown responsible agent "
                f"{activity.responsible_agent_id}"
            )
        if (
            allowed_service_codes is not None
            and activity.responsible_service_code not in allowed_service_codes
        ):
            errors.append(
                f"Activity {activity.activity_id} references unknown responsible service "
                f"{activity.responsible_service_code}"
            )
    return errors


def _result(
    stage: str,
    checks: dict[str, bool],
    errors: list[str],
    warnings: list[str] | None = None,
) -> ClinicalSemanticValidationResult:
    warnings = list(warnings or [])
    payload = {
        "stage": stage,
        "valid": not errors and all(checks.values()),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "schema_version": SCHEMA_VERSION,
    }
    digest = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return ClinicalSemanticValidationResult(
        **payload,
        digest=digest,
    )
