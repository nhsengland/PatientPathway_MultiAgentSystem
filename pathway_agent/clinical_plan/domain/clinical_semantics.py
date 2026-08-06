"""Deterministic semantic firewall for clinical-plan generation.

The LLM-backed stages may propose clinical content, but branch activation,
identity, references, and safety exclusions are executable contracts.  This
module validates those contracts without making a model call or repairing
clinical meaning.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeedRequiredness,
    ClinicalPathwayFrame,
    PathwayRouteStatus,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ClinicalActivity,
    ClinicalTreatmentPlan,
)
from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import (
    SCHEMA_VERSION,
    ClinicalSemanticValidationError,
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

    Exact controlled types are preferred.  The compatibility families below are
    deliberately narrow so an equivalent structured activity can satisfy a care
    need without manufacturing a duplicate activity solely for another label.
    """

    activities = list(activities)
    returned = {activity.activity_type.value for activity in activities}
    if expected_type in returned:
        return True
    compatible = {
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
                activity.semantic_scope_key,
                activity.clinical_purpose,
                activity.clinical_rationale,
                " ".join(activity.monitoring),
                " ".join(activity.escalation_criteria),
                " ".join(activity.completion_criteria),
                " ".join(activity.communication_or_consent_requirements),
                " ".join(activity.patient_participation),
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
    """Validate branch guards, dependency DAG, route membership, and split lineage."""

    errors: list[str] = []
    need_by_id = frame.care_need_by_id()
    known_need_ids = set(need_by_id)

    unknown_dependencies = {
        f"{need.need_id}->{dependency}"
        for need in frame.care_needs
        for dependency in need.dependencies
        if dependency not in known_need_ids
    }
    if unknown_dependencies:
        errors.append(
            "Care needs reference unknown dependencies: "
            + ", ".join(sorted(unknown_dependencies))
        )

    cycle = _dependency_cycle(
        {
            need.need_id: [
                dependency
                for dependency in need.dependencies
                if dependency in known_need_ids
            ]
            for need in frame.care_needs
        }
    )
    if cycle:
        errors.append("Care-need dependency cycle: " + " -> ".join(cycle))

    routed_need_ids: set[str] = set()
    route_ids: set[str] = set()
    for route in frame.pathway_routes:
        if route.route_id in route_ids:
            errors.append(f"Duplicate pathway route ID: {route.route_id}")
        route_ids.add(route.route_id)
        routed_need_ids.update(route.care_need_ids)
        unknown = set(route.care_need_ids) - known_need_ids
        if unknown:
            errors.append(
                f"Pathway route {route.route_id} references unknown needs: "
                f"{sorted(unknown)}"
            )
        if route.route_status == PathwayRouteStatus.ACTIVE:
            conditional = [
                need_id
                for need_id in route.care_need_ids
                if need_id in need_by_id
                and need_by_id[need_id].requiredness == CareNeedRequiredness.CONDITIONAL
            ]
            if conditional:
                errors.append(
                    f"Active pathway route {route.route_id} contains conditional "
                    f"care needs: {sorted(conditional)}"
                )
        else:
            mismatched = [
                need_id
                for need_id in route.care_need_ids
                if need_id in need_by_id
                and (
                    need_by_id[need_id].requiredness != CareNeedRequiredness.CONDITIONAL
                    or need_by_id[need_id].activation_condition
                    != route.activation_condition
                )
            ]
            if mismatched:
                errors.append(
                    f"Conditional pathway route {route.route_id} contains care "
                    f"needs with a different branch guard: {sorted(mismatched)}"
                )

    executable_need_ids = {need.need_id for need in frame.active_service_needs()}
    unrouted = executable_need_ids - routed_need_ids
    if unrouted:
        errors.append(
            f"Executable care needs are outside every pathway route: {sorted(unrouted)}"
        )

    for child_id, parent_id in frame.split_need_parent_ids.items():
        child = need_by_id.get(child_id)
        parent = need_by_id.get(parent_id)
        if child is None or parent is None:
            errors.append(
                f"Split-need provenance is unresolved: {child_id}->{parent_id}"
            )
            continue
        if (
            child.requiredness != parent.requiredness
            or child.activation_condition != parent.activation_condition
            or child.treatment_option_id != parent.treatment_option_id
        ):
            errors.append(
                f"Split care need {child_id} does not preserve parent branch "
                f"contract {parent_id}"
            )

    checks = {
        "dependency_references_known": not unknown_dependencies,
        "dependency_graph_acyclic": not cycle,
        "route_references_known": not any(
            "route" in error.lower() and "unknown" in error.lower() for error in errors
        ),
        "active_routes_exclude_conditionals": not any(
            "active pathway route" in error.lower() for error in errors
        ),
        "conditional_route_guards_match": not any(
            "different branch guard" in error.lower() for error in errors
        ),
        "all_executable_needs_routed": not unrouted,
        "split_branch_contract_preserved": not any(
            "split" in error.lower() for error in errors
        ),
    }
    return _result("clinical_pathway_frame", checks, errors)


def validate_specialist_contributions_semantics(
    frame: ClinicalPathwayFrame,
    contributions: Iterable[Any],
    *,
    allowed_agent_ids: set[str] | None = None,
    allowed_service_names: set[str] | None = None,
) -> ClinicalSemanticValidationResult:
    """Validate aggregate ClinicalAgent output against the authoritative frame."""

    activities = [
        activity
        for contribution in contributions
        for activity in contribution.recommended_activities
    ]
    errors = _activity_contract_errors(
        frame,
        activities,
        allowed_agent_ids=allowed_agent_ids,
        allowed_service_names=allowed_service_names,
    )
    activity_ids = [activity.activity_id for activity in activities]
    if len(activity_ids) != len(set(activity_ids)):
        errors.append("Specialist contributions contain duplicate activity IDs")

    covered_need_ids = {activity.care_need_id for activity in activities}
    missing_need_ids = {
        need.need_id for need in frame.active_service_needs()
    } - covered_need_ids
    if missing_need_ids:
        errors.append(
            "Specialist contributions do not cover executable care needs: "
            f"{sorted(missing_need_ids)}"
        )

    checks = {
        "activity_ids_unique": len(activity_ids) == len(set(activity_ids)),
        "activity_references_known": not any(
            "unknown" in error.lower() for error in errors
        ),
        "activity_activation_matches_need": not any(
            "activation" in error.lower() for error in errors
        ),
        "activity_branch_fields_match_need": not any(
            "branch fields" in error.lower() for error in errors
        ),
        "all_executable_needs_covered": not missing_need_ids,
    }
    return _result("specialist_contributions", checks, errors)


def validate_integrated_plan_semantics(
    frame: ClinicalPathwayFrame,
    plan: ClinicalTreatmentPlan,
    *,
    candidate_activities: Iterable[ClinicalActivity] = (),
) -> ClinicalSemanticValidationResult:
    """Validate safety exclusion and executable-route invariants after integration."""

    activities = list(plan.integrated_activities)
    errors = _activity_contract_errors(frame, activities)
    integrated_ids = {activity.activity_id for activity in activities}
    candidate_by_id = {
        activity.activity_id: activity for activity in candidate_activities
    }
    hard_blocked_ids = {
        str(activity_id)
        for conflict in plan.conflict_summaries
        if bool(conflict.get("hard_safety_block"))
        for activity_id in conflict.get("affected_activity_ids", [])
    }
    leaked_integrated = hard_blocked_ids.intersection(integrated_ids)
    if leaked_integrated:
        errors.append(
            f"Hard-blocked activities remain integrated: {sorted(leaked_integrated)}"
        )

    path_activity_ids: set[str] = set()
    for path in plan.treatment_paths:
        unknown = set(path.activity_ids) - integrated_ids
        if unknown:
            errors.append(
                f"Treatment path {path.path_id} references unavailable activities: "
                f"{sorted(unknown)}"
            )
        leaked = hard_blocked_ids.intersection(path.activity_ids)
        if leaked:
            errors.append(
                f"Treatment path {path.path_id} contains hard-blocked activities: "
                f"{sorted(leaked)}"
            )
        path_activity_ids.update(path.activity_ids)
        if path.path_status == "active":
            conditional = [
                activity_id
                for activity_id in path.activity_ids
                if activity_id in integrated_ids
                and next(
                    activity
                    for activity in activities
                    if activity.activity_id == activity_id
                ).activation_status
                == ActivityActivationStatus.CONDITIONAL
            ]
            if conditional:
                errors.append(
                    f"Active treatment path {path.path_id} contains conditional "
                    f"activities: {sorted(conditional)}"
                )

    unrouted_activity_ids = integrated_ids - path_activity_ids
    if unrouted_activity_ids:
        errors.append(
            "Integrated activities are outside every treatment path: "
            f"{sorted(unrouted_activity_ids)}"
        )

    for section_name, items in (
        ("primary_treatment_plan", plan.primary_treatment_plan),
        ("monitoring_and_escalation", plan.monitoring_and_escalation),
        ("post_treatment_or_follow_up_plan", plan.post_treatment_or_follow_up_plan),
    ):
        for item in items:
            source_ids = {str(value) for value in item.get("source_activity_ids", [])}
            leaked = source_ids.intersection(hard_blocked_ids)
            if leaked:
                errors.append(
                    f"{section_name} contains hard-blocked activity sources: "
                    f"{sorted(leaked)}"
                )
            unknown = source_ids - integrated_ids
            if unknown:
                errors.append(
                    f"{section_name} contains unknown activity sources: "
                    f"{sorted(unknown)}"
                )

    blocked_need_ids = {
        candidate_by_id[activity_id].care_need_id
        for activity_id in hard_blocked_ids
        if activity_id in candidate_by_id
    }
    covered_need_ids = {activity.care_need_id for activity in activities}
    missing_need_ids = (
        {need.need_id for need in frame.active_service_needs()}
        - covered_need_ids
        - blocked_need_ids
    )
    if missing_need_ids:
        errors.append(
            "Integrated plan lost executable care needs without a hard block: "
            f"{sorted(missing_need_ids)}"
        )

    checks = {
        "activity_contracts_preserved": not any(
            "activity" in error.lower()
            and ("activation" in error.lower() or "branch fields" in error.lower())
            for error in errors
        ),
        "hard_blocked_activities_excluded": not any(
            "hard-blocked" in error.lower() for error in errors
        ),
        "active_paths_exclude_conditionals": not any(
            "active treatment path" in error.lower() for error in errors
        ),
        "all_activities_routed": not unrouted_activity_ids,
        "all_unblocked_needs_covered": not missing_need_ids,
        "narratives_reference_integrated_activities": not any(
            section in error
            for error in errors
            for section in (
                "primary_treatment_plan",
                "monitoring_and_escalation",
                "post_treatment_or_follow_up_plan",
            )
        ),
    }
    return _result("integrated_clinical_plan", checks, errors)


def _activity_contract_errors(
    frame: ClinicalPathwayFrame,
    activities: Iterable[ClinicalActivity],
    *,
    allowed_agent_ids: set[str] | None = None,
    allowed_service_names: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    need_by_id = frame.care_need_by_id()
    routed_need_ids = {
        need_id for route in frame.pathway_routes for need_id in route.care_need_ids
    }
    for activity in activities:
        need = need_by_id.get(activity.care_need_id)
        if need is None:
            errors.append(
                f"Activity {activity.activity_id} references unknown care need "
                f"{activity.care_need_id}"
            )
            continue
        if activity.care_need_id not in routed_need_ids:
            errors.append(
                f"Activity {activity.activity_id} references an unrouted care need"
            )
        expected_activation = (
            ActivityActivationStatus.CONDITIONAL
            if need.requiredness == CareNeedRequiredness.CONDITIONAL
            else ActivityActivationStatus.ACTIVE
        )
        expected_condition = (
            need.activation_condition
            if expected_activation == ActivityActivationStatus.CONDITIONAL
            else ""
        )
        if (
            activity.activation_status != expected_activation
            or activity.activation_condition != expected_condition
        ):
            errors.append(
                f"Activity {activity.activity_id} activation does not match care "
                f"need {need.need_id}"
            )
        if (
            activity.phase_id != need.phase_id
            or activity.treatment_option_id != need.treatment_option_id
        ):
            errors.append(
                f"Activity {activity.activity_id} branch fields do not match care "
                f"need {need.need_id}"
            )
        unknown_dependencies = set(activity.dependencies) - set(need_by_id)
        if unknown_dependencies:
            errors.append(
                f"Activity {activity.activity_id} has unknown care-need dependencies: "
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
            allowed_service_names is not None
            and activity.responsible_service not in allowed_service_names
        ):
            errors.append(
                f"Activity {activity.activity_id} references unknown responsible service "
                f"{activity.responsible_service}"
            )
    return errors


def _dependency_cycle(graph: dict[str, list[str]]) -> list[str]:
    visited: set[str] = set()
    active: set[str] = set()
    trail: list[str] = []

    def visit(node: str) -> list[str]:
        if node in active:
            start = trail.index(node)
            return [*trail[start:], node]
        if node in visited:
            return []
        active.add(node)
        trail.append(node)
        for dependency in graph.get(node, []):
            cycle = visit(dependency)
            if cycle:
                return cycle
        trail.pop()
        active.remove(node)
        visited.add(node)
        return []

    for node in graph:
        cycle = visit(node)
        if cycle:
            return cycle
    return []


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
