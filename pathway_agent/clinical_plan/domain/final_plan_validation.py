"""Deterministic post-integration clinical-plan validation."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import SpecialistContribution
from pathway_agent.clinical_plan.domain.audit import (
    FinalValidationResult,
    PathwayCoverageAuditResult,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ClinicalTreatmentPlan,
)


def validate_final_plan(
    plan: ClinicalTreatmentPlan,
    *,
    pathway_frame: ClinicalPathwayFrame,
    contributions: list[SpecialistContribution],
    final_audit: PathwayCoverageAuditResult,
) -> FinalValidationResult:
    errors: list[str] = []
    candidate_by_id = {
        activity.activity_id: activity
        for contribution in contributions
        for activity in contribution.recommended_activities
    }
    integrated_by_id = {
        activity.activity_id: activity for activity in plan.integrated_activities
    }
    duplicate_ids = {
        str(item.get("duplicate_activity_id") or "")
        for item in plan.activity_integration_decisions
    }
    hard_blocked_ids = {
        activity_id
        for item in plan.conflict_summaries
        if bool(item.get("hard_safety_block"))
        for activity_id in item.get("affected_activity_ids", [])
    }
    leaked_hard_blocked_ids = hard_blocked_ids.intersection(integrated_by_id)
    if leaked_hard_blocked_ids:
        errors.append(
            "Integrator retained hard-blocked activities: "
            f"{sorted(leaked_hard_blocked_ids)}"
        )
    unknown = set(integrated_by_id) - set(candidate_by_id)
    if unknown:
        errors.append(f"Integrator introduced unknown activities: {sorted(unknown)}")
    dropped = (
        set(candidate_by_id) - set(integrated_by_id) - duplicate_ids - hard_blocked_ids
    )
    if dropped:
        errors.append(
            "Integrator dropped audited activities without duplicate/conflict decision: "
            f"{sorted(dropped)}"
        )
    for activity_id, activity in integrated_by_id.items():
        if (
            activity_id in candidate_by_id
            and activity.to_dict() != candidate_by_id[activity_id].to_dict()
        ):
            errors.append(f"Integrator rewrote clinical activity {activity_id}")
    covered_need_ids = {
        activity.care_need_id for activity in plan.integrated_activities
    }
    blocked_need_ids = {
        candidate_by_id[activity_id].care_need_id
        for activity_id in hard_blocked_ids
        if activity_id in candidate_by_id
    }
    missing_needs = (
        {need.need_id for need in pathway_frame.active_service_needs()}
        - covered_need_ids
        - blocked_need_ids
    )
    if missing_needs:
        errors.append(
            f"Required/conditional care needs lost during integration: {sorted(missing_needs)}"
        )
    activity_by_id = integrated_by_id
    for path in plan.treatment_paths:
        for activity_id in path.activity_ids:
            activity = activity_by_id[activity_id]
            if path.path_status == "active" and (
                activity.activation_status == ActivityActivationStatus.CONDITIONAL
            ):
                errors.append(
                    f"Active path {path.path_id} contains conditional activity {activity_id}"
                )
            if (
                path.path_status == "conditional"
                and activity.activation_status == ActivityActivationStatus.CONDITIONAL
                and path.activation_condition != activity.activation_condition
            ):
                errors.append(f"Conditional trigger changed for activity {activity_id}")
    narrative_ids_valid = True
    for section_name, values in [
        ("primary_treatment_plan", plan.primary_treatment_plan),
        ("monitoring_and_escalation", plan.monitoring_and_escalation),
        ("post_treatment_or_follow_up_plan", plan.post_treatment_or_follow_up_plan),
    ]:
        for item in values:
            if not isinstance(item, dict) or not str(item.get("text") or "").strip():
                errors.append(f"{section_name} contains an invalid narrative item")
                narrative_ids_valid = False
                continue
            source_ids = item.get("source_activity_ids")
            if not isinstance(source_ids, list) or not source_ids:
                errors.append(f"{section_name} narrative lacks source_activity_ids")
                narrative_ids_valid = False
            elif set(source_ids) - set(integrated_by_id):
                errors.append(f"{section_name} narrative references unknown activities")
                narrative_ids_valid = False
    audit_items = set(final_audit.clinician_review_items)
    if not audit_items.issubset(set(plan.clinician_review_items)):
        errors.append("Integrator did not retain Audit clinician-review items")
    checks = {
        "audit_passed": final_audit.audit_status == "passed",
        "activities_are_audited": not unknown,
        "hard_blocked_activities_excluded": not leaked_hard_blocked_ids,
        "no_unexplained_activity_loss": not dropped,
        "care_needs_preserved": not missing_needs,
        "path_activation_consistent": not any(
            "path" in error.lower() or "trigger" in error.lower() for error in errors
        ),
        "narratives_are_activity_grounded": narrative_ids_valid,
        "audit_items_preserved": audit_items.issubset(set(plan.clinician_review_items)),
    }
    if final_audit.audit_status != "passed":
        errors.append("Final pathway coverage audit did not pass")
    result = FinalValidationResult(
        valid=not errors and all(checks.values()),
        checks=checks,
        errors=errors,
        warnings=[],
    )
    result.validate()
    return result
