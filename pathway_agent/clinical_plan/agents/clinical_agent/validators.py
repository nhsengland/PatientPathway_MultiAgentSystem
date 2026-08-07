"""Deterministic validation for ClinicalAgent contributions."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import TeamMember
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    activity_covers_expected_type,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def normalise_activity_sequence(data: JsonDict, position: int) -> JsonDict:
    """Repair only the positional index, never model-authored clinical content."""

    sequence = data.get("sequence")
    if isinstance(sequence, int) and not isinstance(sequence, bool) and sequence >= 1:
        return data
    return {**data, "sequence": position}


def normalise_activity_dependencies(
    activities: list,
    *,
    known_need_ids: set[str],
) -> None:
    """Remove unresolved model labels without inventing care-need dependencies."""

    for activity in activities:
        unresolved = [
            dependency
            for dependency in activity.dependencies
            if dependency not in known_need_ids
        ]
        if not unresolved:
            continue
        activity.dependencies = [
            dependency
            for dependency in activity.dependencies
            if dependency in known_need_ids
        ]
        activity.clinician_review_items.append(
            "Parser removed unresolved care-need dependency labels; phase ordering "
            "remains authoritative: " + ", ".join(unresolved)
        )


def _validate_accountable_need_coverage(
    member: TeamMember,
    activities: list,
) -> None:
    """Fail into the existing correction pass when accountable work was omitted."""

    covered_need_ids = {activity.care_need_id for activity in activities}
    missing = sorted(set(member.accountable_need_ids) - covered_need_ids)
    if missing:
        raise LLMResponseError(
            f"ClinicalAgent {member.agent_id} omitted activities for accountable "
            f"care needs: {missing}"
        )


def validate_accountable_need_contracts(
    member: TeamMember,
    activities: list,
    *,
    assigned_needs: dict,
) -> None:
    """Report every accountable-need defect in one bounded correction request."""

    errors: list[str] = []
    try:
        _validate_accountable_need_coverage(member, activities)
    except LLMResponseError as exc:
        errors.append(str(exc))
    try:
        _validate_accountable_need_activity_type_coverage(
            member,
            activities,
            assigned_needs=assigned_needs,
        )
    except LLMResponseError as exc:
        errors.append(str(exc))
    if errors:
        raise LLMResponseError(" | ".join(errors))


def _validate_accountable_need_activity_type_coverage(
    member: TeamMember,
    activities: list,
    *,
    assigned_needs: dict,
) -> None:
    """Reject semantically mismatched accountable work into the correction pass."""

    activities_by_need: dict[str, list] = {}
    for activity in activities:
        activities_by_need.setdefault(activity.care_need_id, []).append(activity)
    failures: list[str] = []
    for need_id in member.accountable_need_ids:
        need = assigned_needs[need_id]
        need_activities = activities_by_need.get(need_id, [])
        if not need_activities:
            continue
        if any(
            activity_covers_expected_type(expected_type, need_activities)
            for expected_type in need.expected_activity_types
        ):
            continue
        returned_types = sorted(
            {activity.activity_type.value for activity in need_activities}
        )
        failures.append(
            f"{need_id} expects one compatible type from "
            f"{sorted(need.expected_activity_types)}, returned {returned_types}"
        )
    if failures:
        raise LLMResponseError(
            f"ClinicalAgent {member.agent_id} activity types do not satisfy "
            "accountable care-need contracts: " + "; ".join(failures)
        )
