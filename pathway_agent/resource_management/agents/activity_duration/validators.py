"""Deterministic validators for UnconstrainedDurationAgent."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    DurationAgentDecision,
    DurationDecisionBasis,
    DurationEvidenceRole,
)

FORBIDDEN_DURATION_INPUT_KEYS = frozenset(
    {
        "availability",
        "available_capacity",
        "capacity",
        "capacity_calendar",
        "existing_allocations",
        "allocations",
        "queue",
        "queue_wait",
        "wait_distribution",
        "wait_p50_minutes",
        "wait_p90_minutes",
        "earliest_available_slot",
    }
)


def strict_optional_positive_int(value: Any, field_name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a strict positive integer or null")


def reject_scheduling_inputs(value: Any, path: str = "input") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).strip().lower() in FORBIDDEN_DURATION_INPUT_KEYS:
                raise ValueError(
                    f"UnconstrainedDurationAgent forbids scheduling input {path}.{key}"
                )
            reject_scheduling_inputs(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            reject_scheduling_inputs(item, f"{path}[{index}]")


def validate_duration_decision(
    output: DurationAgentDecision,
    *,
    activity_id: str,
    agent_id: str,
    occurrence_count: int | None,
    clinical_minutes: int | None,
    status: str,
    evidence_roles: Mapping[str, DurationEvidenceRole],
) -> None:
    if output.activity_id != activity_id:
        raise ValueError("duration decision references another activity")
    if output.agent_id != agent_id:
        raise ValueError("duration decision has an unexpected agent_id")
    if output.occurrence_count != occurrence_count:
        raise ValueError("duration decision changed occurrence_count")
    unknown_ids = (set(output.evidence_ids) | set(output.excluded_evidence_ids)) - set(
        evidence_roles
    )
    if unknown_ids:
        raise ValueError(
            "duration decision references unknown evidence IDs: "
            + ", ".join(sorted(unknown_ids))
        )
    non_intrinsic_used = {
        evidence_id
        for evidence_id in output.evidence_ids
        if evidence_roles[evidence_id]
        != DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
    }
    if non_intrinsic_used:
        raise ValueError(
            "only intrinsic_service_reference evidence may support "
            "unconstrained duration"
        )
    expected_excluded = {
        evidence_id
        for evidence_id, role in evidence_roles.items()
        if role != DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
    }
    if set(output.excluded_evidence_ids) != expected_excluded:
        raise ValueError(
            "all and only non-intrinsic evidence must be explicitly listed in "
            "excluded_evidence_ids"
        )
    clinical_known = isinstance(clinical_minutes, int) and not isinstance(
        clinical_minutes, bool
    )
    if status in {"not_applicable", "activity_duration_not_applicable"}:
        if output.unconstrained_minutes_per_occurrence is not None:
            raise ValueError("not-applicable activity duration must remain null")
        if output.evidence_ids:
            raise ValueError("not-applicable activity cannot use duration evidence")
        return
    if output.basis == DurationDecisionBasis.CLINICAL:
        if output.evidence_ids:
            raise ValueError("clinical basis cannot cite resource-reference evidence")
        expected = clinical_minutes if clinical_known else None
        if output.unconstrained_minutes_per_occurrence != expected:
            raise ValueError("clinical basis must preserve the clinical duration")
    elif output.basis == DurationDecisionBasis.CLINICAL_PLUS_RESOURCE_REFERENCE:
        if not clinical_known or not output.evidence_ids:
            raise ValueError(
                "clinical_plus_resource_reference requires both clinical minutes "
                "and intrinsic evidence"
            )
    elif output.basis == DurationDecisionBasis.RESOURCE_REFERENCE:
        if clinical_known or not output.evidence_ids:
            raise ValueError(
                "resource_reference is only valid when clinical minutes are "
                "unavailable and intrinsic evidence is cited"
            )
    if output.unconstrained_minutes_per_occurrence is None and (
        clinical_known or output.evidence_ids
    ):
        raise ValueError("supported duration decision cannot discard all estimates")
