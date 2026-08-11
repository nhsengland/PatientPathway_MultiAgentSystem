"""Parse and validate inputs for UnconstrainedDurationAgent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    DurationEvidenceRole,
)
from pathway_agent.resource_management.agents._shared.runtime import (
    mapping,
    required_id,
    sequence_of_mappings,
)
from pathway_agent.resource_management.agents.activity_duration.validators import (
    reject_scheduling_inputs,
    strict_optional_positive_int,
)


@dataclass(frozen=True, slots=True)
class DurationInputs:
    context: dict[str, Any]
    evidence: list[dict[str, Any]]
    profile: dict[str, Any]
    activity_id: str
    clinical_minutes: int | None
    occurrence_count: int | None
    status: str
    evidence_roles: dict[str, DurationEvidenceRole]


def parse_duration_inputs(
    *,
    activity_context: Mapping[str, Any],
    duration_evidence: Sequence[Mapping[str, Any]],
    responsible_profile: Mapping[str, Any],
) -> DurationInputs:
    context = mapping(activity_context, "activity_context")
    evidence = sequence_of_mappings(duration_evidence, "duration_evidence")
    profile = mapping(responsible_profile, "responsible_profile")
    reject_scheduling_inputs(context)
    reject_scheduling_inputs(evidence)

    activity_id = required_id(context, "activity_id", "source_activity_id")
    clinical = context.get("activity_duration")
    if not isinstance(clinical, Mapping):
        raise ValueError("activity_context must contain an activity_duration object")
    clinical_data = mapping(clinical, "activity_duration")
    clinical_minutes = clinical_data.get("minutes_per_occurrence")
    occurrence_count = clinical_data.get("occurrence_count")
    strict_optional_positive_int(
        clinical_minutes, "activity_duration.minutes_per_occurrence"
    )
    strict_optional_positive_int(occurrence_count, "activity_duration.occurrence_count")
    status = str(clinical_data.get("status") or "").strip().lower()
    if not status:
        raise ValueError("activity_duration.status is required")

    evidence_roles: dict[str, DurationEvidenceRole] = {}
    for index, item in enumerate(evidence):
        evidence_id = required_id(item, "evidence_id")
        if evidence_id in evidence_roles:
            raise ValueError(f"duplicate duration evidence ID: {evidence_id}")
        try:
            role = DurationEvidenceRole(
                str(item.get("evidence_role", item.get("role")))
            )
        except ValueError as exc:
            raise ValueError(
                f"duration_evidence[{index}] has invalid evidence role"
            ) from exc
        if role == DurationEvidenceRole.QUEUE_WAIT:
            raise ValueError(
                "queue_wait evidence must not be exposed to UnconstrainedDurationAgent"
            )
        eligible = item.get("eligible_for_unconstrained_duration")
        if eligible is not None:
            if not isinstance(eligible, bool):
                raise ValueError("eligible_for_unconstrained_duration must be boolean")
            if eligible != (role == DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE):
                raise ValueError(
                    "duration evidence eligibility conflicts with its deterministic "
                    "semantic role"
                )
        evidence_roles[evidence_id] = role

    return DurationInputs(
        context=context,
        evidence=evidence,
        profile=profile,
        activity_id=activity_id,
        clinical_minutes=clinical_minutes,
        occurrence_count=occurrence_count,
        status=status,
        evidence_roles=evidence_roles,
    )
