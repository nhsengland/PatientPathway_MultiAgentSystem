"""Build stable resource-planning identities, statuses, and handoff values."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from pydantic import BaseModel

from pathway_agent.resource_management.domain.models import (
    ActivityDisposition,
    CompiledPathway,
    ResourcePlanningStatus,
    ScheduleAttempt,
)
from pathway_agent.resource_management.domain.policy import (
    AuthorizedCapacityActionExecutor,
)


def result_status(
    pathway: CompiledPathway,
    attempt: ScheduleAttempt,
    *,
    accepted_action_count: int,
    validation_ok: bool,
) -> ResourcePlanningStatus:
    if not validation_ok:
        return ResourcePlanningStatus.AGENT_FAILURE
    if attempt.solver_status == "timeout":
        return ResourcePlanningStatus.SOLVER_TIMEOUT
    if any(
        entry.disposition
        in {
            ActivityDisposition.UNRESOLVED,
            ActivityDisposition.CONFIGURATION_BLOCKED,
        }
        for entry in attempt.entries
    ):
        return ResourcePlanningStatus.RESOURCE_CONFIGURATION_INCOMPLETE
    if any(
        activity.mapping_status == "unmapped"
        and condition_is_executable(activity, pathway)
        for activity in pathway.activities
    ):
        return ResourcePlanningStatus.MAPPING_INCOMPLETE
    deferred = [
        entry
        for entry in attempt.entries
        if entry.disposition == ActivityDisposition.DEFERRED
    ]
    scheduled = [
        entry
        for entry in attempt.entries
        if entry.disposition
        in {
            ActivityDisposition.CONFIRMED,
            ActivityDisposition.PROVISIONAL,
            ActivityDisposition.ESTIMATED,
        }
    ]
    if deferred:
        if scheduled:
            return ResourcePlanningStatus.PARTIALLY_SCHEDULED
        if accepted_action_count >= AuthorizedCapacityActionExecutor.max_rounds:
            return ResourcePlanningStatus.UNSCHEDULABLE_UNDER_FROZEN_PLAN
        return ResourcePlanningStatus.DEFERRED_AWAITING_CAPACITY
    if any(
        entry.disposition == ActivityDisposition.INACTIVE_CONDITIONAL
        for entry in attempt.entries
    ):
        return ResourcePlanningStatus.COMPLETED_WITH_CONDITIONALS
    return ResourcePlanningStatus.COMPLETED


def capacity_only(certificate: Any) -> bool:
    allowed = {
        "capacity_shortfall",
        "candidate_unavailable",
        "global_infeasibility",
    }
    return bool(certificate.conflicts) and all(
        conflict.conflict_type in allowed and bool(conflict.resource_ids)
        for conflict in certificate.conflicts
    )


def condition_is_executable(activity: Any, pathway: CompiledPathway) -> bool:
    if activity.activation_status != "conditional":
        return True
    state = next(
        (
            condition.state.value
            for condition in pathway.conditions
            if condition.condition_id == activity.condition_id
        ),
        "inactive",
    )
    return state == "activated"


def run_id(
    plan_hash: str,
    snapshot_id: str,
    idempotency_key: str,
    random_seed: int,
    configuration_hash: str,
) -> str:
    return (
        "resource-run:"
        + sha256(
            (
                f"{plan_hash}|{snapshot_id}|{idempotency_key}|{random_seed}|"
                f"{configuration_hash}"
            ).encode()
        ).hexdigest()[:24]
    )


def handoff_value(value: Any, key: str) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def handoff_activities(
    handoff: Any,
    *,
    validate: bool = True,
) -> tuple[Mapping[str, Any], ...]:
    if validate:
        method = getattr(handoff, "validate", None)
        if callable(method):
            method()
    if isinstance(handoff, Mapping):
        raw = handoff
    elif isinstance(handoff, BaseModel):
        raw = handoff.model_dump(mode="python")
    elif hasattr(handoff, "to_dict"):
        raw = handoff.to_dict()
    elif hasattr(handoff, "__dataclass_fields__"):
        raw = asdict(handoff)
    else:
        if validate:
            raise TypeError("unsupported clinical handoff")
        return ()
    values = raw.get("activities") or ()
    if isinstance(values, Mapping):
        values = values.values()
    return tuple(
        item
        if isinstance(item, Mapping)
        else item.model_dump(mode="python")
        if isinstance(item, BaseModel)
        else item.to_dict()
        if hasattr(item, "to_dict")
        else {}
        for item in values
    )


def priority_class(priority: int) -> str:
    if priority <= 1:
        return "critical"
    if priority <= 2:
        return "urgent"
    return "routine"


def safe_anchor(value: Any, provided: datetime | None) -> datetime:
    if provided is not None:
        try:
            return aware_utc(provided)
        except ValueError:
            pass
    raw = handoff_value(value, "planning_anchor")
    if isinstance(raw, datetime):
        try:
            return aware_utc(raw)
        except ValueError:
            pass
    if isinstance(raw, str):
        try:
            return aware_utc(datetime.fromisoformat(raw))
        except ValueError:
            pass
    return datetime(1970, 1, 1, tzinfo=UTC)


def aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("planning_anchor must be timezone-aware")
    return value.astimezone(UTC)
