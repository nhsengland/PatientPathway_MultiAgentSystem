"""Project a canonical patient journey from a validated schedule."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256

from pathway_agent.resource_management.domain.models import (
    ActivityDisposition,
    CapacityTransformationAction,
    CompiledPathway,
    JourneySegment,
    ResourceKind,
    ResourceSnapshot,
    ScheduleEntry,
)


class PatientJourneyProjector:
    """Build patient-facing segments without inventing resources or times."""

    component_id = "patient_journey_projector"

    def build(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
        entries: Sequence[ScheduleEntry],
        *,
        site_manager_actions: Sequence[CapacityTransformationAction] = (),
    ) -> tuple[JourneySegment, ...]:
        by_activity = {entry.activity_id: entry for entry in entries}
        resources = {resource.resource_id: resource for resource in snapshot.resources}
        segments: list[JourneySegment] = []
        previous_location: str | None = None
        for activity in pathway.activities:
            entry = by_activity[activity.activity_id]
            resource_ids = tuple(
                allocation.resource_id for allocation in entry.allocations
            )
            location_resource = next(
                (
                    resources[resource_id]
                    for resource_id in resource_ids
                    if resource_id in resources
                    and resources[resource_id].resource_kind
                    in {
                        ResourceKind.WARD_BED,
                        ResourceKind.CRITICAL_CARE_BED,
                        ResourceKind.THEATRE,
                        ResourceKind.IMAGING,
                        ResourceKind.OUTPATIENT,
                    }
                ),
                None,
            )
            location = location_resource.display_name if location_resource else None
            transfer = bool(
                location
                and previous_location
                and location != previous_location
                and entry.disposition
                in {
                    ActivityDisposition.CONFIRMED,
                    ActivityDisposition.PROVISIONAL,
                    ActivityDisposition.ESTIMATED,
                }
            )
            if location and entry.planned_start is not None:
                previous_location = location
            action_ids = tuple(
                action.action_instance_id
                for action in site_manager_actions
                if _action_applies(action, entry, resource_ids)
            )
            segments.append(
                JourneySegment(
                    segment_id=_segment_id(pathway.handoff_id, activity.activity_id),
                    activity_id=activity.activity_id,
                    source_activity_id=activity.source_activity_id,
                    care_need_id=activity.care_need_id,
                    route_id=activity.route_id,
                    title=activity.title,
                    location=location,
                    resource_ids=resource_ids,
                    disposition=entry.disposition,
                    planned_start=entry.planned_start,
                    planned_end=entry.planned_end,
                    clinical_readiness_wait_minutes=(
                        entry.clinical_readiness_wait_minutes
                    ),
                    resource_queue_wait_minutes=(entry.resource_queue_wait_minutes),
                    service_duration_minutes=entry.service_duration_minutes,
                    result_turnaround_minutes=(entry.result_turnaround_minutes),
                    wait_p50_minutes=entry.wait_p50_minutes,
                    wait_p90_minutes=entry.wait_p90_minutes,
                    transfer_required=transfer,
                    site_manager_action_ids=action_ids,
                    patient_explanation=_patient_explanation(
                        activity.title, entry, location
                    ),
                )
            )
        return tuple(segments)


def _patient_explanation(
    title: str,
    entry: ScheduleEntry,
    location: str | None,
) -> str:
    if entry.disposition == ActivityDisposition.INACTIVE_CONDITIONAL:
        return (
            f"{title} is a contingency in your clinical plan. It has not been "
            "activated, so no hospital resource has been reserved."
        )
    if entry.disposition == ActivityDisposition.INFORMATIONAL:
        return (
            f"{title} is included so you know what to expect; it does not "
            "need a separate hospital resource booking."
        )
    if entry.disposition == ActivityDisposition.UNMAPPED:
        return (
            f"{title} cannot yet be booked because the clinical activity has "
            "no validated operational resource mapping."
        )
    if entry.disposition == ActivityDisposition.CONFIGURATION_BLOCKED:
        return (
            f"{title} cannot yet be booked because the hospital resource "
            "configuration is incomplete."
        )
    if entry.disposition == ActivityDisposition.DEFERRED:
        reason = entry.reason or "suitable capacity is not currently available"
        return f"{title} is not yet booked: {reason}."
    if entry.planned_start is None or entry.planned_end is None:
        return f"{title} has no confirmed time."
    place = f" in {location}" if location else ""
    wait = (
        f" The expected resource queue is "
        f"{entry.resource_queue_wait_minutes} minutes "
        f"(p50 {entry.wait_p50_minutes}, p90 {entry.wait_p90_minutes})."
    )
    return (
        f"{title} is planned{place} from "
        f"{entry.planned_start.isoformat()} to {entry.planned_end.isoformat()}." + wait
    )


def _action_applies(
    action: CapacityTransformationAction,
    entry: ScheduleEntry,
    resource_ids: tuple[str, ...],
) -> bool:
    if action.target_resource_id not in resource_ids:
        return False
    return any(
        allocation.resource_id == action.target_resource_id
        and allocation.start_slot < action.end_slot
        and action.start_slot < allocation.end_slot
        for allocation in entry.allocations
    )


def _segment_id(handoff_id: str, activity_id: str) -> str:
    return "journey:" + sha256(f"{handoff_id}|{activity_id}".encode()).hexdigest()[:20]
