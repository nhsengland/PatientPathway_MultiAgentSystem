"""Resource-event transformation and replanning support."""

from __future__ import annotations

from hashlib import sha256

from pathway_agent.resource_management.domain.models import (
    CapacitySlot,
    ResourceEvent,
    ResourceEventType,
    ResourceSnapshot,
    content_hash,
)


class ResourceEventMonitor:
    """Create a new immutable snapshot after a resource-state event."""

    agent_id = "resource_event_monitor"

    def apply(
        self, snapshot: ResourceSnapshot, event: ResourceEvent
    ) -> ResourceSnapshot:
        if event.resource_id not in {
            resource.resource_id for resource in snapshot.resources
        }:
            raise ValueError(f"event references unknown resource {event.resource_id}")
        if event.end_slot > snapshot.horizon_slots:
            raise ValueError("resource event extends beyond the snapshot")
        resource = next(
            item for item in snapshot.resources if item.resource_id == event.resource_id
        )
        rows = {
            (row.resource_id, row.slot_index): row for row in snapshot.capacity_calendar
        }
        for slot in range(event.effective_slot, event.end_slot):
            key = (event.resource_id, slot)
            row = rows.get(key) or CapacitySlot(
                resource_id=event.resource_id,
                slot_index=slot,
                open_capacity=resource.total_capacity,
                staffed_capacity=resource.total_capacity,
            )
            if event.event_type == ResourceEventType.ALLOCATION_CANCELLED:
                release = abs(event.capacity_delta)
                reserved = max(0, row.reserved_capacity - release)
                remaining = max(0, release - row.reserved_capacity)
                occupied = max(0, row.occupied_capacity - remaining)
                rows[key] = row.model_copy(
                    update={
                        "reserved_capacity": reserved,
                        "occupied_capacity": occupied,
                    }
                )
                continue
            if event.event_type == ResourceEventType.RESOURCE_OUTAGE:
                new_staffed = row.occupied_capacity + row.reserved_capacity
                rows[key] = row.model_copy(
                    update={
                        "open_capacity": max(row.open_capacity, new_staffed),
                        "staffed_capacity": new_staffed,
                    }
                )
                continue
            delta = event.capacity_delta
            minimum = row.occupied_capacity + row.reserved_capacity
            if event.event_type == ResourceEventType.CAPACITY_REDUCTION:
                delta = -abs(delta)
            elif event.event_type == ResourceEventType.CAPACITY_RELEASE:
                delta = abs(delta)
            new_open = row.open_capacity
            if delta > 0 and row.staffed_capacity == row.open_capacity:
                new_open = min(resource.total_capacity, new_open + delta)
            new_staffed = max(
                minimum,
                min(new_open, row.staffed_capacity + delta),
            )
            rows[key] = row.model_copy(
                update={
                    "open_capacity": new_open,
                    "staffed_capacity": new_staffed,
                }
            )
        raw = snapshot.model_dump(mode="python")
        raw["capacity_calendar"] = tuple(
            sorted(rows.values(), key=lambda item: (item.resource_id, item.slot_index))
        )
        raw["snapshot_id"] = snapshot.snapshot_id + ":event"
        raw["content_hash"] = "pending"
        candidate = ResourceSnapshot.model_validate(raw)
        digest = content_hash(
            candidate.model_dump(mode="json", exclude={"content_hash", "snapshot_id"})
        )
        event_digest = sha256(f"{event.event_id}|{digest}".encode()).hexdigest()[:12]
        return candidate.model_copy(
            update={
                "snapshot_id": f"{snapshot.snapshot_id}:event:{event_digest}",
                "content_hash": digest,
            }
        )
