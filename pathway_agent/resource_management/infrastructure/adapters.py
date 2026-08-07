"""Adapters from read-only resource views into domain models."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from pathway_agent.resource_management.domain.models import (
    AnonymousDemandBlock,
    CapacitySlot,
    ExistingResourceAllocation,
    ResourceDefinition,
    ResourceKind,
    ResourceSnapshot,
    SiteManagerActionDefinition,
    SiteManagerActionType,
    content_hash,
)


class SnapshotAdaptationError(ValueError):
    pass


class ResourceSnapshotAdapter:
    """Convert a typed MCP snapshot view without accepting arbitrary data."""

    @classmethod
    def adapt(cls, value: Any) -> ResourceSnapshot:
        if isinstance(value, ResourceSnapshot):
            return value
        raw = _mapping(value)
        start = _datetime(raw.get("horizon_start_utc"), "horizon_start_utc")
        end = _datetime(raw.get("horizon_end_utc"), "horizon_end_utc")
        slot_minutes = int(raw.get("slot_minutes") or 15)
        horizon_slots = int(
            raw.get("horizon_slots")
            or (end - start).total_seconds() // (slot_minutes * 60)
        )
        resources = tuple(
            cls._resource(item, default_site=str(raw.get("site_id") or "unknown"))
            for item in _items(raw.get("resources"))
        )
        raw_allocations = _items(raw.get("existing_allocations"))
        raw_blocks = _items(raw.get("anonymous_demand_blocks"))
        raw_capacity = _items(raw.get("capacity_calendar"))
        capacity = (
            cls._expand_capacity_spans(
                raw_capacity,
                raw_allocations=raw_allocations,
                raw_blocks=raw_blocks,
                horizon_slots=horizon_slots,
            )
            if any(
                "slot_index" not in _mapping(item) and "start_slot" in _mapping(item)
                for item in raw_capacity
            )
            else tuple(cls._capacity(item) for item in raw_capacity)
        )
        allocations = tuple(cls._allocation(item) for item in raw_allocations)
        blocks = tuple(cls._block(item) for item in raw_blocks)
        actions = tuple(
            cls._action(item)
            for item in _items(
                raw.get("action_catalog")
                or raw.get("site_manager_action_catalog")
                or raw.get("site_manager_actions")
            )
        )
        candidate = ResourceSnapshot(
            hospital_model_id=_text(raw, "hospital_model_id"),
            site_id=_text(raw, "site_id"),
            scenario_id=_text(raw, "scenario_id"),
            snapshot_id=_text(raw, "snapshot_id"),
            as_of=_datetime(raw.get("as_of"), "as_of"),
            timezone=str(raw.get("timezone") or "Europe/London"),
            horizon_start_utc=start,
            horizon_end_utc=end,
            slot_minutes=slot_minutes,
            horizon_slots=horizon_slots,
            quality_status=str(raw.get("quality_status") or "unknown"),
            content_hash=str(raw.get("content_hash") or "pending"),
            resources=resources,
            capacity_calendar=capacity,
            existing_allocations=allocations,
            anonymous_demand_blocks=blocks,
            action_catalog=actions,
            # DGH data-v2 is adapted into the Phase-2 V7 canonical contract.
            schema_version="7.0.0",
        )
        if candidate.content_hash == "pending":
            digest = content_hash(
                candidate.model_dump(mode="json", exclude={"content_hash"})
            )
            candidate = candidate.model_copy(update={"content_hash": digest})
        return candidate

    @staticmethod
    def _resource(value: Any, *, default_site: str) -> ResourceDefinition:
        raw = _mapping(value)
        raw_domain = str(raw.get("resource_domain") or "").strip().lower()
        raw_kind = str(
            raw.get("resource_kind")
            or raw_domain
            or raw.get("resource_type")
            or raw.get("kind")
            or "other"
        )
        explicit_capacity = raw.get("total_capacity")
        if explicit_capacity is None:
            explicit_capacity = raw.get("capacity")
        if explicit_capacity is None:
            explicit_capacity = raw.get("nominal_capacity")
        care_level = _optional_text(raw.get("care_level"))
        if care_level is None:
            if raw_domain == "critical_care":
                care_level = "critical_care"
            elif raw_domain == "bed":
                care_level = "inpatient_ward"
        return ResourceDefinition(
            resource_id=_text(raw, "resource_id"),
            resource_kind=_resource_kind(raw_kind),
            display_name=str(
                raw.get("display_name")
                or raw.get("resource_name")
                or raw.get("resource_id")
            ),
            site_id=str(raw.get("site_id") or default_site),
            total_capacity=int(
                explicit_capacity if explicit_capacity is not None else 1
            ),
            capabilities=frozenset(_text_items(raw.get("capabilities"))),
            care_level=care_level,
            parent_resource_id=_optional_text(raw.get("parent_resource_id")),
            active=bool(raw.get("active", True)),
            metadata=dict(raw.get("metadata") or {}),
        )

    @classmethod
    def _expand_capacity_spans(
        cls,
        spans: tuple[Any, ...],
        *,
        raw_allocations: tuple[Any, ...],
        raw_blocks: tuple[Any, ...],
        horizon_slots: int,
    ) -> tuple[CapacitySlot, ...]:
        """Expand compact MCP spans without subtracting represented demand twice."""

        represented: dict[tuple[str, int], int] = defaultdict(int)
        for item in (*raw_allocations, *raw_blocks):
            row = _mapping(item)
            if not bool(row.get("represented_in_reserved_capacity", False)):
                continue
            resource_id = _text(row, "resource_id")
            quantity = int(row.get("quantity") or 1)
            start_slot = int(row.get("start_slot") or 0)
            end_slot = int(row.get("end_slot"))
            for slot in range(start_slot, end_slot):
                represented[(resource_id, slot)] += quantity

        result: list[CapacitySlot] = []
        for item in spans:
            row = _mapping(item)
            resource_id = _text(row, "resource_id")
            start_slot = int(row.get("start_slot") or 0)
            end_slot = int(row.get("end_slot"))
            if start_slot < 0 or end_slot <= start_slot or end_slot > horizon_slots:
                raise SnapshotAdaptationError(
                    f"invalid capacity span for {resource_id}: "
                    f"[{start_slot}, {end_slot})"
                )
            open_capacity = int(row.get("open_capacity") or 0)
            staffed_capacity = int(row.get("staffed_capacity") or 0)
            occupied_capacity = int(row.get("occupied_capacity") or 0)
            reserved_capacity = int(row.get("reserved_capacity") or 0)
            for slot in range(start_slot, end_slot):
                adjusted_reserved = reserved_capacity - represented[(resource_id, slot)]
                if adjusted_reserved < 0:
                    raise SnapshotAdaptationError(
                        "represented demand exceeds reserved capacity for "
                        f"{resource_id} at slot {slot}"
                    )
                result.append(
                    CapacitySlot(
                        resource_id=resource_id,
                        slot_index=slot,
                        open_capacity=open_capacity,
                        staffed_capacity=staffed_capacity,
                        occupied_capacity=occupied_capacity,
                        reserved_capacity=adjusted_reserved,
                    )
                )
        return tuple(
            sorted(
                result,
                key=lambda item: (item.resource_id, item.slot_index),
            )
        )

    @staticmethod
    def _capacity(value: Any) -> CapacitySlot:
        raw = _mapping(value)
        available = raw.get("available_capacity")
        open_capacity = int(
            raw.get("open_capacity")
            if raw.get("open_capacity") is not None
            else raw.get("capacity")
            if raw.get("capacity") is not None
            else available
            if available is not None
            else 0
        )
        staffed = int(
            raw.get("staffed_capacity")
            if raw.get("staffed_capacity") is not None
            else open_capacity
        )
        return CapacitySlot(
            resource_id=_text(raw, "resource_id"),
            slot_index=int(raw.get("slot_index") or 0),
            open_capacity=open_capacity,
            staffed_capacity=staffed,
            occupied_capacity=int(raw.get("occupied_capacity") or 0),
            reserved_capacity=int(raw.get("reserved_capacity") or 0),
        )

    @staticmethod
    def _allocation(value: Any) -> ExistingResourceAllocation:
        raw = _mapping(value)
        return ExistingResourceAllocation(
            allocation_id=str(
                raw.get("allocation_id")
                or raw.get("commitment_id")
                or raw.get("block_id")
            ),
            resource_id=_text(raw, "resource_id"),
            start_slot=int(raw.get("start_slot") or 0),
            end_slot=int(raw.get("end_slot")),
            quantity=int(raw.get("quantity") or 1),
            provisional=bool(raw.get("provisional", False)),
        )

    @staticmethod
    def _block(value: Any) -> AnonymousDemandBlock:
        raw = _mapping(value)
        raw_priority = raw.get("priority_class")
        priority_aliases = {"critical": 1, "urgent": 2, "routine": 4}
        priority = (
            priority_aliases.get(str(raw_priority).strip().lower(), 5)
            if not isinstance(raw_priority, int)
            else raw_priority
        )
        return AnonymousDemandBlock(
            block_id=_text(raw, "block_id"),
            resource_id=_text(raw, "resource_id"),
            start_slot=int(raw.get("start_slot") or 0),
            end_slot=int(raw.get("end_slot")),
            quantity=int(raw.get("quantity") or 1),
            priority_class=priority,
            required_capabilities=frozenset(
                _text_items(raw.get("required_capabilities"))
            ),
            movable=bool(raw.get("movable", False)),
            allowed_destination_ids=tuple(
                _text_items(raw.get("allowed_destination_ids"))
            ),
            minimum_dwell_slots=int(raw.get("minimum_dwell_slots") or 0),
            move_cost=int(raw.get("move_cost") or 1),
        )

    @staticmethod
    def _action(value: Any) -> SiteManagerActionDefinition:
        raw = _mapping(value)
        raw_action_type = str(raw.get("action_type")).lower()
        action_aliases = {
            "move_anonymous_capacity_block": (
                SiteManagerActionType.MOVE_ANONYMOUS_CAPACITY.value
            )
        }
        maximum_uses = raw.get("maximum_uses")
        if maximum_uses is None:
            maximum_uses = raw.get("maximum_rounds")
        requires_source_decrement = raw.get("requires_source_decrement")
        if requires_source_decrement is None:
            requires_source_decrement = raw_action_type in {
                "redeploy_staff",
                "move_portable_equipment",
            }
        return SiteManagerActionDefinition(
            action_id=_text(raw, "action_id"),
            action_type=SiteManagerActionType(
                action_aliases.get(raw_action_type, raw_action_type)
            ),
            source_resource_ids=tuple(_text_items(raw.get("source_resource_ids"))),
            target_resource_ids=tuple(_text_items(raw.get("target_resource_ids"))),
            maximum_quantity=int(raw.get("maximum_quantity") or 1),
            maximum_uses=int(maximum_uses or 1),
            start_slot=int(raw.get("start_slot") or 0),
            end_slot=(
                int(raw["end_slot"]) if raw.get("end_slot") is not None else None
            ),
            requires_source_decrement=bool(requires_source_decrement),
            authorised=bool(
                raw.get(
                    "authorised",
                    raw.get("enabled", True),
                )
            ),
            priority=int(raw.get("priority") or 100),
        )


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, Mapping):
            return result
    raise SnapshotAdaptationError(
        f"unsupported resource snapshot value {type(value).__name__}"
    )


def _items(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, Mapping):
        return tuple(value.values())
    if isinstance(value, (str, bytes)):
        raise SnapshotAdaptationError("resource collection cannot be text")
    return tuple(value)


def _text(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if value is None or not str(value).strip():
        raise SnapshotAdaptationError(f"missing resource field {key}")
    return str(value).strip()


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _text_items(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    return tuple(str(item) for item in value if str(item).strip())


def _datetime(value: Any, field_name: str) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        try:
            result = datetime.fromisoformat(value)
        except ValueError as exc:
            raise SnapshotAdaptationError(f"{field_name} is not ISO-8601") from exc
    else:
        raise SnapshotAdaptationError(f"missing datetime {field_name}")
    if result.tzinfo is None or result.utcoffset() is None:
        raise SnapshotAdaptationError(f"{field_name} must be timezone-aware")
    return result.astimezone(UTC)


def _resource_kind(value: str) -> ResourceKind:
    normalised = value.strip().lower().replace(" ", "_")
    aliases = {
        "bed": ResourceKind.WARD_BED,
        "bed_pool": ResourceKind.WARD_BED,
        "ward": ResourceKind.WARD_BED,
        "ward_bed_pool": ResourceKind.WARD_BED,
        "critical_care": ResourceKind.CRITICAL_CARE_BED,
        "critical_care_bed_pool": ResourceKind.CRITICAL_CARE_BED,
        "procedure": ResourceKind.THEATRE,
        "operating_theatre": ResourceKind.THEATRE,
        "theatre_room": ResourceKind.THEATRE,
        "recovery": ResourceKind.PACU_BAY,
        "pacu": ResourceKind.PACU_BAY,
        "imaging": ResourceKind.IMAGING,
        "scanner": ResourceKind.IMAGING,
        "imaging_room": ResourceKind.IMAGING,
        "laboratory": ResourceKind.LABORATORY,
        "lab": ResourceKind.LABORATORY,
        "workforce": ResourceKind.WORKFORCE,
        "staff": ResourceKind.WORKFORCE,
        "monitoring": ResourceKind.MONITORING,
        "monitor": ResourceKind.MONITORING,
        "pharmacy": ResourceKind.PHARMACY,
        "transport": ResourceKind.TRANSPORT,
        "porter": ResourceKind.TRANSPORT,
        "care_location": ResourceKind.OTHER,
    }
    if normalised in aliases:
        return aliases[normalised]
    try:
        return ResourceKind(normalised)
    except ValueError:
        return ResourceKind.OTHER
