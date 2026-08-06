"""Adapt validated resource data into resource-domain models."""

from __future__ import annotations

from collections import defaultdict

from pathway_agent.resource_management.domain.models import (
    AnonymousDemandBlock as CanonicalAnonymousDemandBlock,
)
from pathway_agent.resource_management.domain.models import (
    CapacitySlot,
    ExistingResourceAllocation,
    RequirementTemplate,
    ResourceDefinition,
    ResourceKind,
    ResourceMappingRule,
    ResourceSnapshot,
    SiteManagerActionDefinition,
    SiteManagerActionType,
)

from .models import (
    QualityStatus,
    ResourceRequirementRule,
    ScenarioData,
)

_DOMAIN_KIND = {
    "bed": ResourceKind.WARD_BED,
    "critical_care": ResourceKind.CRITICAL_CARE_BED,
    "procedure": ResourceKind.THEATRE,
    "recovery": ResourceKind.PACU_BAY,
    "imaging": ResourceKind.IMAGING,
    "laboratory": ResourceKind.LABORATORY,
    "workforce": ResourceKind.WORKFORCE,
    "monitoring": ResourceKind.MONITORING,
    "pharmacy": ResourceKind.PHARMACY,
    "transport": ResourceKind.TRANSPORT,
    "care_location": ResourceKind.OTHER,
}

_ACTION_KIND = {
    "open_flex_capacity": SiteManagerActionType.OPEN_FLEX_CAPACITY,
    "redeploy_staff": SiteManagerActionType.REDEPLOY_STAFF,
    "move_portable_equipment": SiteManagerActionType.MOVE_PORTABLE_EQUIPMENT,
    "convert_preauthorised_bay": SiteManagerActionType.CONVERT_PREAUTHORISED_BAY,
    "move_anonymous_capacity_block": SiteManagerActionType.MOVE_ANONYMOUS_CAPACITY,
    "resequence_provisional_demand": (
        SiteManagerActionType.RESEQUENCE_PROVISIONAL_DEMAND
    ),
    "activate_surge_roster": SiteManagerActionType.ACTIVATE_SURGE_ROSTER,
}

_PRIORITY_CLASS = {"critical": 1, "urgent": 2, "routine": 4}


def to_canonical_snapshot(
    data: ScenarioData,
    *,
    quality_status: QualityStatus,
) -> ResourceSnapshot:
    """Expand compact capacity spans into the canonical per-slot snapshot."""

    manifest = data.manifest
    included = set(manifest.included_resource_ids)
    ward_matrix = {row.ward_id: row for row in data.ward_capabilities}
    represented_by_slot: dict[tuple[str, int], int] = defaultdict(int)
    for row in data.existing_resource_commitments:
        if not row.represented_in_reserved_capacity:
            continue
        for slot in range(row.start_slot, row.end_slot):
            represented_by_slot[(row.resource_id, slot)] += row.quantity
    for row in data.anonymous_demand_blocks:
        if not row.represented_in_reserved_capacity:
            continue
        for slot in range(row.start_slot, row.end_slot):
            represented_by_slot[(row.resource_id, slot)] += row.quantity

    resources = []
    for row in sorted(data.resources, key=lambda item: item.resource_id):
        if row.resource_id not in included:
            continue
        ward = ward_matrix.get(row.resource_id)
        resources.append(
            ResourceDefinition(
                resource_id=row.resource_id,
                resource_kind=_DOMAIN_KIND[row.resource_domain],
                display_name=row.display_name,
                site_id=row.site_id,
                total_capacity=row.total_capacity,
                capabilities=row.capabilities,
                care_level=ward.care_level if ward is not None else None,
                parent_resource_id=row.parent_resource_id,
                active=row.active,
                metadata={
                    "resource_domain": row.resource_domain,
                    "resource_type": row.resource_type,
                    "resource_subtype": row.resource_subtype,
                    "capacity_unit": row.capacity_unit,
                    "ward_type_id": row.ward_type_id,
                    "synthetic": row.synthetic,
                    "provenance": row.provenance,
                },
            )
        )

    capacity_calendar = tuple(
        CapacitySlot(
            resource_id=span.resource_id,
            slot_index=slot_index,
            open_capacity=span.open_capacity,
            staffed_capacity=span.staffed_capacity,
            occupied_capacity=span.occupied_capacity,
            # Canonical ResourceSnapshot.capacity_index() subtracts explicit
            # allocations/blocks after reading the slot. Remove their
            # represented share here, retaining only anonymous aggregate
            # reserve that has no explicit row.
            reserved_capacity=span.reserved_capacity
            - represented_by_slot[(span.resource_id, slot_index)],
        )
        for span in sorted(
            data.capacity_calendar,
            key=lambda item: (item.resource_id, item.start_slot),
        )
        for slot_index in range(span.start_slot, span.end_slot)
    )
    allocations = tuple(
        ExistingResourceAllocation(
            allocation_id=row.commitment_id,
            resource_id=row.resource_id,
            start_slot=row.start_slot,
            end_slot=row.end_slot,
            quantity=row.quantity,
            provisional=row.provisional,
        )
        for row in data.existing_resource_commitments
    )
    blocks = tuple(
        CanonicalAnonymousDemandBlock(
            block_id=row.block_id,
            resource_id=row.resource_id,
            start_slot=row.start_slot,
            end_slot=row.end_slot,
            quantity=row.quantity,
            priority_class=_PRIORITY_CLASS[row.priority_class],
            required_capabilities=row.required_capabilities,
            movable=row.movable,
            allowed_destination_ids=row.allowed_destination_ids,
            minimum_dwell_slots=row.minimum_dwell_slots,
            move_cost=row.move_cost,
        )
        for row in data.anonymous_demand_blocks
    )
    actions = tuple(
        SiteManagerActionDefinition(
            action_id=row.action_id,
            action_type=_ACTION_KIND[row.action_type],
            source_resource_ids=row.source_resource_ids,
            target_resource_ids=row.target_resource_ids,
            maximum_quantity=row.maximum_quantity,
            maximum_uses=row.maximum_rounds,
            start_slot=0,
            end_slot=manifest.horizon_slots,
            requires_source_decrement=row.action_type
            in {"redeploy_staff", "move_portable_equipment"},
            authorised=row.enabled,
            priority=_action_priority(row.action_type),
        )
        for row in data.site_manager_actions
        if row.enabled
        and set(row.target_resource_ids).issubset(included)
        and set(row.source_resource_ids).issubset(included)
    )
    return ResourceSnapshot(
        hospital_model_id=manifest.hospital_model_id,
        site_id=manifest.site_id,
        scenario_id=manifest.scenario_id,
        snapshot_id=manifest.snapshot_id,
        as_of=manifest.as_of,
        timezone=manifest.timezone,
        horizon_start_utc=manifest.horizon_start_utc,
        horizon_end_utc=manifest.horizon_end_utc,
        slot_minutes=manifest.slot_minutes,
        horizon_slots=manifest.horizon_slots,
        quality_status=quality_status.value,
        content_hash=manifest.content_hash,
        resources=tuple(resources),
        capacity_calendar=capacity_calendar,
        existing_allocations=allocations,
        anonymous_demand_blocks=blocks,
        action_catalog=actions,
    )


def to_canonical_mapping_rules(
    data: ScenarioData,
) -> tuple[ResourceMappingRule, ...]:
    """Convert exact data rules into compiler selectors and templates."""

    bridge_sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    bridge_provenance: dict[tuple[str, str], set[str]] = defaultdict(set)
    mappings_by_operational: dict[
        tuple[str, str],
        list,
    ] = defaultdict(list)
    for mapping in data.clinical_resource_mapping:
        if (
            mapping.mapping_status != "curated"
            or mapping.operational_code_system is None
            or mapping.operational_code is None
        ):
            continue
        key = (mapping.operational_code_system, mapping.operational_code)
        mappings_by_operational[key].append(mapping)
        bridge_sources[key].add(mapping.source_code)
        bridge_sources[key].add(f"{mapping.source_code_system}:{mapping.source_code}")
        bridge_provenance[key].add(mapping.mapping_id)
    for siblings in mappings_by_operational.values():
        sibling_codes = {
            value
            for mapping in siblings
            for value in (
                mapping.source_code,
                f"{mapping.source_code_system}:{mapping.source_code}",
            )
        }
        sibling_ids = {mapping.mapping_id for mapping in siblings}
        for mapping in siblings:
            source_key = (mapping.source_code_system, mapping.source_code)
            bridge_sources[source_key].update(sibling_codes)
            bridge_provenance[source_key].update(sibling_ids)

    grouped: dict[
        tuple[str, frozenset[str], frozenset[str], frozenset[str]],
        list[ResourceRequirementRule],
    ] = defaultdict(list)
    for row in data.requirement_rules:
        activity_types = (
            frozenset({row.match_code.lower()})
            if row.match_code_system == "ACTIVITY_TYPE"
            else frozenset({row.activity_type.lower()})
        )
        bridged_codes = bridge_sources.get(
            (row.match_code_system, row.match_code),
            set(),
        )
        service_codes = (
            frozenset(
                {
                    row.match_code,
                    f"{row.match_code_system}:{row.match_code}",
                    *bridged_codes,
                }
            )
            if row.match_code_system in {"MSC", "TFC", "SERVICE_ID"}
            else frozenset()
        )
        procedure_codes = (
            frozenset(
                {
                    row.match_code,
                    f"{row.match_code_system}:{row.match_code}",
                    *bridged_codes,
                }
            )
            if row.match_code_system in {"OPCS4", "NICIP", "LAB_GROUP"}
            else frozenset()
        )
        key = (
            row.match_code_system,
            activity_types,
            service_codes,
            procedure_codes,
        )
        grouped[key].append(row)

    rules: list[ResourceMappingRule] = []
    grouped_items = sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0],
            tuple(sorted(item[0][1])),
            tuple(sorted(item[0][2])),
            tuple(sorted(item[0][3])),
        ),
    )
    for (
        code_system,
        activity_types,
        service_codes,
        procedure_codes,
    ), rows in grouped_items:
        templates = tuple(
            RequirementTemplate(
                resource_kind=_DOMAIN_KIND[row.resource_domain],
                quantity=row.quantity,
                duration_minutes=row.duration_slots * data.manifest.slot_minutes,
                start_offset_minutes=row.start_offset_slots
                * data.manifest.slot_minutes,
                hard=row.hard_after_activation,
                required_capabilities=row.required_capabilities,
                alternative_group=row.alternative_group,
                placement_phase=row.placement_phase,
            )
            for row in sorted(rows, key=lambda item: item.rule_id)
        )
        selector = (
            (min(service_codes) if service_codes else None)
            or (min(procedure_codes) if procedure_codes else None)
            or (min(activity_types) if activity_types else "generic")
        )
        rules.append(
            ResourceMappingRule(
                mapping_id=f"data-v2:{code_system}:{selector}",
                activity_types=activity_types,
                service_codes=service_codes,
                procedure_codes=procedure_codes,
                requirements=templates,
                provenance="; ".join(
                    sorted(
                        {
                            *(row.provenance for row in rows),
                            *(
                                "exact_bridge:" + mapping_id
                                for mapping_id in bridge_provenance.get(
                                    (
                                        rows[0].match_code_system,
                                        rows[0].match_code,
                                    ),
                                    set(),
                                )
                            ),
                        }
                    )
                ),
                version="2.0.0",
            )
        )
    return tuple(rules)


def _action_priority(action_type: str) -> int:
    order = {
        "move_anonymous_capacity_block": 10,
        "resequence_provisional_demand": 20,
        "open_flex_capacity": 30,
        "activate_surge_roster": 40,
        "redeploy_staff": 50,
        "move_portable_equipment": 60,
        "convert_preauthorised_bay": 70,
    }
    return order[action_type]
