"""Parse and validate requests for resource-domain Agents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pathway_agent.resource_management.agents._shared.runtime import (
    mapping,
    required_id,
)


@dataclass(frozen=True, slots=True)
class DomainRequest:
    activity: dict[str, Any]
    requirement: dict[str, Any]
    activity_id: str
    requirement_id: str
    resource_kind: str
    resource_domain: str
    resource_type: str | None
    discovery_arguments: dict[str, Any]


def parse_domain_request(
    *,
    activity: Mapping[str, Any],
    requirement: Mapping[str, Any],
    accepted_resource_kinds: frozenset[str],
    default_resource_domain: str,
    resource_domain_by_kind: Mapping[str, str],
    agent_id: str,
    scenario_id: str,
    expected_snapshot_id: str,
    start_slot: int,
    end_slot: int,
) -> DomainRequest:
    activity_data = mapping(activity, "activity")
    requirement_data = mapping(requirement, "requirement")
    activity_id = required_id(activity_data, "activity_id", "source_activity_id")
    requirement_id = required_id(requirement_data, "requirement_id")
    kind_value = requirement_data.get("resource_kind")
    resource_kind = (
        kind_value.value if isinstance(kind_value, Enum) else str(kind_value)
    )
    if resource_kind not in accepted_resource_kinds:
        raise ValueError(f"{agent_id} cannot manage resource kind {resource_kind}")
    if isinstance(start_slot, bool) or not isinstance(start_slot, int):
        raise ValueError("start_slot must be a strict integer")
    if isinstance(end_slot, bool) or not isinstance(end_slot, int):
        raise ValueError("end_slot must be a strict integer")
    if start_slot < 0 or end_slot <= start_slot or end_slot > 672:
        raise ValueError("domain query interval must be within [0, 672]")
    if not scenario_id.strip() or not expected_snapshot_id.strip():
        raise ValueError("scenario and expected snapshot IDs are required")

    required_capabilities = requirement_data.get("required_capabilities", ())
    if not isinstance(required_capabilities, (list, tuple, set, frozenset)):
        raise ValueError("required_capabilities must be an array")
    resource_domain = resource_domain_by_kind.get(
        resource_kind, default_resource_domain
    )
    raw_resource_type = requirement_data.get("resource_type")
    resource_type = (
        str(raw_resource_type).strip().lower()
        if raw_resource_type is not None
        else None
    )
    return DomainRequest(
        activity=activity_data,
        requirement=requirement_data,
        activity_id=activity_id,
        requirement_id=requirement_id,
        resource_kind=resource_kind,
        resource_domain=resource_domain,
        resource_type=resource_type,
        discovery_arguments={
            "required_capabilities": sorted(
                {
                    str(value).strip().lower()
                    for value in required_capabilities
                    if str(value).strip()
                }
            ),
            "resource_domain": resource_domain,
            "resource_type": resource_type,
            "scenario_id": scenario_id,
        },
    )
