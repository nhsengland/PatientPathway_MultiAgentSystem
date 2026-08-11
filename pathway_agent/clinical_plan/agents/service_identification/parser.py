"""Local validation and domain construction for service identification."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.domain.pathway.schemas import (
    PathwayRoute,
    TreatmentStrategy,
)
from pathway_agent.clinical_plan.domain.services.schemas import (
    AgentAssignment,
    RouteServiceAssignment,
    SelectedService,
    ServiceInvolvementStatus,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError

_PRIMARY_WORK_TYPE_TIERS: dict[TreatmentStrategy, tuple[set[str], ...]] = {
    TreatmentStrategy.OPERATIVE: ({"surgery"}, {"specialty_decision"}),
    TreatmentStrategy.INTERVENTIONAL_PROCEDURAL: (
        {"procedure"},
        {"specialty_decision"},
    ),
    TreatmentStrategy.MEDICAL_CONSERVATIVE: (
        {"medicines_treatment"},
        {"specialty_decision"},
        {"clinical_assessment"},
    ),
    TreatmentStrategy.REHABILITATIVE: (
        {"rehabilitation"},
        {"specialty_decision"},
    ),
    TreatmentStrategy.SUPPORTIVE_PALLIATIVE: (
        {"supportive_care"},
        {"specialty_decision"},
    ),
    TreatmentStrategy.OTHER: (),
}


def validate_group_selection(
    data: JsonDict,
    *,
    catalog: list[JsonDict],
    route: PathwayRoute,
) -> list[JsonDict]:
    """Validate phase-1 output without pretending to assess clinical meaning."""

    _require_exact_fields(
        data,
        {"route_id", "selected_groups"},
        location="group selection",
    )
    route_id = _required_text(data, "route_id")
    if route_id != route.route_id:
        raise LLMResponseError(
            f"Group selection route_id must be {route.route_id}, returned {route_id}"
        )
    rows = _object_array(data.get("selected_groups"), "selected_groups")
    catalog_by_id = {_required_text(item, "group_id"): item for item in catalog}
    selected: list[JsonDict] = []
    for index, row in enumerate(rows):
        _require_exact_fields(
            row,
            {"group_id", "selection_reason"},
            location=f"selected_groups[{index}]",
        )
        group_id = _required_text(row, "group_id")
        if group_id not in catalog_by_id:
            raise LLMResponseError(f"Unknown or ineligible service group: {group_id}")
        selected.append(
            {
                "group_id": group_id,
                "selection_reason": _required_text(row, "selection_reason"),
            }
        )
    group_ids = [str(item["group_id"]) for item in selected]
    if len(group_ids) != len(set(group_ids)):
        raise LLMResponseError(
            f"Route {route_id} contains duplicate selected service groups"
        )
    return selected


def build_route_service_assignments(
    data: JsonDict,
    *,
    catalog: list[JsonDict],
    route: PathwayRoute,
    registry: ClinicalRegistry,
    selected_group_ids: set[str],
) -> list[SelectedService]:
    """Validate phase-2 output and deterministically hydrate its mapped agents."""

    _require_exact_fields(
        data,
        {"route_id", "selected_services"},
        location="service selection",
    )
    route_id = _required_text(data, "route_id")
    if route_id != route.route_id:
        raise LLMResponseError(
            f"Service selection route_id must be {route.route_id}, returned {route_id}"
        )
    raw_services = _object_array(data.get("selected_services"), "selected_services")
    service_codes = [_required_text(item, "code") for item in raw_services]
    if len(service_codes) != len(set(service_codes)):
        duplicate_locations = {
            code: [index for index, value in enumerate(service_codes) if value == code]
            for code in service_codes
            if service_codes.count(code) > 1
        }
        raise LLMResponseError(
            f"Route {route_id} contains duplicate service codes at selected_services "
            f"indexes: {duplicate_locations}. Each service must be returned once with "
            "all route responsibilities consolidated."
        )

    catalog_by_code = {_required_text(item, "code"): item for item in catalog}
    route_needs = {
        need.need_id: need for step in route.steps for need in step.care_needs
    }
    parsed: list[SelectedService] = []

    for index, raw_service in enumerate(raw_services):
        _require_exact_fields(
            raw_service,
            {
                "code",
                "title",
                "team_role",
                "priority",
                "involvement_status",
                "activation_condition",
                "supports_need_ids",
                "responsibility",
                "selection_reason",
            },
            location=f"selected_services[{index}]",
        )
        code = _required_text(raw_service, "code")
        title = _required_text(raw_service, "title")
        catalog_item = catalog_by_code.get(code)
        if catalog_item is None:
            raise LLMResponseError(f"Unknown or ineligible service code: {code}")
        expected_title = _required_text(catalog_item, "title")
        if title != expected_title:
            raise LLMResponseError(
                f"Service code {code} must use title {expected_title!r}, returned {title!r}"
            )
        group_id = _required_text(catalog_item, "group_id")
        if group_id not in selected_group_ids:
            raise LLMResponseError(
                f"Service {code} belongs to unselected group {group_id}"
            )

        supports_need_ids = _optional_strings(
            raw_service.get("supports_need_ids"), "supports_need_ids"
        )
        unknown_needs = set(supports_need_ids) - set(route_needs)
        if unknown_needs:
            raise LLMResponseError(
                f"Service {code} references needs outside route {route_id}: "
                f"{sorted(unknown_needs)}"
            )
        team_role = _enum_text(raw_service, "team_role", {"lead", "core", "supporting"})
        involvement_status = ServiceInvolvementStatus(
            _enum_text(
                raw_service,
                "involvement_status",
                {item.value for item in ServiceInvolvementStatus},
            )
        )
        activation_condition = _string(raw_service, "activation_condition")
        if involvement_status == ServiceInvolvementStatus.REQUIRED:
            if activation_condition:
                raise LLMResponseError(
                    f"Required service {code} must use an empty activation_condition"
                )
        elif not activation_condition:
            raise LLMResponseError(
                f"Conditional service {code} requires activation_condition"
            )
        if (
            team_role == "lead"
            and involvement_status != ServiceInvolvementStatus.REQUIRED
        ):
            raise LLMResponseError(
                f"Lead service {code} on route {route_id} must be required"
            )
        responsibility = _required_text(raw_service, "responsibility")
        selection_reason = _required_text(raw_service, "selection_reason")
        registry_service = registry.require_service(code)
        agent = registry.require_agent_for_code(code)
        if agent.code != code:
            raise LLMResponseError(
                f"Registry agent mapping for service {code} returned {agent.code}"
            )
        assignment = AgentAssignment(
            agent_id=agent.code,
            assigned_need_ids=supports_need_ids,
            # Accountability is intentionally outside model-facing Service
            # Identification. Retain an empty compatibility field until the
            # downstream Clinical Agent contract is revised separately.
            accountable_need_ids=[],
            team_role=team_role,
            responsibility=responsibility,
            selection_reason=selection_reason,
        )
        route_assignment = RouteServiceAssignment(
            route_id=route_id,
            route_plausibility=route.plausibility,
            team_role=team_role,
            priority=_enum_text(
                raw_service, "priority", {"critical", "urgent", "routine"}
            ),
            involvement_status=involvement_status,
            activation_condition=activation_condition,
            supports_need_ids=supports_need_ids,
            responsibility=responsibility,
            selection_reason=selection_reason,
            care_steps=list(
                dict.fromkeys(
                    route_needs[need_id].step_id for need_id in supports_need_ids
                )
            ),
            agent_assignments=[assignment],
        )
        parsed.append(
            SelectedService(
                code=code,
                title=expected_title,
                group_id=group_id,
                paediatric=registry_service.paediatric,
                agent_code=agent.code,
                route_assignments=[route_assignment],
            )
        )

    lead_services = [
        service
        for service in parsed
        if service.route_assignments[0].team_role == "lead"
    ]
    if len(lead_services) != 1:
        raise LLMResponseError(f"Route {route_id} requires exactly one lead service")

    primary_work_type_tiers = _PRIMARY_WORK_TYPE_TIERS[route.primary_treatment_strategy]
    if primary_work_type_tiers:
        route_defining_need_ids = _first_matching_need_ids(
            route, primary_work_type_tiers
        )
        if not route_defining_need_ids:
            raise LLMResponseError(
                f"Route {route_id} has no care need representing primary strategy "
                f"{route.primary_treatment_strategy.value}"
            )
        lead_supported_need_ids = set(
            lead_services[0].route_assignments[0].supports_need_ids
        )
        if not lead_supported_need_ids.intersection(route_defining_need_ids):
            raise LLMResponseError(
                f"Route {route_id} lead service must support a route-defining primary "
                f"treatment need from {sorted(route_defining_need_ids)}"
            )

    for service in parsed:
        service.validate()
    return parsed


def _first_matching_need_ids(
    route: PathwayRoute,
    work_type_tiers: tuple[set[str], ...],
) -> set[str]:
    """Prefer direct treatment work, with broader decision work as fallback."""

    for work_types in work_type_tiers:
        matches = {
            need.need_id
            for step in route.steps
            for need in step.care_needs
            if need.work_type in work_types
        }
        if matches:
            return matches
    return set()


def combine_route_services(
    route_services: list[list[SelectedService]],
) -> list[SelectedService]:
    """Combine independently selected route teams by canonical service code."""

    grouped: dict[str, SelectedService] = {}
    order: list[str] = []
    for services in route_services:
        for service in services:
            if service.code not in grouped:
                grouped[service.code] = service
                order.append(service.code)
            else:
                grouped[service.code].route_assignments.extend(
                    service.route_assignments
                )
    return [grouped[code] for code in order]


def _object_array(value: Any, field_name: str) -> list[JsonDict]:
    if not isinstance(value, list) or not value:
        raise LLMResponseError(f"{field_name} must be a non-empty object array")
    if any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(f"{field_name} must contain JSON objects")
    return list(value)


def _require_exact_fields(
    data: JsonDict,
    expected: set[str],
    *,
    location: str,
) -> None:
    actual = set(data)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    details: list[str] = []
    if missing:
        details.append(f"missing {missing}")
    if unexpected:
        details.append(f"unexpected {unexpected}")
    raise LLMResponseError(f"{location} has invalid fields: {'; '.join(details)}")


def _required_text(data: JsonDict, field_name: str) -> str:
    value = data.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise LLMResponseError(f"Missing required text field: {field_name}")
    if value != value.strip():
        raise LLMResponseError(f"Field {field_name} must not contain outer whitespace")
    return value


def _string(data: JsonDict, field_name: str) -> str:
    value = data.get(field_name)
    if not isinstance(value, str):
        raise LLMResponseError(f"Field {field_name} must be a string")
    if value != value.strip():
        raise LLMResponseError(f"Field {field_name} must not contain outer whitespace")
    return value


def _enum_text(data: JsonDict, field_name: str, allowed: set[str]) -> str:
    value = _required_text(data, field_name)
    if value not in allowed:
        raise LLMResponseError(
            f"Invalid {field_name}: {value!r}; expected one of {sorted(allowed)}"
        )
    return value


def _optional_strings(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise LLMResponseError(f"{field_name} must be an array of non-empty strings")
    if any(item != item.strip() for item in value):
        raise LLMResponseError(f"{field_name} values must not contain outer whitespace")
    result = list(value)
    if len(result) != len(set(result)):
        raise LLMResponseError(f"{field_name} must not contain duplicates")
    return result


__all__ = [
    "build_route_service_assignments",
    "combine_route_services",
    "validate_group_selection",
]
