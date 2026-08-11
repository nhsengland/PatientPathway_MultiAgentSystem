"""Read-only runtime access to the clinical group, service, and agent registries."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pathway_agent.clinical_plan.agents._shared.models import ClinicalAgentProfile
from pathway_agent.clinical_plan.domain.treatment.schemas import TreatmentActivityType
from pathway_agent.shared.paths import DATA_ROOT
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import RoutingError

REGISTRY_DIR = DATA_ROOT / "registries"
SERVICE_GROUPS_PATH = REGISTRY_DIR / "service_groups.json"
SERVICES_PATH = REGISTRY_DIR / "services.json"
CLINICAL_AGENTS_PATH = REGISTRY_DIR / "clinical_agents.json"


@dataclass(frozen=True, slots=True)
class ServiceGroupDefinition:
    """One broad service group used for the first routing stage."""

    group_id: str
    group_name: str
    group_description: str

    @classmethod
    def from_dict(cls, data: JsonDict, *, location: str) -> ServiceGroupDefinition:
        _require_exact_fields(
            data,
            {"group_id", "group_name", "group_description"},
            location=location,
        )
        group_id = _required_text(data, "group_id", location=location)
        if re.fullmatch(r"G\d{2}", group_id) is None:
            raise ValueError(f"{location}.group_id must match G followed by two digits")
        return cls(
            group_id=group_id,
            group_name=_required_text(data, "group_name", location=location),
            group_description=_required_text(
                data, "group_description", location=location
            ),
        )

    def to_dict(self) -> JsonDict:
        return {
            "group_id": self.group_id,
            "group_name": self.group_name,
            "group_description": self.group_description,
        }


@dataclass(frozen=True, slots=True)
class ServiceDefinition:
    """One selectable service from the canonical PSC registry."""

    code: str
    title: str
    group_id: str
    paediatric: bool
    service_comments: str

    @classmethod
    def from_dict(cls, data: JsonDict, *, location: str) -> ServiceDefinition:
        _require_exact_fields(
            data,
            {"code", "title", "group_id", "paediatric", "service_comments"},
            location=location,
        )
        paediatric = data.get("paediatric")
        if type(paediatric) is not bool:
            raise ValueError(f"{location}.paediatric must be a JSON boolean")
        code = _required_text(data, "code", location=location)
        if re.fullmatch(r"\d{3}", code) is None:
            raise ValueError(f"{location}.code must contain exactly three digits")
        return cls(
            code=code,
            title=_required_text(data, "title", location=location),
            group_id=_required_text(data, "group_id", location=location),
            paediatric=paediatric,
            service_comments=_required_text(
                data, "service_comments", location=location
            ),
        )

    def to_dict(self) -> JsonDict:
        return {
            "code": self.code,
            "title": self.title,
            "group_id": self.group_id,
            "paediatric": self.paediatric,
            "service_comments": self.service_comments,
        }


@dataclass(frozen=True, slots=True)
class RegistryAgentDefinition:
    """The single clinical-agent definition mapped to one service code."""

    code: str
    agent_name: str
    agent_expertise_scope: str
    allowed_activity_types: list[str]
    constraints: list[str]

    @classmethod
    def from_dict(cls, data: JsonDict, *, location: str) -> RegistryAgentDefinition:
        _require_exact_fields(
            data,
            {
                "code",
                "agent_name",
                "agent_expertise_scope",
                "allowed_activity_types",
                "constraints",
            },
            location=location,
        )
        code = _required_text(data, "code", location=location)
        if re.fullmatch(r"\d{3}", code) is None:
            raise ValueError(f"{location}.code must contain exactly three digits")
        allowed_activity_types = _required_string_list(
            data,
            "allowed_activity_types",
            location=location,
        )
        unknown_activity_types = sorted(
            set(allowed_activity_types) - {item.value for item in TreatmentActivityType}
        )
        if unknown_activity_types:
            raise ValueError(
                f"{location}.allowed_activity_types contains unknown values: "
                f"{unknown_activity_types}"
            )
        return cls(
            code=code,
            agent_name=_required_text(data, "agent_name", location=location),
            agent_expertise_scope=_required_text(
                data, "agent_expertise_scope", location=location
            ),
            allowed_activity_types=allowed_activity_types,
            constraints=_required_string_list(
                data,
                "constraints",
                location=location,
            ),
        )

    def agent_profile(self) -> ClinicalAgentProfile:
        """Return the static semantic profile supplied to ClinicalAgent."""

        profile = ClinicalAgentProfile(
            agent_name=self.agent_name,
            expertise_scope=self.agent_expertise_scope,
            allowed_activity_types=list(self.allowed_activity_types),
            constraints=list(self.constraints),
        )
        profile.validate()
        return profile

    def to_dict(self) -> JsonDict:
        return {
            "code": self.code,
            "agent_name": self.agent_name,
            "agent_expertise_scope": self.agent_expertise_scope,
            "allowed_activity_types": list(self.allowed_activity_types),
            "constraints": list(self.constraints),
        }


class ClinicalRegistry:
    """Canonical code-keyed registry with exact, deterministic joins."""

    def __init__(
        self,
        groups: list[ServiceGroupDefinition],
        services: list[ServiceDefinition],
        agents: list[RegistryAgentDefinition],
    ) -> None:
        if not groups:
            raise ValueError("Clinical registry requires at least one service group")
        if not services:
            raise ValueError("Clinical registry requires at least one service")
        if not agents:
            raise ValueError("Clinical registry requires at least one clinical agent")

        _require_unique(
            (group.group_id for group in groups), field_name="service group_id"
        )
        _require_unique(
            (service.code for service in services), field_name="service code"
        )
        _require_unique(
            (service.title for service in services), field_name="service title"
        )
        _require_unique((agent.code for agent in agents), field_name="agent code")
        _require_unique((agent.agent_name for agent in agents), field_name="agent name")

        self._groups = tuple(groups)
        self._services = tuple(services)
        self._agents = tuple(agents)
        self._groups_by_id = {group.group_id: group for group in groups}
        self._services_by_code = {service.code: service for service in services}
        self._agents_by_code = {agent.code: agent for agent in agents}

        unknown_group_ids = sorted(
            {
                service.group_id
                for service in services
                if service.group_id not in self._groups_by_id
            }
        )
        if unknown_group_ids:
            raise ValueError(
                "Services reference unknown group IDs: " + ", ".join(unknown_group_ids)
            )
        empty_group_ids = [
            group.group_id
            for group in groups
            if not any(service.group_id == group.group_id for service in services)
        ]
        if empty_group_ids:
            raise ValueError(
                "Service groups without services: " + ", ".join(empty_group_ids)
            )

        service_codes = set(self._services_by_code)
        agent_codes = set(self._agents_by_code)
        if service_codes != agent_codes:
            missing_agents = sorted(service_codes - agent_codes)
            orphan_agents = sorted(agent_codes - service_codes)
            details: list[str] = []
            if missing_agents:
                details.append(f"services without agents: {missing_agents}")
            if orphan_agents:
                details.append(f"agents without services: {orphan_agents}")
            raise ValueError(
                "Service/agent code mapping is not one-to-one: " + "; ".join(details)
            )

    @classmethod
    def load(cls) -> ClinicalRegistry:
        group_rows = _load_json_array(SERVICE_GROUPS_PATH)
        service_rows = _load_json_array(SERVICES_PATH)
        agent_rows = _load_json_array(CLINICAL_AGENTS_PATH)
        return cls(
            groups=[
                ServiceGroupDefinition.from_dict(
                    row, location=f"service_groups[{index}]"
                )
                for index, row in enumerate(group_rows)
            ],
            services=[
                ServiceDefinition.from_dict(row, location=f"services[{index}]")
                for index, row in enumerate(service_rows)
            ],
            agents=[
                RegistryAgentDefinition.from_dict(
                    row, location=f"clinical_agents[{index}]"
                )
                for index, row in enumerate(agent_rows)
            ],
        )

    def groups(self) -> list[ServiceGroupDefinition]:
        return list(self._groups)

    def services(self) -> list[ServiceDefinition]:
        return list(self._services)

    def agents(self) -> list[RegistryAgentDefinition]:
        return list(self._agents)

    def group_catalog(
        self, eligible_codes: Iterable[str] | None = None
    ) -> list[JsonDict]:
        """Return group descriptions and eligible service titles, without comments."""

        allowed = self._allowed_codes(eligible_codes)
        result: list[JsonDict] = []
        for group in self._groups:
            service_titles = [
                service.title
                for service in self._services
                if service.group_id == group.group_id and service.code in allowed
            ]
            if not service_titles:
                continue
            result.append({**group.to_dict(), "service_titles": service_titles})
        return result

    def services_for_groups(
        self,
        group_ids: Iterable[str],
        *,
        eligible_codes: Iterable[str] | None = None,
    ) -> list[ServiceDefinition]:
        """Return eligible services belonging to the exact requested groups."""

        requested = _dedupe(group_ids)
        if not requested:
            raise RoutingError("At least one service group is required")
        unknown = sorted(set(requested) - set(self._groups_by_id))
        if unknown:
            raise RoutingError(f"Unknown service group IDs: {unknown}")
        allowed = self._allowed_codes(eligible_codes)
        requested_set = set(requested)
        return [
            service
            for service in self._services
            if service.group_id in requested_set and service.code in allowed
        ]

    def service_catalog(
        self, eligible_codes: Iterable[str] | None = None
    ) -> list[JsonDict]:
        """Compatibility catalog using only fields from the new service registry."""

        allowed = self._allowed_codes(eligible_codes)
        return [
            service.to_dict() for service in self._services if service.code in allowed
        ]

    def require_service(self, code: str) -> ServiceDefinition:
        definition = self._services_by_code.get(str(code).strip())
        if definition is None:
            raise RoutingError(f"Unknown clinical service code: {code}")
        return definition

    def require_agent_for_code(self, code: str) -> RegistryAgentDefinition:
        definition = self._agents_by_code.get(str(code).strip())
        if definition is None:
            raise RoutingError(f"Unknown clinical agent service code: {code}")
        return definition

    def _allowed_codes(self, eligible_codes: Iterable[str] | None) -> set[str]:
        if eligible_codes is None:
            return set(self._services_by_code)
        allowed = {str(code).strip() for code in eligible_codes if str(code).strip()}
        unknown = sorted(allowed - set(self._services_by_code))
        if unknown:
            raise RoutingError(f"Unknown eligible service codes: {unknown}")
        return allowed


def load_default_clinical_registry() -> ClinicalRegistry:
    return ClinicalRegistry.load()


def _load_json_array(path: Path) -> list[JsonDict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Registry must contain a top-level JSON array: {path}")
    if any(not isinstance(item, dict) for item in value):
        raise ValueError(f"Registry array must contain only JSON objects: {path}")
    return [dict(item) for item in value]


def _require_exact_fields(data: JsonDict, expected: set[str], *, location: str) -> None:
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
    raise ValueError(f"{location} has invalid fields: {'; '.join(details)}")


def _required_text(data: JsonDict, field_name: str, *, location: str) -> str:
    value: Any = data.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}.{field_name} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{location}.{field_name} must not contain outer whitespace")
    return value


def _required_string_list(
    data: JsonDict,
    field_name: str,
    *,
    location: str,
) -> list[str]:
    values = _string_list(data, field_name, location=location)
    if not values:
        raise ValueError(f"{location}.{field_name} must be a non-empty string array")
    return values


def _string_list(
    data: JsonDict,
    field_name: str,
    *,
    location: str,
) -> list[str]:
    value = data.get(field_name)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() or item != item.strip()
        for item in value
    ):
        raise ValueError(f"{location}.{field_name} must be a string array")
    result = [str(item) for item in value]
    if len(result) != len(set(result)):
        raise ValueError(f"{location}.{field_name} contains duplicate values")
    return result


def _require_unique(values: Iterable[str], *, field_name: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    if duplicates:
        raise ValueError(f"Duplicate {field_name} values: {sorted(duplicates)}")


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in result:
            result.append(text)
    return result


__all__ = [
    "CLINICAL_AGENTS_PATH",
    "REGISTRY_DIR",
    "SERVICES_PATH",
    "SERVICE_GROUPS_PATH",
    "ClinicalRegistry",
    "RegistryAgentDefinition",
    "ServiceDefinition",
    "ServiceGroupDefinition",
    "load_default_clinical_registry",
]
