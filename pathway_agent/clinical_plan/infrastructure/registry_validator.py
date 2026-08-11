"""Validate the exact runtime fields and joins used by the clinical registry."""

from __future__ import annotations

import re

from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
    load_default_clinical_registry,
)


def validate_registry() -> list[str]:
    """Return all additional format errors after strict registry loading."""

    try:
        registry = load_default_clinical_registry()
    except (OSError, ValueError) as error:
        return [str(error)]
    return _format_errors(registry)


def _format_errors(registry: ClinicalRegistry) -> list[str]:
    errors: list[str] = []
    groups = registry.groups()
    services = registry.services()
    agents = registry.agents()

    for group in groups:
        if re.fullmatch(r"G\d{2}", group.group_id) is None:
            errors.append(f"Invalid service group ID: {group.group_id}")
        if not any(service.group_id == group.group_id for service in services):
            errors.append(f"Service group has no services: {group.group_id}")

    for service in services:
        if re.fullmatch(r"\d{3}", service.code) is None:
            errors.append(f"Invalid service code: {service.code}")

    service_codes = {service.code for service in services}
    agent_codes = {agent.code for agent in agents}
    if service_codes != agent_codes:
        missing_agents = sorted(service_codes - agent_codes)
        orphan_agents = sorted(agent_codes - service_codes)
        if missing_agents:
            errors.append(f"Services without mapped agents: {missing_agents}")
        if orphan_agents:
            errors.append(f"Agents without mapped services: {orphan_agents}")
    return errors


def main() -> int:
    errors = validate_registry()
    if errors:
        for error in errors:
            print(f"- {error}")
        return 1

    registry = load_default_clinical_registry()
    services = registry.services()
    print("Registry validation passed.")
    print(f"Service groups: {len(registry.groups())}")
    print(f"Services: {len(services)}")
    print(f"Clinical agents: {len(registry.agents())}")
    print(f"Paediatric services: {sum(item.paediatric for item in services)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
