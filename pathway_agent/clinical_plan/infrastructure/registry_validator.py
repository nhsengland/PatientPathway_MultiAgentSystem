"""Validate exact runtime fields used by the clinical registry."""

from __future__ import annotations

import re
from collections import Counter

from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    load_default_clinical_registry,
)


def validate_registry() -> list[str]:
    errors: list[str] = []
    registry = load_default_clinical_registry()
    active_agents = {agent.agent_id for agent in registry.active_agent_definitions()}
    keys: list[tuple[str, str]] = []
    for mapping in registry.service_mappings:
        system = str(mapping["code_system"])
        code = str(mapping["service_code"])
        keys.append((system, code))
        if system not in {"MSC", "TFC"} or not re.fullmatch(r"\d{3}", code):
            errors.append(f"Invalid service code: {system} {code}")
        mapped_agents = registry.mapped_agent_ids(mapping)
        if not mapped_agents:
            errors.append(f"Service {system} {code} has no active mapped agent")
        unknown = set(mapped_agents) - active_agents
        if unknown:
            errors.append(
                f"Service {system} {code} references unknown agents: {sorted(unknown)}"
            )
    for key, count in Counter(keys).items():
        if count > 1:
            errors.append(f"Duplicate service code: {key[0]} {key[1]}")
    return errors


def main() -> int:
    errors = validate_registry()
    if errors:
        for error in errors:
            print(f"- {error}")
        return 1
    registry = load_default_clinical_registry()
    print("Registry validation passed.")
    print(f"Active clinical agents: {len(registry.active_agent_definitions())}")
    print(f"Active service mappings: {len(registry.service_mappings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
