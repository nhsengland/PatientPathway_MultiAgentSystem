"""Read-only clinical service, agent, and MDT bundle registries."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from pathway_agent.clinical_plan.agents._shared.models import ClinicalAgentDefinition
from pathway_agent.shared.paths import DATA_ROOT
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import RoutingError

REGISTRY_DIR = DATA_ROOT / "registries"
CLINICAL_AGENTS_PATH = REGISTRY_DIR / "clinical_agents.json"
SERVICE_MAPPINGS_PATH = REGISTRY_DIR / "service_code_mappings.json"
MDT_BUNDLES_PATH = REGISTRY_DIR / "mdt_bundles.json"
SERVICE_CAPABILITY_METADATA_PATH = REGISTRY_DIR / "service_capability_metadata.json"


class ClinicalRegistry:
    """Canonical runtime registry with no fuzzy or legacy-field repair."""

    def __init__(
        self,
        agents: list[ClinicalAgentDefinition],
        service_mappings: list[JsonDict],
        bundles: list[JsonDict],
        service_metadata: JsonDict | None = None,
    ) -> None:
        self._agents = {agent.agent_id: agent for agent in agents}
        self.service_mappings = [
            dict(mapping)
            for mapping in service_mappings
            if bool(mapping["active_routing"])
        ]
        self._mappings_by_key = {
            (str(mapping["code_system"]), str(mapping["service_code"])): mapping
            for mapping in self.service_mappings
        }
        self._bundles = {
            str(bundle["bundle_id"]): dict(bundle)
            for bundle in bundles
            if bool(bundle["active"])
        }
        self._service_metadata = {
            str(key): dict(value)
            for key, value in (service_metadata or {}).items()
            if isinstance(value, dict)
        }

    @classmethod
    def load(cls) -> ClinicalRegistry:
        agent_payload = _load_json(CLINICAL_AGENTS_PATH)
        mapping_payload = _load_json(SERVICE_MAPPINGS_PATH)
        bundle_payload = _load_json(MDT_BUNDLES_PATH)
        metadata_payload = _load_json(SERVICE_CAPABILITY_METADATA_PATH)
        return cls(
            agents=[
                ClinicalAgentDefinition.from_dict(item)
                for item in agent_payload["agents"]
                if bool(item["active"])
            ],
            service_mappings=[dict(item) for item in mapping_payload["mappings"]],
            bundles=[dict(item) for item in bundle_payload["bundles"]],
            service_metadata=dict(metadata_payload["services"]),
        )

    def service_catalog(self) -> list[JsonDict]:
        """Return the complete compact legal catalog supplied to the service agent."""

        return [self._catalog_item(mapping) for mapping in self.service_mappings]

    def prioritised_service_catalog(
        self,
        *,
        capability_types: list[str],
        owner_types: list[str],
        archetypes: list[str],
        limit: int = 40,
    ) -> list[JsonDict]:
        """Return a high-recall shortlist while the full catalog remains available."""

        search_terms = _tokens([*capability_types, *owner_types, *archetypes])
        catalog = self.service_catalog()

        def score(item: JsonDict) -> tuple[int, int, str]:
            searchable = _tokens(
                [
                    str(item["service_name"]),
                    *[str(value) for value in item["capability_tags"]],
                    *[str(value) for value in item["typical_owner_roles"]],
                    *[str(value) for value in item["supported_archetypes"]],
                ]
            )
            overlap = len(search_terms.intersection(searchable))
            curated = 1 if item["metadata_status"] == "clinically_curated" else 0
            return (-overlap, -curated, str(item["candidate_id"]))

        return sorted(catalog, key=score)[:limit]

    def require_service_mapping(self, code_system: str, service_code: str) -> JsonDict:
        key = (str(code_system).upper(), str(service_code))
        mapping = self._mappings_by_key.get(key)
        if mapping is None:
            raise RoutingError(
                f"ServiceIdentificationAgent returned an unknown service: {key[0]} {key[1]}"
            )
        return mapping

    def mapped_agent_ids(self, mapping: JsonDict) -> list[str]:
        values = [
            *[str(item) for item in mapping["lead_agent_ids"]],
            *[str(item) for item in mapping["consulting_agent_ids"]],
        ]
        for bundle_id in mapping["bundle_rule_ids"]:
            bundle = self._bundles.get(str(bundle_id))
            if bundle is not None:
                values.extend(str(item) for item in bundle["member_agent_ids"])
        return _dedupe(
            agent_id
            for agent_id in values
            if agent_id in self._agents and self._agents[agent_id].active
        )

    def require_agent(self, agent_id: str) -> ClinicalAgentDefinition:
        definition = self._agents.get(str(agent_id))
        if definition is None:
            raise RoutingError(f"Unknown or inactive clinical agent: {agent_id}")
        return definition

    def agent_context(self, agent_ids: list[str]) -> list[JsonDict]:
        return [
            self.require_agent(agent_id).to_dict() for agent_id in _dedupe(agent_ids)
        ]

    def active_agent_definitions(self) -> list[ClinicalAgentDefinition]:
        return list(self._agents.values())

    def _catalog_item(self, mapping: JsonDict) -> JsonDict:
        candidate_id = f"{mapping['code_system']}:{mapping['service_code']}"
        metadata = self._service_metadata.get(candidate_id, {})
        mapped_agent_ids = self.mapped_agent_ids(mapping)
        lead_agents = [
            self._agents[str(agent_id)]
            for agent_id in mapping["lead_agent_ids"]
            if str(agent_id) in self._agents
        ]
        return {
            "candidate_id": candidate_id,
            "code_system": str(mapping["code_system"]),
            "service_code": str(mapping["service_code"]),
            "service_name": str(mapping["service_name"]),
            "canonical_capability_key": _canonical_capability_key(mapping),
            "lead_agent_ids": [str(item) for item in mapping["lead_agent_ids"]],
            "consulting_agent_ids": [
                str(item) for item in mapping["consulting_agent_ids"]
            ],
            "bundle_rule_ids": [str(item) for item in mapping["bundle_rule_ids"]],
            "mapped_agent_ids": mapped_agent_ids,
            "professional_aliases": _dedupe(
                value
                for agent in lead_agents
                for value in (agent.display_name, agent.specialty)
            ),
            "capability_tags": list(metadata.get("capability_tags", [])),
            "supported_care_phases": list(metadata.get("supported_care_phases", [])),
            "supported_archetypes": list(metadata.get("supported_archetypes", [])),
            "service_scope": str(metadata.get("service_scope", "registry_service")),
            "typical_owner_roles": list(metadata.get("typical_owner_roles", [])),
            "metadata_status": ("clinically_curated" if metadata else "registry_only"),
        }


def _canonical_capability_key(mapping: JsonDict) -> str:
    """Identify exact MSC/TFC equivalents without fuzzy service matching."""

    code_system = str(mapping["code_system"])
    service_code = str(mapping["service_code"])
    parent_codes = {str(item) for item in mapping["parent_msc_codes"]}
    if code_system == "TFC" and service_code in parent_codes:
        return f"MSC:{service_code}"
    return f"{code_system}:{service_code}"


def load_default_clinical_registry() -> ClinicalRegistry:
    return ClinicalRegistry.load()


def _load_json(path: Path) -> JsonDict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Registry must contain a JSON object: {path}")
    return value


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in result:
            result.append(text)
    return result


def _tokens(values: Iterable[str]) -> set[str]:
    result: set[str] = set()
    for value in values:
        text = "".join(
            character.lower() if character.isalnum() else " "
            for character in str(value)
        )
        result.update(part for part in text.split() if len(part) > 2)
    return result
