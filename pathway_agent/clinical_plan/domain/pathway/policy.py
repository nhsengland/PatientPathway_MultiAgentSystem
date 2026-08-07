"""Deterministic clinical route-to-service capability policy.

The architect describes professional capabilities rather than catalogue codes.
This module converts distinct-service care needs into auditable requirements that
the service selector and coverage auditor can both enforce.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.shared.serialization import JsonDict


def route_service_requirements(
    frame: ClinicalPathwayFrame,
) -> list[JsonDict]:
    needs_by_id = frame.care_need_by_id()
    requirements: list[JsonDict] = []
    for route in frame.pathway_routes:
        grouped_need_ids: dict[str, list[str]] = defaultdict(list)
        grouped_activity_types: dict[str, list[str]] = defaultdict(list)
        display_name: dict[str, str] = {}
        for need_id in route.care_need_ids:
            need = needs_by_id[need_id]
            if not need.requires_distinct_service:
                continue
            capability = need.accountable_owner_type.strip()
            key = capability.casefold()
            display_name[key] = capability
            grouped_need_ids[key].append(need_id)
            for activity_type in need.expected_activity_types:
                if activity_type not in grouped_activity_types[key]:
                    grouped_activity_types[key].append(activity_type)
        for key, need_ids in grouped_need_ids.items():
            requirements.append(
                {
                    "route_id": route.route_id,
                    "route_status": route.route_status.value,
                    "activation_condition": route.activation_condition,
                    "service_capability": display_name[key],
                    "care_need_ids": list(dict.fromkeys(need_ids)),
                    "expected_activity_types": grouped_activity_types[key],
                }
            )
    return requirements


def service_matches_capability(
    service_catalog_item: dict[str, Any],
    capability: str,
) -> bool:
    """Match an architect capability to catalogue metadata without using codes."""

    parts = [
        str(service_catalog_item.get("service_name") or ""),
        *(str(item) for item in service_catalog_item.get("capability_tags", [])),
        *(str(item) for item in service_catalog_item.get("typical_owner_roles", [])),
        *(str(item) for item in service_catalog_item.get("professional_aliases", [])),
    ]
    expected_tokens = set(_normalised_tokens(capability))
    if not expected_tokens:
        return False
    return any(
        expected_tokens.issubset(set(_normalised_tokens(candidate_text)))
        for candidate_text in parts
    )


def eligible_service_candidates(
    catalog: Iterable[JsonDict],
    capability: str,
) -> tuple[list[JsonDict], str]:
    """Return conservative candidates and disclose the matching tier used.

    An exact service-name match is authoritative together with registry entries
    that share its canonical capability key. Alias matching is used only when
    the registry has no exact service name for the Architect capability.
    """

    candidates = list(catalog)
    expected = " ".join(capability.strip().casefold().split())
    exact = [
        item
        for item in candidates
        if " ".join(str(item.get("service_name") or "").strip().casefold().split())
        == expected
    ]
    if exact:
        canonical_keys = {
            str(item.get("canonical_capability_key") or item["candidate_id"])
            for item in exact
        }
        return (
            [
                item
                for item in candidates
                if str(item.get("canonical_capability_key") or item["candidate_id"])
                in canonical_keys
            ],
            "exact_name_or_canonical_equivalent",
        )
    normalised_expected = _normalised_tokens(capability)
    normalised_exact = [
        item
        for item in candidates
        if any(
            _normalised_tokens(candidate_text) == normalised_expected
            for candidate_text in [
                str(item.get("service_name") or ""),
                *(str(value) for value in item.get("professional_aliases", [])),
            ]
        )
    ]
    if normalised_exact:
        return normalised_exact, "normalised_name_or_professional_alias"
    aliases = [
        item for item in candidates if service_matches_capability(item, capability)
    ]
    return aliases, "capability_alias_fallback" if aliases else "no_match"


def _tokens(value: str) -> list[str]:
    return [
        token
        for token in "".join(
            character if character.isalnum() else " " for character in value.casefold()
        ).split()
        if token
    ]


def _normalised_tokens(value: str) -> tuple[str, ...]:
    """Normalise harmless wording variants without conflating specialties."""

    ignored = {
        "care",
        "department",
        "service",
        "specialist",
        "team",
        "ward",
    }
    canonical = {
        "anesthesia": "anaesthetics",
        "anesthetics": "anaesthetics",
        "anaesthesia": "anaesthetics",
        "geriatrician": "geriatric",
        "geriatrics": "geriatric",
        "nurse": "nursing",
        "nurses": "nursing",
        "orthopedic": "orthopaedic",
        "orthopedics": "orthopaedic",
        "orthopaedics": "orthopaedic",
        "surgeon": "surgical",
        "surgeons": "surgical",
        "surgery": "surgical",
    }
    return tuple(
        canonical.get(token, token) for token in _tokens(value) if token not in ignored
    )
