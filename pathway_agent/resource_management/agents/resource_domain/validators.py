"""MCP provenance validators for resource-domain Agents."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pathway_agent.resource_management.agents._shared.runtime import (
    canonical_hash,
    required_id,
    to_jsonable,
)


def candidate_resource_ids(response: Mapping[str, Any]) -> tuple[str, ...]:
    candidates = response.get("candidates")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("candidate MCP response must contain candidates array")
    result: list[str] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            raise ValueError(f"candidates[{index}] must be an object")
        resource = candidate.get("resource")
        source = resource if isinstance(resource, Mapping) else candidate
        result.append(required_id(source, "resource_id"))
    if len(set(result)) != len(result):
        raise ValueError("candidate MCP response contains duplicate resources")
    return tuple(result)


def mcp_evidence(tool_name: str, response: Mapping[str, Any]) -> dict[str, Any]:
    response_hash = canonical_hash(response)
    return {
        "evidence_id": f"mcp:{tool_name}:{response_hash[:20]}",
        "tool_name": tool_name,
        "response_hash": response_hash,
        "response": to_jsonable(response),
    }


def validate_mcp_identity(
    response: Mapping[str, Any],
    *,
    scenario_id: str,
    expected_snapshot_id: str,
) -> None:
    metadata = response.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("MCP response lacks snapshot metadata")
    actual_scenario = metadata.get("scenario_id")
    actual_snapshot = metadata.get("snapshot_id")
    if actual_scenario != scenario_id:
        raise ValueError("MCP response crossed scenario identity")
    if actual_snapshot != expected_snapshot_id:
        raise ValueError("MCP response crossed snapshot identity")
