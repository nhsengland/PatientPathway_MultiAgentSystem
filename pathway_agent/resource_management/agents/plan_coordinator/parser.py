"""Parse ResourcePlanCoordinatorAgent inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    ResourceDomainContribution,
)


@dataclass(frozen=True, slots=True)
class CoordinatorInputs:
    contributions: tuple[ResourceDomainContribution, ...]
    contribution_by_id: dict[str, ResourceDomainContribution]
    requirement_ids: set[str]


def parse_coordinator_inputs(
    contributions: Sequence[ResourceDomainContribution | Mapping[str, Any]],
) -> CoordinatorInputs:
    typed = tuple(
        item
        if isinstance(item, ResourceDomainContribution)
        else ResourceDomainContribution.model_validate(item)
        for item in contributions
    )
    if not typed:
        raise ValueError("coordinator requires at least one contribution")
    contribution_by_id = {item.contribution_id: item for item in typed}
    if len(contribution_by_id) != len(typed):
        raise ValueError("contribution IDs must be unique")
    requirement_ids = {item.requirement_id for item in typed}
    if len(requirement_ids) != len(typed):
        raise ValueError(
            "coordinator currently requires one domain contribution per resource "
            "requirement"
        )
    return CoordinatorInputs(typed, contribution_by_id, requirement_ids)
