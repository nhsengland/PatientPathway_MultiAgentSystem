"""Parse and validate SiteManagerAgent inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pathway_agent.resource_management.agents._shared.runtime import (
    mapping,
    required_id,
    sequence_of_mappings,
)


@dataclass(frozen=True, slots=True)
class SiteManagerInputs:
    solver_conflict: dict[str, Any]
    actions: list[dict[str, Any]]
    action_ids: set[str]
    evidence_ids: set[str]


def parse_site_manager_inputs(
    *,
    solver_conflict: Mapping[str, Any],
    authorized_actions: Sequence[Mapping[str, Any]],
    evidence_ids: Sequence[str],
    replan_round: int,
) -> SiteManagerInputs:
    if (
        isinstance(replan_round, bool)
        or not isinstance(replan_round, int)
        or replan_round < 1
        or replan_round > 3
    ):
        raise ValueError("replan_round must be a strict integer in [1, 3]")
    actions = sequence_of_mappings(authorized_actions, "authorized_actions")
    action_ids = {
        required_id(action, "action_id", "authorized_action_id") for action in actions
    }
    if len(action_ids) != len(actions):
        raise ValueError("authorized action IDs must be unique")
    return SiteManagerInputs(
        solver_conflict=mapping(solver_conflict, "solver_conflict"),
        actions=actions,
        action_ids=action_ids,
        evidence_ids={str(value) for value in evidence_ids},
    )
