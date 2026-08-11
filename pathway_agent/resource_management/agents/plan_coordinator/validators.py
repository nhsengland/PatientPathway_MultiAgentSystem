"""Deterministic validators for ResourcePlanCoordinatorAgent."""

from __future__ import annotations

from collections.abc import Mapping

from pathway_agent.resource_management.agents._shared.contracts import (
    CoordinatedResourcePlan,
    ResourceDomainContribution,
)


def validate_coordinated_plan(
    output: CoordinatedResourcePlan,
    *,
    contribution_by_id: Mapping[str, ResourceDomainContribution],
    requirement_ids: set[str],
) -> None:
    if {choice.requirement_id for choice in output.choices} != requirement_ids:
        raise ValueError("coordinator must return exactly one choice per requirement")
    if len(output.choices) != len(requirement_ids):
        raise ValueError("coordinator returned duplicate choices")
    for choice in output.choices:
        contribution = contribution_by_id.get(choice.contribution_id)
        if contribution is None:
            raise ValueError("coordinator invented a contribution ID")
        if contribution.requirement_id != choice.requirement_id:
            raise ValueError(
                "coordinator paired a contribution with another requirement"
            )
        option_ids = {option.option_id for option in contribution.options}
        if (
            choice.selected_option_id is not None
            and choice.selected_option_id not in option_ids
        ):
            raise ValueError("coordinator invented a selected option")
        if not set(choice.alternate_option_ids).issubset(option_ids):
            raise ValueError("coordinator invented an alternate option")
        if (
            choice.selected_option_id is not None
            and choice.selected_option_id in choice.alternate_option_ids
        ):
            raise ValueError("selected option cannot also be an alternate")
        if choice.selected_option_id is None and choice.alternate_option_ids:
            raise ValueError("a rejected requirement cannot retain alternate options")
        if not option_ids and choice.selected_option_id is not None:
            raise ValueError(
                "coordinator selected an option from a failed contribution"
            )
