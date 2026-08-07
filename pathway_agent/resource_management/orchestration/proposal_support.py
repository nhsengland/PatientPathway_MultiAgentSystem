"""Convert prompt-agent contributions into solver-facing resource proposals."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    ResourceDomainContribution,
)
from pathway_agent.resource_management.domain.models import (
    DomainResourceContribution,
    ProposalOption,
    ResourceProposal,
)


def coordinated_option_ids(
    contribution: ResourceDomainContribution,
    choice: Any,
) -> tuple[str, ...]:
    """Return exactly the coordinator-authorised option ordering."""

    if choice.selected_option_id is None:
        return ()
    ordered = (choice.selected_option_id, *choice.alternate_option_ids)
    known_ids = {item.option_id for item in contribution.options}
    if not set(ordered).issubset(known_ids):
        raise ValueError("coordinator choice references an unknown option")
    return tuple(dict.fromkeys(ordered))


def proposal_from_contribution(
    contribution: ResourceDomainContribution,
    choice: Any,
    snapshot_id: str,
) -> ResourceProposal:
    by_id = {item.option_id: item for item in contribution.options}
    ordered_ids = coordinated_option_ids(contribution, choice)
    options = tuple(
        ProposalOption(
            requirement_id=contribution.requirement_id,
            resource_id=by_id[option_id].resource_id,
            earliest_available_slot=by_id[option_id].candidate_start_slot or 0,
            wait_p50_minutes=0,
            wait_p90_minutes=0,
            capacity_proof=(
                by_id[option_id].rationale
                + "; evidence="
                + ",".join(by_id[option_id].evidence_ids)
            ),
            valid_until_snapshot_id=snapshot_id,
        )
        for option_id in ordered_ids
    )
    return ResourceProposal(
        proposal_id="proposal:"
        + sha256(
            (
                contribution.contribution_id + "|" + str(choice.selected_option_id)
            ).encode("utf-8")
        ).hexdigest()[:20],
        activity_id=contribution.activity_id,
        agent_id=contribution.agent_id,
        options=options,
        hard_failures=(
            contribution.hard_failures
            if options
            else contribution.hard_failures
            or (
                "ResourcePlanCoordinatorAgent rejected all proposed options: "
                + choice.rationale,
            )
        ),
    )


def public_contribution(
    value: ResourceDomainContribution,
    choice: Any,
) -> DomainResourceContribution:
    by_id = {item.option_id: item for item in value.options}
    ordered_ids = coordinated_option_ids(value, choice)
    return DomainResourceContribution(
        contribution_id=value.contribution_id,
        agent_id=value.agent_id,
        activity_id=value.activity_id,
        requirement_id=value.requirement_id,
        resource_kind=value.resource_kind,
        ranked_candidate_resource_ids=tuple(
            by_id[option_id].resource_id for option_id in ordered_ids
        ),
        rationale=(
            value.professional_rationale
            + " Coordinator rationale: "
            + str(choice.rationale)
        ),
        evidence_ids=tuple(
            sorted(
                {
                    evidence_id
                    for option_id in ordered_ids
                    for evidence_id in by_id[option_id].evidence_ids
                }
            )
        ),
    )


def retag_proposals(
    proposals: Sequence[ResourceProposal],
    snapshot_id: str,
) -> tuple[ResourceProposal, ...]:
    return tuple(
        proposal.model_copy(
            update={
                "options": tuple(
                    option.model_copy(update={"valid_until_snapshot_id": snapshot_id})
                    for option in proposal.options
                )
            }
        )
        for proposal in proposals
    )


def solver_grounded_explanation_prose(value: str) -> str:
    """Remove the validated opaque fact commitment from user-facing prose."""

    token, separator, prose = value.partition(" ")
    if (
        not separator
        or not token.startswith("SOLVER_FACTS_SHA256:")
        or len(token) != len("SOLVER_FACTS_SHA256:") + 64
        or any(character not in "0123456789abcdef" for character in token[-64:])
        or not prose.strip()
    ):
        raise ValueError("validated explanation is missing its solver fact commitment")
    return prose.strip()
