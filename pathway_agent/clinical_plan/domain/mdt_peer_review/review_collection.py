"""Deterministically collect one independent opinion per review participant."""

from __future__ import annotations

from collections.abc import Iterable

from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    MDTPeerReviewOpinion,
    MDTPeerReviewPanel,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.schemas import (
    MDTRouteReviewInput,
)
from pathway_agent.shared.validation import SchemaValidationError


def build_mdt_peer_review_panel(
    review_input: MDTRouteReviewInput,
    opinions: Iterable[MDTPeerReviewOpinion],
) -> MDTPeerReviewPanel:
    """Collect one route's opinions without voting or adjudication."""

    review_input.validate()
    opinions_by_reviewer: dict[str, MDTPeerReviewOpinion] = {}
    for opinion in opinions:
        opinion.validate()
        if opinion.reviewer_agent_id in opinions_by_reviewer:
            raise SchemaValidationError(
                f"Duplicate MDT peer reviewer: {opinion.reviewer_agent_id}"
            )
        if (
            opinion.snapshot_id != review_input.source_snapshot_id
            or opinion.snapshot_content_hash
            != review_input.source_snapshot_content_hash
            or opinion.route_id != review_input.route_id
            or opinion.route_input_version != review_input.input_version
        ):
            raise SchemaValidationError(
                f"Reviewer {opinion.reviewer_agent_id} used another route input"
            )
        opinions_by_reviewer[opinion.reviewer_agent_id] = opinion

    expected_reviewer_ids = list(review_input.reviewer_agent_ids)
    if set(opinions_by_reviewer) != set(expected_reviewer_ids):
        missing = sorted(set(expected_reviewer_ids) - set(opinions_by_reviewer))
        unknown = sorted(set(opinions_by_reviewer) - set(expected_reviewer_ids))
        details: list[str] = []
        if missing:
            details.append(f"missing {missing}")
        if unknown:
            details.append(f"unknown {unknown}")
        raise SchemaValidationError(
            "MDT route peer-review panel requires exactly one opinion per route "
            "agent: "
            + "; ".join(details)
        )

    panel = MDTPeerReviewPanel(
        snapshot_id=review_input.source_snapshot_id,
        snapshot_content_hash=review_input.source_snapshot_content_hash,
        route_id=review_input.route_id,
        route_input_version=review_input.input_version,
        opinions=tuple(
            opinions_by_reviewer[agent_id] for agent_id in expected_reviewer_ids
        ),
    )
    panel.validate()
    return panel


__all__ = ["build_mdt_peer_review_panel"]
