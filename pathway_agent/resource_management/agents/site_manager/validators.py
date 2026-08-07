"""Deterministic validators for SiteManagerAgent."""

from __future__ import annotations

from pathway_agent.resource_management.agents._shared.contracts import (
    SiteManagerDecision,
    SiteManagerDecisionKind,
)


def validate_site_manager_decision(
    output: SiteManagerDecision,
    *,
    authorized_action_ids: set[str],
    known_evidence_ids: set[str],
) -> None:
    if (
        output.decision == SiteManagerDecisionKind.APPLY_AUTHORIZED_ACTION
        and output.authorized_action_id not in authorized_action_ids
    ):
        raise ValueError("SiteManagerAgent invented an action")
    if not set(output.evidence_ids).issubset(known_evidence_ids):
        raise ValueError("SiteManagerAgent invented an evidence ID")
