"""Parse immutable solver context for ResourcePlanExplanationAgent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from pathway_agent.resource_management.agents._shared.contracts import (
    ResourceDomainContribution,
)
from pathway_agent.resource_management.agents._shared.runtime import (
    mapping,
    required_id,
    sequence_of_mappings,
)
from pathway_agent.resource_management.agents.plan_explanation.validators import (
    solver_fact_token,
)


@dataclass(frozen=True, slots=True)
class ExplanationInputs:
    entries: list[dict[str, Any]]
    entry_by_activity: dict[str, dict[str, Any]]
    duration_id_by_activity: dict[str, str]
    duration_decisions: list[dict[str, Any]]
    domain_contributions: list[dict[str, Any]]
    evidence_ids: set[str]
    solver_fact_tokens: dict[str, str]
    locked_resource_ids: set[str]


def parse_explanation_inputs(
    *,
    locked_schedule_entries: Sequence[Mapping[str, Any]],
    duration_decisions: Sequence[Mapping[str, Any] | BaseModel],
    domain_contributions: Sequence[ResourceDomainContribution | Mapping[str, Any]],
    known_evidence_ids: Sequence[str],
) -> ExplanationInputs:
    entries = sequence_of_mappings(locked_schedule_entries, "locked_schedule_entries")
    if not entries:
        raise ValueError("explanation agent requires schedule entries")
    entry_by_activity: dict[str, dict[str, Any]] = {}
    duration_id_by_activity: dict[str, str] = {}
    for entry in entries:
        activity_id = required_id(entry, "activity_id")
        if activity_id in entry_by_activity:
            raise ValueError("locked schedule activity IDs must be unique")
        entry_by_activity[activity_id] = entry
        duration_id_by_activity[activity_id] = required_id(
            entry, "duration_decision_id"
        )
    decisions = sequence_of_mappings(duration_decisions, "duration_decisions")
    contributions = [
        item.model_dump(mode="json")
        if isinstance(item, ResourceDomainContribution)
        else mapping(item, "domain_contribution")
        for item in domain_contributions
    ]
    fact_tokens = {
        activity_id: solver_fact_token(entry)
        for activity_id, entry in entry_by_activity.items()
    }
    locked_resource_ids = {
        str(allocation.get("resource_id"))
        for entry in entries
        for allocation in sequence_of_mappings(
            entry.get("allocations", ()),
            f"{entry['activity_id']}.allocations",
        )
    }
    return ExplanationInputs(
        entries=entries,
        entry_by_activity=entry_by_activity,
        duration_id_by_activity=duration_id_by_activity,
        duration_decisions=decisions,
        domain_contributions=contributions,
        evidence_ids={str(value) for value in known_evidence_ids},
        solver_fact_tokens=fact_tokens,
        locked_resource_ids=locked_resource_ids,
    )
