"""Typed state and stable fan-out reducers for resource planning."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from pathway_agent.resource_management.agents.contracts import (
    ResourceDomainContribution,
)
from pathway_agent.resource_management.domain.models import (
    AgentTrace,
    MCPCallTrace,
    OperationalDurationDecision,
    ResourcePlanningResult,
)

ResourceRequestKind = Literal[
    "PLAN",
    "RESOURCE_EVENT_REPLAN",
    "CONDITION_ACTIVATION_REPLAN",
]


def merge_by_key(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge parallel writes by their immutable domain identifier."""

    return {**left, **right}


def append_items(left: list[Any], right: list[Any]) -> list[Any]:
    return [*left, *right]


class ResourceGraphState(TypedDict, total=False):
    request_kind: ResourceRequestKind
    handoff: Any
    scenario_id: str
    planning_anchor: Any
    random_seed: int
    idempotency_key: str
    mode: Any
    use_llm: bool | None
    llm_client: Any
    agent_configuration: Any
    enable_duration_agents: bool
    enable_domain_agents: bool
    enable_site_manager_agent: bool
    enable_explanation_agent: bool
    duration_evidence_mode: str
    max_agent_concurrency: int
    event: Any
    previous_result: ResourcePlanningResult | None
    supplied_snapshot: Any
    canonical_handoff: Any
    snapshot: Any
    initial_snapshot: Any
    mapping_rules: Any
    mcp_calls: Annotated[list[MCPCallTrace], append_items]
    duration_activity_ids: list[str]
    duration_contexts: dict[str, Any]
    duration_evidence_rows: dict[str, Any]
    duration_decisions_by_activity: Annotated[
        dict[str, OperationalDurationDecision], merge_by_key
    ]
    duration_traces: Annotated[list[AgentTrace], append_items]
    result_turnaround_estimates: dict[str, Any]
    pathway: Any
    resource_work: list[dict[str, str]]
    contract_contributions: Annotated[
        dict[str, ResourceDomainContribution], merge_by_key
    ]
    resource_traces: Annotated[list[AgentTrace], append_items]
    domain_contributions: Any
    proposals: Any
    solver_candidate_proposals: Any
    attempt: Any
    initial_conflict: Any
    final_snapshot: Any
    accepted_actions: Any
    validation: Any
    status: Any
    entries: Any
    journey: Any
    configuration_hash: str
    semantic_digest: str | None
    result: ResourcePlanningResult
    error: dict[str, Any] | None
    failures: Annotated[list[dict[str, Any]], append_items]
    replan_applied: bool
    capacity_round: int
    capacity_exhausted: bool
    selected_definition_id: str | None
    action_use_counts: dict[str, int]
    candidate_action: Any
    candidate_snapshot: Any
    candidate_definition: Any
    candidate_proposals: Any


class ResourceGraphOutput(TypedDict, total=False):
    result: ResourcePlanningResult
    error: dict[str, Any] | None
