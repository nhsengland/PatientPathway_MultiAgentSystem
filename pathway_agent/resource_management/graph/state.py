"""Typed input, internal channels, and stable fan-out reducers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Any, Literal

from typing_extensions import TypedDict

from pathway_agent.clinical_plan.domain.clinical_handoff import (
    FrozenClinicalPlanHandoffV7,
)
from pathway_agent.resource_management.agents._shared.contracts import (
    PromptAgentConfiguration,
    ResourceDomainContribution,
)
from pathway_agent.resource_management.domain.models import (
    AgentTrace,
    CapacityTransformationAction,
    CompiledPathway,
    ConditionActivationEvent,
    ConflictCertificate,
    DomainResourceContribution,
    JourneySegment,
    MCPCallTrace,
    OperationalDurationDecision,
    ResourceEvent,
    ResourceMappingRule,
    ResourcePlanningMode,
    ResourcePlanningResult,
    ResourcePlanningStatus,
    ResourceProposal,
    ResourceSnapshot,
    ResultTurnaroundEstimate,
    ScheduleAttempt,
    ScheduleEntry,
    ScheduleValidationResult,
    SiteManagerActionDefinition,
)
from pathway_agent.shared.serialization import JsonDict

ResourceRequestKind = Literal[
    "PLAN",
    "RESOURCE_EVENT_REPLAN",
    "CONDITION_ACTIVATION_REPLAN",
]
DurationEvidenceMode = Literal["clinical_only", "clinical_plus_mcp", "resource_only"]


class ResourceWorkItem(TypedDict):
    activity_id: str
    requirement_id: str


class ResourceGraphFailure(TypedDict, total=False):
    status: str
    stage: str
    reason: str
    details: list[object]


class ResourceGraphError(TypedDict):
    stage: str
    status: str
    message: str


class ResourceGraphInput(TypedDict, total=False):
    """Values accepted when starting a plan or replan request."""

    request_kind: ResourceRequestKind
    handoff: FrozenClinicalPlanHandoffV7 | JsonDict
    scenario_id: str
    planning_anchor: datetime
    random_seed: int
    idempotency_key: str
    mode: ResourcePlanningMode | str
    use_llm: bool | None
    agent_configuration: PromptAgentConfiguration | JsonDict | None
    enable_duration_agents: bool
    enable_domain_agents: bool
    enable_site_manager_agent: bool
    enable_explanation_agent: bool
    duration_evidence_mode: DurationEvidenceMode
    max_agent_concurrency: int
    event: ResourceEvent | ConditionActivationEvent | JsonDict | None
    previous_result: ResourcePlanningResult | None
    supplied_snapshot: ResourceSnapshot | JsonDict | None


def merge_by_key(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge parallel writes by their immutable domain identifier."""

    return {**left, **right}


def append_items(left: list[Any], right: list[Any]) -> list[Any]:
    return [*left, *right]


class ResourceGraphState(ResourceGraphInput, total=False):
    """Serializable graph-owned state; services and clients stay in context."""

    canonical_handoff: Mapping[str, Any]
    snapshot: ResourceSnapshot
    initial_snapshot: ResourceSnapshot
    mapping_rules: tuple[ResourceMappingRule, ...]
    mcp_calls: Annotated[list[MCPCallTrace], append_items]
    duration_activity_ids: list[str]
    duration_activity_id: str
    duration_contexts: dict[str, Mapping[str, Any]]
    duration_evidence_rows: dict[str, Mapping[str, Any]]
    duration_decisions_by_activity: Annotated[
        dict[str, OperationalDurationDecision], merge_by_key
    ]
    duration_traces: Annotated[list[AgentTrace], append_items]
    result_turnaround_estimates: dict[str, ResultTurnaroundEstimate]
    pathway: CompiledPathway
    resource_work: list[ResourceWorkItem]
    resource_item: ResourceWorkItem
    contract_contributions: Annotated[
        dict[str, ResourceDomainContribution], merge_by_key
    ]
    resource_traces: Annotated[list[AgentTrace], append_items]
    domain_contributions: tuple[DomainResourceContribution, ...]
    proposals: tuple[ResourceProposal, ...]
    solver_candidate_proposals: tuple[ResourceProposal, ...]
    attempt: ScheduleAttempt
    initial_conflict: ConflictCertificate | None
    final_snapshot: ResourceSnapshot
    accepted_actions: tuple[CapacityTransformationAction, ...]
    validation: ScheduleValidationResult
    status: ResourcePlanningStatus
    entries: tuple[ScheduleEntry, ...]
    journey: tuple[JourneySegment, ...]
    configuration_hash: str
    semantic_digest: str | None
    result: ResourcePlanningResult
    error: ResourceGraphError | None
    failures: Annotated[list[ResourceGraphFailure], append_items]
    replan_applied: bool
    capacity_round: int
    capacity_exhausted: bool
    selected_definition_id: str | None
    action_use_counts: dict[str, int]
    candidate_action: CapacityTransformationAction | None
    candidate_snapshot: ResourceSnapshot | None
    candidate_definition: SiteManagerActionDefinition | None
    candidate_proposals: tuple[ResourceProposal, ...] | None


class ResourceGraphOutput(TypedDict, total=False):
    result: ResourcePlanningResult
    error: ResourceGraphError | None
