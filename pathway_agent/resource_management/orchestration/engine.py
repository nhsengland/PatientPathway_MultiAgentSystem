"""Resource-plan orchestration facade with deterministic safeguards."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from hashlib import sha256
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    AgentExecutionFailure,
    PromptAgentConfiguration,
)
from pathway_agent.resource_management.agents.registry import (
    DOMAIN_AGENT_BY_RESOURCE_KIND,
    ResourcePlanCoordinatorAgent,
    ResourcePlanExplanationAgent,
    SiteManagerAgent,
    UnconstrainedDurationAgent,
)
from pathway_agent.resource_management.domain.compiler import HandoffValidationError
from pathway_agent.resource_management.domain.conditions import (
    ConditionActivationService,
)
from pathway_agent.resource_management.domain.evaluators import (
    HospitalBedFlowCoordinator,
)
from pathway_agent.resource_management.domain.events import ResourceEventMonitor
from pathway_agent.resource_management.domain.journey import PatientJourneyProjector
from pathway_agent.resource_management.domain.models import (
    AgentTrace,
    CompiledPathway,
    DomainResourceContribution,
    OperationalDurationDecision,
    ResourcePlanningMode,
    ResourcePlanningResult,
    ResourcePlanningStatus,
    ResourceSnapshot,
    ScheduleBackend,
)
from pathway_agent.resource_management.domain.policy import (
    AuthorizedCapacityActionExecutor,
    PolicyGuard,
    ScheduleValidator,
)
from pathway_agent.resource_management.domain.scheduler import GlobalScheduleSolver
from pathway_agent.resource_management.infrastructure.repository import (
    SimulationStateRepository,
)
from pathway_agent.resource_management.orchestration.agent_execution import (
    agent_configuration as resolve_agent_configuration,
)
from pathway_agent.resource_management.orchestration.agent_execution import (
    configuration_failure_trace,
)
from pathway_agent.resource_management.orchestration.duration_planning import (
    DurationPlanningMixin,
)
from pathway_agent.resource_management.orchestration.mcp_support import mcp_traces
from pathway_agent.resource_management.orchestration.plan_review import PlanReviewMixin
from pathway_agent.resource_management.orchestration.resource_planning import (
    ResourcePlanningMixin,
)
from pathway_agent.resource_management.orchestration.result_support import (
    handoff_activities,
    handoff_value,
    run_id,
    safe_anchor,
)


class PlanningMCPClient:
    """Structural documentation for the run-bound planning MCP service."""

    source_plan_hash: str
    scenario_id: str
    snapshot_id: str
    calls: Sequence[Any]

    def invoke(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        raise NotImplementedError


class ResourceGraphEngine(
    DurationPlanningMixin,
    ResourcePlanningMixin,
    PlanReviewMixin,
):
    """Facade shared by graph nodes; detailed stages live in focused services."""

    def __init__(
        self,
        *,
        random_seed: int = 42,
        llm_client: Any | None = None,
        mode: ResourcePlanningMode | str = ResourcePlanningMode.PROMPT_MULTI_AGENT,
        use_llm: bool | None = None,
        agent_configuration: PromptAgentConfiguration | Mapping[str, Any] | None = None,
        enable_duration_agents: bool = True,
        enable_domain_agents: bool = True,
        enable_site_manager_agent: bool = True,
        enable_explanation_agent: bool = True,
        duration_evidence_mode: str = "clinical_plus_mcp",
        max_agent_concurrency: int = 8,
        repository: SimulationStateRepository | None = None,
        scheduler: GlobalScheduleSolver | None = None,
    ) -> None:
        self.random_seed = random_seed
        self.llm_client = llm_client
        self.mode = ResourcePlanningMode(mode)
        self.use_llm = (
            self.mode == ResourcePlanningMode.PROMPT_MULTI_AGENT
            if use_llm is None
            else use_llm
        )
        self.agent_configuration = resolve_agent_configuration(
            llm_client, agent_configuration
        )
        self.enable_duration_agents = enable_duration_agents
        self.enable_domain_agents = enable_domain_agents
        self.enable_site_manager_agent = enable_site_manager_agent
        self.enable_explanation_agent = enable_explanation_agent
        if duration_evidence_mode not in {
            "clinical_only",
            "resource_only",
            "clinical_plus_mcp",
        }:
            raise ValueError("invalid duration_evidence_mode")
        if (
            isinstance(max_agent_concurrency, bool)
            or not isinstance(max_agent_concurrency, int)
            or not 1 <= max_agent_concurrency <= 64
        ):
            raise ValueError(
                "max_agent_concurrency must be a strict integer in [1, 64]"
            )
        self.duration_evidence_mode = duration_evidence_mode
        self.max_agent_concurrency = max_agent_concurrency
        self.repository = repository
        self.scheduler = scheduler or GlobalScheduleSolver(random_seed=random_seed)
        self.baseline_coordinator = HospitalBedFlowCoordinator()
        self.capacity_executor = AuthorizedCapacityActionExecutor()
        self.policy_guard = PolicyGuard()
        self.schedule_validator = ScheduleValidator()
        self.journey_projector = PatientJourneyProjector()
        self.event_monitor = ResourceEventMonitor()
        self.condition_activation = ConditionActivationService()

    def _validate_mode(self) -> None:
        if self.mode == ResourcePlanningMode.PROMPT_MULTI_AGENT:
            if not self.use_llm or self.llm_client is None:
                raise AgentExecutionFailure(
                    agent_id="resource_planning_graph",
                    stage="configuration",
                    errors=(
                        "PROMPT_MULTI_AGENT requires use_llm=True and an "
                        "explicit llm_client",
                    ),
                    trace=configuration_failure_trace(self.agent_configuration),
                )
        elif self.use_llm:
            raise ValueError(
                "DETERMINISTIC_BASELINE must not be labelled as LLM/multi-agent"
            )

    @staticmethod
    def _validate_planning_mcp(
        handoff: Any,
        planning_mcp: Any,
        snapshot: ResourceSnapshot,
    ) -> None:
        if planning_mcp is None:
            raise ValueError(
                "PROMPT_MULTI_AGENT requires a run-bound planning MCP context"
            )
        plan_hash = str(handoff_value(handoff, "source_plan_hash") or "")
        if str(getattr(planning_mcp, "source_plan_hash", "")) != plan_hash:
            raise ValueError("planning MCP source_plan_hash mismatch")
        if str(getattr(planning_mcp, "snapshot_id", "")) != snapshot.snapshot_id:
            raise ValueError("planning MCP snapshot_id mismatch")

    @staticmethod
    def _validate_locked_replan(
        pathway: CompiledPathway,
        previous_result: ResourcePlanningResult,
    ) -> None:
        if previous_result.clinical_plan_hash != pathway.clinical_plan_hash:
            raise HandoffValidationError(
                "resource-event replanning cannot change the frozen clinical plan hash"
            )
        if {
            decision.activity_id for decision in previous_result.duration_decisions
        } != {activity.activity_id for activity in pathway.activities}:
            raise HandoffValidationError(
                "replanning requires the complete locked duration decisions"
            )

    def _configuration_hash(self, handoff: Any) -> str:
        if self.mode == ResourcePlanningMode.DETERMINISTIC_BASELINE:
            payload = {
                "mode": self.mode.value,
                "baseline": "deterministic-resource-enumeration-v7",
                "solver": self.scheduler.component_id,
                "seed": self.random_seed,
            }
        else:
            activities = handoff_activities(handoff, validate=False)
            profile_ids = sorted(
                {
                    str(item.get("responsible_agent_id") or "clinical-profile")
                    for item in activities
                }
            )
            agent_types = sorted(
                {
                    UnconstrainedDurationAgent,
                    ResourcePlanCoordinatorAgent,
                    ResourcePlanExplanationAgent,
                    SiteManagerAgent,
                    *DOMAIN_AGENT_BY_RESOURCE_KIND.values(),
                },
                key=lambda item: item.AGENT_ID,
            )
            payload = {
                "mode": self.mode.value,
                "model": self.agent_configuration.model_id,
                "profile_version": self.agent_configuration.profile_version,
                "profiles": profile_ids,
                "agents": [
                    {
                        "agent_id": item.AGENT_ID,
                        "prompt_version": item.PROMPT_VERSION,
                        "system_prompt": item.SYSTEM_PROMPT,
                        "required_output": item.REQUIRED_OUTPUT,
                    }
                    for item in agent_types
                ],
                "configuration": dict(self.agent_configuration.configuration),
                "stage_flags": {
                    "duration_agents": self.enable_duration_agents,
                    "domain_agents": self.enable_domain_agents,
                    "site_manager_agent": self.enable_site_manager_agent,
                    "explanation_agent": self.enable_explanation_agent,
                },
                "duration_evidence_mode": self.duration_evidence_mode,
                "max_agent_concurrency": self.max_agent_concurrency,
            }
        return sha256(
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                default=str,
            ).encode("utf-8")
        ).hexdigest()

    def _failure(
        self,
        *,
        pathway: CompiledPathway | None,
        snapshot: ResourceSnapshot | None,
        idempotency_key: str,
        status: ResourcePlanningStatus,
        reason: str,
        semantic_digest: Any,
        raw_handoff: Any | None = None,
        planning_anchor: datetime | None = None,
        duration_decisions: Sequence[OperationalDurationDecision] = (),
        domain_contributions: Sequence[DomainResourceContribution] = (),
        agent_traces: Sequence[AgentTrace] = (),
        planning_mcp: Any | None = None,
        configuration_hash: str | None = None,
    ) -> ResourcePlanningResult:
        clinical_hash = (
            pathway.clinical_plan_hash
            if pathway
            else str(handoff_value(raw_handoff, "source_plan_hash") or "unavailable")
        )
        handoff_id = (
            pathway.handoff_id
            if pathway
            else str(handoff_value(raw_handoff, "handoff_id") or "invalid-handoff")
        )
        anchor = (
            pathway.planning_anchor
            if pathway
            else safe_anchor(raw_handoff, planning_anchor)
        )
        scenario_id = snapshot.scenario_id if snapshot else "unavailable"
        snapshot_id = snapshot.snapshot_id if snapshot else "unavailable"
        config_hash = configuration_hash or self._configuration_hash(raw_handoff or {})
        return ResourcePlanningResult(
            run_id=run_id(
                clinical_hash,
                snapshot_id,
                idempotency_key or "missing",
                self.random_seed,
                config_hash,
            ),
            idempotency_key=idempotency_key or "missing",
            handoff_id=handoff_id,
            clinical_plan_hash=clinical_hash,
            scenario_id=scenario_id,
            snapshot_id=snapshot_id,
            planning_anchor=anchor,
            random_seed=self.random_seed,
            mode=self.mode,
            prompt_configuration_hash=config_hash,
            status=status,
            entries=(),
            duration_decisions=tuple(duration_decisions),
            domain_contributions=tuple(domain_contributions),
            agent_traces=tuple(agent_traces),
            mcp_calls=mcp_traces(planning_mcp),
            patient_journey=(),
            solver_backend=ScheduleBackend.DETERMINISTIC_FALLBACK,
            solver_status="not_run",
            objective_vector=(0, 0, 0, 0, 0),
            semantic_validation_digest=(
                str(semantic_digest) if semantic_digest else None
            ),
            warnings=(reason,),
            provenance={
                "llm_used_for_canonical_schedule": False,
                "failure_stage": (
                    "prompt_agent"
                    if status == ResourcePlanningStatus.AGENT_FAILURE
                    else "validation"
                ),
            },
        )
