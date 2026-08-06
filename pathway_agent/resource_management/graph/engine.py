"""Resource-plan orchestration with deterministic safeguards."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Coroutine, Mapping, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from pydantic import BaseModel

from pathway_agent.resource_management.agents.contracts import (
    AgentExecutionFailure,
    PromptAgentConfiguration,
    ResourceDomainContribution,
)
from pathway_agent.resource_management.agents.planning import (
    DOMAIN_AGENT_BY_RESOURCE_KIND,
    ResourcePlanCoordinatorAgent,
    ResourcePlanExplanationAgent,
    SiteManagerAgent,
    UnconstrainedDurationAgent,
)
from pathway_agent.resource_management.domain.compiler import (
    HandoffValidationError,
)
from pathway_agent.resource_management.domain.conditions import (
    ConditionActivationService,
)
from pathway_agent.resource_management.domain.evaluators import (
    HospitalBedFlowCoordinator,
)
from pathway_agent.resource_management.domain.events import ResourceEventMonitor
from pathway_agent.resource_management.domain.journey import PatientJourneyProjector
from pathway_agent.resource_management.domain.models import (
    ActivityDisposition,
    AgentTrace,
    CompiledPathway,
    DomainResourceContribution,
    DurationDecisionBasis,
    MCPCallTrace,
    OperationalDurationDecision,
    ProposalOption,
    ResourcePlanningMode,
    ResourcePlanningResult,
    ResourcePlanningStatus,
    ResourceProposal,
    ResourceSnapshot,
    ResultTurnaroundEstimate,
    ScheduleAttempt,
    ScheduleBackend,
    ScheduleEntry,
    canonical_json,
)
from pathway_agent.resource_management.domain.policy import (
    AuthorizedCapacityActionExecutor,
    PolicyGuard,
    ScheduleValidator,
)
from pathway_agent.resource_management.domain.scheduler import GlobalScheduleSolver
from pathway_agent.resource_management.infrastructure.repository import (
    SimulationStateRepository,
    SnapshotConflictError,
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


class ResourceGraphEngine:
    """Reusable agent and deterministic domain operations for graph nodes."""

    def __init__(
        self,
        *,
        random_seed: int = 42,
        llm_client: Any | None = None,
        mode: ResourcePlanningMode | str = (ResourcePlanningMode.PROMPT_MULTI_AGENT),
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
        self.agent_configuration = _agent_configuration(llm_client, agent_configuration)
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
                        (
                            "PROMPT_MULTI_AGENT requires use_llm=True and an "
                            "explicit llm_client"
                        ),
                    ),
                    trace=_configuration_failure_trace(self.agent_configuration),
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
        plan_hash = str(_handoff_value(handoff, "source_plan_hash") or "")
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

    @staticmethod
    def _duration_mcp_inputs(
        handoff: Any,
        *,
        planning_mcp: Any,
        snapshot: ResourceSnapshot,
    ) -> tuple[
        tuple[str, ...],
        dict[str, Mapping[str, Any]],
        dict[str, Mapping[str, Any]],
    ]:
        """Read the complete clinical/duration context once through MCP."""

        activity_ids = tuple(
            str(activity["activity_id"]) for activity in _handoff_activities(handoff)
        )
        context_response = planning_mcp.invoke(
            "get_clinical_activity_context",
            {"activity_ids": list(activity_ids)},
        )
        evidence_response = planning_mcp.invoke(
            "get_activity_duration_evidence",
            {
                "activity_ids": list(activity_ids),
                "scenario_id": planning_mcp.scenario_id,
                "expected_snapshot_id": snapshot.snapshot_id,
            },
        )
        contexts = _indexed_mcp_activity_rows(
            context_response,
            activity_ids=activity_ids,
            response_name="clinical activity context",
        )
        evidence_rows = _indexed_mcp_activity_rows(
            evidence_response,
            activity_ids=activity_ids,
            response_name="activity duration evidence",
        )
        return activity_ids, contexts, evidence_rows

    async def prompt_duration_decisions(
        self,
        handoff: Any,
        *,
        activity_ids: Sequence[str],
        contexts: Mapping[str, Mapping[str, Any]],
        evidence_rows: Mapping[str, Mapping[str, Any]],
    ) -> tuple[
        tuple[OperationalDurationDecision, ...],
        tuple[AgentTrace, ...],
    ]:
        original_clinical = {
            activity_id: dict(context["activity_duration"])
            for activity_id, context in contexts.items()
        }
        if self.duration_evidence_mode == "resource_only":
            contexts = {
                activity_id: {
                    **context,
                    "activity_duration": {
                        **dict(context["activity_duration"]),
                        "status": (
                            "not_applicable"
                            if context["activity_duration"]["status"]
                            == "not_applicable"
                            else "unknown"
                        ),
                        "minutes_per_occurrence": None,
                        "estimation_rationale": (
                            "Clinical duration rationale withheld for the "
                            "resource-only research ablation."
                        ),
                    },
                }
                for activity_id, context in contexts.items()
            }

        async def execute() -> list[tuple[Any, Any, Mapping[str, Any]]]:
            semaphore = asyncio.Semaphore(self.max_agent_concurrency)
            tasks = []
            metadata: list[tuple[Any, Mapping[str, Any]]] = []
            for activity_id in activity_ids:
                context = contexts[activity_id]
                evidence = tuple(
                    item
                    for item in evidence_rows[activity_id].get("duration_evidence", ())
                    if str(item.get("role")) != "queue_wait"
                )
                profile_id = str(
                    context.get("responsible_agent_id") or "clinical-profile"
                )
                configuration = self.agent_configuration.model_copy(
                    update={"profile_id": f"duration:{profile_id}"}
                )
                agent = UnconstrainedDurationAgent(
                    llm_client=self.llm_client,
                    configuration=configuration,
                )
                profile = {
                    "responsible_agent_id": profile_id,
                    "responsible_service": context.get("responsible_service"),
                    "clinical_scope": (
                        "intrinsic execution time under ideal immediate "
                        "resource availability"
                    ),
                }
                tasks.append(
                    _captured_agent_call(
                        semaphore,
                        agent=agent,
                        stage="unconstrained_duration",
                        trace_identity={"activity_id": activity_id},
                        coroutine=agent.run(
                            activity_context=context,
                            duration_evidence=evidence,
                            responsible_profile=profile,
                        ),
                    )
                )
                metadata.append((context, evidence_rows[activity_id]))
            outcomes = await asyncio.gather(*tasks)
            runs = _successful_agent_runs(outcomes)
            return [
                (run, context, evidence)
                for run, (context, evidence) in zip(runs, metadata, strict=True)
            ]

        completed = await execute()
        decisions: list[OperationalDurationDecision] = []
        traces: list[AgentTrace] = []
        source_hash = str(_handoff_value(handoff, "source_plan_hash"))
        for run, _context, _evidence in completed:
            output = run.output
            clinical = original_clinical[output.activity_id]
            unconstrained = output.unconstrained_minutes_per_occurrence
            status = str(clinical["status"]).upper()
            blocking = (
                None
                if unconstrained is not None
                else (
                    "clinical activity is explicitly not applicable"
                    if status == "NOT_APPLICABLE"
                    else "unconstrained execution duration is unresolved"
                )
            )
            decision_id = (
                "duration:"
                + sha256(
                    (
                        source_hash
                        + "|"
                        + canonical_json(output.model_dump(mode="json"))
                    ).encode("utf-8")
                ).hexdigest()[:20]
            )
            decisions.append(
                OperationalDurationDecision(
                    decision_id=decision_id,
                    activity_id=output.activity_id,
                    clinical_status=status,
                    clinical_minutes_per_occurrence=clinical.get(
                        "minutes_per_occurrence"
                    ),
                    unconstrained_minutes_per_occurrence=unconstrained,
                    occurrence_count=output.occurrence_count,
                    basis=DurationDecisionBasis(output.basis.value),
                    rationale=(
                        output.rationale
                        if self.duration_evidence_mode == "resource_only"
                        else (
                            "ClinicalAgent rationale: "
                            + str(clinical["estimation_rationale"])
                            + " Operational duration rationale: "
                            + output.rationale
                        )
                    ),
                    evidence_ids=output.evidence_ids,
                    agent_ids=(output.agent_id,),
                    disagreement=output.disagreement,
                    configuration_blocked_reason=blocking,
                )
            )
            traces.append(AgentTrace.model_validate(run.trace.model_dump(mode="json")))
        by_id = {item.activity_id: item for item in decisions}
        return (
            tuple(by_id[activity_id] for activity_id in activity_ids),
            tuple(traces),
        )

    async def prompt_resource_proposals(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
        duration_decisions: Sequence[OperationalDurationDecision],
        planning_mcp: Any,
    ) -> tuple[
        tuple[ResourceProposal, ...],
        tuple[DomainResourceContribution, ...],
        tuple[AgentTrace, ...],
    ]:
        work = [
            (activity, requirement)
            for activity in pathway.activities
            if activity.mapping_status == "mapped"
            and not activity.configuration_blocked_reason
            and activity.duration_minutes is not None
            for requirement in activity.requirements
        ]
        if not work:
            return (), (), ()

        async def execute() -> tuple[list[Any], Any]:
            semaphore = asyncio.Semaphore(self.max_agent_concurrency)
            tasks = []
            for activity, requirement in work:
                agent_type = DOMAIN_AGENT_BY_RESOURCE_KIND.get(
                    requirement.resource_kind.value
                )
                if agent_type is None:
                    raise ValueError(
                        "no prompt domain agent for resource kind "
                        + requirement.resource_kind.value
                    )
                agent = agent_type(
                    llm_client=self.llm_client,
                    configuration=self.agent_configuration.model_copy(
                        update={
                            "profile_id": (
                                "resource-domain:" + requirement.resource_kind.value
                            )
                        }
                    ),
                )
                tasks.append(
                    _captured_agent_call(
                        semaphore,
                        agent=agent,
                        stage=("resource_domain_" + requirement.resource_kind.value),
                        trace_identity={
                            "activity_id": activity.activity_id,
                            "requirement_id": requirement.requirement_id,
                        },
                        coroutine=agent.run(
                            activity=activity.model_dump(mode="json"),
                            requirement=requirement.model_dump(mode="json"),
                            mcp_query=planning_mcp.invoke,
                            scenario_id=getattr(
                                planning_mcp,
                                "canonical_scenario_id",
                                planning_mcp.scenario_id,
                            ),
                            expected_snapshot_id=snapshot.snapshot_id,
                            start_slot=0,
                            end_slot=snapshot.horizon_slots,
                            priority_class=_priority_class(activity.priority),
                            professional_context={
                                "component": agent.AGENT_ID,
                                "snapshot_id": snapshot.snapshot_id,
                            },
                        ),
                    )
                )
            outcomes = await asyncio.gather(*tasks)
            runs = _successful_agent_runs(outcomes)
            coordinator = ResourcePlanCoordinatorAgent(
                llm_client=self.llm_client,
                configuration=self.agent_configuration.model_copy(
                    update={"profile_id": "resource-plan-coordinator"}
                ),
            )
            coordinated_outcome = await _captured_agent_call(
                semaphore,
                agent=coordinator,
                stage="resource_plan_coordination",
                trace_identity={
                    "snapshot_id": snapshot.snapshot_id,
                    "requirement_ids": sorted(
                        run.output.requirement_id for run in runs
                    ),
                },
                coroutine=coordinator.run(
                    contributions=[run.output for run in runs],
                    duration_decision_ids=[
                        item.decision_id for item in duration_decisions
                    ],
                    expected_snapshot_id=snapshot.snapshot_id,
                ),
            )
            successful = _successful_agent_runs([*runs, coordinated_outcome])
            coordinated = successful[-1]
            return runs, coordinated

        runs, coordinated = await execute()
        contract_contributions = tuple(run.output for run in runs)
        choices = {
            choice.requirement_id: choice for choice in coordinated.output.choices
        }
        proposals = tuple(
            _proposal_from_contribution(
                contribution,
                choices[contribution.requirement_id],
                snapshot.snapshot_id,
            )
            for contribution in contract_contributions
        )
        contributions = tuple(
            _public_contribution(
                item,
                choices[item.requirement_id],
            )
            for item in contract_contributions
        )
        traces = (
            *(
                AgentTrace.model_validate(run.trace.model_dump(mode="json"))
                for run in runs
            ),
            AgentTrace.model_validate(coordinated.trace.model_dump(mode="json")),
        )
        return proposals, contributions, traces

    async def prompt_resource_contribution(
        self,
        *,
        activity: Any,
        requirement: Any,
        snapshot: ResourceSnapshot,
        planning_mcp: Any,
    ) -> tuple[ResourceDomainContribution, AgentTrace]:
        """Run one resource-domain specialist for a LangGraph ``Send`` branch."""

        agent_type = DOMAIN_AGENT_BY_RESOURCE_KIND.get(requirement.resource_kind.value)
        if agent_type is None:
            raise ValueError(
                "no prompt domain agent for resource kind "
                + requirement.resource_kind.value
            )
        agent = agent_type(
            llm_client=self.llm_client,
            configuration=self.agent_configuration.model_copy(
                update={
                    "profile_id": ("resource-domain:" + requirement.resource_kind.value)
                }
            ),
        )
        run = await agent.run(
            activity=activity.model_dump(mode="json"),
            requirement=requirement.model_dump(mode="json"),
            mcp_query=planning_mcp.invoke,
            scenario_id=getattr(
                planning_mcp,
                "canonical_scenario_id",
                planning_mcp.scenario_id,
            ),
            expected_snapshot_id=snapshot.snapshot_id,
            start_slot=0,
            end_slot=snapshot.horizon_slots,
            priority_class=_priority_class(activity.priority),
            professional_context={
                "component": agent.AGENT_ID,
                "snapshot_id": snapshot.snapshot_id,
            },
        )
        return (
            run.output,
            AgentTrace.model_validate(run.trace.model_dump(mode="json")),
        )

    async def coordinate_resource_contributions(
        self,
        *,
        contributions: Sequence[ResourceDomainContribution],
        duration_decisions: Sequence[OperationalDurationDecision],
        snapshot: ResourceSnapshot,
    ) -> tuple[
        tuple[ResourceProposal, ...],
        tuple[DomainResourceContribution, ...],
        AgentTrace,
    ]:
        """Coordinate all fan-out contributions once, in stable requirement order."""

        ordered = tuple(sorted(contributions, key=lambda item: item.requirement_id))
        coordinator = ResourcePlanCoordinatorAgent(
            llm_client=self.llm_client,
            configuration=self.agent_configuration.model_copy(
                update={"profile_id": "resource-plan-coordinator"}
            ),
        )
        run = await coordinator.run(
            contributions=ordered,
            duration_decision_ids=[item.decision_id for item in duration_decisions],
            expected_snapshot_id=snapshot.snapshot_id,
        )
        choices = {choice.requirement_id: choice for choice in run.output.choices}
        proposals = tuple(
            _proposal_from_contribution(
                contribution,
                choices[contribution.requirement_id],
                snapshot.snapshot_id,
            )
            for contribution in ordered
        )
        public = tuple(
            _public_contribution(item, choices[item.requirement_id]) for item in ordered
        )
        trace = AgentTrace.model_validate(run.trace.model_dump(mode="json"))
        return proposals, public, trace

    async def prompt_site_manager_decision(
        self,
        certificate: Any,
        snapshot: ResourceSnapshot,
        *,
        round_index: int,
    ) -> tuple[Any, AgentTrace]:
        agent = SiteManagerAgent(
            llm_client=self.llm_client,
            configuration=self.agent_configuration.model_copy(
                update={"profile_id": "site-manager"}
            ),
        )
        run = await agent.run(
            solver_conflict=certificate.model_dump(mode="json"),
            authorized_actions=[
                item.model_dump(mode="json")
                for item in snapshot.action_catalog
                if item.authorised
            ],
            evidence_ids=tuple(
                f"conflict:{item.conflict_type}:{index}"
                for index, item in enumerate(certificate.conflicts)
            ),
            replan_round=round_index,
        )
        return (
            run.output,
            AgentTrace.model_validate(run.trace.model_dump(mode="json")),
        )

    async def prompt_explanations(
        self,
        entries: Sequence[ScheduleEntry],
        duration_decisions: Sequence[OperationalDurationDecision],
        contributions: Sequence[DomainResourceContribution],
    ) -> tuple[tuple[ScheduleEntry, ...], AgentTrace]:
        evidence_ids = sorted(
            {
                evidence_id
                for decision in duration_decisions
                for evidence_id in decision.evidence_ids
            }
            | {
                evidence_id
                for contribution in contributions
                for evidence_id in contribution.evidence_ids
            }
        )
        agent = ResourcePlanExplanationAgent(
            llm_client=self.llm_client,
            configuration=self.agent_configuration.model_copy(
                update={"profile_id": "resource-plan-explanation"}
            ),
        )
        run = await agent.run(
            locked_schedule_entries=[item.model_dump(mode="json") for item in entries],
            duration_decisions=list(duration_decisions),
            domain_contributions=list(contributions),
            known_evidence_ids=evidence_ids,
        )
        rationale_by_activity = {
            item.activity_id: _solver_grounded_explanation_prose(
                item.scheduling_rationale
            )
            for item in run.output.activity_rationales
        }
        explained = tuple(
            entry.model_copy(
                update={
                    "scheduling_rationale": rationale_by_activity[entry.activity_id]
                }
            )
            for entry in entries
        )
        return (
            explained,
            AgentTrace.model_validate(run.trace.model_dump(mode="json")),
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
            activities = _handoff_activities(handoff, validate=False)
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
                "profile_version": (self.agent_configuration.profile_version),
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
            else str(_handoff_value(raw_handoff, "source_plan_hash") or "unavailable")
        )
        handoff_id = (
            pathway.handoff_id
            if pathway
            else str(_handoff_value(raw_handoff, "handoff_id") or "invalid-handoff")
        )
        anchor = (
            pathway.planning_anchor
            if pathway
            else _safe_anchor(raw_handoff, planning_anchor)
        )
        scenario_id = snapshot.scenario_id if snapshot else "unavailable"
        snapshot_id = snapshot.snapshot_id if snapshot else "unavailable"
        config_hash = configuration_hash or self._configuration_hash(raw_handoff or {})
        return ResourcePlanningResult(
            run_id=_run_id(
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
            mcp_calls=_mcp_traces(planning_mcp),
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


def _proposal_from_contribution(
    contribution: ResourceDomainContribution,
    choice: Any,
    snapshot_id: str,
) -> ResourceProposal:
    by_id = {item.option_id: item for item in contribution.options}
    ordered_ids = _coordinated_option_ids(contribution, choice)
    seen: set[str] = set()
    options = []
    for option_id in ordered_ids:
        if option_id in seen:
            continue
        seen.add(option_id)
        option = by_id[option_id]
        options.append(
            ProposalOption(
                requirement_id=contribution.requirement_id,
                resource_id=option.resource_id,
                earliest_available_slot=option.candidate_start_slot or 0,
                wait_p50_minutes=0,
                wait_p90_minutes=0,
                capacity_proof=(
                    option.rationale + "; evidence=" + ",".join(option.evidence_ids)
                ),
                valid_until_snapshot_id=snapshot_id,
            )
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
        options=tuple(options),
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


def _public_contribution(
    value: ResourceDomainContribution,
    choice: Any,
) -> DomainResourceContribution:
    by_id = {item.option_id: item for item in value.options}
    ordered_ids = _coordinated_option_ids(value, choice)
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
                    for option in (by_id[option_id],)
                    for evidence_id in option.evidence_ids
                }
            )
        ),
    )


def _retag_proposals(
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


def _mcp_traces(planning_mcp: Any | None) -> tuple[MCPCallTrace, ...]:
    if planning_mcp is None:
        return ()
    return tuple(
        MCPCallTrace.model_validate(
            trace.model_dump(mode="json")
            if isinstance(trace, BaseModel)
            else trace.to_dict()
            if hasattr(trace, "to_dict")
            else trace
        )
        for trace in getattr(planning_mcp, "calls", ())
    )


def _fresh_authority_snapshot_id(
    planning_mcp: Any | None,
    expected: ResourceSnapshot,
) -> str | None:
    """Re-read the run's source snapshot through MCP immediately pre-commit."""

    if planning_mcp is None:
        return None
    try:
        response = planning_mcp.invoke(
            "get_resource_snapshot",
            {
                "scenario_id": getattr(
                    planning_mcp,
                    "scenario_id",
                    expected.scenario_id,
                ),
                "expected_hospital_model_id": expected.hospital_model_id,
                "expected_snapshot_id": expected.snapshot_id,
            },
        )
    except Exception as exc:
        raise SnapshotConflictError(
            "commit-time resource MCP snapshot re-read failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(response, Mapping):
        raise SnapshotConflictError(
            "commit-time resource MCP snapshot response is invalid"
        )
    metadata = response.get("metadata")
    identity = metadata if isinstance(metadata, Mapping) else response
    expected_identity = {
        "hospital_model_id": expected.hospital_model_id,
        "site_id": expected.site_id,
        "scenario_id": expected.scenario_id,
        "snapshot_id": expected.snapshot_id,
        "content_hash": expected.content_hash,
    }
    actual_identity = {
        "hospital_model_id": identity.get("hospital_model_id"),
        "site_id": identity.get("site_id"),
        "scenario_id": identity.get("scenario_id"),
        "snapshot_id": identity.get("snapshot_id"),
        "content_hash": (
            identity.get("resource_content_hash") or identity.get("content_hash")
        ),
    }
    mismatches = [
        field_name
        for field_name, expected_value in expected_identity.items()
        if str(actual_identity[field_name] or "") != str(expected_value)
    ]
    if mismatches:
        raise SnapshotConflictError(
            "commit-time resource MCP identity changed: " + ", ".join(mismatches)
        )
    return str(actual_identity["snapshot_id"])


def _indexed_mcp_activity_rows(
    response: Any,
    *,
    activity_ids: Sequence[str],
    response_name: str,
) -> dict[str, Mapping[str, Any]]:
    """Require exact one-row-per-activity coverage from a planning MCP call."""

    if not isinstance(response, Mapping):
        raise ValueError(f"{response_name} MCP response must be an object")
    rows = response.get("activities")
    if not isinstance(rows, (list, tuple)):
        raise ValueError(f"{response_name} MCP response must contain activities")
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{response_name} activities[{index}] must be an object")
        activity_id = str(row.get("activity_id") or "").strip()
        if not activity_id:
            raise ValueError(f"{response_name} activities[{index}] has no activity_id")
        if activity_id in indexed:
            raise ValueError(
                f"{response_name} contains duplicate activity {activity_id}"
            )
        indexed[activity_id] = row
    expected = set(activity_ids)
    actual = set(indexed)
    if actual != expected:
        raise ValueError(
            f"{response_name} activity coverage mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}"
        )
    return indexed


def _result_turnaround_estimates(
    activity_ids: Sequence[str],
    evidence_rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, ResultTurnaroundEstimate]:
    """Select a grounded p50 reporting latency without polluting execution."""

    result: dict[str, ResultTurnaroundEstimate] = {}
    for activity_id in activity_ids:
        row = evidence_rows[activity_id]
        evidence = row.get("duration_evidence", ())
        if not isinstance(evidence, (list, tuple)):
            raise ValueError(f"duration evidence for {activity_id} must be an array")
        candidates: list[Mapping[str, Any]] = []
        for index, item in enumerate(evidence):
            if not isinstance(item, Mapping):
                raise ValueError(
                    f"duration evidence {activity_id}[{index}] must be an object"
                )
            if (
                str(item.get("role") or "") != "result_turnaround"
                or str(item.get("measure") or "") != "result_turnaround_p50"
            ):
                continue
            minutes = item.get("minutes")
            if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 1:
                raise ValueError(
                    f"result-turnaround p50 for {activity_id} must be a "
                    "strict positive integer"
                )
            if str(item.get("quality_status") or "").lower() == "invalid":
                continue
            for field_name in ("evidence_id", "provenance"):
                if not str(item.get(field_name) or "").strip():
                    raise ValueError(
                        f"result-turnaround evidence for {activity_id} "
                        f"requires {field_name}"
                    )
            candidates.append(item)
        if not candidates:
            continue
        # Multiple mapped services can emit independent references. Selecting
        # the highest applicable p50 is conservative and byte-stable.
        selected = min(
            candidates,
            key=lambda item: (
                -int(item["minutes"]),
                str(item["evidence_id"]),
            ),
        )
        quality = str(selected.get("quality_status") or "unspecified")
        result[activity_id] = ResultTurnaroundEstimate(
            activity_id=activity_id,
            minutes=selected["minutes"],
            evidence_id=str(selected["evidence_id"]),
            provenance=str(selected["provenance"]),
            rationale=(
                "Deterministically selected the maximum applicable MCP p50 "
                "result-turnaround reference "
                f"(quality={quality}); excluded it from unconstrained "
                "execution duration."
            ),
        )
    return result


def _locked_result_turnaround_estimates(
    entries: Sequence[ScheduleEntry],
) -> dict[str, ResultTurnaroundEstimate]:
    """Reconstruct immutable turnaround inputs from a prior solver result."""

    result: dict[str, ResultTurnaroundEstimate] = {}
    for entry in entries:
        if entry.result_turnaround_minutes == 0:
            continue
        result[entry.activity_id] = ResultTurnaroundEstimate(
            activity_id=entry.activity_id,
            minutes=entry.result_turnaround_minutes,
            evidence_id=entry.result_turnaround_evidence_id,
            measure=entry.result_turnaround_measure,
            provenance=entry.result_turnaround_provenance,
            rationale=entry.result_turnaround_rationale,
        )
    return result


def _solver_grounded_explanation_prose(value: str) -> str:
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


def _coordinated_option_ids(
    contribution: ResourceDomainContribution,
    choice: Any,
) -> tuple[str, ...]:
    """Return exactly the coordinator-authorised option ordering."""

    if choice.selected_option_id is None:
        return ()
    ordered = (
        choice.selected_option_id,
        *choice.alternate_option_ids,
    )
    known_ids = {item.option_id for item in contribution.options}
    if not set(ordered).issubset(known_ids):
        raise ValueError("coordinator choice references an unknown option")
    seen: set[str] = set()
    result: list[str] = []
    for option_id in ordered:
        if option_id in seen:
            continue
        seen.add(option_id)
        result.append(option_id)
    return tuple(result)


async def _captured_agent_call(
    semaphore: asyncio.Semaphore,
    *,
    agent: Any,
    stage: str,
    trace_identity: Mapping[str, Any],
    coroutine: Coroutine[Any, Any, Any],
) -> Any:
    """Bound one fan-out call while retaining a typed failure artifact."""

    async with semaphore:
        try:
            return await coroutine
        except AgentExecutionFailure as exc:
            return exc
        except Exception as exc:  # noqa: BLE001 - isolates sibling agent failures
            return _preexecution_agent_failure(
                agent=agent,
                stage=stage,
                trace_identity=trace_identity,
                error=exc,
            )


def _successful_agent_runs(outcomes: Sequence[Any]) -> list[Any]:
    """Raise one failure only after every launched sibling has completed."""

    failures = [
        outcome for outcome in outcomes if isinstance(outcome, AgentExecutionFailure)
    ]
    if failures:
        traces = tuple(
            outcome.trace
            for outcome in outcomes
            if (isinstance(outcome, AgentExecutionFailure) or hasattr(outcome, "trace"))
        )
        primary = failures[0]
        primary.sibling_traces = traces
        raise primary
    return list(outcomes)


def _preexecution_agent_failure(
    *,
    agent: Any,
    stage: str,
    trace_identity: Mapping[str, Any],
    error: Exception,
) -> AgentExecutionFailure:
    """Represent validation/tool exceptions with the same auditable contract."""

    from pathway_agent.resource_management.agents.contracts import (
        AgentTrace as ContractTrace,
    )
    from pathway_agent.resource_management.agents.contracts import (
        AgentTraceStatus,
    )

    agent_id = str(getattr(agent, "AGENT_ID", "unknown_prompt_agent"))
    configuration = agent.configuration
    prompt_hash = sha256(
        canonical_json(
            {
                "system_prompt": getattr(agent, "SYSTEM_PROMPT", ""),
                "required_output": getattr(agent, "REQUIRED_OUTPUT", {}),
                "prompt_version": getattr(agent, "PROMPT_VERSION", "unknown"),
            }
        ).encode("utf-8")
    ).hexdigest()
    input_hash = sha256(
        canonical_json(
            {
                "agent_id": agent_id,
                "stage": stage,
                "trace_identity": trace_identity,
            }
        ).encode("utf-8")
    ).hexdigest()
    error_text = f"{type(error).__name__}: {error}"
    trace = ContractTrace(
        trace_id="trace-"
        + sha256(f"{agent_id}|{stage}|{input_hash}".encode()).hexdigest()[:24],
        agent_id=agent_id,
        stage=stage,
        prompt_version=str(getattr(agent, "PROMPT_VERSION", "unknown")),
        model_id=configuration.model_id,
        profile_id=configuration.profile_id,
        profile_version=configuration.profile_version,
        prompt_hash=prompt_hash,
        input_hash=input_hash,
        output_hash=None,
        configuration_hash=agent.configuration_hash,
        attempts=1,
        correction_used=False,
        status=AgentTraceStatus.FAILED,
        validation_errors=(error_text,),
        latency_ms=0,
    )
    return AgentExecutionFailure(
        agent_id=agent_id,
        stage=stage,
        errors=(error_text,),
        trace=trace,
    )


def _fork_planning_mcp_for_snapshot(
    planning_mcp: Any,
    snapshot: ResourceSnapshot,
) -> Any:
    """Bind resource queries to an immutable event-derived snapshot.

    The MCP implementation owns the actual read-only fork.  This orchestration
    boundary only accepts a fork that preserves the clinical planning context
    identity and exactly adopts the supplied derived snapshot identity.
    """

    if planning_mcp is None:
        raise ValueError(
            "prompt event replan requires a run-bound planning MCP context"
        )
    if str(getattr(planning_mcp, "snapshot_id", "")) == snapshot.snapshot_id:
        return planning_mcp
    fork = getattr(planning_mcp, "fork_for_snapshot", None)
    if not callable(fork):
        raise ValueError(
            "planning MCP cannot fork read-only context for an event-derived snapshot"
        )
    derived = fork(snapshot=snapshot)
    if inspect.isawaitable(derived):
        raise ValueError("planning MCP fork_for_snapshot must be synchronous")
    if derived is None or not callable(getattr(derived, "invoke", None)):
        raise ValueError("planning MCP fork returned an invalid context")
    if str(getattr(derived, "source_plan_hash", "")) != str(
        getattr(planning_mcp, "source_plan_hash", "")
    ):
        raise ValueError("planning MCP fork changed source_plan_hash")
    if str(getattr(derived, "snapshot_id", "")) != snapshot.snapshot_id:
        raise ValueError("planning MCP fork did not bind the derived snapshot")
    derived_scenario = str(
        getattr(
            derived,
            "canonical_scenario_id",
            getattr(derived, "scenario_id", ""),
        )
    )
    if derived_scenario != snapshot.scenario_id:
        raise ValueError("planning MCP fork changed scenario identity")
    return derived


def _agent_configuration(
    llm_client: Any | None,
    supplied: PromptAgentConfiguration | Mapping[str, Any] | None,
) -> PromptAgentConfiguration:
    if isinstance(supplied, PromptAgentConfiguration):
        return supplied
    if supplied is not None:
        return PromptAgentConfiguration.model_validate(supplied)
    model_id = str(
        getattr(llm_client, "model", None)
        or getattr(llm_client, "model_id", None)
        or "unconfigured"
    )
    return PromptAgentConfiguration(
        model_id=model_id,
        profile_id="resource-planning",
        profile_version="1.0.0",
        temperature=0.0,
        configuration={},
    )


def _configuration_failure_trace(
    configuration: PromptAgentConfiguration,
) -> Any:
    from pathway_agent.resource_management.agents.contracts import (
        AgentTrace as ContractTrace,
    )
    from pathway_agent.resource_management.agents.contracts import (
        AgentTraceStatus,
    )

    digest = sha256(
        canonical_json(configuration.model_dump(mode="json")).encode("utf-8")
    ).hexdigest()
    return ContractTrace(
        trace_id="trace-" + digest[:24],
        agent_id="resource_planning_graph",
        stage="configuration",
        prompt_version="resource-graph-v1",
        model_id=configuration.model_id,
        profile_id=configuration.profile_id,
        profile_version=configuration.profile_version,
        prompt_hash=digest,
        input_hash=digest,
        output_hash=None,
        configuration_hash=digest,
        attempts=1,
        correction_used=False,
        status=AgentTraceStatus.FAILED,
        validation_errors=("PROMPT_MULTI_AGENT requires an explicit llm_client",),
        latency_ms=0,
    )


def _result_status(
    pathway: CompiledPathway,
    attempt: ScheduleAttempt,
    *,
    accepted_action_count: int,
    validation_ok: bool,
) -> ResourcePlanningStatus:
    if not validation_ok:
        return ResourcePlanningStatus.AGENT_FAILURE
    if attempt.solver_status == "timeout":
        return ResourcePlanningStatus.SOLVER_TIMEOUT
    if any(
        entry.disposition
        in {
            ActivityDisposition.UNRESOLVED,
            ActivityDisposition.CONFIGURATION_BLOCKED,
        }
        for entry in attempt.entries
    ):
        return ResourcePlanningStatus.RESOURCE_CONFIGURATION_INCOMPLETE
    if any(
        activity.mapping_status == "unmapped"
        and _condition_is_executable(activity, pathway)
        for activity in pathway.activities
    ):
        return ResourcePlanningStatus.MAPPING_INCOMPLETE
    deferred = [
        entry
        for entry in attempt.entries
        if entry.disposition == ActivityDisposition.DEFERRED
    ]
    scheduled = [
        entry
        for entry in attempt.entries
        if entry.disposition
        in {
            ActivityDisposition.CONFIRMED,
            ActivityDisposition.PROVISIONAL,
            ActivityDisposition.ESTIMATED,
        }
    ]
    if deferred:
        if scheduled:
            return ResourcePlanningStatus.PARTIALLY_SCHEDULED
        if accepted_action_count >= AuthorizedCapacityActionExecutor.max_rounds:
            return ResourcePlanningStatus.UNSCHEDULABLE_UNDER_FROZEN_PLAN
        return ResourcePlanningStatus.DEFERRED_AWAITING_CAPACITY
    if any(
        entry.disposition == ActivityDisposition.INACTIVE_CONDITIONAL
        for entry in attempt.entries
    ):
        return ResourcePlanningStatus.COMPLETED_WITH_CONDITIONALS
    return ResourcePlanningStatus.COMPLETED


def _capacity_only(certificate: Any) -> bool:
    allowed = {
        "capacity_shortfall",
        "candidate_unavailable",
        "global_infeasibility",
    }
    return bool(certificate.conflicts) and all(
        conflict.conflict_type in allowed and bool(conflict.resource_ids)
        for conflict in certificate.conflicts
    )


def _condition_is_executable(activity: Any, pathway: CompiledPathway) -> bool:
    if activity.activation_status != "conditional":
        return True
    state = next(
        (
            condition.state.value
            for condition in pathway.conditions
            if condition.condition_id == activity.condition_id
        ),
        "inactive",
    )
    return state == "activated"


def _run_id(
    plan_hash: str,
    snapshot_id: str,
    idempotency_key: str,
    random_seed: int,
    configuration_hash: str,
) -> str:
    return (
        "resource-run:"
        + sha256(
            (
                f"{plan_hash}|{snapshot_id}|{idempotency_key}|{random_seed}|"
                f"{configuration_hash}"
            ).encode()
        ).hexdigest()[:24]
    )


def _handoff_value(value: Any, key: str) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def _handoff_activities(
    handoff: Any,
    *,
    validate: bool = True,
) -> tuple[Mapping[str, Any], ...]:
    if validate:
        method = getattr(handoff, "validate", None)
        if callable(method):
            method()
    if isinstance(handoff, Mapping):
        raw = handoff
    elif isinstance(handoff, BaseModel):
        raw = handoff.model_dump(mode="python")
    elif hasattr(handoff, "to_dict"):
        raw = handoff.to_dict()
    elif hasattr(handoff, "__dataclass_fields__"):
        from dataclasses import asdict

        raw = asdict(handoff)
    else:
        if validate:
            raise TypeError("unsupported clinical handoff")
        return ()
    values = raw.get("activities") or ()
    if isinstance(values, Mapping):
        values = values.values()
    return tuple(
        item
        if isinstance(item, Mapping)
        else item.model_dump(mode="python")
        if isinstance(item, BaseModel)
        else item.to_dict()
        if hasattr(item, "to_dict")
        else {}
        for item in values
    )


def _priority_class(priority: int) -> str:
    if priority <= 1:
        return "critical"
    if priority <= 2:
        return "urgent"
    return "routine"


def _safe_anchor(value: Any, provided: datetime | None) -> datetime:
    if provided is not None:
        try:
            return _aware_utc(provided)
        except ValueError:
            pass
    raw = _handoff_value(value, "planning_anchor")
    if isinstance(raw, datetime):
        try:
            return _aware_utc(raw)
        except ValueError:
            pass
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw)
            return _aware_utc(parsed)
        except ValueError:
            pass
    return datetime(1970, 1, 1, tzinfo=UTC)


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("planning_anchor must be timezone-aware")
    return value.astimezone(UTC)
