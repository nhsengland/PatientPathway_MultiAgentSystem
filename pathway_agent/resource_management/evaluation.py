"""Executable resource-planning evaluation and ablation workflows."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from enum import Enum
from hashlib import sha256
from time import perf_counter_ns
from typing import Any

from pydantic import Field, model_validator

from pathway_agent.resource_management.api import generate_resource_plan
from pathway_agent.resource_management.domain.evaluators import BedFlowCoordination
from pathway_agent.resource_management.domain.models import (
    ActivityDisposition,
    CompiledPathway,
    OperationalDurationDecision,
    ProposalOption,
    ResourceKind,
    ResourceMappingRule,
    ResourcePlanningMode,
    ResourcePlanningResult,
    ResourcePlanningStatus,
    ResourceProposal,
    ResourceRequirement,
    ResourceSnapshot,
    ScheduleBackend,
    StrictModel,
    canonical_json,
    content_hash,
)
from pathway_agent.resource_management.domain.scheduler import GlobalScheduleSolver
from pathway_agent.resource_management.graph.builder import ResourceGraphDependencies


class AblationMode(str, Enum):
    """The four fixed systems used by the resource-planning evaluation."""

    DETERMINISTIC_SOLVER_BASELINE = "deterministic_solver_baseline"
    PROMPT_DOMAIN_AGENTS = "prompt_domain_agents"
    FULL_NO_SITE_MANAGER = "full_multiagent_no_site_manager"
    FULL = "full_multiagent"


ABLATION_MODES: tuple[AblationMode, ...] = tuple(AblationMode)


class DurationAblationMode(str, Enum):
    CLINICAL_ONLY = "clinical_only"
    RESOURCE_ONLY = "resource_only"
    CLINICAL_PLUS_MCP = "clinical_plus_mcp"


DURATION_ABLATION_MODES: tuple[DurationAblationMode, ...] = tuple(DurationAblationMode)


class EvaluationMetrics(StrictModel):
    feasible: bool
    full_journey_complete: bool
    executable_activity_count: int = Field(ge=0)
    scheduled_activity_count: int = Field(ge=0)
    activity_feasibility_rate: float = Field(ge=0.0, le=1.0)
    conflict_count: int = Field(ge=0)
    capacity_shortfall: int = Field(ge=0)
    deadline_breach_count: int = Field(ge=0)
    deadline_breach_minutes: int = Field(ge=0)
    clinical_readiness_wait_minutes: int = Field(ge=0)
    resource_queue_wait_minutes: int = Field(ge=0)
    result_turnaround_minutes: int = Field(ge=0)
    expected_wait_p50_minutes: int = Field(ge=0)
    expected_wait_p90_minutes: int = Field(ge=0)
    length_of_stay_minutes: int = Field(ge=0)
    transfer_count: int = Field(ge=0)
    allocated_slot_units: int = Field(ge=0)
    available_slot_units: int = Field(ge=0)
    input_snapshot_utilisation_rate: float = Field(ge=0.0)
    utilisation_by_resource_kind: dict[str, float]
    site_manager_action_count: int = Field(ge=0)
    schedule_churn_count: int = Field(ge=0)
    hard_constraint_violation_count: int = Field(ge=0)
    unresolved_duration_rate: float = Field(ge=0.0, le=1.0)
    prompt_agent_call_count: int = Field(ge=0)
    mcp_call_count: int = Field(ge=0)
    prompt_latency_ms: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    runtime_ms: int = Field(ge=0)


class EvaluationRunTrace(StrictModel):
    evaluation_run_id: str
    ablation_mode: AblationMode
    clinical_plan_hash: str
    scenario_id: str
    snapshot_id: str
    snapshot_content_hash: str
    random_seed: int
    domain_agents_enabled: bool
    duration_agents_enabled: bool
    global_optimizer_enabled: bool
    site_manager_enabled: bool
    result_status: ResourcePlanningStatus
    solver_backend: ScheduleBackend
    solver_status: str
    objective_vector: tuple[int, int, int, int, int]
    result_content_hash: str
    determinism_verified: bool
    repeat_content_hash: str | None = None
    determinism_check_runtime_ms: int = Field(default=0, ge=0)
    metrics: EvaluationMetrics


class FixedArtifactReplayVerification(StrictModel):
    """Byte-level replay result for one immutable set of solver inputs."""

    replay_count: int = Field(ge=2)
    byte_stable: bool
    canonical_payload_hashes: tuple[str, ...]


class RepeatedRunVariance(StrictModel):
    """Population variance across repeated end-to-end runs of one ablation."""

    ablation_mode: AblationMode
    run_count: int = Field(ge=1)
    unique_result_content_hash_count: int = Field(ge=1)
    unique_solver_payload_count: int = Field(ge=1)
    runtime_mean_ms: float = Field(ge=0.0)
    runtime_variance_ms2: float = Field(ge=0.0)
    prompt_latency_mean_ms: float = Field(ge=0.0)
    prompt_latency_variance_ms2: float = Field(ge=0.0)
    activity_feasibility_rate_mean: float = Field(ge=0.0, le=1.0)
    activity_feasibility_rate_variance: float = Field(ge=0.0)
    hard_constraint_violation_mean: float = Field(ge=0.0)
    hard_constraint_violation_variance: float = Field(ge=0.0)
    input_tokens_mean: float | None = Field(default=None, ge=0.0)
    input_tokens_variance: float | None = Field(default=None, ge=0.0)
    output_tokens_mean: float | None = Field(default=None, ge=0.0)
    output_tokens_variance: float | None = Field(default=None, ge=0.0)


class DurationEvaluationMetrics(StrictModel):
    sample_count: int = Field(ge=0)
    resolved_count: int = Field(ge=0)
    mean_absolute_error_minutes: float | None = Field(default=None, ge=0.0)
    median_absolute_error_minutes: float | None = Field(default=None, ge=0.0)
    unresolved_rate: float = Field(ge=0.0, le=1.0)
    rationale_evidence_correctness_rate: float = Field(ge=0.0, le=1.0)
    wait_capacity_contamination_rate: float = Field(ge=0.0, le=1.0)


class DurationAblationRunResult(StrictModel):
    mode: DurationAblationMode
    resource_plan: ResourcePlanningResult
    metrics: DurationEvaluationMetrics


class DurationAblationSuiteResult(StrictModel):
    clinical_plan_hash: str
    runs: tuple[DurationAblationRunResult, ...]

    @model_validator(mode="after")
    def contains_fixed_duration_modes(self) -> DurationAblationSuiteResult:
        if tuple(run.mode for run in self.runs) != DURATION_ABLATION_MODES:
            raise ValueError("duration ablation suite has a non-canonical mode order")
        return self


def evaluate_duration_decisions(
    decisions: Sequence[OperationalDurationDecision],
    *,
    gold_minutes_per_occurrence: Mapping[str, int],
    evidence_roles: Mapping[str, str],
) -> DurationEvaluationMetrics:
    """Score per-occurrence decisions without flattening recurrence."""

    selected = tuple(
        decision
        for decision in decisions
        if decision.activity_id in gold_minutes_per_occurrence
    )

    errors = sorted(
        abs(
            int(decision.unconstrained_minutes_per_occurrence)
            - int(gold_minutes_per_occurrence[decision.activity_id])
        )
        for decision in selected
        if decision.unconstrained_minutes_per_occurrence is not None
    )
    incorrect = 0
    contaminated = 0
    for decision in selected:
        roles = [
            evidence_roles.get(evidence_id) for evidence_id in decision.evidence_ids
        ]
        has_contamination = any(
            role is not None and role != "intrinsic_service_reference" for role in roles
        )
        if (
            not decision.rationale.strip()
            or any(role is None for role in roles)
            or has_contamination
        ):
            incorrect += 1
        if has_contamination:
            contaminated += 1
    count = len(selected)
    resolved = len(errors)
    median = None
    if errors:
        midpoint = len(errors) // 2
        median = (
            float(errors[midpoint])
            if len(errors) % 2
            else (errors[midpoint - 1] + errors[midpoint]) / 2
        )
    return DurationEvaluationMetrics(
        sample_count=count,
        resolved_count=resolved,
        mean_absolute_error_minutes=(sum(errors) / len(errors) if errors else None),
        median_absolute_error_minutes=median,
        unresolved_rate=((count - resolved) / count if count else 0.0),
        rationale_evidence_correctness_rate=(
            (count - incorrect) / count if count else 1.0
        ),
        wait_capacity_contamination_rate=(contaminated / count if count else 0.0),
    )


def run_duration_ablation_suite(
    handoff: Any,
    *,
    snapshot: ResourceSnapshot,
    mapping_rules: Sequence[ResourceMappingRule | Mapping[str, Any]],
    llm_client: Any,
    planning_mcp_factory: Callable[[], Any],
    gold_minutes_per_occurrence: Mapping[str, int],
    evidence_roles: Mapping[str, str],
    idempotency_key: str,
    planning_anchor: datetime | None = None,
    random_seed: int = 42,
) -> DurationAblationSuiteResult:
    """Run clinical-only, resource-only, and fused duration comparisons."""

    runs: list[DurationAblationRunResult] = []
    for mode in DURATION_ABLATION_MODES:
        planning_mcp = planning_mcp_factory()
        clinical_only = mode == DurationAblationMode.CLINICAL_ONLY
        result = generate_resource_plan(
            handoff,
            scenario_id=snapshot.scenario_id,
            snapshot=snapshot,
            idempotency_key=f"{idempotency_key}:{mode.value}",
            planning_anchor=_planning_anchor(handoff, planning_anchor),
            random_seed=random_seed,
            mode=ResourcePlanningMode.PROMPT_MULTI_AGENT,
            use_llm=True,
            llm_client=llm_client,
            enable_duration_agents=not clinical_only,
            duration_evidence_mode=mode.value,
            dependencies=ResourceGraphDependencies(
                llm_client=llm_client,
                planning_mcp_factory=(
                    lambda *args, service=planning_mcp, **kwargs: service
                ),
            ),
        )
        runs.append(
            DurationAblationRunResult(
                mode=mode,
                resource_plan=result,
                metrics=evaluate_duration_decisions(
                    result.duration_decisions,
                    gold_minutes_per_occurrence=(gold_minutes_per_occurrence),
                    evidence_roles=evidence_roles,
                ),
            )
        )
    return DurationAblationSuiteResult(
        clinical_plan_hash=(
            runs[0].resource_plan.clinical_plan_hash if runs else "unavailable"
        ),
        runs=tuple(runs),
    )


class AblationRunResult(StrictModel):
    trace: EvaluationRunTrace
    resource_plan: ResourcePlanningResult


def verify_fixed_agent_artifact_solver_replay(
    pathway: CompiledPathway,
    *,
    snapshot: ResourceSnapshot,
    proposals: Sequence[ResourceProposal],
    random_seed: int = 42,
    replay_count: int = 3,
) -> FixedArtifactReplayVerification:
    """Replay only the solver with immutable prompt-agent artifacts.

    No LLM or MCP call occurs here. The compiled pathway, snapshot and typed
    proposals are treated as the fixed artifacts whose deterministic replay is
    required for the research contract.
    """

    if replay_count < 2:
        raise ValueError("replay_count must be at least 2")
    payload_hashes: list[str] = []
    for _ in range(replay_count):
        attempt = GlobalScheduleSolver(
            random_seed=random_seed,
            prefer_cp_sat=True,
        ).schedule(pathway, snapshot, tuple(proposals))
        payload = canonical_json(
            attempt.model_dump(mode="json", exclude={"solve_time_ms"})
        )
        payload_hashes.append(sha256(payload.encode("utf-8")).hexdigest())
    return FixedArtifactReplayVerification(
        replay_count=replay_count,
        byte_stable=len(set(payload_hashes)) == 1,
        canonical_payload_hashes=tuple(payload_hashes),
    )


def summarise_repeated_run_variance(
    runs: Sequence[AblationRunResult],
) -> RepeatedRunVariance:
    """Summarise repeated-run variance without hiding missing token usage."""

    if not runs:
        raise ValueError("at least one ablation run is required")
    modes = {run.trace.ablation_mode for run in runs}
    if len(modes) != 1:
        raise ValueError(
            "variance summary requires runs from exactly one ablation mode"
        )
    metrics = tuple(run.trace.metrics for run in runs)
    runtime_mean, runtime_variance = _mean_and_population_variance(
        [float(item.runtime_ms) for item in metrics]
    )
    latency_mean, latency_variance = _mean_and_population_variance(
        [float(item.prompt_latency_ms) for item in metrics]
    )
    feasibility_mean, feasibility_variance = _mean_and_population_variance(
        [item.activity_feasibility_rate for item in metrics]
    )
    violation_mean, violation_variance = _mean_and_population_variance(
        [float(item.hard_constraint_violation_count) for item in metrics]
    )
    input_token_values = [
        float(item.input_tokens) for item in metrics if item.input_tokens is not None
    ]
    output_token_values = [
        float(item.output_tokens) for item in metrics if item.output_tokens is not None
    ]
    input_token_stats = (
        _mean_and_population_variance(input_token_values)
        if len(input_token_values) == len(metrics)
        else (None, None)
    )
    output_token_stats = (
        _mean_and_population_variance(output_token_values)
        if len(output_token_values) == len(metrics)
        else (None, None)
    )
    return RepeatedRunVariance(
        ablation_mode=next(iter(modes)),
        run_count=len(runs),
        unique_result_content_hash_count=len(
            {run.trace.result_content_hash for run in runs}
        ),
        unique_solver_payload_count=len(
            {_solver_replay_payload(run.resource_plan) for run in runs}
        ),
        runtime_mean_ms=runtime_mean,
        runtime_variance_ms2=runtime_variance,
        prompt_latency_mean_ms=latency_mean,
        prompt_latency_variance_ms2=latency_variance,
        activity_feasibility_rate_mean=feasibility_mean,
        activity_feasibility_rate_variance=feasibility_variance,
        hard_constraint_violation_mean=violation_mean,
        hard_constraint_violation_variance=violation_variance,
        input_tokens_mean=input_token_stats[0],
        input_tokens_variance=input_token_stats[1],
        output_tokens_mean=output_token_stats[0],
        output_tokens_variance=output_token_stats[1],
    )


class AblationSuiteResult(StrictModel):
    clinical_plan_hash: str
    scenario_id: str
    snapshot_id: str
    random_seed: int
    runs: tuple[AblationRunResult, ...]
    suite_content_hash: str

    @model_validator(mode="after")
    def contains_the_fixed_four_modes(self) -> AblationSuiteResult:
        modes = tuple(run.trace.ablation_mode for run in self.runs)
        if modes != ABLATION_MODES:
            raise ValueError(
                "ablation suite must contain each fixed mode in canonical order"
            )
        return self


def run_ablation(
    handoff: Any,
    *,
    snapshot: ResourceSnapshot,
    mapping_rules: Sequence[ResourceMappingRule | Mapping[str, Any]] = (),
    mode: AblationMode | str,
    idempotency_key: str,
    planning_anchor: datetime | None = None,
    random_seed: int = 42,
    previous_result: ResourcePlanningResult | None = None,
    verify_determinism: bool = True,
    llm_client: Any | None = None,
    planning_mcp: Any | None = None,
) -> AblationRunResult:
    """Run one real graph configuration and calculate its research trace."""

    selected_mode = AblationMode(mode)
    mode_key = f"{idempotency_key}:{selected_mode.value}"
    options = _graph_options(
        selected_mode,
    )
    started = perf_counter_ns()
    result = generate_resource_plan(
        handoff,
        scenario_id=snapshot.scenario_id,
        snapshot=snapshot,
        idempotency_key=mode_key,
        planning_anchor=_planning_anchor(handoff, planning_anchor),
        random_seed=random_seed,
        previous_result=previous_result,
        llm_client=llm_client,
        dependencies=_evaluation_dependencies(llm_client, planning_mcp),
        **options,
    )
    runtime_ms = _elapsed_ms(started)
    result_digest = content_hash(result)

    repeat_digest: str | None = None
    repeat_runtime_ms = 0
    deterministic = False
    if verify_determinism:
        repeat_started = perf_counter_ns()
        repeated = generate_resource_plan(
            handoff,
            scenario_id=snapshot.scenario_id,
            snapshot=snapshot,
            idempotency_key=mode_key,
            planning_anchor=_planning_anchor(handoff, planning_anchor),
            random_seed=random_seed,
            previous_result=previous_result,
            llm_client=llm_client,
            dependencies=_evaluation_dependencies(llm_client, planning_mcp),
            **options,
        )
        repeat_runtime_ms = _elapsed_ms(repeat_started)
        repeat_digest = content_hash(repeated)
        deterministic = _solver_replay_payload(result) == (
            _solver_replay_payload(repeated)
        )

    metrics = _metrics(
        result,
        snapshot,
        runtime_ms=runtime_ms,
        previous_result=previous_result,
    )
    flags = _component_flags(selected_mode)
    trace = EvaluationRunTrace(
        evaluation_run_id=_evaluation_run_id(
            result.clinical_plan_hash,
            snapshot.snapshot_id,
            selected_mode,
            random_seed,
        ),
        ablation_mode=selected_mode,
        clinical_plan_hash=result.clinical_plan_hash,
        scenario_id=result.scenario_id,
        snapshot_id=result.snapshot_id,
        snapshot_content_hash=snapshot.content_hash,
        random_seed=random_seed,
        domain_agents_enabled=flags["domain_agents"],
        duration_agents_enabled=flags["duration_agents"],
        global_optimizer_enabled=flags["global_optimizer"],
        site_manager_enabled=flags["site_manager"],
        result_status=result.status,
        solver_backend=result.solver_backend,
        solver_status=result.solver_status,
        objective_vector=result.objective_vector,
        result_content_hash=result_digest,
        determinism_verified=deterministic,
        repeat_content_hash=repeat_digest,
        determinism_check_runtime_ms=repeat_runtime_ms,
        metrics=metrics,
    )
    return AblationRunResult(trace=trace, resource_plan=result)


def run_ablation_suite(
    handoff: Any,
    *,
    snapshot: ResourceSnapshot,
    mapping_rules: Sequence[ResourceMappingRule | Mapping[str, Any]] = (),
    idempotency_key: str,
    planning_anchor: datetime | None = None,
    random_seed: int = 42,
    previous_result: ResourcePlanningResult | None = None,
    verify_determinism: bool = True,
    llm_client: Any | None = None,
    planning_mcp: Any | None = None,
) -> AblationSuiteResult:
    """Run the canonical four-system comparison in a stable order."""

    runs = tuple(
        run_ablation(
            handoff,
            snapshot=snapshot,
            mapping_rules=mapping_rules,
            mode=mode,
            idempotency_key=idempotency_key,
            planning_anchor=planning_anchor,
            random_seed=random_seed,
            previous_result=previous_result,
            verify_determinism=verify_determinism,
            llm_client=llm_client,
            planning_mcp=planning_mcp,
        )
        for mode in ABLATION_MODES
    )
    clinical_hash = runs[0].resource_plan.clinical_plan_hash
    suite_digest = sha256(
        canonical_json(
            {
                "clinical_plan_hash": clinical_hash,
                "snapshot_content_hash": snapshot.content_hash,
                "random_seed": random_seed,
                "runs": [
                    {
                        "mode": run.trace.ablation_mode.value,
                        "result_content_hash": run.trace.result_content_hash,
                        "determinism_verified": (run.trace.determinism_verified),
                    }
                    for run in runs
                ],
            }
        ).encode("utf-8")
    ).hexdigest()
    return AblationSuiteResult(
        clinical_plan_hash=clinical_hash,
        scenario_id=snapshot.scenario_id,
        snapshot_id=snapshot.snapshot_id,
        random_seed=random_seed,
        runs=runs,
        suite_content_hash=suite_digest,
    )


def _graph_options(mode: AblationMode) -> dict[str, Any]:
    baseline = mode == AblationMode.DETERMINISTIC_SOLVER_BASELINE
    return {
        "mode": (
            ResourcePlanningMode.DETERMINISTIC_BASELINE
            if baseline
            else ResourcePlanningMode.PROMPT_MULTI_AGENT
        ),
        "use_llm": not baseline,
        "enable_duration_agents": mode
        in {
            AblationMode.FULL_NO_SITE_MANAGER,
            AblationMode.FULL,
        },
        "enable_domain_agents": not baseline,
        "enable_site_manager_agent": mode == AblationMode.FULL,
        "enable_explanation_agent": mode
        in {
            AblationMode.FULL_NO_SITE_MANAGER,
            AblationMode.FULL,
        },
    }


def _evaluation_dependencies(
    llm_client: Any | None, planning_mcp: Any | None
) -> ResourceGraphDependencies:
    if planning_mcp is None:
        return ResourceGraphDependencies(llm_client=llm_client)
    return ResourceGraphDependencies(
        llm_client=llm_client,
        planning_mcp_factory=lambda *args, **kwargs: planning_mcp,
    )


def _planning_anchor(handoff: Any, provided: datetime | None) -> datetime:
    if provided is not None:
        return provided
    value = (
        handoff.get("planning_anchor")
        if isinstance(handoff, Mapping)
        else handoff.planning_anchor
    )
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


def _component_flags(mode: AblationMode) -> dict[str, bool]:
    return {
        "domain_agents": mode
        in {
            AblationMode.PROMPT_DOMAIN_AGENTS,
            AblationMode.FULL_NO_SITE_MANAGER,
            AblationMode.FULL,
        },
        "duration_agents": mode
        in {
            AblationMode.FULL_NO_SITE_MANAGER,
            AblationMode.FULL,
        },
        "global_optimizer": True,
        "site_manager": mode == AblationMode.FULL,
    }


class _DisabledSiteManager:
    """Zero-round implementation used only by controlled ablations."""

    max_rounds = 0


class _DirectRequirementCoordinator:
    """Typed resource enumeration baseline without domain-Agent reasoning."""

    agent_id = "direct_requirement_coordinator_baseline"

    def coordinate(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
    ) -> BedFlowCoordination:
        capacity = snapshot.capacity_index()
        proposals: list[ResourceProposal] = []
        for activity in pathway.activities:
            if activity.mapping_status != "mapped":
                continue
            for requirement in activity.requirements:
                options = self._options(
                    activity.earliest_start,
                    requirement,
                    snapshot,
                    capacity,
                )
                proposals.append(
                    ResourceProposal(
                        proposal_id=_proposal_id(
                            activity.activity_id,
                            requirement.requirement_id,
                            snapshot.snapshot_id,
                        ),
                        activity_id=activity.activity_id,
                        agent_id=self.agent_id,
                        options=options,
                        hard_failures=(
                            (
                                "no direct resource candidate satisfies the "
                                "typed requirement"
                            ),
                        )
                        if requirement.hard and not options
                        else (),
                    )
                )
        return BedFlowCoordination(proposals=tuple(proposals), ward_bids=())

    @staticmethod
    def _options(
        earliest_start: datetime,
        requirement: ResourceRequirement,
        snapshot: ResourceSnapshot,
        capacity: Mapping[tuple[str, int], int],
    ) -> tuple[ProposalOption, ...]:
        slot_seconds = snapshot.slot_minutes * 60
        earliest_slot = max(
            0,
            math.ceil(
                (earliest_start - snapshot.horizon_start_utc).total_seconds()
                / slot_seconds
            ),
        )
        duration_slots = max(
            1,
            math.ceil(requirement.duration_minutes / snapshot.slot_minutes),
        )
        explicit_candidates = set(requirement.candidate_resource_ids)
        candidates = [
            resource
            for resource in snapshot.resources
            if resource.active
            and resource.resource_kind == requirement.resource_kind
            and (not explicit_candidates or resource.resource_id in explicit_candidates)
            and requirement.required_capabilities.issubset(resource.capabilities)
            and not (requirement.forbidden_capabilities & resource.capabilities)
        ]
        options: list[ProposalOption] = []
        for resource in sorted(
            candidates,
            key=lambda item: (
                not requirement.preferred_capabilities.issubset(item.capabilities),
                item.resource_id,
            ),
        ):
            slot = _first_available_slot(
                resource.resource_id,
                quantity=requirement.quantity,
                duration_slots=duration_slots,
                earliest_slot=earliest_slot,
                snapshot=snapshot,
                capacity=capacity,
            )
            if slot is None:
                continue
            wait = max(0, slot - earliest_slot) * snapshot.slot_minutes
            options.append(
                ProposalOption(
                    requirement_id=requirement.requirement_id,
                    resource_id=resource.resource_id,
                    earliest_available_slot=slot,
                    wait_p50_minutes=wait,
                    wait_p90_minutes=wait,
                    capacity_proof=(
                        f"{requirement.quantity} unit(s) available for "
                        f"{duration_slots} slot(s) from {slot}"
                    ),
                    valid_until_snapshot_id=snapshot.snapshot_id,
                )
            )
        return tuple(options)


def _first_available_slot(
    resource_id: str,
    *,
    quantity: int,
    duration_slots: int,
    earliest_slot: int,
    snapshot: ResourceSnapshot,
    capacity: Mapping[tuple[str, int], int],
) -> int | None:
    for start in range(
        earliest_slot,
        snapshot.horizon_slots - duration_slots + 1,
    ):
        if all(
            capacity.get((resource_id, slot), 0) >= quantity
            for slot in range(start, start + duration_slots)
        ):
            return start
    return None


def _metrics(
    result: ResourcePlanningResult,
    snapshot: ResourceSnapshot,
    *,
    runtime_ms: int,
    previous_result: ResourcePlanningResult | None,
) -> EvaluationMetrics:
    scheduled_dispositions = {
        ActivityDisposition.CONFIRMED,
        ActivityDisposition.PROVISIONAL,
        ActivityDisposition.ESTIMATED,
    }
    excluded_dispositions = {
        ActivityDisposition.INACTIVE_CONDITIONAL,
        ActivityDisposition.INFORMATIONAL,
    }
    executable = tuple(
        entry
        for entry in result.entries
        if entry.disposition not in excluded_dispositions
    )
    scheduled = tuple(
        entry for entry in executable if entry.disposition in scheduled_dispositions
    )
    complete_statuses = {
        ResourcePlanningStatus.COMPLETED,
        ResourcePlanningStatus.COMPLETED_WITH_CONDITIONALS,
    }
    denominator = len(executable)
    feasibility_rate = (
        len(scheduled) / denominator
        if denominator
        else (1.0 if result.entries else 0.0)
    )
    starts = [
        entry.planned_start for entry in scheduled if entry.planned_start is not None
    ]
    ends = [entry.planned_end for entry in scheduled if entry.planned_end is not None]
    length_of_stay = (
        max(
            0,
            int((max(ends) - min(starts)).total_seconds() // 60),
        )
        if starts and ends
        else 0
    )
    allocated_by_kind: dict[str, int] = {}
    resources = {resource.resource_id: resource for resource in snapshot.resources}
    allocated_total = 0
    for entry in scheduled:
        for allocation in entry.allocations:
            slot_units = (
                allocation.end_slot - allocation.start_slot
            ) * allocation.quantity
            allocated_total += slot_units
            resource = resources.get(allocation.resource_id)
            kind = (
                resource.resource_kind.value
                if resource is not None
                else ResourceKind.OTHER.value
            )
            allocated_by_kind[kind] = allocated_by_kind.get(kind, 0) + slot_units
    capacity = snapshot.capacity_index()
    available_by_kind: dict[str, int] = {}
    for (resource_id, _slot), quantity in capacity.items():
        resource = resources.get(resource_id)
        if resource is None:
            continue
        kind = resource.resource_kind.value
        available_by_kind[kind] = available_by_kind.get(kind, 0) + max(0, quantity)
    available_total = sum(available_by_kind.values())
    utilisation = {
        kind: (allocated_by_kind.get(kind, 0) / available if available else 0.0)
        for kind, available in sorted(available_by_kind.items())
    }
    certificate = result.conflict_certificate
    token_pairs = [
        (trace.input_tokens, trace.output_tokens) for trace in result.agent_traces
    ]
    tokens_available = bool(token_pairs) and all(
        input_tokens is not None and output_tokens is not None
        for input_tokens, output_tokens in token_pairs
    )
    return EvaluationMetrics(
        feasible=result.status in complete_statuses,
        full_journey_complete=(
            result.status in complete_statuses and len(scheduled) == len(executable)
        ),
        executable_activity_count=len(executable),
        scheduled_activity_count=len(scheduled),
        activity_feasibility_rate=feasibility_rate,
        conflict_count=(len(certificate.conflicts) if certificate is not None else 0),
        capacity_shortfall=(
            certificate.capacity_shortfall if certificate is not None else 0
        ),
        deadline_breach_count=sum(
            entry.deadline_breach_minutes > 0 for entry in scheduled
        ),
        deadline_breach_minutes=sum(
            entry.deadline_breach_minutes for entry in scheduled
        ),
        clinical_readiness_wait_minutes=sum(
            entry.clinical_readiness_wait_minutes for entry in scheduled
        ),
        resource_queue_wait_minutes=sum(
            entry.resource_queue_wait_minutes for entry in scheduled
        ),
        result_turnaround_minutes=sum(
            entry.result_turnaround_minutes for entry in scheduled
        ),
        expected_wait_p50_minutes=sum(entry.wait_p50_minutes for entry in scheduled),
        expected_wait_p90_minutes=sum(entry.wait_p90_minutes for entry in scheduled),
        length_of_stay_minutes=length_of_stay,
        transfer_count=sum(
            segment.transfer_required for segment in result.patient_journey
        ),
        allocated_slot_units=allocated_total,
        available_slot_units=available_total,
        input_snapshot_utilisation_rate=(
            allocated_total / available_total if available_total else 0.0
        ),
        utilisation_by_resource_kind=utilisation,
        site_manager_action_count=len(result.site_manager_actions),
        schedule_churn_count=_schedule_churn(
            result,
            previous_result=previous_result,
        ),
        hard_constraint_violation_count=(
            len(result.warnings) if result.solver_status != "not_run" else 0
        ),
        unresolved_duration_rate=(
            sum(
                decision.unconstrained_minutes_per_occurrence is None
                for decision in result.duration_decisions
            )
            / len(result.duration_decisions)
            if result.duration_decisions
            else 0.0
        ),
        prompt_agent_call_count=len(result.agent_traces),
        mcp_call_count=len(result.mcp_calls),
        prompt_latency_ms=sum(trace.latency_ms for trace in result.agent_traces),
        input_tokens=(
            sum(
                int(input_tokens)
                for input_tokens, _ in token_pairs
                if input_tokens is not None
            )
            if tokens_available
            else None
        ),
        output_tokens=(
            sum(
                int(output_tokens)
                for _, output_tokens in token_pairs
                if output_tokens is not None
            )
            if tokens_available
            else None
        ),
        runtime_ms=runtime_ms,
    )


def _schedule_churn(
    result: ResourcePlanningResult,
    *,
    previous_result: ResourcePlanningResult | None,
) -> int:
    if previous_result is None:
        return 0

    def signatures(plan: ResourcePlanningResult) -> dict[str, tuple[Any, ...]]:
        return {
            entry.activity_id: (
                entry.disposition.value,
                entry.start_slot,
                entry.end_slot,
                tuple(
                    sorted(
                        (
                            allocation.requirement_id,
                            allocation.resource_id,
                            allocation.start_slot,
                            allocation.end_slot,
                            allocation.quantity,
                        )
                        for allocation in entry.allocations
                    )
                ),
            )
            for entry in plan.entries
        }

    before = signatures(previous_result)
    after = signatures(result)
    return sum(
        before.get(activity_id) != after.get(activity_id)
        for activity_id in set(before) | set(after)
    )


def _proposal_id(*parts: str) -> str:
    return (
        "proposal:baseline:" + sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]
    )


def _solver_replay_payload(result: ResourcePlanningResult) -> str:
    """Canonical comparison that excludes live LLM latency/audit variation."""

    return canonical_json(
        {
            "clinical_plan_hash": result.clinical_plan_hash,
            "snapshot_id": result.snapshot_id,
            "duration_decisions": [
                item.model_dump(mode="json") for item in result.duration_decisions
            ],
            "domain_contributions": [
                item.model_dump(mode="json") for item in result.domain_contributions
            ],
            "solver_candidate_proposals": [
                item.model_dump(mode="json")
                for item in result.solver_candidate_proposals
            ],
            "entries": [
                item.model_dump(
                    mode="json",
                    exclude={"scheduling_rationale"},
                )
                for item in result.entries
            ],
            "site_manager_actions": [
                item.model_dump(mode="json") for item in result.site_manager_actions
            ],
            "solver_backend": result.solver_backend.value,
            "solver_status": result.solver_status,
            "objective_vector": result.objective_vector,
        }
    )


def _mean_and_population_variance(
    values: Sequence[float],
) -> tuple[float, float]:
    if not values:
        raise ValueError("variance calculation requires at least one value")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, variance


def _evaluation_run_id(
    clinical_plan_hash: str,
    snapshot_id: str,
    mode: AblationMode,
    random_seed: int,
) -> str:
    return (
        "evaluation:"
        + sha256(
            (f"{clinical_plan_hash}|{snapshot_id}|{mode.value}|{random_seed}").encode()
        ).hexdigest()[:24]
    )


def _elapsed_ms(started_ns: int) -> int:
    return max(0, (perf_counter_ns() - started_ns) // 1_000_000)
