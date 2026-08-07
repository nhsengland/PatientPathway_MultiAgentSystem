"""Strict contracts shared by resource-planning prompt agents.

The contracts in this module deliberately contain proposals and explanations
only.  Canonical resource assignments and calendar times remain owned by the
deterministic coordinator/compiler/solver boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)


class AgentContractModel(BaseModel):
    """Frozen, extra-forbidding base for durable agent artifacts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        validate_default=True,
    )


class DurationEvidenceRole(str, Enum):
    """Deterministic role assigned before duration evidence reaches an LLM."""

    INTRINSIC_SERVICE_REFERENCE = "intrinsic_service_reference"
    RESOURCE_HOLD = "resource_hold"
    RECOVERY = "recovery"
    PLACEMENT_DWELL = "placement_dwell"
    QUEUE_WAIT = "queue_wait"
    RESULT_TURNAROUND = "result_turnaround"


class DurationDecisionBasis(str, Enum):
    CLINICAL = "clinical"
    CLINICAL_PLUS_RESOURCE_REFERENCE = "clinical_plus_resource_reference"
    RESOURCE_REFERENCE = "resource_reference"


class AgentTraceStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class PromptAgentConfiguration(AgentContractModel):
    """Auditable model/profile configuration supplied by graph wiring."""

    model_id: StrictStr = Field(min_length=1)
    profile_id: StrictStr = Field(min_length=1)
    profile_version: StrictStr = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    configuration: Mapping[str, Any] = Field(default_factory=dict)


class AgentTrace(AgentContractModel):
    """Hash-only execution trace safe to persist with the planning result."""

    trace_id: StrictStr = Field(min_length=1)
    agent_id: StrictStr = Field(min_length=1)
    stage: StrictStr = Field(min_length=1)
    prompt_version: StrictStr = Field(min_length=1)
    model_id: StrictStr = Field(min_length=1)
    profile_id: StrictStr = Field(min_length=1)
    profile_version: StrictStr = Field(min_length=1)
    prompt_hash: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    input_hash: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    output_hash: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    configuration_hash: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    attempts: StrictInt = Field(ge=1, le=2)
    correction_used: StrictBool
    status: AgentTraceStatus
    validation_errors: tuple[StrictStr, ...] = ()
    latency_ms: StrictInt = Field(default=0, ge=0)
    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)


class DurationAgentDecision(AgentContractModel):
    """One prompt-agent recommendation for unconstrained execution duration."""

    activity_id: StrictStr = Field(min_length=1)
    agent_id: StrictStr = Field(min_length=1)
    unconstrained_minutes_per_occurrence: StrictInt | None = Field(default=None, ge=1)
    occurrence_count: StrictInt | None = Field(default=None, ge=1)
    basis: DurationDecisionBasis
    rationale: StrictStr = Field(min_length=1)
    evidence_ids: tuple[StrictStr, ...] = ()
    excluded_evidence_ids: tuple[StrictStr, ...] = ()
    disagreement: StrictBool = False

    @field_validator("evidence_ids", "excluded_evidence_ids")
    @classmethod
    def evidence_ids_are_unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("duration evidence IDs must be unique")
        return value

    @model_validator(mode="after")
    def evidence_sets_are_disjoint(self) -> DurationAgentDecision:
        overlap = set(self.evidence_ids) & set(self.excluded_evidence_ids)
        if overlap:
            raise ValueError(
                "included and excluded duration evidence IDs must be disjoint"
            )
        return self


class CandidateResourceOption(AgentContractModel):
    """A grounded resource option; its window is advisory, never canonical."""

    option_id: StrictStr = Field(min_length=1)
    requirement_id: StrictStr = Field(min_length=1)
    resource_id: StrictStr = Field(min_length=1)
    rank: StrictInt = Field(ge=1)
    candidate_start_slot: StrictInt | None = Field(default=None, ge=0)
    candidate_end_slot: StrictInt | None = Field(default=None, ge=1)
    rationale: StrictStr = Field(min_length=1)
    evidence_ids: tuple[StrictStr, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def candidate_window_is_ordered(self) -> CandidateResourceOption:
        if (
            self.candidate_start_slot is not None
            and self.candidate_end_slot is not None
            and self.candidate_end_slot <= self.candidate_start_slot
        ):
            raise ValueError("candidate_end_slot must be after candidate_start_slot")
        return self


class ResourceDomainContribution(AgentContractModel):
    """One domain agent's ranked, evidence-grounded solver input."""

    contribution_id: StrictStr = Field(min_length=1)
    activity_id: StrictStr = Field(min_length=1)
    requirement_id: StrictStr = Field(min_length=1)
    agent_id: StrictStr = Field(min_length=1)
    resource_kind: StrictStr = Field(min_length=1)
    options: tuple[CandidateResourceOption, ...] = ()
    hard_failures: tuple[StrictStr, ...] = ()
    professional_rationale: StrictStr = Field(min_length=1)

    @model_validator(mode="after")
    def ranked_options_are_consistent(self) -> ResourceDomainContribution:
        option_ids = [option.option_id for option in self.options]
        if len(set(option_ids)) != len(option_ids):
            raise ValueError("domain option IDs must be unique")
        ranks = [option.rank for option in self.options]
        if len(set(ranks)) != len(ranks):
            raise ValueError("domain option ranks must be unique")
        if ranks and sorted(ranks) != list(range(1, len(ranks) + 1)):
            raise ValueError("domain option ranks must be contiguous from one")
        if not self.options and not self.hard_failures:
            raise ValueError(
                "a domain contribution without options needs a hard failure"
            )
        return self


class CoordinatedRequirementChoice(AgentContractModel):
    """Coordinator selection from domain-proposed option IDs."""

    requirement_id: StrictStr = Field(min_length=1)
    contribution_id: StrictStr = Field(min_length=1)
    selected_option_id: StrictStr | None = None
    alternate_option_ids: tuple[StrictStr, ...] = ()
    rationale: StrictStr = Field(min_length=1)


class CoordinatedResourcePlan(AgentContractModel):
    """Solver-consumable choices without mutable clinical or calendar facts."""

    choices: tuple[CoordinatedRequirementChoice, ...]
    coordination_rationale: StrictStr = Field(min_length=1)


class SiteManagerDecisionKind(str, Enum):
    APPLY_AUTHORIZED_ACTION = "apply_authorized_action"
    NO_SAFE_ACTION = "no_safe_action"


class SiteManagerDecision(AgentContractModel):
    """Selection of, but never invention of, an authorised action."""

    decision: SiteManagerDecisionKind
    authorized_action_id: StrictStr | None = None
    rationale: StrictStr = Field(min_length=1)
    evidence_ids: tuple[StrictStr, ...] = ()

    @model_validator(mode="after")
    def selected_action_matches_decision(self) -> SiteManagerDecision:
        if (
            self.decision == SiteManagerDecisionKind.APPLY_AUTHORIZED_ACTION
            and self.authorized_action_id is None
        ):
            raise ValueError("applying an action requires authorized_action_id")
        if (
            self.decision == SiteManagerDecisionKind.NO_SAFE_ACTION
            and self.authorized_action_id is not None
        ):
            raise ValueError("no_safe_action cannot select an action")
        return self


class ActivitySchedulingRationale(AgentContractModel):
    """Narrative attached to an already locked solver entry."""

    activity_id: StrictStr = Field(min_length=1)
    duration_decision_id: StrictStr = Field(min_length=1)
    scheduling_rationale: StrictStr = Field(min_length=1)
    evidence_ids: tuple[StrictStr, ...] = ()


class ResourcePlanExplanation(AgentContractModel):
    """Complete set of rationales for the locked solver output."""

    activity_rationales: tuple[ActivitySchedulingRationale, ...]
    summary: StrictStr = Field(min_length=1)


OutputT = TypeVar("OutputT", bound=AgentContractModel)


@dataclass(frozen=True, slots=True)
class PromptAgentRun(Generic[OutputT]):
    """Typed successful result plus its auditable hash-only trace."""

    output: OutputT
    trace: AgentTrace


class AgentExecutionFailure(RuntimeError):
    """Fail-closed error after an initial and one correction attempt."""

    status = "AGENT_FAILURE"

    def __init__(
        self,
        *,
        agent_id: str,
        stage: str,
        errors: tuple[str, ...],
        trace: AgentTrace,
    ) -> None:
        self.agent_id = agent_id
        self.stage = stage
        self.errors = errors
        self.trace = trace
        super().__init__(
            f"AGENT_FAILURE: {agent_id} failed {stage} after "
            f"{trace.attempts} attempts: {errors[-1]}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "agent_id": self.agent_id,
            "stage": self.stage,
            "errors": list(self.errors),
            "trace": self.trace.model_dump(mode="json"),
        }
