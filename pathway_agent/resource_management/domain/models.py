"""Canonical schemas for the resource-planning domain.

The clinical layer deliberately is not imported here.  Phase 2 accepts the
frozen clinical handoff at its boundary and converts it into these operational
types.  This keeps resource replanning from being able to mutate clinical
decisions.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from enum import Enum
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RESOURCE_SCHEMA_VERSION = "7.0.0"
DEFAULT_SLOT_MINUTES = 15
DEFAULT_HORIZON_SLOTS = 7 * 24 * 60 // DEFAULT_SLOT_MINUTES


class StrictModel(BaseModel):
    """Base model used for durable Phase 2 messages and state."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        str_strip_whitespace=True,
        validate_default=True,
    )


class ResourcePlanningStatus(str, Enum):
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_CONDITIONALS = "COMPLETED_WITH_CONDITIONALS"
    PARTIALLY_SCHEDULED = "PARTIALLY_SCHEDULED"
    DEFERRED_AWAITING_CAPACITY = "DEFERRED_AWAITING_CAPACITY"
    UNSCHEDULABLE_UNDER_FROZEN_PLAN = "UNSCHEDULABLE_UNDER_FROZEN_PLAN"
    INVALID_HANDOFF = "INVALID_HANDOFF"
    SEMANTIC_VALIDATION_FAILED = "SEMANTIC_VALIDATION_FAILED"
    RESOURCE_CONFIGURATION_INCOMPLETE = "RESOURCE_CONFIGURATION_INCOMPLETE"
    RESOURCE_STATE_INCOMPATIBLE = "RESOURCE_STATE_INCOMPATIBLE"
    MAPPING_INCOMPLETE = "MAPPING_INCOMPLETE"
    SOLVER_TIMEOUT = "SOLVER_TIMEOUT"
    TRANSACTION_CONFLICT = "TRANSACTION_CONFLICT"
    AGENT_FAILURE = "AGENT_FAILURE"


class ResourcePlanningMode(str, Enum):
    """Execution modes exposed by the public Phase-2 boundary."""

    PROMPT_MULTI_AGENT = "PROMPT_MULTI_AGENT"
    DETERMINISTIC_BASELINE = "DETERMINISTIC_BASELINE"


_DURATION_PARTIAL_FAILURE_STATUSES = frozenset(
    {
        ResourcePlanningStatus.INVALID_HANDOFF,
        ResourcePlanningStatus.SEMANTIC_VALIDATION_FAILED,
        ResourcePlanningStatus.RESOURCE_CONFIGURATION_INCOMPLETE,
        ResourcePlanningStatus.RESOURCE_STATE_INCOMPATIBLE,
        ResourcePlanningStatus.TRANSACTION_CONFLICT,
        ResourcePlanningStatus.AGENT_FAILURE,
    }
)


class DurationDecisionBasis(str, Enum):
    CLINICAL = "clinical"
    CLINICAL_PLUS_RESOURCE_REFERENCE = "clinical_plus_resource_reference"
    RESOURCE_REFERENCE = "resource_reference"


class DurationEvidenceRole(str, Enum):
    """Semantic role assigned deterministically before evidence reaches an LLM."""

    INTRINSIC_SERVICE_REFERENCE = "intrinsic_service_reference"
    RESOURCE_HOLD = "resource_hold"
    RECOVERY = "recovery"
    PLACEMENT_DWELL = "placement_dwell"
    QUEUE_WAIT = "queue_wait"
    RESULT_TURNAROUND = "result_turnaround"


class ActivityDisposition(str, Enum):
    CONFIRMED = "confirmed"
    PROVISIONAL = "provisional"
    ESTIMATED = "estimated"
    DEFERRED = "deferred"
    INACTIVE_CONDITIONAL = "inactive_conditional"
    INFORMATIONAL = "informational"
    NOT_APPLICABLE = "not_applicable"
    UNRESOLVED = "unresolved"
    UNMAPPED = "unmapped"
    CONFIGURATION_BLOCKED = "configuration_blocked"


class ConditionState(str, Enum):
    INACTIVE = "inactive"
    ACTIVATED = "activated"
    EXPIRED = "expired"


class ResourceKind(str, Enum):
    WARD_BED = "ward_bed"
    CRITICAL_CARE_BED = "critical_care_bed"
    THEATRE = "theatre"
    PACU_BAY = "pacu_bay"
    IMAGING = "imaging"
    LABORATORY = "laboratory"
    WORKFORCE = "workforce"
    MONITORING = "monitoring"
    PHARMACY = "pharmacy"
    TRANSPORT = "transport"
    OUTPATIENT = "outpatient"
    OTHER = "other"


class TemporalRelation(str, Enum):
    FINISH_TO_START = "finish_to_start"
    START_TO_START = "start_to_start"


class SiteManagerActionType(str, Enum):
    OPEN_FLEX_CAPACITY = "open_flex_capacity"
    REDEPLOY_STAFF = "redeploy_staff"
    MOVE_PORTABLE_EQUIPMENT = "move_portable_equipment"
    CONVERT_PREAUTHORISED_BAY = "convert_preauthorised_bay"
    MOVE_ANONYMOUS_CAPACITY = "move_anonymous_capacity"
    RESEQUENCE_PROVISIONAL_DEMAND = "resequence_provisional_demand"
    ACTIVATE_SURGE_ROSTER = "activate_surge_roster"


class ScheduleBackend(str, Enum):
    CP_SAT = "cp_sat"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"


class ResourceEventType(str, Enum):
    RESOURCE_OUTAGE = "resource_outage"
    CAPACITY_REDUCTION = "capacity_reduction"
    CAPACITY_RELEASE = "capacity_release"
    ALLOCATION_CANCELLED = "allocation_cancelled"


def _aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value


class ConditionSpec(StrictModel):
    condition_id: str
    source_route_id: str | None = None
    source_route_ids: tuple[str, ...] = ()
    source_need_ids: tuple[str, ...] = ()
    display_text: str
    state: ConditionState = ConditionState.INACTIVE
    activation_source: str = "simulation_event"
    activated_at: datetime | None = None

    @field_validator("activated_at")
    @classmethod
    def condition_activation_is_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _aware(value, "activated_at")
        return value

    @model_validator(mode="after")
    def activated_state_has_time_if_supplied(self) -> ConditionSpec:
        if self.state != ConditionState.ACTIVATED and self.activated_at is not None:
            raise ValueError("only an activated condition may have activated_at")
        return self


class ConditionActivationEvent(StrictModel):
    event_id: str
    condition_id: str
    activated_at: datetime
    activation_source: str = "simulation_event"
    triggers_phase_two_only: bool = True
    preserves_clinical_plan_hash: bool = True

    @field_validator("activated_at")
    @classmethod
    def activation_time_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "activated_at")

    @model_validator(mode="after")
    def phase_boundary_is_preserved(self) -> ConditionActivationEvent:
        if self.activation_source != "simulation_event":
            raise ValueError("conditions may only be activated by a simulation_event")
        if not self.triggers_phase_two_only:
            raise ValueError("condition activation must trigger Phase 2 only")
        if not self.preserves_clinical_plan_hash:
            raise ValueError(
                "condition activation must preserve the clinical plan hash"
            )
        return self


class TemporalEdge(StrictModel):
    predecessor_activity_id: str
    successor_activity_id: str
    relation: TemporalRelation = TemporalRelation.FINISH_TO_START
    minimum_lag_minutes: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def different_nodes(self) -> TemporalEdge:
        if self.predecessor_activity_id == self.successor_activity_id:
            raise ValueError("a temporal edge cannot be self-referential")
        return self


class ClinicalPlacementEnvelope(StrictModel):
    placement_episode_id: str
    source_route_ids: tuple[str, ...] = ()
    lead_service_id: str
    secondary_service_ids: tuple[str, ...] = ()
    episode_priority: int = Field(default=3, ge=1, le=5)
    minimum_care_level: str = "ward"
    hard_capabilities: frozenset[str] = frozenset()
    preferred_capabilities: frozenset[str] = frozenset()
    forbidden_capabilities: frozenset[str] = frozenset()
    isolation_required: bool = False
    monitoring_requirements: frozenset[str] = frozenset()
    specialist_response_requirements: frozenset[str] = frozenset()
    move_allowed: bool = True
    step_down_trigger: str | None = None
    minimum_dwell_minutes: int = Field(default=0, ge=0)
    maximum_transfers: int = Field(default=2, ge=0)

    @model_validator(mode="after")
    def capability_sets_do_not_conflict(self) -> ClinicalPlacementEnvelope:
        overlap = self.hard_capabilities & self.forbidden_capabilities
        if overlap:
            raise ValueError(
                "placement capabilities cannot be both hard and forbidden: "
                + ", ".join(sorted(overlap))
            )
        return self


class ResourceRequirement(StrictModel):
    requirement_id: str
    activity_id: str
    resource_kind: ResourceKind
    quantity: int = Field(default=1, ge=1)
    duration_minutes: int = Field(ge=1)
    start_offset_minutes: int | None = Field(default=None, ge=0)
    hard: bool = True
    required_capabilities: frozenset[str] = frozenset()
    preferred_capabilities: frozenset[str] = frozenset()
    forbidden_capabilities: frozenset[str] = frozenset()
    candidate_resource_ids: tuple[str, ...] = ()
    alternative_group: str | None = None
    placement_phase: str | None = None
    mapping_id: str | None = None
    mapping_provenance: str | None = None

    @model_validator(mode="after")
    def capability_sets_do_not_conflict(self) -> ResourceRequirement:
        overlap = self.required_capabilities & self.forbidden_capabilities
        if overlap:
            raise ValueError(
                "requirement capabilities cannot be both required and forbidden: "
                + ", ".join(sorted(overlap))
            )
        return self


class ResultTurnaroundEstimate(StrictModel):
    """Grounded p50 result latency kept separate from execution duration."""

    activity_id: str = Field(min_length=1)
    minutes: int = Field(ge=1)
    evidence_id: str = Field(min_length=1)
    measure: Literal["result_turnaround_p50"] = "result_turnaround_p50"
    provenance: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    @field_validator("minutes", mode="before")
    @classmethod
    def minutes_are_a_strict_integer(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("result turnaround minutes must be a strict integer")
        return value


class OperationalActivity(StrictModel):
    activity_id: str
    source_activity_id: str
    care_need_id: str
    route_id: str
    activity_type: str
    title: str
    priority: int = Field(default=3, ge=1, le=5)
    priority_provenance: str
    activation_status: str = "active"
    condition_id: str | None = None
    informational: bool = False
    parallel_activity_ids: tuple[str, ...] = ()
    earliest_start: datetime
    latest_finish: datetime | None = None
    clinical_window_status: str = "CLINICAL_WINDOW_UNSPECIFIED"
    duration_minutes: int | None = Field(default=None, ge=1)
    occurrence_count: int | None = Field(default=None, ge=1)
    recurrence_pattern: dict[str, Any] | None = None
    duration_decision_id: str
    duration_status: str
    configuration_blocked_reason: str | None = None
    result_turnaround_minutes: int = Field(default=0, ge=0)
    result_turnaround_evidence_id: str | None = None
    result_turnaround_measure: Literal["result_turnaround_p50"] | None = None
    result_turnaround_provenance: str | None = None
    result_turnaround_rationale: str | None = None
    requirements: tuple[ResourceRequirement, ...] = ()
    mapping_status: str = "mapped"
    source_provenance: tuple[str, ...] = ()

    @field_validator("earliest_start")
    @classmethod
    def earliest_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "earliest_start")

    @field_validator("latest_finish")
    @classmethod
    def latest_is_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            _aware(value, "latest_finish")
        return value

    @model_validator(mode="after")
    def valid_window_and_requirements(self) -> OperationalActivity:
        if self.latest_finish is not None and self.latest_finish <= self.earliest_start:
            raise ValueError("latest_finish must be after earliest_start")
        if self.activation_status == "conditional" and not self.condition_id:
            raise ValueError("conditional activity requires condition_id")
        if self.mapping_status not in {"mapped", "not_required", "unmapped"}:
            raise ValueError("invalid mapping_status")
        if (
            self.activity_id in self.parallel_activity_ids
            or len(self.parallel_activity_ids) != len(set(self.parallel_activity_ids))
        ):
            raise ValueError("invalid parallel activity IDs")
        bad = [
            requirement.requirement_id
            for requirement in self.requirements
            if requirement.activity_id != self.activity_id
        ]
        if bad:
            raise ValueError(
                "resource requirement activity_id mismatch: " + ", ".join(bad)
            )
        turnaround_grounding = (
            self.result_turnaround_evidence_id,
            self.result_turnaround_measure,
            self.result_turnaround_provenance,
            self.result_turnaround_rationale,
        )
        if self.result_turnaround_minutes:
            if any(
                item is None or not str(item).strip() for item in turnaround_grounding
            ):
                raise ValueError(
                    "positive result turnaround requires complete grounding"
                )
        elif any(item is not None for item in turnaround_grounding):
            raise ValueError("zero result turnaround cannot carry grounding metadata")
        return self


class OperationalDurationDecision(StrictModel):
    """One resource-independent execution-duration decision per activity."""

    decision_id: str
    activity_id: str
    clinical_status: str
    clinical_minutes_per_occurrence: int | None = Field(default=None, ge=1)
    unconstrained_minutes_per_occurrence: int | None = Field(default=None, ge=1)
    occurrence_count: int | None = Field(default=None, ge=1)
    basis: DurationDecisionBasis
    rationale: str = Field(min_length=1)
    evidence_ids: tuple[str, ...] = ()
    agent_ids: tuple[str, ...] = ()
    disagreement: bool = False
    configuration_blocked_reason: str | None = None

    @field_validator(
        "clinical_minutes_per_occurrence",
        "unconstrained_minutes_per_occurrence",
        "occurrence_count",
        mode="before",
    )
    @classmethod
    def duration_numbers_are_strict_integers(cls, value: Any) -> int | None:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError("duration values must be strict integers or null")
        return value

    @model_validator(mode="after")
    def duration_state_is_coherent(self) -> OperationalDurationDecision:
        status = self.clinical_status.strip().upper()
        if status not in {"ESTIMATED", "UNKNOWN", "NOT_APPLICABLE"}:
            raise ValueError("invalid clinical duration status")
        if status == "ESTIMATED" and self.clinical_minutes_per_occurrence is None:
            raise ValueError("ESTIMATED clinical duration requires minutes")
        if status in {"UNKNOWN", "NOT_APPLICABLE"} and (
            self.clinical_minutes_per_occurrence is not None
        ):
            raise ValueError(
                f"{status} clinical duration cannot contain clinical minutes"
            )
        if (
            self.unconstrained_minutes_per_occurrence is None
            and not self.configuration_blocked_reason
        ):
            raise ValueError(
                "missing unconstrained duration requires a blocking reason"
            )
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("duration evidence IDs must be unique")
        if len(set(self.agent_ids)) != len(self.agent_ids):
            raise ValueError("duration agent IDs must be unique")
        return self


class CompiledPathway(StrictModel):
    clinical_plan_hash: str
    handoff_id: str
    pseudonymous_case_id: str
    planning_anchor: datetime
    timezone: str = "Europe/London"
    activities: tuple[OperationalActivity, ...]
    temporal_edges: tuple[TemporalEdge, ...] = ()
    conditions: tuple[ConditionSpec, ...] = ()
    placement_envelopes: tuple[ClinicalPlacementEnvelope, ...] = ()
    schema_version: str = RESOURCE_SCHEMA_VERSION

    @field_validator("planning_anchor")
    @classmethod
    def anchor_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "planning_anchor")

    @model_validator(mode="after")
    def references_are_consistent(self) -> CompiledPathway:
        ids = [activity.activity_id for activity in self.activities]
        if len(ids) != len(set(ids)):
            raise ValueError("activity IDs must be unique")
        known = set(ids)
        for edge in self.temporal_edges:
            if edge.predecessor_activity_id not in known:
                raise ValueError(
                    f"unknown predecessor activity {edge.predecessor_activity_id}"
                )
            if edge.successor_activity_id not in known:
                raise ValueError(
                    f"unknown successor activity {edge.successor_activity_id}"
                )
        condition_ids = {condition.condition_id for condition in self.conditions}
        for activity in self.activities:
            if activity.condition_id and activity.condition_id not in condition_ids:
                raise ValueError(f"unknown condition {activity.condition_id}")
            unknown_parallel = set(activity.parallel_activity_ids) - known
            if unknown_parallel:
                raise ValueError(
                    f"unknown parallel activities for {activity.activity_id}: "
                    f"{sorted(unknown_parallel)}"
                )
        activity_by_id = {activity.activity_id: activity for activity in self.activities}
        for activity in self.activities:
            for parallel_id in activity.parallel_activity_ids:
                if activity.activity_id not in activity_by_id[
                    parallel_id
                ].parallel_activity_ids:
                    raise ValueError(
                        f"parallel authorisation between {activity.activity_id} and "
                        f"{parallel_id} must be symmetric"
                    )
        _validate_dag(known, self.temporal_edges)
        successors: dict[str, set[str]] = {activity_id: set() for activity_id in known}
        for edge in self.temporal_edges:
            successors[edge.predecessor_activity_id].add(edge.successor_activity_id)
        for activity in self.activities:
            for parallel_id in activity.parallel_activity_ids:
                if _has_path(successors, activity.activity_id, parallel_id) or _has_path(
                    successors, parallel_id, activity.activity_id
                ):
                    raise ValueError(
                        f"parallel authorisation between {activity.activity_id} and "
                        f"{parallel_id} conflicts with a temporal dependency path"
                    )
        return self


class ResourceDefinition(StrictModel):
    resource_id: str
    resource_kind: ResourceKind
    display_name: str
    site_id: str
    total_capacity: int = Field(default=1, ge=0)
    capabilities: frozenset[str] = frozenset()
    care_level: str | None = None
    parent_resource_id: str | None = None
    active: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class CapacitySlot(StrictModel):
    resource_id: str
    slot_index: int = Field(ge=0)
    open_capacity: int = Field(ge=0)
    staffed_capacity: int = Field(ge=0)
    occupied_capacity: int = Field(default=0, ge=0)
    reserved_capacity: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def valid_capacity_chain(self) -> CapacitySlot:
        if self.staffed_capacity > self.open_capacity:
            raise ValueError("staffed capacity cannot exceed open capacity")
        if self.occupied_capacity + self.reserved_capacity > self.staffed_capacity:
            raise ValueError("occupied plus reserved cannot exceed staffed capacity")
        return self

    @property
    def available_capacity(self) -> int:
        return self.staffed_capacity - self.occupied_capacity - self.reserved_capacity


class ExistingResourceAllocation(StrictModel):
    allocation_id: str
    resource_id: str
    start_slot: int = Field(ge=0)
    end_slot: int = Field(gt=0)
    quantity: int = Field(default=1, ge=1)
    provisional: bool = False

    @model_validator(mode="after")
    def valid_interval(self) -> ExistingResourceAllocation:
        if self.end_slot <= self.start_slot:
            raise ValueError("allocation end_slot must be after start_slot")
        return self


class AnonymousDemandBlock(StrictModel):
    block_id: str
    resource_id: str
    start_slot: int = Field(ge=0)
    end_slot: int = Field(gt=0)
    quantity: int = Field(default=1, ge=1)
    priority_class: int = Field(default=5, ge=1, le=5)
    required_capabilities: frozenset[str] = frozenset()
    movable: bool = False
    allowed_destination_ids: tuple[str, ...] = ()
    minimum_dwell_slots: int = Field(default=0, ge=0)
    move_cost: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def valid_interval(self) -> AnonymousDemandBlock:
        if self.end_slot <= self.start_slot:
            raise ValueError("demand block end_slot must be after start_slot")
        if self.movable and not self.allowed_destination_ids:
            raise ValueError("movable demand block needs allowed destinations")
        return self


class SiteManagerActionDefinition(StrictModel):
    action_id: str
    action_type: SiteManagerActionType
    source_resource_ids: tuple[str, ...] = ()
    target_resource_ids: tuple[str, ...] = ()
    maximum_quantity: int = Field(default=1, ge=1)
    maximum_uses: int = Field(default=1, ge=1)
    start_slot: int = Field(default=0, ge=0)
    end_slot: int | None = Field(default=None, gt=0)
    requires_source_decrement: bool = False
    authorised: bool = True
    priority: int = Field(default=100, ge=0)


class ResourceSnapshot(StrictModel):
    hospital_model_id: str
    site_id: str
    scenario_id: str
    snapshot_id: str
    as_of: datetime
    timezone: str = "Europe/London"
    horizon_start_utc: datetime
    horizon_end_utc: datetime
    slot_minutes: int = Field(default=DEFAULT_SLOT_MINUTES, ge=1)
    horizon_slots: int = Field(default=DEFAULT_HORIZON_SLOTS, ge=1)
    quality_status: str = "validated"
    content_hash: str
    resources: tuple[ResourceDefinition, ...]
    capacity_calendar: tuple[CapacitySlot, ...]
    existing_allocations: tuple[ExistingResourceAllocation, ...] = ()
    anonymous_demand_blocks: tuple[AnonymousDemandBlock, ...] = ()
    action_catalog: tuple[SiteManagerActionDefinition, ...] = ()
    schema_version: str = RESOURCE_SCHEMA_VERSION

    @field_validator("as_of", "horizon_start_utc", "horizon_end_utc")
    @classmethod
    def datetimes_are_aware(cls, value: datetime) -> datetime:
        return _aware(value, "resource snapshot datetime")

    @model_validator(mode="after")
    def snapshot_is_coherent(self) -> ResourceSnapshot:
        if self.horizon_end_utc <= self.horizon_start_utc:
            raise ValueError("snapshot horizon is empty")
        expected_slots = int(
            (self.horizon_end_utc - self.horizon_start_utc).total_seconds()
            // (60 * self.slot_minutes)
        )
        if expected_slots != self.horizon_slots:
            raise ValueError(
                f"horizon_slots={self.horizon_slots} does not match interval "
                f"({expected_slots} slots)"
            )
        resources = {resource.resource_id: resource for resource in self.resources}
        if len(resources) != len(self.resources):
            raise ValueError("resource IDs must be unique")
        seen_calendar: set[tuple[str, int]] = set()
        for row in self.capacity_calendar:
            if row.resource_id not in resources:
                raise ValueError(
                    f"calendar references unknown resource {row.resource_id}"
                )
            if row.slot_index >= self.horizon_slots:
                raise ValueError("calendar slot is outside the planning horizon")
            key = (row.resource_id, row.slot_index)
            if key in seen_calendar:
                raise ValueError(f"duplicate capacity slot {key}")
            seen_calendar.add(key)
        for allocation in (*self.existing_allocations, *self.anonymous_demand_blocks):
            if allocation.resource_id not in resources:
                raise ValueError(
                    f"allocation references unknown resource {allocation.resource_id}"
                )
            if allocation.end_slot > self.horizon_slots:
                raise ValueError("allocation extends beyond the planning horizon")
        return self

    def slot_datetime(self, slot_index: int) -> datetime:
        return self.horizon_start_utc + timedelta(
            minutes=slot_index * self.slot_minutes
        )

    def capacity_index(self) -> dict[tuple[str, int], int]:
        resource_capacity = {
            resource.resource_id: resource.total_capacity for resource in self.resources
        }
        available: dict[tuple[str, int], int] = {}
        explicit = {
            (row.resource_id, row.slot_index): row.available_capacity
            for row in self.capacity_calendar
        }
        for resource_id, capacity in resource_capacity.items():
            for slot in range(self.horizon_slots):
                available[(resource_id, slot)] = explicit.get(
                    (resource_id, slot), capacity
                )
        for allocation in (*self.existing_allocations, *self.anonymous_demand_blocks):
            for slot in range(allocation.start_slot, allocation.end_slot):
                key = (allocation.resource_id, slot)
                available[key] = available.get(key, 0) - allocation.quantity
        return available


class ResourceEvent(StrictModel):
    event_id: str
    event_type: ResourceEventType
    resource_id: str
    effective_slot: int = Field(ge=0)
    end_slot: int = Field(gt=0)
    capacity_delta: int
    triggers_phase_two_only: bool = True
    preserves_clinical_plan_hash: bool = True

    @model_validator(mode="after")
    def valid_resource_event(self) -> ResourceEvent:
        if self.end_slot <= self.effective_slot:
            raise ValueError("resource event interval must be non-empty")
        if self.capacity_delta == 0:
            raise ValueError("resource event capacity_delta cannot be zero")
        if not self.triggers_phase_two_only:
            raise ValueError("resource events cannot trigger clinical replanning")
        if not self.preserves_clinical_plan_hash:
            raise ValueError("resource event must preserve the clinical plan hash")
        return self


class ResourceAllocation(StrictModel):
    requirement_id: str
    resource_id: str
    quantity: int = Field(default=1, ge=1)
    start_slot: int = Field(ge=0)
    end_slot: int = Field(gt=0)

    @model_validator(mode="after")
    def valid_allocation_interval(self) -> ResourceAllocation:
        if self.end_slot <= self.start_slot:
            raise ValueError("resource allocation interval must be non-empty")
        return self


class ProposalOption(StrictModel):
    requirement_id: str
    resource_id: str
    earliest_available_slot: int = Field(ge=0)
    wait_p50_minutes: int = Field(default=0, ge=0)
    wait_p90_minutes: int = Field(default=0, ge=0)
    capacity_proof: str
    valid_until_snapshot_id: str


class ResourceProposal(StrictModel):
    proposal_id: str
    activity_id: str
    agent_id: str
    options: tuple[ProposalOption, ...]
    hard_failures: tuple[str, ...] = ()


class DomainResourceContribution(StrictModel):
    """Grounded, prompt-produced ranking for one resource requirement."""

    contribution_id: str
    agent_id: str
    activity_id: str
    requirement_id: str
    resource_kind: ResourceKind
    ranked_candidate_resource_ids: tuple[str, ...]
    rationale: str = Field(min_length=1)
    evidence_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def contribution_ids_are_unique(self) -> DomainResourceContribution:
        if len(set(self.ranked_candidate_resource_ids)) != len(
            self.ranked_candidate_resource_ids
        ):
            raise ValueError("ranked candidate resource IDs must be unique")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("contribution evidence IDs must be unique")
        return self


class AgentTrace(StrictModel):
    trace_id: str
    agent_id: str
    stage: str
    prompt_version: str
    model_id: str
    profile_id: str
    profile_version: str
    prompt_hash: str
    input_hash: str
    output_hash: str | None = None
    configuration_hash: str
    attempts: int = Field(ge=1, le=2)
    correction_used: bool
    status: str
    validation_errors: tuple[str, ...] = ()
    latency_ms: int = Field(default=0, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class MCPCallTrace(StrictModel):
    call_id: str
    sequence: int = Field(ge=1)
    tool_name: str
    request_hash: str
    response_hash: str
    source_plan_hash: str
    hospital_model_id: str
    site_id: str | None = None
    scenario_id: str
    snapshot_id: str
    resource_content_hash: str | None = None
    status: str


class WardBid(StrictModel):
    ward_id: str
    snapshot_id: str
    eligible: bool
    hard_failures: tuple[str, ...] = ()
    interval_options: tuple[tuple[int, int], ...] = ()
    capacity_proof: str
    staff_shortfall: int = Field(default=0, ge=0)
    equipment_shortfall: int = Field(default=0, ge=0)
    outreach_support: tuple[str, ...] = ()
    wait_p50_minutes: int = Field(default=0, ge=0)
    wait_p90_minutes: int = Field(default=0, ge=0)
    valid_until_snapshot_id: str


class ScheduleEntry(StrictModel):
    activity_id: str
    source_activity_id: str
    disposition: ActivityDisposition
    start_slot: int | None = Field(default=None, ge=0)
    end_slot: int | None = Field(default=None, ge=0)
    planned_start: datetime | None = None
    planned_end: datetime | None = None
    allocations: tuple[ResourceAllocation, ...] = ()
    clinical_readiness_wait_minutes: int = Field(default=0, ge=0)
    resource_queue_wait_minutes: int = Field(default=0, ge=0)
    service_duration_minutes: int = Field(default=0, ge=0)
    result_turnaround_minutes: int = Field(default=0, ge=0)
    result_turnaround_evidence_id: str | None = None
    result_turnaround_measure: Literal["result_turnaround_p50"] | None = None
    result_turnaround_provenance: str | None = None
    result_turnaround_rationale: str | None = None
    wait_p50_minutes: int = Field(default=0, ge=0)
    wait_p90_minutes: int = Field(default=0, ge=0)
    deadline_breach_minutes: int = Field(default=0, ge=0)
    reason: str | None = None
    scheduling_rationale: str = Field(min_length=1)
    duration_decision_id: str = Field(min_length=1)

    @field_validator("planned_start", "planned_end")
    @classmethod
    def planned_datetimes_are_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            _aware(value, "planned datetime")
        return value

    @model_validator(mode="after")
    def scheduled_state_is_consistent(self) -> ScheduleEntry:
        scheduled = self.disposition in {
            ActivityDisposition.CONFIRMED,
            ActivityDisposition.PROVISIONAL,
            ActivityDisposition.ESTIMATED,
        }
        interval = (
            self.start_slot,
            self.end_slot,
            self.planned_start,
            self.planned_end,
        )
        if scheduled and any(item is None for item in interval):
            raise ValueError("scheduled disposition requires a complete interval")
        if scheduled and self.end_slot <= self.start_slot:  # type: ignore[operator]
            raise ValueError("scheduled interval must be non-empty")
        if not scheduled and (
            any(item is not None for item in interval) or self.allocations
        ):
            raise ValueError("unscheduled disposition cannot reserve resources")
        turnaround_grounding = (
            self.result_turnaround_evidence_id,
            self.result_turnaround_measure,
            self.result_turnaround_provenance,
            self.result_turnaround_rationale,
        )
        if self.result_turnaround_minutes:
            if any(
                item is None or not str(item).strip() for item in turnaround_grounding
            ):
                raise ValueError(
                    "positive result turnaround requires complete grounding"
                )
        elif any(item is not None for item in turnaround_grounding):
            raise ValueError("zero result turnaround cannot carry grounding metadata")
        return self


class ConflictItem(StrictModel):
    conflict_type: str
    activity_id: str | None = None
    requirement_id: str | None = None
    resource_ids: tuple[str, ...] = ()
    start_slot: int | None = Field(default=None, ge=0)
    end_slot: int | None = Field(default=None, ge=0)
    shortfall: int = Field(default=0, ge=0)
    explanation: str


class ConflictCertificate(StrictModel):
    certificate_id: str
    clinical_plan_hash: str
    snapshot_id: str
    conflicts: tuple[ConflictItem, ...]
    terminal: bool = False

    @property
    def capacity_shortfall(self) -> int:
        return sum(item.shortfall for item in self.conflicts)


class CapacityTransformationAction(StrictModel):
    action_instance_id: str
    definition_id: str
    action_type: SiteManagerActionType
    source_resource_id: str | None = None
    target_resource_id: str
    start_slot: int = Field(ge=0)
    end_slot: int = Field(gt=0)
    quantity: int = Field(ge=1)
    anonymous_block_id: str | None = None
    round_index: int = Field(ge=1, le=3)
    reason: str
    clinical_plan_hash_before: str
    clinical_plan_hash_after: str

    @model_validator(mode="after")
    def valid_interval_and_hash(self) -> CapacityTransformationAction:
        if self.end_slot <= self.start_slot:
            raise ValueError("Site Manager action interval must be non-empty")
        if self.clinical_plan_hash_before != self.clinical_plan_hash_after:
            raise ValueError("Site Manager action cannot alter the clinical plan hash")
        return self


class ScheduleAttempt(StrictModel):
    backend: ScheduleBackend
    entries: tuple[ScheduleEntry, ...]
    conflict_certificate: ConflictCertificate | None = None
    objective_vector: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
    solver_status: str = "feasible"
    solve_time_ms: int = Field(default=0, ge=0)


class ScheduleValidationResult(StrictModel):
    valid: bool
    violations: tuple[str, ...] = ()


class JourneySegment(StrictModel):
    segment_id: str
    activity_id: str
    source_activity_id: str
    care_need_id: str
    route_id: str
    title: str
    location: str | None = None
    resource_ids: tuple[str, ...] = ()
    disposition: ActivityDisposition
    planned_start: datetime | None = None
    planned_end: datetime | None = None
    clinical_readiness_wait_minutes: int = Field(default=0, ge=0)
    resource_queue_wait_minutes: int = Field(default=0, ge=0)
    service_duration_minutes: int = Field(default=0, ge=0)
    result_turnaround_minutes: int = Field(default=0, ge=0)
    wait_p50_minutes: int = Field(default=0, ge=0)
    wait_p90_minutes: int = Field(default=0, ge=0)
    transfer_required: bool = False
    site_manager_action_ids: tuple[str, ...] = ()
    patient_explanation: str


class ResourcePlanningResult(StrictModel):
    run_id: str
    idempotency_key: str
    handoff_id: str
    clinical_plan_hash: str
    scenario_id: str
    snapshot_id: str
    planning_anchor: datetime
    random_seed: int
    mode: ResourcePlanningMode
    prompt_configuration_hash: str
    status: ResourcePlanningStatus
    entries: tuple[ScheduleEntry, ...]
    duration_decisions: tuple[OperationalDurationDecision, ...] = ()
    domain_contributions: tuple[DomainResourceContribution, ...] = ()
    solver_candidate_proposals: tuple[ResourceProposal, ...] = ()
    agent_traces: tuple[AgentTrace, ...] = ()
    mcp_calls: tuple[MCPCallTrace, ...] = ()
    patient_journey: tuple[JourneySegment, ...]
    site_manager_actions: tuple[CapacityTransformationAction, ...] = ()
    conflict_certificate: ConflictCertificate | None = None
    solver_backend: ScheduleBackend
    solver_status: str
    objective_vector: tuple[int, int, int, int, int]
    semantic_validation_digest: str | None = None
    warnings: tuple[str, ...] = ()
    provenance: dict[str, Any] = Field(default_factory=dict)
    schema_version: str = RESOURCE_SCHEMA_VERSION

    @field_validator("planning_anchor")
    @classmethod
    def result_anchor_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "planning_anchor")

    @model_validator(mode="after")
    def result_has_one_duration_decision_per_entry(
        self,
    ) -> ResourcePlanningResult:
        entry_ids = [entry.activity_id for entry in self.entries]
        decision_ids = [decision.activity_id for decision in self.duration_decisions]
        if len(entry_ids) != len(set(entry_ids)):
            raise ValueError("schedule entries must have unique activity IDs")
        if len(decision_ids) != len(set(decision_ids)):
            raise ValueError("duration decisions must have unique activity IDs")
        partial_failure = self.status in _DURATION_PARTIAL_FAILURE_STATUSES
        if not partial_failure and (
            not self.entries or set(entry_ids) != set(decision_ids)
        ):
            raise ValueError(
                "non-failure resource results require one duration decision "
                "for every schedule activity exactly once"
            )
        decisions_by_id = {
            decision.decision_id: decision for decision in self.duration_decisions
        }
        if len(decisions_by_id) != len(self.duration_decisions):
            raise ValueError("duration decision IDs must be unique")
        for entry in self.entries:
            decision = decisions_by_id.get(entry.duration_decision_id)
            if decision is None or decision.activity_id != entry.activity_id:
                raise ValueError(
                    f"schedule entry {entry.activity_id} has an invalid "
                    "duration_decision_id"
                )
        return self


class RequirementTemplate(StrictModel):
    resource_kind: ResourceKind
    quantity: int = Field(default=1, ge=1)
    duration_minutes: int | None = Field(default=None, ge=1)
    start_offset_minutes: int | None = Field(default=None, ge=0)
    hard: bool = True
    required_capabilities: frozenset[str] = frozenset()
    preferred_capabilities: frozenset[str] = frozenset()
    forbidden_capabilities: frozenset[str] = frozenset()
    alternative_group: str | None = None
    placement_phase: str | None = None


class ResourceMappingRule(StrictModel):
    mapping_id: str
    activity_types: frozenset[str] = frozenset()
    service_codes: frozenset[str] = frozenset()
    procedure_codes: frozenset[str] = frozenset()
    requirements: tuple[RequirementTemplate, ...]
    provenance: str
    version: str
    active: bool = True


def canonical_json(value: BaseModel | dict[str, Any]) -> str:
    """Return byte-stable JSON used by hashes and the idempotent repository."""

    data = (
        value.model_dump(mode="json", exclude_none=False)
        if isinstance(value, BaseModel)
        else value
    )
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def content_hash(value: BaseModel | dict[str, Any]) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def utc_now() -> datetime:
    return datetime.now(UTC)


def _validate_dag(node_ids: Iterable[str], edges: Iterable[TemporalEdge]) -> None:
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    indegree: dict[str, int] = dict.fromkeys(node_ids, 0)
    for edge in edges:
        adjacency[edge.predecessor_activity_id].append(edge.successor_activity_id)
        indegree[edge.successor_activity_id] += 1
    ready = sorted(node_id for node_id, degree in indegree.items() if degree == 0)
    visited = 0
    while ready:
        node_id = ready.pop(0)
        visited += 1
        for successor in sorted(adjacency[node_id]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
                ready.sort()
    if visited != len(indegree):
        raise ValueError("temporal dependency graph contains a cycle")


def _has_path(
    successors: Mapping[str, set[str]],
    start: str,
    target: str,
) -> bool:
    pending = list(successors[start])
    visited: set[str] = set()
    while pending:
        node = pending.pop()
        if node == target:
            return True
        if node in visited:
            continue
        visited.add(node)
        pending.extend(successors[node] - visited)
    return False
