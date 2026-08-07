"""Strict records for the autonomous DGH resource-data package.

The models intentionally reject unknown fields.  Resource agents may only
reason over values represented here; free-form JSON is never passed through
to a scheduling or Site Manager decision.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Identifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$",
    ),
]
Slot = Annotated[int, Field(ge=0, le=672)]
Capacity = Annotated[int, Field(ge=0)]
PositiveCapacity = Annotated[int, Field(gt=0)]
ResourceDomain = Literal[
    "bed",
    "critical_care",
    "procedure",
    "recovery",
    "imaging",
    "laboratory",
    "monitoring",
    "transport",
    "workforce",
    "pharmacy",
    "care_location",
]


class StrictFrozenModel(BaseModel):
    """Immutable base model with no silent schema widening."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        validate_default=True,
    )


class QualityStatus(StrEnum):
    VALID = "valid"
    WARNING = "warning"
    INVALID = "invalid"


class QualitySeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class FixtureKind(StrEnum):
    TINY = "tiny"
    BASELINE = "baseline"
    PRESSURE = "pressure"
    UNSATISFIABLE = "unsatisfiable"
    EVENT_REPLAN = "event_replan"
    INVALID_CROSS_MODEL = "invalid_cross_model"
    STALE_SNAPSHOT = "stale_snapshot"
    MISSING_CALENDAR = "missing_calendar"
    UNMAPPED_CODE = "unmapped_code"


class ScenarioDescriptor(StrictFrozenModel):
    scenario_id: Identifier
    folder: Identifier
    fixture_kind: FixtureKind
    expected_quality_status: QualityStatus


class PackageManifest(StrictFrozenModel):
    schema_version: Literal["2.0.0"]
    package_id: Literal["DGH_AUTONOMOUS_SIM_V1"]
    hospital_model_id: Literal["DGH_AUTONOMOUS_SIM_V1"]
    site_id: Literal["SITE_DGH_AUTONOMOUS"]
    immutable: Literal[True]
    simulation_only: Literal[True]
    default_scenario_id: Identifier
    scenarios: tuple[ScenarioDescriptor, ...]
    reference_files: tuple[Identifier, ...]

    @model_validator(mode="after")
    def validate_scenarios(self) -> PackageManifest:
        ids = [row.scenario_id for row in self.scenarios]
        folders = [row.folder for row in self.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("scenario_id values must be unique")
        if len(folders) != len(set(folders)):
            raise ValueError("scenario folders must be unique")
        if self.default_scenario_id not in ids:
            raise ValueError("default_scenario_id must identify a listed scenario")
        return self


class ScenarioManifest(StrictFrozenModel):
    schema_version: Literal["2.0.0"]
    package_id: Literal["DGH_AUTONOMOUS_SIM_V1"]
    scenario_id: Identifier
    hospital_model_id: Identifier
    site_id: Identifier
    snapshot_id: Identifier
    fixture_kind: FixtureKind
    timezone: Literal["Europe/London"]
    horizon_start_utc: AwareDatetime
    horizon_end_utc: AwareDatetime
    horizon_slots: Literal[672]
    slot_minutes: Literal[15]
    random_seed: Literal[42]
    as_of: AwareDatetime
    max_snapshot_age_hours: Annotated[int, Field(gt=0, le=168)] = 24
    simulation_only: Literal[True]
    synthetic_assumptions: tuple[NonEmptyStr, ...]
    included_resource_ids: tuple[Identifier, ...]
    expected_quality_status: QualityStatus
    content_hash: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]

    @model_validator(mode="after")
    def validate_horizon(self) -> ScenarioManifest:
        if self.horizon_end_utc <= self.horizon_start_utc:
            raise ValueError("horizon_end_utc must be after horizon_start_utc")
        seconds = (self.horizon_end_utc - self.horizon_start_utc).total_seconds()
        if seconds != self.horizon_slots * self.slot_minutes * 60:
            raise ValueError("horizon must equal exactly 672 15-minute slots")
        if len(self.included_resource_ids) != len(set(self.included_resource_ids)):
            raise ValueError("included_resource_ids must be unique")
        return self


class ResourceRecord(StrictFrozenModel):
    schema_version: Literal["2.0.0"] = "2.0.0"
    resource_id: Identifier
    parent_resource_id: Identifier
    hospital_model_id: Identifier
    site_id: Identifier
    resource_domain: ResourceDomain
    resource_type: Identifier
    resource_subtype: Identifier
    display_name: NonEmptyStr
    capacity_unit: Identifier
    total_capacity: PositiveCapacity
    capabilities: frozenset[Identifier]
    active: bool = True
    synthetic: Literal[True] = True
    ward_type_id: Identifier | None = None
    chppd_rn: Annotated[float, Field(ge=0)] | None = None
    chppd_hcsw: Annotated[float, Field(ge=0)] | None = None
    provenance: NonEmptyStr

    @field_validator("capabilities")
    @classmethod
    def require_capabilities(cls, value: frozenset[str]) -> frozenset[str]:
        if not value:
            raise ValueError("at least one resource capability is required")
        return value


class WardCapability(StrictFrozenModel):
    ward_id: Identifier
    ward_type_id: Identifier
    care_level: Literal["ward", "enhanced", "level_2", "level_3"]
    hard_capabilities: frozenset[Identifier]
    supported_specialties: frozenset[Identifier]
    isolation_supported: bool
    telemetry_supported: bool
    portable_telemetry_supported: bool
    outreach_supported: bool
    flex: bool = False


class CapacityCalendarSpan(StrictFrozenModel):
    resource_id: Identifier
    start_slot: Slot
    end_slot: Slot
    total_capacity: Capacity
    open_capacity: Capacity
    staffed_capacity: Capacity
    occupied_capacity: Capacity
    reserved_capacity: Capacity
    available_capacity: Capacity
    operational_status: Literal[
        "open",
        "closed",
        "maintenance",
        "outage",
        "synthetic_pressure",
    ]

    @model_validator(mode="after")
    def validate_capacity(self) -> CapacityCalendarSpan:
        if self.end_slot <= self.start_slot:
            raise ValueError("end_slot must be greater than start_slot")
        if self.staffed_capacity > self.open_capacity:
            raise ValueError("staffed_capacity cannot exceed open_capacity")
        if self.open_capacity > self.total_capacity:
            raise ValueError("open_capacity cannot exceed total_capacity")
        if self.occupied_capacity + self.reserved_capacity > self.staffed_capacity:
            raise ValueError(
                "occupied_capacity + reserved_capacity cannot exceed staffed_capacity"
            )
        expected_available = (
            self.staffed_capacity - self.occupied_capacity - self.reserved_capacity
        )
        if self.available_capacity != expected_available:
            raise ValueError(
                "available_capacity must equal staffed - occupied - reserved"
            )
        if self.operational_status in {
            "closed",
            "maintenance",
            "outage",
        } and any(
            (
                self.open_capacity,
                self.staffed_capacity,
                self.occupied_capacity,
                self.reserved_capacity,
                self.available_capacity,
            )
        ):
            raise ValueError("closed/maintenance/outage spans must have zero capacity")
        return self


class WorkforceRosterSpan(StrictFrozenModel):
    roster_id: Identifier
    resource_id: Identifier
    start_slot: Slot
    end_slot: Slot
    role: Literal[
        "registered_nurse",
        "healthcare_support_worker",
        "theatre_team",
        "anaesthetist",
        "radiographer",
        "laboratory_scientist",
        "surgeon",
        "histopathologist",
        "radiologist",
        "ward_nurse",
        "pharmacist",
        "porter",
    ]
    shift: Literal["day", "late", "night", "continuous"]
    staff_count: Capacity
    surge_count_available: Capacity
    synthetic: Literal[True] = True

    @model_validator(mode="after")
    def validate_slots(self) -> WorkforceRosterSpan:
        if self.end_slot <= self.start_slot:
            raise ValueError("end_slot must be greater than start_slot")
        return self


class AnonymousDemandBlock(StrictFrozenModel):
    block_id: Identifier
    resource_id: Identifier
    start_slot: Slot
    end_slot: Slot
    quantity: PositiveCapacity
    priority_class: Literal["critical", "urgent", "routine"]
    required_capabilities: frozenset[Identifier]
    movable: bool
    allowed_destination_ids: tuple[Identifier, ...]
    minimum_dwell_slots: Annotated[int, Field(ge=1, le=672)]
    move_cost: Annotated[int, Field(ge=0)]
    represented_in_reserved_capacity: Literal[True] = True
    contains_person_identifiers: Literal[False] = False

    @model_validator(mode="after")
    def validate_slots_and_destinations(self) -> AnonymousDemandBlock:
        if self.end_slot <= self.start_slot:
            raise ValueError("end_slot must be greater than start_slot")
        if self.movable and not self.allowed_destination_ids:
            raise ValueError("movable blocks require at least one allowed destination")
        if not self.movable and self.allowed_destination_ids:
            raise ValueError("non-movable blocks cannot declare destinations")
        return self


class ExistingResourceCommitment(StrictFrozenModel):
    commitment_id: Identifier
    resource_id: Identifier
    start_slot: Slot
    end_slot: Slot
    quantity: PositiveCapacity
    priority_class: Literal["critical", "urgent", "routine"]
    provisional: bool
    represented_in_reserved_capacity: Literal[True] = True
    contains_person_identifiers: Literal[False] = False

    @model_validator(mode="after")
    def validate_slots(self) -> ExistingResourceCommitment:
        if self.end_slot <= self.start_slot:
            raise ValueError("end_slot must be greater than start_slot")
        return self


class QueueDemandBlock(StrictFrozenModel):
    queue_block_id: Identifier
    resource_id: Identifier
    start_slot: Slot
    end_slot: Slot
    quantity: Capacity
    priority_class: Literal["critical", "urgent", "routine"]
    synthetic: Literal[True] = True

    @model_validator(mode="after")
    def validate_slots(self) -> QueueDemandBlock:
        if self.end_slot <= self.start_slot:
            raise ValueError("end_slot must be greater than start_slot")
        return self


class ClinicalResourceMapping(StrictFrozenModel):
    mapping_id: Identifier
    source_code_system: Literal[
        "MSC",
        "TFC",
        "OPCS4",
        "NICIP",
        "LAB_GROUP",
        "SERVICE_ID",
        "ACTIVITY_TYPE",
    ]
    source_code: Identifier
    source_display: NonEmptyStr
    activity_type: Identifier | None = None
    operational_code_system: Literal["TFC", "OPCS4", "NICIP", "LOCAL"] | None
    operational_code: Identifier | None
    resource_domain: ResourceDomain
    resource_type: Identifier
    required_capabilities: frozenset[Identifier]
    mapping_status: Literal["curated", "unmapped"]
    provenance: NonEmptyStr

    @model_validator(mode="after")
    def validate_mapping(self) -> ClinicalResourceMapping:
        if self.mapping_status == "curated":
            if not self.required_capabilities:
                raise ValueError("curated mappings require explicit capabilities")
            if self.operational_code_system is None or self.operational_code is None:
                raise ValueError("curated mappings require an operational code")
        else:
            if (
                self.operational_code_system is not None
                or self.operational_code is not None
            ):
                raise ValueError("unmapped rows cannot claim an operational code")
        return self


class ResourceRequirementRule(StrictFrozenModel):
    rule_id: Identifier
    match_code_system: Literal[
        "MSC",
        "TFC",
        "OPCS4",
        "NICIP",
        "LAB_GROUP",
        "SERVICE_ID",
        "ACTIVITY_TYPE",
    ]
    match_code: Identifier
    activity_type: Identifier
    resource_domain: ResourceDomain
    resource_type: Identifier
    required_capabilities: frozenset[Identifier]
    quantity: PositiveCapacity
    duration_slots: Annotated[int, Field(ge=1, le=672)]
    start_offset_slots: Annotated[int, Field(ge=0, le=671)] = 0
    hard_after_activation: bool
    placement_phase: Identifier | None = None
    alternative_group: Identifier | None = None
    care_location_vs_bed: Literal["bed", "care_location", "not_applicable"]
    bundle_id: Identifier | None = None
    requirement_mode: Literal["required", "candidate"]
    provenance: NonEmptyStr

    @model_validator(mode="after")
    def validate_offset_and_duration(self) -> ResourceRequirementRule:
        if self.start_offset_slots + self.duration_slots > 672:
            raise ValueError("start offset plus duration exceeds the horizon")
        return self


class ResourceDurationStatistic(StrictFrozenModel):
    statistic_id: Identifier
    resource_domain: ResourceDomain
    resource_type: Identifier
    priority_class: Literal["critical", "urgent", "routine"]
    wait_p50_minutes: Annotated[int, Field(ge=0)]
    wait_p90_minutes: Annotated[int, Field(ge=0)]
    service_p50_minutes: Annotated[int, Field(ge=0)]
    result_turnaround_p50_minutes: Annotated[int, Field(ge=0)]
    result_turnaround_p90_minutes: Annotated[int, Field(ge=0)]
    quality_status: QualityStatus
    provenance: NonEmptyStr

    @model_validator(mode="after")
    def validate_percentiles(self) -> ResourceDurationStatistic:
        if self.wait_p90_minutes < self.wait_p50_minutes:
            raise ValueError("wait p90 cannot be below p50")
        if self.result_turnaround_p90_minutes < self.result_turnaround_p50_minutes:
            raise ValueError("turnaround p90 cannot be below p50")
        return self


class SiteTopologyEdge(StrictFrozenModel):
    edge_id: Identifier
    from_resource_id: Identifier
    to_resource_id: Identifier
    travel_minutes: Annotated[int, Field(ge=0, le=120)]
    porter_required: bool
    bidirectional: bool = True


class SiteManagerAction(StrictFrozenModel):
    action_id: Identifier
    action_type: Literal[
        "open_flex_capacity",
        "redeploy_staff",
        "move_portable_equipment",
        "convert_preauthorised_bay",
        "move_anonymous_capacity_block",
        "resequence_provisional_demand",
        "activate_surge_roster",
    ]
    target_resource_ids: tuple[Identifier, ...]
    source_resource_ids: tuple[Identifier, ...] = ()
    maximum_quantity: PositiveCapacity
    maximum_rounds: Annotated[int, Field(ge=1, le=3)] = 3
    required_capabilities: frozenset[Identifier] = frozenset()
    clinical_plan_fields_mutable: Literal[False] = False
    resource_conservation_required: Literal[True] = True
    enabled: bool = True
    provenance: NonEmptyStr


class ResourceEventFixture(StrictFrozenModel):
    event_id: Identifier
    event_type: Literal[
        "resource_outage",
        "capacity_reduction",
        "capacity_release",
        "allocation_cancelled",
    ]
    resource_id: Identifier
    effective_slot: Slot
    end_slot: Slot
    capacity_delta: int
    triggers_phase_two_only: Literal[True] = True
    preserves_clinical_plan_hash: Literal[True] = True

    @model_validator(mode="after")
    def validate_event(self) -> ResourceEventFixture:
        if self.end_slot <= self.effective_slot:
            raise ValueError("event end_slot must be after effective_slot")
        if self.capacity_delta == 0:
            raise ValueError("event capacity_delta cannot be zero")
        return self


class QualityIssue(StrictFrozenModel):
    code: Identifier
    severity: QualitySeverity
    table: Identifier
    row_id: NonEmptyStr | None = None
    message: NonEmptyStr


class ResourceQualityReport(StrictFrozenModel):
    schema_version: Literal["2.0.0"] = "2.0.0"
    hospital_model_id: Identifier
    site_id: Identifier
    scenario_id: Identifier
    snapshot_id: Identifier
    as_of: AwareDatetime
    status: QualityStatus
    checked_at: AwareDatetime
    issues: tuple[QualityIssue, ...]
    quarantined_imaging_records: Annotated[int, Field(ge=0)] = 0

    @property
    def is_usable(self) -> bool:
        return self.status != QualityStatus.INVALID


class ScenarioData(StrictFrozenModel):
    package_manifest: PackageManifest
    manifest: ScenarioManifest
    resources: tuple[ResourceRecord, ...]
    ward_capabilities: tuple[WardCapability, ...]
    capacity_calendar: tuple[CapacityCalendarSpan, ...]
    workforce_roster_calendar: tuple[WorkforceRosterSpan, ...]
    anonymous_demand_blocks: tuple[AnonymousDemandBlock, ...]
    existing_resource_commitments: tuple[ExistingResourceCommitment, ...]
    queue_demand_blocks: tuple[QueueDemandBlock, ...]
    clinical_resource_mapping: tuple[ClinicalResourceMapping, ...]
    requirement_rules: tuple[ResourceRequirementRule, ...]
    duration_statistics: tuple[ResourceDurationStatistic, ...]
    site_topology: tuple[SiteTopologyEdge, ...]
    site_manager_actions: tuple[SiteManagerAction, ...]
    resource_events: tuple[ResourceEventFixture, ...]


class ResourceSnapshotView(StrictFrozenModel):
    schema_version: Literal["2.0.0"] = "2.0.0"
    hospital_model_id: Identifier
    site_id: Identifier
    scenario_id: Identifier
    snapshot_id: Identifier
    as_of: AwareDatetime
    timezone: Literal["Europe/London"]
    horizon_start_utc: AwareDatetime
    horizon_end_utc: AwareDatetime
    slot_minutes: Literal[15]
    horizon_slots: Literal[672]
    quality_status: QualityStatus
    content_hash: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
    resources: tuple[ResourceRecord, ...]
    capacity_calendar: tuple[CapacityCalendarSpan, ...]
    workforce_roster_calendar: tuple[WorkforceRosterSpan, ...]
    existing_allocations: tuple[ExistingResourceCommitment, ...]
    anonymous_demand_blocks: tuple[AnonymousDemandBlock, ...]
    queue_demand_blocks: tuple[QueueDemandBlock, ...]
    site_manager_actions: tuple[SiteManagerAction, ...]


class ResponseMetadata(StrictFrozenModel):
    schema_version: Literal["2.0.0"] = "2.0.0"
    hospital_model_id: Identifier
    site_id: Identifier
    scenario_id: Identifier
    snapshot_id: Identifier
    as_of: AwareDatetime
    quality_status: QualityStatus


class MappingResolution(StrictFrozenModel):
    metadata: ResponseMetadata
    source_code_system: NonEmptyStr
    source_code: NonEmptyStr
    activity_type: NonEmptyStr | None
    status: Literal["mapped", "unmapped"]
    matches: tuple[ClinicalResourceMapping, ...]


class RequirementRuleResponse(StrictFrozenModel):
    metadata: ResponseMetadata
    code_system: NonEmptyStr
    code: NonEmptyStr
    activity_type: NonEmptyStr | None
    rules: tuple[ResourceRequirementRule, ...]


class CandidateResource(StrictFrozenModel):
    resource: ResourceRecord
    maximum_available_capacity: Capacity


class CandidateResourceResponse(StrictFrozenModel):
    metadata: ResponseMetadata
    required_capabilities: frozenset[Identifier]
    candidates: tuple[CandidateResource, ...]


class CapacityCalendarResponse(StrictFrozenModel):
    metadata: ResponseMetadata
    resource_ids: tuple[Identifier, ...]
    rows: tuple[CapacityCalendarSpan, ...]


class ExistingAllocationsResponse(StrictFrozenModel):
    metadata: ResponseMetadata
    resource_ids: tuple[Identifier, ...]
    commitments: tuple[ExistingResourceCommitment, ...]
    anonymous_blocks: tuple[AnonymousDemandBlock, ...]


class WaitDistributionResponse(StrictFrozenModel):
    metadata: ResponseMetadata
    resource_domain: NonEmptyStr | None
    resource_type: NonEmptyStr | None
    priority_class: NonEmptyStr | None
    statistics: tuple[ResourceDurationStatistic, ...]


def utc_datetime(value: datetime) -> datetime:
    """Kept as a small public helper for scheduler adapters."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return value
