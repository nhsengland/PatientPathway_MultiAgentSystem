"""Run-bound, read-only MCP context for resource planning.

The generic resource MCP surface deliberately knows nothing about a patient or
clinical plan.  This module composes that surface with one *validated, in
memory* frozen handoff.  The resulting service is bound to one clinical plan
hash and one immutable resource snapshot for its entire lifetime.

No tool accepts a path, SQL, a write intent, or an alternative data source.
Every successful or failed invocation is recorded with canonical request and
response hashes so a resource-planning run can persist an auditable MCP trace.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from enum import StrEnum
from threading import Lock
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

from pathway_agent.resource_management.domain.handoff_validation import (
    HandoffValidator,
)
from pathway_agent.resource_management.domain.models import (
    ResourceSnapshot,
    content_hash,
)
from pathway_agent.resource_management.infrastructure.data.models import (
    ClinicalResourceMapping,
    QualityStatus,
    ResourceRequirementRule,
)

from .facade import ReadOnlyResourceFacade
from .server import (
    ALLOWED_RESOURCE_TOOLS,
    ReadOnlyResourceMCPService,
    create_mcp_server,
    validate_resource_tool_arguments,
)

NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]

GET_CLINICAL_ACTIVITY_CONTEXT = "get_clinical_activity_context"
GET_ACTIVITY_DURATION_EVIDENCE = "get_activity_duration_evidence"
PLANNING_CONTEXT_TOOLS = frozenset(
    {
        GET_CLINICAL_ACTIVITY_CONTEXT,
        GET_ACTIVITY_DURATION_EVIDENCE,
    }
)
ALLOWED_PLANNING_TOOLS = ALLOWED_RESOURCE_TOOLS | PLANNING_CONTEXT_TOOLS


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        validate_default=True,
    )


class _StrictRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_default=True,
    )


class _ActivityIdsRequest(_StrictRequest):
    activity_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)

    @field_validator("activity_ids")
    @classmethod
    def require_unique_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("activity_ids must be unique")
        return value


class _DurationEvidenceRequest(_ActivityIdsRequest):
    scenario_id: NonEmptyStr
    expected_snapshot_id: NonEmptyStr


class PlanningResponseMetadata(_StrictFrozenModel):
    """Identity shared by every run-bound planning-context response."""

    source_plan_hash: Sha256
    hospital_model_id: NonEmptyStr
    site_id: NonEmptyStr
    scenario_id: NonEmptyStr
    snapshot_id: NonEmptyStr
    resource_content_hash: Sha256
    quality_status: QualityStatus


class ClinicalActivityDurationContext(_StrictFrozenModel):
    status: Literal["estimated", "not_applicable", "unknown"]
    minutes_per_occurrence: int | None = Field(default=None, ge=1)
    occurrence_count: int | None = Field(default=None, ge=1)
    estimation_rationale: NonEmptyStr


class ClinicalActivityContext(_StrictFrozenModel):
    """The clinical-only fields exposed to an unconstrained-duration agent."""

    activity_id: NonEmptyStr
    activity_name: NonEmptyStr
    activity_type: NonEmptyStr
    route_ids: tuple[NonEmptyStr, ...]
    phase_id: NonEmptyStr
    responsible_agent_id: NonEmptyStr
    responsible_service: NonEmptyStr
    responsible_service_codes: tuple[NonEmptyStr, ...]
    clinical_priority: Literal["critical", "urgent", "routine"]
    decision_status: NonEmptyStr
    activation_status: Literal["active", "conditional"]
    timing_text: str
    clinical_setting_or_location_need: str
    resource_requirements: tuple[str, ...]
    monitoring_requirements: tuple[str, ...]
    activity_duration: ClinicalActivityDurationContext


class ClinicalActivityContextResponse(_StrictFrozenModel):
    metadata: PlanningResponseMetadata
    activities: tuple[ClinicalActivityContext, ...]


class DurationEvidenceRole(StrEnum):
    """Disjoint semantics for duration-like resource facts."""

    INTRINSIC_SERVICE_REFERENCE = "intrinsic_service_reference"
    RESOURCE_HOLD = "resource_hold"
    RECOVERY = "recovery"
    PLACEMENT_DWELL = "placement_dwell"
    QUEUE_WAIT = "queue_wait"
    RESULT_TURNAROUND = "result_turnaround"


class DurationEvidence(_StrictFrozenModel):
    evidence_id: NonEmptyStr
    activity_id: NonEmptyStr
    role: DurationEvidenceRole
    minutes: int = Field(ge=0)
    measure: Literal[
        "exact_resource_requirement",
        "service_p50",
        "wait_p50",
        "wait_p90",
        "result_turnaround_p50",
        "result_turnaround_p90",
    ]
    resource_domain: NonEmptyStr
    resource_type: NonEmptyStr
    start_offset_minutes: int | None = Field(default=None, ge=0)
    rule_id: str | None = None
    statistic_id: str | None = None
    mapping_ids: tuple[str, ...] = ()
    eligible_for_unconstrained_duration: bool
    quality_status: QualityStatus
    provenance: NonEmptyStr


class DurationRequirementReference(_StrictFrozenModel):
    """Non-temporal rule identity linked to one classified duration fact.

    ``duration_slots`` is intentionally not duplicated here.  The only exposed
    duration is the linked :class:`DurationEvidence`, where its semantic role
    is mandatory.
    """

    rule_id: NonEmptyStr
    activity_type: NonEmptyStr
    resource_domain: NonEmptyStr
    resource_type: NonEmptyStr
    required_capabilities: frozenset[NonEmptyStr]
    quantity: int = Field(ge=1)
    placement_phase: str | None
    alternative_group: str | None
    care_location_vs_bed: Literal["bed", "care_location", "not_applicable"]
    requirement_mode: Literal["required", "candidate"]
    duration_evidence_id: NonEmptyStr
    provenance: NonEmptyStr


class ActivityDurationEvidence(_StrictFrozenModel):
    activity_id: NonEmptyStr
    activity_type: NonEmptyStr
    mapping_status: Literal["mapped", "unmapped"]
    mappings: tuple[ClinicalResourceMapping, ...]
    requirement_rules: tuple[DurationRequirementReference, ...]
    duration_evidence: tuple[DurationEvidence, ...]


class ActivityDurationEvidenceResponse(_StrictFrozenModel):
    metadata: PlanningResponseMetadata
    activities: tuple[ActivityDurationEvidence, ...]


class PlanningMCPCallTrace(_StrictFrozenModel):
    """Stable audit record for one MCP invocation."""

    call_id: NonEmptyStr
    sequence: int = Field(ge=1)
    tool_name: NonEmptyStr
    source_plan_hash: Sha256
    hospital_model_id: NonEmptyStr
    site_id: NonEmptyStr | None = None
    scenario_id: NonEmptyStr
    snapshot_id: NonEmptyStr
    resource_content_hash: Sha256 | None = None
    request_hash: Sha256
    response_hash: Sha256
    status: Literal["ok", "error"]


_PLANNING_REQUEST_MODELS: dict[str, type[_StrictRequest]] = {
    GET_CLINICAL_ACTIVITY_CONTEXT: _ActivityIdsRequest,
    GET_ACTIVITY_DURATION_EVIDENCE: _DurationEvidenceRequest,
}

_PLANNING_TOOL_DESCRIPTIONS = {
    GET_CLINICAL_ACTIVITY_CONTEXT: (
        "Read clinical activity identity and Phase-1 ActivityDuration from the "
        "validated in-memory handoff bound to this planning run. This tool "
        "does not expose capacity, availability, queues, or wait data."
    ),
    GET_ACTIVITY_DURATION_EVIDENCE: (
        "Read exact DGH v2 mapping and duration evidence for bound clinical "
        "activities. Every duration-like fact has a deterministic semantic "
        "role; only intrinsic_service_reference may inform unconstrained "
        "execution duration."
    ),
}

_CODE_SYSTEMS = frozenset(
    {
        "MSC",
        "TFC",
        "OPCS4",
        "NICIP",
        "LAB_GROUP",
        "SERVICE_ID",
        "ACTIVITY_TYPE",
    }
)
_PLACEMENT_DOMAINS = frozenset({"bed", "critical_care", "care_location"})
_INTRINSIC_REFERENCE_DOMAINS = frozenset({"imaging", "laboratory"})
_DOMAIN_BY_RESOURCE_KIND = {
    "ward_bed": "bed",
    "critical_care_bed": "critical_care",
    "theatre": "procedure",
    "pacu_bay": "recovery",
    "imaging": "imaging",
    "laboratory": "laboratory",
    "workforce": "workforce",
    "monitoring": "monitoring",
    "pharmacy": "pharmacy",
    "transport": "transport",
    "outpatient": "care_location",
    "other": "care_location",
}


class ReadOnlyPlanningMCPService:
    """Read-only MCP dispatcher bound to one handoff and resource snapshot.

    ``validated_handoff`` may be the frozen handoff dataclass, a canonical
    :class:`ValidatedHandoff`, or its in-memory mapping representation.  Every
    entry form passes through :class:`HandoffValidator` before this service
    constructs a resource facade or performs any MCP-backed resource read.
    """

    def __init__(
        self,
        validated_handoff: object,
        *,
        source_plan_hash: str | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
        expected_snapshot_id: str | None = None,
        expected_hospital_model_id: str = "DGH_AUTONOMOUS_SIM_V1",
        facade: ReadOnlyResourceFacade | None = None,
    ) -> None:
        # Do not trust the caller-facing ``validated_handoff`` name.  Direct
        # construction is a supported boundary, so canonical V7 integrity
        # validation must happen here, before even constructing the facade.
        validation_input = getattr(
            validated_handoff,
            "raw",
            validated_handoff,
        )
        canonical_handoff = HandoffValidator().validate(validation_input)
        handoff = canonical_handoff.raw
        handoff_hash = canonical_handoff.source_plan_hash
        requested_hash = str(source_plan_hash or handoff_hash).strip()
        if not re.fullmatch(r"[a-f0-9]{64}", requested_hash):
            raise ValueError("source_plan_hash must be a lowercase SHA-256 digest")
        if handoff_hash != requested_hash:
            raise ValueError(
                "planning MCP source_plan_hash does not match the frozen handoff"
            )

        self._bound_scenario_id = scenario_id
        self._canonical_scenario_id = scenario_id
        self._snapshot_id = expected_snapshot_id or "unresolved"
        self._source_plan_hash = requested_hash
        self._hospital_model_id = expected_hospital_model_id
        self._site_id = ""
        self._resource_content_hash = ""
        self._trace_lock = Lock()
        self._calls: list[PlanningMCPCallTrace] = []
        binding_request = {
            "scenario_id": scenario_id,
            "expected_hospital_model_id": expected_hospital_model_id,
            "expected_snapshot_id": expected_snapshot_id,
        }
        try:
            self._resource_service = ReadOnlyResourceMCPService(
                facade or ReadOnlyResourceFacade()
            )
            snapshot = self._resource_service.facade.get_resource_snapshot(
                **binding_request
            )
        except Exception as exc:
            trace = self._binding_failure_trace(
                request=binding_request,
                error=exc,
            )
            self._calls.append(trace)
            with suppress(AttributeError, TypeError):
                exc.mcp_trace = trace
            raise
        self._canonical_scenario_id = snapshot.scenario_id
        self._snapshot_id = snapshot.snapshot_id
        self._hospital_model_id = snapshot.hospital_model_id
        self._site_id = snapshot.site_id
        self._resource_content_hash = snapshot.content_hash
        self._quality_status = snapshot.quality_status
        self._activities = _validate_and_index_activities(handoff)
        self._snapshot_override: Any | None = None

    @property
    def source_plan_hash(self) -> str:
        return self._source_plan_hash

    @property
    def scenario_id(self) -> str:
        """Return the caller-facing scenario identity bound at construction."""

        return self._bound_scenario_id

    @property
    def canonical_scenario_id(self) -> str:
        return self._canonical_scenario_id

    @property
    def snapshot_id(self) -> str:
        return self._snapshot_id

    @property
    def hospital_model_id(self) -> str:
        return self._hospital_model_id

    @property
    def site_id(self) -> str:
        return self._site_id

    @property
    def resource_content_hash(self) -> str:
        return self._resource_content_hash

    def fork_for_snapshot(
        self,
        snapshot: ResourceSnapshot,
    ) -> ReadOnlyPlanningMCPService:
        """Fork this context onto one deterministic transformed snapshot.

        Clinical context, source-plan identity, exact mappings and reference
        duration evidence remain bound to the original run. Capacity,
        allocations, candidate availability and snapshot identity are served
        from ``snapshot`` through the same read-only tool dispatcher.
        """

        candidate = (
            snapshot
            if isinstance(snapshot, ResourceSnapshot)
            else ResourceSnapshot.model_validate(snapshot)
        )
        expected_identity = {
            "hospital_model_id": self._hospital_model_id,
            "site_id": self._site_id,
            "scenario_id": self._canonical_scenario_id,
        }
        for field_name, expected_value in expected_identity.items():
            if str(getattr(candidate, field_name)) != expected_value:
                raise ValueError(f"transformed snapshot crossed {field_name} identity")
        if not re.fullmatch(r"[a-f0-9]{64}", candidate.content_hash):
            raise ValueError(
                "transformed snapshot content_hash must be a SHA-256 digest"
            )
        if candidate.snapshot_id == self._snapshot_id:
            if candidate.content_hash != self._resource_content_hash:
                raise ValueError(
                    "snapshot content_hash differs without a new snapshot_id"
                )
        else:
            computed_hash = content_hash(
                candidate.model_dump(
                    mode="json",
                    exclude={"content_hash", "snapshot_id"},
                )
            )
            if candidate.content_hash != computed_hash:
                raise ValueError(
                    "transformed snapshot content_hash does not match its "
                    "canonical immutable content"
                )

        fork = object.__new__(type(self))
        fork._resource_service = self._resource_service
        fork._bound_scenario_id = self._bound_scenario_id
        fork._canonical_scenario_id = self._canonical_scenario_id
        fork._snapshot_id = candidate.snapshot_id
        fork._source_plan_hash = self._source_plan_hash
        fork._hospital_model_id = self._hospital_model_id
        fork._site_id = self._site_id
        fork._resource_content_hash = candidate.content_hash
        fork._quality_status = self._quality_status
        fork._activities = self._activities
        fork._trace_lock = Lock()
        fork._calls = []
        fork._snapshot_override = candidate
        return fork

    @property
    def calls(self) -> tuple[PlanningMCPCallTrace, ...]:
        with self._trace_lock:
            return tuple(self._calls)

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(ALLOWED_PLANNING_TOOLS))

    def tool_definitions(self) -> tuple[dict[str, Any], ...]:
        base = {row["name"]: row for row in self._resource_service.tool_definitions()}
        for name, request_model in _PLANNING_REQUEST_MODELS.items():
            base[name] = {
                "name": name,
                "description": _PLANNING_TOOL_DESCRIPTIONS[name],
                "inputSchema": request_model.model_json_schema(),
                "readOnlyHint": True,
            }
        return tuple(base[name] for name in self.tool_names)

    def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        supplied = dict(arguments or {})
        normalised_request: dict[str, Any] = supplied
        try:
            if tool_name not in ALLOWED_PLANNING_TOOLS:
                raise ValueError(f"planning MCP tool is not allowed: {tool_name}")
            if tool_name in PLANNING_CONTEXT_TOOLS:
                request_model = _PLANNING_REQUEST_MODELS[tool_name]
                request = request_model.model_validate(supplied)
                normalised_request = request.model_dump(mode="json")
                if tool_name == GET_CLINICAL_ACTIVITY_CONTEXT:
                    result = self._clinical_activity_context(request.activity_ids)
                else:
                    if not isinstance(request, _DurationEvidenceRequest):
                        raise TypeError("duration evidence request model mismatch")
                    self._require_bound_resource_identity(
                        scenario_id=request.scenario_id,
                        expected_snapshot_id=request.expected_snapshot_id,
                    )
                    result = self._activity_duration_evidence(request.activity_ids)
                response = result.model_dump(mode="json")
            else:
                normalised_request = self._normalise_resource_request(
                    tool_name,
                    supplied,
                )
                if self._snapshot_override is None:
                    response = self._resource_service.invoke(
                        tool_name,
                        normalised_request,
                    )
                else:
                    response = self._invoke_snapshot_bound_tool(
                        tool_name,
                        normalised_request,
                    )
                self._require_response_identity(response)
        except Exception as exc:
            error_payload = {
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            self._record_call(
                tool_name=tool_name,
                request=normalised_request,
                response=error_payload,
                status="error",
            )
            raise
        self._record_call(
            tool_name=tool_name,
            request=normalised_request,
            response=response,
            status="ok",
        )
        return response

    def get_clinical_activity_context(
        self,
        *,
        activity_ids: Sequence[str],
    ) -> dict[str, Any]:
        return self.invoke(
            GET_CLINICAL_ACTIVITY_CONTEXT,
            {"activity_ids": list(activity_ids)},
        )

    def get_activity_duration_evidence(
        self,
        *,
        activity_ids: Sequence[str],
        scenario_id: str,
        expected_snapshot_id: str,
    ) -> dict[str, Any]:
        return self.invoke(
            GET_ACTIVITY_DURATION_EVIDENCE,
            {
                "activity_ids": list(activity_ids),
                "scenario_id": scenario_id,
                "expected_snapshot_id": expected_snapshot_id,
            },
        )

    def _clinical_activity_context(
        self,
        activity_ids: Sequence[str],
    ) -> ClinicalActivityContextResponse:
        activities = self._selected_activities(activity_ids)
        rows = tuple(
            ClinicalActivityContext(
                activity_id=str(row["activity_id"]),
                activity_name=str(row["activity_name"]),
                activity_type=str(row["activity_type"]),
                route_ids=tuple(str(item) for item in row.get("route_ids", ())),
                phase_id=str(row["phase_id"]),
                responsible_agent_id=str(row["responsible_agent_id"]),
                responsible_service=str(row["responsible_service"]),
                responsible_service_codes=tuple(
                    str(item) for item in row.get("responsible_service_codes", ())
                ),
                clinical_priority=_normalise_priority(row.get("clinical_priority")),
                decision_status=str(row.get("decision_status") or "unknown"),
                activation_status=str(row["activation_status"]),
                timing_text=str(row.get("timing_text") or ""),
                clinical_setting_or_location_need=str(
                    row.get("clinical_setting_or_location_need") or ""
                ),
                resource_requirements=tuple(
                    str(item) for item in row.get("resource_requirements", ())
                ),
                monitoring_requirements=tuple(
                    str(item) for item in row.get("monitoring_requirements", ())
                ),
                activity_duration=ClinicalActivityDurationContext.model_validate(
                    row["activity_duration"]
                ),
            )
            for row in activities
        )
        return ClinicalActivityContextResponse(
            metadata=self._metadata(),
            activities=rows,
        )

    def _activity_duration_evidence(
        self,
        activity_ids: Sequence[str],
    ) -> ActivityDurationEvidenceResponse:
        rows = tuple(
            self._evidence_for_activity(activity)
            for activity in self._selected_activities(activity_ids)
        )
        return ActivityDurationEvidenceResponse(
            metadata=self._metadata(),
            activities=rows,
        )

    def _evidence_for_activity(
        self,
        activity: Mapping[str, Any],
    ) -> ActivityDurationEvidence:
        activity_id = str(activity["activity_id"])
        activity_type = str(activity["activity_type"]).strip().lower()
        priority = _normalise_priority(activity.get("clinical_priority"))
        source_codes = _activity_source_codes(activity, activity_type)

        mappings_by_id: dict[str, ClinicalResourceMapping] = {}
        rules_by_id: dict[str, ResourceRequirementRule] = {}
        for code_system, code in source_codes:
            if code_system != "ACTIVITY_TYPE":
                mapping_response = (
                    self._resource_service.facade.resolve_operational_codes(
                        source_code_system=code_system,
                        source_code=code,
                        activity_type=activity_type,
                        scenario_id=self._bound_scenario_id,
                    )
                )
                for mapping in mapping_response.matches:
                    mappings_by_id[mapping.mapping_id] = mapping
            rule_response = self._resource_service.facade.lookup_requirement_rules(
                code_system=code_system,
                code=code,
                activity_type=activity_type,
                scenario_id=self._bound_scenario_id,
            )
            for rule in rule_response.rules:
                rules_by_id[rule.rule_id] = rule

        # Some curated bridges point to a distinct operational code.  Query it
        # exactly; never infer a code from display text or numeric equality.
        for mapping in tuple(mappings_by_id.values()):
            if (
                mapping.operational_code_system is None
                or mapping.operational_code is None
            ):
                continue
            response = self._resource_service.facade.lookup_requirement_rules(
                code_system=mapping.operational_code_system,
                code=mapping.operational_code,
                activity_type=activity_type,
                scenario_id=self._bound_scenario_id,
            )
            for rule in response.rules:
                rules_by_id[rule.rule_id] = rule

        mappings = tuple(
            sorted(mappings_by_id.values(), key=lambda row: row.mapping_id)
        )
        rules = tuple(sorted(rules_by_id.values(), key=lambda row: row.rule_id))
        mapping_ids_by_resource: dict[tuple[str, str], tuple[str, ...]] = {}
        for mapping in mappings:
            key = (mapping.resource_domain, mapping.resource_type)
            mapping_ids_by_resource[key] = tuple(
                sorted(set(mapping_ids_by_resource.get(key, ())) | {mapping.mapping_id})
            )

        evidence: list[DurationEvidence] = []
        resource_pairs: set[tuple[str, str]] = set()
        for rule in rules:
            resource_pair = (rule.resource_domain, rule.resource_type)
            resource_pairs.add(resource_pair)
            role = _classify_resource_service(
                resource_domain=rule.resource_domain,
                placement_phase=rule.placement_phase,
                care_location_vs_bed=rule.care_location_vs_bed,
                allow_intrinsic=False,
            )
            evidence.append(
                self._duration_evidence(
                    activity_id=activity_id,
                    evidence_id=f"duration:{activity_id}:{rule.rule_id}:requirement",
                    role=role,
                    minutes=rule.duration_slots * 15,
                    measure="exact_resource_requirement",
                    resource_domain=rule.resource_domain,
                    resource_type=rule.resource_type,
                    start_offset_minutes=rule.start_offset_slots * 15,
                    rule_id=rule.rule_id,
                    mapping_ids=mapping_ids_by_resource.get(resource_pair, ()),
                    provenance=rule.provenance,
                )
            )
        resource_pairs.update(
            (mapping.resource_domain, mapping.resource_type) for mapping in mappings
        )

        for resource_domain, resource_type in sorted(resource_pairs):
            wait_response = self._resource_service.facade.get_wait_distribution(
                resource_domain=resource_domain,
                resource_type=resource_type,
                priority_class=priority,
                scenario_id=self._bound_scenario_id,
            )
            for statistic in sorted(
                wait_response.statistics,
                key=lambda row: row.statistic_id,
            ):
                mapping_ids = mapping_ids_by_resource.get(
                    (resource_domain, resource_type),
                    (),
                )
                service_role = _classify_resource_service(
                    resource_domain=resource_domain,
                    placement_phase=None,
                    care_location_vs_bed="not_applicable",
                    allow_intrinsic=True,
                )
                evidence.append(
                    self._duration_evidence(
                        activity_id=activity_id,
                        evidence_id=(
                            f"duration:{activity_id}:{statistic.statistic_id}:"
                            "service_p50"
                        ),
                        role=service_role,
                        minutes=statistic.service_p50_minutes,
                        measure="service_p50",
                        resource_domain=resource_domain,
                        resource_type=resource_type,
                        statistic_id=statistic.statistic_id,
                        mapping_ids=mapping_ids,
                        quality_status=statistic.quality_status,
                        provenance=statistic.provenance,
                    )
                )
                for measure, minutes in (
                    ("wait_p50", statistic.wait_p50_minutes),
                    ("wait_p90", statistic.wait_p90_minutes),
                ):
                    evidence.append(
                        self._duration_evidence(
                            activity_id=activity_id,
                            evidence_id=(
                                f"duration:{activity_id}:"
                                f"{statistic.statistic_id}:{measure}"
                            ),
                            role=DurationEvidenceRole.QUEUE_WAIT,
                            minutes=minutes,
                            measure=measure,
                            resource_domain=resource_domain,
                            resource_type=resource_type,
                            statistic_id=statistic.statistic_id,
                            mapping_ids=mapping_ids,
                            quality_status=statistic.quality_status,
                            provenance=statistic.provenance,
                        )
                    )
                for measure, minutes in (
                    (
                        "result_turnaround_p50",
                        statistic.result_turnaround_p50_minutes,
                    ),
                    (
                        "result_turnaround_p90",
                        statistic.result_turnaround_p90_minutes,
                    ),
                ):
                    if minutes == 0:
                        continue
                    evidence.append(
                        self._duration_evidence(
                            activity_id=activity_id,
                            evidence_id=(
                                f"duration:{activity_id}:"
                                f"{statistic.statistic_id}:{measure}"
                            ),
                            role=DurationEvidenceRole.RESULT_TURNAROUND,
                            minutes=minutes,
                            measure=measure,
                            resource_domain=resource_domain,
                            resource_type=resource_type,
                            statistic_id=statistic.statistic_id,
                            mapping_ids=mapping_ids,
                            quality_status=statistic.quality_status,
                            provenance=statistic.provenance,
                        )
                    )

        requirement_references = tuple(
            DurationRequirementReference(
                rule_id=rule.rule_id,
                activity_type=rule.activity_type,
                resource_domain=rule.resource_domain,
                resource_type=rule.resource_type,
                required_capabilities=rule.required_capabilities,
                quantity=rule.quantity,
                placement_phase=rule.placement_phase,
                alternative_group=rule.alternative_group,
                care_location_vs_bed=rule.care_location_vs_bed,
                requirement_mode=rule.requirement_mode,
                duration_evidence_id=(
                    f"duration:{activity_id}:{rule.rule_id}:requirement"
                ),
                provenance=rule.provenance,
            )
            for rule in rules
        )
        return ActivityDurationEvidence(
            activity_id=activity_id,
            activity_type=activity_type,
            mapping_status="mapped" if mappings or rules else "unmapped",
            mappings=mappings,
            requirement_rules=requirement_references,
            duration_evidence=tuple(sorted(evidence, key=lambda row: row.evidence_id)),
        )

    def _duration_evidence(
        self,
        *,
        activity_id: str,
        evidence_id: str,
        role: DurationEvidenceRole,
        minutes: int,
        measure: str,
        resource_domain: str,
        resource_type: str,
        provenance: str,
        start_offset_minutes: int | None = None,
        rule_id: str | None = None,
        statistic_id: str | None = None,
        mapping_ids: tuple[str, ...] = (),
        quality_status: QualityStatus | None = None,
    ) -> DurationEvidence:
        return DurationEvidence(
            evidence_id=evidence_id,
            activity_id=activity_id,
            role=role,
            minutes=minutes,
            measure=measure,
            resource_domain=resource_domain,
            resource_type=resource_type,
            start_offset_minutes=start_offset_minutes,
            rule_id=rule_id,
            statistic_id=statistic_id,
            mapping_ids=mapping_ids,
            eligible_for_unconstrained_duration=(
                role == DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
            ),
            quality_status=quality_status or self._quality_status,
            provenance=provenance,
        )

    def _selected_activities(
        self,
        activity_ids: Sequence[str],
    ) -> tuple[Mapping[str, Any], ...]:
        unknown = sorted(set(activity_ids) - set(self._activities))
        if unknown:
            raise ValueError(
                "activity IDs are outside the bound clinical handoff: "
                + ", ".join(unknown)
            )
        return tuple(self._activities[activity_id] for activity_id in activity_ids)

    def _metadata(self) -> PlanningResponseMetadata:
        return PlanningResponseMetadata(
            source_plan_hash=self._source_plan_hash,
            hospital_model_id=self._hospital_model_id,
            site_id=self._site_id,
            scenario_id=self._canonical_scenario_id,
            snapshot_id=self._snapshot_id,
            resource_content_hash=self._resource_content_hash,
            quality_status=self._quality_status,
        )

    def _require_bound_resource_identity(
        self,
        *,
        scenario_id: str,
        expected_snapshot_id: str,
    ) -> None:
        if scenario_id != self._bound_scenario_id:
            raise ValueError("scenario_id differs from the planning MCP run binding")
        if expected_snapshot_id != self._snapshot_id:
            raise ValueError(
                "expected_snapshot_id differs from the planning MCP run binding"
            )

    def _normalise_resource_request(
        self,
        tool_name: str,
        supplied: Mapping[str, Any],
    ) -> dict[str, Any]:
        request = dict(supplied)
        requested_scenario = request.get(
            "scenario_id",
            self._bound_scenario_id,
        )
        if requested_scenario not in {
            self._bound_scenario_id,
            self._canonical_scenario_id,
        }:
            raise ValueError(
                "resource query scenario_id differs from the planning MCP binding"
            )
        request["scenario_id"] = self._bound_scenario_id
        if tool_name == "get_resource_snapshot":
            requested_snapshot = request.get("expected_snapshot_id")
            if requested_snapshot not in {None, self._snapshot_id}:
                raise ValueError(
                    "resource query snapshot differs from the planning MCP binding"
                )
            requested_model = request.get("expected_hospital_model_id")
            if requested_model not in {None, self._hospital_model_id}:
                raise ValueError(
                    "resource query hospital model differs from the planning MCP binding"
                )
            request["expected_snapshot_id"] = self._snapshot_id
            request["expected_hospital_model_id"] = self._hospital_model_id
        if (
            tool_name == "get_resource_quality"
            and request.get("allow_invalid_fixture") is True
        ):
            raise ValueError(
                "run-bound planning MCP cannot disable strict quality validation"
            )
        return request

    def _require_response_identity(self, response: Mapping[str, Any]) -> None:
        metadata: Mapping[str, Any]
        if "metadata" in response:
            value = response["metadata"]
            if not isinstance(value, Mapping):
                raise ValueError("resource MCP returned invalid metadata")
            metadata = value
        else:
            metadata = response
        if (
            metadata.get("hospital_model_id") != self._hospital_model_id
            or metadata.get("scenario_id") != self._canonical_scenario_id
            or metadata.get("snapshot_id") != self._snapshot_id
        ):
            raise ValueError(
                "resource MCP response crossed the bound hospital/scenario/snapshot"
            )

    def _invoke_snapshot_bound_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        snapshot = self._snapshot_override
        if snapshot is None:
            raise RuntimeError("snapshot-bound tool called without an override")
        request = validate_resource_tool_arguments(tool_name, arguments)
        metadata = self._snapshot_metadata(snapshot)

        if tool_name == "get_resource_snapshot":
            return snapshot.model_dump(mode="json")
        if tool_name == "get_resource_quality":
            base = self._resource_service.invoke(tool_name, request)
            return {
                **base,
                **metadata,
                "status": str(snapshot.quality_status).lower(),
            }
        if tool_name == "list_candidate_resources":
            required = frozenset(
                str(value).strip().lower()
                for value in request["required_capabilities"]
                if str(value).strip()
            )
            requested_domain = (
                str(request["resource_domain"]).strip().lower()
                if request.get("resource_domain") is not None
                else None
            )
            requested_type = (
                str(request["resource_type"]).strip().lower()
                if request.get("resource_type") is not None
                else None
            )
            available = snapshot.capacity_index()
            candidates: list[dict[str, Any]] = []
            for resource in sorted(
                snapshot.resources, key=lambda item: item.resource_id
            ):
                domain = str(
                    resource.metadata.get("resource_domain")
                    or _resource_domain_for_kind(resource.resource_kind.value)
                ).lower()
                resource_type = str(
                    resource.metadata.get("resource_type")
                    or resource.resource_kind.value
                ).lower()
                if not resource.active:
                    continue
                if requested_domain is not None and domain != requested_domain:
                    continue
                if requested_type is not None and resource_type != requested_type:
                    continue
                if not required.issubset(
                    {value.lower() for value in resource.capabilities}
                ):
                    continue
                resource_payload = resource.model_dump(mode="json")
                resource_payload.update(
                    {
                        "resource_domain": domain,
                        "resource_type": resource_type,
                    }
                )
                candidates.append(
                    {
                        "resource": resource_payload,
                        "maximum_available_capacity": max(
                            (
                                value
                                for (resource_id, _), value in available.items()
                                if resource_id == resource.resource_id
                            ),
                            default=0,
                        ),
                    }
                )
            return {
                "metadata": metadata,
                "required_capabilities": sorted(required),
                "candidates": candidates,
            }
        if tool_name == "get_capacity_calendar":
            resource_ids = set(request["resource_ids"])
            start_slot = int(request["start_slot"])
            end_slot = int(request["end_slot"])
            known = {resource.resource_id for resource in snapshot.resources}
            unknown = sorted(resource_ids - known)
            if unknown:
                raise ValueError(
                    f"resource IDs are outside the transformed snapshot: {unknown}"
                )
            available = snapshot.capacity_index()
            rows = [
                {
                    **row.model_dump(mode="json"),
                    "available_capacity": available[(row.resource_id, row.slot_index)],
                }
                for row in snapshot.capacity_calendar
                if row.resource_id in resource_ids
                and start_slot <= row.slot_index < end_slot
            ]
            return {
                "metadata": metadata,
                "resource_ids": sorted(resource_ids),
                "rows": rows,
            }
        if tool_name == "get_existing_allocations":
            resource_ids = set(request["resource_ids"])
            start_slot = int(request["start_slot"])
            end_slot = int(request["end_slot"])
            known = {resource.resource_id for resource in snapshot.resources}
            unknown = sorted(resource_ids - known)
            if unknown:
                raise ValueError(
                    f"resource IDs are outside the transformed snapshot: {unknown}"
                )
            commitments = [
                row.model_dump(mode="json")
                for row in snapshot.existing_allocations
                if row.resource_id in resource_ids
                and row.start_slot < end_slot
                and start_slot < row.end_slot
            ]
            blocks = [
                row.model_dump(mode="json")
                for row in snapshot.anonymous_demand_blocks
                if row.resource_id in resource_ids
                and row.start_slot < end_slot
                and start_slot < row.end_slot
            ]
            return {
                "metadata": metadata,
                "resource_ids": sorted(resource_ids),
                "commitments": commitments,
                "anonymous_blocks": blocks,
            }

        # Exact code/rule and duration-statistic tables are immutable reference
        # facts. Reuse them, but retag metadata to the transformed run-bound
        # snapshot so no response can cross the fork's identity.
        response = self._resource_service.invoke(tool_name, request)
        if "metadata" in response:
            response = {**response, "metadata": metadata}
        else:
            response = {**response, **metadata}
        return response

    def _snapshot_metadata(
        self,
        snapshot: ResourceSnapshot,
    ) -> dict[str, Any]:
        return {
            "schema_version": "2.0.0",
            "hospital_model_id": snapshot.hospital_model_id,
            "site_id": snapshot.site_id,
            "scenario_id": snapshot.scenario_id,
            "snapshot_id": snapshot.snapshot_id,
            "as_of": snapshot.as_of.isoformat(),
            "quality_status": str(snapshot.quality_status).lower(),
            "content_hash": snapshot.content_hash,
        }

    def _record_call(
        self,
        *,
        tool_name: str,
        request: Any,
        response: Any,
        status: Literal["ok", "error"],
    ) -> None:
        request_hash = _canonical_hash(
            {
                "tool_name": tool_name,
                "source_plan_hash": self._source_plan_hash,
                "scenario_id": self._canonical_scenario_id,
                "snapshot_id": self._snapshot_id,
                "arguments": request,
            }
        )
        response_hash = _canonical_hash(response)
        with self._trace_lock:
            sequence = len(self._calls) + 1
            self._calls.append(
                PlanningMCPCallTrace(
                    call_id=(
                        f"mcp:{sequence:04d}:{request_hash[:12]}:{response_hash[:12]}"
                    ),
                    sequence=sequence,
                    tool_name=tool_name,
                    source_plan_hash=self._source_plan_hash,
                    hospital_model_id=self._hospital_model_id,
                    site_id=self._site_id,
                    scenario_id=self._canonical_scenario_id,
                    snapshot_id=self._snapshot_id,
                    resource_content_hash=self._resource_content_hash,
                    request_hash=request_hash,
                    response_hash=response_hash,
                    status=status,
                )
            )

    def _binding_failure_trace(
        self,
        *,
        request: Mapping[str, Any],
        error: Exception,
    ) -> PlanningMCPCallTrace:
        request_hash = _canonical_hash(
            {
                "tool_name": "bind_resource_snapshot",
                "source_plan_hash": self._source_plan_hash,
                "scenario_id": self._bound_scenario_id,
                "expected_hospital_model_id": self._hospital_model_id,
                "arguments": request,
            }
        )
        response_hash = _canonical_hash(
            {
                "error_type": type(error).__name__,
                "message": str(error),
            }
        )
        return PlanningMCPCallTrace(
            call_id=(f"mcp:0001:{request_hash[:12]}:{response_hash[:12]}"),
            sequence=1,
            tool_name="bind_resource_snapshot",
            source_plan_hash=self._source_plan_hash,
            hospital_model_id=self._hospital_model_id,
            site_id=None,
            scenario_id=self._bound_scenario_id,
            snapshot_id=self._snapshot_id,
            resource_content_hash=None,
            request_hash=request_hash,
            response_hash=response_hash,
            status="error",
        )


def create_planning_mcp_server(
    validated_handoff: object,
    *,
    source_plan_hash: str | None = None,
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    expected_snapshot_id: str | None = None,
    expected_hospital_model_id: str = "DGH_AUTONOMOUS_SIM_V1",
    facade: ReadOnlyResourceFacade | None = None,
) -> Any:
    """Create a FastMCP server bound to one pre-supplied clinical context.

    The handoff is composition-time state and is never accepted as a tool
    argument. Consequently a remote caller cannot swap the patient context,
    snapshot, package path, hospital model, or source-plan hash.
    """

    service = ReadOnlyPlanningMCPService(
        validated_handoff,
        source_plan_hash=source_plan_hash,
        scenario_id=scenario_id,
        expected_snapshot_id=expected_snapshot_id,
        expected_hospital_model_id=expected_hospital_model_id,
        facade=facade,
    )
    server = create_mcp_server(service=service)

    @server.tool(description=_PLANNING_TOOL_DESCRIPTIONS[GET_CLINICAL_ACTIVITY_CONTEXT])
    def get_clinical_activity_context(
        activity_ids: list[str],
    ) -> dict[str, Any]:
        return service.invoke(
            GET_CLINICAL_ACTIVITY_CONTEXT,
            {"activity_ids": activity_ids},
        )

    @server.tool(
        description=_PLANNING_TOOL_DESCRIPTIONS[GET_ACTIVITY_DURATION_EVIDENCE]
    )
    def get_activity_duration_evidence(
        activity_ids: list[str],
        scenario_id: str,
        expected_snapshot_id: str,
    ) -> dict[str, Any]:
        return service.invoke(
            GET_ACTIVITY_DURATION_EVIDENCE,
            {
                "activity_ids": activity_ids,
                "scenario_id": scenario_id,
                "expected_snapshot_id": expected_snapshot_id,
            },
        )

    # Kept as explicit attributes for runtime composition and tests. They
    # are server-owned state, not remotely mutable MCP inputs.
    server.planning_service = service
    return server


def run_planning_stdio_server(
    validated_handoff: object,
    **binding: Any,
) -> None:
    """Run the ten-tool planning server for an already validated handoff."""

    server = create_planning_mcp_server(validated_handoff, **binding)
    server.run(transport="stdio")


def _as_mapping(value: object) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    validated_raw = getattr(value, "raw", None)
    if isinstance(validated_raw, Mapping):
        # Direct support for handoff_validation.ValidatedHandoff without
        # importing that deterministic component into the MCP boundary.
        converted = validated_raw
    elif hasattr(value, "to_dict"):
        converted = value.to_dict()  # type: ignore[union-attr]
    elif hasattr(value, "model_dump"):
        converted = value.model_dump(mode="json")  # type: ignore[union-attr]
    elif is_dataclass(value):
        converted = asdict(value)
    else:
        raise TypeError(
            "validated_handoff must be a mapping, dataclass, or Pydantic model"
        )
    if not isinstance(converted, Mapping):
        raise TypeError("validated_handoff did not serialise to a mapping")
    return converted


def _validate_and_index_activities(
    handoff: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    raw_activities = handoff.get("activities")
    if (
        not isinstance(raw_activities, Sequence)
        or isinstance(raw_activities, (str, bytes))
        or not raw_activities
    ):
        raise ValueError("validated handoff requires a non-empty activities list")
    activities: dict[str, Mapping[str, Any]] = {}
    required_fields = {
        "activity_id",
        "activity_name",
        "activity_type",
        "phase_id",
        "responsible_agent_id",
        "responsible_service",
        "responsible_service_codes",
        "clinical_priority",
        "activation_status",
        "activity_duration",
    }
    for raw in raw_activities:
        if not isinstance(raw, Mapping):
            raise ValueError("handoff activity must be a mapping")
        missing = sorted(required_fields - set(raw))
        if missing:
            raise ValueError(
                "handoff activity is missing planning context fields: "
                + ", ".join(missing)
            )
        activity_id = str(raw["activity_id"]).strip()
        if not activity_id:
            raise ValueError("handoff activity_id cannot be empty")
        if activity_id in activities:
            raise ValueError("handoff contains duplicate activity IDs")
        duration = raw["activity_duration"]
        if not isinstance(duration, Mapping):
            if is_dataclass(duration):
                duration = asdict(duration)
            elif hasattr(duration, "model_dump"):
                duration = duration.model_dump(mode="json")
            else:
                raise ValueError("ActivityDuration must be mapping-compatible")
        ClinicalActivityDurationContext.model_validate(duration)
        activities[activity_id] = raw
    return activities


def _normalise_priority(value: Any) -> Literal["critical", "urgent", "routine"]:
    if isinstance(value, int) and not isinstance(value, bool):
        return {1: "critical", 2: "urgent", 3: "routine"}.get(value, "routine")
    text = str(value or "").strip().lower()
    if text in {"critical", "urgent", "routine"}:
        return text  # type: ignore[return-value]
    if text == "1":
        return "critical"
    if text == "2":
        return "urgent"
    return "routine"


def _activity_source_codes(
    activity: Mapping[str, Any],
    activity_type: str,
) -> tuple[tuple[str, str], ...]:
    candidates: set[tuple[str, str]] = {
        ("ACTIVITY_TYPE", activity_type),
    }
    agent_id = str(activity.get("responsible_agent_id") or "").strip()
    if agent_id:
        candidates.add(("SERVICE_ID", agent_id))
    for value in (
        *activity.get("responsible_service_codes", ()),
        *activity.get("priority_provenance", ()),
    ):
        text = str(value).strip()
        code_system, separator, code = text.partition(":")
        normalised_system = code_system.strip().upper()
        normalised_code = code.strip()
        if separator and normalised_system in _CODE_SYSTEMS and normalised_code:
            candidates.add((normalised_system, normalised_code))
    return tuple(sorted(candidates))


def _resource_domain_for_kind(resource_kind: str) -> str:
    return _DOMAIN_BY_RESOURCE_KIND.get(resource_kind, "care_location")


def _classify_resource_service(
    *,
    resource_domain: str,
    placement_phase: str | None,
    care_location_vs_bed: str,
    allow_intrinsic: bool,
) -> DurationEvidenceRole:
    domain = resource_domain.strip().lower()
    phase = (placement_phase or "").strip().lower()
    if (
        domain in _PLACEMENT_DOMAINS
        or care_location_vs_bed in {"bed", "care_location"}
        or "inpatient" in phase
    ):
        return DurationEvidenceRole.PLACEMENT_DWELL
    if domain == "recovery" or "recovery" in phase:
        return DurationEvidenceRole.RECOVERY
    if allow_intrinsic and domain in _INTRINSIC_REFERENCE_DOMAINS:
        return DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
    return DurationEvidenceRole.RESOURCE_HOLD


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        _canonical_json(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canonical_json(value.model_dump(mode="python"))
    if is_dataclass(value):
        return _canonical_json(asdict(value))
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_json(child)
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (set, frozenset)):
        return sorted(
            (_canonical_json(child) for child in value),
            key=lambda child: json.dumps(
                child,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    if isinstance(value, (list, tuple)):
        return [_canonical_json(child) for child in value]
    if hasattr(value, "value") and isinstance(value.value, (str, int)):
        return value.value
    return value
