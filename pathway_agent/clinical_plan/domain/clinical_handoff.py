"""Frozen clinical outputs and the legacy V7 clinical-to-resource contract."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pathway_agent.clinical_plan.domain.clinical_semantics import (
    ClinicalSemanticValidationResult,
    require_semantic_validation,
    validate_integrated_plan_semantics,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareDeliveryMode,
    ClinicalPathwayFrame,
    PathwayRoute,
    PathwayRouteStatus,
)
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityDuration,
    ActivityDurationStatus,
    ClinicalActivity,
    ClinicalTreatmentPlan,
)
from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError

INTEGRATED_CLINICAL_HANDOFF_SCHEMA_VERSION = "integrated-clinical-plan/3.0.0"


@dataclass(frozen=True, slots=True)
class FrozenIntegratedRoutePlanV1:
    """Resource-agnostic snapshot of one validated Integrator route result."""

    route_id: str
    route_status: str
    activation_condition: str
    final_activities: tuple[JsonDict, ...]
    clinical_flow: JsonDict

    @property
    def activity_ids(self) -> tuple[str, ...]:
        return tuple(
            str(activity.get("activity_id") or "") for activity in self.final_activities
        )

    def validate(self) -> None:
        if not self.route_id or self.route_status not in {"active", "conditional"}:
            raise SchemaValidationError(
                "FrozenIntegratedRoutePlanV1 has invalid route identity"
            )
        if self.route_status == "conditional" and not self.activation_condition:
            raise SchemaValidationError(
                f"Conditional integrated route {self.route_id} requires activation"
            )
        if self.route_status == "active" and self.activation_condition:
            raise SchemaValidationError(
                f"Active integrated route {self.route_id} cannot have activation"
            )
        if not self.final_activities or not all(self.activity_ids):
            raise SchemaValidationError(
                f"Integrated route {self.route_id} requires identified final activities"
            )
        if len(self.activity_ids) != len(set(self.activity_ids)):
            raise SchemaValidationError(
                f"Integrated route {self.route_id} repeats a final activity"
            )

        for activity in self.final_activities:
            mapping = _integrated_mapping(
                activity.get("pathway_mapping"),
                f"activity {activity.get('activity_id')} pathway_mapping",
            )
            if str(mapping.get("route_id") or "") != self.route_id:
                raise SchemaValidationError(
                    f"Integrated activity {activity.get('activity_id')} is outside "
                    f"route {self.route_id}"
                )
        _validate_frozen_clinical_flow(
            self.clinical_flow,
            route_id=self.route_id,
            expected_activity_ids=self.activity_ids,
        )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "route_id": self.route_id,
            "route_status": self.route_status,
            "activation_condition": self.activation_condition,
            "final_activities": copy.deepcopy(list(self.final_activities)),
            "clinical_flow": copy.deepcopy(self.clinical_flow),
        }


@dataclass(frozen=True, slots=True)
class FrozenIntegratedClinicalPlanHandoffV1:
    """Compact frozen clinical output containing activities and executable flow.

    This contract deliberately preserves the Integrator's route-local clinical
    semantics without review rationale, care-need provenance or a projection into
    resource-scheduling concepts.
    """

    handoff_id: str
    pseudonymous_case_id: str
    clinical_content_hash: str
    routes: tuple[FrozenIntegratedRoutePlanV1, ...]
    validation_status: str
    requires_clinician_validation: bool
    frozen_at: str
    schema_version: str = INTEGRATED_CLINICAL_HANDOFF_SCHEMA_VERSION

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, object],
    ) -> FrozenIntegratedClinicalPlanHandoffV1:
        if not isinstance(data, Mapping):
            raise SchemaValidationError(
                "Integrated clinical handoff must be mapping-compatible"
            )
        routes = []
        for position, value in enumerate(
            _integrated_sequence(data.get("routes"), "routes"),
            start=1,
        ):
            route = _integrated_mapping(value, f"routes[{position}]")
            activities = tuple(
                copy.deepcopy(
                    _integrated_mapping(
                        activity, f"routes[{position}].final_activities"
                    )
                )
                for activity in _integrated_sequence(
                    route.get("final_activities"),
                    f"routes[{position}].final_activities",
                )
            )
            routes.append(
                FrozenIntegratedRoutePlanV1(
                    route_id=str(route.get("route_id") or ""),
                    route_status=str(route.get("route_status") or ""),
                    activation_condition=str(route.get("activation_condition") or ""),
                    final_activities=activities,
                    clinical_flow=copy.deepcopy(
                        _integrated_mapping(
                            route.get("clinical_flow"),
                            f"routes[{position}].clinical_flow",
                        )
                    ),
                )
            )
        handoff = cls(
            handoff_id=str(data.get("handoff_id") or ""),
            pseudonymous_case_id=str(data.get("pseudonymous_case_id") or ""),
            clinical_content_hash=str(data.get("clinical_content_hash") or ""),
            routes=tuple(routes),
            validation_status=str(data.get("validation_status") or ""),
            requires_clinician_validation=(
                data.get("requires_clinician_validation") is True
            ),
            frozen_at=str(data.get("frozen_at") or ""),
            schema_version=str(data.get("schema_version") or ""),
        )
        handoff.validate()
        return handoff

    @property
    def final_activities(self) -> tuple[JsonDict, ...]:
        return tuple(
            activity for route in self.routes for activity in route.final_activities
        )

    def validate(self) -> None:
        if (
            not self.handoff_id
            or not self.pseudonymous_case_id
            or len(self.clinical_content_hash) != 64
            or not self.validation_status
            or not self.routes
        ):
            raise SchemaValidationError(
                "FrozenIntegratedClinicalPlanHandoffV1 is incomplete"
            )
        if self.schema_version != INTEGRATED_CLINICAL_HANDOFF_SCHEMA_VERSION:
            raise SchemaValidationError(
                "Integrated clinical handoff has an unsupported schema version"
            )
        if not self.requires_clinician_validation:
            raise SchemaValidationError(
                "Integrated clinical handoff must preserve clinician validation status"
            )
        frozen_at = datetime.fromisoformat(self.frozen_at)
        if frozen_at.tzinfo is None or frozen_at.utcoffset() is None:
            raise SchemaValidationError(
                "Integrated clinical handoff frozen_at must be timezone-aware"
            )
        route_ids = [route.route_id for route in self.routes]
        if len(route_ids) != len(set(route_ids)):
            raise SchemaValidationError(
                "Integrated clinical handoff contains duplicate route IDs"
            )
        for route in self.routes:
            route.validate()
        activity_ids = [
            activity_id for route in self.routes for activity_id in route.activity_ids
        ]
        if len(activity_ids) != len(set(activity_ids)):
            raise SchemaValidationError(
                "Integrated clinical handoff contains duplicate global activity IDs"
            )

        computed_hash = compute_integrated_clinical_handoff_hash_v1(self)
        if self.clinical_content_hash != computed_hash:
            raise SchemaValidationError(
                "Integrated clinical handoff content hash does not match its routes"
            )
        if self.handoff_id != f"clinical-handoff-{computed_hash[:20]}":
            raise SchemaValidationError(
                "Integrated clinical handoff ID does not match its content hash"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "handoff_id": self.handoff_id,
            "pseudonymous_case_id": self.pseudonymous_case_id,
            "clinical_content_hash": self.clinical_content_hash,
            "routes": [route.to_dict() for route in self.routes],
            "validation_status": self.validation_status,
            "requires_clinician_validation": self.requires_clinician_validation,
            "frozen_at": self.frozen_at,
            "schema_version": self.schema_version,
        }


def canonical_integrated_clinical_handoff_payload_v1(
    handoff_or_payload: object,
) -> JsonDict:
    """Return the resource-agnostic Integrator content covered by the hash."""

    raw = to_jsonable(handoff_or_payload)
    if not isinstance(raw, Mapping):
        raise SchemaValidationError(
            "Integrated clinical handoff hash input must be mapping-compatible"
        )
    schema_version = str(raw.get("schema_version") or "")
    if schema_version != INTEGRATED_CLINICAL_HANDOFF_SCHEMA_VERSION:
        raise SchemaValidationError(
            "Integrated clinical handoff hash input has an unsupported schema version"
        )
    routes = raw.get("routes")
    if not isinstance(routes, list) or not routes:
        raise SchemaValidationError(
            "Integrated clinical handoff hash input requires routes"
        )
    return {
        "pseudonymous_case_id": str(raw.get("pseudonymous_case_id") or ""),
        "routes": copy.deepcopy(routes),
        "validation_status": str(raw.get("validation_status") or ""),
        "requires_clinician_validation": (
            raw.get("requires_clinician_validation") is True
        ),
        "schema_version": schema_version,
    }


def compute_integrated_clinical_handoff_hash_v1(
    handoff_or_payload: object,
) -> str:
    return _canonical_hash(
        canonical_integrated_clinical_handoff_payload_v1(handoff_or_payload)
    )


def build_integrated_clinical_handoff(
    final_plan: ClinicalTreatmentPlan,
    *,
    frozen_at: datetime | str | None = None,
) -> FrozenIntegratedClinicalPlanHandoffV1:
    """Freeze the compact route-aware boundary required by resource planning."""

    final_plan.validate()
    routes = []
    for route_plan in final_plan.route_plans:
        route_plan.validate()
        routes.append(
            FrozenIntegratedRoutePlanV1(
                route_id=route_plan.route_id,
                route_status=route_plan.route_status,
                activation_condition=route_plan.activation_condition,
                final_activities=tuple(
                    _integrated_handoff_activity_payload(activity)
                    for activity in route_plan.final_activities
                ),
                clinical_flow=_integrated_handoff_flow_payload(
                    route_plan.clinical_flow
                ),
            )
        )

    pseudonymous_case_id = (
        "case-" + hashlib.sha256(final_plan.case_id.encode("utf-8")).hexdigest()[:20]
    )
    canonical_payload = {
        "pseudonymous_case_id": pseudonymous_case_id,
        "routes": [route.to_dict() for route in routes],
        "validation_status": final_plan.validation_status,
        "requires_clinician_validation": final_plan.requires_clinician_validation,
        "schema_version": INTEGRATED_CLINICAL_HANDOFF_SCHEMA_VERSION,
    }
    clinical_content_hash = compute_integrated_clinical_handoff_hash_v1(
        canonical_payload
    )
    handoff = FrozenIntegratedClinicalPlanHandoffV1(
        handoff_id=f"clinical-handoff-{clinical_content_hash[:20]}",
        pseudonymous_case_id=pseudonymous_case_id,
        clinical_content_hash=clinical_content_hash,
        routes=tuple(routes),
        validation_status=final_plan.validation_status,
        requires_clinician_validation=final_plan.requires_clinician_validation,
        frozen_at=_normalise_integrated_frozen_at(frozen_at),
    )
    handoff.validate()
    return handoff


def _integrated_handoff_activity_payload(
    activity: ClinicalActivity,
) -> JsonDict:
    """Remove planning provenance that has no resource-stage execution meaning."""

    payload = copy.deepcopy(activity.to_runtime_dict())
    mapping = _integrated_mapping(
        payload.get("pathway_mapping"),
        f"activity {activity.activity_id} pathway_mapping",
    )
    payload["pathway_mapping"] = {
        "route_id": str(mapping.get("route_id") or ""),
    }
    payload["clinical_timing"]["duration"] = {
        "status": activity.timing.duration.status.value,
        "minutes_per_occurrence": activity.timing.duration.minutes_per_occurrence,
        "occurrence_count": activity.timing.duration.occurrence_count,
    }
    payload["decision_status"] = activity.decision_status.value
    dependencies = payload.get("dependencies")
    if isinstance(dependencies, Mapping):
        compact_dependencies = copy.deepcopy(dict(dependencies))
        compact_dependencies.pop("care_need_ids", None)
        payload["dependencies"] = compact_dependencies
    return payload


def _integrated_handoff_flow_payload(flow: object) -> JsonDict:
    """Keep executable graph facts while dropping Integrator review rationale."""

    edges = getattr(flow, "edges")
    parallel_groups = getattr(flow, "parallel_groups")
    return {
        "edges": [
            {
                "from_activity_id": edge.from_activity_id,
                "to_activity_id": edge.to_activity_id,
                "relation": edge.relation,
                "condition": edge.condition,
            }
            for edge in edges
        ],
        "parallel_groups": [
            {
                "group_id": group.group_id,
                "activity_ids": list(group.activity_ids),
            }
            for group in parallel_groups
        ],
    }


def _validate_frozen_clinical_flow(
    flow: Mapping[str, object],
    *,
    route_id: str,
    expected_activity_ids: tuple[str, ...],
) -> None:
    known_ids = set(expected_activity_ids)
    edge_pairs: set[tuple[str, str]] = set()
    for edge_value in _integrated_sequence(
        flow.get("edges"),
        "clinical_flow.edges",
    ):
        edge = _integrated_mapping(edge_value, "activity flow edge")
        referenced_ids = {
            str(edge.get("from_activity_id") or ""),
            str(edge.get("to_activity_id") or ""),
        }
        if "" in referenced_ids or referenced_ids - known_ids:
            raise SchemaValidationError(
                f"Integrated route {route_id} edge has unknown activities"
            )
        from_id = str(edge["from_activity_id"])
        to_id = str(edge["to_activity_id"])
        pair = (from_id, to_id)
        if from_id == to_id or pair in edge_pairs:
            raise SchemaValidationError(
                f"Integrated route {route_id} has an invalid or duplicate edge"
            )
        edge_pairs.add(pair)
        relation = str(edge.get("relation") or "")
        condition = str(edge.get("condition") or "").strip()
        if relation == "required_before" and condition:
            raise SchemaValidationError("Required clinical flow edge has a condition")
        if relation == "conditional_before" and not condition:
            raise SchemaValidationError(
                "Conditional clinical flow edge lacks a condition"
            )
        if relation not in {"required_before", "conditional_before"}:
            raise SchemaValidationError("Clinical flow edge has an unknown relation")
    for group_value in _integrated_sequence(
        flow.get("parallel_groups"),
        "clinical_flow.parallel_groups",
    ):
        group = _integrated_mapping(group_value, "clinical flow parallel group")
        activity_ids = set(
            _integrated_text_sequence(
                group.get("activity_ids"), "parallel group activity_ids"
            )
        )
        if not activity_ids or activity_ids - known_ids:
            raise SchemaValidationError(
                f"Integrated route {route_id} parallel group has unknown activities"
            )


def _integrated_mapping(value: object, location: str) -> JsonDict:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{location} must be an object")
    return {str(key): child for key, child in value.items()}


def _integrated_sequence(value: object, location: str) -> list[object]:
    if not isinstance(value, (list, tuple)):
        raise SchemaValidationError(f"{location} must be an array")
    return list(value)


def _integrated_text_sequence(value: object, location: str) -> list[str]:
    values = _integrated_sequence(value, location)
    result = [str(item).strip() for item in values]
    if not result or not all(result) or len(result) != len(set(result)):
        raise SchemaValidationError(f"{location} must contain unique non-empty IDs")
    return result


def _normalise_integrated_frozen_at(value: datetime | str | None) -> str:
    if value is None:
        parsed = datetime.now(UTC)
    elif isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SchemaValidationError("frozen_at must be timezone-aware")
    return parsed.astimezone(UTC).isoformat()


_CANONICAL_CLINICAL_PLAN_FIELDS_V7 = (
    "pseudonymous_case_id",
    "route_graph",
    "activities",
    "temporal_edges",
    "conditions",
    "placement_envelopes",
    "unresolved_fields",
    "semantic_validation_digest",
    "schema_version",
)


def canonical_clinical_plan_payload_v7(
    handoff_or_payload: object,
) -> JsonDict:
    """Return the immutable clinical semantics covered by ``source_plan_hash``.

    ``planning_anchor`` is intentionally outside the clinical hash, as are
    operational provenance records.  A Phase-2 condition activation is an
    operational overlay, not a new clinical decision, so its mutable
    ``state`` and ``activated_at`` are normalised to the Phase-1 frozen state.
    This makes the helper suitable both for the original handoff and for a
    validated condition-activation overlay.
    """

    raw = to_jsonable(handoff_or_payload)
    if not isinstance(raw, Mapping):
        raise SchemaValidationError(
            "Canonical clinical hash input must be mapping-compatible"
        )
    missing = [
        field_name
        for field_name in _CANONICAL_CLINICAL_PLAN_FIELDS_V7
        if field_name not in raw
    ]
    if missing:
        raise SchemaValidationError(
            "Canonical clinical hash input is missing: " + ", ".join(missing)
        )

    payload = {
        field_name: to_jsonable(raw[field_name])
        for field_name in _CANONICAL_CLINICAL_PLAN_FIELDS_V7
    }
    if str(payload["schema_version"]) != SCHEMA_VERSION:
        raise SchemaValidationError(
            "Canonical clinical hash input requires schema version "
            f"{SCHEMA_VERSION}; regenerate older Phase-1 handoffs"
        )
    # ActivityDuration, including its authored rationale, is immutable V7
    # clinical content. There is deliberately no migration/default
    # normalisation for older handoffs: they must be regenerated by Phase 1.
    for activity in payload["activities"]:
        if not isinstance(activity, Mapping):
            raise SchemaValidationError(
                "Canonical clinical activities must be mapping-compatible"
            )
        duration = activity.get("activity_duration")
        if not isinstance(duration, Mapping):
            raise SchemaValidationError(
                "Canonical V7 activities require activity_duration"
            )
        if not str(duration.get("estimation_rationale") or "").strip():
            raise SchemaValidationError(
                "Canonical V7 activity_duration requires estimation_rationale"
            )
        clinical_window = activity.get("clinical_window")
        if (
            isinstance(clinical_window, Mapping)
            and "expected_duration_minutes" in clinical_window
        ):
            raise SchemaValidationError(
                "Canonical V7 clinical_window contains only timing bounds; "
                "duration belongs exclusively to activity_duration"
            )
    normalised_conditions: list[JsonDict] = []
    for condition in payload["conditions"]:
        if not isinstance(condition, Mapping):
            raise SchemaValidationError(
                "Canonical clinical conditions must be mapping-compatible"
            )
        item = dict(condition)
        item["state"] = "inactive"
        item.pop("activated_at", None)
        normalised_conditions.append(item)
    payload["conditions"] = normalised_conditions
    return payload


def compute_clinical_plan_hash_v7(handoff_or_payload: object) -> str:
    """Compute the canonical Phase-1 clinical plan digest for a V7 handoff."""

    return _canonical_hash(canonical_clinical_plan_payload_v7(handoff_or_payload))


@dataclass(frozen=True, slots=True)
class ConditionSpec:
    condition_id: str
    source_route_ids: list[str]
    source_need_ids: list[str]
    display_text: str
    state: str = "inactive"
    activation_source: str = "simulation_event"

    def validate(self) -> None:
        if (
            not self.condition_id
            or not self.display_text
            or not self.source_route_ids
            or not self.source_need_ids
        ):
            raise SchemaValidationError(
                "ConditionSpec requires ID, text, source routes and source needs"
            )
        if self.state not in {"inactive", "activated", "expired"}:
            raise SchemaValidationError(
                f"ConditionSpec {self.condition_id} has invalid state"
            )
        if self.activation_source != "simulation_event":
            raise SchemaValidationError(
                "Phase-2 conditions may only be activated by simulation events"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class ClinicalTimeWindow:
    status: str
    source_text: str
    earliest_start_offset_minutes: int | None = None
    latest_finish_offset_minutes: int | None = None

    def validate(self) -> None:
        if self.status not in {
            "RELATIVE_DEADLINE",
            "ASAP_WITHOUT_DEADLINE",
            "CLINICAL_WINDOW_UNSPECIFIED",
        }:
            raise SchemaValidationError("ClinicalTimeWindow has invalid status")
        for value in (
            self.earliest_start_offset_minutes,
            self.latest_finish_offset_minutes,
        ):
            if value is not None and value < 0:
                raise SchemaValidationError(
                    "ClinicalTimeWindow offsets cannot be negative"
                )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class ClinicalTemporalEdge:
    edge_id: str
    predecessor_activity_id: str
    successor_activity_id: str
    relation: str = "finish_to_start"
    minimum_lag_minutes: int = 0
    hard: bool = True
    provenance: str = "clinical_activity_dependency"

    def validate(self) -> None:
        if (
            not self.edge_id
            or not self.predecessor_activity_id
            or not self.successor_activity_id
        ):
            raise SchemaValidationError("ClinicalTemporalEdge requires IDs")
        if self.predecessor_activity_id == self.successor_activity_id:
            raise SchemaValidationError("ClinicalTemporalEdge cannot be a self-edge")
        if self.relation not in {"finish_to_start", "start_to_start"}:
            raise SchemaValidationError("ClinicalTemporalEdge has invalid relation")
        if self.minimum_lag_minutes < 0 or not self.provenance.strip():
            raise SchemaValidationError("ClinicalTemporalEdge has invalid semantics")

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class FrozenClinicalActivity:
    activity_id: str
    source_activity_id: str
    care_need_id: str
    route_ids: list[str]
    phase_id: str
    activity_name: str
    activity_type: str
    treatment_option_id: str
    responsible_agent_id: str
    responsible_service: str
    responsible_service_codes: list[str]
    semantic_scope_key: str
    clinical_priority: str
    priority_provenance: list[str]
    decision_status: str
    activation_status: str
    condition_id: str
    timing_text: str
    activity_duration: ActivityDuration = field(
        default_factory=ActivityDuration,
        kw_only=True,
    )
    clinical_window: ClinicalTimeWindow
    clinical_setting_or_location_need: str
    resource_requirements: list[str]
    monitoring_requirements: list[str]
    prerequisite_text: list[str]
    care_need_ids: list[str] = field(default_factory=list, kw_only=True)
    parallel_activity_ids: list[str] = field(default_factory=list, kw_only=True)

    def validate(self) -> None:
        required = (
            self.activity_id,
            self.source_activity_id,
            self.care_need_id,
            self.route_ids,
            self.phase_id,
            self.activity_name,
            self.activity_type,
            self.responsible_agent_id,
            self.responsible_service,
            self.responsible_service_codes,
            self.semantic_scope_key,
            self.priority_provenance,
        )
        if not all(required):
            raise SchemaValidationError("FrozenClinicalActivity is incomplete")
        if self.clinical_priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"Frozen activity {self.activity_id} has invalid priority"
            )
        if self.activation_status not in {"active", "conditional"}:
            raise SchemaValidationError(
                f"Frozen activity {self.activity_id} has invalid activation"
            )
        if self.activation_status == "conditional" and not self.condition_id:
            raise SchemaValidationError(
                f"Conditional frozen activity {self.activity_id} requires condition_id"
            )
        if self.activation_status == "active" and self.condition_id:
            raise SchemaValidationError(
                f"Active frozen activity {self.activity_id} cannot have condition_id"
            )
        # ``care_need_id`` remains the V7 compatibility field. Newly generated
        # handoffs also carry the complete mapping, while hand-constructed V7
        # fixtures/clients that omit it remain valid.
        if self.care_need_ids and (
            self.care_need_id not in self.care_need_ids
            or len(self.care_need_ids) != len(set(self.care_need_ids))
        ):
            raise SchemaValidationError(
                f"Frozen activity {self.activity_id} has invalid care-need mappings"
            )
        if self.activity_id in self.parallel_activity_ids or len(
            self.parallel_activity_ids
        ) != len(set(self.parallel_activity_ids)):
            raise SchemaValidationError(
                f"Frozen activity {self.activity_id} has invalid parallel activity IDs"
            )
        self.activity_duration.validate()
        self.clinical_window.validate()

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class FrozenPathwayRoute:
    route_id: str
    route_name: str
    route_type: str
    route_status: str
    condition_id: str
    disposition: str
    treatment_option_id: str
    phase_ids: list[str]
    care_need_ids: list[str]
    activity_ids: list[str]

    def validate(self) -> None:
        if (
            not self.route_id
            or not self.route_name
            or not self.route_type
            or not self.route_status
            or not self.disposition
            or not self.treatment_option_id
            or not self.phase_ids
            or not self.care_need_ids
        ):
            raise SchemaValidationError("FrozenPathwayRoute is incomplete")
        if self.route_status == "conditional" and not self.condition_id:
            raise SchemaValidationError(
                f"Conditional route {self.route_id} requires condition_id"
            )
        if self.route_status == "active" and self.condition_id:
            raise SchemaValidationError(
                f"Active route {self.route_id} cannot have condition_id"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class ClinicalPlacementEnvelope:
    placement_episode_id: str
    source_route_ids: list[str]
    lead_service: str
    secondary_services: list[str]
    episode_priority: str
    minimum_care_level: str
    hard_capabilities: list[str]
    preferred_capabilities: list[str]
    forbidden_capabilities: list[str]
    isolation_required: bool
    isolation_requirements: list[str]
    monitoring_requirements: list[str]
    specialist_response_requirements: list[str]
    move_allowed: bool
    step_down_trigger: str
    minimum_dwell_minutes: int
    maximum_transfers: int
    provenance: list[str]

    def validate(self) -> None:
        if (
            not self.placement_episode_id
            or not self.source_route_ids
            or not self.lead_service
            or not self.episode_priority
            or not self.minimum_care_level
            or not self.provenance
        ):
            raise SchemaValidationError("ClinicalPlacementEnvelope is incomplete")
        if self.episode_priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"Placement {self.placement_episode_id} has invalid priority"
            )
        if self.minimum_dwell_minutes < 0 or self.maximum_transfers < 0:
            raise SchemaValidationError(
                f"Placement {self.placement_episode_id} has invalid movement limits"
            )
        if not self.move_allowed and self.maximum_transfers:
            raise SchemaValidationError(
                f"Placement {self.placement_episode_id} forbids moves but permits transfers"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class FrozenClinicalPlanHandoffV7:
    """Immutable simulation contract; it intentionally contains no PatientState."""

    handoff_id: str
    pseudonymous_case_id: str
    source_plan_hash: str
    planning_anchor: str
    timezone: str
    freeze_mode: str
    simulation_only: bool
    route_graph: list[FrozenPathwayRoute]
    activities: list[FrozenClinicalActivity]
    temporal_edges: list[ClinicalTemporalEdge]
    conditions: list[ConditionSpec]
    placement_envelopes: list[ClinicalPlacementEnvelope]
    unresolved_fields: list[str]
    semantic_validation_digest: str
    provenance: JsonDict
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: JsonDict) -> FrozenClinicalPlanHandoffV7:
        """Rehydrate the exported JSON contract without consulting Phase 1."""

        received_schema_version = str(data.get("schema_version") or "")
        if received_schema_version != SCHEMA_VERSION:
            raise SchemaValidationError(
                "FrozenClinicalPlanHandoffV7 requires schema version "
                f"{SCHEMA_VERSION}; regenerate older Phase-1 handoffs"
            )
        activities = []
        for item in data.get("activities", []):
            row = dict(item)
            row.setdefault("care_need_ids", [str(row.get("care_need_id") or "")])
            row.pop("allow_parallel", None)
            row.setdefault("parallel_activity_ids", [])
            duration = row.get("activity_duration")
            if not isinstance(duration, Mapping):
                raise SchemaValidationError(
                    "FrozenClinicalPlanHandoffV7 activities require activity_duration"
                )
            duration_data = dict(duration)
            try:
                duration_data["status"] = ActivityDurationStatus(
                    str(duration_data["status"])
                )
                row["activity_duration"] = ActivityDuration(**duration_data)
            except (KeyError, TypeError, ValueError) as exc:
                raise SchemaValidationError(
                    "FrozenClinicalPlanHandoffV7 contains invalid activity_duration"
                ) from exc
            try:
                row["clinical_window"] = ClinicalTimeWindow(
                    **dict(row["clinical_window"])
                )
                activities.append(FrozenClinicalActivity(**row))
            except (KeyError, TypeError, ValueError) as exc:
                raise SchemaValidationError(
                    "FrozenClinicalPlanHandoffV7 contains an invalid "
                    "clinical_window or activity field"
                ) from exc
        handoff = cls(
            handoff_id=str(data["handoff_id"]),
            pseudonymous_case_id=str(data["pseudonymous_case_id"]),
            source_plan_hash=str(data["source_plan_hash"]),
            planning_anchor=str(data["planning_anchor"]),
            timezone=str(data["timezone"]),
            freeze_mode=str(data["freeze_mode"]),
            simulation_only=bool(data["simulation_only"]),
            route_graph=[
                FrozenPathwayRoute(**dict(item)) for item in data.get("route_graph", [])
            ],
            activities=activities,
            temporal_edges=[
                ClinicalTemporalEdge(**dict(item))
                for item in data.get("temporal_edges", [])
            ],
            conditions=[
                ConditionSpec(**dict(item)) for item in data.get("conditions", [])
            ],
            placement_envelopes=[
                ClinicalPlacementEnvelope(**dict(item))
                for item in data.get("placement_envelopes", [])
            ],
            unresolved_fields=[str(item) for item in data.get("unresolved_fields", [])],
            semantic_validation_digest=str(data["semantic_validation_digest"]),
            provenance=dict(data.get("provenance", {})),
            schema_version=received_schema_version,
        )
        handoff.validate()
        return handoff

    def validate(self) -> None:
        if (
            not self.handoff_id
            or not self.pseudonymous_case_id
            or len(self.source_plan_hash) != 64
            or not self.semantic_validation_digest
        ):
            raise SchemaValidationError("FrozenClinicalPlanHandoffV7 is incomplete")
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaValidationError(
                f"FrozenClinicalPlanHandoffV7 requires schema version {SCHEMA_VERSION}"
            )
        if self.freeze_mode != "simulation_auto_frozen" or not self.simulation_only:
            raise SchemaValidationError(
                "The automated frozen handoff is valid for simulation only"
            )
        anchor = datetime.fromisoformat(self.planning_anchor)
        if anchor.tzinfo is None or anchor.utcoffset() is None:
            raise SchemaValidationError(
                "Handoff planning_anchor must be timezone-aware"
            )
        if self.timezone != "Europe/London":
            raise SchemaValidationError(
                "Handoff display timezone must be Europe/London"
            )
        if not self.route_graph or not self.activities:
            raise SchemaValidationError("Handoff requires routes and activities")

        route_ids = {route.route_id for route in self.route_graph}
        activity_ids = {activity.activity_id for activity in self.activities}
        condition_ids = {condition.condition_id for condition in self.conditions}
        if len(route_ids) != len(self.route_graph):
            raise SchemaValidationError("Handoff contains duplicate route IDs")
        if len(activity_ids) != len(self.activities):
            raise SchemaValidationError("Handoff contains duplicate activity IDs")
        if len(condition_ids) != len(self.conditions):
            raise SchemaValidationError("Handoff contains duplicate condition IDs")
        for condition in self.conditions:
            condition.validate()
            if set(condition.source_route_ids) - route_ids:
                raise SchemaValidationError(
                    f"Condition {condition.condition_id} references unknown routes"
                )
        for activity in self.activities:
            activity.validate()
            if set(activity.route_ids) - route_ids:
                raise SchemaValidationError(
                    f"Activity {activity.activity_id} references unknown routes"
                )
            if activity.condition_id and activity.condition_id not in condition_ids:
                raise SchemaValidationError(
                    f"Activity {activity.activity_id} references unknown condition"
                )
            if set(activity.parallel_activity_ids) - activity_ids:
                raise SchemaValidationError(
                    f"Activity {activity.activity_id} has unknown parallel activities"
                )
        activity_by_id = {
            activity.activity_id: activity for activity in self.activities
        }
        for activity in self.activities:
            for parallel_id in activity.parallel_activity_ids:
                if (
                    activity.activity_id
                    not in activity_by_id[parallel_id].parallel_activity_ids
                ):
                    raise SchemaValidationError(
                        f"Parallel authorisation between {activity.activity_id} and "
                        f"{parallel_id} must be symmetric"
                    )
        for route in self.route_graph:
            route.validate()
            if set(route.activity_ids) - activity_ids:
                raise SchemaValidationError(
                    f"Route {route.route_id} references unknown activities"
                )
            if route.condition_id and route.condition_id not in condition_ids:
                raise SchemaValidationError(
                    f"Route {route.route_id} references unknown condition"
                )
        for edge in self.temporal_edges:
            edge.validate()
            if {
                edge.predecessor_activity_id,
                edge.successor_activity_id,
            } - activity_ids:
                raise SchemaValidationError(
                    f"Temporal edge {edge.edge_id} references unknown activities"
                )
        successors: dict[str, set[str]] = {
            activity_id: set() for activity_id in activity_ids
        }
        for edge in self.temporal_edges:
            successors[edge.predecessor_activity_id].add(edge.successor_activity_id)
        for activity in self.activities:
            for parallel_id in activity.parallel_activity_ids:
                if _has_activity_path(
                    successors, activity.activity_id, parallel_id
                ) or _has_activity_path(successors, parallel_id, activity.activity_id):
                    raise SchemaValidationError(
                        f"Parallel authorisation between {activity.activity_id} and "
                        f"{parallel_id} conflicts with a temporal dependency path"
                    )
        for placement in self.placement_envelopes:
            placement.validate()
            if set(placement.source_route_ids) - route_ids:
                raise SchemaValidationError(
                    f"Placement {placement.placement_episode_id} references unknown routes"
                )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


def build_frozen_clinical_handoff(
    *,
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
    final_plan: ClinicalTreatmentPlan,
    planning_anchor: datetime | str | None = None,
    semantic_validation: ClinicalSemanticValidationResult | None = None,
) -> FrozenClinicalPlanHandoffV7:
    """Build the only authoritative input accepted by resource planning."""

    semantic_validation = semantic_validation or validate_integrated_plan_semantics(
        pathway_frame,
        final_plan,
    )
    require_semantic_validation(semantic_validation)
    anchor = _normalise_planning_anchor(planning_anchor)
    pseudonymous_case_id = (
        "case-" + hashlib.sha256(pathway_frame.case_id.encode("utf-8")).hexdigest()[:20]
    )

    condition_by_text = _build_conditions(pathway_frame)
    source_to_frozen_id = {
        activity.activity_id: _stable_activity_id(
            pseudonymous_case_id,
            activity,
        )
        for activity in final_plan.integrated_activities
    }
    parallel_by_source_id: dict[str, set[str]] = {
        activity_id: set() for activity_id in source_to_frozen_id
    }
    for route_plan in final_plan.route_plans:
        for group in route_plan.clinical_flow.parallel_groups:
            for activity_id in group.activity_ids:
                parallel_by_source_id[activity_id].update(
                    other_id
                    for other_id in group.activity_ids
                    if other_id != activity_id
                )
    activities = [
        _freeze_activity(
            activity,
            frozen_activity_id=source_to_frozen_id[activity.activity_id],
            route_ids=[activity.pathway_mapping.route_id],
            parallel_activity_ids=[
                source_to_frozen_id[other_id]
                for other_id in sorted(parallel_by_source_id[activity.activity_id])
            ],
            condition_by_text=condition_by_text,
            service_result=service_result,
        )
        for activity in final_plan.integrated_activities
    ]
    activity_by_need: dict[str, list[str]] = {}
    for activity in activities:
        for need_id in activity.care_need_ids:
            activity_by_need.setdefault(need_id, []).append(activity.activity_id)

    route_graph = [
        _freeze_route(
            route,
            condition_by_text=condition_by_text,
            activity_by_need=activity_by_need,
        )
        for route in pathway_frame.routes
    ]
    temporal_edges = _build_temporal_edges(
        final_plan.route_plans,
        source_to_frozen_id=source_to_frozen_id,
    )
    placement_envelopes = [
        _build_placement_envelope(
            route,
            frozen_route=next(
                item for item in route_graph if item.route_id == route.route_id
            ),
            activities=activities,
            service_result=service_result,
            pseudonymous_case_id=pseudonymous_case_id,
        )
        for route in pathway_frame.routes
        if any(
            item.route_id == route.route_id and item.activity_ids
            for item in route_graph
        )
    ]
    unresolved_fields = sorted(
        {
            f"activity:{activity.activity_id}:clinical_window"
            for activity in activities
            if activity.clinical_window.status == "CLINICAL_WINDOW_UNSPECIFIED"
        }
        | {
            f"activity:{activity.activity_id}:activity_duration_occurrences"
            for activity in activities
            if (
                activity.activity_duration.status == ActivityDurationStatus.ESTIMATED
                and activity.activity_duration.occurrence_count != 1
            )
        }
        | {
            f"activity:{activity.activity_id}:activity_duration"
            for activity in activities
            if activity.activity_duration.status == ActivityDurationStatus.UNKNOWN
        }
        | {
            f"placement:{placement.placement_episode_id}:step_down_trigger"
            for placement in placement_envelopes
            if placement.step_down_trigger == "CLINICAL_STEP_DOWN_TRIGGER_UNSPECIFIED"
        }
    )

    canonical_payload = {
        "pseudonymous_case_id": pseudonymous_case_id,
        "route_graph": [item.to_dict() for item in route_graph],
        "activities": [item.to_dict() for item in activities],
        "temporal_edges": [item.to_dict() for item in temporal_edges],
        "conditions": [item.to_dict() for item in condition_by_text.values()],
        "placement_envelopes": [item.to_dict() for item in placement_envelopes],
        "unresolved_fields": unresolved_fields,
        "semantic_validation_digest": semantic_validation.digest,
        "schema_version": SCHEMA_VERSION,
    }
    source_plan_hash = compute_clinical_plan_hash_v7(canonical_payload)
    handoff = FrozenClinicalPlanHandoffV7(
        handoff_id=f"handoff-{source_plan_hash[:20]}",
        pseudonymous_case_id=pseudonymous_case_id,
        source_plan_hash=source_plan_hash,
        planning_anchor=anchor,
        timezone="Europe/London",
        freeze_mode="simulation_auto_frozen",
        simulation_only=True,
        route_graph=route_graph,
        activities=activities,
        temporal_edges=temporal_edges,
        conditions=list(condition_by_text.values()),
        placement_envelopes=placement_envelopes,
        unresolved_fields=unresolved_fields,
        semantic_validation_digest=semantic_validation.digest,
        provenance={
            "builder": "deterministic_phase1_handoff_v7",
            "source_plan_schema_version": final_plan.schema_version,
            "source_pathway_schema_version": pathway_frame.schema_version,
            "clinical_validation_status": final_plan.validation_status,
            "human_approval_claimed": False,
        },
    )
    handoff.validate()
    serialised = json.dumps(
        handoff.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
    )
    if pathway_frame.case_id and pathway_frame.case_id in serialised:
        raise SchemaValidationError("Frozen handoff leaked the source case identifier")
    return handoff


def _build_conditions(
    frame: ClinicalPathwayFrame,
) -> dict[str, ConditionSpec]:
    routes_by_text: dict[str, list[str]] = {}
    needs_by_text: dict[str, list[str]] = {}
    for route in frame.routes:
        if route.route_status == PathwayRouteStatus.CONDITIONAL:
            routes_by_text.setdefault(route.activation_condition, []).append(
                route.route_id
            )
    for need in frame.care_needs:
        if need.activation_condition:
            needs_by_text.setdefault(need.activation_condition, []).append(need.need_id)
    result: dict[str, ConditionSpec] = {}
    for display_text in sorted(needs_by_text):
        condition_id = (
            "condition-" + hashlib.sha256(display_text.encode("utf-8")).hexdigest()[:20]
        )
        result[display_text] = ConditionSpec(
            condition_id=condition_id,
            source_route_ids=sorted(routes_by_text.get(display_text, [])),
            source_need_ids=sorted(needs_by_text[display_text]),
            display_text=display_text,
        )
    return result


def _freeze_activity(
    activity: ClinicalActivity,
    *,
    frozen_activity_id: str,
    route_ids: list[str],
    parallel_activity_ids: list[str],
    condition_by_text: dict[str, ConditionSpec],
    service_result: ServiceIdentificationResult,
) -> FrozenClinicalActivity:
    care_need_ids = list(activity.pathway_mapping.care_need_ids)
    if not care_need_ids:
        raise SchemaValidationError(
            f"Activity {activity.activity_id} must map to at least one care need "
            "before the resource handoff"
        )
    primary_need_id = care_need_ids[0]
    priority, priority_provenance = _priority_for_need(
        primary_need_id,
        service_result,
    )
    condition = condition_by_text.get(activity.activation_condition)
    return FrozenClinicalActivity(
        activity_id=frozen_activity_id,
        source_activity_id=activity.activity_id,
        care_need_id=primary_need_id,
        care_need_ids=care_need_ids,
        route_ids=route_ids,
        phase_id=activity.phase_id,
        activity_name=activity.activity_name,
        activity_type=activity.activity_type.value,
        treatment_option_id=activity.treatment_option_id,
        responsible_agent_id=activity.responsible_agent_id,
        responsible_service=activity.responsible_service,
        responsible_service_codes=_service_codes_for_need(
            primary_need_id,
            activity.responsible_service,
            service_result,
        ),
        semantic_scope_key=activity.semantic_scope_key,
        clinical_priority=priority,
        priority_provenance=priority_provenance,
        decision_status=activity.decision_status.value,
        activation_status=activity.activation_status.value,
        condition_id=condition.condition_id if condition else "",
        timing_text=activity.timing.clinical_window or activity.timing.urgency,
        activity_duration=ActivityDuration(
            status=activity.activity_duration.status,
            minutes_per_occurrence=(activity.activity_duration.minutes_per_occurrence),
            occurrence_count=activity.activity_duration.occurrence_count,
            estimation_rationale=(activity.activity_duration.estimation_rationale),
        ),
        clinical_window=_parse_time_window(activity.timing.clinical_window),
        clinical_setting_or_location_need=(activity.clinical_setting_or_location_need),
        resource_requirements=list(activity.resource_needs_for_next_layer),
        monitoring_requirements=list(activity.monitoring),
        prerequisite_text=list(activity.prerequisites),
        parallel_activity_ids=parallel_activity_ids,
    )


def _has_activity_path(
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


def _freeze_route(
    route: PathwayRoute,
    *,
    condition_by_text: dict[str, ConditionSpec],
    activity_by_need: dict[str, list[str]],
) -> FrozenPathwayRoute:
    condition = condition_by_text.get(route.activation_condition)
    activity_ids = list(
        dict.fromkeys(
            activity_id
            for need_id in route.care_need_ids
            for activity_id in activity_by_need.get(need_id, [])
        )
    )
    return FrozenPathwayRoute(
        route_id=route.route_id,
        route_name=route.route_name,
        route_type=route.route_type.value,
        route_status=route.route_status.value,
        condition_id=condition.condition_id if condition else "",
        disposition=route.expected_care_delivery_sequence[-1].value,
        treatment_option_id=route.treatment_option_id,
        phase_ids=list(route.phase_ids),
        care_need_ids=list(route.care_need_ids),
        activity_ids=activity_ids,
    )


def _build_temporal_edges(
    route_plans: list[object],
    *,
    source_to_frozen_id: dict[str, str],
) -> list[ClinicalTemporalEdge]:
    """Project Integrator dependencies into required execution gates."""

    edges: list[ClinicalTemporalEdge] = []
    seen: set[tuple[str, str, str]] = set()
    for route_plan in route_plans:
        for dependency in route_plan.clinical_flow.dependencies:
            predecessor_id = source_to_frozen_id[dependency.predecessor_activity_id]
            successor_id = source_to_frozen_id[dependency.successor_activity_id]
            key = (predecessor_id, successor_id, "finish_to_start")
            if key in seen or predecessor_id == successor_id:
                continue
            seen.add(key)
            edge_hash = hashlib.sha256("|".join(key).encode()).hexdigest()[:20]
            edges.append(
                ClinicalTemporalEdge(
                    edge_id=f"edge-{edge_hash}",
                    predecessor_activity_id=predecessor_id,
                    successor_activity_id=successor_id,
                    relation="finish_to_start",
                    hard=True,
                    provenance=(
                        f"route_mdt_activity_integration:{route_plan.route_id}"
                    ),
                )
            )
    return edges


def _build_placement_envelope(
    route: PathwayRoute,
    *,
    frozen_route: FrozenPathwayRoute,
    activities: list[FrozenClinicalActivity],
    service_result: ServiceIdentificationResult,
    pseudonymous_case_id: str,
) -> ClinicalPlacementEnvelope:
    route_activities = [
        activity
        for activity in activities
        if activity.activity_id in frozen_route.activity_ids
    ]
    route_need_ids = set(route.care_need_ids)
    route_services = [
        (service, assignment)
        for service in service_result.selected_services
        for assignment in service.route_assignments
        if assignment.route_id == route.route_id
        and route_need_ids.intersection(assignment.supports_need_ids)
    ]
    priority_order = {"critical": 0, "urgent": 1, "routine": 2}
    role_order = {"lead": 0, "core": 1, "supporting": 2}
    route_services.sort(
        key=lambda item: (
            role_order[item[1].team_role],
            priority_order[item[1].priority],
            item[0].candidate_id,
        )
    )
    lead_service = (
        route_services[0][0].candidate_id
        if route_services
        else route_activities[0].responsible_service
    )
    episode_priority = (
        min(
            (assignment.priority for _, assignment in route_services),
            key=priority_order.__getitem__,
        )
        if route_services
        else route_activities[0].clinical_priority
    )
    resource_requirements = _dedupe(
        value
        for activity in route_activities
        for value in activity.resource_requirements
    )
    setting_requirements = _dedupe(
        activity.clinical_setting_or_location_need
        for activity in route_activities
        if activity.clinical_setting_or_location_need
    )
    isolation_requirements = [
        value
        for value in [*resource_requirements, *setting_requirements]
        if "isolat" in value.casefold()
    ]
    inpatient = _route_is_inpatient(route)
    episode_hash = hashlib.sha256(
        f"{pseudonymous_case_id}|{route.route_id}".encode()
    ).hexdigest()[:20]
    return ClinicalPlacementEnvelope(
        placement_episode_id=f"placement-{episode_hash}",
        source_route_ids=[route.route_id],
        lead_service=lead_service,
        secondary_services=[service.candidate_id for service, _ in route_services[1:]],
        episode_priority=episode_priority,
        minimum_care_level=_minimum_care_level(route),
        hard_capabilities=_structured_placement_capabilities(
            route,
            route_activities=route_activities,
        ),
        preferred_capabilities=_structured_preferred_capabilities(setting_requirements),
        forbidden_capabilities=[],
        isolation_required=bool(isolation_requirements),
        isolation_requirements=_dedupe(isolation_requirements),
        monitoring_requirements=_structured_monitoring_capabilities(
            [
                value
                for activity in route_activities
                for value in activity.monitoring_requirements
            ]
        ),
        specialist_response_requirements=_dedupe(
            activity.responsible_service for activity in route_activities
        ),
        move_allowed=inpatient,
        step_down_trigger="CLINICAL_STEP_DOWN_TRIGGER_UNSPECIFIED",
        minimum_dwell_minutes=0,
        maximum_transfers=2 if inpatient else 0,
        provenance=[
            f"pathway_route:{route.route_id}",
            "hard_capabilities:deterministic_structured_clinical_envelope",
            (
                "unparsed_resource_text:" + " | ".join(resource_requirements)
                if resource_requirements
                else "unparsed_resource_text:none"
            ),
            "movement_policy:simulation_default_from_route_disposition",
        ],
    )


def _priority_for_need(
    need_id: str,
    service_result: ServiceIdentificationResult,
) -> tuple[str, list[str]]:
    services = [
        service
        for service in service_result.selected_services
        if need_id in service.supports_need_ids
    ]
    if not services:
        raise SchemaValidationError(
            f"Cannot freeze priority without a selected service for care need {need_id}"
        )
    rank = {"critical": 0, "urgent": 1, "routine": 2}
    priority = min((service.priority for service in services), key=rank.__getitem__)
    provenance = sorted(
        f"{service.candidate_id}:{service.priority}"
        for service in services
        if service.priority == priority
    )
    return priority, provenance


def _service_codes_for_need(
    need_id: str,
    responsible_service: str,
    service_result: ServiceIdentificationResult,
) -> list[str]:
    """Expose only exact codes selected from the clinical service registry."""

    matches = [
        service
        for service in service_result.selected_services
        if need_id in service.supports_need_ids
        and service.service_name == responsible_service
    ]
    if not matches:
        matches = [
            service
            for service in service_result.selected_services
            if need_id in service.supports_need_ids
        ]
    return _dedupe(
        service.code for service in sorted(matches, key=lambda item: item.code)
    )


def _stable_activity_id(
    pseudonymous_case_id: str,
    activity: ClinicalActivity,
) -> str:
    identity = {
        "pseudonymous_case_id": pseudonymous_case_id,
        "care_need_ids": list(activity.pathway_mapping.care_need_ids),
        "responsible_agent_id": activity.responsible_agent_id,
        "semantic_scope_key": activity.semantic_scope_key,
        "activity_type": activity.activity_type.value,
    }
    return "clinical-activity-" + _canonical_hash(identity)[:20]


def _parse_time_window(
    text: str,
) -> ClinicalTimeWindow:
    normalised = " ".join(text.strip().casefold().split())
    match = re.search(
        r"\bwithin\s+(\d+)\s*(minute|minutes|hour|hours|day|days)\b",
        normalised,
    )
    if match:
        amount = int(match.group(1))
        unit = match.group(2)
        multiplier = (
            1 if unit.startswith("minute") else 60 if unit.startswith("hour") else 1440
        )
        return ClinicalTimeWindow(
            status="RELATIVE_DEADLINE",
            source_text=text,
            earliest_start_offset_minutes=0,
            latest_finish_offset_minutes=amount * multiplier,
        )
    if normalised in {"immediately", "as soon as possible", "asap"}:
        return ClinicalTimeWindow(
            status="ASAP_WITHOUT_DEADLINE",
            source_text=text,
            earliest_start_offset_minutes=0,
        )
    return ClinicalTimeWindow(
        status="CLINICAL_WINDOW_UNSPECIFIED",
        source_text=text,
    )


def _minimum_care_level(route: PathwayRoute) -> str:
    if CareDeliveryMode.CRITICAL_CARE in route.expected_care_delivery_sequence:
        return "critical_care"
    if CareDeliveryMode.INPATIENT in route.expected_care_delivery_sequence:
        return "inpatient_ward"
    if CareDeliveryMode.SHORT_STAY_OBSERVATION in route.expected_care_delivery_sequence:
        return "observation"
    return "ambulatory"


def _route_is_inpatient(route: PathwayRoute) -> bool:
    return bool(
        set(route.expected_care_delivery_sequence)
        & {
            CareDeliveryMode.CRITICAL_CARE,
            CareDeliveryMode.INPATIENT,
            CareDeliveryMode.SHORT_STAY_OBSERVATION,
        }
    )


def _structured_placement_capabilities(
    route: PathwayRoute,
    *,
    route_activities: list[FrozenClinicalActivity],
) -> list[str]:
    """Translate only closed-vocabulary clinical facts into hard capabilities."""

    capabilities: list[str] = []
    if _route_is_inpatient(route):
        capabilities.append("inpatient_bed")
    if CareDeliveryMode.CRITICAL_CARE in route.expected_care_delivery_sequence:
        capabilities.extend(["critical_care", "level_3"])

    searchable = " ".join(
        [
            *(
                activity.clinical_setting_or_location_need
                for activity in route_activities
            ),
            *(
                item
                for activity in route_activities
                for item in activity.monitoring_requirements
            ),
        ]
    ).casefold()
    for marker, capability in (
        ("telemetry", "telemetry"),
        ("isolation", "isolation"),
        ("negative pressure", "negative_pressure"),
        ("oxygen", "oxygen"),
    ):
        if marker in searchable:
            capabilities.append(capability)
    return _dedupe(capabilities)


def _structured_preferred_capabilities(values: Iterable[str]) -> list[str]:
    searchable = " ".join(values).casefold()
    result: list[str] = []
    for marker, capability in (
        ("rehabilitation", "rehabilitation"),
        ("observation", "observation"),
    ):
        if marker in searchable:
            result.append(capability)
    return result


def _structured_monitoring_capabilities(values: Iterable[str]) -> list[str]:
    searchable = " ".join(values).casefold()
    result: list[str] = []
    for marker, capability in (
        ("telemetry", "telemetry"),
        ("continuous cardiac", "telemetry"),
        ("transport monitor", "transport_monitor"),
    ):
        if marker in searchable:
            result.append(capability)
    return _dedupe(result)


def _normalise_planning_anchor(value: datetime | str | None) -> str:
    if value is None:
        parsed = datetime.now(UTC)
    elif isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SchemaValidationError("planning_anchor must be timezone-aware")
    return parsed.astimezone(UTC).isoformat()


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            to_jsonable(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _dedupe(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))
