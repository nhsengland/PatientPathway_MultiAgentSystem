"""Compile a frozen clinical handoff into resource-domain work."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any, Protocol

from pydantic import BaseModel

from pathway_agent.resource_management.domain.handoff_validation import (
    HandoffValidationError,
    HandoffValidator,
)
from pathway_agent.resource_management.domain.models import (
    ClinicalPlacementEnvelope,
    CompiledPathway,
    ConditionSpec,
    ConditionState,
    DurationDecisionBasis,
    OperationalActivity,
    OperationalDurationDecision,
    RequirementTemplate,
    ResourceMappingRule,
    ResourceRequirement,
    ResultTurnaroundEstimate,
    TemporalEdge,
    TemporalRelation,
)


class RequirementRuleProvider(Protocol):
    """Narrow read-only contract used by the compiler."""

    def lookup_requirement_rules(self, **query: Any) -> Any: ...


_INFORMATIONAL_TYPES = frozenset(
    {
        "patient_education",
        "shared_decision_making",
        "consent_and_capacity",
        "safety_netting",
        "supported_self_management",
    }
)


class OperationalPathwayCompiler:
    """Compile clinical intent without making new clinical decisions.

    Mapping is fail-closed: free-text ``resource_requirements`` are retained as
    provenance only and never interpreted as resource codes.
    """

    component_id = "operational_pathway_compiler_v7"

    def __init__(
        self,
        mapping_rules: Sequence[ResourceMappingRule | Mapping[str, Any]] = (),
    ) -> None:
        self._rules = tuple(
            rule
            if isinstance(rule, ResourceMappingRule)
            else ResourceMappingRule.model_validate(rule)
            for rule in mapping_rules
        )
        self._handoff_validator = HandoffValidator()

    def compile(
        self,
        handoff: Any,
        *,
        duration_decisions: Sequence[OperationalDurationDecision] = (),
        result_turnaround_by_activity: Mapping[
            str,
            ResultTurnaroundEstimate | Mapping[str, Any],
        ]
        | None = None,
    ) -> CompiledPathway:
        raw = self._handoff_validator.validate(handoff).raw
        handoff_id = _required_text(raw, "handoff_id")
        case_id = _required_text(raw, "pseudonymous_case_id")
        clinical_hash = _required_text(raw, "source_plan_hash")
        if len(clinical_hash) != 64:
            raise HandoffValidationError(
                "source clinical plan hash must be a SHA-256 digest"
            )
        _required_text(raw, "semantic_validation_digest")
        anchor = _parse_aware_datetime(
            raw.get("planning_anchor"), field_name="planning_anchor"
        )
        if str(raw.get("schema_version") or "") != "7.0.0":
            raise HandoffValidationError("Phase 2 requires schema_version 7.0.0")
        if raw.get("simulation_only") is not True:
            raise HandoffValidationError(
                "only a simulation_only frozen handoff may be auto-scheduled"
            )
        if raw.get("freeze_mode") != "simulation_auto_frozen":
            raise HandoffValidationError("unsupported clinical freeze_mode")

        conditions = tuple(
            self._condition(item) for item in _sequence(raw.get("conditions"))
        )
        condition_states = {
            condition.condition_id: condition.state for condition in conditions
        }
        condition_activation_times = {
            condition.condition_id: condition.activated_at
            for condition in conditions
            if condition.activated_at is not None
        }
        route_ids = {
            _required_text(_as_mapping(route), "route_id")
            for route in _sequence(raw.get("route_graph"))
        }
        if not route_ids:
            raise HandoffValidationError("handoff has no authoritative routes")
        for condition_item in _sequence(raw.get("conditions")):
            condition_raw = _as_mapping(condition_item)
            source_routes = set(_text_tuple(condition_raw.get("source_route_ids")))
            if not source_routes or not source_routes.issubset(route_ids):
                raise HandoffValidationError(
                    f"condition {condition_raw.get('condition_id')} has unknown routes"
                )

        raw_activities = tuple(_sequence(raw.get("activities")))
        decisions = _duration_decision_index(
            raw_activities,
            duration_decisions,
        )
        turnaround_estimates = _result_turnaround_index(
            raw_activities,
            result_turnaround_by_activity or {},
        )
        activities: list[OperationalActivity] = []
        for item in raw_activities:
            activity_raw = _as_mapping(item)
            activity_routes = set(_text_tuple(activity_raw.get("route_ids")))
            if not activity_routes or not activity_routes.issubset(route_ids):
                raise HandoffValidationError(
                    f"activity {activity_raw.get('activity_id')} has unknown routes"
                )
            activities.append(
                self._activity(
                    activity_raw,
                    anchor=anchor,
                    condition_states=condition_states,
                    condition_activation_times=condition_activation_times,
                    duration_decision=decisions[
                        _required_text(activity_raw, "activity_id")
                    ],
                    result_turnaround=turnaround_estimates.get(
                        _required_text(activity_raw, "activity_id")
                    ),
                )
            )

        if not activities:
            raise HandoffValidationError("handoff contains no clinical activities")
        edges = tuple(self._edge(item) for item in _sequence(raw.get("temporal_edges")))
        envelopes = tuple(
            self._placement_envelope(item)
            for item in _sequence(raw.get("placement_envelopes"))
        )
        return CompiledPathway(
            clinical_plan_hash=clinical_hash,
            handoff_id=handoff_id,
            pseudonymous_case_id=case_id,
            planning_anchor=anchor,
            timezone=_required_text(raw, "timezone"),
            activities=tuple(activities),
            temporal_edges=edges,
            conditions=conditions,
            placement_envelopes=envelopes,
        )

    def _activity(
        self,
        raw: Mapping[str, Any],
        *,
        anchor: datetime,
        condition_states: Mapping[str, ConditionState],
        condition_activation_times: Mapping[str, datetime],
        duration_decision: OperationalDurationDecision,
        result_turnaround: ResultTurnaroundEstimate | None,
    ) -> OperationalActivity:
        activity_id = _required_text(raw, "activity_id")
        activity_type = _required_text(raw, "activity_type").lower()
        activation_status = _required_text(raw, "activation_status").lower()
        condition_id = _optional_text(raw.get("condition_id"))
        if activation_status not in {"active", "conditional"}:
            raise HandoffValidationError(
                f"activity {activity_id} has invalid activation status"
            )
        if activation_status == "conditional" and not condition_id:
            raise HandoffValidationError(
                f"conditional activity {activity_id} has no condition_id"
            )
        if condition_id and condition_id not in condition_states:
            raise HandoffValidationError(
                f"activity {activity_id} references unknown condition {condition_id}"
            )
        if activation_status == "active" and condition_id:
            raise HandoffValidationError(
                f"active activity {activity_id} cannot carry a condition"
            )

        earliest, latest, window_status = _clinical_window(
            raw.get("clinical_window"),
            anchor=anchor,
        )
        if duration_decision.activity_id != activity_id:
            raise HandoffValidationError(
                f"duration decision does not match activity {activity_id}"
            )
        duration = duration_decision.unconstrained_minutes_per_occurrence
        if condition_id and condition_id in condition_activation_times:
            earliest = max(earliest, condition_activation_times[condition_id])
        service_codes = frozenset(
            {
                *_service_codes(raw.get("responsible_service")),
                *_service_codes(raw.get("responsible_service_codes")),
            }
        )
        procedure_codes = frozenset(
            str(code).strip()
            for code in _sequence(raw.get("procedure_codes"))
            if str(code).strip()
        )
        rules = self._matching_rules(
            activity_type=activity_type,
            service_codes=service_codes,
            procedure_codes=procedure_codes,
        )
        informational = bool(raw.get("informational")) or (
            activity_type in _INFORMATIONAL_TYPES
        )
        requirements: list[ResourceRequirement] = []
        for rule in rules:
            for index, template in enumerate(rule.requirements):
                requirement = self._requirement(
                    activity_id,
                    template,
                    duration=duration,
                    rule=rule,
                    index=index,
                )
                if requirement is not None:
                    requirements.append(requirement)
        mapping_status = (
            "mapped"
            if requirements
            else "not_required"
            if informational
            else "unmapped"
        )
        routes = sorted(
            str(route_id).strip()
            for route_id in _sequence(raw.get("route_ids"))
            if str(route_id).strip()
        )
        priority_provenance = tuple(
            str(value)
            for value in _sequence(raw.get("priority_provenance"))
            if str(value).strip()
        )
        provenance = (
            *priority_provenance,
            *(
                f"unparsed_resource_text:{value}"
                for value in _sequence(raw.get("resource_requirements"))
                if str(value).strip()
            ),
        )
        return OperationalActivity(
            activity_id=activity_id,
            source_activity_id=_required_text(raw, "source_activity_id"),
            care_need_id=_required_text(raw, "care_need_id"),
            route_id=routes[0] if routes else "route:unspecified",
            activity_type=activity_type,
            title=_required_text(raw, "activity_name"),
            priority=_normalise_priority(raw.get("clinical_priority", 3)),
            priority_provenance="; ".join(priority_provenance)
            or "frozen_clinical_handoff",
            activation_status=activation_status,
            condition_id=condition_id,
            informational=informational,
            parallel_activity_ids=tuple(
                str(value)
                for value in _sequence(raw.get("parallel_activity_ids"))
                if str(value).strip()
            ),
            earliest_start=earliest,
            latest_finish=latest,
            clinical_window_status=window_status,
            duration_minutes=duration,
            occurrence_count=duration_decision.occurrence_count,
            recurrence_pattern=(
                dict(raw.get("recurrence_pattern"))
                if isinstance(raw.get("recurrence_pattern"), Mapping)
                else None
            ),
            duration_decision_id=duration_decision.decision_id,
            duration_status=duration_decision.clinical_status,
            configuration_blocked_reason=(
                duration_decision.configuration_blocked_reason
                or _recurrence_blocking_reason(
                    duration_decision.occurrence_count,
                )
            ),
            result_turnaround_minutes=(
                result_turnaround.minutes if result_turnaround else 0
            ),
            result_turnaround_evidence_id=(
                result_turnaround.evidence_id if result_turnaround else None
            ),
            result_turnaround_measure=(
                result_turnaround.measure if result_turnaround else None
            ),
            result_turnaround_provenance=(
                result_turnaround.provenance if result_turnaround else None
            ),
            result_turnaround_rationale=(
                result_turnaround.rationale if result_turnaround else None
            ),
            requirements=tuple(requirements),
            mapping_status=mapping_status,
            source_provenance=provenance,
        )

    def _matching_rules(
        self,
        *,
        activity_type: str,
        service_codes: frozenset[str],
        procedure_codes: frozenset[str],
    ) -> tuple[ResourceMappingRule, ...]:
        matched: list[ResourceMappingRule] = []
        for rule in self._rules:
            if not rule.active:
                continue
            selectors = (
                bool(rule.activity_types),
                bool(rule.service_codes),
                bool(rule.procedure_codes),
            )
            if not any(selectors):
                continue
            if rule.activity_types and activity_type not in rule.activity_types:
                continue
            if rule.service_codes and not (service_codes & rule.service_codes):
                continue
            if rule.procedure_codes and not (procedure_codes & rule.procedure_codes):
                continue
            matched.append(rule)
        return tuple(sorted(matched, key=lambda item: item.mapping_id))

    @staticmethod
    def _requirement(
        activity_id: str,
        template: RequirementTemplate,
        *,
        duration: int | None,
        rule: ResourceMappingRule,
        index: int,
    ) -> ResourceRequirement | None:
        requirement_duration = (
            template.duration_minutes
            if template.duration_minutes is not None
            else duration
        )
        if requirement_duration is None:
            return None
        digest = sha256(
            f"{activity_id}|{rule.mapping_id}|{index}|"
            f"{template.resource_kind.value}".encode()
        ).hexdigest()[:20]
        return ResourceRequirement(
            requirement_id=f"req:{digest}",
            activity_id=activity_id,
            resource_kind=template.resource_kind,
            quantity=template.quantity,
            duration_minutes=requirement_duration,
            start_offset_minutes=template.start_offset_minutes,
            hard=template.hard,
            required_capabilities=template.required_capabilities,
            preferred_capabilities=template.preferred_capabilities,
            forbidden_capabilities=template.forbidden_capabilities,
            alternative_group=template.alternative_group,
            placement_phase=template.placement_phase,
            mapping_id=rule.mapping_id,
            mapping_provenance=f"{rule.provenance}@{rule.version}",
        )

    @staticmethod
    def _condition(item: Any) -> ConditionSpec:
        raw = _as_mapping(item)
        routes = _text_tuple(raw.get("source_route_ids"))
        return ConditionSpec(
            condition_id=_required_text(raw, "condition_id"),
            source_route_id=routes[0] if routes else None,
            source_route_ids=routes,
            source_need_ids=tuple(
                str(value)
                for value in _sequence(raw.get("source_need_ids"))
                if str(value).strip()
            ),
            display_text=_required_text(raw, "display_text"),
            state=ConditionState(_required_text(raw, "state").lower()),
            activation_source=_required_text(raw, "activation_source"),
            activated_at=(
                _parse_aware_datetime(
                    raw.get("activated_at"), field_name="activated_at"
                )
                if raw.get("activated_at")
                else None
            ),
        )

    @staticmethod
    def _edge(item: Any) -> TemporalEdge:
        raw = _as_mapping(item)
        relation = _required_text(raw, "relation").lower()
        return TemporalEdge(
            predecessor_activity_id=_required_text(raw, "predecessor_activity_id"),
            successor_activity_id=_required_text(raw, "successor_activity_id"),
            relation=TemporalRelation(relation),
            minimum_lag_minutes=_nonnegative_int(
                raw.get("minimum_lag_minutes"),
                default=0,
            ),
        )

    @staticmethod
    def _placement_envelope(item: Any) -> ClinicalPlacementEnvelope:
        raw = _as_mapping(item)
        return ClinicalPlacementEnvelope(
            placement_episode_id=_required_text(raw, "placement_episode_id"),
            source_route_ids=_text_tuple(raw.get("source_route_ids")),
            lead_service_id=_required_text(raw, "lead_service"),
            secondary_service_ids=_text_tuple(raw.get("secondary_services")),
            episode_priority=_normalise_priority(raw.get("episode_priority", 3)),
            minimum_care_level=_required_text(raw, "minimum_care_level"),
            hard_capabilities=frozenset(_text_tuple(raw.get("hard_capabilities"))),
            preferred_capabilities=frozenset(
                _text_tuple(raw.get("preferred_capabilities"))
            ),
            forbidden_capabilities=frozenset(
                _text_tuple(raw.get("forbidden_capabilities"))
            ),
            isolation_required=bool(
                raw.get("isolation_required", False)
                or _text_tuple(raw.get("isolation_requirements"))
            ),
            monitoring_requirements=frozenset(
                _text_tuple(raw.get("monitoring_requirements"))
            ),
            specialist_response_requirements=frozenset(
                _text_tuple(raw.get("specialist_response_requirements"))
            ),
            move_allowed=bool(raw.get("move_allowed", True)),
            step_down_trigger=_optional_text(raw.get("step_down_trigger")),
            minimum_dwell_minutes=_nonnegative_int(
                raw.get("minimum_dwell_minutes"), default=0
            ),
            maximum_transfers=_nonnegative_int(raw.get("maximum_transfers"), default=2),
        )


def clinical_only_duration_decisions(
    handoff: Any,
) -> tuple[OperationalDurationDecision, ...]:
    """Build the explicit deterministic-baseline duration artifacts.

    This is intentionally not a fallback used by prompt mode. It preserves
    each V7 ClinicalAgent duration exactly and leaves unknown values blocked.
    """

    raw = HandoffValidator().validate(handoff).raw
    activities = tuple(_sequence(raw.get("activities")))
    indexed = _duration_decision_index(activities, ())
    return tuple(
        indexed[_required_text(_as_mapping(item), "activity_id")] for item in activities
    )


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, Mapping):
            return result
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(value)
    raise HandoffValidationError(
        f"expected mapping-compatible handoff object, got {type(value).__name__}"
    )


def _sequence(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        return (value,)
    if isinstance(value, Mapping):
        return tuple(value.values())
    if isinstance(value, Iterable):
        return tuple(value)
    return (value,)


def _required_text(
    raw: Mapping[str, Any],
    key: str,
) -> str:
    value = raw.get(key)
    if value is not None and str(value).strip():
        return str(value).strip()
    raise HandoffValidationError(f"missing required handoff field {key}")


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value).strip()
    return result or None


def _text_tuple(value: Any) -> tuple[str, ...]:
    return tuple(str(item).strip() for item in _sequence(value) if str(item).strip())


def _parse_aware_datetime(value: Any, *, field_name: str) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        try:
            result = datetime.fromisoformat(value)
        except ValueError as exc:
            raise HandoffValidationError(f"{field_name} is not ISO-8601") from exc
    else:
        raise HandoffValidationError(f"{field_name} is required")
    if result.tzinfo is None or result.utcoffset() is None:
        raise HandoffValidationError(f"{field_name} must be timezone-aware")
    return result.astimezone(UTC)


def _clinical_window(
    value: Any,
    *,
    anchor: datetime,
) -> tuple[datetime, datetime | None, str]:
    raw = _as_mapping(value)
    earliest_offset = raw.get("earliest_start_offset_minutes")
    latest_offset = raw.get("latest_finish_offset_minutes")
    earliest = anchor + timedelta(minutes=_nonnegative_int(earliest_offset, default=0))
    latest = (
        anchor + timedelta(minutes=_nonnegative_int(latest_offset, default=0))
        if latest_offset is not None
        else None
    )
    status = _required_text(raw, "status")
    return earliest, latest, status


def _duration_decision_index(
    raw_activities: Sequence[Any],
    supplied: Sequence[OperationalDurationDecision],
) -> dict[str, OperationalDurationDecision]:
    activity_rows = tuple(_as_mapping(item) for item in raw_activities)
    activity_ids = tuple(_required_text(row, "activity_id") for row in activity_rows)
    if supplied:
        decisions = {item.activity_id: item for item in supplied}
        if len(decisions) != len(supplied):
            raise HandoffValidationError(
                "duration decisions contain duplicate activity IDs"
            )
        if set(decisions) != set(activity_ids):
            raise HandoffValidationError(
                "duration decisions must cover every handoff activity exactly once"
            )
        return decisions
    return {
        activity_id: _clinical_only_duration_decision(row)
        for activity_id, row in zip(activity_ids, activity_rows, strict=True)
    }


def _result_turnaround_index(
    raw_activities: Sequence[Any],
    supplied: Mapping[
        str,
        ResultTurnaroundEstimate | Mapping[str, Any],
    ],
) -> dict[str, ResultTurnaroundEstimate]:
    activity_ids = {
        _required_text(_as_mapping(item), "activity_id") for item in raw_activities
    }
    unknown = sorted(set(supplied) - activity_ids)
    if unknown:
        raise HandoffValidationError(
            "result turnaround references unknown activities: " + ", ".join(unknown)
        )
    result: dict[str, ResultTurnaroundEstimate] = {}
    for activity_id, value in supplied.items():
        try:
            estimate = (
                value
                if isinstance(value, ResultTurnaroundEstimate)
                else ResultTurnaroundEstimate.model_validate(value)
            )
        except ValueError as exc:
            raise HandoffValidationError(
                f"activity {activity_id} has invalid result turnaround"
            ) from exc
        if estimate.activity_id != activity_id:
            raise HandoffValidationError(
                f"result turnaround key {activity_id} does not match "
                f"{estimate.activity_id}"
            )
        result[activity_id] = estimate
    return result


def _clinical_only_duration_decision(
    raw: Mapping[str, Any],
) -> OperationalDurationDecision:
    activity_id = _required_text(raw, "activity_id")
    duration = _as_mapping(raw.get("activity_duration"))
    raw_status = duration.get("status")
    status = str(getattr(raw_status, "value", raw_status) or "").strip().upper()
    if not status:
        raise HandoffValidationError(
            f"activity {activity_id} is missing duration status"
        )
    if status not in {"ESTIMATED", "UNKNOWN", "NOT_APPLICABLE"}:
        raise HandoffValidationError(
            f"activity {activity_id} has invalid duration status {status}"
        )
    minutes = duration.get("minutes_per_occurrence")
    occurrence_count = duration.get("occurrence_count")
    rationale = _required_text(duration, "estimation_rationale")
    if minutes is not None and (
        isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 1
    ):
        raise HandoffValidationError(
            f"activity {activity_id} duration minutes must be a positive integer"
        )
    if occurrence_count is not None and (
        isinstance(occurrence_count, bool)
        or not isinstance(occurrence_count, int)
        or occurrence_count < 1
    ):
        raise HandoffValidationError(
            f"activity {activity_id} occurrence_count must be a positive integer"
        )
    if status == "ESTIMATED" and minutes is None:
        raise HandoffValidationError(
            f"activity {activity_id} ESTIMATED duration has no minutes"
        )
    if status != "ESTIMATED" and minutes is not None:
        raise HandoffValidationError(
            f"activity {activity_id} {status} duration contains minutes"
        )
    blocking = (
        None
        if minutes is not None
        else (
            "clinical activity is explicitly not applicable"
            if status == "NOT_APPLICABLE"
            else "unconstrained execution duration is unresolved"
        )
    )
    digest = sha256(
        f"{activity_id}|{status}|{minutes}|{occurrence_count}|{rationale}".encode()
    ).hexdigest()[:20]
    return OperationalDurationDecision(
        decision_id=f"duration:{digest}",
        activity_id=activity_id,
        clinical_status=status,
        clinical_minutes_per_occurrence=minutes,
        unconstrained_minutes_per_occurrence=minutes,
        occurrence_count=occurrence_count,
        basis=DurationDecisionBasis.CLINICAL,
        rationale=rationale,
        agent_ids=("deterministic_clinical_duration_baseline",),
        configuration_blocked_reason=blocking,
    )


def _recurrence_blocking_reason(
    occurrence_count: int | None,
) -> str | None:
    if occurrence_count == 1:
        return None
    if occurrence_count is None:
        return "occurrence_count is unknown; repeated scheduling is not supported"
    return (
        f"occurrence_count={occurrence_count} cannot be flattened; repeated "
        "scheduling is not supported"
    )


def _normalise_priority(value: Any) -> int:
    aliases = {
        "critical": 1,
        "immediate": 1,
        "urgent": 2,
        "high": 2,
        "routine": 3,
        "normal": 3,
        "low": 4,
        "elective": 4,
        "optional": 5,
    }
    if isinstance(value, str) and not value.strip().isdigit():
        return aliases.get(value.strip().lower(), 3)
    try:
        return min(5, max(1, int(value)))
    except (TypeError, ValueError):
        return 3


def _nonnegative_int(value: Any, *, default: int) -> int:
    if value is None or value == "":
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _service_codes(value: Any) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        return frozenset({value.strip()}) if value.strip() else frozenset()
    if isinstance(value, Mapping):
        candidates = (
            value.get("service_code"),
            value.get("code"),
            value.get("msc_code"),
            value.get("tfc_code"),
            value.get("service_id"),
        )
        return frozenset(str(item).strip() for item in candidates if item)
    return frozenset(
        str(item).strip() for item in _sequence(value) if str(item).strip()
    )


def _edge_references(item: Any) -> frozenset[str]:
    raw = _as_mapping(item)
    predecessor = raw.get("predecessor_activity_id")
    successor = raw.get("successor_activity_id")
    return frozenset(str(value) for value in (predecessor, successor) if value)
