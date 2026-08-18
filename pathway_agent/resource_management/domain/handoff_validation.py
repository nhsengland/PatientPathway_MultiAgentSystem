"""Integrity firewall for the frozen clinical handoff."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from pathway_agent.clinical_plan.domain.clinical_handoff import (
    compute_clinical_plan_hash_v7,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CONDITION_STATES = frozenset({"inactive", "activated", "expired"})
_DECISION_STATUSES = frozenset(
    {
        "recommended",
        "pending_responsible_clinician_confirmation",
        "pending_patient_decision_or_consent",
        "confirmed",
        "not_applicable",
    }
)


class HandoffValidationError(ValueError):
    """The frozen clinical handoff is structurally or semantically invalid."""


@dataclass(frozen=True, slots=True)
class ValidatedHandoff:
    """Small validation result consumed by the operational compiler."""

    raw: Mapping[str, Any]
    source_plan_hash: str
    planning_anchor: datetime


class HandoffValidator:
    """Verify the v7 freeze contract and its canonical content digest.

    This component is deliberately deterministic. It does not repair malformed
    references or infer missing branch semantics.
    """

    component_id = "handoff_validator_v7"

    def validate(self, handoff: Any) -> ValidatedHandoff:
        raw = _as_mapping(handoff)
        self._validate_freeze_and_anchor(raw)
        route_by_id = self._validate_routes(raw)
        condition_by_id = self._validate_conditions(raw, route_by_id)
        activity_by_id = self._validate_activities(
            raw,
            route_by_id=route_by_id,
            condition_by_id=condition_by_id,
        )
        self._validate_route_activity_reciprocity(route_by_id, activity_by_id)
        self._validate_edges(raw, activity_by_id)
        self._validate_placements(raw, route_by_id)

        supplied_hash = _required_text(raw, "source_plan_hash")
        if not _SHA256_RE.fullmatch(supplied_hash):
            raise HandoffValidationError(
                "source_plan_hash must be a lowercase SHA-256 digest"
            )
        try:
            computed_hash = compute_clinical_plan_hash_v7(raw)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise HandoffValidationError(
                f"cannot compute canonical source_plan_hash: {exc}"
            ) from exc
        if supplied_hash != computed_hash:
            raise HandoffValidationError(
                "source_plan_hash does not match canonical frozen clinical content"
            )
        expected_handoff_id = f"handoff-{supplied_hash[:20]}"
        if _required_text(raw, "handoff_id") != expected_handoff_id:
            raise HandoffValidationError(
                "handoff_id does not match the canonical source_plan_hash"
            )
        return ValidatedHandoff(
            raw=raw,
            source_plan_hash=supplied_hash,
            planning_anchor=_parse_aware_datetime(
                raw.get("planning_anchor"), "planning_anchor"
            ),
        )

    @staticmethod
    def _validate_freeze_and_anchor(raw: Mapping[str, Any]) -> None:
        if str(raw.get("schema_version") or "") != "7.0.0":
            raise HandoffValidationError("Phase 2 requires schema_version 7.0.0")
        if raw.get("freeze_mode") != "simulation_auto_frozen":
            raise HandoffValidationError(
                "Phase 2 requires simulation_auto_frozen freeze_mode"
            )
        if raw.get("simulation_only") is not True:
            raise HandoffValidationError(
                "only a simulation_only frozen handoff may be auto-scheduled"
            )
        if str(raw.get("timezone") or "") != "Europe/London":
            raise HandoffValidationError("handoff timezone must be Europe/London")
        _parse_aware_datetime(raw.get("planning_anchor"), "planning_anchor")
        _required_text(raw, "pseudonymous_case_id")
        digest = _required_text(raw, "semantic_validation_digest")
        if not _SHA256_RE.fullmatch(digest):
            raise HandoffValidationError(
                "semantic_validation_digest must be a lowercase SHA-256 digest"
            )

    @staticmethod
    def _validate_routes(
        raw: Mapping[str, Any],
    ) -> dict[str, Mapping[str, Any]]:
        routes = tuple(_mapping_sequence(raw.get("route_graph"), "route_graph"))
        if not routes:
            raise HandoffValidationError("handoff has no authoritative routes")
        result: dict[str, Mapping[str, Any]] = {}
        for route in routes:
            route_id = _required_text(route, "route_id")
            if route_id in result:
                raise HandoffValidationError(f"duplicate route_id {route_id}")
            route_status = _required_text(route, "route_status").lower()
            if route_status not in {"active", "conditional"}:
                raise HandoffValidationError(
                    f"route {route_id} has invalid route_status"
                )
            condition_id = _optional_text(route.get("condition_id"))
            if route_status == "conditional" and not condition_id:
                raise HandoffValidationError(
                    f"conditional route {route_id} has no condition_id"
                )
            if route_status == "active" and condition_id:
                raise HandoffValidationError(
                    f"active route {route_id} cannot carry a condition"
                )
            _required_text(route, "route_type")
            _required_text(route, "disposition")
            _required_text(route, "treatment_option_id")
            _text_tuple(route.get("care_need_ids"), required=True)
            _text_tuple(route.get("phase_ids"), required=True)
            _text_tuple(route.get("activity_ids"))
            result[route_id] = route
        return result

    @staticmethod
    def _validate_conditions(
        raw: Mapping[str, Any],
        route_by_id: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        result: dict[str, Mapping[str, Any]] = {}
        for condition in _mapping_sequence(raw.get("conditions"), "conditions"):
            condition_id = _required_text(condition, "condition_id")
            if condition_id in result:
                raise HandoffValidationError(f"duplicate condition_id {condition_id}")
            state = _required_text(condition, "state").lower()
            if state not in _CONDITION_STATES:
                raise HandoffValidationError(
                    f"condition {condition_id} has invalid state {state}"
                )
            if _required_text(condition, "activation_source") != "simulation_event":
                raise HandoffValidationError(
                    f"condition {condition_id} has an invalid activation source"
                )
            source_routes = set(
                _text_tuple(condition.get("source_route_ids"), required=True)
            )
            unknown_routes = source_routes - set(route_by_id)
            if unknown_routes:
                raise HandoffValidationError(
                    f"condition {condition_id} references unknown routes "
                    f"{sorted(unknown_routes)}"
                )
            _text_tuple(condition.get("source_need_ids"), required=True)
            _required_text(condition, "display_text")
            activated_at = condition.get("activated_at")
            if state == "activated":
                _parse_aware_datetime(
                    activated_at,
                    f"condition {condition_id} activated_at",
                )
            elif activated_at is not None:
                raise HandoffValidationError(
                    f"condition {condition_id} has activated_at while {state}"
                )
            for route_id in source_routes:
                route = route_by_id[route_id]
                if (
                    str(route.get("route_status") or "").lower() != "conditional"
                    or _optional_text(route.get("condition_id")) != condition_id
                ):
                    raise HandoffValidationError(
                        f"condition {condition_id} does not match route "
                        f"{route_id}'s frozen guard"
                    )
            result[condition_id] = condition

        for route_id, route in route_by_id.items():
            condition_id = _optional_text(route.get("condition_id"))
            if not condition_id:
                continue
            condition = result.get(condition_id)
            if condition is None:
                raise HandoffValidationError(
                    f"route {route_id} references unknown condition {condition_id}"
                )
            if route_id not in set(_text_tuple(condition.get("source_route_ids"))):
                raise HandoffValidationError(
                    f"route {route_id} is absent from condition "
                    f"{condition_id}'s source routes"
                )
        return result

    @staticmethod
    def _validate_activities(
        raw: Mapping[str, Any],
        *,
        route_by_id: Mapping[str, Mapping[str, Any]],
        condition_by_id: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Mapping[str, Any]]:
        activities = tuple(_mapping_sequence(raw.get("activities"), "activities"))
        if not activities:
            raise HandoffValidationError("handoff contains no clinical activities")
        result: dict[str, Mapping[str, Any]] = {}
        for activity in activities:
            activity_id = _required_text(activity, "activity_id")
            if activity_id in result:
                raise HandoffValidationError(f"duplicate activity_id {activity_id}")
            _validate_activity_duration(
                activity.get("activity_duration"),
                activity_id=activity_id,
            )
            decision_status = _required_text(activity, "decision_status").lower()
            if decision_status not in _DECISION_STATUSES:
                raise HandoffValidationError(
                    f"activity {activity_id} has invalid decision status"
                )
            route_ids = set(_text_tuple(activity.get("route_ids"), required=True))
            unknown_routes = route_ids - set(route_by_id)
            if unknown_routes:
                raise HandoffValidationError(
                    f"activity {activity_id} references unknown routes "
                    f"{sorted(unknown_routes)}"
                )
            activation = _required_text(activity, "activation_status").lower()
            condition_id = _optional_text(activity.get("condition_id"))
            if activation not in {"active", "conditional"}:
                raise HandoffValidationError(
                    f"activity {activity_id} has invalid activation status"
                )
            if activation == "active" and condition_id:
                raise HandoffValidationError(
                    f"active activity {activity_id} cannot carry a condition"
                )
            if activation == "conditional":
                if not condition_id or condition_id not in condition_by_id:
                    raise HandoffValidationError(
                        f"conditional activity {activity_id} has an unknown condition"
                    )
                condition_routes = set(
                    _text_tuple(condition_by_id[condition_id].get("source_route_ids"))
                )
                if not route_ids.issubset(condition_routes):
                    raise HandoffValidationError(
                        f"conditional activity {activity_id} is outside its "
                        "condition's routes"
                    )
            for route_id in route_ids:
                route_condition = _optional_text(
                    route_by_id[route_id].get("condition_id")
                )
                if condition_id != route_condition:
                    raise HandoffValidationError(
                        f"activity {activity_id} guard does not match route {route_id}"
                    )
            result[activity_id] = activity
        for activity_id, activity in result.items():
            parallel_ids = _text_tuple(activity.get("parallel_activity_ids"))
            if len(parallel_ids) != len(set(parallel_ids)) or activity_id in parallel_ids:
                raise HandoffValidationError(
                    f"activity {activity_id} has invalid parallel activity IDs"
                )
            unknown = set(parallel_ids) - set(result)
            if unknown:
                raise HandoffValidationError(
                    f"activity {activity_id} references unknown parallel activities "
                    f"{sorted(unknown)}"
                )
            for parallel_id in parallel_ids:
                reciprocal = set(
                    _text_tuple(result[parallel_id].get("parallel_activity_ids"))
                )
                if activity_id not in reciprocal:
                    raise HandoffValidationError(
                        f"parallel authorisation between {activity_id} and "
                        f"{parallel_id} must be symmetric"
                    )
        return result

    @staticmethod
    def _validate_route_activity_reciprocity(
        route_by_id: Mapping[str, Mapping[str, Any]],
        activity_by_id: Mapping[str, Mapping[str, Any]],
    ) -> None:
        for route_id, route in route_by_id.items():
            route_activity_ids = set(_text_tuple(route.get("activity_ids")))
            unknown = route_activity_ids - set(activity_by_id)
            if unknown:
                raise HandoffValidationError(
                    f"route {route_id} references unknown activities {sorted(unknown)}"
                )
            expected = {
                activity_id
                for activity_id, activity in activity_by_id.items()
                if route_id in set(_text_tuple(activity.get("route_ids")))
            }
            if route_activity_ids != expected:
                raise HandoffValidationError(
                    f"route {route_id} activity membership is not reciprocal"
                )

    @staticmethod
    def _validate_edges(
        raw: Mapping[str, Any],
        activity_by_id: Mapping[str, Mapping[str, Any]],
    ) -> None:
        edge_ids: set[str] = set()
        graph = {activity_id: [] for activity_id in activity_by_id}
        for edge in _mapping_sequence(raw.get("temporal_edges"), "temporal_edges"):
            edge_id = _required_text(edge, "edge_id")
            if edge_id in edge_ids:
                raise HandoffValidationError(f"duplicate temporal edge_id {edge_id}")
            edge_ids.add(edge_id)
            predecessor = _required_text(edge, "predecessor_activity_id")
            successor = _required_text(edge, "successor_activity_id")
            if predecessor not in activity_by_id or successor not in activity_by_id:
                raise HandoffValidationError(
                    f"temporal edge {edge_id} references unknown activities"
                )
            if predecessor == successor:
                raise HandoffValidationError(
                    f"temporal edge {edge_id} is self-referential"
                )
            graph[predecessor].append(successor)
        if _has_cycle(graph):
            raise HandoffValidationError(
                "handoff temporal dependency graph contains a cycle"
            )
        for activity_id, activity in activity_by_id.items():
            for parallel_id in _text_tuple(activity.get("parallel_activity_ids")):
                if _has_path(graph, activity_id, parallel_id) or _has_path(
                    graph, parallel_id, activity_id
                ):
                    raise HandoffValidationError(
                        f"parallel authorisation between {activity_id} and "
                        f"{parallel_id} conflicts with a temporal dependency path"
                    )

    @staticmethod
    def _validate_placements(
        raw: Mapping[str, Any],
        route_by_id: Mapping[str, Mapping[str, Any]],
    ) -> None:
        placement_ids: set[str] = set()
        for placement in _mapping_sequence(
            raw.get("placement_envelopes"), "placement_envelopes"
        ):
            placement_id = _required_text(placement, "placement_episode_id")
            if placement_id in placement_ids:
                raise HandoffValidationError(
                    f"duplicate placement_episode_id {placement_id}"
                )
            placement_ids.add(placement_id)
            source_routes = set(
                _text_tuple(placement.get("source_route_ids"), required=True)
            )
            unknown = source_routes - set(route_by_id)
            if unknown:
                raise HandoffValidationError(
                    f"placement {placement_id} references unknown routes "
                    f"{sorted(unknown)}"
                )


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    if is_dataclass(value):
        result = asdict(value)
        if isinstance(result, Mapping):
            return result
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, Mapping):
            return result
    raise HandoffValidationError(f"unsupported handoff type {type(value).__name__}")


def _validate_activity_duration(
    value: Any,
    *,
    activity_id: str,
) -> None:
    """Validate the complete breaking V7 duration contract at the firewall."""

    try:
        duration = _as_mapping(value)
    except HandoffValidationError as exc:
        raise HandoffValidationError(
            f"activity {activity_id} activity_duration must be an object"
        ) from exc
    required = {
        "status",
        "minutes_per_occurrence",
        "occurrence_count",
        "estimation_rationale",
    }
    missing = sorted(required - set(duration))
    extra = sorted(set(duration) - required)
    if missing:
        raise HandoffValidationError(
            f"activity {activity_id} activity_duration missing fields: "
            + ", ".join(missing)
        )
    if extra:
        raise HandoffValidationError(
            f"activity {activity_id} activity_duration has unexpected fields: "
            + ", ".join(extra)
        )
    raw_status = duration["status"]
    status = str(getattr(raw_status, "value", raw_status) or "").strip().lower()
    if status not in {"estimated", "unknown", "not_applicable"}:
        raise HandoffValidationError(
            f"activity {activity_id} activity_duration has invalid status"
        )
    rationale = duration["estimation_rationale"]
    if not isinstance(rationale, str) or not rationale.strip():
        raise HandoffValidationError(
            f"activity {activity_id} activity_duration.estimation_rationale "
            "must be non-empty text"
        )
    minutes = duration["minutes_per_occurrence"]
    occurrences = duration["occurrence_count"]
    if minutes is not None and (
        isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 1
    ):
        raise HandoffValidationError(
            f"activity {activity_id} activity_duration."
            "minutes_per_occurrence must be a strict positive integer or null"
        )
    if occurrences is not None and (
        isinstance(occurrences, bool)
        or not isinstance(occurrences, int)
        or occurrences < 1
    ):
        raise HandoffValidationError(
            f"activity {activity_id} activity_duration.occurrence_count "
            "must be a strict positive integer or null"
        )
    if status == "estimated" and minutes is None:
        raise HandoffValidationError(
            f"activity {activity_id} estimated duration requires minutes"
        )
    if status != "estimated" and minutes is not None:
        raise HandoffValidationError(
            f"activity {activity_id} {status} duration cannot include minutes"
        )
    if status == "not_applicable" and occurrences is not None:
        raise HandoffValidationError(
            f"activity {activity_id} not_applicable duration cannot include "
            "occurrence_count"
        )


def _mapping_sequence(value: Any, field_name: str) -> Iterable[Mapping[str, Any]]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, Mapping)):
        raise HandoffValidationError(f"{field_name} must be an array")
    try:
        values = tuple(value)
    except TypeError as exc:
        raise HandoffValidationError(f"{field_name} must be an array") from exc
    result: list[Mapping[str, Any]] = []
    for item in values:
        try:
            result.append(_as_mapping(item))
        except HandoffValidationError as exc:
            raise HandoffValidationError(
                f"{field_name} contains a non-object value"
            ) from exc
    return tuple(result)


def _required_text(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if value is None or not str(value).strip():
        raise HandoffValidationError(f"missing required handoff field {key}")
    return str(value).strip()


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value).strip()
    return result or None


def _text_tuple(value: Any, *, required: bool = False) -> tuple[str, ...]:
    if value is None:
        result: tuple[str, ...] = ()
    elif isinstance(value, (str, bytes)):
        result = (str(value).strip(),) if str(value).strip() else ()
    elif isinstance(value, Mapping):
        result = tuple(
            str(item).strip() for item in value.values() if str(item).strip()
        )
    else:
        try:
            result = tuple(str(item).strip() for item in value if str(item).strip())
        except TypeError:
            text = str(value).strip()
            result = (text,) if text else ()
    if required and not result:
        raise HandoffValidationError("required ID collection is empty")
    if len(result) != len(set(result)):
        raise HandoffValidationError("ID collection contains duplicates")
    return result


def _parse_aware_datetime(value: Any, field_name: str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise HandoffValidationError(f"{field_name} is not ISO-8601") from exc
    else:
        raise HandoffValidationError(f"{field_name} is required")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise HandoffValidationError(f"{field_name} must be timezone-aware")
    return parsed.astimezone(UTC)


def _has_cycle(graph: Mapping[str, list[str]]) -> bool:
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for successor in graph.get(node, []):
            if visit(successor):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(visit(node) for node in graph)


def _has_path(graph: Mapping[str, list[str]], start: str, target: str) -> bool:
    pending = list(graph.get(start, ()))
    visited: set[str] = set()
    while pending:
        node = pending.pop()
        if node == target:
            return True
        if node in visited:
            continue
        visited.add(node)
        pending.extend(successor for successor in graph.get(node, ()) if successor not in visited)
    return False
