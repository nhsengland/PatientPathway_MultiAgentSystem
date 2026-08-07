"""Deterministic condition-state overlay for resource replanning."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from typing import Any

from pydantic import BaseModel

from pathway_agent.resource_management.domain.handoff_validation import (
    HandoffValidationError,
    HandoffValidator,
)
from pathway_agent.resource_management.domain.models import ConditionActivationEvent


class ConditionActivationError(ValueError):
    pass


class ConditionActivationService:
    """Activate an existing frozen condition without invoking Phase 1."""

    component_id = "condition_activation_service"

    def __init__(self) -> None:
        self._handoff_validator = HandoffValidator()

    def activate(
        self,
        handoff: Any,
        event: ConditionActivationEvent,
    ) -> dict[str, Any]:
        try:
            validated = self._handoff_validator.validate(handoff)
        except HandoffValidationError as exc:
            raise ConditionActivationError(str(exc)) from exc
        raw = deepcopy(dict(validated.raw))
        original_hash = validated.source_plan_hash
        conditions = raw.get("conditions")
        if not isinstance(conditions, list):
            conditions = list(conditions or ())
            raw["conditions"] = conditions
        selected: dict[str, Any] | None = None
        for index, condition in enumerate(conditions):
            condition_dict = dict(condition)
            conditions[index] = condition_dict
            if condition_dict.get("condition_id") == event.condition_id:
                selected = condition_dict
        if selected is None:
            raise ConditionActivationError(f"unknown condition {event.condition_id}")
        state = str(selected.get("state") or "inactive").lower()
        if state == "expired":
            raise ConditionActivationError(
                f"condition {event.condition_id} has expired"
            )
        if state not in {"inactive", "activated"}:
            raise ConditionActivationError(
                f"condition {event.condition_id} has invalid state {state}"
            )
        if (
            str(selected.get("activation_source") or "simulation_event")
            != "simulation_event"
        ):
            raise ConditionActivationError(
                "condition is not eligible for simulation-event activation"
            )
        selected["state"] = "activated"
        selected["activation_source"] = "simulation_event"
        selected["activated_at"] = event.activated_at.isoformat()
        provenance = dict(raw.get("provenance") or {})
        prior_events = list(
            provenance.get("phase_two_condition_activation_events") or ()
        )
        event_record = {
            "event_id": event.event_id,
            "condition_id": event.condition_id,
            "activated_at": event.activated_at.isoformat(),
        }
        if event_record not in prior_events:
            prior_events.append(event_record)
        provenance["phase_two_condition_activation_events"] = prior_events
        provenance["clinical_plan_hash_preserved"] = True
        raw["provenance"] = provenance
        try:
            after = self._handoff_validator.validate(raw)
        except HandoffValidationError as exc:
            raise ConditionActivationError(
                f"condition activation produced an invalid overlay: {exc}"
            ) from exc
        if after.source_plan_hash != original_hash:
            raise ConditionActivationError(
                "condition activation changed the clinical plan hash"
            )
        return raw


def _handoff_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    if is_dataclass(value):
        return asdict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, Mapping):
            return dict(result)
    raise ConditionActivationError(f"unsupported handoff type {type(value).__name__}")
