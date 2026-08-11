"""Request routing, V7 integrity validation, and MCP snapshot acquisition."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from pathway_agent.resource_management.domain.conditions import (
    ConditionActivationError,
    ConditionActivationService,
)
from pathway_agent.resource_management.domain.events import ResourceEventMonitor
from pathway_agent.resource_management.domain.handoff_validation import (
    HandoffValidationError,
    HandoffValidator,
)
from pathway_agent.resource_management.domain.models import (
    ConditionActivationEvent,
    MCPCallTrace,
    ResourceEvent,
    ResourcePlanningMode,
    ResourcePlanningStatus,
)
from pathway_agent.resource_management.graph.state import ResourceGraphState
from pathway_agent.resource_management.infrastructure.adapters import (
    ResourceSnapshotAdapter,
    SnapshotAdaptationError,
)
from pathway_agent.resource_management.infrastructure.data import ResourceDataError


def prepare_plan(state: ResourceGraphState) -> dict[str, Any]:
    return {"request_kind": "PLAN"}


def prepare_resource_event(state: ResourceGraphState) -> dict[str, Any]:
    return {"request_kind": "RESOURCE_EVENT_REPLAN"}


def prepare_condition_activation(state: ResourceGraphState) -> dict[str, Any]:
    return {"request_kind": "CONDITION_ACTIVATION_REPLAN"}


def validate_handoff(state: ResourceGraphState) -> dict[str, Any]:
    try:
        key = state.get("idempotency_key")
        if not isinstance(key, str) or not key.strip():
            raise HandoffValidationError("idempotency_key is required")
        anchor = state.get("planning_anchor")
        if not isinstance(anchor, datetime) or anchor.tzinfo is None:
            raise HandoffValidationError(
                "planning_anchor must be a timezone-aware datetime"
            )
        validated = HandoffValidator().validate(state["handoff"])
        canonical: Any = validated.raw
        if anchor.astimezone(UTC) != validated.planning_anchor:
            raise HandoffValidationError(
                "planning_anchor does not match the frozen clinical handoff"
            )
        request_kind = state.get("request_kind", "PLAN")
        previous = state.get("previous_result")
        if request_kind != "PLAN" and previous is None:
            raise HandoffValidationError("replanning requires previous_result")
        if request_kind == "CONDITION_ACTIVATION_REPLAN":
            event = ConditionActivationEvent.model_validate(state.get("event"))
            supplied = ResourceSnapshotAdapter.adapt(state.get("supplied_snapshot"))
            if not (
                supplied.horizon_start_utc
                <= event.activated_at
                < supplied.horizon_end_utc
            ):
                raise ConditionActivationError(
                    "condition activation is outside the resource horizon"
                )
            canonical = ConditionActivationService().activate(canonical, event)
            validated = HandoffValidator().validate(canonical)
        return {
            "canonical_handoff": validated.raw,
            "semantic_digest": str(
                validated.raw.get("semantic_validation_digest") or ""
            ),
            "mode": ResourcePlanningMode(
                state.get("mode", ResourcePlanningMode.PROMPT_MULTI_AGENT)
            ),
        }
    except (
        ConditionActivationError,
        HandoffValidationError,
        SnapshotAdaptationError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:
        return {
            "failures": [
                {
                    "status": ResourcePlanningStatus.INVALID_HANDOFF.value,
                    "stage": "handoff_validation",
                    "reason": str(exc),
                }
            ]
        }


def acquire_mcp_context(state: ResourceGraphState, dependencies: Any) -> dict[str, Any]:
    """Acquire one immutable snapshot and persist only serializable context."""

    try:
        planning_mcp = dependencies.create_planning_mcp(state)
        acquisition = dependencies.acquire_context(planning_mcp, state)
        snapshot = acquisition.snapshot
        supplied = state.get("supplied_snapshot")
        if supplied is not None:
            snapshot = ResourceSnapshotAdapter.adapt(supplied)
        if state.get("request_kind") == "RESOURCE_EVENT_REPLAN":
            event = ResourceEvent.model_validate(state.get("event"))
            snapshot = ResourceEventMonitor().apply(snapshot, event)
            trace_service = dependencies.create_planning_mcp(state, snapshot=snapshot)
        else:
            trace_service = planning_mcp
        return {
            "snapshot": snapshot,
            "initial_snapshot": snapshot,
            "mapping_rules": acquisition.mapping_rules,
            "mcp_calls": _mcp_calls(trace_service),
        }
    except (
        ResourceDataError,
        SnapshotAdaptationError,
        ValidationError,
        ValueError,
    ) as exc:
        status = (
            _resource_error_status(exc).value
            if isinstance(exc, ResourceDataError)
            else ResourcePlanningStatus.RESOURCE_STATE_INCOMPATIBLE.value
        )
        trace = getattr(exc, "mcp_trace", None)
        return {
            "mcp_calls": _mcp_calls(None, (trace,) if trace else ()),
            "failures": [
                {
                    "status": status,
                    "stage": "resource_snapshot",
                    "reason": str(exc),
                    "details": list(getattr(exc, "details", ())),
                }
            ],
        }


def validate_snapshot_identity(
    state: ResourceGraphState, dependencies: Any
) -> dict[str, Any]:
    try:
        planning_mcp = dependencies.create_planning_mcp(
            state, snapshot=state["snapshot"]
        )
        snapshot = state["snapshot"]
        expected = {
            "source_plan_hash": str(state["canonical_handoff"]["source_plan_hash"]),
            "hospital_model_id": snapshot.hospital_model_id,
            "site_id": snapshot.site_id,
            "scenario_id": snapshot.scenario_id,
            "snapshot_id": snapshot.snapshot_id,
            "resource_content_hash": snapshot.content_hash,
        }
        actual = {
            "source_plan_hash": planning_mcp.source_plan_hash,
            "hospital_model_id": planning_mcp.hospital_model_id,
            "site_id": planning_mcp.site_id,
            "scenario_id": planning_mcp.canonical_scenario_id,
            "snapshot_id": planning_mcp.snapshot_id,
            "resource_content_hash": planning_mcp.resource_content_hash,
        }
        for name, value in expected.items():
            if not value or str(actual[name]) != str(value):
                raise ValueError(f"planning MCP {name} identity mismatch")
        if state.get("request_kind") == "PLAN":
            successful = {
                item.tool_name
                for item in state.get("mcp_calls", ())
                if item.status == "ok"
            }
            required = {"get_resource_snapshot", "get_resource_quality"}
            if not required.issubset(successful):
                raise ValueError(
                    "planning MCP acquisition produced no auditable call traces "
                    "for snapshot and quality"
                )
        return {"mcp_calls": _mcp_calls(planning_mcp)}
    except (SnapshotAdaptationError, ValidationError, ValueError) as exc:
        return {
            "failures": [
                {
                    "status": ResourcePlanningStatus.RESOURCE_STATE_INCOMPATIBLE.value,
                    "stage": "snapshot_identity",
                    "reason": str(exc),
                }
            ]
        }


def _mcp_calls(service: Any, extra: tuple[Any, ...] = ()) -> list[MCPCallTrace]:
    values = (*getattr(service, "calls", ()), *extra)
    return [
        MCPCallTrace.model_validate(
            item.model_dump(mode="json")
            if hasattr(item, "model_dump")
            else item.to_dict()
            if hasattr(item, "to_dict")
            else item
        )
        for item in values
        if item is not None
    ]


def _resource_error_status(error: ResourceDataError) -> ResourcePlanningStatus:
    try:
        return ResourcePlanningStatus(error.code)
    except ValueError:
        return ResourcePlanningStatus.RESOURCE_CONFIGURATION_INCOMPLETE
