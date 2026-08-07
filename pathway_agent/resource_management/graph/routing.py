"""Conditional routing and dynamic fan-out for the resource graph."""

from __future__ import annotations

from langgraph.types import Send

from pathway_agent.resource_management.graph.state import ResourceGraphState
from pathway_agent.resource_management.orchestration.result_support import (
    capacity_only,
)

_ENGINE_STATE_KEYS = (
    "random_seed",
    "mode",
    "use_llm",
    "agent_configuration",
    "enable_duration_agents",
    "enable_domain_agents",
    "enable_site_manager_agent",
    "enable_explanation_agent",
    "duration_evidence_mode",
    "max_agent_concurrency",
)


async def route_request_kind(state: ResourceGraphState) -> str:
    return {
        "PLAN": "prepare_plan",
        "RESOURCE_EVENT_REPLAN": "prepare_resource_event",
        "CONDITION_ACTIVATION_REPLAN": "prepare_condition_activation",
    }.get(str(state.get("request_kind", "PLAN")), "resource_failure")


async def route_error(state: ResourceGraphState) -> str:
    return "resource_failure" if state.get("failures") else "continue"


async def dispatch_duration_agents(state: ResourceGraphState):
    if state.get("failures"):
        return "resource_failure"
    activity_ids = state.get("duration_activity_ids", [])
    if not activity_ids:
        return "compile_operational_pathway"
    shared = _select(
        state,
        *_ENGINE_STATE_KEYS,
        "canonical_handoff",
    )
    return [
        Send(
            "run_duration_agent",
            {
                **shared,
                "duration_activity_id": activity_id,
                "duration_contexts": {
                    activity_id: state["duration_contexts"][activity_id]
                },
                "duration_evidence_rows": {
                    activity_id: state["duration_evidence_rows"][activity_id]
                },
            },
        )
        for activity_id in activity_ids
    ]


async def dispatch_resource_agents(state: ResourceGraphState):
    if state.get("failures"):
        return "resource_failure"
    mode = str(getattr(state.get("mode"), "value", state.get("mode")))
    if mode == "DETERMINISTIC_BASELINE" or not state.get("enable_domain_agents", True):
        return "coordinate_resource_proposals"
    work = state.get("resource_work", [])
    if not work:
        return "coordinate_resource_proposals"
    shared = _select(
        state,
        *_ENGINE_STATE_KEYS,
        "handoff",
        "canonical_handoff",
        "scenario_id",
        "snapshot",
        "pathway",
    )
    return [
        Send("run_resource_agent", {**shared, "resource_item": item}) for item in work
    ]


async def route_conflict(state: ResourceGraphState) -> str:
    if state.get("failures"):
        return "resource_failure"
    attempt = state["attempt"]
    certificate = attempt.conflict_certificate
    if certificate is None:
        return "validate_schedule"
    if state.get("capacity_exhausted") or state.get("capacity_round", 0) >= 3:
        return "validate_schedule"
    if str(
        getattr(state.get("mode"), "value", state.get("mode"))
    ) == "PROMPT_MULTI_AGENT" and not state.get("enable_site_manager_agent", True):
        return "validate_schedule"
    return "site_manager" if capacity_only(certificate) else "validate_schedule"


async def route_replan(state: ResourceGraphState) -> str:
    if state.get("failures"):
        return "resource_failure"
    if state.get("replan_applied"):
        return "solve_schedule"
    return "validate_schedule"


async def route_commit_result(state: ResourceGraphState) -> str:
    """End successful runs and send typed commit failures to one terminal node."""

    return "resource_failure" if state.get("failures") else "done"


def _select(state: ResourceGraphState, *keys: str) -> dict[str, object]:
    """Build a narrow branch input instead of copying the complete graph state."""

    return {key: state[key] for key in keys if key in state}
