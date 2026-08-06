"""Conditional routing and dynamic fan-out for the resource graph."""

from __future__ import annotations

from langgraph.types import Send

from pathway_agent.resource_management.graph.state import ResourceGraphState


def route_request_kind(state: ResourceGraphState) -> str:
    return {
        "PLAN": "prepare_plan",
        "RESOURCE_EVENT_REPLAN": "prepare_resource_event",
        "CONDITION_ACTIVATION_REPLAN": "prepare_condition_activation",
    }.get(str(state.get("request_kind", "PLAN")), "resource_failure")


def route_error(state: ResourceGraphState) -> str:
    return "resource_failure" if state.get("failures") else "continue"


def dispatch_duration_agents(state: ResourceGraphState):
    if state.get("failures"):
        return "resource_failure"
    activity_ids = state.get("duration_activity_ids", [])
    if not activity_ids:
        return "compile_operational_pathway"
    return [
        Send("run_duration_agent", {**state, "duration_activity_id": activity_id})
        for activity_id in activity_ids
    ]


def dispatch_resource_agents(state: ResourceGraphState):
    if state.get("failures"):
        return "resource_failure"
    mode = str(getattr(state.get("mode"), "value", state.get("mode")))
    if mode == "DETERMINISTIC_BASELINE" or not state.get("enable_domain_agents", True):
        return "coordinate_resource_proposals"
    work = state.get("resource_work", [])
    if not work:
        return "coordinate_resource_proposals"
    return [
        Send("run_resource_agent", {**state, "resource_item": item}) for item in work
    ]


def route_conflict(state: ResourceGraphState) -> str:
    if state.get("failures"):
        return "resource_failure"
    attempt = state["attempt"]
    certificate = attempt.conflict_certificate
    if certificate is None:
        return "validate_schedule"
    from pathway_agent.resource_management.graph.engine import _capacity_only

    if state.get("capacity_exhausted") or state.get("capacity_round", 0) >= 3:
        return "validate_schedule"
    if str(
        getattr(state.get("mode"), "value", state.get("mode"))
    ) == "PROMPT_MULTI_AGENT" and not state.get("enable_site_manager_agent", True):
        return "validate_schedule"
    return "site_manager" if _capacity_only(certificate) else "validate_schedule"


def route_replan(state: ResourceGraphState) -> str:
    if state.get("failures"):
        return "resource_failure"
    if state.get("replan_applied"):
        return "solve_schedule"
    return "validate_schedule"
