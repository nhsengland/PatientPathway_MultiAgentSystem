"""Fan-out routes for clinical generation, MDT revision and route integration."""

from __future__ import annotations

from langgraph.types import Send

from pathway_agent.clinical_plan.graph.nodes.mdt_peer_review import review_route_inputs
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState


async def dispatch_specialists(state: ClinicalGraphState) -> list[Send] | str:
    members = state["team"].members
    if not members:
        return "clinical_failure"
    return [
        Send(
            "run_specialist",
            {
                "patient_state": state["patient_state"],
                "pathway_frame": state["pathway_frame"],
                "service_result": state["service_result"],
                "team": state["team"],
                "specialist_member": member,
            },
        )
        for member in members
    ]


async def dispatch_mdt_peer_reviews(state: ClinicalGraphState) -> list[Send]:
    """Fan out one independent review call per route-selected ClinicalAgent."""

    shared = _mdt_shared_state(state)
    return [
        Send(
            "run_mdt_peer_review",
            {
                **shared,
                "mdt_review_route_id": route_input.route_id,
                "mdt_reviewer_agent_id": reviewer_agent_id,
            },
        )
        for route_input in review_route_inputs(state)
        for reviewer_agent_id in route_input.reviewer_agent_ids
    ]


async def dispatch_mdt_revisions(state: ClinicalGraphState) -> list[Send]:
    """Fan out one complete revision per route-selected ClinicalAgent."""

    shared = {
        **_mdt_shared_state(state),
        "mdt_peer_review_panels": state["mdt_peer_review_panels"],
    }
    return [
        Send(
            "run_mdt_revision",
            {
                **shared,
                "mdt_revision_route_id": route_input.route_id,
                "mdt_reviser_agent_id": reviser_agent_id,
            },
        )
        for route_input in review_route_inputs(state)
        for reviser_agent_id in route_input.reviewer_agent_ids
    ]


async def dispatch_route_integrations(state: ClinicalGraphState) -> list[Send]:
    """Fan out exactly one independent Integrator call per Architect route."""

    expected_order = [item.route_id for item in state["pathway_frame"].routes]
    inputs = state["route_integration_inputs"]
    return [
        Send(
            "run_route_mdt_integration",
            {
                "route_integration_route_id": route_id,
                "route_integration_input": inputs[route_id],
            },
        )
        for route_id in expected_order
    ]


def _mdt_shared_state(state: ClinicalGraphState) -> dict:
    return {
        "patient_state": state["patient_state"],
        "pathway_frame": state["pathway_frame"],
        "service_result": state["service_result"],
        "team": state["team"],
        "contributions": state["contributions"],
        "mdt_review_snapshot": state["mdt_review_snapshot"],
    }
