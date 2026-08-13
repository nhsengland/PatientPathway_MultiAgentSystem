"""Route-level MDT integration fan-out, collection and deterministic assembly."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents.mdt_plan_integrator.agent import (
    MDTPlanIntegratorAgent,
)
from pathway_agent.clinical_plan.domain.mdt_integration import (
    assemble_clinical_treatment_plan,
    build_mdt_route_integration_inputs,
    validate_integrated_route_plan,
)
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState
from pathway_agent.shared.validation import SchemaValidationError


def build_route_integration_inputs(state: ClinicalGraphState) -> dict:
    values = build_mdt_route_integration_inputs(
        state["patient_state"],
        state["pathway_frame"],
        state["service_result"],
        state["team"],
        state["mdt_route_revisions"],
    )
    return {
        "route_integration_inputs": {item.route_id: item for item in values}
    }


def run_route_integration(state: ClinicalGraphState, llm_client) -> dict:
    integration_input = state["route_integration_input"]
    route_id = state["route_integration_route_id"]
    if integration_input.route_id != route_id:
        raise SchemaValidationError(
            "Route integration graph task contains mismatched route identity"
        )
    plan = MDTPlanIntegratorAgent(llm_client=llm_client).run(integration_input)
    return {"route_integrations": {route_id: plan}}


def collect_route_integrations(state: ClinicalGraphState) -> dict:
    expected = set(state["route_integration_inputs"])
    observed = set(state["route_integrations"])
    if observed != expected:
        raise SchemaValidationError(
            "Route integration requires exactly one result per route: "
            f"missing={sorted(expected - observed)}, "
            f"unknown={sorted(observed - expected)}"
        )
    for route_id, plan in state["route_integrations"].items():
        validate_integrated_route_plan(
            plan,
            state["route_integration_inputs"][route_id],
        )
    return {}


def assemble_final_plan(state: ClinicalGraphState) -> dict:
    plan = assemble_clinical_treatment_plan(
        patient_state=state["patient_state"],
        pathway_frame=state["pathway_frame"],
        service_result=state["service_result"],
        team=state["team"],
        integration_inputs=state["route_integration_inputs"],
        route_integrations=state["route_integrations"],
    )
    return {"final_plan": plan}


__all__ = [
    "assemble_final_plan",
    "build_route_integration_inputs",
    "collect_route_integrations",
    "run_route_integration",
]
