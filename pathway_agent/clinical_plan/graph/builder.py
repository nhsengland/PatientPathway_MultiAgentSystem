"""Build the canonical clinical planning StateGraph."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from pathway_agent.clinical_plan.graph.nodes import (
    finalization,
    mdt_integration,
    mdt_peer_review,
    planning,
    specialists,
)
from pathway_agent.clinical_plan.graph.routing import (
    dispatch_mdt_peer_reviews,
    dispatch_mdt_revisions,
    dispatch_route_integrations,
    dispatch_specialists,
)
from pathway_agent.clinical_plan.graph.state import (
    ClinicalGraphInput,
    ClinicalGraphOutput,
    ClinicalGraphState,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
    load_default_clinical_registry,
)
from pathway_agent.shared.llm import build_default_llm_client
from pathway_agent.shared.llm.client import LLMClient


@dataclass(slots=True)
class ClinicalGraphDependencies:
    llm_client: LLMClient | None = None
    registry: ClinicalRegistry | None = None

    def resolve_llm_client(self) -> LLMClient:
        if self.llm_client is None:
            self.llm_client = build_default_llm_client()
        return self.llm_client

    def resolve_registry(self) -> ClinicalRegistry:
        if self.registry is None:
            self.registry = load_default_clinical_registry()
        return self.registry


def build_clinical_graph(
    *,
    dependencies: ClinicalGraphDependencies | None = None,
    checkpointer: Any | None = None,
):
    dependencies = dependencies or ClinicalGraphDependencies()

    builder = StateGraph(
        ClinicalGraphState,
        input_schema=ClinicalGraphInput,
        output_schema=ClinicalGraphOutput,
    )
    builder.add_node("normalise_patient", _async_node(planning.normalise_patient))
    builder.add_node(
        "clinical_pathway_architect",
        _threaded_node(
            lambda state: planning.clinical_pathway_architect(
                state,
                dependencies.resolve_llm_client(),
            )
        ),
    )
    builder.add_node(
        "identify_services",
        _threaded_node(
            lambda state: planning.identify_services(
                state,
                dependencies.resolve_llm_client(),
                dependencies.resolve_registry(),
            )
        ),
    )
    builder.add_node(
        "derive_agent_team",
        _async_node(
            lambda state: planning.derive_agent_team(
                state, dependencies.resolve_registry()
            )
        ),
    )
    builder.add_node(
        "run_specialist",
        _threaded_node(
            lambda state: specialists.run_specialist(
                state,
                dependencies.resolve_llm_client(),
                dependencies.resolve_registry(),
            )
        ),
    )
    builder.add_node(
        "validate_contributions", _async_node(specialists.validate_contributions)
    )
    builder.add_node("clinical_failure", _async_node(specialists.clinical_failure))
    builder.add_node(
        "build_mdt_review_snapshot",
        _async_node(mdt_peer_review.build_review_snapshot),
    )
    builder.add_node(
        "run_mdt_peer_review",
        _threaded_node(
            lambda state: mdt_peer_review.run_peer_review(
                state,
                dependencies.resolve_llm_client(),
                dependencies.resolve_registry(),
            )
        ),
    )
    builder.add_node(
        "collect_mdt_peer_review_panels",
        _async_node(mdt_peer_review.collect_peer_review_panels),
    )
    builder.add_node(
        "run_mdt_revision",
        _threaded_node(
            lambda state: mdt_peer_review.run_revision(
                state,
                dependencies.resolve_llm_client(),
                dependencies.resolve_registry(),
            )
        ),
    )
    builder.add_node(
        "assemble_revised_contributions",
        _async_node(mdt_peer_review.assemble_revised_contributions),
    )
    builder.add_node(
        "validate_revised_contributions",
        _async_node(mdt_peer_review.validate_revised_contributions),
    )
    builder.add_node(
        "build_route_integration_inputs",
        _async_node(mdt_integration.build_route_integration_inputs),
    )
    builder.add_node(
        "run_route_mdt_integration",
        _threaded_node(
            lambda state: mdt_integration.run_route_integration(
                state, dependencies.resolve_llm_client()
            )
        ),
    )
    builder.add_node(
        "collect_route_integrations",
        _async_node(mdt_integration.collect_route_integrations),
    )
    builder.add_node(
        "assemble_final_clinical_plan",
        _async_node(mdt_integration.assemble_final_plan),
    )
    builder.add_node("semantic_firewall", _async_node(finalization.semantic_firewall))
    builder.add_node(
        "build_frozen_handoff", _async_node(finalization.build_frozen_handoff)
    )
    builder.add_node(
        "build_clinical_result", _async_node(finalization.build_clinical_result)
    )

    builder.add_edge(START, "normalise_patient")
    builder.add_edge("normalise_patient", "clinical_pathway_architect")
    builder.add_edge("clinical_pathway_architect", "identify_services")
    builder.add_edge("identify_services", "derive_agent_team")
    builder.add_conditional_edges(
        "derive_agent_team",
        dispatch_specialists,
        ["run_specialist", "clinical_failure"],
    )
    builder.add_edge("run_specialist", "validate_contributions")
    builder.add_edge("validate_contributions", "build_mdt_review_snapshot")
    builder.add_conditional_edges(
        "build_mdt_review_snapshot",
        dispatch_mdt_peer_reviews,
        ["run_mdt_peer_review"],
    )
    builder.add_edge("run_mdt_peer_review", "collect_mdt_peer_review_panels")
    builder.add_conditional_edges(
        "collect_mdt_peer_review_panels",
        dispatch_mdt_revisions,
        ["run_mdt_revision"],
    )
    builder.add_edge("run_mdt_revision", "assemble_revised_contributions")
    builder.add_edge(
        "assemble_revised_contributions", "validate_revised_contributions"
    )
    builder.add_edge(
        "validate_revised_contributions", "build_route_integration_inputs"
    )
    builder.add_conditional_edges(
        "build_route_integration_inputs",
        dispatch_route_integrations,
        ["run_route_mdt_integration"],
    )
    builder.add_edge("run_route_mdt_integration", "collect_route_integrations")
    builder.add_edge(
        "collect_route_integrations", "assemble_final_clinical_plan"
    )
    builder.add_edge("assemble_final_clinical_plan", "semantic_firewall")
    builder.add_edge("semantic_firewall", "build_frozen_handoff")
    builder.add_edge("build_frozen_handoff", "build_clinical_result")
    builder.add_edge("build_clinical_result", END)
    builder.add_edge("clinical_failure", END)
    return builder.compile(checkpointer=checkpointer)


def _async_node(function: Callable[[ClinicalGraphState], dict[str, Any]]):
    """Run a short deterministic node directly in the graph event loop."""

    async def invoke(state: ClinicalGraphState) -> dict[str, Any]:
        return function(state)

    return invoke


def _threaded_node(function: Callable[[ClinicalGraphState], dict[str, Any]]):
    """Keep synchronous LLM calls off the event loop and fan-out concurrent."""

    async def invoke(state: ClinicalGraphState) -> dict[str, Any]:
        return await asyncio.to_thread(function, state)

    return invoke


# LangGraph Studio imports this object from langgraph.json. Public API calls build
# the same graph with an isolated in-memory saver unless persistence is requested.
graph = build_clinical_graph()
