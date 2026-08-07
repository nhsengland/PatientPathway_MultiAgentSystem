"""Build the canonical clinical planning StateGraph."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from pathway_agent.clinical_plan.graph.nodes import (
    audit,
    finalization,
    planning,
    specialists,
)
from pathway_agent.clinical_plan.graph.routing import (
    dispatch_specialists,
    route_after_audit,
    route_correction,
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
                dependencies.resolve_registry(),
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
    builder.add_node(
        "pathway_coverage_audit",
        _threaded_node(
            lambda state: audit.pathway_coverage_audit(
                state,
                dependencies.resolve_llm_client(),
                dependencies.resolve_registry(),
            )
        ),
    )
    builder.add_node("prepare_correction", _async_node(audit.prepare_correction))
    builder.add_node(
        "correct_architect",
        _threaded_node(
            lambda state: audit.correct_architect(
                state,
                dependencies.resolve_llm_client(),
                dependencies.resolve_registry(),
            )
        ),
    )
    builder.add_node(
        "correct_services",
        _threaded_node(
            lambda state: audit.correct_services(
                state,
                dependencies.resolve_llm_client(),
                dependencies.resolve_registry(),
            )
        ),
    )
    builder.add_node(
        "correct_specialist",
        _threaded_node(
            lambda state: specialists.correct_specialist(
                state,
                dependencies.resolve_llm_client(),
                dependencies.resolve_registry(),
            )
        ),
    )
    builder.add_node("clinical_failure", _async_node(audit.clinical_failure))
    builder.add_node(
        "integrate_mdt_plan",
        _threaded_node(
            lambda state: finalization.integrate_mdt_plan(
                state, dependencies.resolve_llm_client()
            )
        ),
    )
    builder.add_node(
        "validate_final_plan", _async_node(finalization.validate_integrated_plan)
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
    builder.add_edge("validate_contributions", "pathway_coverage_audit")
    builder.add_conditional_edges(
        "pathway_coverage_audit",
        route_after_audit,
        ["integrate_mdt_plan", "prepare_correction", "clinical_failure"],
    )
    builder.add_conditional_edges(
        "prepare_correction",
        route_correction,
        [
            "correct_architect",
            "correct_services",
            "correct_specialist",
            "clinical_failure",
        ],
    )
    builder.add_edge("correct_architect", "identify_services")
    builder.add_edge("correct_services", "derive_agent_team")
    builder.add_edge("correct_specialist", "validate_contributions")
    builder.add_edge("integrate_mdt_plan", "validate_final_plan")
    builder.add_edge("validate_final_plan", "semantic_firewall")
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
