"""Build the canonical clinical planning StateGraph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
        output_schema=ClinicalGraphOutput,
    )
    builder.add_node("normalise_patient", planning.normalise_patient)
    builder.add_node(
        "clinical_pathway_architect",
        lambda state: planning.clinical_pathway_architect(
            state, dependencies.resolve_llm_client()
        ),
    )
    builder.add_node(
        "identify_services",
        lambda state: planning.identify_services(
            state,
            dependencies.resolve_llm_client(),
            dependencies.resolve_registry(),
        ),
    )
    builder.add_node(
        "derive_agent_team",
        lambda state: planning.derive_agent_team(
            state, dependencies.resolve_registry()
        ),
    )
    builder.add_node(
        "run_specialist",
        lambda state: specialists.run_specialist(
            state,
            dependencies.resolve_llm_client(),
            dependencies.resolve_registry(),
        ),
    )
    builder.add_node("validate_contributions", specialists.validate_contributions)
    builder.add_node(
        "pathway_coverage_audit",
        lambda state: audit.pathway_coverage_audit(
            state,
            dependencies.resolve_llm_client(),
            dependencies.resolve_registry(),
        ),
    )
    builder.add_node("prepare_correction", audit.prepare_correction)
    builder.add_node(
        "correct_architect",
        lambda state: audit.correct_architect(state, dependencies.resolve_llm_client()),
    )
    builder.add_node(
        "correct_services",
        lambda state: audit.correct_services(
            state,
            dependencies.resolve_llm_client(),
            dependencies.resolve_registry(),
        ),
    )
    builder.add_node(
        "correct_specialist",
        lambda state: specialists.correct_specialist(
            state,
            dependencies.resolve_llm_client(),
            dependencies.resolve_registry(),
        ),
    )
    builder.add_node("clinical_failure", audit.clinical_failure)
    builder.add_node(
        "integrate_mdt_plan",
        lambda state: finalization.integrate_mdt_plan(
            state, dependencies.resolve_llm_client()
        ),
    )
    builder.add_node("validate_final_plan", finalization.validate_integrated_plan)
    builder.add_node("semantic_firewall", finalization.semantic_firewall)
    builder.add_node("build_frozen_handoff", finalization.build_frozen_handoff)
    builder.add_node("build_clinical_result", finalization.build_clinical_result)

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


# LangGraph Studio imports this object from langgraph.json. Runtime services build
# the same graph with an explicit SQLite checkpointer.
graph = build_clinical_graph()
