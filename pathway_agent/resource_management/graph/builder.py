"""Build the canonical resource-management StateGraph."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from pathway_agent.resource_management.graph.nodes import (
    agent_planning,
    finalization,
    preflight,
    scheduling,
)
from pathway_agent.resource_management.graph.routing import (
    dispatch_duration_agents,
    dispatch_resource_agents,
    route_commit_result,
    route_conflict,
    route_error,
    route_replan,
    route_request_kind,
)
from pathway_agent.resource_management.graph.state import (
    ResourceGraphInput,
    ResourceGraphOutput,
    ResourceGraphState,
)
from pathway_agent.resource_management.infrastructure.mcp import (
    ReadOnlyPlanningMCPService,
)
from pathway_agent.resource_management.infrastructure.mcp_context import (
    MCPContextAcquirer,
)
from pathway_agent.resource_management.infrastructure.repository import (
    SimulationStateRepository,
)
from pathway_agent.resource_management.orchestration.engine import ResourceGraphEngine
from pathway_agent.runtime.checkpoints import RESOURCE_RESULT_PATH


@dataclass(slots=True)
class ResourceGraphDependencies:
    """Process-local factories; checkpointed state remains data-only."""

    llm_client: Any | None = None
    planning_mcp_factory: Callable[..., Any] = ReadOnlyPlanningMCPService
    context_acquirer_factory: Callable[[Any], Any] = MCPContextAcquirer
    repository_factory: Callable[[], SimulationStateRepository] | None = None
    scheduler: Any | None = None

    def create_engine(self, state: ResourceGraphState) -> ResourceGraphEngine:
        engine = ResourceGraphEngine(
            random_seed=int(state.get("random_seed", 42)),
            llm_client=self.llm_client,
            mode=state.get("mode", "PROMPT_MULTI_AGENT"),
            use_llm=state.get("use_llm"),
            agent_configuration=state.get("agent_configuration"),
            enable_duration_agents=state.get("enable_duration_agents", True),
            enable_domain_agents=state.get("enable_domain_agents", True),
            enable_site_manager_agent=state.get("enable_site_manager_agent", True),
            enable_explanation_agent=state.get("enable_explanation_agent", True),
            duration_evidence_mode=state.get(
                "duration_evidence_mode", "clinical_plus_mcp"
            ),
            max_agent_concurrency=int(state.get("max_agent_concurrency", 8)),
        )
        if self.scheduler is not None:
            engine.scheduler = self.scheduler
        return engine

    def create_planning_mcp(
        self, state: ResourceGraphState, *, snapshot: Any | None = None
    ) -> Any:
        handoff = state.get("canonical_handoff") or state["handoff"]
        source_hash = str(
            handoff.get("source_plan_hash")
            if isinstance(handoff, dict)
            else handoff.source_plan_hash
        )
        service = self.planning_mcp_factory(
            handoff,
            source_plan_hash=source_hash,
            scenario_id=state.get("scenario_id", "DGH_AUTONOMOUS_SIM_V1"),
        )
        if snapshot is not None and service.snapshot_id != snapshot.snapshot_id:
            service = service.fork_for_snapshot(snapshot)
        return service

    def create_repository(self) -> SimulationStateRepository:
        if self.repository_factory is not None:
            return self.repository_factory()
        return SimulationStateRepository(RESOURCE_RESULT_PATH)

    def acquire_context(self, service: Any, state: ResourceGraphState) -> Any:
        return self.context_acquirer_factory(service).acquire(
            state["canonical_handoff"], scenario_id=state["scenario_id"]
        )


def build_resource_graph(
    *,
    dependencies: ResourceGraphDependencies | None = None,
    checkpointer: Any | None = None,
):
    dependencies = dependencies or ResourceGraphDependencies()
    builder = StateGraph(
        ResourceGraphState,
        input_schema=ResourceGraphInput,
        output_schema=ResourceGraphOutput,
    )

    builder.add_node("prepare_plan", _async_node(preflight.prepare_plan))
    builder.add_node(
        "prepare_resource_event", _async_node(preflight.prepare_resource_event)
    )
    builder.add_node(
        "prepare_condition_activation",
        _async_node(preflight.prepare_condition_activation),
    )
    builder.add_node("validate_handoff", _async_node(preflight.validate_handoff))
    builder.add_node(
        "acquire_mcp_context",
        _async_node(lambda state: preflight.acquire_mcp_context(state, dependencies)),
    )
    builder.add_node(
        "validate_snapshot_identity",
        _async_node(
            lambda state: preflight.validate_snapshot_identity(state, dependencies)
        ),
    )
    builder.add_node(
        "prepare_duration_fanout",
        _async_node(
            lambda state: agent_planning.prepare_duration_fanout(state, dependencies)
        ),
    )
    builder.add_node(
        "run_duration_agent",
        partial(agent_planning.run_duration_agent, dependencies=dependencies),
    )
    builder.add_node(
        "compile_operational_pathway",
        _async_node(agent_planning.compile_operational_pathway),
    )
    builder.add_node(
        "run_resource_agent",
        partial(agent_planning.run_resource_agent, dependencies=dependencies),
    )
    builder.add_node(
        "coordinate_resource_proposals",
        partial(
            agent_planning.coordinate_resource_proposals,
            dependencies=dependencies,
        ),
    )
    builder.add_node(
        "solve_schedule",
        _async_node(lambda state: scheduling.solve_schedule(state, dependencies)),
    )
    builder.add_node("evaluate_conflict", _async_node(scheduling.evaluate_conflict))
    builder.add_node(
        "site_manager", partial(scheduling.site_manager, dependencies=dependencies)
    )
    builder.add_node(
        "policy_guard",
        _async_node(lambda state: scheduling.policy_guard(state, dependencies)),
    )
    builder.add_node(
        "apply_authorised_action", _async_node(scheduling.apply_authorised_action)
    )
    builder.add_node(
        "validate_schedule",
        _async_node(lambda state: scheduling.validate_schedule(state, dependencies)),
    )
    builder.add_node(
        "explanation_agent",
        partial(finalization.explanation_agent, dependencies=dependencies),
    )
    builder.add_node(
        "project_patient_journey",
        _async_node(
            lambda state: finalization.project_patient_journey(state, dependencies)
        ),
    )
    builder.add_node(
        "commit_result",
        _async_node(lambda state: finalization.commit_result(state, dependencies)),
    )
    builder.add_node("resource_failure", _async_node(finalization.resource_failure))

    builder.add_conditional_edges(
        START,
        route_request_kind,
        [
            "prepare_plan",
            "prepare_resource_event",
            "prepare_condition_activation",
            "resource_failure",
        ],
    )
    for node in (
        "prepare_plan",
        "prepare_resource_event",
        "prepare_condition_activation",
    ):
        builder.add_edge(node, "validate_handoff")
    _add_error_route(builder, "validate_handoff", "acquire_mcp_context")
    _add_error_route(builder, "acquire_mcp_context", "validate_snapshot_identity")
    _add_error_route(builder, "validate_snapshot_identity", "prepare_duration_fanout")
    builder.add_conditional_edges(
        "prepare_duration_fanout",
        dispatch_duration_agents,
        ["run_duration_agent", "compile_operational_pathway", "resource_failure"],
    )
    builder.add_edge("run_duration_agent", "compile_operational_pathway")
    builder.add_conditional_edges(
        "compile_operational_pathway",
        dispatch_resource_agents,
        [
            "run_resource_agent",
            "coordinate_resource_proposals",
            "resource_failure",
        ],
    )
    builder.add_edge("run_resource_agent", "coordinate_resource_proposals")
    _add_error_route(builder, "coordinate_resource_proposals", "solve_schedule")
    _add_error_route(builder, "solve_schedule", "evaluate_conflict")
    builder.add_conditional_edges(
        "evaluate_conflict",
        route_conflict,
        ["site_manager", "validate_schedule", "resource_failure"],
    )
    _add_error_route(builder, "site_manager", "policy_guard")
    builder.add_edge("policy_guard", "apply_authorised_action")
    builder.add_conditional_edges(
        "apply_authorised_action",
        route_replan,
        ["solve_schedule", "validate_schedule", "resource_failure"],
    )
    _add_error_route(builder, "validate_schedule", "explanation_agent")
    _add_error_route(builder, "explanation_agent", "project_patient_journey")
    _add_error_route(builder, "project_patient_journey", "commit_result")
    builder.add_conditional_edges(
        "commit_result",
        route_commit_result,
        {"resource_failure": "resource_failure", "done": END},
    )
    builder.add_edge("resource_failure", END)
    return builder.compile(checkpointer=checkpointer)


def _add_error_route(builder: Any, source: str, destination: str) -> None:
    builder.add_conditional_edges(
        source,
        route_error,
        {"resource_failure": "resource_failure", "continue": destination},
    )


def _async_node(function: Callable[[ResourceGraphState], dict[str, Any]]):
    """Make the event-loop execution policy explicit for lightweight nodes."""

    async def invoke(state: ResourceGraphState) -> dict[str, Any]:
        return function(state)

    return invoke


# LangGraph Studio imports the exact same builder used by the Python and A2A APIs.
graph = build_resource_graph()
