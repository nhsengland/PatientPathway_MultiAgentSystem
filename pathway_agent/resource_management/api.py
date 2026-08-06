"""Async-first Python API for the resource-planning graph."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any
from uuid import uuid4

from pathway_agent.resource_management.agents.contracts import (
    PromptAgentConfiguration,
)
from pathway_agent.resource_management.domain.models import (
    ConditionActivationEvent,
    ResourceEvent,
    ResourcePlanningMode,
    ResourcePlanningResult,
)
from pathway_agent.resource_management.graph.builder import (
    ResourceGraphDependencies,
    build_resource_graph,
)
from pathway_agent.runtime.checkpoints import resource_checkpoint
from pathway_agent.shared.llm import build_default_llm_client, llm_enabled_from_env
from pathway_agent.shared.llm.client import LLMClient


async def agenerate_resource_plan(
    handoff: Any,
    *,
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    planning_anchor: datetime,
    random_seed: int = 42,
    idempotency_key: str,
    mode: ResourcePlanningMode | str = ResourcePlanningMode.PROMPT_MULTI_AGENT,
    use_llm: bool | None = None,
    llm_client: LLMClient | None = None,
    agent_configuration: PromptAgentConfiguration | dict[str, Any] | None = None,
    enable_duration_agents: bool = True,
    enable_domain_agents: bool = True,
    enable_site_manager_agent: bool = True,
    enable_explanation_agent: bool = True,
    duration_evidence_mode: str = "clinical_plus_mcp",
    max_agent_concurrency: int = 8,
    thread_id: str | None = None,
    checkpointer: Any | None = None,
    dependencies: ResourceGraphDependencies | None = None,
    request_kind: str = "PLAN",
    snapshot: Any | None = None,
    event: ResourceEvent | ConditionActivationEvent | dict[str, Any] | None = None,
    previous_result: ResourcePlanningResult | None = None,
    progress_callback: Callable[[str], Awaitable[None] | None] | None = None,
) -> ResourcePlanningResult:
    """Invoke the canonical resource graph for planning or a locked replan."""

    planning_mode = ResourcePlanningMode(mode)
    if llm_client is None and planning_mode == ResourcePlanningMode.PROMPT_MULTI_AGENT:
        enabled = llm_enabled_from_env() if use_llm is None else use_llm
        if enabled:
            llm_client = build_default_llm_client()
    values = {
        "request_kind": request_kind,
        "handoff": handoff,
        "scenario_id": scenario_id,
        "planning_anchor": planning_anchor,
        "random_seed": random_seed,
        "idempotency_key": idempotency_key,
        "mode": planning_mode,
        "use_llm": use_llm,
        "agent_configuration": agent_configuration,
        "enable_duration_agents": enable_duration_agents,
        "enable_domain_agents": enable_domain_agents,
        "enable_site_manager_agent": enable_site_manager_agent,
        "enable_explanation_agent": enable_explanation_agent,
        "duration_evidence_mode": duration_evidence_mode,
        "max_agent_concurrency": max_agent_concurrency,
        "supplied_snapshot": snapshot,
        "event": event,
        "previous_result": previous_result,
        "mcp_calls": [],
        "duration_decisions_by_activity": {},
        "duration_traces": [],
        "contract_contributions": {},
        "resource_traces": [],
        "failures": [],
    }
    config = {
        "configurable": {"thread_id": thread_id or f"resource:{uuid4().hex}"},
        "max_concurrency": max_agent_concurrency,
    }
    graph_dependencies = dependencies or ResourceGraphDependencies(
        llm_client=llm_client
    )
    if graph_dependencies.llm_client is None and llm_client is not None:
        graph_dependencies.llm_client = llm_client
    if checkpointer is not None:
        graph = build_resource_graph(
            dependencies=graph_dependencies,
            checkpointer=checkpointer,
        )
        output = await _invoke_graph(graph, values, config, progress_callback)
    else:
        async with resource_checkpoint() as saver:
            graph = build_resource_graph(
                dependencies=graph_dependencies,
                checkpointer=saver,
            )
            output = await _invoke_graph(graph, values, config, progress_callback)
    return output["result"]


def generate_resource_plan(*args: Any, **kwargs: Any) -> ResourcePlanningResult:
    """Synchronous facade; async callers must use ``agenerate_resource_plan``."""

    _require_no_running_loop("agenerate_resource_plan")
    return asyncio.run(agenerate_resource_plan(*args, **kwargs))


async def areplan_resource_event(
    handoff: Any,
    *,
    snapshot: Any,
    event: ResourceEvent | dict[str, Any],
    previous_result: ResourcePlanningResult,
    **kwargs: Any,
) -> ResourcePlanningResult:
    return await agenerate_resource_plan(
        handoff,
        request_kind="RESOURCE_EVENT_REPLAN",
        snapshot=snapshot,
        event=event,
        previous_result=previous_result,
        **kwargs,
    )


async def aactivate_condition(
    handoff: Any,
    *,
    snapshot: Any,
    event: ConditionActivationEvent | dict[str, Any],
    previous_result: ResourcePlanningResult,
    **kwargs: Any,
) -> ResourcePlanningResult:
    return await agenerate_resource_plan(
        handoff,
        request_kind="CONDITION_ACTIVATION_REPLAN",
        snapshot=snapshot,
        event=event,
        previous_result=previous_result,
        **kwargs,
    )


def replan_resource_event(*args: Any, **kwargs: Any) -> ResourcePlanningResult:
    _require_no_running_loop("areplan_resource_event")
    return asyncio.run(areplan_resource_event(*args, **kwargs))


def activate_condition(*args: Any, **kwargs: Any) -> ResourcePlanningResult:
    _require_no_running_loop("aactivate_condition")
    return asyncio.run(aactivate_condition(*args, **kwargs))


def _require_no_running_loop(async_name: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"A running event loop was detected; await {async_name}(...) instead."
    )


async def _invoke_graph(graph, values, config, callback):
    if callback is None:
        return await graph.ainvoke(values, config=config)
    async for update in graph.astream(values, config=config, stream_mode="updates"):
        for node_name in update:
            if node_name.startswith("__"):
                continue
            emitted = callback(node_name)
            if inspect.isawaitable(emitted):
                await emitted
    return (await graph.aget_state(config)).values


__all__ = [
    "aactivate_condition",
    "activate_condition",
    "agenerate_resource_plan",
    "areplan_resource_event",
    "generate_resource_plan",
    "replan_resource_event",
]
