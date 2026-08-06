"""Public async-first entrypoints for the clinical planning graph."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any
from uuid import uuid4

from pathway_agent.clinical_plan.graph import (
    ClinicalGraphDependencies,
    build_clinical_graph,
)
from pathway_agent.clinical_plan.infrastructure.cases import (
    DEFAULT_PATIENT_CASE,
    load_patient_case,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
)
from pathway_agent.clinical_plan.result import IntegratedTreatmentPlanResult
from pathway_agent.runtime.checkpoints import clinical_checkpoint
from pathway_agent.runtime.errors import GraphExecutionError
from pathway_agent.shared.llm import build_default_llm_client, llm_enabled_from_env
from pathway_agent.shared.llm.client import LLMClient
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import ConfigurationError


async def agenerate_treatment_plan(
    patient_input: JsonDict,
    *,
    registry: ClinicalRegistry | None = None,
    use_llm: bool | None = None,
    llm_client: LLMClient | None = None,
    protocol_context: list[JsonDict] | None = None,
    planning_anchor: datetime | str | None = None,
    thread_id: str | None = None,
    checkpointer: Any | None = None,
    progress_callback: Callable[[str], Awaitable[None] | None] | None = None,
) -> IntegratedTreatmentPlanResult:
    llm_client = _resolve_llm_client(use_llm=use_llm, llm_client=llm_client)
    dependencies = ClinicalGraphDependencies(
        registry=registry,
        llm_client=llm_client,
    )
    initial_state = {
        "patient_input": patient_input,
        "protocol_context": protocol_context or [],
        "planning_anchor": planning_anchor,
    }
    config = {
        "configurable": {
            "thread_id": thread_id or f"clinical:{uuid4().hex}",
        },
        "max_concurrency": 4,
    }
    if checkpointer is not None:
        graph = build_clinical_graph(
            dependencies=dependencies,
            checkpointer=checkpointer,
        )
        output = await _invoke_graph(graph, initial_state, config, progress_callback)
    else:
        async with clinical_checkpoint() as saver:
            graph = build_clinical_graph(
                dependencies=dependencies,
                checkpointer=saver,
            )
            output = await _invoke_graph(
                graph, initial_state, config, progress_callback
            )
    error = output.get("error")
    if error:
        raise GraphExecutionError(
            stage=error["stage"],
            code=error["code"],
            message=error["message"],
        )
    return output["result"]


def generate_treatment_plan(*args, **kwargs) -> IntegratedTreatmentPlanResult:
    return _run_sync(agenerate_treatment_plan, *args, **kwargs)


async def agenerate_treatment_plan_for_case(
    case_id_or_name: str = DEFAULT_PATIENT_CASE,
    **kwargs,
) -> IntegratedTreatmentPlanResult:
    return await agenerate_treatment_plan(load_patient_case(case_id_or_name), **kwargs)


def generate_treatment_plan_for_case(
    case_id_or_name: str = DEFAULT_PATIENT_CASE,
    **kwargs,
) -> IntegratedTreatmentPlanResult:
    return _run_sync(agenerate_treatment_plan_for_case, case_id_or_name, **kwargs)


def _resolve_llm_client(
    *, use_llm: bool | None, llm_client: LLMClient | None
) -> LLMClient:
    if llm_client is not None:
        return llm_client
    enabled = llm_enabled_from_env() if use_llm is None else use_llm
    if not enabled:
        raise ConfigurationError(
            "clinical planning requires llm_client or use_llm=True"
        )
    return build_default_llm_client()


def _run_sync(async_function, *args, **kwargs):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(async_function(*args, **kwargs))
    raise RuntimeError("Use the async clinical API inside an active event loop")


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
