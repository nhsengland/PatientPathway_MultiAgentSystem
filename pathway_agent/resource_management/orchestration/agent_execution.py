"""Bound prompt-agent execution and preserve auditable failure traces."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Mapping, Sequence
from hashlib import sha256
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    AgentExecutionFailure,
    AgentTraceStatus,
    PromptAgentConfiguration,
)
from pathway_agent.resource_management.agents._shared.contracts import (
    AgentTrace as ContractTrace,
)
from pathway_agent.resource_management.domain.models import canonical_json


async def captured_agent_call(
    semaphore: asyncio.Semaphore,
    *,
    agent: Any,
    stage: str,
    trace_identity: Mapping[str, Any],
    coroutine: Coroutine[Any, Any, Any],
) -> Any:
    """Bound one fan-out call while retaining a typed failure artifact."""

    async with semaphore:
        try:
            return await coroutine
        except AgentExecutionFailure as exc:
            return exc
        except Exception as exc:  # noqa: BLE001 - isolates sibling agent failures
            return preexecution_agent_failure(
                agent=agent,
                stage=stage,
                trace_identity=trace_identity,
                error=exc,
            )


def successful_agent_runs(outcomes: Sequence[Any]) -> list[Any]:
    """Raise one failure only after every launched sibling has completed."""

    failures = [
        outcome for outcome in outcomes if isinstance(outcome, AgentExecutionFailure)
    ]
    if failures:
        traces = tuple(
            outcome.trace
            for outcome in outcomes
            if isinstance(outcome, AgentExecutionFailure) or hasattr(outcome, "trace")
        )
        primary = failures[0]
        primary.sibling_traces = traces
        raise primary
    return list(outcomes)


def preexecution_agent_failure(
    *,
    agent: Any,
    stage: str,
    trace_identity: Mapping[str, Any],
    error: Exception,
) -> AgentExecutionFailure:
    """Represent validation/tool exceptions with the auditable Agent contract."""

    agent_id = str(getattr(agent, "AGENT_ID", "unknown_prompt_agent"))
    configuration = agent.configuration
    prompt_hash = sha256(
        canonical_json(
            {
                "system_prompt": getattr(agent, "SYSTEM_PROMPT", ""),
                "required_output": getattr(agent, "REQUIRED_OUTPUT", {}),
                "prompt_version": getattr(agent, "PROMPT_VERSION", "unknown"),
            }
        ).encode("utf-8")
    ).hexdigest()
    input_hash = sha256(
        canonical_json(
            {
                "agent_id": agent_id,
                "stage": stage,
                "trace_identity": trace_identity,
            }
        ).encode("utf-8")
    ).hexdigest()
    error_text = f"{type(error).__name__}: {error}"
    trace = ContractTrace(
        trace_id="trace-"
        + sha256(f"{agent_id}|{stage}|{input_hash}".encode()).hexdigest()[:24],
        agent_id=agent_id,
        stage=stage,
        prompt_version=str(getattr(agent, "PROMPT_VERSION", "unknown")),
        model_id=configuration.model_id,
        profile_id=configuration.profile_id,
        profile_version=configuration.profile_version,
        prompt_hash=prompt_hash,
        input_hash=input_hash,
        output_hash=None,
        configuration_hash=agent.configuration_hash,
        attempts=1,
        correction_used=False,
        status=AgentTraceStatus.FAILED,
        validation_errors=(error_text,),
        latency_ms=0,
    )
    return AgentExecutionFailure(
        agent_id=agent_id,
        stage=stage,
        errors=(error_text,),
        trace=trace,
    )


def agent_configuration(
    llm_client: Any | None,
    supplied: PromptAgentConfiguration | Mapping[str, Any] | None,
) -> PromptAgentConfiguration:
    if isinstance(supplied, PromptAgentConfiguration):
        return supplied
    if supplied is not None:
        return PromptAgentConfiguration.model_validate(supplied)
    model_id = str(
        getattr(llm_client, "model", None)
        or getattr(llm_client, "model_id", None)
        or "unconfigured"
    )
    return PromptAgentConfiguration(
        model_id=model_id,
        profile_id="resource-planning",
        profile_version="1.0.0",
        temperature=0.0,
        configuration={},
    )


def configuration_failure_trace(
    configuration: PromptAgentConfiguration,
) -> ContractTrace:
    digest = sha256(
        canonical_json(configuration.model_dump(mode="json")).encode("utf-8")
    ).hexdigest()
    return ContractTrace(
        trace_id="trace-" + digest[:24],
        agent_id="resource_planning_graph",
        stage="configuration",
        prompt_version="resource-graph-v1",
        model_id=configuration.model_id,
        profile_id=configuration.profile_id,
        profile_version=configuration.profile_version,
        prompt_hash=digest,
        input_hash=digest,
        output_hash=None,
        configuration_hash=digest,
        attempts=1,
        correction_used=False,
        status=AgentTraceStatus.FAILED,
        validation_errors=("PROMPT_MULTI_AGENT requires an explicit llm_client",),
        latency_ms=0,
    )
