"""Shared fail-closed runtime for resource-planning prompt agents.

Every public ``*Agent`` in this module performs a real structured LLM
completion.  The domain agents are deliberately tool-mediated: they discover
eligible candidates first and may then query operational evidence only for
those returned resource IDs.  They emit proposals, never reservations or
canonical calendar times.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import date, datetime
from enum import Enum
from hashlib import sha256
from time import perf_counter_ns
from typing import Any, ClassVar, Protocol, TypeVar, cast

from pydantic import BaseModel

from pathway_agent.resource_management.agents._shared.contracts import (
    AgentContractModel,
    AgentExecutionFailure,
    AgentTrace,
    AgentTraceStatus,
    PromptAgentConfiguration,
    PromptAgentRun,
)
from pathway_agent.shared.llm.client import completion_kwargs_for_agent

JsonMapping = Mapping[str, Any]
MCPQuery = Callable[
    [str, Mapping[str, Any]],
    Mapping[str, Any] | Awaitable[Mapping[str, Any]],
]
GroundingHook = Callable[
    [str, Mapping[str, Any], AgentContractModel],
    Awaitable[None] | None,
]


class AsyncCompatibleLLMClient(Protocol):
    """Structural protocol accepted by both sync and async LLM clients."""

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_output_tokens: int | None = None,
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        """Return one structured JSON object."""


_OutputT = TypeVar("_OutputT", bound=AgentContractModel)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return to_jsonable(value.model_dump(mode="json"))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {
            str(key): to_jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [to_jsonable(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
        return items
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        to_jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def mapping(value: Any, field_name: str) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a JSON object")
    return {str(key): to_jsonable(item) for key, item in value.items()}


def sequence_of_mappings(
    value: Sequence[Mapping[str, Any] | BaseModel],
    field_name: str,
) -> list[dict[str, Any]]:
    return [mapping(item, f"{field_name}[{index}]") for index, item in enumerate(value)]


def required_id(value: Mapping[str, Any], *names: str) -> str:
    for name in names:
        candidate = value.get(name)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    raise ValueError(f"missing required ID; expected one of {names}")


async def maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class PromptRunner:
    """Shared two-attempt structured-completion machinery."""

    AGENT_ID: ClassVar[str]
    SYSTEM_PROMPT: ClassVar[str]
    REQUIRED_OUTPUT: ClassVar[dict[str, Any]]
    PROMPT_VERSION: ClassVar[str]

    def __init__(
        self,
        *,
        llm_client: AsyncCompatibleLLMClient,
        configuration: PromptAgentConfiguration | Mapping[str, Any],
        grounding_hook: GroundingHook | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.configuration = (
            configuration
            if isinstance(configuration, PromptAgentConfiguration)
            else PromptAgentConfiguration.model_validate(configuration)
        )
        self.grounding_hook = grounding_hook

    @property
    def configuration_hash(self) -> str:
        return canonical_hash(
            {
                "agent_id": self.AGENT_ID,
                "prompt_version": self.PROMPT_VERSION,
                "system_prompt": self.SYSTEM_PROMPT,
                "required_output": self.REQUIRED_OUTPUT,
                "configuration": self.configuration,
            }
        )

    async def _complete(
        self,
        *,
        system_prompt: str,
        payload: dict[str, Any],
    ) -> Mapping[str, Any]:
        method = self.llm_client.complete_json
        completion_kwargs = completion_kwargs_for_agent(
            method,
            agent_id=self.AGENT_ID,
            system_prompt=system_prompt,
            user_payload=payload,
        )
        if inspect.iscoroutinefunction(method):
            raw = await method(**completion_kwargs)
        else:
            # Keep the public provider-neutral client compatible while making
            # the per-activity and per-domain fan-out genuinely concurrent.
            raw = await asyncio.to_thread(
                method,
                **completion_kwargs,
            )
            raw = await maybe_await(raw)
        if not isinstance(raw, Mapping):
            raise ValueError("LLM response must be one JSON object")
        return cast(Mapping[str, Any], raw)

    async def _execute(
        self,
        *,
        agent_id: str,
        stage: str,
        payload: Mapping[str, Any],
        output_model: type[_OutputT],
        validate_output: Callable[[_OutputT], None],
        normalise_locked_fields: (
            Callable[[Mapping[str, Any]], Mapping[str, Any]] | None
        ) = None,
    ) -> PromptAgentRun[_OutputT]:
        started_ns = perf_counter_ns()
        complete_payload = {
            **mapping(payload, "payload"),
            "stage": stage,
            "agent_id": agent_id,
            "prompt_version": self.PROMPT_VERSION,
            "profile": self.configuration.model_dump(mode="json"),
            "required_output": self.REQUIRED_OUTPUT,
        }
        prompt_hash = canonical_hash(
            {
                "system_prompt": self.SYSTEM_PROMPT,
                "required_output": self.REQUIRED_OUTPUT,
                "prompt_version": self.PROMPT_VERSION,
            }
        )
        input_hash = canonical_hash(complete_payload)
        trace_id = (
            "trace-"
            + canonical_hash(
                {
                    "agent_id": agent_id,
                    "stage": stage,
                    "prompt_hash": prompt_hash,
                    "input_hash": input_hash,
                    "configuration_hash": self.configuration_hash,
                }
            )[:24]
        )
        errors: list[str] = []
        previous_response: Mapping[str, Any] | None = None
        total_input_tokens: int | None = None
        total_output_tokens: int | None = None

        for attempt in (1, 2):
            correction = attempt == 2
            system_prompt = self.SYSTEM_PROMPT
            attempt_payload = complete_payload
            if correction:
                system_prompt += (
                    "\n\nCORRECTION: The previous response failed strict schema or "
                    "grounding validation. Return one complete corrected JSON "
                    "object only; do not discuss the error."
                )
                attempt_payload = {
                    **complete_payload,
                    "stage": f"{stage}_schema_correction",
                    "previous_response": to_jsonable(previous_response),
                    "validation_error": errors[-1],
                }
            try:
                raw = await self._complete(
                    system_prompt=system_prompt,
                    payload=attempt_payload,
                )
                raw_input_tokens = getattr(raw, "input_tokens", None)
                raw_output_tokens = getattr(raw, "output_tokens", None)
                if isinstance(raw_input_tokens, int) and not isinstance(
                    raw_input_tokens, bool
                ):
                    total_input_tokens = (total_input_tokens or 0) + raw_input_tokens
                if isinstance(raw_output_tokens, int) and not isinstance(
                    raw_output_tokens, bool
                ):
                    total_output_tokens = (total_output_tokens or 0) + raw_output_tokens
                previous_response = raw
                candidate = (
                    normalise_locked_fields(raw)
                    if normalise_locked_fields is not None
                    else raw
                )
                output = output_model.model_validate(candidate)
                validate_output(output)
                if self.grounding_hook is not None:
                    await maybe_await(
                        self.grounding_hook(agent_id, complete_payload, output)
                    )
                trace = AgentTrace(
                    trace_id=trace_id,
                    agent_id=agent_id,
                    stage=stage,
                    prompt_version=self.PROMPT_VERSION,
                    model_id=self.configuration.model_id,
                    profile_id=self.configuration.profile_id,
                    profile_version=self.configuration.profile_version,
                    prompt_hash=prompt_hash,
                    input_hash=input_hash,
                    output_hash=canonical_hash(output),
                    configuration_hash=self.configuration_hash,
                    attempts=attempt,
                    correction_used=correction,
                    status=AgentTraceStatus.SUCCEEDED,
                    validation_errors=tuple(errors),
                    latency_ms=max(0, (perf_counter_ns() - started_ns) // 1_000_000),
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                )
                return PromptAgentRun(output=output, trace=trace)
            except Exception as exc:  # noqa: BLE001 - bounded agent boundary
                errors.append(f"{type(exc).__name__}: {exc}")

        trace = AgentTrace(
            trace_id=trace_id,
            agent_id=agent_id,
            stage=stage,
            prompt_version=self.PROMPT_VERSION,
            model_id=self.configuration.model_id,
            profile_id=self.configuration.profile_id,
            profile_version=self.configuration.profile_version,
            prompt_hash=prompt_hash,
            input_hash=input_hash,
            output_hash=None,
            configuration_hash=self.configuration_hash,
            attempts=2,
            correction_used=True,
            status=AgentTraceStatus.FAILED,
            validation_errors=tuple(errors),
            latency_ms=max(0, (perf_counter_ns() - started_ns) // 1_000_000),
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )
        raise AgentExecutionFailure(
            agent_id=agent_id,
            stage=stage,
            errors=tuple(errors),
            trace=trace,
        )
