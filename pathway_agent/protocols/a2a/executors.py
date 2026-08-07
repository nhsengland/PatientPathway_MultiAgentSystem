"""Official SDK executors that stream graph-node progress."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from a2a.helpers.proto_helpers import new_data_part, new_task
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Part, TaskState
from google.protobuf import json_format

from pathway_agent.clinical_plan.api import agenerate_treatment_plan
from pathway_agent.resource_management.api import agenerate_resource_plan
from pathway_agent.resource_management.domain.models import (
    ResourcePlanningResult,
)
from pathway_agent.runtime.errors import GraphExecutionError


class ClinicalGraphExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = _updater(context, event_queue)
        await _begin_task(context, event_queue)
        await updater.start_work(_status_message(updater, "clinical graph started"))
        try:
            payload = _request_payload(context)
            result = await agenerate_treatment_plan(
                payload["patient_case"],
                protocol_context=payload.get("protocol_context"),
                planning_anchor=payload.get("planning_anchor"),
                use_llm=payload.get("use_llm"),
                thread_id=context.task_id,
                progress_callback=_progress(updater),
            )
            await updater.add_artifact(
                [_data_part(result.to_dict())],
                name="IntegratedTreatmentPlanResult",
                last_chunk=True,
            )
            await updater.complete(_status_message(updater, "clinical graph completed"))
        except Exception as exc:  # noqa: BLE001 - A2A terminal boundary
            await updater.failed(_diagnostic_message(updater, exc))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await _updater(context, event_queue).cancel()


class ResourceGraphExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = _updater(context, event_queue)
        await _begin_task(context, event_queue)
        await updater.start_work(_status_message(updater, "resource graph started"))
        try:
            payload = _request_payload(context)
            previous = payload.get("previous_result")
            if previous is not None:
                previous = ResourcePlanningResult.model_validate(previous)
            result = await agenerate_resource_plan(
                payload["handoff"],
                scenario_id=payload.get("scenario_id", "DGH_AUTONOMOUS_SIM_V1"),
                planning_anchor=_datetime(payload["planning_anchor"]),
                random_seed=int(payload.get("random_seed", 42)),
                idempotency_key=payload["idempotency_key"],
                mode=payload.get("mode", "PROMPT_MULTI_AGENT"),
                use_llm=payload.get("use_llm"),
                request_kind=payload.get("request_kind", "PLAN"),
                snapshot=payload.get("snapshot"),
                event=payload.get("event"),
                previous_result=previous,
                thread_id=context.task_id,
                progress_callback=_progress(updater),
            )
            if result.provenance.get("failure_stage"):
                raise RuntimeError(
                    json.dumps(
                        {
                            "status": result.status.value,
                            "warnings": list(result.warnings),
                            "provenance": result.provenance,
                        },
                        default=str,
                    )
                )
            await updater.add_artifact(
                [_data_part(result.model_dump(mode="json"))],
                name="ResourcePlanningResult",
                last_chunk=True,
            )
            await updater.complete(_status_message(updater, "resource graph completed"))
        except Exception as exc:  # noqa: BLE001 - A2A terminal boundary
            await updater.failed(_diagnostic_message(updater, exc))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await _updater(context, event_queue).cancel()


def _updater(context: RequestContext, queue: EventQueue) -> TaskUpdater:
    if not context.task_id or not context.context_id:
        raise ValueError("A2A task and context IDs are required")
    return TaskUpdater(queue, context.task_id, context.context_id)


def _request_payload(context: RequestContext) -> dict[str, Any]:
    message = context.message
    if message is None:
        raise ValueError("A2A request has no message")
    for part in message.parts:
        if part.HasField("data"):
            value = json_format.MessageToDict(part.data)
            if isinstance(value, dict):
                return value
    text = context.get_user_input().strip()
    if text:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    raise ValueError("A2A request requires one structured JSON data part")


def _data_part(payload: dict[str, Any]) -> Part:
    return new_data_part(payload, media_type="application/json")


def _text_part(value: str) -> Part:
    return Part(text=value, media_type="text/plain")


def _status_message(updater: TaskUpdater, text: str):
    return updater.new_agent_message([_text_part(text)])


def _diagnostic_message(updater: TaskUpdater, exc: Exception):
    if isinstance(exc, GraphExecutionError):
        diagnostic = {
            "stage": exc.stage,
            "code": exc.code,
            "message": exc.message,
        }
    else:
        diagnostic = {
            "stage": "a2a_execution",
            "code": type(exc).__name__,
            "message": str(exc),
        }
    return updater.new_agent_message([_data_part({"error": diagnostic})])


def _progress(updater: TaskUpdater):
    async def emit(node_name: str) -> None:
        await updater.start_work(
            updater.new_agent_message(
                [_text_part(f"graph node completed: {node_name}")],
                metadata={"langgraph_node": node_name},
            )
        )

    return emit


def _datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


async def _begin_task(context: RequestContext, queue: EventQueue) -> None:
    if context.current_task is not None:
        return
    if not context.task_id or not context.context_id or context.message is None:
        raise ValueError("A2A task context is incomplete")
    await queue.enqueue_event(
        new_task(
            context.task_id,
            context.context_id,
            TaskState.TASK_STATE_SUBMITTED,
            history=[context.message],
        )
    )
