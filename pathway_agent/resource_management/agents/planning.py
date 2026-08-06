"""Prompt-driven, fail-closed resource-planning agents.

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
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import date, datetime
from enum import Enum
from hashlib import sha256
from time import perf_counter_ns
from typing import Any, ClassVar, Protocol, TypeVar, cast

from pydantic import BaseModel

from pathway_agent.resource_management.agents.contracts import (
    AgentContractModel,
    AgentExecutionFailure,
    AgentTrace,
    AgentTraceStatus,
    CoordinatedResourcePlan,
    DurationAgentDecision,
    DurationDecisionBasis,
    DurationEvidenceRole,
    PromptAgentConfiguration,
    PromptAgentRun,
    ResourceDomainContribution,
    ResourcePlanExplanation,
    SiteManagerDecision,
    SiteManagerDecisionKind,
)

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
    ) -> Mapping[str, Any] | Awaitable[Mapping[str, Any]]:
        """Return one structured JSON object."""


_OutputT = TypeVar("_OutputT", bound=AgentContractModel)


_DURATION_REQUIRED_OUTPUT: dict[str, Any] = {
    "activity_id": "exact supplied activity ID",
    "agent_id": "exact supplied responsible duration agent ID",
    "unconstrained_minutes_per_occurrence": (
        "strict positive integer, or null when not estimable/applicable"
    ),
    "occurrence_count": "exact supplied strict positive integer or null",
    "basis": ("clinical, clinical_plus_resource_reference, or resource_reference"),
    "rationale": "professional evidence-grounded rationale",
    "evidence_ids": [
        "only intrinsic_service_reference evidence IDs used in the estimate"
    ],
    "excluded_evidence_ids": [
        "supplied non-intrinsic evidence IDs excluded from execution duration"
    ],
    "disagreement": "boolean indicating material clinical/reference disagreement",
}


_DOMAIN_REQUIRED_OUTPUT: dict[str, Any] = {
    "contribution_id": "exact expected contribution ID",
    "activity_id": "exact supplied activity ID",
    "requirement_id": "exact supplied requirement ID",
    "agent_id": "exact supplied domain agent ID",
    "resource_kind": "exact supplied resource kind",
    "options": [
        {
            "option_id": "stable unique option ID",
            "requirement_id": "exact supplied requirement ID",
            "resource_id": "one candidate resource returned by MCP",
            "rank": "strict integer contiguous from 1",
            "candidate_start_slot": (
                "optional advisory slot within the requested query window"
            ),
            "candidate_end_slot": (
                "optional advisory exclusive slot; never a canonical time"
            ),
            "rationale": "domain-professional rationale",
            "evidence_ids": ["one or more exact MCP evidence IDs"],
        }
    ],
    "hard_failures": ["explicit grounded reason when no valid option exists"],
    "professional_rationale": "concise domain-level reasoning",
}


_COORDINATOR_REQUIRED_OUTPUT: dict[str, Any] = {
    "choices": [
        {
            "requirement_id": "exact supplied requirement ID",
            "contribution_id": "exact supplied contribution ID",
            "selected_option_id": (
                "one option from that contribution, or null if none is safe"
            ),
            "alternate_option_ids": [
                "remaining option IDs from that same contribution"
            ],
            "rationale": "cross-domain coordination rationale",
        }
    ],
    "coordination_rationale": "overall bounded coordination rationale",
}


_SITE_MANAGER_REQUIRED_OUTPUT: dict[str, Any] = {
    "decision": "apply_authorized_action or no_safe_action",
    "authorized_action_id": (
        "exact supplied authorized action ID, or null for no_safe_action"
    ),
    "rationale": "operational rationale grounded in the conflict and policy",
    "evidence_ids": ["exact supplied evidence IDs"],
}


_EXPLANATION_REQUIRED_OUTPUT: dict[str, Any] = {
    "activity_rationales": [
        {
            "activity_id": "exact solver entry activity ID",
            "duration_decision_id": (
                "exact locked duration decision ID from the solver entry"
            ),
            "scheduling_rationale": (
                "must begin with the exact supplied SOLVER_FACTS_SHA256 token, "
                "then explain duration/resource reasoning without restating "
                "calendar times, resource IDs, or a disposition value"
            ),
            "evidence_ids": ["only supplied evidence IDs"],
        }
    ],
    "summary": "concise explanation of the locked resource plan",
}


_DURATION_SYSTEM_PROMPT = """You are UnconstrainedDurationAgent, a clinical-operational
duration specialist. Estimate the hands-on or intrinsic service execution time
for exactly one frozen clinical activity under ideal immediate resource
availability. Preserve the ClinicalAgent value and rationale as immutable
input; your output is a separate operational decision.

You may use only duration evidence supplied in this payload. Only evidence
classified intrinsic_service_reference may change the unconstrained execution
duration. Explicitly exclude resource_hold, recovery, placement_dwell,
result_turnaround and any other non-intrinsic duration from the execution
estimate. Capacity, availability, allocations and queue/wait evidence are
outside your role and must never be considered. Do not flatten recurrence into
total time. If neither the clinical value nor an intrinsic reference supports
an estimate, return null rather than inventing a default.

Return exactly one JSON object matching required_output. Do not propose
resources, queue time, start/end times or schedule changes."""


_DOMAIN_SYSTEM_PROMPT = """You are {agent_name}, the resource-domain specialist for
{domain_description}. Rank only the candidates and operational evidence
returned by the read-only planning MCP context. Apply the supplied hard
capabilities, forbidden capabilities, quantity and resource-hold duration.
Keep execution duration, resource occupancy, queue/wait, turnaround, recovery
and placement dwell as distinct concepts.

Your candidate slot window is advisory solver input only. Never claim a
reservation and never emit planned_start, planned_end or any canonical
calendar time. Never invent a resource, evidence ID, capacity fact or
allocation. If no safe grounded option exists, return no options and at least
one explicit hard failure. Return exactly one JSON object matching
required_output."""


_COORDINATOR_SYSTEM_PROMPT = """You are ResourcePlanCoordinatorAgent. Coordinate the
supplied, independently grounded domain contributions into solver-consumable
choices. Select and order only option IDs already proposed for each
requirement. Consider cross-domain compatibility and preserve explicit hard
failures.

You may not edit, add or remove a clinical activity; alter any duration
decision; invent a resource; or emit a canonical start/end time. The
deterministic global solver owns final feasibility and calendar placement.
Return exactly one JSON object matching required_output."""


_SITE_MANAGER_SYSTEM_PROMPT = """You are SiteManagerAgent. Review one solver capacity
conflict and choose at most one action from the supplied policy-authorized
action list. You cannot invent, parameterize, broaden or combine actions. A
later deterministic PolicyGuard will validate your selection before a
bounded re-solve. If no supplied action is safe and relevant, choose
no_safe_action. Never change clinical content, duration decisions or solver
times. Return exactly one JSON object matching required_output."""


_EXPLANATION_SYSTEM_PROMPT = """You are ResourcePlanExplanationAgent. Explain an
already locked deterministic solver result. Produce exactly one non-empty
rationale for every supplied schedule entry, including inactive, unmapped,
blocked and deferred activities. Explain execution duration separately from
resource occupancy, waiting, turnaround, recovery and placement dwell.

The solver entries are immutable. Do not propose alternatives and do not emit
or rewrite planned_start, planned_end, disposition or resource assignments.
For each activity, begin scheduling_rationale with its exact supplied
SOLVER_FACTS_SHA256 token followed by a space. The prose after that token must
not restate any exact calendar time, slot, resource ID, or disposition value.
Use only supplied duration decision IDs and evidence IDs. Return exactly one
JSON object matching required_output."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _jsonable(value.model_dump(mode="json"))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_jsonable(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
        return items
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def _mapping(value: Any, field_name: str) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a JSON object")
    return {str(key): _jsonable(item) for key, item in value.items()}


def _sequence_of_mappings(
    value: Sequence[Mapping[str, Any] | BaseModel],
    field_name: str,
) -> list[dict[str, Any]]:
    return [
        _mapping(item, f"{field_name}[{index}]") for index, item in enumerate(value)
    ]


def _required_id(value: Mapping[str, Any], *names: str) -> str:
    for name in names:
        candidate = value.get(name)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    raise ValueError(f"missing required ID; expected one of {names}")


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class _PromptRunner:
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
        return _canonical_hash(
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
        if inspect.iscoroutinefunction(method):
            raw = await method(
                system_prompt=system_prompt,
                user_payload=payload,
            )
        else:
            # Keep the public provider-neutral client compatible while making
            # the per-activity and per-domain fan-out genuinely concurrent.
            raw = await asyncio.to_thread(
                method,
                system_prompt=system_prompt,
                user_payload=payload,
            )
            raw = await _maybe_await(raw)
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
            **_mapping(payload, "payload"),
            "stage": stage,
            "agent_id": agent_id,
            "prompt_version": self.PROMPT_VERSION,
            "profile": self.configuration.model_dump(mode="json"),
            "required_output": self.REQUIRED_OUTPUT,
        }
        prompt_hash = _canonical_hash(
            {
                "system_prompt": self.SYSTEM_PROMPT,
                "required_output": self.REQUIRED_OUTPUT,
                "prompt_version": self.PROMPT_VERSION,
            }
        )
        input_hash = _canonical_hash(complete_payload)
        trace_id = (
            "trace-"
            + _canonical_hash(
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
                    "previous_response": _jsonable(previous_response),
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
                    await _maybe_await(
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
                    output_hash=_canonical_hash(output),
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


class UnconstrainedDurationAgent(_PromptRunner):
    """Estimate per-occurrence execution duration without scheduling facts."""

    AGENT_ID = "unconstrained_duration_agent"
    SYSTEM_PROMPT = _DURATION_SYSTEM_PROMPT
    REQUIRED_OUTPUT = _DURATION_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-duration-v1.1"

    async def run(
        self,
        *,
        activity_context: Mapping[str, Any],
        duration_evidence: Sequence[Mapping[str, Any]],
        responsible_profile: Mapping[str, Any],
    ) -> PromptAgentRun[DurationAgentDecision]:
        context = _mapping(activity_context, "activity_context")
        evidence = _sequence_of_mappings(duration_evidence, "duration_evidence")
        profile = _mapping(responsible_profile, "responsible_profile")
        _reject_scheduling_inputs(context)
        _reject_scheduling_inputs(evidence)

        activity_id = _required_id(context, "activity_id", "source_activity_id")
        clinical = context.get("activity_duration")
        if not isinstance(clinical, Mapping):
            raise ValueError(
                "activity_context must contain an activity_duration object"
            )
        clinical_data = _mapping(clinical, "activity_duration")
        clinical_minutes = clinical_data.get("minutes_per_occurrence")
        occurrence_count = clinical_data.get("occurrence_count")
        status = str(clinical_data.get("status") or "").strip().lower()
        _strict_optional_positive_int(
            clinical_minutes, "activity_duration.minutes_per_occurrence"
        )
        _strict_optional_positive_int(
            occurrence_count, "activity_duration.occurrence_count"
        )
        if not status:
            raise ValueError("activity_duration.status is required")

        evidence_roles: dict[str, DurationEvidenceRole] = {}
        for index, item in enumerate(evidence):
            evidence_id = _required_id(item, "evidence_id")
            if evidence_id in evidence_roles:
                raise ValueError(f"duplicate duration evidence ID: {evidence_id}")
            role_value = item.get("evidence_role", item.get("role"))
            try:
                role = DurationEvidenceRole(str(role_value))
            except ValueError as exc:
                raise ValueError(
                    f"duration_evidence[{index}] has invalid evidence role"
                ) from exc
            if role == DurationEvidenceRole.QUEUE_WAIT:
                raise ValueError(
                    "queue_wait evidence must not be exposed to "
                    "UnconstrainedDurationAgent"
                )
            eligible = item.get("eligible_for_unconstrained_duration")
            if eligible is not None:
                if not isinstance(eligible, bool):
                    raise ValueError(
                        "eligible_for_unconstrained_duration must be boolean"
                    )
                if eligible != (
                    role == DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
                ):
                    raise ValueError(
                        "duration evidence eligibility conflicts with its "
                        "deterministic semantic role"
                    )
            evidence_roles[evidence_id] = role

        agent_id = f"{self.AGENT_ID}:{self.configuration.profile_id}"
        payload = {
            "activity_context": context,
            "duration_evidence": evidence,
            "responsible_clinical_profile": profile,
            "locked_output_fields": {
                "occurrence_count": occurrence_count,
                "clinical_basis_minutes_per_occurrence": clinical_minutes,
                "clinical_basis_evidence_ids": [],
                "excluded_evidence_ids": sorted(
                    evidence_id
                    for evidence_id, role in evidence_roles.items()
                    if role != DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
                ),
            },
            "duration_semantics": {
                "estimate": "unconstrained execution minutes per occurrence",
                "excluded": [
                    "resource occupancy",
                    "recovery",
                    "placement dwell",
                    "queue or wait",
                    "result turnaround",
                    "transport",
                ],
            },
        }

        expected_excluded = {
            evidence_id
            for evidence_id, role in evidence_roles.items()
            if role != DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
        }

        def normalise_locked_fields(raw: Mapping[str, Any]) -> Mapping[str, Any]:
            """Copy only deterministic duration invariants from authority input."""

            candidate = dict(raw)
            candidate["occurrence_count"] = occurrence_count
            candidate["excluded_evidence_ids"] = sorted(expected_excluded)
            if str(candidate.get("basis") or "").strip().lower() == "clinical":
                candidate["unconstrained_minutes_per_occurrence"] = clinical_minutes
                candidate["evidence_ids"] = []
            return candidate

        def validate(output: DurationAgentDecision) -> None:
            if output.activity_id != activity_id:
                raise ValueError("duration decision references another activity")
            if output.agent_id != agent_id:
                raise ValueError("duration decision has an unexpected agent_id")
            if output.occurrence_count != occurrence_count:
                raise ValueError("duration decision changed occurrence_count")
            unknown_ids = (
                set(output.evidence_ids) | set(output.excluded_evidence_ids)
            ) - set(evidence_roles)
            if unknown_ids:
                raise ValueError(
                    "duration decision references unknown evidence IDs: "
                    + ", ".join(sorted(unknown_ids))
                )
            non_intrinsic_used = {
                evidence_id
                for evidence_id in output.evidence_ids
                if evidence_roles[evidence_id]
                != DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
            }
            if non_intrinsic_used:
                raise ValueError(
                    "only intrinsic_service_reference evidence may support "
                    "unconstrained duration"
                )
            if set(output.excluded_evidence_ids) != expected_excluded:
                raise ValueError(
                    "all and only non-intrinsic evidence must be explicitly "
                    "listed in excluded_evidence_ids"
                )
            clinical_known = isinstance(clinical_minutes, int) and not isinstance(
                clinical_minutes, bool
            )
            is_not_applicable = status in {
                "not_applicable",
                "activity_duration_not_applicable",
            }
            if is_not_applicable:
                if output.unconstrained_minutes_per_occurrence is not None:
                    raise ValueError(
                        "not-applicable activity duration must remain null"
                    )
                if output.evidence_ids:
                    raise ValueError(
                        "not-applicable activity cannot use duration evidence"
                    )
                return
            if output.basis == DurationDecisionBasis.CLINICAL:
                if output.evidence_ids:
                    raise ValueError(
                        "clinical basis cannot cite resource-reference evidence"
                    )
                expected = clinical_minutes if clinical_known else None
                if output.unconstrained_minutes_per_occurrence != expected:
                    raise ValueError(
                        "clinical basis must preserve the clinical duration"
                    )
            elif output.basis == DurationDecisionBasis.CLINICAL_PLUS_RESOURCE_REFERENCE:
                if not clinical_known or not output.evidence_ids:
                    raise ValueError(
                        "clinical_plus_resource_reference requires both "
                        "clinical minutes and intrinsic evidence"
                    )
            elif output.basis == DurationDecisionBasis.RESOURCE_REFERENCE:
                if clinical_known or not output.evidence_ids:
                    raise ValueError(
                        "resource_reference is only valid when clinical minutes "
                        "are unavailable and intrinsic evidence is cited"
                    )
            if output.unconstrained_minutes_per_occurrence is None and (
                clinical_known or output.evidence_ids
            ):
                raise ValueError(
                    "supported duration decision cannot discard all estimates"
                )

        return await self._execute(
            agent_id=agent_id,
            stage="unconstrained_duration",
            payload=payload,
            output_model=DurationAgentDecision,
            validate_output=validate,
            normalise_locked_fields=normalise_locked_fields,
        )


def _strict_optional_positive_int(value: Any, field_name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a strict positive integer or null")


_FORBIDDEN_DURATION_INPUT_KEYS = frozenset(
    {
        "availability",
        "available_capacity",
        "capacity",
        "capacity_calendar",
        "existing_allocations",
        "allocations",
        "queue",
        "queue_wait",
        "wait_distribution",
        "wait_p50_minutes",
        "wait_p90_minutes",
        "earliest_available_slot",
    }
)


def _reject_scheduling_inputs(value: Any, path: str = "input") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalised = str(key).strip().lower()
            if normalised in _FORBIDDEN_DURATION_INPUT_KEYS:
                raise ValueError(
                    f"UnconstrainedDurationAgent forbids scheduling input {path}.{key}"
                )
            _reject_scheduling_inputs(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_scheduling_inputs(item, f"{path}[{index}]")


class _DomainPromptRunner(_PromptRunner):
    """Safe two-phase MCP acquisition plus domain LLM ranking."""

    RESOURCE_KINDS: ClassVar[frozenset[str]]
    RESOURCE_DOMAIN: ClassVar[str]
    RESOURCE_DOMAIN_BY_KIND: ClassVar[Mapping[str, str]] = {}
    TOOL_WHITELIST: ClassVar[frozenset[str]] = frozenset(
        {
            "list_candidate_resources",
            "get_capacity_calendar",
            "get_existing_allocations",
            "get_wait_distribution",
        }
    )

    async def run(
        self,
        *,
        activity: Mapping[str, Any],
        requirement: Mapping[str, Any],
        mcp_query: MCPQuery,
        scenario_id: str,
        expected_snapshot_id: str,
        start_slot: int = 0,
        end_slot: int = 672,
        priority_class: str | None = None,
        professional_context: Mapping[str, Any] | None = None,
    ) -> PromptAgentRun[ResourceDomainContribution]:
        activity_data = _mapping(activity, "activity")
        requirement_data = _mapping(requirement, "requirement")
        activity_id = _required_id(activity_data, "activity_id", "source_activity_id")
        requirement_id = _required_id(requirement_data, "requirement_id")
        kind_value = requirement_data.get("resource_kind")
        resource_kind = (
            kind_value.value if isinstance(kind_value, Enum) else str(kind_value)
        )
        if resource_kind not in self.RESOURCE_KINDS:
            raise ValueError(
                f"{self.AGENT_ID} cannot manage resource kind {resource_kind}"
            )
        resource_domain = self.RESOURCE_DOMAIN_BY_KIND.get(
            resource_kind, self.RESOURCE_DOMAIN
        )
        if isinstance(start_slot, bool) or not isinstance(start_slot, int):
            raise ValueError("start_slot must be a strict integer")
        if isinstance(end_slot, bool) or not isinstance(end_slot, int):
            raise ValueError("end_slot must be a strict integer")
        if start_slot < 0 or end_slot <= start_slot or end_slot > 672:
            raise ValueError("domain query interval must be within [0, 672]")
        if not scenario_id.strip() or not expected_snapshot_id.strip():
            raise ValueError("scenario and expected snapshot IDs are required")

        required_capabilities = requirement_data.get("required_capabilities", ())
        if not isinstance(required_capabilities, (list, tuple, set, frozenset)):
            raise ValueError("required_capabilities must be an array")
        resource_type = requirement_data.get("resource_type")
        discovery_arguments = {
            "required_capabilities": sorted(
                {
                    str(value).strip().lower()
                    for value in required_capabilities
                    if str(value).strip()
                }
            ),
            "resource_domain": resource_domain,
            "resource_type": (
                str(resource_type).strip().lower()
                if resource_type is not None
                else None
            ),
            "scenario_id": scenario_id,
        }
        candidate_response = await self._invoke_mcp(
            mcp_query,
            "list_candidate_resources",
            discovery_arguments,
        )
        _validate_mcp_identity(
            candidate_response,
            scenario_id=scenario_id,
            expected_snapshot_id=expected_snapshot_id,
        )
        candidate_ids = _candidate_resource_ids(candidate_response)
        explicit_candidate_values = requirement_data.get("candidate_resource_ids", ())
        if explicit_candidate_values:
            if not isinstance(explicit_candidate_values, (list, tuple, set, frozenset)):
                raise ValueError("candidate_resource_ids must be an array")
            explicit_candidates = {str(value) for value in explicit_candidate_values}
            candidate_ids = tuple(
                value for value in candidate_ids if value in explicit_candidates
            )

        operational_responses: list[tuple[str, Mapping[str, Any]]] = []
        if candidate_ids:
            interval_arguments = {
                "resource_ids": list(candidate_ids),
                "start_slot": start_slot,
                "end_slot": end_slot,
                "scenario_id": scenario_id,
            }
            capacity_response, allocation_response = await asyncio.gather(
                self._invoke_mcp(
                    mcp_query,
                    "get_capacity_calendar",
                    interval_arguments,
                ),
                self._invoke_mcp(
                    mcp_query,
                    "get_existing_allocations",
                    interval_arguments,
                ),
            )
            operational_responses.extend(
                [
                    ("get_capacity_calendar", capacity_response),
                    ("get_existing_allocations", allocation_response),
                ]
            )
        wait_arguments = {
            "resource_domain": resource_domain,
            "resource_type": (
                str(resource_type).strip().lower()
                if resource_type is not None
                else None
            ),
            "priority_class": priority_class,
            "scenario_id": scenario_id,
        }
        wait_response = await self._invoke_mcp(
            mcp_query,
            "get_wait_distribution",
            wait_arguments,
        )
        operational_responses.append(("get_wait_distribution", wait_response))
        for _, response in operational_responses:
            _validate_mcp_identity(
                response,
                scenario_id=scenario_id,
                expected_snapshot_id=expected_snapshot_id,
            )

        evidence_catalog = [
            _mcp_evidence("list_candidate_resources", candidate_response)
        ] + [
            _mcp_evidence(tool_name, response)
            for tool_name, response in operational_responses
        ]
        evidence_ids = {str(item["evidence_id"]) for item in evidence_catalog}
        contribution_id = (
            "contrib-"
            + _canonical_hash(
                {
                    "agent_id": self.AGENT_ID,
                    "activity_id": activity_id,
                    "requirement_id": requirement_id,
                    "snapshot_id": expected_snapshot_id,
                }
            )[:24]
        )
        payload = {
            "activity": activity_data,
            "resource_requirement": requirement_data,
            "scenario_id": scenario_id,
            "expected_snapshot_id": expected_snapshot_id,
            "query_window": {
                "start_slot": start_slot,
                "end_slot": end_slot,
            },
            "expected_contribution_id": contribution_id,
            "candidate_resource_ids": list(candidate_ids),
            "mcp_evidence": evidence_catalog,
            "professional_context": _mapping(
                professional_context or {}, "professional_context"
            ),
            "immutable_duration_notice": (
                "activity execution duration is supplied context and cannot be "
                "replaced by resource occupancy or wait evidence"
            ),
        }

        evidence_id_order = [str(item["evidence_id"]) for item in evidence_catalog]

        def normalise_locked_fields(raw: Mapping[str, Any]) -> Mapping[str, Any]:
            """Bind valid model-ranked candidates to acquired MCP provenance."""

            candidate = dict(raw)
            options = candidate.get("options")
            if not isinstance(options, (list, tuple)):
                return candidate
            normalised_options = []
            for rank, item in enumerate(options, start=1):
                if not isinstance(item, Mapping):
                    normalised_options.append(item)
                    continue
                option = dict(item)
                option["requirement_id"] = requirement_id
                option["rank"] = rank
                supplied_evidence = option.get("evidence_ids")
                valid_evidence = (
                    [
                        str(evidence_id)
                        for evidence_id in supplied_evidence
                        if str(evidence_id) in evidence_ids
                    ]
                    if isinstance(supplied_evidence, (list, tuple))
                    else []
                )
                option["evidence_ids"] = (
                    list(dict.fromkeys(valid_evidence))
                    if valid_evidence
                    else evidence_id_order
                )
                normalised_options.append(option)
            candidate["options"] = normalised_options
            return candidate

        def validate(output: ResourceDomainContribution) -> None:
            if output.contribution_id != contribution_id:
                raise ValueError("domain contribution ID is not the expected ID")
            if output.activity_id != activity_id:
                raise ValueError("domain contribution references another activity")
            if output.requirement_id != requirement_id:
                raise ValueError("domain contribution references another requirement")
            if output.agent_id != self.AGENT_ID:
                raise ValueError("domain contribution has an unexpected agent_id")
            if output.resource_kind != resource_kind:
                raise ValueError("domain contribution changed resource_kind")
            option_resources = {option.resource_id for option in output.options}
            if not option_resources.issubset(set(candidate_ids)):
                raise ValueError("domain contribution invented a resource")
            for option in output.options:
                if option.requirement_id != requirement_id:
                    raise ValueError("domain option changed requirement_id")
                if not set(option.evidence_ids).issubset(evidence_ids):
                    raise ValueError("domain option invented an evidence ID")
                if (
                    option.candidate_start_slot is not None
                    and not start_slot <= option.candidate_start_slot < end_slot
                ):
                    raise ValueError(
                        "candidate start lies outside the queried interval"
                    )
                if (
                    option.candidate_end_slot is not None
                    and not start_slot < option.candidate_end_slot <= end_slot
                ):
                    raise ValueError("candidate end lies outside the queried interval")

        return await self._execute(
            agent_id=self.AGENT_ID,
            stage=f"resource_domain_{resource_domain}",
            payload=payload,
            output_model=ResourceDomainContribution,
            validate_output=validate,
            normalise_locked_fields=normalise_locked_fields,
        )

    async def _invoke_mcp(
        self,
        callback: MCPQuery,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if tool_name not in self.TOOL_WHITELIST:
            raise ValueError(f"{self.AGENT_ID} cannot call MCP tool {tool_name}")
        if inspect.iscoroutinefunction(callback):
            response = await callback(tool_name, arguments)
        else:
            response = await asyncio.to_thread(callback, tool_name, dict(arguments))
            response = await _maybe_await(response)
        if not isinstance(response, Mapping):
            raise ValueError(f"MCP tool {tool_name} must return one JSON object")
        return cast(Mapping[str, Any], response)


class BedAgent(_DomainPromptRunner):
    AGENT_ID = "bed_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="BedAgent",
        domain_description="ward placement and bed capability",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-bed-v1.1"
    RESOURCE_KINDS = frozenset({"ward_bed", "other"})
    RESOURCE_DOMAIN = "bed"
    RESOURCE_DOMAIN_BY_KIND: ClassVar[Mapping[str, str]] = {
        "ward_bed": "bed",
        # ``care_location`` currently compiles to the generic ``other`` kind;
        # it is still professionally assessed by the bed/placement domain.
        "other": "bed",
    }


class CriticalCareAgent(_DomainPromptRunner):
    AGENT_ID = "critical_care_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="CriticalCareAgent",
        domain_description="critical-care placement and acuity capability",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-critical-care-v1.1"
    RESOURCE_KINDS = frozenset({"critical_care_bed"})
    RESOURCE_DOMAIN = "critical_care"


class ProcedureRecoveryAgent(_DomainPromptRunner):
    AGENT_ID = "procedure_recovery_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="ProcedureRecoveryAgent",
        domain_description="procedure space, theatre and recovery resources",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-procedure-recovery-v1.1"
    RESOURCE_KINDS = frozenset({"theatre", "pacu_bay"})
    RESOURCE_DOMAIN = "procedure"
    RESOURCE_DOMAIN_BY_KIND: ClassVar[Mapping[str, str]] = {
        "theatre": "procedure",
        "pacu_bay": "recovery",
    }


class ImagingAgent(_DomainPromptRunner):
    AGENT_ID = "imaging_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="ImagingAgent",
        domain_description="diagnostic imaging modality and reporting pathway",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-imaging-v1.1"
    RESOURCE_KINDS = frozenset({"imaging"})
    RESOURCE_DOMAIN = "imaging"


class LaboratoryAgent(_DomainPromptRunner):
    AGENT_ID = "laboratory_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="LaboratoryAgent",
        domain_description="laboratory processing resources",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-laboratory-v1.1"
    RESOURCE_KINDS = frozenset({"laboratory"})
    RESOURCE_DOMAIN = "laboratory"


class WorkforceMonitoringAgent(_DomainPromptRunner):
    AGENT_ID = "workforce_monitoring_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="WorkforceMonitoringAgent",
        domain_description="workforce skill mix and monitoring equipment",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-workforce-monitoring-v1.1"
    RESOURCE_KINDS = frozenset({"workforce", "monitoring"})
    RESOURCE_DOMAIN = "workforce"
    RESOURCE_DOMAIN_BY_KIND: ClassVar[Mapping[str, str]] = {
        "workforce": "workforce",
        "monitoring": "monitoring",
    }


class PharmacyAgent(_DomainPromptRunner):
    AGENT_ID = "pharmacy_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="PharmacyAgent",
        domain_description="pharmacy preparation and supply resources",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-pharmacy-v1.1"
    RESOURCE_KINDS = frozenset({"pharmacy"})
    RESOURCE_DOMAIN = "pharmacy"


class TransportAgent(_DomainPromptRunner):
    AGENT_ID = "transport_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="TransportAgent",
        domain_description="patient and clinical transport resources",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-transport-v1.1"
    RESOURCE_KINDS = frozenset({"transport"})
    RESOURCE_DOMAIN = "transport"


class OutpatientAgent(_DomainPromptRunner):
    AGENT_ID = "outpatient_agent"
    SYSTEM_PROMPT = _DOMAIN_SYSTEM_PROMPT.format(
        agent_name="OutpatientAgent",
        domain_description="outpatient room and clinic resources",
    )
    REQUIRED_OUTPUT = _DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-outpatient-v1.1"
    RESOURCE_KINDS = frozenset({"outpatient"})
    RESOURCE_DOMAIN = "outpatient"


class ResourcePlanCoordinatorAgent(_PromptRunner):
    """Coordinate grounded domain option IDs without rewriting their facts."""

    AGENT_ID = "resource_plan_coordinator_agent"
    SYSTEM_PROMPT = _COORDINATOR_SYSTEM_PROMPT
    REQUIRED_OUTPUT = _COORDINATOR_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-coordinator-v1"

    async def run(
        self,
        *,
        contributions: Sequence[ResourceDomainContribution | Mapping[str, Any]],
        duration_decision_ids: Sequence[str],
        expected_snapshot_id: str,
    ) -> PromptAgentRun[CoordinatedResourcePlan]:
        typed = tuple(
            item
            if isinstance(item, ResourceDomainContribution)
            else ResourceDomainContribution.model_validate(item)
            for item in contributions
        )
        if not typed:
            raise ValueError("coordinator requires at least one contribution")
        contribution_by_id = {item.contribution_id: item for item in typed}
        if len(contribution_by_id) != len(typed):
            raise ValueError("contribution IDs must be unique")
        requirement_ids = {item.requirement_id for item in typed}
        if len(requirement_ids) != len(typed):
            raise ValueError(
                "coordinator currently requires one domain contribution per "
                "resource requirement"
            )
        payload = {
            "expected_snapshot_id": expected_snapshot_id,
            "duration_decision_ids": list(duration_decision_ids),
            "domain_contributions": [item.model_dump(mode="json") for item in typed],
        }

        def validate(output: CoordinatedResourcePlan) -> None:
            if {choice.requirement_id for choice in output.choices} != requirement_ids:
                raise ValueError(
                    "coordinator must return exactly one choice per requirement"
                )
            if len(output.choices) != len(requirement_ids):
                raise ValueError("coordinator returned duplicate choices")
            for choice in output.choices:
                contribution = contribution_by_id.get(choice.contribution_id)
                if contribution is None:
                    raise ValueError("coordinator invented a contribution ID")
                if contribution.requirement_id != choice.requirement_id:
                    raise ValueError(
                        "coordinator paired a contribution with another requirement"
                    )
                option_ids = {option.option_id for option in contribution.options}
                if (
                    choice.selected_option_id is not None
                    and choice.selected_option_id not in option_ids
                ):
                    raise ValueError("coordinator invented a selected option")
                if not set(choice.alternate_option_ids).issubset(option_ids):
                    raise ValueError("coordinator invented an alternate option")
                if (
                    choice.selected_option_id is not None
                    and choice.selected_option_id in choice.alternate_option_ids
                ):
                    raise ValueError("selected option cannot also be an alternate")
                if choice.selected_option_id is None and choice.alternate_option_ids:
                    raise ValueError(
                        "a rejected requirement cannot retain alternate options"
                    )
                if not option_ids and choice.selected_option_id is not None:
                    raise ValueError(
                        "coordinator selected an option from a failed contribution"
                    )

        return await self._execute(
            agent_id=self.AGENT_ID,
            stage="resource_plan_coordination",
            payload=payload,
            output_model=CoordinatedResourcePlan,
            validate_output=validate,
        )


class SiteManagerAgent(_PromptRunner):
    """Select a pre-authorised action for a solver conflict."""

    AGENT_ID = "site_manager_agent"
    SYSTEM_PROMPT = _SITE_MANAGER_SYSTEM_PROMPT
    REQUIRED_OUTPUT = _SITE_MANAGER_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-site-manager-v1"

    async def run(
        self,
        *,
        solver_conflict: Mapping[str, Any],
        authorized_actions: Sequence[Mapping[str, Any]],
        evidence_ids: Sequence[str] = (),
        replan_round: int,
    ) -> PromptAgentRun[SiteManagerDecision]:
        if (
            isinstance(replan_round, bool)
            or not isinstance(replan_round, int)
            or replan_round < 1
            or replan_round > 3
        ):
            raise ValueError("replan_round must be a strict integer in [1, 3]")
        actions = _sequence_of_mappings(authorized_actions, "authorized_actions")
        action_ids = {
            _required_id(action, "action_id", "authorized_action_id")
            for action in actions
        }
        if len(action_ids) != len(actions):
            raise ValueError("authorized action IDs must be unique")
        known_evidence = {str(value) for value in evidence_ids}
        payload = {
            "solver_conflict": _mapping(solver_conflict, "solver_conflict"),
            "authorized_actions": actions,
            "known_evidence_ids": sorted(known_evidence),
            "replan_round": replan_round,
            "maximum_replan_rounds": 3,
        }

        def validate(output: SiteManagerDecision) -> None:
            if (
                output.decision == SiteManagerDecisionKind.APPLY_AUTHORIZED_ACTION
                and output.authorized_action_id not in action_ids
            ):
                raise ValueError("SiteManagerAgent invented an action")
            if not set(output.evidence_ids).issubset(known_evidence):
                raise ValueError("SiteManagerAgent invented an evidence ID")

        return await self._execute(
            agent_id=self.AGENT_ID,
            stage="site_manager_capacity_resolution",
            payload=payload,
            output_model=SiteManagerDecision,
            validate_output=validate,
        )


class ResourcePlanExplanationAgent(_PromptRunner):
    """Explain, but cannot structurally mutate, locked solver entries."""

    AGENT_ID = "resource_plan_explanation_agent"
    SYSTEM_PROMPT = _EXPLANATION_SYSTEM_PROMPT
    REQUIRED_OUTPUT = _EXPLANATION_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-explanation-v2.2"

    async def run(
        self,
        *,
        locked_schedule_entries: Sequence[Mapping[str, Any]],
        duration_decisions: Sequence[Mapping[str, Any] | BaseModel],
        domain_contributions: Sequence[ResourceDomainContribution | Mapping[str, Any]],
        known_evidence_ids: Sequence[str],
    ) -> PromptAgentRun[ResourcePlanExplanation]:
        entries = _sequence_of_mappings(
            locked_schedule_entries, "locked_schedule_entries"
        )
        if not entries:
            raise ValueError("explanation agent requires schedule entries")
        entry_by_activity: dict[str, dict[str, Any]] = {}
        duration_id_by_activity: dict[str, str] = {}
        for entry in entries:
            activity_id = _required_id(entry, "activity_id")
            if activity_id in entry_by_activity:
                raise ValueError("locked schedule activity IDs must be unique")
            duration_decision_id = _required_id(entry, "duration_decision_id")
            entry_by_activity[activity_id] = entry
            duration_id_by_activity[activity_id] = duration_decision_id
        decisions = _sequence_of_mappings(duration_decisions, "duration_decisions")
        contributions = [
            item.model_dump(mode="json")
            if isinstance(item, ResourceDomainContribution)
            else _mapping(item, "domain_contribution")
            for item in domain_contributions
        ]
        evidence_ids = {str(value) for value in known_evidence_ids}
        solver_fact_tokens = {
            activity_id: _solver_fact_token(entry)
            for activity_id, entry in entry_by_activity.items()
        }
        locked_resource_ids = {
            str(allocation.get("resource_id"))
            for entry in entries
            for allocation in _sequence_of_mappings(
                entry.get("allocations", ()),
                f"{entry['activity_id']}.allocations",
            )
        }
        payload = {
            "locked_schedule_entries": entries,
            "duration_decisions": decisions,
            "domain_contributions": contributions,
            "known_evidence_ids": sorted(evidence_ids),
            "required_solver_fact_tokens": solver_fact_tokens,
            "immutability_rule": (
                "output schema intentionally contains no time, disposition, "
                "assignment or duration value fields; exact opaque fact tokens "
                "bind each rationale to its immutable solver entry"
            ),
        }

        def normalise_locked_fields(raw: Mapping[str, Any]) -> Mapping[str, Any]:
            """Bind technical references to the immutable solver authority."""

            candidate = dict(raw)
            rationales = candidate.get("activity_rationales")
            if isinstance(rationales, (list, tuple)):
                candidate["activity_rationales"] = [
                    _normalise_explanation_rationale(
                        item,
                        duration_id_by_activity=duration_id_by_activity,
                        evidence_ids=evidence_ids,
                        solver_fact_tokens=solver_fact_tokens,
                    )
                    if isinstance(item, Mapping)
                    else item
                    for item in rationales
                ]
            if isinstance(candidate.get("summary"), str):
                candidate["summary"] = _neutralise_mutable_solver_language(
                    str(candidate["summary"])
                )
            return candidate

        def validate(output: ResourcePlanExplanation) -> None:
            rationales = output.activity_rationales
            if len(rationales) != len(entry_by_activity):
                raise ValueError(
                    "explanation must contain exactly one row per schedule entry"
                )
            if {rationale.activity_id for rationale in rationales} != set(
                entry_by_activity
            ):
                raise ValueError("explanation omitted or invented a schedule activity")
            for rationale in rationales:
                if (
                    rationale.duration_decision_id
                    != duration_id_by_activity[rationale.activity_id]
                ):
                    raise ValueError(
                        "explanation changed a duration decision reference"
                    )
                if not set(rationale.evidence_ids).issubset(evidence_ids):
                    raise ValueError("explanation invented an evidence ID")
                _validate_solver_grounded_rationale(
                    rationale.scheduling_rationale,
                    expected_token=solver_fact_tokens[rationale.activity_id],
                    locked_resource_ids=locked_resource_ids,
                )
            _reject_mutable_schedule_claims(
                output.summary,
                locked_resource_ids=locked_resource_ids,
            )

        return await self._execute(
            agent_id=self.AGENT_ID,
            stage="resource_plan_explanation",
            payload=payload,
            output_model=ResourcePlanExplanation,
            validate_output=validate,
            normalise_locked_fields=normalise_locked_fields,
        )


_SOLVER_FACT_TOKEN_PREFIX = "SOLVER_FACTS_SHA256:"
_EXPLICIT_SCHEDULE_TIME_RE = re.compile(
    r"(?ix)"
    r"(?:\b\d{4}-\d{2}-\d{2}(?:[tT ]\d{2}:\d{2})?)|"
    r"(?:\b(?:[01]\d|2[0-3]):[0-5]\d\b)|"
    r"(?:\b(?:planned[_ -]?(?:start|end)|start[_ -]?slot|"
    r"end[_ -]?slot)\b)|"
    r"(?:\bslot\s*(?:\#|number|no\.?)?\s*\d+\b)"
)
_EXPLICIT_DISPOSITION_RE = re.compile(
    r"(?ix)(?<![a-z0-9_])(?:"
    r"confirmed|provisional|estimated|deferred|"
    r"inactive[_ -]?conditional|informational|unmapped|"
    r"configuration[_ -]?blocked|unresolved|cancelled|canceled"
    r")(?![a-z0-9_])"
)
_RESOURCE_IDENTIFIER_CLAIM_RE = re.compile(
    r"(?ix)(?<![a-z0-9_.:-])(?:"
    r"resource|bed|ward|scanner|theatre|theater|lab|laboratory|"
    r"pharmacy|transport|workforce|monitor|clinic|critical[_ -]?care"
    r")[#:/-][a-z0-9_.:-]+(?![a-z0-9_.:-])"
)
_ASSIGNMENT_CLAIM_RE = re.compile(
    r"(?ix)\b(?:assigned|allocated|booked|scheduled)"
    r"\s+(?:to|on|at)\b"
)


def _neutralise_disposition_labels(text: str) -> str:
    """Replace mutable solver-state labels with non-claiming narrative text."""

    return _EXPLICIT_DISPOSITION_RE.sub("solver-determined state", text)


def _neutralise_mutable_solver_language(text: str) -> str:
    """Remove harmless mutable-state labels while retaining unsafe fact checks."""

    return _ASSIGNMENT_CLAIM_RE.sub(
        "handled through",
        _neutralise_disposition_labels(text),
    )


def _normalise_explanation_rationale(
    item: Mapping[str, Any],
    *,
    duration_id_by_activity: Mapping[str, str],
    evidence_ids: set[str],
    solver_fact_tokens: Mapping[str, str],
) -> dict[str, Any]:
    """Copy opaque solver bindings; leave clinical prose subject to validation."""

    rationale = dict(item)
    activity_id = str(rationale.get("activity_id") or "").strip()
    text = str(rationale.get("scheduling_rationale") or "").strip()
    if text.startswith(_SOLVER_FACT_TOKEN_PREFIX):
        _supplied_token, separator, supplied_prose = text.partition(" ")
        text = supplied_prose.strip() if separator else ""
    text = _neutralise_mutable_solver_language(text)
    if activity_id in solver_fact_tokens:
        rationale["duration_decision_id"] = duration_id_by_activity[activity_id]
        rationale["scheduling_rationale"] = (
            solver_fact_tokens[activity_id] + " " + text
        ).strip()
    else:
        rationale["scheduling_rationale"] = text
    supplied_evidence = rationale.get("evidence_ids", ())
    rationale["evidence_ids"] = (
        [
            str(evidence_id)
            for evidence_id in supplied_evidence
            if str(evidence_id) in evidence_ids
        ]
        if isinstance(supplied_evidence, (list, tuple))
        else []
    )
    return rationale


def _solver_fact_token(entry: Mapping[str, Any]) -> str:
    """Create an opaque, deterministic commitment to immutable solver facts."""

    allocations = _sequence_of_mappings(
        entry.get("allocations", ()), "solver_entry.allocations"
    )
    facts = {
        "activity_id": entry.get("activity_id"),
        "duration_decision_id": entry.get("duration_decision_id"),
        "disposition": entry.get("disposition"),
        "start_slot": entry.get("start_slot"),
        "end_slot": entry.get("end_slot"),
        "planned_start": entry.get("planned_start"),
        "planned_end": entry.get("planned_end"),
        "allocations": sorted(
            allocations,
            key=lambda item: (
                str(item.get("requirement_id") or ""),
                str(item.get("resource_id") or ""),
                int(item.get("start_slot") or 0),
            ),
        ),
        "clinical_readiness_wait_minutes": entry.get("clinical_readiness_wait_minutes"),
        "resource_queue_wait_minutes": entry.get("resource_queue_wait_minutes"),
        "service_duration_minutes": entry.get("service_duration_minutes"),
        "result_turnaround_minutes": entry.get("result_turnaround_minutes"),
        "wait_p50_minutes": entry.get("wait_p50_minutes"),
        "wait_p90_minutes": entry.get("wait_p90_minutes"),
        "deadline_breach_minutes": entry.get("deadline_breach_minutes"),
        "reason": entry.get("reason"),
    }
    return _SOLVER_FACT_TOKEN_PREFIX + _canonical_hash(facts)


def _validate_solver_grounded_rationale(
    rationale: str,
    *,
    expected_token: str,
    locked_resource_ids: set[str],
) -> None:
    prefix = expected_token + " "
    if not rationale.startswith(prefix):
        raise ValueError("scheduling rationale is not bound to the exact solver facts")
    prose = rationale[len(prefix) :].strip()
    if not prose:
        raise ValueError(
            "scheduling rationale requires prose after its solver fact token"
        )
    if _SOLVER_FACT_TOKEN_PREFIX in prose:
        raise ValueError(
            "scheduling rationale contains an unexpected solver fact token"
        )
    _reject_mutable_schedule_claims(
        prose,
        locked_resource_ids=locked_resource_ids,
    )


def _reject_mutable_schedule_claims(
    text: str,
    *,
    locked_resource_ids: set[str],
) -> None:
    """Reject narrative attempts to restate mutable canonical solver facts."""

    if _EXPLICIT_SCHEDULE_TIME_RE.search(text):
        raise ValueError(
            "explanation prose must not state a calendar time or solver slot"
        )
    if _EXPLICIT_DISPOSITION_RE.search(text):
        raise ValueError("explanation prose must not state a disposition value")
    if _RESOURCE_IDENTIFIER_CLAIM_RE.search(text):
        raise ValueError("explanation prose must not state a resource identifier")
    if _ASSIGNMENT_CLAIM_RE.search(text):
        raise ValueError("explanation prose must not state a resource assignment")
    lowered = text.casefold()
    for resource_id in locked_resource_ids:
        if not resource_id:
            continue
        pattern = re.compile(
            r"(?<![a-z0-9_.:-])"
            + re.escape(resource_id.casefold())
            + r"(?![a-z0-9_.:-])"
        )
        if pattern.search(lowered):
            raise ValueError("explanation prose must not restate a locked resource ID")


def _candidate_resource_ids(response: Mapping[str, Any]) -> tuple[str, ...]:
    candidates = response.get("candidates")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("candidate MCP response must contain candidates array")
    result: list[str] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            raise ValueError(f"candidates[{index}] must be an object")
        resource = candidate.get("resource")
        source = resource if isinstance(resource, Mapping) else candidate
        result.append(_required_id(source, "resource_id"))
    if len(set(result)) != len(result):
        raise ValueError("candidate MCP response contains duplicate resources")
    return tuple(result)


def _mcp_evidence(tool_name: str, response: Mapping[str, Any]) -> dict[str, Any]:
    response_hash = _canonical_hash(response)
    return {
        "evidence_id": f"mcp:{tool_name}:{response_hash[:20]}",
        "tool_name": tool_name,
        "response_hash": response_hash,
        "response": _jsonable(response),
    }


def _validate_mcp_identity(
    response: Mapping[str, Any],
    *,
    scenario_id: str,
    expected_snapshot_id: str,
) -> None:
    metadata = response.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("MCP response lacks snapshot metadata")
    actual_scenario = metadata.get("scenario_id")
    actual_snapshot = metadata.get("snapshot_id")
    if actual_scenario != scenario_id:
        raise ValueError("MCP response crossed scenario identity")
    if actual_snapshot != expected_snapshot_id:
        raise ValueError("MCP response crossed snapshot identity")


def prompt_profile_configuration_hash(
    agents: Sequence[_PromptRunner],
) -> str:
    """Hash the complete prompt/model/profile configuration for a run."""

    return _canonical_hash(
        [
            {
                "agent_id": agent.AGENT_ID,
                "prompt_version": agent.PROMPT_VERSION,
                "configuration_hash": agent.configuration_hash,
            }
            for agent in sorted(agents, key=lambda item: item.AGENT_ID)
        ]
    )


DOMAIN_AGENT_BY_RESOURCE_KIND: dict[str, type[_DomainPromptRunner]] = {
    "ward_bed": BedAgent,
    "critical_care_bed": CriticalCareAgent,
    "theatre": ProcedureRecoveryAgent,
    "pacu_bay": ProcedureRecoveryAgent,
    "imaging": ImagingAgent,
    "laboratory": LaboratoryAgent,
    "workforce": WorkforceMonitoringAgent,
    "monitoring": WorkforceMonitoringAgent,
    "pharmacy": PharmacyAgent,
    "transport": TransportAgent,
    "outpatient": OutpatientAgent,
    "other": BedAgent,
}

PROMPT_AGENT_CLASSES: tuple[type[_PromptRunner], ...] = (
    UnconstrainedDurationAgent,
    BedAgent,
    CriticalCareAgent,
    ProcedureRecoveryAgent,
    ImagingAgent,
    LaboratoryAgent,
    WorkforceMonitoringAgent,
    PharmacyAgent,
    TransportAgent,
    OutpatientAgent,
    ResourcePlanCoordinatorAgent,
    SiteManagerAgent,
    ResourcePlanExplanationAgent,
)


def assert_prompt_driven_agent_contracts() -> None:
    """Fail CI if an executable ``Agent`` lacks prompt/LLM metadata."""

    for agent_type in PROMPT_AGENT_CLASSES:
        if not agent_type.__name__.endswith("Agent"):
            raise RuntimeError(
                f"prompt agent class has invalid name: {agent_type.__name__}"
            )
        for field_name in (
            "AGENT_ID",
            "SYSTEM_PROMPT",
            "REQUIRED_OUTPUT",
            "PROMPT_VERSION",
        ):
            if not getattr(agent_type, field_name, None):
                raise RuntimeError(f"{agent_type.__name__} lacks {field_name}")
        if not issubclass(agent_type, _PromptRunner):
            raise RuntimeError(f"{agent_type.__name__} has no structured LLM runner")


__all__ = [
    "DOMAIN_AGENT_BY_RESOURCE_KIND",
    "PROMPT_AGENT_CLASSES",
    "AsyncCompatibleLLMClient",
    "BedAgent",
    "CriticalCareAgent",
    "GroundingHook",
    "ImagingAgent",
    "LaboratoryAgent",
    "MCPQuery",
    "OutpatientAgent",
    "PharmacyAgent",
    "ProcedureRecoveryAgent",
    "ResourcePlanCoordinatorAgent",
    "ResourcePlanExplanationAgent",
    "SiteManagerAgent",
    "TransportAgent",
    "UnconstrainedDurationAgent",
    "WorkforceMonitoringAgent",
    "assert_prompt_driven_agent_contracts",
    "prompt_profile_configuration_hash",
]
