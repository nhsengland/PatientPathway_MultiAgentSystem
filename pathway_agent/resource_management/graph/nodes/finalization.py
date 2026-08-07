"""Explanation, journey projection, typed result creation, and final commit."""

from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    AgentExecutionFailure,
)
from pathway_agent.resource_management.domain.models import (
    AgentTrace,
    MCPCallTrace,
    ResourcePlanningMode,
    ResourcePlanningResult,
    ResourcePlanningStatus,
    ScheduleBackend,
)
from pathway_agent.resource_management.graph.nodes.agent_planning import (
    _agent_failure,
    _failure,
)
from pathway_agent.resource_management.graph.nodes.preflight import _mcp_calls
from pathway_agent.resource_management.graph.state import ResourceGraphState
from pathway_agent.resource_management.infrastructure.repository import (
    IdempotencyConflictError,
    SnapshotConflictError,
)
from pathway_agent.resource_management.orchestration.mcp_support import (
    fresh_authority_snapshot_id,
)
from pathway_agent.resource_management.orchestration.result_support import (
    run_id,
)


async def explanation_agent(
    state: ResourceGraphState, dependencies: Any
) -> dict[str, Any]:
    if state.get("failures"):
        return {}
    try:
        engine = dependencies.create_engine(state)
        if (
            engine.mode != ResourcePlanningMode.PROMPT_MULTI_AGENT
            or not engine.enable_explanation_agent
        ):
            return {}
        decisions = tuple(
            state["duration_decisions_by_activity"][activity.activity_id]
            for activity in state["pathway"].activities
        )
        entries, trace = await engine.prompt_explanations(
            state["entries"],
            decisions,
            state.get("domain_contributions", ()),
        )
        return {"entries": entries, "resource_traces": [trace]}
    except AgentExecutionFailure as exc:
        return _agent_failure(exc)
    except Exception as exc:  # noqa: BLE001
        return _failure("explanation_agent", exc)


def project_patient_journey(
    state: ResourceGraphState, dependencies: Any
) -> dict[str, Any]:
    if state.get("failures"):
        return {}
    try:
        engine = dependencies.create_engine(state)
        journey = engine.journey_projector.build(
            state["pathway"],
            state["final_snapshot"],
            state["entries"],
            site_manager_actions=state.get("accepted_actions", ()),
        )
        return {"journey": journey}
    except Exception as exc:  # noqa: BLE001
        return _failure("patient_journey", exc)


def commit_result(state: ResourceGraphState, dependencies: Any) -> dict[str, Any]:
    if state.get("failures"):
        return {}
    try:
        result = _success_result(state)
        try:
            repository = dependencies.create_repository()
            planning_mcp = dependencies.create_planning_mcp(
                state, snapshot=state["initial_snapshot"]
            )
            authority_id = fresh_authority_snapshot_id(
                planning_mcp, state["initial_snapshot"]
            )
            calls = _stable_mcp_calls(
                [*state.get("mcp_calls", ()), *_mcp_calls(planning_mcp)]
            )
            result = result.model_copy(
                update={
                    "mcp_calls": calls,
                    "provenance": {
                        **result.provenance,
                        "commit_authority_snapshot_id": (
                            authority_id or state["initial_snapshot"].snapshot_id
                        ),
                    },
                }
            )
            committed = repository.commit(
                result,
                expected_snapshot_id=state["final_snapshot"].snapshot_id,
                snapshot=state["final_snapshot"],
                current_snapshot_id=authority_id,
                expected_authority_snapshot_id=state["initial_snapshot"].snapshot_id,
            )
        except (SnapshotConflictError, IdempotencyConflictError, ValueError) as exc:
            committed = result.model_copy(
                update={
                    "status": ResourcePlanningStatus.TRANSACTION_CONFLICT,
                    "warnings": (*result.warnings, str(exc)),
                }
            )
        return {"result": committed, "error": None}
    except Exception as exc:  # noqa: BLE001
        return _failure("commit_result", exc)


def resource_failure(state: ResourceGraphState) -> dict[str, Any]:
    failures = state.get("failures") or [
        {
            "status": ResourcePlanningStatus.AGENT_FAILURE.value,
            "stage": "unknown",
            "reason": "resource graph failed without a diagnostic",
        }
    ]
    primary = failures[0]
    try:
        status = ResourcePlanningStatus(primary["status"])
    except ValueError:
        status = ResourcePlanningStatus.AGENT_FAILURE
    handoff = state.get("canonical_handoff") or state.get("handoff") or {}
    clinical_hash = str(_field(handoff, "source_plan_hash") or "unavailable")
    handoff_id = str(_field(handoff, "handoff_id") or "invalid-handoff")
    snapshot = state.get("final_snapshot") or state.get("snapshot")
    snapshot_id = str(_field(snapshot, "snapshot_id") or "unavailable")
    scenario_id = str(
        _field(snapshot, "scenario_id") or state.get("scenario_id") or "unavailable"
    )
    anchor = _safe_anchor(handoff, state.get("planning_anchor"))
    key = state.get("idempotency_key")
    key = key.strip() if isinstance(key, str) and key.strip() else "missing"
    mode = ResourcePlanningMode(
        state.get("mode", ResourcePlanningMode.PROMPT_MULTI_AGENT)
    )
    configuration_hash = (
        state.get("configuration_hash")
        or sha256(
            f"{mode.value}|resource-graph-failure|{clinical_hash}".encode()
        ).hexdigest()
    )
    traces = _stable_agent_traces(state)
    warnings = tuple(
        value
        for item in failures
        for value in (
            str(item["reason"]),
            *(str(detail) for detail in item.get("details", ())),
        )
    )
    result = ResourcePlanningResult(
        run_id=run_id(
            clinical_hash,
            snapshot_id,
            key,
            int(state.get("random_seed", 42)),
            configuration_hash,
        ),
        idempotency_key=key,
        handoff_id=handoff_id,
        clinical_plan_hash=clinical_hash,
        scenario_id=scenario_id,
        snapshot_id=snapshot_id,
        planning_anchor=anchor,
        random_seed=int(state.get("random_seed", 42)),
        mode=mode,
        prompt_configuration_hash=configuration_hash,
        status=status,
        entries=(),
        duration_decisions=tuple(
            sorted(
                state.get("duration_decisions_by_activity", {}).values(),
                key=lambda item: item.activity_id,
            )
        ),
        domain_contributions=tuple(state.get("domain_contributions", ())),
        agent_traces=traces,
        mcp_calls=_stable_mcp_calls(state.get("mcp_calls", ())),
        patient_journey=(),
        solver_backend=ScheduleBackend.DETERMINISTIC_FALLBACK,
        solver_status="not_run",
        objective_vector=(0, 0, 0, 0, 0),
        semantic_validation_digest=(state.get("semantic_digest") or None),
        warnings=warnings,
        provenance={
            "failure_stage": str(primary["stage"]),
            "diagnostics": tuple(failures),
            "llm_used_for_canonical_schedule": False,
        },
    )
    return {
        "result": result,
        "error": {
            "stage": str(primary["stage"]),
            "status": status.value,
            "message": str(primary["reason"]),
        },
    }


def _success_result(state: ResourceGraphState) -> ResourcePlanningResult:
    pathway = state["pathway"]
    snapshot = state["final_snapshot"]
    attempt = state["attempt"]
    decisions = tuple(
        state["duration_decisions_by_activity"][activity.activity_id]
        for activity in pathway.activities
    )
    initial_conflict = state.get("initial_conflict")
    return ResourcePlanningResult(
        run_id=run_id(
            pathway.clinical_plan_hash,
            snapshot.snapshot_id,
            state["idempotency_key"],
            state["random_seed"],
            state["configuration_hash"],
        ),
        idempotency_key=state["idempotency_key"],
        handoff_id=pathway.handoff_id,
        clinical_plan_hash=pathway.clinical_plan_hash,
        scenario_id=snapshot.scenario_id,
        snapshot_id=snapshot.snapshot_id,
        planning_anchor=pathway.planning_anchor,
        random_seed=state["random_seed"],
        mode=ResourcePlanningMode(state["mode"]),
        prompt_configuration_hash=state["configuration_hash"],
        status=state["status"],
        entries=tuple(state["entries"]),
        duration_decisions=decisions,
        domain_contributions=tuple(state.get("domain_contributions", ())),
        solver_candidate_proposals=tuple(state.get("solver_candidate_proposals", ())),
        agent_traces=_stable_agent_traces(state),
        mcp_calls=_stable_mcp_calls(state.get("mcp_calls", ())),
        patient_journey=tuple(state["journey"]),
        site_manager_actions=tuple(state.get("accepted_actions", ())),
        conflict_certificate=attempt.conflict_certificate,
        solver_backend=attempt.backend,
        solver_status=attempt.solver_status,
        objective_vector=attempt.objective_vector,
        semantic_validation_digest=(state.get("semantic_digest") or None),
        warnings=tuple(state["validation"].violations),
        provenance={
            "resource_snapshot_content_hash": snapshot.content_hash,
            "initial_snapshot_id": state["initial_snapshot"].snapshot_id,
            "initial_conflict_certificate_id": (
                initial_conflict.certificate_id if initial_conflict else None
            ),
            "site_manager_rounds": len(state.get("accepted_actions", ())),
            "llm_used_for_canonical_schedule": False,
            "llm_used_for_agent_reasoning": (
                ResourcePlanningMode(state["mode"])
                == ResourcePlanningMode.PROMPT_MULTI_AGENT
            ),
        },
    )


def _stable_agent_traces(state: ResourceGraphState) -> tuple[AgentTrace, ...]:
    values = [
        *state.get("duration_traces", ()),
        *state.get("resource_traces", ()),
    ]
    by_id = {item.trace_id: item for item in values}
    return tuple(
        sorted(
            by_id.values(), key=lambda item: (item.stage, item.agent_id, item.trace_id)
        )
    )


def _stable_mcp_calls(values: Any) -> tuple[MCPCallTrace, ...]:
    by_identity = {
        (item.tool_name, item.request_hash, item.response_hash, item.snapshot_id): item
        for item in values
    }
    ordered = sorted(
        by_identity.values(),
        key=lambda item: (item.sequence, item.tool_name, item.request_hash),
    )
    return tuple(
        item.model_copy(update={"sequence": index})
        for index, item in enumerate(ordered, start=1)
    )


def _safe_anchor(handoff: Any, provided: Any) -> datetime:
    value = _field(handoff, "planning_anchor")
    try:
        anchor = value if isinstance(value, datetime) else datetime.fromisoformat(value)
        if anchor.tzinfo is None:
            raise ValueError
        return anchor.astimezone(UTC)
    except (TypeError, ValueError):
        if isinstance(provided, datetime) and provided.tzinfo is not None:
            return provided.astimezone(UTC)
        return datetime(1970, 1, 1, tzinfo=UTC)


def _field(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)
