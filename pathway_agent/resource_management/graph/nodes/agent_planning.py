"""Duration and resource specialist fan-out nodes."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from pathway_agent.resource_management.agents._shared.contracts import (
    AgentExecutionFailure,
)
from pathway_agent.resource_management.domain.compiler import (
    OperationalPathwayCompiler,
    clinical_only_duration_decisions,
)
from pathway_agent.resource_management.domain.models import (
    AgentTrace,
    ResourcePlanningMode,
    ResourcePlanningStatus,
)
from pathway_agent.resource_management.graph.nodes.preflight import _mcp_calls
from pathway_agent.resource_management.graph.state import ResourceGraphState
from pathway_agent.resource_management.orchestration.mcp_support import (
    locked_result_turnaround_estimates,
    result_turnaround_estimates,
)


def prepare_duration_fanout(
    state: ResourceGraphState, dependencies: Any
) -> dict[str, Any]:
    try:
        engine = dependencies.create_engine(state)
        engine._validate_mode()
        previous = state.get("previous_result")
        if previous is not None:
            return {
                "duration_decisions_by_activity": {
                    item.activity_id: item for item in previous.duration_decisions
                },
                "result_turnaround_estimates": (
                    locked_result_turnaround_estimates(previous.entries)
                ),
                "duration_activity_ids": [],
                "configuration_hash": engine._configuration_hash(
                    state["canonical_handoff"]
                ),
            }
        if engine.mode == ResourcePlanningMode.DETERMINISTIC_BASELINE:
            decisions = clinical_only_duration_decisions(state["canonical_handoff"])
            return {
                "duration_decisions_by_activity": {
                    item.activity_id: item for item in decisions
                },
                "result_turnaround_estimates": {},
                "duration_activity_ids": [],
                "configuration_hash": engine._configuration_hash(
                    state["canonical_handoff"]
                ),
            }
        planning_mcp = dependencies.create_planning_mcp(
            state, snapshot=state["snapshot"]
        )
        activity_ids, contexts, evidence = engine._duration_mcp_inputs(
            state["canonical_handoff"],
            planning_mcp=planning_mcp,
            snapshot=state["snapshot"],
        )
        turnaround = result_turnaround_estimates(activity_ids, evidence)
        if (
            not engine.enable_duration_agents
            or engine.duration_evidence_mode == "clinical_only"
        ):
            decisions = clinical_only_duration_decisions(state["canonical_handoff"])
            fanout_ids: list[str] = []
        else:
            decisions = ()
            fanout_ids = list(activity_ids)
        return {
            "duration_activity_ids": fanout_ids,
            "duration_contexts": contexts,
            "duration_evidence_rows": evidence,
            "duration_decisions_by_activity": {
                item.activity_id: item for item in decisions
            },
            "result_turnaround_estimates": turnaround,
            "configuration_hash": engine._configuration_hash(
                state["canonical_handoff"]
            ),
            "mcp_calls": _mcp_calls(planning_mcp),
        }
    except AgentExecutionFailure as exc:
        return _agent_failure(exc)
    except Exception as exc:  # noqa: BLE001 - graph fail-closed boundary
        return _failure("duration_preparation", exc)


async def run_duration_agent(
    state: ResourceGraphState, dependencies: Any
) -> dict[str, Any]:
    activity_id = str(state["duration_activity_id"])
    try:
        engine = dependencies.create_engine(state)
        decisions, traces = await engine.prompt_duration_decisions(
            state["canonical_handoff"],
            activity_ids=(activity_id,),
            contexts={activity_id: state["duration_contexts"][activity_id]},
            evidence_rows={activity_id: state["duration_evidence_rows"][activity_id]},
        )
        return {
            "duration_decisions_by_activity": {activity_id: decisions[0]},
            "duration_traces": list(traces),
        }
    except AgentExecutionFailure as exc:
        return _agent_failure(exc)
    except Exception as exc:  # noqa: BLE001
        return _failure("duration_agent", exc)


def compile_operational_pathway(state: ResourceGraphState) -> dict[str, Any]:
    if state.get("failures"):
        return {}
    try:
        decisions_by_id = state.get("duration_decisions_by_activity", {})
        activity_order = [
            str(item["activity_id"])
            for item in state["canonical_handoff"]["activities"]
        ]
        decisions = tuple(decisions_by_id[item] for item in activity_order)
        pathway = OperationalPathwayCompiler(state.get("mapping_rules", ())).compile(
            state["canonical_handoff"],
            duration_decisions=decisions,
            result_turnaround_by_activity=state.get("result_turnaround_estimates", {}),
        )
        if pathway.planning_anchor != state["planning_anchor"]:
            raise ValueError("planning_anchor does not match the frozen handoff")
        previous = state.get("previous_result")
        if previous is not None:
            from pathway_agent.resource_management.orchestration.engine import (
                ResourceGraphEngine,
            )

            ResourceGraphEngine._validate_locked_replan(pathway, previous)
        snapshot = state["snapshot"]
        if not (
            snapshot.horizon_start_utc
            <= pathway.planning_anchor
            < snapshot.horizon_end_utc
        ):
            raise ValueError("planning anchor is outside the resource snapshot")
        if snapshot.quality_status.lower() in {"invalid", "failed", "incomplete"}:
            raise ValueError(f"resource snapshot quality is {snapshot.quality_status}")
        work = [
            {
                "activity_id": activity.activity_id,
                "requirement_id": requirement.requirement_id,
            }
            for activity in pathway.activities
            if activity.mapping_status == "mapped"
            and not activity.configuration_blocked_reason
            and activity.duration_minutes is not None
            for requirement in activity.requirements
        ]
        return {"pathway": pathway, "resource_work": work}
    except Exception as exc:  # noqa: BLE001
        return _failure("operational_pathway", exc)


async def run_resource_agent(
    state: ResourceGraphState, dependencies: Any
) -> dict[str, Any]:
    item = state["resource_item"]
    try:
        pathway = state["pathway"]
        activity = next(
            value
            for value in pathway.activities
            if value.activity_id == item["activity_id"]
        )
        requirement = next(
            value
            for value in activity.requirements
            if value.requirement_id == item["requirement_id"]
        )
        engine = dependencies.create_engine(state)
        planning_mcp = dependencies.create_planning_mcp(
            state, snapshot=state["snapshot"]
        )
        contribution, trace = await engine.prompt_resource_contribution(
            activity=activity,
            requirement=requirement,
            snapshot=state["snapshot"],
            planning_mcp=planning_mcp,
        )
        return {
            "contract_contributions": {requirement.requirement_id: contribution},
            "resource_traces": [trace],
            "mcp_calls": _mcp_calls(planning_mcp),
        }
    except AgentExecutionFailure as exc:
        return _agent_failure(exc)
    except Exception as exc:  # noqa: BLE001
        return _failure("resource_agent", exc)


async def coordinate_resource_proposals(
    state: ResourceGraphState, dependencies: Any
) -> dict[str, Any]:
    if state.get("failures"):
        return {}
    try:
        engine = dependencies.create_engine(state)
        decisions = tuple(
            sorted(
                state.get("duration_decisions_by_activity", {}).values(),
                key=lambda item: item.activity_id,
            )
        )
        if (
            engine.mode == ResourcePlanningMode.DETERMINISTIC_BASELINE
            or not engine.enable_domain_agents
        ):
            proposals = engine.baseline_coordinator.coordinate(
                state["pathway"], state["snapshot"]
            ).proposals
            return {
                "proposals": proposals,
                "solver_candidate_proposals": tuple(proposals),
                "domain_contributions": (),
            }
        contract = tuple(state.get("contract_contributions", {}).values())
        if not contract and state.get("resource_work"):
            raise ValueError("resource specialist fan-out produced no contributions")
        if not contract:
            return {
                "proposals": (),
                "solver_candidate_proposals": (),
                "domain_contributions": (),
            }
        proposals, public, trace = await engine.coordinate_resource_contributions(
            contributions=contract,
            duration_decisions=decisions,
            snapshot=state["snapshot"],
        )
        return {
            "proposals": proposals,
            "solver_candidate_proposals": proposals,
            "domain_contributions": public,
            "resource_traces": [trace],
        }
    except AgentExecutionFailure as exc:
        return _agent_failure(exc)
    except Exception as exc:  # noqa: BLE001
        return _failure("resource_coordination", exc)


def _agent_failure(exc: AgentExecutionFailure) -> dict[str, Any]:
    traces: list[AgentTrace] = []
    seen: set[str] = set()
    for value in getattr(exc, "sibling_traces", (exc.trace,)):
        trace = AgentTrace.model_validate(
            value.model_dump(mode="json") if isinstance(value, BaseModel) else value
        )
        if trace.trace_id not in seen:
            traces.append(trace)
            seen.add(trace.trace_id)
    return {
        "resource_traces": traces,
        "failures": [
            {
                "status": ResourcePlanningStatus.AGENT_FAILURE.value,
                "stage": exc.stage,
                "reason": str(exc),
            }
        ],
    }


def _failure(stage: str, exc: Exception) -> dict[str, Any]:
    return {
        "failures": [
            {
                "status": ResourcePlanningStatus.AGENT_FAILURE.value,
                "stage": stage,
                "reason": f"{type(exc).__name__}: {exc}",
            }
        ]
    }
