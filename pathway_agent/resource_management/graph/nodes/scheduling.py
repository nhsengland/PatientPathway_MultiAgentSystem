"""Deterministic scheduling and bounded capacity-replanning nodes."""

from __future__ import annotations

from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    AgentExecutionFailure,
    SiteManagerDecisionKind,
)
from pathway_agent.resource_management.domain.models import (
    ResourcePlanningMode,
)
from pathway_agent.resource_management.graph.nodes.agent_planning import (
    _agent_failure,
    _failure,
)
from pathway_agent.resource_management.graph.state import ResourceGraphState
from pathway_agent.resource_management.orchestration.proposal_support import (
    retag_proposals,
)
from pathway_agent.resource_management.orchestration.result_support import (
    result_status,
)


def solve_schedule(state: ResourceGraphState, dependencies: Any) -> dict[str, Any]:
    if state.get("failures"):
        return {}
    try:
        engine = dependencies.create_engine(state)
        previous = state.get("previous_result")
        pending_snapshot = state.get("candidate_snapshot")
        if pending_snapshot is None:
            attempt = engine.scheduler.schedule(
                state["pathway"],
                state["snapshot"],
                state.get("proposals", ()),
                previous_entries=(previous.entries if previous else ()),
            )
            return {
                "attempt": attempt,
                "initial_conflict": attempt.conflict_certificate,
                "final_snapshot": state["snapshot"],
                "accepted_actions": (),
                "action_use_counts": {},
                "capacity_round": 0,
                "replan_applied": False,
            }

        candidate_attempt = engine.scheduler.schedule(
            state["pathway"],
            pending_snapshot,
            state["candidate_proposals"],
            previous_entries=state["attempt"].entries,
        )
        if not (candidate_attempt.objective_vector < state["attempt"].objective_vector):
            return {
                "capacity_exhausted": True,
                "replan_applied": False,
                "candidate_snapshot": None,
            }
        definition = state["candidate_definition"]
        counts = dict(state.get("action_use_counts", {}))
        counts[definition.action_id] = counts.get(definition.action_id, 0) + 1
        accepted = (*state.get("accepted_actions", ()), state["candidate_action"])
        return {
            "attempt": candidate_attempt,
            "final_snapshot": pending_snapshot,
            "accepted_actions": accepted,
            "action_use_counts": counts,
            "solver_candidate_proposals": tuple(state["candidate_proposals"]),
            "capacity_round": state.get("capacity_round", 0) + 1,
            "replan_applied": False,
            "candidate_action": None,
            "candidate_snapshot": None,
            "candidate_definition": None,
            "candidate_proposals": None,
        }
    except Exception as exc:  # noqa: BLE001
        return _failure("schedule_solver", exc)


def evaluate_conflict(state: ResourceGraphState) -> dict[str, Any]:
    return {}


async def site_manager(state: ResourceGraphState, dependencies: Any) -> dict[str, Any]:
    try:
        engine = dependencies.create_engine(state)
        if engine.mode == ResourcePlanningMode.DETERMINISTIC_BASELINE:
            return {"selected_definition_id": None}
        decision, trace = await engine.prompt_site_manager_decision(
            state["attempt"].conflict_certificate,
            state["final_snapshot"],
            round_index=state.get("capacity_round", 0) + 1,
        )
        if decision.decision == SiteManagerDecisionKind.NO_SAFE_ACTION:
            return {
                "capacity_exhausted": True,
                "resource_traces": [trace],
            }
        return {
            "selected_definition_id": decision.authorized_action_id,
            "resource_traces": [trace],
        }
    except AgentExecutionFailure as exc:
        return _agent_failure(exc)
    except Exception as exc:  # noqa: BLE001
        return _failure("site_manager", exc)


def policy_guard(state: ResourceGraphState, dependencies: Any) -> dict[str, Any]:
    if state.get("capacity_exhausted") or state.get("failures"):
        return {"replan_applied": False}
    try:
        engine = dependencies.create_engine(state)
        round_index = state.get("capacity_round", 0) + 1
        candidate = engine.capacity_executor.propose_and_apply(
            state["attempt"].conflict_certificate,
            state["final_snapshot"],
            round_index=round_index,
            clinical_plan_hash=state["pathway"].clinical_plan_hash,
            action_use_counts=state.get("action_use_counts", {}),
            selected_definition_id=state.get("selected_definition_id"),
        )
        if candidate is None:
            return {"capacity_exhausted": True, "replan_applied": False}
        action, snapshot, definition = candidate
        proposed_count = (
            state.get("action_use_counts", {}).get(definition.action_id, 0) + 1
        )
        validation = engine.policy_guard.validate_action(
            action,
            definition=definition,
            before=state["final_snapshot"],
            after=snapshot,
            used_count=proposed_count,
        )
        if not validation.valid:
            return {"capacity_exhausted": True, "replan_applied": False}
        if engine.mode == ResourcePlanningMode.DETERMINISTIC_BASELINE:
            proposals = engine.baseline_coordinator.coordinate(
                state["pathway"], snapshot
            ).proposals
        else:
            proposals = retag_proposals(state["proposals"], snapshot.snapshot_id)
        return {
            "candidate_action": action,
            "candidate_snapshot": snapshot,
            "candidate_definition": definition,
            "candidate_proposals": proposals,
        }
    except Exception as exc:  # noqa: BLE001
        return _failure("policy_guard", exc)


def apply_authorised_action(state: ResourceGraphState) -> dict[str, Any]:
    return {"replan_applied": state.get("candidate_snapshot") is not None}


def validate_schedule(state: ResourceGraphState, dependencies: Any) -> dict[str, Any]:
    if state.get("failures"):
        return {}
    try:
        engine = dependencies.create_engine(state)
        validation = engine.schedule_validator.validate(
            state["pathway"], state["final_snapshot"], state["attempt"]
        )
        status = result_status(
            state["pathway"],
            state["attempt"],
            accepted_action_count=len(state.get("accepted_actions", ())),
            validation_ok=validation.valid,
        )
        return {
            "validation": validation,
            "status": status,
            "entries": state["attempt"].entries,
        }
    except Exception as exc:  # noqa: BLE001
        return _failure("schedule_validation", exc)
