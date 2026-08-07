"""Duration-agent fan-out and operational duration decision assembly."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any

from pathway_agent.resource_management.agents.registry import (
    UnconstrainedDurationAgent,
)
from pathway_agent.resource_management.domain.models import (
    AgentTrace,
    DurationDecisionBasis,
    OperationalDurationDecision,
    ResourceSnapshot,
    canonical_json,
)
from pathway_agent.resource_management.orchestration.agent_execution import (
    captured_agent_call,
    successful_agent_runs,
)
from pathway_agent.resource_management.orchestration.mcp_support import (
    indexed_mcp_activity_rows,
)
from pathway_agent.resource_management.orchestration.result_support import (
    handoff_activities,
    handoff_value,
)


class DurationPlanningMixin:
    """Duration-specific operations used by :class:`ResourceGraphEngine`."""

    @staticmethod
    def _duration_mcp_inputs(
        handoff: Any,
        *,
        planning_mcp: Any,
        snapshot: ResourceSnapshot,
    ) -> tuple[
        tuple[str, ...],
        dict[str, Mapping[str, Any]],
        dict[str, Mapping[str, Any]],
    ]:
        """Read the complete clinical/duration context once through MCP."""

        activity_ids = tuple(
            str(activity["activity_id"]) for activity in handoff_activities(handoff)
        )
        context_response = planning_mcp.invoke(
            "get_clinical_activity_context",
            {"activity_ids": list(activity_ids)},
        )
        evidence_response = planning_mcp.invoke(
            "get_activity_duration_evidence",
            {
                "activity_ids": list(activity_ids),
                "scenario_id": planning_mcp.scenario_id,
                "expected_snapshot_id": snapshot.snapshot_id,
            },
        )
        contexts = indexed_mcp_activity_rows(
            context_response,
            activity_ids=activity_ids,
            response_name="clinical activity context",
        )
        evidence_rows = indexed_mcp_activity_rows(
            evidence_response,
            activity_ids=activity_ids,
            response_name="activity duration evidence",
        )
        return activity_ids, contexts, evidence_rows

    async def prompt_duration_decisions(
        self,
        handoff: Any,
        *,
        activity_ids: Sequence[str],
        contexts: Mapping[str, Mapping[str, Any]],
        evidence_rows: Mapping[str, Mapping[str, Any]],
    ) -> tuple[
        tuple[OperationalDurationDecision, ...],
        tuple[AgentTrace, ...],
    ]:
        original_clinical = {
            activity_id: dict(context["activity_duration"])
            for activity_id, context in contexts.items()
        }
        if self.duration_evidence_mode == "resource_only":
            contexts = {
                activity_id: {
                    **context,
                    "activity_duration": {
                        **dict(context["activity_duration"]),
                        "status": (
                            "not_applicable"
                            if context["activity_duration"]["status"]
                            == "not_applicable"
                            else "unknown"
                        ),
                        "minutes_per_occurrence": None,
                        "estimation_rationale": (
                            "Clinical duration rationale withheld for the "
                            "resource-only research ablation."
                        ),
                    },
                }
                for activity_id, context in contexts.items()
            }

        async def execute() -> list[tuple[Any, Any, Mapping[str, Any]]]:
            semaphore = asyncio.Semaphore(self.max_agent_concurrency)
            tasks = []
            metadata: list[tuple[Any, Mapping[str, Any]]] = []
            for activity_id in activity_ids:
                context = contexts[activity_id]
                evidence = tuple(
                    item
                    for item in evidence_rows[activity_id].get("duration_evidence", ())
                    if str(item.get("role")) != "queue_wait"
                )
                profile_id = str(
                    context.get("responsible_agent_id") or "clinical-profile"
                )
                configuration = self.agent_configuration.model_copy(
                    update={"profile_id": f"duration:{profile_id}"}
                )
                agent = UnconstrainedDurationAgent(
                    llm_client=self.llm_client,
                    configuration=configuration,
                )
                profile = {
                    "responsible_agent_id": profile_id,
                    "responsible_service": context.get("responsible_service"),
                    "clinical_scope": (
                        "intrinsic execution time under ideal immediate "
                        "resource availability"
                    ),
                }
                tasks.append(
                    captured_agent_call(
                        semaphore,
                        agent=agent,
                        stage="unconstrained_duration",
                        trace_identity={"activity_id": activity_id},
                        coroutine=agent.run(
                            activity_context=context,
                            duration_evidence=evidence,
                            responsible_profile=profile,
                        ),
                    )
                )
                metadata.append((context, evidence_rows[activity_id]))
            outcomes = await asyncio.gather(*tasks)
            runs = successful_agent_runs(outcomes)
            return [
                (run, context, evidence)
                for run, (context, evidence) in zip(runs, metadata, strict=True)
            ]

        completed = await execute()
        decisions: list[OperationalDurationDecision] = []
        traces: list[AgentTrace] = []
        source_hash = str(handoff_value(handoff, "source_plan_hash"))
        for run, _context, _evidence in completed:
            output = run.output
            clinical = original_clinical[output.activity_id]
            unconstrained = output.unconstrained_minutes_per_occurrence
            status = str(clinical["status"]).upper()
            blocking = (
                None
                if unconstrained is not None
                else (
                    "clinical activity is explicitly not applicable"
                    if status == "NOT_APPLICABLE"
                    else "unconstrained execution duration is unresolved"
                )
            )
            decision_id = (
                "duration:"
                + sha256(
                    (
                        source_hash
                        + "|"
                        + canonical_json(output.model_dump(mode="json"))
                    ).encode("utf-8")
                ).hexdigest()[:20]
            )
            decisions.append(
                OperationalDurationDecision(
                    decision_id=decision_id,
                    activity_id=output.activity_id,
                    clinical_status=status,
                    clinical_minutes_per_occurrence=clinical.get(
                        "minutes_per_occurrence"
                    ),
                    unconstrained_minutes_per_occurrence=unconstrained,
                    occurrence_count=output.occurrence_count,
                    basis=DurationDecisionBasis(output.basis.value),
                    rationale=(
                        output.rationale
                        if self.duration_evidence_mode == "resource_only"
                        else (
                            "ClinicalAgent rationale: "
                            + str(clinical["estimation_rationale"])
                            + " Operational duration rationale: "
                            + output.rationale
                        )
                    ),
                    evidence_ids=output.evidence_ids,
                    agent_ids=(output.agent_id,),
                    disagreement=output.disagreement,
                    configuration_blocked_reason=blocking,
                )
            )
            traces.append(AgentTrace.model_validate(run.trace.model_dump(mode="json")))
        by_id = {item.activity_id: item for item in decisions}
        return (
            tuple(by_id[activity_id] for activity_id in activity_ids),
            tuple(traces),
        )
