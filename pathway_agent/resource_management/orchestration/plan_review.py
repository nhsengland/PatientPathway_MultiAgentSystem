"""Site-management review and solver-grounded plan explanation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pathway_agent.resource_management.agents.registry import (
    ResourcePlanExplanationAgent,
    SiteManagerAgent,
)
from pathway_agent.resource_management.domain.models import (
    AgentTrace,
    DomainResourceContribution,
    OperationalDurationDecision,
    ResourceSnapshot,
    ScheduleEntry,
)
from pathway_agent.resource_management.orchestration.proposal_support import (
    solver_grounded_explanation_prose,
)


class PlanReviewMixin:
    """Review and explanation operations used by :class:`ResourceGraphEngine`."""

    async def prompt_site_manager_decision(
        self,
        certificate: Any,
        snapshot: ResourceSnapshot,
        *,
        round_index: int,
    ) -> tuple[Any, AgentTrace]:
        agent = SiteManagerAgent(
            llm_client=self.llm_client,
            configuration=self.agent_configuration.model_copy(
                update={"profile_id": "site-manager"}
            ),
        )
        run = await agent.run(
            solver_conflict=certificate.model_dump(mode="json"),
            authorized_actions=[
                item.model_dump(mode="json")
                for item in snapshot.action_catalog
                if item.authorised
            ],
            evidence_ids=tuple(
                f"conflict:{item.conflict_type}:{index}"
                for index, item in enumerate(certificate.conflicts)
            ),
            replan_round=round_index,
        )
        return (
            run.output,
            AgentTrace.model_validate(run.trace.model_dump(mode="json")),
        )

    async def prompt_explanations(
        self,
        entries: Sequence[ScheduleEntry],
        duration_decisions: Sequence[OperationalDurationDecision],
        contributions: Sequence[DomainResourceContribution],
    ) -> tuple[tuple[ScheduleEntry, ...], AgentTrace]:
        evidence_ids = sorted(
            {
                evidence_id
                for decision in duration_decisions
                for evidence_id in decision.evidence_ids
            }
            | {
                evidence_id
                for contribution in contributions
                for evidence_id in contribution.evidence_ids
            }
        )
        agent = ResourcePlanExplanationAgent(
            llm_client=self.llm_client,
            configuration=self.agent_configuration.model_copy(
                update={"profile_id": "resource-plan-explanation"}
            ),
        )
        run = await agent.run(
            locked_schedule_entries=[item.model_dump(mode="json") for item in entries],
            duration_decisions=list(duration_decisions),
            domain_contributions=list(contributions),
            known_evidence_ids=evidence_ids,
        )
        rationale_by_activity = {
            item.activity_id: solver_grounded_explanation_prose(
                item.scheduling_rationale
            )
            for item in run.output.activity_rationales
        }
        explained = tuple(
            entry.model_copy(
                update={
                    "scheduling_rationale": rationale_by_activity[entry.activity_id]
                }
            )
            for entry in entries
        )
        return (
            explained,
            AgentTrace.model_validate(run.trace.model_dump(mode="json")),
        )
