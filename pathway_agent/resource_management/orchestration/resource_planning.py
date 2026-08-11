"""Resource-domain Agent fan-out and coordinated proposal assembly."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    ResourceDomainContribution,
)
from pathway_agent.resource_management.agents.registry import (
    DOMAIN_AGENT_BY_RESOURCE_KIND,
    ResourcePlanCoordinatorAgent,
)
from pathway_agent.resource_management.domain.models import (
    AgentTrace,
    CompiledPathway,
    DomainResourceContribution,
    OperationalDurationDecision,
    ResourceProposal,
    ResourceSnapshot,
)
from pathway_agent.resource_management.orchestration.agent_execution import (
    captured_agent_call,
    successful_agent_runs,
)
from pathway_agent.resource_management.orchestration.proposal_support import (
    proposal_from_contribution,
    public_contribution,
)
from pathway_agent.resource_management.orchestration.result_support import (
    priority_class,
)


class ResourcePlanningMixin:
    """Resource-domain operations used by :class:`ResourceGraphEngine`."""

    async def prompt_resource_proposals(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
        duration_decisions: Sequence[OperationalDurationDecision],
        planning_mcp: Any,
    ) -> tuple[
        tuple[ResourceProposal, ...],
        tuple[DomainResourceContribution, ...],
        tuple[AgentTrace, ...],
    ]:
        work = [
            (activity, requirement)
            for activity in pathway.activities
            if activity.mapping_status == "mapped"
            and not activity.configuration_blocked_reason
            and activity.duration_minutes is not None
            for requirement in activity.requirements
        ]
        if not work:
            return (), (), ()

        async def execute() -> tuple[list[Any], Any]:
            semaphore = asyncio.Semaphore(self.max_agent_concurrency)
            tasks = []
            for activity, requirement in work:
                agent_type = DOMAIN_AGENT_BY_RESOURCE_KIND.get(
                    requirement.resource_kind.value
                )
                if agent_type is None:
                    raise ValueError(
                        "no prompt domain agent for resource kind "
                        + requirement.resource_kind.value
                    )
                agent = agent_type(
                    llm_client=self.llm_client,
                    configuration=self.agent_configuration.model_copy(
                        update={
                            "profile_id": (
                                "resource-domain:" + requirement.resource_kind.value
                            )
                        }
                    ),
                )
                tasks.append(
                    captured_agent_call(
                        semaphore,
                        agent=agent,
                        stage="resource_domain_" + requirement.resource_kind.value,
                        trace_identity={
                            "activity_id": activity.activity_id,
                            "requirement_id": requirement.requirement_id,
                        },
                        coroutine=agent.run(
                            activity=activity.model_dump(mode="json"),
                            requirement=requirement.model_dump(mode="json"),
                            mcp_query=planning_mcp.invoke,
                            scenario_id=getattr(
                                planning_mcp,
                                "canonical_scenario_id",
                                planning_mcp.scenario_id,
                            ),
                            expected_snapshot_id=snapshot.snapshot_id,
                            start_slot=0,
                            end_slot=snapshot.horizon_slots,
                            priority_class=priority_class(activity.priority),
                            professional_context={
                                "component": agent.AGENT_ID,
                                "snapshot_id": snapshot.snapshot_id,
                            },
                        ),
                    )
                )
            outcomes = await asyncio.gather(*tasks)
            runs = successful_agent_runs(outcomes)
            coordinator = ResourcePlanCoordinatorAgent(
                llm_client=self.llm_client,
                configuration=self.agent_configuration.model_copy(
                    update={"profile_id": "resource-plan-coordinator"}
                ),
            )
            coordinated_outcome = await captured_agent_call(
                semaphore,
                agent=coordinator,
                stage="resource_plan_coordination",
                trace_identity={
                    "snapshot_id": snapshot.snapshot_id,
                    "requirement_ids": sorted(
                        run.output.requirement_id for run in runs
                    ),
                },
                coroutine=coordinator.run(
                    contributions=[run.output for run in runs],
                    duration_decision_ids=[
                        item.decision_id for item in duration_decisions
                    ],
                    expected_snapshot_id=snapshot.snapshot_id,
                ),
            )
            successful = successful_agent_runs([*runs, coordinated_outcome])
            return runs, successful[-1]

        runs, coordinated = await execute()
        contract_contributions = tuple(run.output for run in runs)
        choices = {
            choice.requirement_id: choice for choice in coordinated.output.choices
        }
        proposals = tuple(
            proposal_from_contribution(
                contribution,
                choices[contribution.requirement_id],
                snapshot.snapshot_id,
            )
            for contribution in contract_contributions
        )
        contributions = tuple(
            public_contribution(item, choices[item.requirement_id])
            for item in contract_contributions
        )
        traces = (
            *(
                AgentTrace.model_validate(run.trace.model_dump(mode="json"))
                for run in runs
            ),
            AgentTrace.model_validate(coordinated.trace.model_dump(mode="json")),
        )
        return proposals, contributions, traces

    async def prompt_resource_contribution(
        self,
        *,
        activity: Any,
        requirement: Any,
        snapshot: ResourceSnapshot,
        planning_mcp: Any,
    ) -> tuple[ResourceDomainContribution, AgentTrace]:
        """Run one resource specialist for a LangGraph ``Send`` branch."""

        agent_type = DOMAIN_AGENT_BY_RESOURCE_KIND.get(requirement.resource_kind.value)
        if agent_type is None:
            raise ValueError(
                "no prompt domain agent for resource kind "
                + requirement.resource_kind.value
            )
        agent = agent_type(
            llm_client=self.llm_client,
            configuration=self.agent_configuration.model_copy(
                update={
                    "profile_id": "resource-domain:" + requirement.resource_kind.value
                }
            ),
        )
        run = await agent.run(
            activity=activity.model_dump(mode="json"),
            requirement=requirement.model_dump(mode="json"),
            mcp_query=planning_mcp.invoke,
            scenario_id=getattr(
                planning_mcp,
                "canonical_scenario_id",
                planning_mcp.scenario_id,
            ),
            expected_snapshot_id=snapshot.snapshot_id,
            start_slot=0,
            end_slot=snapshot.horizon_slots,
            priority_class=priority_class(activity.priority),
            professional_context={
                "component": agent.AGENT_ID,
                "snapshot_id": snapshot.snapshot_id,
            },
        )
        return (
            run.output,
            AgentTrace.model_validate(run.trace.model_dump(mode="json")),
        )

    async def coordinate_resource_contributions(
        self,
        *,
        contributions: Sequence[ResourceDomainContribution],
        duration_decisions: Sequence[OperationalDurationDecision],
        snapshot: ResourceSnapshot,
    ) -> tuple[
        tuple[ResourceProposal, ...],
        tuple[DomainResourceContribution, ...],
        AgentTrace,
    ]:
        """Coordinate fan-out contributions once, in stable requirement order."""

        ordered = tuple(sorted(contributions, key=lambda item: item.requirement_id))
        coordinator = ResourcePlanCoordinatorAgent(
            llm_client=self.llm_client,
            configuration=self.agent_configuration.model_copy(
                update={"profile_id": "resource-plan-coordinator"}
            ),
        )
        run = await coordinator.run(
            contributions=ordered,
            duration_decision_ids=[item.decision_id for item in duration_decisions],
            expected_snapshot_id=snapshot.snapshot_id,
        )
        choices = {choice.requirement_id: choice for choice in run.output.choices}
        proposals = tuple(
            proposal_from_contribution(
                contribution,
                choices[contribution.requirement_id],
                snapshot.snapshot_id,
            )
            for contribution in ordered
        )
        public = tuple(
            public_contribution(item, choices[item.requirement_id]) for item in ordered
        )
        trace = AgentTrace.model_validate(run.trace.model_dump(mode="json"))
        return proposals, public, trace
