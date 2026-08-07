"""Executable resource-plan coordinator Agent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    CoordinatedResourcePlan,
    PromptAgentRun,
    ResourceDomainContribution,
)
from pathway_agent.resource_management.agents._shared.runtime import PromptRunner
from pathway_agent.resource_management.agents.plan_coordinator.output_schema import (
    REQUIRED_OUTPUT as COORDINATOR_REQUIRED_OUTPUT,
)
from pathway_agent.resource_management.agents.plan_coordinator.parser import (
    parse_coordinator_inputs,
)
from pathway_agent.resource_management.agents.plan_coordinator.prompt import (
    SYSTEM_PROMPT as COORDINATOR_SYSTEM_PROMPT,
)
from pathway_agent.resource_management.agents.plan_coordinator.validators import (
    validate_coordinated_plan,
)


class ResourcePlanCoordinatorAgent(PromptRunner):
    """Coordinate grounded domain option IDs without rewriting their facts."""

    AGENT_ID = "resource_plan_coordinator_agent"
    SYSTEM_PROMPT = COORDINATOR_SYSTEM_PROMPT
    REQUIRED_OUTPUT = COORDINATOR_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-coordinator-v1"

    async def run(
        self,
        *,
        contributions: Sequence[ResourceDomainContribution | Mapping[str, Any]],
        duration_decision_ids: Sequence[str],
        expected_snapshot_id: str,
    ) -> PromptAgentRun[CoordinatedResourcePlan]:
        inputs = parse_coordinator_inputs(contributions)
        payload = {
            "expected_snapshot_id": expected_snapshot_id,
            "duration_decision_ids": list(duration_decision_ids),
            "domain_contributions": [
                item.model_dump(mode="json") for item in inputs.contributions
            ],
        }

        def validate(output: CoordinatedResourcePlan) -> None:
            validate_coordinated_plan(
                output,
                contribution_by_id=inputs.contribution_by_id,
                requirement_ids=inputs.requirement_ids,
            )

        return await self._execute(
            agent_id=self.AGENT_ID,
            stage="resource_plan_coordination",
            payload=payload,
            output_model=CoordinatedResourcePlan,
            validate_output=validate,
        )
