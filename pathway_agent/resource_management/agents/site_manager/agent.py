"""Executable site-manager Agent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    PromptAgentRun,
    SiteManagerDecision,
)
from pathway_agent.resource_management.agents._shared.runtime import PromptRunner
from pathway_agent.resource_management.agents.site_manager.output_schema import (
    REQUIRED_OUTPUT as SITE_MANAGER_REQUIRED_OUTPUT,
)
from pathway_agent.resource_management.agents.site_manager.parser import (
    parse_site_manager_inputs,
)
from pathway_agent.resource_management.agents.site_manager.prompt import (
    SYSTEM_PROMPT as SITE_MANAGER_SYSTEM_PROMPT,
)
from pathway_agent.resource_management.agents.site_manager.validators import (
    validate_site_manager_decision,
)


class SiteManagerAgent(PromptRunner):
    """Select a pre-authorised action for a solver conflict."""

    AGENT_ID = "site_manager_agent"
    SYSTEM_PROMPT = SITE_MANAGER_SYSTEM_PROMPT
    REQUIRED_OUTPUT = SITE_MANAGER_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-site-manager-v1"

    async def run(
        self,
        *,
        solver_conflict: Mapping[str, Any],
        authorized_actions: Sequence[Mapping[str, Any]],
        evidence_ids: Sequence[str] = (),
        replan_round: int,
    ) -> PromptAgentRun[SiteManagerDecision]:
        inputs = parse_site_manager_inputs(
            solver_conflict=solver_conflict,
            authorized_actions=authorized_actions,
            evidence_ids=evidence_ids,
            replan_round=replan_round,
        )
        payload = {
            "solver_conflict": inputs.solver_conflict,
            "authorized_actions": inputs.actions,
            "known_evidence_ids": sorted(inputs.evidence_ids),
            "replan_round": replan_round,
            "maximum_replan_rounds": 3,
        }

        def validate(output: SiteManagerDecision) -> None:
            validate_site_manager_decision(
                output,
                authorized_action_ids=inputs.action_ids,
                known_evidence_ids=inputs.evidence_ids,
            )

        return await self._execute(
            agent_id=self.AGENT_ID,
            stage="site_manager_capacity_resolution",
            payload=payload,
            output_model=SiteManagerDecision,
            validate_output=validate,
        )
