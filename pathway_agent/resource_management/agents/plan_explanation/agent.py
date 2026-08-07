"""Executable resource-plan explanation Agent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from pathway_agent.resource_management.agents._shared.contracts import (
    PromptAgentRun,
    ResourceDomainContribution,
    ResourcePlanExplanation,
)
from pathway_agent.resource_management.agents._shared.runtime import PromptRunner
from pathway_agent.resource_management.agents.plan_explanation.output_schema import (
    REQUIRED_OUTPUT as EXPLANATION_REQUIRED_OUTPUT,
)
from pathway_agent.resource_management.agents.plan_explanation.parser import (
    parse_explanation_inputs,
)
from pathway_agent.resource_management.agents.plan_explanation.prompt import (
    SYSTEM_PROMPT as EXPLANATION_SYSTEM_PROMPT,
)
from pathway_agent.resource_management.agents.plan_explanation.validators import (
    neutralise_mutable_solver_language,
    normalise_explanation_rationale,
    reject_mutable_schedule_claims,
    validate_solver_grounded_rationale,
)


class ResourcePlanExplanationAgent(PromptRunner):
    """Explain, but cannot structurally mutate, locked solver entries."""

    AGENT_ID = "resource_plan_explanation_agent"
    SYSTEM_PROMPT = EXPLANATION_SYSTEM_PROMPT
    REQUIRED_OUTPUT = EXPLANATION_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-explanation-v2.2"

    async def run(
        self,
        *,
        locked_schedule_entries: Sequence[Mapping[str, Any]],
        duration_decisions: Sequence[Mapping[str, Any] | BaseModel],
        domain_contributions: Sequence[ResourceDomainContribution | Mapping[str, Any]],
        known_evidence_ids: Sequence[str],
    ) -> PromptAgentRun[ResourcePlanExplanation]:
        inputs = parse_explanation_inputs(
            locked_schedule_entries=locked_schedule_entries,
            duration_decisions=duration_decisions,
            domain_contributions=domain_contributions,
            known_evidence_ids=known_evidence_ids,
        )
        payload = {
            "locked_schedule_entries": inputs.entries,
            "duration_decisions": inputs.duration_decisions,
            "domain_contributions": inputs.domain_contributions,
            "known_evidence_ids": sorted(inputs.evidence_ids),
            "required_solver_fact_tokens": inputs.solver_fact_tokens,
            "immutability_rule": (
                "output schema intentionally contains no time, disposition, "
                "assignment or duration value fields; exact opaque fact tokens "
                "bind each rationale to its immutable solver entry"
            ),
        }

        def normalise_locked_fields(raw: Mapping[str, Any]) -> Mapping[str, Any]:
            candidate = dict(raw)
            rationales = candidate.get("activity_rationales")
            if isinstance(rationales, (list, tuple)):
                candidate["activity_rationales"] = [
                    normalise_explanation_rationale(
                        item,
                        duration_id_by_activity=inputs.duration_id_by_activity,
                        evidence_ids=inputs.evidence_ids,
                        solver_fact_tokens=inputs.solver_fact_tokens,
                    )
                    if isinstance(item, Mapping)
                    else item
                    for item in rationales
                ]
            if isinstance(candidate.get("summary"), str):
                candidate["summary"] = neutralise_mutable_solver_language(
                    str(candidate["summary"])
                )
            return candidate

        def validate(output: ResourcePlanExplanation) -> None:
            rationales = output.activity_rationales
            if len(rationales) != len(inputs.entry_by_activity):
                raise ValueError(
                    "explanation must contain exactly one row per schedule entry"
                )
            if {rationale.activity_id for rationale in rationales} != set(
                inputs.entry_by_activity
            ):
                raise ValueError("explanation omitted or invented a schedule activity")
            for rationale in rationales:
                if (
                    rationale.duration_decision_id
                    != inputs.duration_id_by_activity[rationale.activity_id]
                ):
                    raise ValueError(
                        "explanation changed a duration decision reference"
                    )
                if not set(rationale.evidence_ids).issubset(inputs.evidence_ids):
                    raise ValueError("explanation invented an evidence ID")
                validate_solver_grounded_rationale(
                    rationale.scheduling_rationale,
                    expected_token=inputs.solver_fact_tokens[rationale.activity_id],
                    locked_resource_ids=inputs.locked_resource_ids,
                )
            reject_mutable_schedule_claims(
                output.summary,
                locked_resource_ids=inputs.locked_resource_ids,
            )

        return await self._execute(
            agent_id=self.AGENT_ID,
            stage="resource_plan_explanation",
            payload=payload,
            output_model=ResourcePlanExplanation,
            validate_output=validate,
            normalise_locked_fields=normalise_locked_fields,
        )
