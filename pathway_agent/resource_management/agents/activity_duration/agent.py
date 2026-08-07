"""Executable unconstrained-duration Agent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pathway_agent.resource_management.agents._shared.contracts import (
    DurationAgentDecision,
    DurationEvidenceRole,
    PromptAgentRun,
)
from pathway_agent.resource_management.agents._shared.runtime import PromptRunner
from pathway_agent.resource_management.agents.activity_duration.output_schema import (
    REQUIRED_OUTPUT as DURATION_REQUIRED_OUTPUT,
)
from pathway_agent.resource_management.agents.activity_duration.parser import (
    parse_duration_inputs,
)
from pathway_agent.resource_management.agents.activity_duration.prompt import (
    SYSTEM_PROMPT,
)
from pathway_agent.resource_management.agents.activity_duration.validators import (
    validate_duration_decision,
)


class UnconstrainedDurationAgent(PromptRunner):
    """Estimate per-occurrence execution duration without scheduling facts."""

    AGENT_ID = "unconstrained_duration_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = DURATION_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-duration-v1.1"

    async def run(
        self,
        *,
        activity_context: Mapping[str, Any],
        duration_evidence: Sequence[Mapping[str, Any]],
        responsible_profile: Mapping[str, Any],
    ) -> PromptAgentRun[DurationAgentDecision]:
        inputs = parse_duration_inputs(
            activity_context=activity_context,
            duration_evidence=duration_evidence,
            responsible_profile=responsible_profile,
        )
        agent_id = f"{self.AGENT_ID}:{self.configuration.profile_id}"
        expected_excluded = {
            evidence_id
            for evidence_id, role in inputs.evidence_roles.items()
            if role != DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE
        }
        payload = {
            "activity_context": inputs.context,
            "duration_evidence": inputs.evidence,
            "responsible_clinical_profile": inputs.profile,
            "locked_output_fields": {
                "occurrence_count": inputs.occurrence_count,
                "clinical_basis_minutes_per_occurrence": inputs.clinical_minutes,
                "clinical_basis_evidence_ids": [],
                "excluded_evidence_ids": sorted(expected_excluded),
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

        def normalise_locked_fields(raw: Mapping[str, Any]) -> Mapping[str, Any]:
            candidate = dict(raw)
            candidate["occurrence_count"] = inputs.occurrence_count
            candidate["excluded_evidence_ids"] = sorted(expected_excluded)
            if str(candidate.get("basis") or "").strip().lower() == "clinical":
                candidate["unconstrained_minutes_per_occurrence"] = (
                    inputs.clinical_minutes
                )
                candidate["evidence_ids"] = []
            return candidate

        def validate(output: DurationAgentDecision) -> None:
            validate_duration_decision(
                output,
                activity_id=inputs.activity_id,
                agent_id=agent_id,
                occurrence_count=inputs.occurrence_count,
                clinical_minutes=inputs.clinical_minutes,
                status=inputs.status,
                evidence_roles=inputs.evidence_roles,
            )

        return await self._execute(
            agent_id=agent_id,
            stage="unconstrained_duration",
            payload=payload,
            output_model=DurationAgentDecision,
            validate_output=validate,
            normalise_locked_fields=normalise_locked_fields,
        )
