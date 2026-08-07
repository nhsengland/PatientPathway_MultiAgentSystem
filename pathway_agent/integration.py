"""Public integration boundary joining clinical and resource planning."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pathway_agent.clinical_plan.api import (
    agenerate_treatment_plan_for_case,
)
from pathway_agent.clinical_plan.infrastructure.cases import DEFAULT_PATIENT_CASE
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
)
from pathway_agent.clinical_plan.result import (
    IntegratedTreatmentPlanResult,
)
from pathway_agent.resource_management.agents._shared.contracts import (
    PromptAgentConfiguration,
)
from pathway_agent.resource_management.api import (
    agenerate_resource_plan,
)
from pathway_agent.resource_management.domain.models import (
    JourneySegment,
    ResourcePlanningMode,
    ResourcePlanningResult,
    ResourcePlanningStatus,
)
from pathway_agent.shared.llm import (
    build_default_llm_client,
    llm_enabled_from_env,
)
from pathway_agent.shared.llm.client import LLMClient
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class IntegratedPatientJourneyResult:
    """Complete two-stage result without flattening either stage."""

    clinical_plan: IntegratedTreatmentPlanResult
    resource_plan: ResourcePlanningResult
    schema_version: str = SCHEMA_VERSION

    @property
    def patient_journey(self) -> tuple[JourneySegment, ...]:
        return self.resource_plan.patient_journey

    @property
    def status(self) -> ResourcePlanningStatus:
        return self.resource_plan.status

    def to_dict(self) -> JsonDict:
        return {
            "clinical_plan": self.clinical_plan.to_dict(),
            "resource_plan": self.resource_plan.model_dump(mode="json"),
            "schema_version": self.schema_version,
        }


async def agenerate_integrated_patient_journey_for_case(
    case_id_or_name: str = DEFAULT_PATIENT_CASE,
    *,
    planning_anchor: datetime,
    idempotency_key: str,
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    random_seed: int = 42,
    registry: ClinicalRegistry | None = None,
    mode: ResourcePlanningMode | str = (ResourcePlanningMode.PROMPT_MULTI_AGENT),
    use_llm: bool | None = None,
    llm_client: LLMClient | None = None,
    agent_configuration: PromptAgentConfiguration | dict[str, Any] | None = None,
    protocol_context: list[JsonDict] | None = None,
) -> IntegratedPatientJourneyResult:
    """Run both stages while preserving the complete Phase 1 result.

    Resource infeasibility is represented by ``resource_plan.status`` and does
    not trigger a clinical replan or discard the frozen clinical output.
    """

    planning_mode = ResourcePlanningMode(mode)

    # Resolve an environment-enabled provider once so both prompt-driven
    # stages use the same audited model client. When LLM use is disabled, the
    # clinical public service remains the fail-closed authority.
    if llm_client is None:
        enabled = llm_enabled_from_env() if use_llm is None else use_llm
        if enabled:
            llm_client = build_default_llm_client()

    clinical_plan = await agenerate_treatment_plan_for_case(
        case_id_or_name,
        registry=registry,
        use_llm=use_llm,
        llm_client=llm_client,
        protocol_context=protocol_context,
        planning_anchor=planning_anchor,
    )
    resource_plan = await agenerate_resource_plan(
        clinical_plan.frozen_resource_handoff,
        scenario_id=scenario_id,
        planning_anchor=planning_anchor,
        random_seed=random_seed,
        idempotency_key=idempotency_key,
        mode=planning_mode,
        use_llm=(
            False
            if planning_mode == ResourcePlanningMode.DETERMINISTIC_BASELINE
            else use_llm
        ),
        llm_client=llm_client,
        agent_configuration=agent_configuration,
    )
    return IntegratedPatientJourneyResult(
        clinical_plan=clinical_plan,
        resource_plan=resource_plan,
    )


def generate_integrated_patient_journey_for_case(
    *args: Any, **kwargs: Any
) -> IntegratedPatientJourneyResult:
    """Synchronous facade for the direct two-graph local integration."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            agenerate_integrated_patient_journey_for_case(*args, **kwargs)
        )
    raise RuntimeError(
        "A running event loop was detected; await "
        "agenerate_integrated_patient_journey_for_case(...) instead."
    )
