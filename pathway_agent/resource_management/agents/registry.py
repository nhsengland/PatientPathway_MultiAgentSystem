"""Registry and public facade for resource-planning prompt agents."""

from __future__ import annotations

from collections.abc import Sequence

from pathway_agent.resource_management.agents._shared.runtime import (
    AsyncCompatibleLLMClient,
    GroundingHook,
    MCPQuery,
    PromptRunner,
    canonical_hash,
)
from pathway_agent.resource_management.agents.activity_duration.agent import (
    UnconstrainedDurationAgent,
)
from pathway_agent.resource_management.agents.plan_coordinator.agent import (
    ResourcePlanCoordinatorAgent,
)
from pathway_agent.resource_management.agents.plan_explanation.agent import (
    ResourcePlanExplanationAgent,
)
from pathway_agent.resource_management.agents.resource_domain.agent import (
    BedAgent,
    CriticalCareAgent,
    DomainPromptRunner,
    ImagingAgent,
    LaboratoryAgent,
    OutpatientAgent,
    PharmacyAgent,
    ProcedureRecoveryAgent,
    TransportAgent,
    WorkforceMonitoringAgent,
)
from pathway_agent.resource_management.agents.site_manager.agent import SiteManagerAgent


def prompt_profile_configuration_hash(agents: Sequence[PromptRunner]) -> str:
    """Hash the complete prompt/model/profile configuration for a run."""

    return canonical_hash(
        [
            {
                "agent_id": agent.AGENT_ID,
                "prompt_version": agent.PROMPT_VERSION,
                "configuration_hash": agent.configuration_hash,
            }
            for agent in sorted(agents, key=lambda item: item.AGENT_ID)
        ]
    )


DOMAIN_AGENT_BY_RESOURCE_KIND: dict[str, type[DomainPromptRunner]] = {
    "ward_bed": BedAgent,
    "critical_care_bed": CriticalCareAgent,
    "theatre": ProcedureRecoveryAgent,
    "pacu_bay": ProcedureRecoveryAgent,
    "imaging": ImagingAgent,
    "laboratory": LaboratoryAgent,
    "workforce": WorkforceMonitoringAgent,
    "monitoring": WorkforceMonitoringAgent,
    "pharmacy": PharmacyAgent,
    "transport": TransportAgent,
    "outpatient": OutpatientAgent,
    "other": BedAgent,
}

PROMPT_AGENT_CLASSES: tuple[type[PromptRunner], ...] = (
    UnconstrainedDurationAgent,
    BedAgent,
    CriticalCareAgent,
    ProcedureRecoveryAgent,
    ImagingAgent,
    LaboratoryAgent,
    WorkforceMonitoringAgent,
    PharmacyAgent,
    TransportAgent,
    OutpatientAgent,
    ResourcePlanCoordinatorAgent,
    SiteManagerAgent,
    ResourcePlanExplanationAgent,
)


def assert_prompt_driven_agent_contracts() -> None:
    """Fail CI if an executable Agent lacks prompt/LLM metadata."""

    for agent_type in PROMPT_AGENT_CLASSES:
        if not agent_type.__name__.endswith("Agent"):
            raise RuntimeError(
                f"prompt agent class has invalid name: {agent_type.__name__}"
            )
        for field_name in (
            "AGENT_ID",
            "SYSTEM_PROMPT",
            "REQUIRED_OUTPUT",
            "PROMPT_VERSION",
        ):
            if not getattr(agent_type, field_name, None):
                raise RuntimeError(f"{agent_type.__name__} lacks {field_name}")
        if not issubclass(agent_type, PromptRunner):
            raise RuntimeError(f"{agent_type.__name__} has no structured LLM runner")


__all__ = [
    "DOMAIN_AGENT_BY_RESOURCE_KIND",
    "PROMPT_AGENT_CLASSES",
    "AsyncCompatibleLLMClient",
    "BedAgent",
    "CriticalCareAgent",
    "GroundingHook",
    "ImagingAgent",
    "LaboratoryAgent",
    "MCPQuery",
    "OutpatientAgent",
    "PharmacyAgent",
    "ProcedureRecoveryAgent",
    "ResourcePlanCoordinatorAgent",
    "ResourcePlanExplanationAgent",
    "SiteManagerAgent",
    "TransportAgent",
    "UnconstrainedDurationAgent",
    "WorkforceMonitoringAgent",
    "assert_prompt_driven_agent_contracts",
    "prompt_profile_configuration_hash",
]
