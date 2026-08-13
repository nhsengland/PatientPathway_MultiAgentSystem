"""One clear, central configuration table for every LLM-backed agent."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AgentLLMSettings:
    model: str | None = None
    temperature: float = 0.1
    top_p: float | None = None
    reasoning_effort: str | None = "medium"
    max_output_tokens: int = 16000


# =============================================================================
# EDIT AGENT SETTINGS HERE
#
# model=None             -> use PATHWAY_AGENT_OPENAI_MODEL / OPENAI_MODEL
# top_p=None             -> do not send top_p
# max_output_tokens=16000 -> fixed output cap for this agent request
# =============================================================================

# Clinical planning agents.
# "clinical_agent" is shared by every dynamically selected clinical specialist.
CLINICAL_AGENT_LLM_SETTINGS: dict[str, AgentLLMSettings] = {
    "clinical_pathway_architect_agent": AgentLLMSettings(
        model=None,
        temperature=0.0,
        top_p=None,
        max_output_tokens=16000,
    ),
    "service_identification_agent": AgentLLMSettings(
        # Two-stage route-wide selection must reconcile mixed temporal evidence
        # and exact Registry scope across a large candidate catalog. The default
        # gpt-4.1-mini repeatedly missed valid conditional services and crossed
        # diagnostic specialty boundaries in representative real-LLM checks.
        model="gpt-5.6-luna",
        temperature=0.0,
        top_p=None,
        reasoning_effort="medium",
        max_output_tokens=16000,
    ),
    "clinical_agent": AgentLLMSettings(
        model="gpt-5.6-luna",
        temperature=0.1,
        top_p=None,
        max_output_tokens=32000,
    ),
    "mdt_plan_integrator_agent": AgentLLMSettings(
        model=None,
        temperature=0.0,
        top_p=None,
        reasoning_effort="medium",
        # The agent returns every final route activity plus lineage and flow.
        # Route fan-out bounds each call, while this cap avoids truncating a
        # clinically dense single-route result.
        max_output_tokens=32000,
    ),
}

# Resource-planning agents. Expand any AgentLLMSettings() exactly as above when
# that agent needs values different from the defaults.
RESOURCE_AGENT_LLM_SETTINGS: dict[str, AgentLLMSettings] = {
    "unconstrained_duration_agent": AgentLLMSettings(),
    "bed_agent": AgentLLMSettings(),
    "critical_care_agent": AgentLLMSettings(),
    "procedure_recovery_agent": AgentLLMSettings(),
    "imaging_agent": AgentLLMSettings(),
    "laboratory_agent": AgentLLMSettings(),
    "workforce_monitoring_agent": AgentLLMSettings(),
    "pharmacy_agent": AgentLLMSettings(),
    "transport_agent": AgentLLMSettings(),
    "outpatient_agent": AgentLLMSettings(),
    "resource_plan_coordinator_agent": AgentLLMSettings(),
    "site_manager_agent": AgentLLMSettings(),
    "resource_plan_explanation_agent": AgentLLMSettings(),
}

# Unknown/custom agent IDs use these values.
DEFAULT_AGENT_LLM_SETTINGS = AgentLLMSettings()

# =============================================================================
# END OF EDITABLE SETTINGS
# =============================================================================

AGENT_LLM_SETTINGS: dict[str, AgentLLMSettings] = {
    **CLINICAL_AGENT_LLM_SETTINGS,
    **RESOURCE_AGENT_LLM_SETTINGS,
}


def llm_settings_for_agent(agent_id: str) -> AgentLLMSettings:
    """Return validated settings for one agent."""

    settings = AGENT_LLM_SETTINGS.get(agent_id, DEFAULT_AGENT_LLM_SETTINGS)
    _validate_settings(agent_id, settings)
    return settings


def _validate_settings(agent_id: str, settings: AgentLLMSettings) -> None:
    if settings.model is not None and not settings.model.strip():
        raise ValueError(f"model for {agent_id} must be a non-empty string or None")
    if isinstance(settings.temperature, bool) or not isinstance(
        settings.temperature, (int, float)
    ):
        raise TypeError(f"temperature for {agent_id} must be numeric")
    if not 0.0 <= float(settings.temperature) <= 2.0:
        raise ValueError(f"temperature for {agent_id} must be between 0 and 2")
    if settings.top_p is not None:
        if isinstance(settings.top_p, bool) or not isinstance(
            settings.top_p, (int, float)
        ):
            raise TypeError(f"top_p for {agent_id} must be numeric or None")
        if not 0.0 <= float(settings.top_p) <= 1.0:
            raise ValueError(f"top_p for {agent_id} must be between 0 and 1")
    if settings.reasoning_effort not in {None, "minimal", "low", "medium", "high"}:
        raise ValueError(
            f"reasoning_effort for {agent_id} must be minimal, low, medium, high, "
            "or None"
        )
    if (
        isinstance(settings.max_output_tokens, bool)
        or not isinstance(settings.max_output_tokens, int)
        or settings.max_output_tokens < 1
    ):
        raise ValueError(f"max_output_tokens for {agent_id} must be a positive integer")


__all__ = [
    "AGENT_LLM_SETTINGS",
    "CLINICAL_AGENT_LLM_SETTINGS",
    "DEFAULT_AGENT_LLM_SETTINGS",
    "RESOURCE_AGENT_LLM_SETTINGS",
    "AgentLLMSettings",
    "llm_settings_for_agent",
]
