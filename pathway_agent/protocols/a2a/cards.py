"""A2A 1.0 Agent Cards for the two stage-level graph services."""

from __future__ import annotations

from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a.utils.constants import TransportProtocol


def clinical_agent_card(base_url: str) -> AgentCard:
    return AgentCard(
        name="PathwayAgent Clinical Planning Graph",
        description=(
            "Generates a validated multidisciplinary clinical plan and frozen "
            "V7 resource-planning handoff from a structured patient case."
        ),
        supported_interfaces=[
            AgentInterface(
                url=base_url.rstrip("/"),
                protocol_binding=TransportProtocol.HTTP_JSON.value,
                protocol_version="1.0",
            )
        ],
        version="1.0.0",
        capabilities=AgentCapabilities(
            streaming=True,
            push_notifications=False,
            extended_agent_card=False,
        ),
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(
                id="generate-clinical-plan",
                name="Generate clinical plan",
                description=(
                    "Run the Clinical Planning StateGraph for a structured patient "
                    "case, protocol context, and planning anchor."
                ),
                tags=["clinical-planning", "langgraph", "frozen-handoff-v7"],
                input_modes=["application/json"],
                output_modes=["application/json"],
            )
        ],
    )


def resource_agent_card(base_url: str) -> AgentCard:
    return AgentCard(
        name="PathwayAgent Resource Planning Graph",
        description=(
            "Schedules a frozen V7 clinical plan against an immutable MCP "
            "resource snapshot, including event and condition replanning."
        ),
        supported_interfaces=[
            AgentInterface(
                url=base_url.rstrip("/"),
                protocol_binding=TransportProtocol.HTTP_JSON.value,
                protocol_version="1.0",
            )
        ],
        version="1.0.0",
        capabilities=AgentCapabilities(
            streaming=True,
            push_notifications=False,
            extended_agent_card=False,
        ),
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(
                id="generate-resource-plan",
                name="Generate resource plan",
                description="Run a new PLAN request from a frozen V7 handoff.",
                tags=["resource-planning", "mcp", "or-tools", "langgraph"],
                input_modes=["application/json"],
                output_modes=["application/json"],
            ),
            AgentSkill(
                id="replan-resource-event",
                name="Replan resource event",
                description=(
                    "Fork the immutable resource snapshot for an operational event "
                    "and re-solve with locked duration decisions."
                ),
                tags=["resource-replan", "snapshot-fork"],
                input_modes=["application/json"],
                output_modes=["application/json"],
            ),
            AgentSkill(
                id="activate-condition",
                name="Activate clinical condition",
                description=(
                    "Activate an existing frozen-handoff condition and re-solve "
                    "without changing previously locked durations."
                ),
                tags=["condition-activation", "resource-replan"],
                input_modes=["application/json"],
                output_modes=["application/json"],
            ),
        ],
    )
