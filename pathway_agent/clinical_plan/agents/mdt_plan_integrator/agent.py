"""Executable route-level MDT activity integrator."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents.mdt_plan_integrator.output_schema import (
    REQUIRED_OUTPUT,
    build_output_schema,
)
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.parser import (
    parse_route_integration,
)
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.prompt import SYSTEM_PROMPT
from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
)
from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    IntegratedRoutePlan,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    complete_json_for_agent,
    ensure_json_object,
)


class MDTPlanIntegratorAgent:
    """Integrate final revised activities for exactly one pathway route."""

    AGENT_ID = "mdt_plan_integrator_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "route-mdt-activity-integrator-v1.0.2"

    def __init__(self, *, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def run(
        self,
        integration_input: MDTRouteIntegrationInput,
    ) -> IntegratedRoutePlan:
        integration_input.validate()
        payload = {
            "stage": "route_mdt_activity_integration",
            "integration_input": integration_input.to_model_payload(),
            "required_output": REQUIRED_OUTPUT,
        }
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=build_output_schema(integration_input),
                validation_retries=0,
            ),
            f"route_mdt_activity_integration:{integration_input.route_id}",
        )
        return parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version=self.PROMPT_VERSION,
        )


__all__ = ["SYSTEM_PROMPT", "MDTPlanIntegratorAgent"]
