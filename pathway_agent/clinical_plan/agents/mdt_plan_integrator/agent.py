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
from pathway_agent.shared.validation import LLMResponseError


class MDTPlanIntegratorAgent:
    """Integrate final revised activities for exactly one pathway route."""

    AGENT_ID = "mdt_plan_integrator_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "route-mdt-activity-integrator-v5.0.0"
    TECHNICAL_VALIDATION_RETRIES = 1
    DOMAIN_VALIDATION_RETRIES = 2

    def __init__(self, *, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def run(
        self,
        integration_input: MDTRouteIntegrationInput,
    ) -> IntegratedRoutePlan:
        integration_input.validate()
        base_payload = {
            "stage": "route_mdt_activity_integration",
            "integration_input": integration_input.to_model_payload(),
            "required_output": REQUIRED_OUTPUT,
        }
        previous_response = None
        validation_failures: list[str] = []
        for attempt in range(self.DOMAIN_VALIDATION_RETRIES + 1):
            payload = dict(base_payload)
            if previous_response is not None:
                payload["correction_context"] = {
                    "attempt": attempt + 1,
                    "previous_response": previous_response,
                    "validation_failures": validation_failures,
                    "instruction": (
                        "Return one complete replacement response. Correct every listed "
                        "failure, preserve valid source-grounded decisions, and recheck "
                        "source accounting, exact activity-flow edge relations and "
                        "conditions, parallel compatibility and acyclicity."
                    ),
                }
            data = ensure_json_object(
                complete_json_for_agent(
                    self.llm_client,
                    agent_id=self.AGENT_ID,
                    system_prompt=SYSTEM_PROMPT,
                    user_payload=payload,
                    output_schema=build_output_schema(integration_input),
                    validation_retries=self.TECHNICAL_VALIDATION_RETRIES,
                ),
                f"route_mdt_activity_integration:{integration_input.route_id}",
            )
            try:
                return parse_route_integration(
                    data,
                    integration_input=integration_input,
                    prompt_version=self.PROMPT_VERSION,
                )
            except LLMResponseError as exc:
                validation_failures.append(str(exc))
                if attempt == self.DOMAIN_VALIDATION_RETRIES:
                    history = " | ".join(
                        f"attempt {position}: {failure}"
                        for position, failure in enumerate(validation_failures, start=1)
                    )
                    raise LLMResponseError(
                        "Integrator failed deterministic domain validation after "
                        f"{attempt + 1} attempts: {history}"
                    ) from exc
                previous_response = data

        raise AssertionError("MDT integration retry loop did not return or raise")


__all__ = ["SYSTEM_PROMPT", "MDTPlanIntegratorAgent"]
