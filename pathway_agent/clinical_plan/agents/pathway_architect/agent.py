"""Executable route-first ClinicalPathwayArchitectAgent."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents.pathway_architect.output_schema import (
    OUTPUT_SCHEMA,
    REQUIRED_OUTPUT,
)
from pathway_agent.clinical_plan.agents.pathway_architect.parser import build_frame
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    ARCHITECT_VERSION,
    CARE_DELIVERY_MODE_TAXONOMY,
    CLINICAL_WORK_TYPE_TAXONOMY,
    LIFECYCLE_STAGE_TAXONOMY,
    ROUTE_PLAUSIBILITY_TAXONOMY,
    SYSTEM_PROMPT,
    TREATMENT_STRATEGY_TAXONOMY,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.shared.llm.client import (
    LLMClient,
    complete_json_for_agent,
    ensure_json_object,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError


class ClinicalPathwayArchitectAgent:
    AGENT_ID = "clinical_pathway_architect_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = ARCHITECT_VERSION

    def __init__(self, *, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def run(self, patient_state: PatientState) -> ClinicalPathwayFrame:
        payload = self._payload(
            stage="clinical_pathway_architecture",
            patient_state=patient_state,
        )
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=OUTPUT_SCHEMA,
            ),
            "clinical_pathway_architecture",
        )
        try:
            return build_frame(patient_state.case_id, data)
        except SchemaValidationError as first_error:
            correction_payload = {
                **payload,
                "stage": "clinical_pathway_architecture_schema_correction",
                "previous_response": data,
                "validation_error": str(first_error),
                "correction_instruction": (
                    "Return one complete replacement routes object. Correct the stated "
                    "structural or semantic contract error without adding unsupported "
                    "routes, services, agents, missing-information or review fields."
                ),
            }
            corrected = ensure_json_object(
                complete_json_for_agent(
                    self.llm_client,
                    agent_id=self.AGENT_ID,
                    system_prompt=(
                        SYSTEM_PROMPT
                        + "\n\nThe previous response failed strict validation. Return "
                        "one corrected complete routes object only."
                    ),
                    user_payload=correction_payload,
                    output_schema=OUTPUT_SCHEMA,
                ),
                "clinical_pathway_architecture_schema_correction",
            )
            try:
                return build_frame(patient_state.case_id, corrected)
            except SchemaValidationError as final_error:
                raise LLMResponseError(
                    "ClinicalPathwayArchitectAgent response remained invalid after "
                    f"one correction attempt: {final_error}"
                ) from final_error

    @staticmethod
    def _payload(*, stage: str, patient_state: PatientState) -> JsonDict:
        return {
            "stage": stage,
            "patient_state": patient_state.to_dict(),
            "treatment_strategy_taxonomy": TREATMENT_STRATEGY_TAXONOMY,
            "care_delivery_mode_taxonomy": CARE_DELIVERY_MODE_TAXONOMY,
            "route_plausibility_taxonomy": ROUTE_PLAUSIBILITY_TAXONOMY,
            "lifecycle_stage_taxonomy": LIFECYCLE_STAGE_TAXONOMY,
            "clinical_work_type_taxonomy": CLINICAL_WORK_TYPE_TAXONOMY,
            "required_output": REQUIRED_OUTPUT,
        }


__all__ = ["SYSTEM_PROMPT", "ClinicalPathwayArchitectAgent"]
