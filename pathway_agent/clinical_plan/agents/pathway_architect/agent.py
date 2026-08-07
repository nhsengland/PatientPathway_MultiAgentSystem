"""Executable clinical pathway architect Agent."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.agents._shared.specialty_profiles import (
    specialty_profile,
)
from pathway_agent.clinical_plan.agents.pathway_architect.output_schema import (
    OUTPUT_SCHEMA,
    REQUIRED_OUTPUT,
)
from pathway_agent.clinical_plan.agents.pathway_architect.parser import (
    _parse_frame,
)
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    PATHWAY_DOMAIN_PACKS,
    PATHWAY_PACK_VERSION,
    PATHWAY_PROMPT_PACKS,
    SYSTEM_PROMPT,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    ClinicalPathwayFrame,
)
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.treatment.schemas import TreatmentActivityType
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
    load_default_clinical_registry,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    ensure_json_object,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError


class ClinicalPathwayArchitectAgent:
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "clinical-pathway-architect-v7.0.0"

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        registry: ClinicalRegistry | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.registry = registry or load_default_clinical_registry()

    def run(
        self,
        patient_state: PatientState,
        *,
        protocol_context: list[JsonDict] | None = None,
    ) -> ClinicalPathwayFrame:
        payload = self._payload(
            stage="clinical_pathway_architecture",
            patient_state=patient_state,
            protocol_context=protocol_context or [],
        )
        data = ensure_json_object(
            self.llm_client.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=OUTPUT_SCHEMA,
            ),
            "clinical_pathway_architecture",
        )
        try:
            return _parse_frame(
                patient_state.case_id,
                data,
                protocol_context or [],
                service_activity_contracts=self._service_activity_contracts(),
            )
        except (LLMResponseError, SchemaValidationError) as first_error:
            correction_payload = {
                **payload,
                "stage": "clinical_pathway_architecture_schema_correction",
                "previous_response": data,
                "validation_error": str(first_error),
                "correction_instruction": (
                    "Return one complete replacement frame. Correct the validation "
                    "error literally; ensure each retained option has option-specific "
                    "care needs and preserve documented conditional investigations."
                ),
            }
            corrected = ensure_json_object(
                self.llm_client.complete_json(
                    system_prompt=(
                        SYSTEM_PROMPT
                        + "\n\nThe previous frame failed strict schema validation. "
                        "Return one corrected complete frame only."
                    ),
                    user_payload=correction_payload,
                    output_schema=OUTPUT_SCHEMA,
                ),
                "clinical_pathway_architecture_schema_correction",
            )
            try:
                return _parse_frame(
                    patient_state.case_id,
                    corrected,
                    protocol_context or [],
                    service_activity_contracts=self._service_activity_contracts(),
                )
            except (LLMResponseError, SchemaValidationError) as final_error:
                raise LLMResponseError(
                    "ClinicalPathwayArchitectAgent response remained invalid after "
                    f"one correction attempt: {final_error}"
                ) from final_error

    def correct(
        self,
        patient_state: PatientState,
        previous_frame: ClinicalPathwayFrame,
        review: Any,
        *,
        protocol_context: list[JsonDict] | None = None,
    ) -> ClinicalPathwayFrame:
        payload = self._payload(
            stage="clinical_pathway_architecture_correction",
            patient_state=patient_state,
            protocol_context=protocol_context or [],
        )
        payload.update(
            {
                "previous_pathway_frame": previous_frame.to_dict(),
                "coverage_review": review.to_dict(),
                "correction_instruction": (
                    "Return one complete replacement frame. Correct clinically supported "
                    "omissions or overreach without deleting valid needs."
                ),
            }
        )
        data = ensure_json_object(
            self.llm_client.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=OUTPUT_SCHEMA,
            ),
            "clinical_pathway_architecture_correction",
        )
        return _parse_frame(
            patient_state.case_id,
            data,
            protocol_context or [],
            service_activity_contracts=self._service_activity_contracts(),
        )

    def _payload(
        self,
        *,
        stage: str,
        patient_state: PatientState,
        protocol_context: list[JsonDict],
    ) -> JsonDict:
        return {
            "stage": stage,
            "patient_state": patient_state.to_dict(),
            "pathway_prompt_packs": PATHWAY_PROMPT_PACKS,
            "pathway_domain_packs": PATHWAY_DOMAIN_PACKS,
            "activity_type_taxonomy": [item.value for item in TreatmentActivityType],
            "service_capability_catalog": sorted(self._service_activity_contracts()),
            "prompt_pack_versions": [PATHWAY_PACK_VERSION],
            "protocol_context": protocol_context,
            "required_output": REQUIRED_OUTPUT,
        }

    def _service_activity_contracts(self) -> dict[str, set[str]]:
        contracts: dict[str, set[str]] = {}
        for item in self.registry.service_catalog():
            service_contract = contracts.setdefault(str(item["service_name"]), set())
            for agent_id in item["mapped_agent_ids"]:
                definition = self.registry.require_agent(str(agent_id))
                service_contract.update(
                    specialty_profile(definition)["allowed_activity_types"]
                )
        return contracts


__all__ = [
    "PATHWAY_DOMAIN_PACKS",
    "SYSTEM_PROMPT",
    "ClinicalPathwayArchitectAgent",
]
