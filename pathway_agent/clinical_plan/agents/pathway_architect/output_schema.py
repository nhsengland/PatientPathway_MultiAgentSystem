"""Strict structured-output contract for the route-first Architect."""

from __future__ import annotations

from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareDeliveryMode,
    ClinicalWorkType,
    LifecycleStage,
    RoutePlausibility,
    TreatmentStrategy,
)
from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.llm.structured_outputs import (
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict

REQUIRED_OUTPUT: JsonDict = {
    "routes": [
        {
            "plausibility": "leading, plausible_alternative or contingency",
            "activation_condition": (
                "empty for leading; a specific patient-supported condition "
                "for every non-leading route"
            ),
            "primary_treatment_strategy": "one treatment strategy taxonomy value",
            "route_narrative": (
                "concise natural-language description of the route, why it is "
                "plausible and how it is expected to progress"
            ),
            "expected_endpoint": "expected treatment outcome or disposition",
            "steps": [
                {
                    "lifecycle_stage": "one lifecycle stage taxonomy value",
                    "step_description": "what this part of the route accomplishes",
                    "care_delivery_mode": "one care delivery mode taxonomy value",
                    "care_needs": [
                        {
                            "clinical_purpose": "why this capability is needed",
                            "capability_description": (
                                "one atomic clinical capability with one accountable "
                                "professional responsibility; do not join materially "
                                "different responsibilities"
                            ),
                            "work_type": "one clinical work type taxonomy value",
                            "supporting_patient_evidence": [
                                "concise patient-specific evidence grounded in one or "
                                "more supplied patient_state fields"
                            ],
                            "activation_condition": (
                                "empty unless this capability has a more specific "
                                "patient-supported trigger within the route"
                            ),
                        }
                    ],
                }
            ],
        }
    ]
}


def _build_output_schema() -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    properties["routes"]["minItems"] = 1
    route = properties["routes"]["items"]["properties"]
    route["plausibility"] = string_schema(
        enum=[item.value for item in RoutePlausibility]
    )
    route["primary_treatment_strategy"] = string_schema(
        enum=[item.value for item in TreatmentStrategy]
    )
    route["steps"]["minItems"] = 1

    step = route["steps"]["items"]["properties"]
    step["lifecycle_stage"] = string_schema(
        enum=[item.value for item in LifecycleStage]
    )
    step["care_delivery_mode"] = string_schema(
        enum=[item.value for item in CareDeliveryMode]
    )
    step["care_needs"]["minItems"] = 1

    need = step["care_needs"]["items"]["properties"]
    need["work_type"] = string_schema(
        "The primary clinical work type required by this atomic care need",
        enum=[item.value for item in ClinicalWorkType],
    )
    need["supporting_patient_evidence"]["minItems"] = 1
    return StrictJSONSchema(
        name="route_first_clinical_pathway_frame",
        description="Strict route-first output contract for ClinicalPathwayArchitectAgent",
        schema=schema,
    )


OUTPUT_SCHEMA = _build_output_schema()


__all__ = ["OUTPUT_SCHEMA", "REQUIRED_OUTPUT"]
