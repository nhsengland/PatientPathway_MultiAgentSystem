from __future__ import annotations

from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.pathway_architect.parser import build_frame
from pathway_agent.clinical_plan.domain.clinical_handoff import _minimum_care_level
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareDeliveryMode,
    CareNeedRequiredness,
)
from pathway_agent.clinical_plan.domain.patient.normalisation import (
    normalise_patient_input,
)
from tests.structured_llm_stub import StructuredLLMStub


def _frame(diagnosis: str):
    patient = normalise_patient_input(
        {
            "case_id": "phase1-route-contract",
            "clinical_information_input": {
                "clerking_information": {},
                "patient_information": {},
                "history_information": {},
                "examination_information": {},
                "preliminary_diagnosis": [diagnosis],
            },
        }
    )
    return ClinicalPathwayArchitectAgent(llm_client=StructuredLLMStub()).run(patient)


def test_route_delivery_mode_maps_to_resource_care_level() -> None:
    frame = _frame("Sepsis with shock confirmed in the emergency department")
    route = frame.leading_route()
    assert route.steps[0].care_delivery_mode == CareDeliveryMode.CRITICAL_CARE
    assert _minimum_care_level(route) == "critical_care"


def test_alternative_route_is_conditional_in_handoff_contract() -> None:
    frame = _frame("Confirmed displaced hip fracture")
    alternative = frame.routes[1]
    assert alternative.route_status.value == "conditional"
    assert alternative.activation_condition
    assert all(
        need.activation_condition for need in frame.route_needs(alternative.route_id)
    )


def test_route_ids_replace_shared_option_branching() -> None:
    frame = _frame("Confirmed displaced hip fracture")
    assert all(need.treatment_option_id == need.route_id for need in frame.care_needs)
    assert "option_common" not in str(frame.to_dict())


def test_frame_builder_deterministically_derives_metadata_and_conditions() -> None:
    raw = {
        "routes": [
            {
                "plausibility": "leading",
                "activation_condition": "",
                "primary_treatment_strategy": "operative",
                "route_narrative": "Proceed through preparation and treatment.",
                "expected_endpoint": "Treatment delivered and recovery reviewed.",
                "steps": [
                    {
                        "lifecycle_stage": "preparation",
                        "step_description": "Prepare for definitive treatment.",
                        "care_delivery_mode": "inpatient",
                        "care_needs": [
                            {
                                "clinical_purpose": "Establish treatment suitability.",
                                "capability_description": "Treatment suitability decision",
                                "work_type": "specialty_decision",
                                "supporting_patient_evidence": ["Patient evidence A"],
                                "activation_condition": "",
                            }
                        ],
                    },
                    {
                        "lifecycle_stage": "monitoring",
                        "step_description": "Review response after treatment.",
                        "care_delivery_mode": "community_or_long_term",
                        "care_needs": [
                            {
                                "clinical_purpose": "Detect patient-supported deterioration.",
                                "capability_description": "Triggered clinical reassessment",
                                "work_type": "clinical_assessment",
                                "supporting_patient_evidence": [
                                    "Patient evidence A",
                                    "Patient evidence B",
                                ],
                                "activation_condition": "If the patient's condition deteriorates.",
                            }
                        ],
                    },
                ],
            },
            {
                "plausibility": "plausible_alternative",
                "activation_condition": "If operative treatment is unsuitable.",
                "primary_treatment_strategy": "medical_conservative",
                "route_narrative": "Use conservative treatment when surgery is unsuitable.",
                "expected_endpoint": "Symptoms and function reviewed.",
                "steps": [
                    {
                        "lifecycle_stage": "delivery",
                        "step_description": "Deliver conservative treatment.",
                        "care_delivery_mode": "inpatient",
                        "care_needs": [
                            {
                                "clinical_purpose": "Provide conservative treatment.",
                                "capability_description": "Conservative treatment capability",
                                "work_type": "medicines_treatment",
                                "supporting_patient_evidence": ["Patient evidence C"],
                                "activation_condition": "",
                            }
                        ],
                    }
                ],
            },
        ]
    }

    first = build_frame("deterministic-case", raw)
    second = build_frame("deterministic-case", raw)

    assert first.to_dict() == second.to_dict()
    assert [route.route_id for route in first.routes] == ["route_001", "route_002"]
    assert first.routes[0].expected_care_delivery_sequence == [
        CareDeliveryMode.INPATIENT,
        CareDeliveryMode.COMMUNITY_OR_LONG_TERM,
    ]
    assert first.routes[0].supporting_patient_evidence == [
        "Patient evidence A",
        "Patient evidence B",
    ]
    conditional_need = first.routes[0].steps[1].care_needs[0]
    assert conditional_need.requiredness == CareNeedRequiredness.CONDITIONAL
    assert conditional_need.activation_condition == (
        "If the patient's condition deteriorates."
    )
    alternative_need = first.routes[1].steps[0].care_needs[0]
    assert alternative_need.requiredness == CareNeedRequiredness.CONDITIONAL
    assert alternative_need.activation_condition == (
        "If operative treatment is unsuitable."
    )
    assert (
        first.to_dict()["routes"][1]["steps"][0]["care_needs"][0][
            "activation_condition"
        ]
        == "If operative treatment is unsuitable."
    )
