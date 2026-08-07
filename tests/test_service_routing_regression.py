from __future__ import annotations

import json
from pathlib import Path

import pytest

from pathway_agent import generate_treatment_plan
from pathway_agent.clinical_plan.domain.pathway.policy import (
    eligible_service_candidates,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    load_default_clinical_registry,
)
from tests.structured_llm_stub import (
    StructuredLLMStub,
    _surgical_pathway_frame,
    _upgrade_frame,
)

ROOT = Path(__file__).resolve().parents[1]


def _catalog() -> list[dict]:
    return load_default_clinical_registry().service_catalog()


@pytest.mark.parametrize(
    ("capability", "expected_names"),
    [
        (
            "Respiratory Medicine specialist",
            {"Respiratory Medicine", "Respiratory Medicine Service"},
        ),
        ("Orthopaedic Surgery", {"Orthopaedic Service"}),
        ("Geriatrics", {"Geriatric Medicine", "Elderly Medicine Service"}),
        ("Ward nursing", {"Nursing"}),
    ],
)
def test_common_professional_wording_maps_conservatively(
    capability: str,
    expected_names: set[str],
) -> None:
    eligible, match_tier = eligible_service_candidates(_catalog(), capability)

    assert match_tier == "normalised_name_or_professional_alias"
    assert {str(item["service_name"]) for item in eligible} == expected_names


@pytest.mark.parametrize("capability", ["Pharmacy", "Clinical Pharmacy"])
def test_pharmacy_is_not_conflated_with_clinical_pharmacology(
    capability: str,
) -> None:
    eligible, match_tier = eligible_service_candidates(_catalog(), capability)

    assert eligible == []
    assert match_tier == "no_match"


def test_exact_service_name_keeps_only_canonical_equivalents() -> None:
    eligible, match_tier = eligible_service_candidates(_catalog(), "General Surgery")

    assert match_tier == "exact_name_or_canonical_equivalent"
    assert {str(item["candidate_id"]) for item in eligible} == {
        "MSC:100",
        "TFC:100",
    }


@pytest.mark.parametrize(
    "service_name",
    [
        "Emergency Medicine",
        "Acute Internal Medicine",
        "Cardiology",
        "Respiratory Medicine",
        "Infectious Diseases",
        "Neurology",
        "Geriatric Medicine",
        "Trauma and Orthopaedics",
        "Obstetrics",
        "Gynaecology",
        "Paediatrics",
        "Adult Mental Illness",
        "Intensive Care Medicine",
        "Nursing",
        "Radiology",
    ],
)
def test_core_emergency_specialties_have_exact_routable_services(
    service_name: str,
) -> None:
    eligible, match_tier = eligible_service_candidates(_catalog(), service_name)

    assert eligible
    assert match_tier == "exact_name_or_canonical_equivalent"


def test_missing_service_coverage_uses_one_model_correction_not_parser_invention() -> (
    None
):
    client = StructuredLLMStub(omit_covered_need_once=True)
    patient_input = json.loads(
        (ROOT / "data/clinical_data/clinical_data1.json").read_text()
    )

    result = generate_treatment_plan(patient_input, llm_client=client)

    assert result.final_validation.valid
    assert any(
        call["user_payload"]["stage"] == "service_identification_correction"
        for call in client.calls
    )


class OrthopaedicProcedureStub(StructuredLLMStub):
    """Return an operative fracture route with no tissue-removal evidence."""

    def _pathway_architecture(self, payload: dict) -> dict:
        frame = _upgrade_frame(_surgical_pathway_frame(False), payload)
        frame["care_needs"] = [
            need for need in frame["care_needs"] if need["need_id"] != "need_specimen"
        ]
        for need in frame["care_needs"]:
            if need["preferred_owner_type"] == "General Surgery":
                need["preferred_owner_type"] = "Trauma and Orthopaedics"
                need["accountable_owner_type"] = "Trauma and Orthopaedics"
        for domain in frame["pathway_domain_assessment"]:
            if domain["domain_id"] == "specimen_handling":
                domain["status"] = "not_applicable"
                domain["evidence_or_reason"] = (
                    "The proposed fixation does not establish a tissue specimen."
                )
                domain["care_need_ids"] = []
                domain["activation_condition"] = ""
        return frame


def test_orthopaedic_operation_does_not_gain_general_surgery_or_histopathology() -> (
    None
):
    patient_input = json.loads(
        (ROOT / "data/clinical_data/clinical_data18.json").read_text()
    )

    result = generate_treatment_plan(
        patient_input,
        llm_client=OrthopaedicProcedureStub(),
    )

    selected_names = {
        service.service_name
        for service in result.service_identification.selected_services
    }
    assert "Trauma and Orthopaedics" in selected_names
    assert "General Surgery" not in selected_names
    assert "Histopathology" not in selected_names
    assert not any(
        "histopath" in need.capability_type.casefold()
        for need in result.pathway_frame.care_needs
    )
