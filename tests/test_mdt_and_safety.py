from __future__ import annotations

import json
from pathlib import Path

from pathway_agent import generate_treatment_plan
from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.domain.patient.normalisation import (
    normalise_patient_input,
)
from pathway_agent.clinical_plan.domain.team_derivation import (
    derive_clinical_agent_team,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    load_default_clinical_registry,
)
from tests.structured_llm_stub import StructuredLLMStub

ROOT = Path(__file__).resolve().parents[1]


def test_team_is_derived_from_service_assignments_without_mdt_model_call() -> None:
    client = StructuredLLMStub()
    patient = normalise_patient_input(
        json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text())
    )
    registry = load_default_clinical_registry()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    services = ServiceIdentificationAgent(
        registry=registry,
        llm_client=client,
    ).run(patient, frame)
    team = derive_clinical_agent_team(patient.case_id, services, registry)

    assert "mdt_builder" not in {call["user_payload"]["stage"] for call in client.calls}
    assigned_agents = {
        service.agent_code for service in services.selected_services
    }
    assert {member.agent_id for member in team.members} == assigned_agents
    assert [member.rank for member in team.members] == list(
        range(1, len(team.members) + 1)
    )


def test_integrator_preserves_every_audited_activity_without_rewriting() -> None:
    result = generate_treatment_plan(
        json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text()),
        llm_client=StructuredLLMStub(),
    )
    candidate_by_id = {
        activity.activity_id: activity.to_dict()
        for contribution in result.specialist_contributions
        for activity in contribution.recommended_activities
    }
    integrated = {
        activity.activity_id: activity.to_dict()
        for activity in result.final_plan.integrated_activities
    }
    assert integrated == candidate_by_id
    assert result.final_validation.checks["no_unexplained_activity_loss"]


def test_final_narratives_are_grounded_in_integrated_activity_ids() -> None:
    result = generate_treatment_plan(
        json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text()),
        llm_client=StructuredLLMStub(),
    )
    activity_ids = {
        activity.activity_id for activity in result.final_plan.integrated_activities
    }
    for section in [
        result.final_plan.primary_treatment_plan,
        result.final_plan.monitoring_and_escalation,
        result.final_plan.post_treatment_or_follow_up_plan,
    ]:
        assert section
        for item in section:
            assert item["text"]
            assert set(item["source_activity_ids"]) <= activity_ids
    assert result.final_validation.checks["narratives_are_activity_grounded"]


def test_audit_retains_clinician_review_requirement_in_final_plan() -> None:
    result = generate_treatment_plan(
        json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text()),
        llm_client=StructuredLLMStub(),
    )
    audit_items = set(result.pathway_coverage_audit_history[-1].clinician_review_items)
    assert audit_items <= set(result.final_plan.clinician_review_items)
    assert result.final_validation.checks["audit_items_preserved"]
