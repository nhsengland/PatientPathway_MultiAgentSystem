from __future__ import annotations

import json
from pathlib import Path

import pytest

from pathway_agent import generate_treatment_plan
from pathway_agent.clinical_plan.agents._shared.activity_scope import (
    ROLE_ACTIVITY_CONTRACTS,
    SPECIALTY_ACTIVITY_CONTRACTS,
)
from pathway_agent.clinical_plan.agents._shared.specialty_profiles import (
    specialty_profile,
)
from pathway_agent.clinical_plan.agents.clinical_agent.parser import (
    _parse_domain_coverage,
)
from pathway_agent.clinical_plan.agents.clinical_agent.prompt import (
    SYSTEM_PROMPT as CLINICAL_PROMPT,
)
from pathway_agent.clinical_plan.agents.clinical_agent.validators import (
    _validate_accountable_need_activity_type_coverage,
    _validate_accountable_need_coverage,
    normalise_activity_dependencies,
    normalise_activity_sequence,
    validate_accountable_need_contracts,
)
from pathway_agent.clinical_plan.agents.pathway_architect.needs import (
    _normalise_expected_activity_types,
)
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    PATHWAY_DOMAIN_PACKS,
)
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    SYSTEM_PROMPT as ARCHITECT_PROMPT,
)
from pathway_agent.clinical_plan.agents.pathway_coverage_audit.prompt import (
    SYSTEM_PROMPT as AUDIT_PROMPT,
)
from pathway_agent.clinical_plan.agents.service_identification.parser import (
    _service_activation_condition,
)
from pathway_agent.clinical_plan.agents.service_identification.prompt import (
    SYSTEM_PROMPT as SERVICE_PROMPT,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    activity_covers_expected_type,
)
from pathway_agent.clinical_plan.domain.treatment.activity_builder import (
    activity_from_agent_output,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import TreatmentActivityType
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    load_default_clinical_registry,
)
from pathway_agent.runtime.errors import GraphExecutionError
from pathway_agent.shared.validation import SCHEMA_VERSION, LLMResponseError
from tests.structured_llm_stub import StructuredLLMStub

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("value", [None, 0, -1, True, "4", 4.0])
def test_invalid_activity_sequence_uses_response_order(value: object) -> None:
    proposal = {"sequence": value, "clinical_purpose": "Example"}

    assert normalise_activity_sequence(proposal, 3)["sequence"] == 3
    assert proposal["sequence"] == value


def test_valid_activity_sequence_is_preserved() -> None:
    proposal = {"sequence": 7}

    assert normalise_activity_sequence(proposal, 3) is proposal


def test_architect_free_text_activity_expectations_use_controlled_taxonomy() -> None:
    normalised = _normalise_expected_activity_types(
        [
            "history taking",
            "physical examination",
            "clinical documentation",
            "vital monitoring",
            "patient consent process",
        ],
        lifecycle_stage="assessment",
    )
    assert normalised == [
        TreatmentActivityType.CLINICAL_ASSESSMENT.value,
        TreatmentActivityType.CLINICAL_MONITORING.value,
        TreatmentActivityType.CONSENT_AND_CAPACITY.value,
    ]


def test_architect_resolves_generic_transition_activity_from_need_context() -> None:
    assert _normalise_expected_activity_types(
        [TreatmentActivityType.OTHER.value],
        lifecycle_stage="transition",
        capability_type="Follow-up arrangements",
        clinical_intent="Arrange the clinically indicated follow-up appointment.",
    ) == [TreatmentActivityType.FOLLOW_UP.value]


def test_architect_resolves_generic_discharge_activity_from_need_context() -> None:
    assert _normalise_expected_activity_types(
        [TreatmentActivityType.OTHER.value],
        lifecycle_stage="coordination",
        capability_type="Discharge communication",
        clinical_intent="Complete discharge handover to the next care setting.",
    ) == [TreatmentActivityType.DISCHARGE.value]
    assert _normalise_expected_activity_types(
        [TreatmentActivityType.OTHER.value],
        lifecycle_stage="coordination",
        capability_type="Community support arrangement",
        clinical_intent="Arrange community support for transition from hospital.",
    ) == [TreatmentActivityType.DISCHARGE.value]
    assert _normalise_expected_activity_types(
        ["care_coordination_activity"],
        lifecycle_stage="coordination",
        capability_type="Discharge coordination",
        clinical_intent="Coordinate discharge communication.",
    ) == [TreatmentActivityType.DISCHARGE.value]


def load_case(path: str) -> dict:
    example_to_clinical_data = {
        "surgical_case.json": "clinical_data1.json",
        "simple_medical_case.json": "clinical_data2.json",
        "critical_care_case.json": "clinical_data14.json",
        "diagnostic_uncertainty_case.json": "clinical_data12.json",
        "non_procedural_case.json": "clinical_data7.json",
        "discharge_focused_case.json": "clinical_data8.json",
        "multi_specialty_case.json": "clinical_data18.json",
    }
    requested = Path(path)
    source = (
        ROOT / "data/clinical_data" / example_to_clinical_data[requested.name]
        if requested.parts[:2] == ("data", "examples")
        else ROOT / requested
    )
    return json.loads(source.read_text())


def test_v7_prompts_have_separated_reasoning_responsibilities() -> None:
    assert SCHEMA_VERSION == "7.0.0"
    assert "do not select service codes" in ARCHITECT_PROMPT
    assert "pathway_domain_assessment" in ARCHITECT_PROMPT
    assert "exact accountable agents" in SERVICE_PROMPT
    assert "domain_coverage_assessment" in SERVICE_PROMPT
    assert "complete SERVICE-SCOPED" in CLINICAL_PROMPT
    assert "domain_coverage_assessment" in CLINICAL_PROMPT
    assert "single independent global reviewer" in AUDIT_PROMPT
    assert "patient-specific safety" in AUDIT_PROMPT


def test_service_activation_combines_distinct_conditional_need_triggers() -> None:
    condition = _service_activation_condition(["Trigger B", "Trigger A", "Trigger A"])

    assert condition == (
        "Activate when any covered care-need trigger is met: (Trigger A) OR (Trigger B)"
    )


def test_surgical_pipeline_uses_only_current_prompt_stages() -> None:
    client = StructuredLLMStub()
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    stages = [call["user_payload"]["stage"] for call in client.calls]
    assert stages[0:2] == [
        "clinical_pathway_architecture",
        "service_identification",
    ]
    assert "pathway_coverage_audit" in stages
    assert stages[-1] == "mdt_plan_integration"
    assert not {
        "mdt_builder",
        "service_coverage_review",
        "safety_validation",
    }.intersection(stages)
    assert result.final_validation.valid is True
    assert result.pathway_coverage_audit_history[-1].audit_status == "passed"


def test_architect_represents_every_activated_pathway_domain() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    expected = set(PATHWAY_DOMAIN_PACKS["emergency_surgical"])
    for module in result.pathway_frame.secondary_modules:
        expected.update(PATHWAY_DOMAIN_PACKS.get(module, []))
    returned = {
        item.domain_id for item in result.pathway_frame.pathway_domain_assessment
    }
    assert returned == expected
    assert result.pathway_frame.pathway_routes
    routed_need_ids = {
        need_id
        for route in result.pathway_frame.pathway_routes
        for need_id in route.care_need_ids
    }
    assert routed_need_ids == {
        need.need_id for need in result.pathway_frame.active_service_needs()
    }
    for need in result.pathway_frame.care_needs:
        assert need.domain_ids
        assert need.lifecycle_stage
        assert need.expected_activity_types
        assert need.accountable_owner_type


def test_architect_repairs_only_structural_reference_gaps() -> None:
    client = StructuredLLMStub(architect_reference_gaps_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    assert result.final_validation.valid
    assert any(
        phase.phase_id == "phase_99_model_omitted"
        for phase in result.pathway_frame.phases
    )
    expected_domains = set(PATHWAY_DOMAIN_PACKS["emergency_surgical"])
    returned_domains = {
        item.domain_id for item in result.pathway_frame.pathway_domain_assessment
    }
    assert expected_domains <= returned_domains
    assert not any(
        call["user_payload"]["stage"]
        == "clinical_pathway_architecture_schema_correction"
        for call in client.calls
    )


def test_architect_schema_correction_canonicalises_duplicate_route_ids() -> None:
    client = StructuredLLMStub(architect_schema_correction_duplicate_routes_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )

    route_ids = [route.route_id for route in result.pathway_frame.pathway_routes]

    assert result.final_validation.valid
    assert len(route_ids) == len(set(route_ids))
    assert any(route_id.endswith("_2") for route_id in route_ids)
    assert any(
        "unique technical IDs to duplicated pathway routes" in item
        for item in result.pathway_frame.clinician_review_items
    )
    assert any(
        call["user_payload"]["stage"]
        == "clinical_pathway_architecture_schema_correction"
        for call in client.calls
    )


def test_architect_schema_correction_breaks_dependency_cycles() -> None:
    client = StructuredLLMStub(architect_schema_correction_dependency_cycle_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )

    assert result.final_validation.valid
    assert result.semantic_validation.valid
    assert any(
        "removed cyclic care-need dependency edges" in item
        for item in result.pathway_frame.clinician_review_items
    )
    assert any(
        call["user_payload"]["stage"]
        == "clinical_pathway_architecture_schema_correction"
        for call in client.calls
    )


def test_architect_rejects_combined_anaesthesia_lifecycle_need_for_one_correction() -> (
    None
):
    client = StructuredLLMStub(combined_anaesthesia_need_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    required = {
        "anaesthesia_assessment": "preparation",
        "anaesthesia_delivery": "delivery",
        "post_anaesthetic_recovery": "recovery",
    }
    represented = {}
    for need in result.pathway_frame.care_needs:
        for domain_id in need.domain_ids:
            if domain_id in required:
                represented[domain_id] = need
    assert set(represented) == set(required)
    assert len({need.need_id for need in represented.values()}) == 3
    assert all(
        represented[domain_id].lifecycle_stage == lifecycle
        for domain_id, lifecycle in required.items()
    )
    assert any(
        call["user_payload"]["stage"]
        == "clinical_pathway_architecture_schema_correction"
        for call in client.calls
    )


def test_service_selection_assigns_exact_registry_agents_and_all_active_needs() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    registry = load_default_clinical_registry()
    contributors: dict[str, list[str]] = {}
    accountable: dict[str, list[str]] = {}
    for service in result.service_identification.selected_services:
        mapping = registry.require_service_mapping(
            service.code_system.value, service.service_code
        )
        legal = set(registry.mapped_agent_ids(mapping))
        for assignment in service.agent_assignments:
            assert assignment.agent_id in legal
            for need_id in assignment.owned_need_ids:
                contributors.setdefault(need_id, []).append(assignment.agent_id)
            for need_id in assignment.accountable_need_ids:
                accountable.setdefault(need_id, []).append(assignment.agent_id)
    active = {need.need_id for need in result.pathway_frame.active_service_needs()}
    assert set(contributors) == active
    assert set(accountable) == active
    assert all(len(value) == 1 for value in accountable.values())
    assert (
        sum(
            assignment.team_role == "lead"
            for service in result.service_identification.selected_services
            for assignment in service.agent_assignments
        )
        == 1
    )


def test_clinical_agents_cover_owned_needs_and_expected_activity_types() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    member_by_id = {item.agent_id: item for item in result.team.members}
    need_by_id = result.pathway_frame.care_need_by_id()
    for contribution in result.specialist_contributions:
        member = member_by_id[contribution.agent_id]
        assert {item.care_need_id for item in contribution.coverage_assessment} == set(
            member.owned_need_ids
        )
        assert contribution.domain_coverage_assessment
        for need_id in member.owned_need_ids:
            returned_types = {
                activity.activity_type.value
                for activity in contribution.recommended_activities
                if activity.care_need_id == need_id
            }
            if need_id in member.accountable_need_ids:
                assert returned_types.intersection(
                    need_by_id[need_id].expected_activity_types
                )
        for activity in contribution.recommended_activities:
            assert activity.domain_ids
            assert activity.semantic_scope_key
            assert activity.accountability_role
            assert activity.source_specificity


def test_clinical_agent_repairs_dependency_labels_and_corrects_omitted_accountable_work() -> (
    None
):
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    member = next(item for item in result.team.members if item.accountable_need_ids)
    contribution = next(
        item
        for item in result.specialist_contributions
        if item.agent_id == member.agent_id
    )
    activity = contribution.recommended_activities[0]
    known_need_id = next(iter(result.pathway_frame.care_need_by_id()))
    activity.dependencies = [known_need_id, "unresolved_model_dependency_label"]

    normalise_activity_dependencies(
        contribution.recommended_activities,
        known_need_ids=set(result.pathway_frame.care_need_by_id()),
    )

    assert activity.dependencies == [known_need_id]
    assert any(
        "removed unresolved care-need dependency labels" in item
        for item in activity.clinician_review_items
    )
    omitted_need_id = member.accountable_need_ids[0]
    with pytest.raises(LLMResponseError, match=omitted_need_id):
        _validate_accountable_need_coverage(
            member,
            [
                item
                for item in contribution.recommended_activities
                if item.care_need_id != omitted_need_id
            ],
        )


def test_clinical_agent_rejects_activity_types_outside_accountable_need_scope() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    member = next(
        item
        for item in result.team.members
        if item.agent_id == "histopathologist_agent"
    )
    contribution = next(
        item
        for item in result.specialist_contributions
        if item.agent_id == member.agent_id
    )
    for activity in contribution.recommended_activities:
        activity.activity_type = TreatmentActivityType.CLINICAL_ASSESSMENT
    need_by_id = result.pathway_frame.care_need_by_id()
    need_by_id["need_specimen"].expected_activity_types = ["laboratory_test"]

    with pytest.raises(LLMResponseError, match="need_specimen"):
        _validate_accountable_need_activity_type_coverage(
            member,
            contribution.recommended_activities,
            assigned_needs=need_by_id,
        )


def test_clinical_agent_reports_all_accountable_need_defects_together() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    member = next(
        item for item in result.team.members if item.agent_id == "general_surgeon_agent"
    )
    contribution = next(
        item
        for item in result.specialist_contributions
        if item.agent_id == member.agent_id
    )
    omitted_need_id = "need_antimicrobial"
    mismatched_need_id = "need_surgery"
    activities = [
        activity
        for activity in contribution.recommended_activities
        if activity.care_need_id != omitted_need_id
    ]
    for activity in activities:
        if activity.care_need_id == mismatched_need_id:
            activity.activity_type = TreatmentActivityType.NURSING_CARE

    with pytest.raises(LLMResponseError) as raised:
        validate_accountable_need_contracts(
            member,
            activities,
            assigned_needs=result.pathway_frame.care_need_by_id(),
        )

    assert omitted_need_id in str(raised.value)
    assert mismatched_need_id in str(raised.value)


def test_medication_administration_accepts_explicit_analgesia_delivery() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    activity = result.specialist_contributions[0].recommended_activities[0]
    activity.activity_type = TreatmentActivityType.PAIN_MANAGEMENT
    activity.activity_name = "Administer prescribed analgesia"
    activity.clinical_purpose = "Deliver prescribed analgesia and reassess pain"

    assert activity_covers_expected_type("medication_administration", [activity])


def test_typed_detail_reuses_common_fields_when_model_omits_duplicate_text() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    source = next(
        activity
        for contribution in result.specialist_contributions
        for activity in contribution.recommended_activities
        if activity.activity_type == TreatmentActivityType.SURGERY
    )
    raw = source.to_dict()
    raw["activity_detail"].pop("indication")
    raw["activity_detail"].pop("approach")
    rebuilt = activity_from_agent_output(
        raw,
        activity_id=source.activity_id,
        expected_agent_id=source.responsible_agent_id,
        allowed_services={source.responsible_service},
        assigned_needs={
            source.care_need_id: result.pathway_frame.care_need_by_id()[
                source.care_need_id
            ]
        },
        allowed_protocol_ids=set(),
    )
    assert rebuilt.activity_detail.indication == source.clinical_purpose
    assert "responsible procedural clinician" in rebuilt.activity_detail.approach


def test_patient_facing_activity_restores_omitted_participation_metadata() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    patient_facing = {
        TreatmentActivityType.SHARED_DECISION_MAKING,
        TreatmentActivityType.CONSENT_AND_CAPACITY,
        TreatmentActivityType.PATIENT_EDUCATION,
        TreatmentActivityType.SUPPORTED_SELF_MANAGEMENT,
    }
    source = next(
        activity
        for contribution in result.specialist_contributions
        for activity in contribution.recommended_activities
        if activity.activity_type in patient_facing
    )
    raw = source.to_dict()
    raw["patient_participation"] = []
    rebuilt = activity_from_agent_output(
        raw,
        activity_id=source.activity_id,
        expected_agent_id=source.responsible_agent_id,
        allowed_services={source.responsible_service},
        assigned_needs={
            source.care_need_id: result.pathway_frame.care_need_by_id()[
                source.care_need_id
            ]
        },
        allowed_protocol_ids=set(),
    )
    assert rebuilt.patient_participation
    assert any(
        "restored omitted patient-participation metadata" in item
        for item in rebuilt.clinician_review_items
    )


def test_unlinked_included_specialty_domain_becomes_information_missing() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    activities = result.specialist_contributions[0].recommended_activities
    assert len(activities) > 1
    coverage = _parse_domain_coverage(
        [
            {
                "domain_id": "zzzz_unmatched_domain",
                "coverage_status": "included",
                "activity_keys": [],
                "reason": "Model claimed coverage without a linked activity.",
            }
        ],
        mandatory_domains={"zzzz_unmatched_domain"},
        activity_id_by_key={},
        activities=activities,
    )
    assert coverage[0].coverage_status == "information_missing"
    assert coverage[0].activity_ids == []


def test_surgical_case_expected_services_and_conditional_imaging() -> None:
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"),
        llm_client=StructuredLLMStub(),
    )
    by_name = {
        service.service_name: service
        for service in result.service_identification.selected_services
    }
    assert {"General Surgery", "Anaesthetics", "Nursing", "Histopathology"} <= set(
        by_name
    )
    assert by_name["Radiology"].involvement_status.value == "conditional"
    assert by_name["Radiology"].activation_condition
    conditional_routes = [
        route
        for route in result.pathway_frame.pathway_routes
        if route.route_status.value == "conditional"
    ]
    assert conditional_routes
    assert any(
        route.route_type.value == "diagnostic_observation"
        and route.activation_condition == by_name["Radiology"].activation_condition
        for route in conditional_routes
    )
    assert "Dietetics" not in by_name
    assert "Medical Microbiology" not in by_name
    nursing_member = next(
        member for member in result.team.members if member.agent_id == "nurse_agent"
    )
    nursing_needs = {
        need.need_id
        for need in result.pathway_frame.active_service_needs()
        if need.accountable_owner_type == "Nursing"
    }
    assert nursing_needs
    assert nursing_needs <= set(nursing_member.accountable_need_ids)
    conditional_ids = {
        activity.activity_id
        for activity in result.final_plan.integrated_activities
        if activity.activation_status.value == "conditional"
    }
    active_path_ids = {
        activity_id
        for path in result.final_plan.treatment_paths
        if path.path_status == "active"
        for activity_id in path.activity_ids
    }
    assert not conditional_ids.intersection(active_path_ids)


def test_audit_performs_one_targeted_correction_then_passes() -> None:
    client = StructuredLLMStub(coverage_correction_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    assert [item.audit_status for item in result.pathway_coverage_audit_history] == [
        "correction_required",
        "passed",
    ]
    assert len(result.audit_correction_history) == 1
    assert result.audit_correction_history[0].target_stage == "clinical_agent"
    stages = [call["user_payload"]["stage"] for call in client.calls]
    assert stages.count("specialist_contribution_audit_correction") == 1
    assert stages.count("service_identification") == 1


def test_audit_correction_cannot_regress_prior_accountable_need_work() -> None:
    client = StructuredLLMStub(
        coverage_correction_once=True,
        audit_correction_regresses_need_once=True,
    )
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )

    assert result.final_validation.valid
    assert [item.audit_status for item in result.pathway_coverage_audit_history] == [
        "correction_required",
        "passed",
    ]
    lead = result.team.members[0]
    lead_contribution = next(
        item
        for item in result.specialist_contributions
        if item.agent_id == lead.agent_id
    )
    covered_need_ids = {
        activity.care_need_id for activity in lead_contribution.recommended_activities
    }
    assert set(lead.accountable_need_ids) <= covered_need_ids


def test_audit_stops_after_third_blocking_review() -> None:
    with pytest.raises(GraphExecutionError, match="after three audits"):
        generate_treatment_plan(
            load_case("data/examples/surgical_case.json"),
            llm_client=StructuredLLMStub(
                coverage_correction_once=True,
                coverage_unsafe_after_correction=True,
            ),
        )


def test_invalid_service_candidate_is_corrected_without_silent_code_repair() -> None:
    client = StructuredLLMStub(invalid_candidate_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    assert result.final_validation.valid
    stages = [call["user_payload"]["stage"] for call in client.calls]
    assert "service_identification_correction" in stages


def test_service_schema_correction_cannot_regress_prior_need_ownership() -> None:
    client = StructuredLLMStub(service_schema_correction_regresses_owner_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )

    active_need_ids = {
        need.need_id for need in result.pathway_frame.active_service_needs()
    }
    owned_need_ids = {
        need_id
        for service in result.service_identification.selected_services
        for assignment in service.agent_assignments
        for need_id in assignment.owned_need_ids
    }
    accountable: dict[str, list[str]] = {}
    for service in result.service_identification.selected_services:
        for assignment in service.agent_assignments:
            for need_id in assignment.accountable_need_ids:
                accountable.setdefault(need_id, []).append(assignment.agent_id)

    assert result.final_validation.valid
    assert active_need_ids <= owned_need_ids
    assert set(accountable) == active_need_ids
    assert all(len(owners) == 1 for owners in accountable.values())
    assert any(
        "non-regressive care-need ownership" in item
        for item in result.service_identification.clinician_review_items
    )
    assert any(
        call["user_payload"]["stage"] == "service_identification_correction"
        for call in client.calls
    )


def test_service_schema_correction_cannot_drop_prior_service_row() -> None:
    client = StructuredLLMStub(service_schema_correction_regresses_row_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )

    active_need_ids = {
        need.need_id for need in result.pathway_frame.active_service_needs()
    }
    covered_need_ids = {
        need_id
        for service in result.service_identification.selected_services
        for need_id in service.covers_need_ids
    }
    accountable_need_ids = {
        need_id
        for service in result.service_identification.selected_services
        for assignment in service.agent_assignments
        for need_id in assignment.accountable_need_ids
    }

    assert result.final_validation.valid
    assert active_need_ids == covered_need_ids == accountable_need_ids
    assert any(
        "non-regressive care-need ownership and service coverage" in item
        for item in result.service_identification.clinician_review_items
    )
    assert any(
        call["user_payload"]["stage"] == "service_identification_correction"
        for call in client.calls
    )


def test_service_involvement_is_derived_from_covered_care_needs() -> None:
    client = StructuredLLMStub(combined_involvement_status_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    assert result.final_validation.valid
    assert all(
        service.involvement_status.value in {"required", "conditional"}
        for service in result.service_identification.selected_services
    )
    assert not any(
        call["user_payload"]["stage"] == "service_identification_correction"
        for call in client.calls
    )


def test_uncovered_need_is_attached_to_explicitly_matching_selected_owner() -> None:
    client = StructuredLLMStub(omit_covered_need_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    assert result.final_validation.valid
    assert result.service_identification.coverage_gaps == []
    active_need_ids = {
        need.need_id for need in result.pathway_frame.active_service_needs()
    }
    covered_need_ids = {
        need_id
        for service in result.service_identification.selected_services
        for need_id in service.covers_need_ids
    }
    assert active_need_ids <= covered_need_ids


def test_multiple_omitted_service_rows_require_one_model_correction() -> None:
    client = StructuredLLMStub(omit_multiple_service_rows_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )

    active_need_ids = {
        need.need_id for need in result.pathway_frame.active_service_needs()
    }
    covered_need_ids = {
        need_id
        for service in result.service_identification.selected_services
        for need_id in service.covers_need_ids
    }
    accountable_need_ids = {
        need_id
        for service in result.service_identification.selected_services
        for assignment in service.agent_assignments
        for need_id in assignment.accountable_need_ids
    }

    assert result.final_validation.valid
    assert active_need_ids == covered_need_ids == accountable_need_ids
    assert any(
        call["user_payload"]["stage"] == "service_identification_correction"
        for call in client.calls
    )


def test_invalid_clinical_activity_is_corrected_once() -> None:
    client = StructuredLLMStub(invalid_clinical_activity_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    assert result.final_validation.valid
    assert any(
        call["user_payload"]["stage"] == "specialist_contribution_correction"
        for call in client.calls
    )


def test_schema_correction_preserves_previously_covered_accountable_needs() -> None:
    client = StructuredLLMStub(schema_correction_regresses_need_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )

    member = next(
        item for item in result.team.members if item.agent_id == "nurse_agent"
    )
    contribution = next(
        item
        for item in result.specialist_contributions
        if item.agent_id == member.agent_id
    )
    activity_need_ids = {
        activity.care_need_id for activity in contribution.recommended_activities
    }

    assert result.final_validation.valid
    assert set(member.accountable_need_ids) <= activity_need_ids
    assert any(
        call["user_payload"]["stage"] == "specialist_contribution_correction"
        and call["user_payload"]["selected_agent"]["agent_id"] == "nurse_agent"
        for call in client.calls
    )


def test_missing_local_activity_key_is_rebuilt_without_model_correction() -> None:
    client = StructuredLLMStub(missing_activity_key_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    assert result.final_validation.valid
    assert not any(
        call["user_payload"]["stage"] == "specialist_contribution_correction"
        for call in client.calls
    )


def test_out_of_profile_activity_type_uses_unambiguous_care_need_contract() -> None:
    client = StructuredLLMStub(cross_specialty_activity_type_once=True)
    result = generate_treatment_plan(
        load_case("data/examples/surgical_case.json"), llm_client=client
    )
    assert result.final_validation.valid
    nursing = next(
        contribution
        for contribution in result.specialist_contributions
        if contribution.agent_id == "nurse_agent"
    )
    allowed = set(SPECIALTY_ACTIVITY_CONTRACTS["Nursing"])
    assert all(
        activity.activity_type.value in allowed
        for activity in nursing.recommended_activities
    )
    assert not any(
        call["user_payload"]["stage"] == "specialist_contribution_correction"
        and call["user_payload"]["selected_agent"]["agent_id"] == "nurse_agent"
        for call in client.calls
    )


def test_non_pharmacological_treatment_requires_need_scoped_accountability() -> None:
    assert (
        TreatmentActivityType.NON_PHARMACOLOGICAL_TREATMENT.value
        in SPECIALTY_ACTIVITY_CONTRACTS["General Surgery"]
    )
    assert (
        TreatmentActivityType.NON_PHARMACOLOGICAL_TREATMENT.value
        in SPECIALTY_ACTIVITY_CONTRACTS["Nursing"]
    )
    assert (
        "must not absorb a medical, surgical or other specialty's decision"
        in " ".join(ARCHITECT_PROMPT.split())
    )


@pytest.mark.parametrize(
    ("owner_type", "agent_id"),
    [
        ("General Surgery", "general_surgeon_agent"),
        ("Anaesthetics", "anaesthetist_agent"),
        ("Nursing", "nurse_agent"),
        ("Histopathology", "histopathologist_agent"),
        ("General Pathology", "general_pathologist_agent"),
        ("Radiology", "diagnostic_radiologist_agent"),
    ],
)
def test_owner_and_specialty_activity_contracts_share_one_allowlist(
    owner_type: str,
    agent_id: str,
) -> None:
    definition = load_default_clinical_registry().require_agent(agent_id)
    profile = specialty_profile(definition)
    assert set(profile["allowed_activity_types"]) == set(
        SPECIALTY_ACTIVITY_CONTRACTS[owner_type]
    )


def test_every_active_registry_role_has_a_bounded_activity_contract() -> None:
    registry = load_default_clinical_registry()
    active_roles = {
        definition.clinical_role for definition in registry.active_agent_definitions()
    }
    assert active_roles == set(ROLE_ACTIVITY_CONTRACTS)
    all_types = {item.value for item in TreatmentActivityType}
    assert all(ROLE_ACTIVITY_CONTRACTS[role] for role in active_roles)
    assert all(set(ROLE_ACTIVITY_CONTRACTS[role]) <= all_types for role in active_roles)


@pytest.mark.parametrize(
    "name",
    [
        "surgical_case.json",
        "simple_medical_case.json",
        "critical_care_case.json",
        "diagnostic_uncertainty_case.json",
        "non_procedural_case.json",
        "discharge_focused_case.json",
        "multi_specialty_case.json",
    ],
)
def test_pathway_variants_run_with_dynamic_domain_packs(name: str) -> None:
    result = generate_treatment_plan(
        load_case(f"data/examples/{name}"), llm_client=StructuredLLMStub()
    )
    assert result.pathway_frame.pathway_domain_assessment
    assert result.service_identification.domain_coverage_assessment
    assert result.final_validation.valid
