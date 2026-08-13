from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from pathway_agent.clinical_plan.agents.clinical_agent.agent import ClinicalAgent
from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review import (
    build_mdt_review_snapshot,
    build_mdt_route_review_input,
    build_mdt_route_review_inputs,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import RoutePlausibility
from pathway_agent.clinical_plan.domain.patient.normalisation import (
    normalise_patient_input,
)
from pathway_agent.clinical_plan.domain.team_derivation import (
    derive_clinical_agent_team,
)
from pathway_agent.clinical_plan.infrastructure.cases import load_patient_case
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    load_default_clinical_registry,
)
from pathway_agent.shared.serialization import to_jsonable
from pathway_agent.shared.validation import SchemaValidationError
from tests.structured_llm_stub import StructuredLLMStub


@pytest.fixture(scope="module")
def generated_review_baseline():
    client = StructuredLLMStub()
    registry = load_default_clinical_registry()
    patient = normalise_patient_input(load_patient_case("clinical_data94.json"))
    pathway = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    services = ServiceIdentificationAgent(
        registry=registry,
        llm_client=client,
    ).run(patient, pathway)
    team = derive_clinical_agent_team(patient.case_id, services, registry)
    contributions = {
        member.agent_id: ClinicalAgent(
            definition=registry.require_agent_for_code(member.agent_id),
            llm_client=client,
        ).generate_activities(
            patient,
            member,
            team,
            services,
            pathway,
            registry,
        )
        for member in team.members
    }
    return patient, pathway, services, team, contributions


@pytest.fixture(scope="module")
def generated_multi_route_review_baseline():
    client = StructuredLLMStub(multiple_treatment_paths=True)
    registry = load_default_clinical_registry()
    patient = normalise_patient_input(load_patient_case("clinical_data1.json"))
    pathway = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    services = ServiceIdentificationAgent(
        registry=registry,
        llm_client=client,
    ).run(patient, pathway)
    team = derive_clinical_agent_team(patient.case_id, services, registry)
    contributions = {
        member.agent_id: ClinicalAgent(
            definition=registry.require_agent_for_code(member.agent_id),
            llm_client=client,
        ).generate_activities(
            patient,
            member,
            team,
            services,
            pathway,
            registry,
        )
        for member in team.members
    }
    snapshot = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        contributions,
    )
    assert len(snapshot.pathway_frame["routes"]) > 1
    return patient, pathway, services, team, contributions, snapshot


def test_snapshot_preserves_complete_review_baseline(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    snapshot = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        contributions,
    )
    payload = snapshot.to_dict()

    assert payload["snapshot_id"] == f"mdt-review-{payload['content_hash'][:20]}"
    assert len(payload["content_hash"]) == 64
    assert payload["snapshot_version"] == "1.1.0"
    assert payload["patient_state"] == patient.to_dict()
    assert payload["pathway_frame"] == pathway.to_dict()
    assert "route_group_selections" not in payload
    assert [item["code"] for item in payload["selected_services"]] == [
        item.code for item in services.selected_services
    ]
    assert [item["agent_id"] for item in payload["clinical_agents"]] == [
        member.agent_id for member in team.members
    ]
    assert [item["agent_id"] for item in payload["contributions"]] == [
        member.agent_id for member in team.members
    ]

    source_activity = next(iter(contributions.values())).activities[0]
    review_activity = next(
        activity
        for contribution in payload["contributions"]
        for activity in contribution["activities"]
        if activity["activity_id"] == source_activity.activity_id
    )
    assert set(review_activity) == {
        "activity_id",
        "pathway_mapping",
        "activity_name",
        "activity_type",
        "clinical_rationale",
        "responsibilities",
        "clinical_timing",
        "delivery_requirements",
        "dependencies",
        "completion_and_safety",
        "detail",
        "responsible_agent_id",
        "responsible_service_code",
        "responsible_service_name",
        "clinical_priority",
        "activation_status",
        "activation_condition",
        "sequence",
    }
    assert review_activity["clinical_timing"] == {
        "urgency": source_activity.timing.urgency,
        "clinical_window": source_activity.timing.clinical_window,
    }
    assert "duration" not in review_activity["clinical_timing"]
    assert review_activity["dependencies"] == to_jsonable(source_activity.dependencies)
    assert review_activity["completion_and_safety"] == to_jsonable(
        source_activity.completion_and_safety
    )
    json.dumps(payload, ensure_ascii=False)


def test_snapshot_identity_is_deterministic_and_data_is_deeply_immutable(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    first = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        contributions,
    )
    reversed_contributions = dict(reversed(list(contributions.items())))
    second = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        reversed_contributions,
    )

    assert second.snapshot_id == first.snapshot_id
    assert second.content_hash == first.content_hash
    assert second.to_dict() == first.to_dict()
    with pytest.raises(TypeError):
        first.patient_state["case_id"] = "changed"  # type: ignore[index]
    with pytest.raises(TypeError):
        first.pathway_frame["routes"][0]["route_id"] = "changed"  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        first.snapshot_id = "changed"  # type: ignore[misc]

    detached = first.to_dict()
    detached["patient_state"]["case_id"] = "changed"
    assert first.patient_state["case_id"] == patient.case_id


def test_single_route_review_input_is_a_non_owning_snapshot_view(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    snapshot = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        contributions,
    )
    source_payload = snapshot.to_dict()
    route_id = str(snapshot.pathway_frame["routes"][0]["route_id"])

    route_input = build_mdt_route_review_input(snapshot, route_id)
    all_route_inputs = build_mdt_route_review_inputs(snapshot)

    assert len(all_route_inputs) == 1
    assert all_route_inputs[0] == route_input
    assert route_input.source_snapshot is snapshot
    assert set(route_input.__slots__) == {
        "source_snapshot",
        "route_id",
        "input_version",
    }
    assert snapshot.to_dict() == source_payload

    payload = route_input.to_dict()
    assert payload["source_snapshot_id"] == snapshot.snapshot_id
    assert payload["source_snapshot_content_hash"] == snapshot.content_hash
    assert payload["case_id"] == snapshot.case_id
    assert payload["route_id"] == route_id
    assert payload["patient_state"] == source_payload["patient_state"]
    assert [
        route["route_id"] for route in payload["pathway_frame"]["routes"]
    ] == [route_id]

    payload["patient_state"]["case_id"] = "detached-change"
    assert snapshot.patient_state["case_id"] == snapshot.case_id


def test_multi_route_review_inputs_project_complete_independent_route_payloads(
    generated_multi_route_review_baseline,
) -> None:
    _, _, _, _, _, snapshot = generated_multi_route_review_baseline
    source_payload = snapshot.to_dict()
    route_inputs = build_mdt_route_review_inputs(snapshot)
    source_route_ids = tuple(
        str(route["route_id"]) for route in snapshot.pathway_frame["routes"]
    )

    assert tuple(item.route_id for item in route_inputs) == source_route_ids
    assert all(item.source_snapshot is snapshot for item in route_inputs)
    assert snapshot.to_dict() == source_payload

    projected_activity_ids: set[str] = set()
    for route_input in route_inputs:
        payload = route_input.to_dict()
        route_id = route_input.route_id
        assert set(payload) == {
            "source_snapshot_id",
            "source_snapshot_content_hash",
            "case_id",
            "route_id",
            "patient_state",
            "pathway_frame",
            "selected_services",
            "clinical_agents",
            "contributions",
            "input_version",
            "schema_version",
        }
        assert payload["patient_state"] == source_payload["patient_state"]
        assert [
            route["route_id"] for route in payload["pathway_frame"]["routes"]
        ] == [route_id]
        assert all(
            [assignment["route_id"] for assignment in service["route_assignments"]]
            == [route_id]
            for service in payload["selected_services"]
        )

        expected_service_codes = {
            service.code
            for service in snapshot.selected_services
            if any(
                assignment["route_id"] == route_id
                for assignment in service.route_assignments
            )
        }
        assert {
            service["code"] for service in payload["selected_services"]
        } == expected_service_codes

        expected_agent_service_codes: dict[str, set[str]] = {}
        for service in payload["selected_services"]:
            assignment = service["route_assignments"][0]
            for selected_agent in assignment["selected_agents"]:
                expected_agent_service_codes.setdefault(
                    selected_agent["agent_id"], set()
                ).add(service["code"])
        assert set(route_input.reviewer_agent_ids) == set(
            expected_agent_service_codes
        )
        assert [agent["rank"] for agent in payload["clinical_agents"]] == list(
            range(1, len(payload["clinical_agents"]) + 1)
        )
        for agent in payload["clinical_agents"]:
            assert set(agent["service_codes"]) == expected_agent_service_codes[
                agent["agent_id"]
            ]

        assert [
            contribution["agent_id"]
            for contribution in payload["contributions"]
        ] == [agent["agent_id"] for agent in payload["clinical_agents"]]
        route_activity_ids = {
            activity["activity_id"]
            for contribution in payload["contributions"]
            for activity in contribution["activities"]
        }
        assert all(
            activity["pathway_mapping"]["route_id"] == route_id
            for contribution in payload["contributions"]
            for activity in contribution["activities"]
        )
        assert not projected_activity_ids & route_activity_ids
        projected_activity_ids.update(route_activity_ids)
        json.dumps(payload, ensure_ascii=False)

    assert projected_activity_ids == {
        activity.activity_id
        for contribution in snapshot.contributions
        for activity in contribution.activities
    }


def test_route_review_input_rejects_cross_route_activity_dependencies(
    generated_multi_route_review_baseline,
) -> None:
    patient, pathway, services, team, contributions, _ = (
        generated_multi_route_review_baseline
    )
    changed_contributions = deepcopy(contributions)
    first_route_id = pathway.routes[0].route_id
    second_route_need_id = pathway.routes[1].care_need_ids[0]
    source_activity = next(
        activity
        for contribution in changed_contributions.values()
        for activity in contribution.activities
        if activity.pathway_mapping.route_id == first_route_id
    )
    source_activity.dependencies.care_need_ids = [second_route_need_id]
    snapshot = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        changed_contributions,
    )

    with pytest.raises(
        SchemaValidationError,
        match=f"dependencies outside route {first_route_id}",
    ):
        build_mdt_route_review_input(snapshot, first_route_id)


def test_route_review_input_rejects_an_unknown_route(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    snapshot = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        contributions,
    )

    with pytest.raises(SchemaValidationError, match="unknown route route_unknown"):
        build_mdt_route_review_input(snapshot, "route_unknown")


def test_snapshot_accepts_an_additional_activity_without_a_care_need_mapping(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    contributions_with_unmapped_activity = deepcopy(contributions)
    source_activity = next(
        activity
        for contribution in contributions_with_unmapped_activity.values()
        for activity in contribution.activities
    )
    source_activity.pathway_mapping.care_need_ids = []

    snapshot = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        contributions_with_unmapped_activity,
    )
    review_activity = next(
        activity
        for contribution in snapshot.to_dict()["contributions"]
        for activity in contribution["activities"]
        if activity["activity_id"] == source_activity.activity_id
    )

    assert review_activity["pathway_mapping"]["care_need_ids"] == []


def test_snapshot_preserves_activity_mapping_outside_service_supports_for_review(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    original_snapshot = build_mdt_review_snapshot(
        patient,
        pathway,
        services,
        team,
        contributions,
    )
    services_with_mapping_disagreement = deepcopy(services)
    contributions_with_mapping_disagreement = deepcopy(contributions)
    source_activity = next(
        activity
        for contribution in contributions_with_mapping_disagreement.values()
        for activity in contribution.activities
        if activity.pathway_mapping.care_need_ids
    )
    mapped_need_id = source_activity.pathway_mapping.care_need_ids[0]
    service = next(
        item
        for item in services_with_mapping_disagreement.selected_services
        if item.code == source_activity.responsible_service_code
    )
    assignment = next(
        item
        for item in service.route_assignments
        if item.route_id == source_activity.pathway_mapping.route_id
    )
    assignment.supports_need_ids.remove(mapped_need_id)
    for agent_assignment in assignment.agent_assignments:
        if mapped_need_id in agent_assignment.assigned_need_ids:
            agent_assignment.assigned_need_ids.remove(mapped_need_id)
        if mapped_need_id in agent_assignment.accountable_need_ids:
            agent_assignment.accountable_need_ids.remove(mapped_need_id)

    snapshot = build_mdt_review_snapshot(
        patient,
        pathway,
        services_with_mapping_disagreement,
        team,
        contributions_with_mapping_disagreement,
    )
    payload = snapshot.to_dict()
    frozen_service_assignment = next(
        assignment
        for service_payload in payload["selected_services"]
        if service_payload["code"] == source_activity.responsible_service_code
        for assignment in service_payload["route_assignments"]
        if assignment["route_id"] == source_activity.pathway_mapping.route_id
    )
    frozen_activity = next(
        activity
        for contribution in payload["contributions"]
        for activity in contribution["activities"]
        if activity["activity_id"] == source_activity.activity_id
    )

    assert mapped_need_id not in frozen_service_assignment["supports_need_ids"]
    assert mapped_need_id in frozen_activity["pathway_mapping"]["care_need_ids"]
    assert snapshot.content_hash != original_snapshot.content_hash

    review_input = build_mdt_route_review_input(
        snapshot,
        source_activity.pathway_mapping.route_id,
    )
    reviewer_id = review_input.reviewer_agent_ids[0]
    opinion = ClinicalAgent(
        definition=load_default_clinical_registry().require_agent_for_code(
            reviewer_id
        ),
        llm_client=StructuredLLMStub(),
    ).peer_review(review_input)
    assert opinion.snapshot_id == snapshot.snapshot_id
    assert opinion.snapshot_content_hash == snapshot.content_hash
    assert opinion.route_id == review_input.route_id


def test_snapshot_rejects_unknown_service_assignment_care_need_references(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    services_with_unknown_need = deepcopy(services)
    assignment = services_with_unknown_need.selected_services[0].route_assignments[0]
    unknown_need_id = "unknown_care_need"
    assignment.supports_need_ids.append(unknown_need_id)
    if unknown_need_id not in assignment.agent_assignments[0].assigned_need_ids:
        assignment.agent_assignments[0].assigned_need_ids.append(unknown_need_id)

    with pytest.raises(
        SchemaValidationError,
        match="references care needs outside route",
    ):
        build_mdt_review_snapshot(
            patient,
            pathway,
            services_with_unknown_need,
            team,
            contributions,
        )


def test_snapshot_rejects_activity_service_not_selected_for_its_route(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    pathway_with_unassigned_route = deepcopy(pathway)
    alternative_route = deepcopy(pathway_with_unassigned_route.routes[0])
    alternative_route.route_id = "route_unassigned"
    alternative_route.plausibility = RoutePlausibility.PLAUSIBLE_ALTERNATIVE
    alternative_route.activation_condition = "Use only for provenance validation."
    alternative_route.route_narrative += " Alternative provenance route."
    for step_index, step in enumerate(alternative_route.steps, start=1):
        step.step_id = f"route_unassigned_step_{step_index:03d}"
        for need_index, need in enumerate(step.care_needs, start=1):
            need.need_id = f"{step.step_id}_need_{need_index:03d}"
            need.route_id = alternative_route.route_id
            need.step_id = step.step_id
            need.capability_description += " Alternative route capability."
    pathway_with_unassigned_route.routes.append(alternative_route)

    contributions_with_wrong_route = deepcopy(contributions)
    source_activity = next(
        activity
        for contribution in contributions_with_wrong_route.values()
        for activity in contribution.activities
    )
    source_activity.pathway_mapping.route_id = alternative_route.route_id
    source_activity.pathway_mapping.step_id = alternative_route.steps[0].step_id
    source_activity.pathway_mapping.care_need_ids = []

    with pytest.raises(
        SchemaValidationError,
        match="outside its selected route route_unassigned",
    ):
        build_mdt_review_snapshot(
            patient,
            pathway_with_unassigned_route,
            services,
            team,
            contributions_with_wrong_route,
        )


def test_snapshot_requires_every_selected_agent_contribution(
    generated_review_baseline,
) -> None:
    patient, pathway, services, team, contributions = generated_review_baseline
    incomplete = dict(contributions)
    incomplete.pop(team.members[-1].agent_id)

    with pytest.raises(
        SchemaValidationError,
        match="exactly one completed contribution per selected agent",
    ):
        build_mdt_review_snapshot(
            patient,
            pathway,
            services,
            team,
            incomplete,
        )
