from __future__ import annotations

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator, ValidationError

from pathway_agent.clinical_plan.agents.clinical_agent.agent import ClinicalAgent
from pathway_agent.clinical_plan.agents.clinical_agent.generation.output_schema import (
    ACTIVITY_DETAIL_CONTRACTS,
    build_output_schema,
)
from pathway_agent.clinical_plan.agents.clinical_agent.generation.parser import (
    parse_contribution,
)
from pathway_agent.clinical_plan.agents.clinical_agent.generation.prompt import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
)
from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.domain.patient.normalisation import (
    normalise_patient_input,
)
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceInvolvementStatus,
)
from pathway_agent.clinical_plan.domain.team_derivation import (
    derive_clinical_agent_team,
)
from pathway_agent.clinical_plan.domain.treatment.activity_builder import (
    activity_from_agent_output,
)
from pathway_agent.clinical_plan.domain.treatment.detail_families import (
    detail_family_for_activity,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import TreatmentActivityType
from pathway_agent.clinical_plan.infrastructure.cases import load_patient_case
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    load_default_clinical_registry,
)
from pathway_agent.shared.validation import LLMResponseError
from tests.structured_llm_stub import StructuredLLMStub


def _clinical_context(client: StructuredLLMStub):
    registry = load_default_clinical_registry()
    patient = normalise_patient_input(load_patient_case("clinical_data94.json"))
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    services = ServiceIdentificationAgent(
        registry=registry,
        llm_client=client,
    ).run(patient, frame)
    return registry, patient, frame, services


def _multi_route_clinical_context(client: StructuredLLMStub):
    registry = load_default_clinical_registry()
    patient = normalise_patient_input(
        {
            "case_id": "route-scoped-clinical-agent",
            "clinical_information_input": {
                "clerking_information": {},
                "patient_information": {},
                "history_information": {},
                "examination_information": {},
                "preliminary_diagnosis": ["Confirmed displaced hip fracture"],
            },
        }
    )
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    services = ServiceIdentificationAgent(
        registry=registry,
        llm_client=client,
    ).run(patient, frame)
    return registry, patient, frame, services


def _route_service_task(frame, services, *, route_index: int = 0):
    route = frame.routes[route_index]
    route_services = services.services_for_route(route.route_id)
    service = route_services[0]
    route_assignment = next(
        item for item in service.route_assignments if item.route_id == route.route_id
    )
    return route, service, route_assignment, route_services


def test_generation_contract_requires_unique_responsibilities_and_personnel() -> None:
    assert PROMPT_VERSION == "route-scoped-clinical-activity-generation-v14.0.1"
    assert "every responsibility_name must be unique" in SYSTEM_PROMPT
    assert "list each professional or staff role exactly once" in SYSTEM_PROMPT

    schema = build_output_schema(
        route_step_need_ids={"route_1": {"step_1": ["need_1"]}},
        allowed_activity_types=["clinical_assessment"],
    ).schema
    activity = schema["properties"]["activities"]["items"]["anyOf"][0]
    responsibilities = activity["properties"]["responsibilities"]
    personnel = responsibilities["items"]["properties"]["responsible_personnel"]

    assert "responsibility_name must be unique" in responsibilities["description"]
    assert "each role must appear exactly once" in personnel["description"]
    assert "uniqueItems" not in responsibilities
    assert "uniqueItems" not in personnel


def test_registry_profiles_are_static_complete_and_agent_specific() -> None:
    registry = load_default_clinical_registry()

    assert len(registry.agents()) == 175
    for definition in registry.agents():
        profile = definition.agent_profile()
        assert set(profile.to_dict()) == {
            "agent_name",
            "expertise_scope",
            "allowed_activity_types",
            "constraints",
        }
        assert profile.expertise_scope == definition.agent_expertise_scope
        assert profile.allowed_activity_types
        assert profile.constraints

    profiles = {
        definition.code: definition.agent_profile() for definition in registry.agents()
    }
    assert "rehabilitation" not in profiles["100"].allowed_activity_types
    assert "rehabilitation" not in profiles["110"].allowed_activity_types
    assert {
        "diagnostic_test",
        "medication_prescription",
        "procedure",
        "rehabilitation",
    }.isdisjoint(profiles["318"].allowed_activity_types)
    assert {
        "pain_management",
        "vte_prophylaxis",
        "fluid_nutrition_management",
        "rehabilitation",
    }.isdisjoint(profiles["320"].allowed_activity_types)
    assert "rehabilitation" not in profiles["340"].allowed_activity_types
    assert {
        "medication_review",
        "follow_up",
        "rehabilitation",
    }.isdisjoint(profiles["341"].allowed_activity_types)
    assert {
        "medication_administration",
        "nursing_monitoring",
        "rehabilitation",
        "discharge",
    }.isdisjoint(profiles["192"].allowed_activity_types)
    assert {
        "diagnostic_test",
        "diagnostic_result_review",
        "fluid_nutrition_management",
    }.isdisjoint(profiles["650"].allowed_activity_types)
    assert {
        "specialist_review",
        "medication_review",
        "rehabilitation",
        "consent_and_capacity",
    }.isdisjoint(profiles["950"].allowed_activity_types)


def test_clinical_agent_uses_one_route_assignment_and_activity_only_output() -> None:
    client = StructuredLLMStub()
    registry, patient, frame, services = _clinical_context(client)
    route, service, route_assignment, route_services = _route_service_task(
        frame, services
    )

    contribution = ClinicalAgent(
        definition=registry.require_agent_for_code(service.agent_code),
        llm_client=client,
    )._generate_activities_for_route(
        patient,
        route,
        service,
        route_assignment,
        route_services,
        registry,
    )

    call = next(
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "clinical_activity_generation"
    )
    payload = call["user_payload"]
    assert call["validation_retries"] == 0
    assert set(payload) == {
        "stage",
        "patient_context",
        "agent_profile",
        "assignments",
        "coordination_context",
    }
    assert set(payload["agent_profile"]) == {
        "agent_name",
        "expertise_scope",
        "allowed_activity_types",
        "constraints",
    }
    assert "participation_reason" not in str(payload)
    assert "accountable_need_ids" not in str(payload)
    assert "specialty_profile" not in str(payload)
    assert payload["coordination_context"]["route"]["route_id"] == route.route_id
    assert "pathway_frame" not in payload["coordination_context"]
    assert len(payload["assignments"][0]["route_assignments"]) == 1
    assert (
        payload["assignments"][0]["route_assignments"][0]["route_id"] == route.route_id
    )
    assert {
        item["route_assignments"][0]["route_id"]
        for item in payload["coordination_context"]["selected_services"]
    } == {route.route_id}
    assert set(call["output_schema"].schema["properties"]) == {"activities"}
    assert call["output_schema"].schema["properties"]["activities"]["minItems"] == 1
    Draft202012Validator.check_schema(call["output_schema"].schema)
    activity_branches = call["output_schema"].schema["properties"]["activities"][
        "items"
    ]["anyOf"]
    schema_pairs = {
        (
            mapping_branch["properties"]["route_id"]["enum"][0],
            mapping_branch["properties"]["step_id"]["enum"][0],
        )
        for activity_branch in activity_branches
        for mapping_branch in activity_branch["properties"]["pathway_mapping"]["anyOf"]
    }
    expected_pairs = {(route.route_id, step.step_id) for step in route.steps}
    assert schema_pairs == expected_pairs
    for branch in activity_branches:
        detail_properties = branch["properties"]["detail"]["properties"]
        assert "detail_type" not in detail_properties
        activity_types = branch["properties"]["activity_type"]["enum"]
        expected_family = detail_family_for_activity(
            TreatmentActivityType(activity_types[0])
        )
        assert set(detail_properties) == set(ACTIVITY_DETAIL_CONTRACTS[expected_family])
        assert all(
            detail_family_for_activity(TreatmentActivityType(value)) == expected_family
            for value in activity_types
        )

    public_output = contribution.to_dict()
    assert set(public_output) == {"agent_id", "activities"}
    assert public_output["agent_id"] == service.agent_code
    assert set(public_output["activities"][0]) == {
        "pathway_mapping",
        "activity_name",
        "activity_type",
        "clinical_rationale",
        "responsibilities",
        "clinical_timing",
        "delivery_requirements",
        "completion_and_safety",
        "detail",
    }
    assert public_output["activities"][0]["responsibilities"]
    assert "detail_type" not in public_output["activities"][0]["detail"]
    assert contribution.activities[0].responsible_agent_id == service.agent_code
    assert all(
        activity.pathway_mapping.route_id == route.route_id
        for activity in contribution.activities
    )
    assert all(
        activity.detail.detail_type
        == detail_family_for_activity(activity.activity_type)
        for activity in contribution.activities
    )


def test_activity_schema_binds_activity_type_to_detail_fields() -> None:
    schema = build_output_schema(
        route_step_need_ids={"route_1": {"step_1": ["need_1"]}},
        allowed_activity_types=["clinical_assessment", "clinical_monitoring"],
    ).schema
    validator = Draft202012Validator(schema)
    activity = {
        "pathway_mapping": {
            "route_id": "route_1",
            "step_id": "step_1",
            "care_need_ids": ["need_1"],
        },
        "activity_name": "Assess current clinical status",
        "activity_type": "clinical_assessment",
        "clinical_rationale": "Establish the current patient-specific state.",
        "responsibilities": [
            {
                "responsibility_name": "Complete and document the assessment.",
                "responsible_personnel": ["Acute Medicine Physician"],
            }
        ],
        "clinical_timing": {
            "urgency": "routine",
            "clinical_window": "During the current clinical review",
        },
        "delivery_requirements": {
            "clinical_setting": "inpatient_ward",
            "required_capabilities": [],
        },
        "completion_and_safety": {
            "completion_criteria": ["Assessment documented."],
            "monitoring": [],
            "escalation_criteria": [],
        },
        "detail": {
            "assessment_focus": ["Current patient-specific clinical state"],
            "expected_decision_or_output": "Document the assessment outcome.",
        },
    }

    validator.validate({"activities": [activity]})

    timing_schema = schema["properties"]["activities"]["items"]["anyOf"][0][
        "properties"
    ]["clinical_timing"]
    assert len(timing_schema["anyOf"]) == 2

    unspecified_timing = deepcopy(activity)
    unspecified_timing["clinical_timing"] = {
        "urgency": "unspecified",
        "clinical_window": "",
    }
    validator.validate({"activities": [unspecified_timing]})

    invalid_timings = [
        {
            "urgency": "routine",
            "clinical_window": "",
        },
        {
            "urgency": "flexible",
            "clinical_window": "   ",
        },
        {
            "urgency": "unspecified",
            "clinical_window": "During the current clinical review",
        },
    ]
    for invalid_timing in invalid_timings:
        invalid_activity = deepcopy(activity)
        invalid_activity["clinical_timing"] = invalid_timing
        with pytest.raises(ValidationError):
            validator.validate({"activities": [invalid_activity]})

    multiple_responsibilities = deepcopy(activity)
    multiple_responsibilities["responsibilities"].append(
        {
            "responsibility_name": "Communicate clinically significant findings.",
            "responsible_personnel": [
                "Acute Medicine Physician",
                "Registered Nurse",
            ],
        }
    )
    validator.validate({"activities": [multiple_responsibilities]})

    for obsolete_field in ("dependencies", "prerequisites"):
        obsolete_activity = deepcopy(activity)
        obsolete_activity[obsolete_field] = []
        with pytest.raises(ValidationError):
            validator.validate({"activities": [obsolete_activity]})

    obsolete_owner = deepcopy(activity)
    obsolete_owner["responsibilities"][0]["accountable_owner"] = {"agent_id": "326"}
    with pytest.raises(ValidationError):
        validator.validate({"activities": [obsolete_owner]})

    wrong_detail = deepcopy(activity)
    wrong_detail["detail"] = {
        "parameters": ["respiratory rate"],
        "frequency": "According to acuity",
        "duration": "Until clinically stable",
        "targets": ["Stable respiratory state"],
    }
    with pytest.raises(ValidationError):
        validator.validate({"activities": [wrong_detail]})

    redundant_discriminator = deepcopy(activity)
    redundant_discriminator["detail"]["detail_type"] = "assessment_review"
    with pytest.raises(ValidationError):
        validator.validate({"activities": [redundant_discriminator]})

    obsolete_timing_rationale = deepcopy(activity)
    obsolete_timing_rationale["clinical_timing"]["timing_rationale"] = (
        "Duplicate timing explanation."
    )
    with pytest.raises(ValidationError):
        validator.validate({"activities": [obsolete_timing_rationale]})


def test_monitoring_schema_owns_monitoring_content_once() -> None:
    schema = build_output_schema(
        route_step_need_ids={"route_1": {"step_1": ["need_1"]}},
        allowed_activity_types=["clinical_monitoring"],
    ).schema
    validator = Draft202012Validator(schema)
    activity = {
        "pathway_mapping": {
            "route_id": "route_1",
            "step_id": "step_1",
            "care_need_ids": ["need_1"],
        },
        "activity_name": "Monitor current clinical status",
        "activity_type": "clinical_monitoring",
        "clinical_rationale": "Detect clinically important deterioration.",
        "responsibilities": [
            {
                "responsibility_name": "Complete and document observations.",
                "responsible_personnel": ["Acute Medicine Physician"],
            }
        ],
        "clinical_timing": {
            "urgency": "urgent",
            "clinical_window": "During the acute inpatient phase",
        },
        "delivery_requirements": {
            "clinical_setting": "inpatient_ward",
            "required_capabilities": ["continuous_monitoring"],
        },
        "completion_and_safety": {
            "completion_criteria": ["Required observations documented."],
            "monitoring": [],
            "escalation_criteria": ["Clinical deterioration"],
        },
        "detail": {
            "parameters": ["Vital signs"],
            "frequency": "According to clinical acuity",
            "duration": "Until sustained clinical stability",
            "targets": ["Stable vital signs"],
        },
    }
    validator.validate({"activities": [activity]})

    duplicate_monitoring = deepcopy(activity)
    duplicate_monitoring["completion_and_safety"]["monitoring"] = [
        "Monitor vital signs"
    ]
    with pytest.raises(ValidationError):
        validator.validate({"activities": [duplicate_monitoring]})


@pytest.mark.parametrize("activity_type", list(TreatmentActivityType))
def test_every_activity_type_has_one_valid_detail_contract(
    activity_type: TreatmentActivityType,
) -> None:
    schema = build_output_schema(
        route_step_need_ids={"route_1": {"step_1": ["need_1"]}},
        allowed_activity_types=[activity_type.value],
    ).schema
    validator = Draft202012Validator(schema)
    detail_family = detail_family_for_activity(activity_type)
    detail = {
        field: ["Clinically relevant item"]
        if isinstance(example, list)
        else str(example)
        for field, example in ACTIVITY_DETAIL_CONTRACTS[detail_family].items()
    }
    activity = {
        "pathway_mapping": {
            "route_id": "route_1",
            "step_id": "step_1",
            "care_need_ids": ["need_1"],
        },
        "activity_name": f"Deliver {activity_type.value}",
        "activity_type": activity_type.value,
        "clinical_rationale": "Meet the patient-specific clinical need.",
        "responsibilities": [
            {
                "responsibility_name": "Complete and document the activity.",
                "responsible_personnel": ["Responsible Clinician"],
            }
        ],
        "clinical_timing": {
            "urgency": "unspecified",
            "clinical_window": "",
        },
        "delivery_requirements": {
            "clinical_setting": "unspecified_clinical_setting",
            "required_capabilities": [],
        },
        "completion_and_safety": {
            "completion_criteria": ["Activity completed and documented."],
            "monitoring": [],
            "escalation_criteria": [],
        },
        "detail": detail,
    }

    validator.validate({"activities": [activity]})
    assert len(schema["properties"]["activities"]["items"]["anyOf"]) == 1


@pytest.mark.parametrize(
    "invalid_output",
    [
        {"invalid_clinical_activity_once": True},
        {"invalid_clinical_timing_once": True},
    ],
)
def test_clinical_agent_parser_failure_does_not_retry_or_correct(
    invalid_output: dict[str, bool],
) -> None:
    client = StructuredLLMStub(**invalid_output)
    registry, patient, frame, services = _clinical_context(client)
    route, service, route_assignment, route_services = _route_service_task(
        frame, services
    )

    with pytest.raises(LLMResponseError):
        ClinicalAgent(
            definition=registry.require_agent_for_code(service.agent_code),
            llm_client=client,
        )._generate_activities_for_route(
            patient,
            route,
            service,
            route_assignment,
            route_services,
            registry,
        )

    clinical_calls = [
        call
        for call in client.calls
        if call["user_payload"]["stage"].startswith("clinical_activity")
    ]
    assert len(clinical_calls) == 1


def test_activity_parser_rejects_empty_responsibilities_without_repair() -> None:
    client = StructuredLLMStub()
    registry, patient, frame, services = _clinical_context(client)
    route, service, route_assignment, route_services = _route_service_task(
        frame, services
    )
    contribution = ClinicalAgent(
        definition=registry.require_agent_for_code(service.agent_code),
        llm_client=client,
    )._generate_activities_for_route(
        patient,
        route,
        service,
        route_assignment,
        route_services,
        registry,
    )
    raw = deepcopy(contribution.activities[0].to_dict())
    raw["responsibilities"] = []
    with pytest.raises(LLMResponseError, match="responsibilities"):
        activity_from_agent_output(
            raw,
            activity_id=f"{route.route_id}:{service.agent_code}:activity:test",
            sequence=1,
            expected_agent_id=service.agent_code,
            service=service,
            route_assignment=route_assignment,
            route=route,
            allowed_activity_types=set(
                registry.require_agent_for_code(
                    service.agent_code
                ).allowed_activity_types
            ),
        )


def test_clinical_agent_rejects_empty_contribution() -> None:
    client = StructuredLLMStub()
    registry, _, frame, services = _clinical_context(client)
    route, service, route_assignment, _ = _route_service_task(frame, services)
    definition = registry.require_agent_for_code(service.agent_code)

    with pytest.raises(LLMResponseError, match="at least one activity"):
        parse_contribution(
            {"activities": []},
            agent_id=definition.code,
            agent_profile=definition.agent_profile(),
            service=service,
            route_assignment=route_assignment,
            route=route,
        )


def test_clinical_agent_rejects_removed_no_scope_contract() -> None:
    client = StructuredLLMStub()
    registry, _, frame, services = _clinical_context(client)
    route, service, route_assignment, _ = _route_service_task(frame, services)
    definition = registry.require_agent_for_code(service.agent_code)

    with pytest.raises(LLMResponseError, match="invalid contribution fields"):
        parse_contribution(
            {
                "contribution_status": "no_in_scope_activity",
                "no_activity_reason": "The condition has not yet been met.",
                "activities": [],
            },
            agent_id=definition.code,
            agent_profile=definition.agent_profile(),
            service=service,
            route_assignment=route_assignment,
            route=route,
        )


def test_unspecified_timing_cannot_claim_a_window() -> None:
    client = StructuredLLMStub()
    registry, patient, frame, services = _clinical_context(client)
    route, service, route_assignment, route_services = _route_service_task(
        frame, services
    )
    contribution = ClinicalAgent(
        definition=registry.require_agent_for_code(service.agent_code),
        llm_client=client,
    )._generate_activities_for_route(
        patient,
        route,
        service,
        route_assignment,
        route_services,
        registry,
    )
    raw = deepcopy(contribution.activities[0].to_dict())
    raw["clinical_timing"]["clinical_window"] = "Within 24 hours"

    with pytest.raises(LLMResponseError, match="Unspecified ActivityTiming"):
        activity_from_agent_output(
            raw,
            activity_id=f"{route.route_id}:{service.agent_code}:activity:timing",
            sequence=1,
            expected_agent_id=service.agent_code,
            service=service,
            route_assignment=route_assignment,
            route=route,
            allowed_activity_types=set(
                registry.require_agent_for_code(
                    service.agent_code
                ).allowed_activity_types
            ),
        )


def test_every_route_service_pair_runs_independently_and_keeps_route_condition() -> (
    None
):
    client = StructuredLLMStub()
    registry, patient, frame, services = _multi_route_clinical_context(client)
    assert len(frame.routes) == 2
    expected_pairs = {
        (route.route_id, service.code)
        for route in frame.routes
        for service in services.services_for_route(route.route_id)
    }
    observed_pairs: set[tuple[str, str]] = set()

    team = derive_clinical_agent_team(patient.case_id, services, registry)
    for member in team.members:
        contribution = ClinicalAgent(
            definition=registry.require_agent_for_code(member.agent_id),
            llm_client=client,
        ).generate_activities(
            patient,
            member,
            team,
            services,
            frame,
            registry,
        )
        assert contribution.agent_id == member.agent_id
        for activity in contribution.activities:
            route = frame.route_by_id()[activity.pathway_mapping.route_id]
            observed_pairs.add(
                (activity.pathway_mapping.route_id, activity.responsible_service_code)
            )
            assert activity.activity_id.startswith(
                f"{route.route_id}:{member.agent_id}:activity:"
            )
            if route.activation_condition:
                assert activity.activation_condition == route.activation_condition
            else:
                assert (
                    activity.activation_condition == ""
                    and activity.activation_status.value == "active"
                )

    clinical_calls = [
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "clinical_activity_generation"
    ]
    assert observed_pairs == expected_pairs
    assert len(clinical_calls) == len(expected_pairs)
    assert all(
        len(call["user_payload"]["assignments"][0]["route_assignments"]) == 1
        for call in clinical_calls
    )


def test_clinical_agent_exposes_named_generation_and_peer_review_modes() -> None:
    assert hasattr(ClinicalAgent, "generate_activities")
    assert hasattr(ClinicalAgent, "peer_review")
    assert not hasattr(ClinicalAgent, "run")
    assert not hasattr(ClinicalAgent, "run_assigned_routes")


def test_conditional_service_activity_combines_route_and_local_conditions() -> None:
    client = StructuredLLMStub()
    registry, patient, frame, services = _multi_route_clinical_context(client)
    route = next(item for item in frame.routes if item.activation_condition)
    route_services = services.services_for_route(route.route_id)
    service = route_services[0]
    local_condition = "If a route-internal specialist review threshold is met."
    conditional_service = deepcopy(service)
    conditional_assignment = next(
        item
        for item in conditional_service.route_assignments
        if item.route_id == route.route_id
    )
    conditional_assignment.team_role = "core"
    for agent_assignment in conditional_assignment.agent_assignments:
        agent_assignment.team_role = "core"
    conditional_assignment.involvement_status = ServiceInvolvementStatus.CONDITIONAL
    conditional_assignment.activation_condition = local_condition
    conditional_route_services = [
        conditional_service if item.code == service.code else item
        for item in route_services
    ]
    contribution = ClinicalAgent(
        definition=registry.require_agent_for_code(service.agent_code),
        llm_client=client,
    )._generate_activities_for_route(
        patient,
        route,
        conditional_service,
        conditional_assignment,
        conditional_route_services,
        registry,
    )
    call = next(
        call
        for call in reversed(client.calls)
        if call["user_payload"]["stage"] == "clinical_activity_generation"
    )

    expected = f"{route.activation_condition}; within that route: {local_condition}"
    assert contribution.activities
    assert all(
        activity.activation_status.value == "conditional"
        and activity.activation_condition == expected
        for activity in contribution.activities
    )
    assert call["output_schema"].schema["properties"]["activities"]["minItems"] == 1
    assert "planning_mode" not in str(call["user_payload"])
    assert "activation_planning" not in str(call["user_payload"])
