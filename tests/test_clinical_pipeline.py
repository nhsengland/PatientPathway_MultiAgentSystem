from __future__ import annotations

import pytest

from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.pathway_architect.output_schema import (
    REQUIRED_OUTPUT,
)
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import SYSTEM_PROMPT
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.output_schema import (
    SERVICE_REQUIRED_OUTPUT,
)
from pathway_agent.clinical_plan.agents.service_identification.prompt import (
    GROUP_SELECTION_PROMPT,
    SERVICE_SELECTION_PROMPT,
)
from pathway_agent.clinical_plan.domain.patient.normalisation import (
    normalise_patient_input,
)
from pathway_agent.clinical_plan.infrastructure.cases import load_patient_case
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    load_default_clinical_registry,
)
from pathway_agent.shared.validation import LLMResponseError
from tests.structured_llm_stub import StructuredLLMStub


class _UnexpectedGroupFieldOnceStub(StructuredLLMStub):
    def __init__(self) -> None:
        super().__init__()
        self.return_unexpected_field = True

    def _route_service_group_selection(self, payload):
        result = super()._route_service_group_selection(payload)
        if (
            self.return_unexpected_field
            and payload["stage"] == "route_service_group_selection"
        ):
            result["selected_groups"][0]["unexpected"] = "must be rejected"
            self.return_unexpected_field = False
        return result


class _NonObjectGroupOnceStub(StructuredLLMStub):
    def __init__(self) -> None:
        super().__init__()
        self.return_non_object = True

    def _route_service_group_selection(self, payload):
        if (
            self.return_non_object
            and payload["stage"] == "route_service_group_selection"
        ):
            self.return_non_object = False
            return []
        return super()._route_service_group_selection(payload)


class _SynthesisedArchitectEvidenceStub(StructuredLLMStub):
    def _route_first_pathway_architecture(self, payload):
        result = super()._route_first_pathway_architecture(payload)
        if payload["stage"] == "clinical_pathway_architecture":
            result["routes"][0]["steps"][0]["care_needs"][0][
                "supporting_patient_evidence"
            ] = [
                "The patient is alert and mildly uncomfortable, with heart rate "
                "96 beats/min and blood pressure 118/72 mmHg."
            ]
        return result


def _patient(name: str = "clinical_data1.json"):
    return normalise_patient_input(load_patient_case(name))


def _service_identification_for_age(age):
    patient = _patient()
    patient.patient_information = {
        **patient.patient_information,
        "age": age,
    }
    client = StructuredLLMStub()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    result = ServiceIdentificationAgent(
        registry=load_default_clinical_registry(), llm_client=client
    ).run(patient, frame)
    return client, result


def test_architect_receives_only_patient_and_general_route_taxonomies() -> None:
    client = StructuredLLMStub()
    ClinicalPathwayArchitectAgent(llm_client=client).run(_patient())

    payload = client.calls[0]["user_payload"]
    assert set(payload) == {
        "stage",
        "patient_state",
        "treatment_strategy_taxonomy",
        "care_delivery_mode_taxonomy",
        "route_plausibility_taxonomy",
        "lifecycle_stage_taxonomy",
        "clinical_work_type_taxonomy",
        "required_output",
    }
    assert "protocol_context" not in payload
    assert "pathway_prompt" not in str(payload).lower()
    assert "service_catalog" not in payload


def test_architect_returns_self_contained_route_first_frame() -> None:
    frame = ClinicalPathwayArchitectAgent(llm_client=StructuredLLMStub()).run(
        _patient()
    )

    assert len(frame.routes) == 1
    leading = frame.leading_route()
    assert leading.route_id == "route_001"
    assert leading.primary_treatment_strategy.value == "operative"
    assert all(need.route_id == leading.route_id for need in frame.care_needs)
    serialised = frame.to_dict()
    assert set(serialised) == {"routes", "schema_version"}
    assert "missing_information" not in serialised
    assert "clinician_review_items" not in serialised
    assert "pathway_domain_assessment" not in serialised


def test_architect_model_contract_contains_only_clinical_route_semantics() -> None:
    route = REQUIRED_OUTPUT["routes"][0]
    step = route["steps"][0]
    need = step["care_needs"][0]

    assert set(route) == {
        "plausibility",
        "activation_condition",
        "primary_treatment_strategy",
        "route_narrative",
        "expected_endpoint",
        "steps",
    }
    assert set(step) == {
        "lifecycle_stage",
        "step_description",
        "care_delivery_mode",
        "care_needs",
    }
    assert set(need) == {
        "clinical_purpose",
        "capability_description",
        "work_type",
        "supporting_patient_evidence",
        "activation_condition",
    }


def test_architect_committed_view_adds_only_correlation_ids() -> None:
    frame = ClinicalPathwayArchitectAgent(llm_client=StructuredLLMStub()).run(
        _patient()
    )
    compact = frame.to_dict()
    route = compact["routes"][0]
    step = route["steps"][0]
    need = step["care_needs"][0]

    assert set(route) == {
        "route_id",
        "plausibility",
        "activation_condition",
        "primary_treatment_strategy",
        "route_narrative",
        "expected_endpoint",
        "steps",
    }
    assert set(step) == {
        "step_id",
        "lifecycle_stage",
        "step_description",
        "care_delivery_mode",
        "care_needs",
    }
    assert set(need) == {
        "need_id",
        "clinical_purpose",
        "capability_description",
        "work_type",
        "supporting_patient_evidence",
        "activation_condition",
    }
    assert route["route_id"] == "route_001"
    assert step["step_id"] == "route_001_step_001"
    assert need["need_id"] == "route_001_step_001_need_001"
    assert "completion_criteria" not in str(compact)
    assert "dependencies" not in str(compact)
    assert "applicability" not in str(compact)


def test_architect_accepts_grounded_evidence_synthesised_from_patient_state() -> None:
    client = _SynthesisedArchitectEvidenceStub()

    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(_patient())

    assert frame.routes
    assert frame.care_needs[0].supporting_patient_evidence == [
        "The patient is alert and mildly uncomfortable, with heart rate "
        "96 beats/min and blood pressure 118/72 mmHg."
    ]
    assert [call["user_payload"]["stage"] for call in client.calls] == [
        "clinical_pathway_architecture",
    ]


def test_architect_prompt_forbids_service_selection_and_case_specific_rules() -> None:
    assert "Do not name services" in SYSTEM_PROMPT
    assert "complete, non-duplicative" in SYSTEM_PROMPT
    assert "not as future" in SYSTEM_PROMPT
    assert "route-level reasoning" in SYSTEM_PROMPT
    assert "may synthesise related facts" in SYSTEM_PROMPT
    assert "verbatim excerpt" not in SYSTEM_PROMPT
    assert "minimum sufficient" not in SYSTEM_PROMPT
    assert "stable unique IDs" not in SYSTEM_PROMPT
    assert "valid dependencies" not in SYSTEM_PROMPT
    assert "General Surgery" not in SYSTEM_PROMPT
    assert "Orthopaedics" not in SYSTEM_PROMPT


def test_service_prompts_are_route_wide_one_pass_and_case_agnostic() -> None:
    group_prompt = " ".join(GROUP_SELECTION_PROMPT.split())
    service_prompt = " ".join(SERVICE_SELECTION_PROMPT.split())
    assert "comprehensive, recall-first" in group_prompt
    assert "Missing a route-grounded group is more harmful" in group_prompt
    assert "complete route" in group_prompt
    assert "investigation_context" in group_prompt
    assert "authoritative for investigation status" in group_prompt
    assert "Silent discovery passes" in group_prompt
    assert "Core delivery" in group_prompt
    assert "Direct treatment support" in group_prompt
    assert "Recovery and transition" in group_prompt
    assert "Prospective investigations" in group_prompt
    assert "actually appears in the supplied input" in group_prompt
    assert "only implied conditional contribution allowed" in group_prompt
    assert "For every selected surgery or procedure" in group_prompt
    assert "unless the route explicitly rules out further assessment" in group_prompt
    assert "A risk factor, mild abnormality or general recovery goal" in group_prompt
    assert "Do not invent worsening, non-response" in group_prompt
    assert "every distinct prospective group-level contribution" in group_prompt
    assert "semicolon-separated sentence" in group_prompt
    assert "future object, purpose and route stage" in group_prompt
    assert "Do not preselect or enumerate service titles" in group_prompt
    assert "comprehensive, recall-first service discovery" in service_prompt
    assert "A false omission is more harmful" in service_prompt
    assert "every group selection_reason as a discovery checkpoint" in service_prompt
    assert "A valid prospective contribution must not be silently ignored" in (
        service_prompt
    )
    assert "For every treatment or procedure" in service_prompt
    assert "handle a directly generated specimen or test workflow" in service_prompt
    assert "even when no care need or current order" in service_prompt
    assert "select the matching general diagnostic or testing service" in service_prompt
    assert (
        "Do not require the group reason to have discovered it first" in service_prompt
    )
    assert "population-specific candidates" in service_prompt
    assert "Population match alone is insufficient" in service_prompt
    assert "Do not convert a symptom" in service_prompt
    assert "does not exclude a valid distinct population-specific" in service_prompt
    assert "exactly one candidate title directly names it" in service_prompt
    assert "Explicit Excludes clauses" in service_prompt
    assert "select that service as conditional rather than omit it" in service_prompt
    assert "Generic phrases such as" in service_prompt
    assert '"if rehabilitation is required"' in SERVICE_SELECTION_PROMPT
    assert "Work already ordered, sent or pending is required" in service_prompt
    assert "routine tests belong to the same scientific domain" in service_prompt
    assert "canonical Registry discipline responsible for completing it" in (
        service_prompt
    )
    assert "Routine acquisition, repeated monitoring" in service_prompt
    assert "review or interpretation in a care need" in service_prompt
    assert "restrict clinical management to that specialty only" in service_prompt
    assert "Every existing care need must appear" in service_prompt
    assert "all functions inside compound needs" in service_prompt
    assert "decision-making or prescribing versus administration" in service_prompt
    assert "Leadership, membership or proximity is insufficient" in service_prompt
    assert "critical = immediate threat to life, organ or limb" in service_prompt
    assert "urgent = time-sensitive work within the current episode" in service_prompt
    assert "not the limit of service discovery" in service_prompt
    assert "may use an empty supports_need_ids array" in service_prompt
    assert "Return each code exactly once" in service_prompt
    assert "strictly increasing numeric code" in service_prompt
    assert "accountable_need_ids" not in SERVICE_SELECTION_PROMPT
    assert "Do not force complete care-need coverage" not in service_prompt
    assert "does not obligate selection" not in service_prompt
    assert "No conditional trigger was created from generic risk" in service_prompt
    service_contract = SERVICE_REQUIRED_OUTPUT["selected_services"][0]
    assert "accountable_need_ids" not in service_contract
    assert "at most once" in service_contract["code"]
    assert "de-duplicated union" in service_contract["supports_need_ids"][0]
    combined = GROUP_SELECTION_PROMPT + SERVICE_SELECTION_PROMPT
    for forbidden in (
        "smallest",
        "minimal sufficient",
        "Do not automatically add",
        "Diagnostic Imaging",
        "Trauma and Orthopaedics",
        "Nursing",
        "X-ray",
        "812",
        "950",
    ):
        assert forbidden not in combined


def test_service_identification_processes_every_route_independently() -> None:
    client = StructuredLLMStub(multiple_treatment_paths=True)
    patient = _patient()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    result = ServiceIdentificationAgent(
        registry=load_default_clinical_registry(), llm_client=client
    ).run(patient, frame)

    assert {route.route_id for route in frame.routes} == {
        row["route_id"] for row in result.to_dict()["route_selections"]
    }
    for route in frame.routes:
        covered = {
            need_id
            for service in result.services_for_route(route.route_id)
            for assignment in service.route_assignments
            if assignment.route_id == route.route_id
            for need_id in assignment.supports_need_ids
        }
        assert covered <= set(route.care_need_ids)
    alternative_route_id = next(
        route.route_id
        for route in frame.routes
        if route.plausibility.value == "plausible_alternative"
    )
    assert all(
        assignment.involvement_status.value == "required"
        and assignment.activation_condition == ""
        for service in result.services_for_route(alternative_route_id)
        for assignment in service.route_assignments
        if assignment.route_id == alternative_route_id
    )

    group_calls = [
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "route_service_group_selection"
    ]
    service_calls = [
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "route_service_selection"
    ]
    assert len(group_calls) == len(frame.routes)
    assert len(service_calls) == len(frame.routes)
    assert {call["user_payload"]["route"]["route_id"] for call in service_calls} == {
        route.route_id for route in frame.routes
    }
    assert all(
        set(call["user_payload"])
        == {
            "stage",
            "patient_context",
            "route",
            "selected_groups",
            "candidate_services",
            "required_output",
        }
        for call in service_calls
    )
    assert all(
        set(call["user_payload"]["patient_context"])
        == {
            "case_id",
            "patient_information",
            "chief_complaint",
            "preliminary_diagnosis",
            "investigation_context",
        }
        for call in [*group_calls, *service_calls]
    )
    assert all(
        "service_comments" not in str(call["user_payload"]["group_catalog"])
        and "agent_expertise_scope" not in str(call["user_payload"]["group_catalog"])
        for call in group_calls
    )


def test_registry_has_seven_functional_groups_and_exact_code_agent_join() -> None:
    registry = load_default_clinical_registry()

    assert [group.group_id for group in registry.groups()] == [
        "G01",
        "G02",
        "G03",
        "G04",
        "G05",
        "G06",
        "G07",
    ]
    assert len(registry.services()) == len(registry.agents()) == 175
    assert sum(service.paediatric for service in registry.services()) == 44
    assert {service.code for service in registry.services()} == {
        agent.code for agent in registry.agents()
    }
    assert all(
        registry.require_agent_for_code(service.code).code == service.code
        for service in registry.services()
    )


@pytest.mark.parametrize(
    (
        "age",
        "paediatric_candidates_allowed",
        "eligible_title_count",
    ),
    [
        ("18 years", False, 131),
        ("4 years", True, 175),
        ("not recorded", True, 175),
    ],
)
def test_python_age_gate_filters_before_both_service_selection_stages(
    age,
    paediatric_candidates_allowed: bool,
    eligible_title_count: int,
) -> None:
    client, result = _service_identification_for_age(age)
    group_call = next(
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "route_service_group_selection"
    )
    service_call = next(
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "route_service_selection"
    )
    group_payload = group_call["user_payload"]
    service_payload = service_call["user_payload"]

    assert "population_gate" not in group_payload
    assert "population_gate" not in service_payload
    assert (
        sum(len(group["service_titles"]) for group in group_payload["group_catalog"])
        == eligible_title_count
    )
    assert all(
        set(group)
        == {
            "group_id",
            "group_name",
            "group_description",
            "service_titles",
        }
        for group in group_payload["group_catalog"]
    )
    assert all(
        set(item) == {"code", "title", "group_id", "service_comments"}
        for item in service_payload["candidate_services"]
    )
    paediatric_codes = {
        service.code
        for service in load_default_clinical_registry().services()
        if service.paediatric
    }
    has_paediatric_candidate = any(
        item["code"] in paediatric_codes
        for item in service_payload["candidate_services"]
    )
    assert has_paediatric_candidate is paediatric_candidates_allowed
    assert "service_comments" not in str(group_payload["group_catalog"])
    assert "agent_expertise_scope" not in str(group_payload["group_catalog"])
    assert all(
        item["group_id"]
        in {group["group_id"] for group in service_payload["selected_groups"]}
        for item in service_payload["candidate_services"]
    )
    assert all(
        service.agent_code == service.code for service in result.selected_services
    )


def test_unknown_service_candidate_fails_closed_without_retry() -> None:
    client = StructuredLLMStub(invalid_candidate_once=True)
    patient = _patient()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    with pytest.raises(LLMResponseError):
        ServiceIdentificationAgent(
            registry=load_default_clinical_registry(), llm_client=client
        ).run(patient, frame)
    service_stages = [
        call["user_payload"]["stage"]
        for call in client.calls
        if call["user_payload"]["stage"].startswith("route_service_")
    ]
    assert service_stages == [
        "route_service_group_selection",
        "route_service_selection",
    ]


@pytest.mark.parametrize(
    "client",
    [_UnexpectedGroupFieldOnceStub(), _NonObjectGroupOnceStub()],
)
def test_invalid_group_format_fails_closed_without_retry(client) -> None:
    patient = _patient()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    with pytest.raises((LLMResponseError, TypeError)):
        ServiceIdentificationAgent(
            registry=load_default_clinical_registry(), llm_client=client
        ).run(patient, frame)
    assert [
        call["user_payload"]["stage"]
        for call in client.calls
        if call["user_payload"]["stage"].startswith("route_service_")
    ] == [
        "route_service_group_selection",
    ]


def test_persistent_unknown_service_fails_closed() -> None:
    client = StructuredLLMStub(hallucinate_service=True)
    patient = _patient()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    with pytest.raises(LLMResponseError):
        ServiceIdentificationAgent(
            registry=load_default_clinical_registry(), llm_client=client
        ).run(patient, frame)
