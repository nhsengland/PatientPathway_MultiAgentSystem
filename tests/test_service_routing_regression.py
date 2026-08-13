from __future__ import annotations

import pytest

from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.parser import (
    build_route_service_assignments,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareDeliveryMode,
    CareNeed,
    LifecycleStage,
    PathwayRoute,
    PathwayStep,
    RoutePlausibility,
    TreatmentStrategy,
)
from pathway_agent.clinical_plan.domain.patient.normalisation import (
    normalise_patient_input,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    load_default_clinical_registry,
)
from pathway_agent.shared.validation import LLMResponseError
from tests.structured_llm_stub import StructuredLLMStub


class _DifferentRouteLeadStub(StructuredLLMStub):
    """Exercise structurally valid routes whose lead specialties differ."""

    @staticmethod
    def _route_service_group_selection(payload):
        result = StructuredLLMStub._route_service_group_selection(payload)
        if payload["route"]["plausibility"] != "leading" and not any(
            row["group_id"] == "G02" for row in result["selected_groups"]
        ):
            result["selected_groups"].append(
                {
                    "group_id": "G02",
                    "selection_reason": (
                        "The conservative alternative requires a medical service."
                    ),
                }
            )
        return result

    def _route_service_identification(self, payload):
        route = payload["route"]
        if route["plausibility"] == "leading":
            return super()._route_service_identification(payload)
        candidate = next(
            item
            for item in payload["candidate_services"]
            if item["title"] == "Acute Internal Medicine"
        )
        need_ids = [
            need["need_id"] for step in route["steps"] for need in step["care_needs"]
        ]
        return {
            "route_id": route["route_id"],
            "selected_services": [
                {
                    "code": candidate["code"],
                    "title": candidate["title"],
                    "team_role": "lead",
                    "priority": "routine",
                    "involvement_status": "required",
                    "activation_condition": "",
                    "supports_need_ids": need_ids,
                    "responsibility": "Lead this complete alternative route.",
                    "selection_reason": (
                        "Acute Internal Medicine matches this conservative route."
                    ),
                }
            ],
        }


class _SharedNeedStub(StructuredLLMStub):
    """Let two services contribute to one need."""

    def _route_service_identification(self, payload):
        result = super()._route_service_identification(payload)
        services = result["selected_services"]
        if len(services) > 1:
            shared_need_id = services[0]["supports_need_ids"][0]
            supporting = services[1]
            supporting["supports_need_ids"] = [
                *supporting["supports_need_ids"],
                shared_need_id,
            ]
        return result


class _DuplicateServiceStub(StructuredLLMStub):
    """Return one code twice to prove the parser rejects rather than merges it."""

    def _route_service_identification(self, payload):
        result = super()._route_service_identification(payload)
        result["selected_services"].append(dict(result["selected_services"][0]))
        return result


class _PartialNeedMappingStub(StructuredLLMStub):
    """Leave one non-primary care need unmapped without parser invention."""

    def _route_service_identification(self, payload):
        result = super()._route_service_identification(payload)
        last_need_id = payload["route"]["steps"][-1]["care_needs"][-1]["need_id"]
        for service in result["selected_services"]:
            service["supports_need_ids"] = [
                need_id
                for need_id in service["supports_need_ids"]
                if need_id != last_need_id
            ]
        return result


class _RouteOnlyServiceStub(StructuredLLMStub):
    """Select one valid route-level service without forcing a care-need link."""

    @staticmethod
    def _route_service_group_selection(payload):
        result = StructuredLLMStub._route_service_group_selection(payload)
        if not any(row["group_id"] == "G05" for row in result["selected_groups"]):
            result["selected_groups"].append(
                {
                    "group_id": "G05",
                    "selection_reason": (
                        "Prospective assessment may require a distinct diagnostic "
                        "service contribution later in the complete route."
                    ),
                }
            )
        return result

    def _route_service_identification(self, payload):
        result = super()._route_service_identification(payload)
        candidate = next(
            item
            for item in payload["candidate_services"]
            if item["title"] == "Diagnostic Imaging"
        )
        result["selected_services"].append(
            {
                "code": candidate["code"],
                "title": candidate["title"],
                "team_role": "supporting",
                "priority": "routine",
                "involvement_status": "conditional",
                "activation_condition": (
                    "If future diagnostic reassessment is needed."
                ),
                "supports_need_ids": [],
                "responsibility": "Provide prospective route-level diagnostic support.",
                "selection_reason": (
                    "The complete route supports a future diagnostic contribution "
                    "without an exact existing care-need mapping."
                ),
            }
        )
        return result


def _generate_core(preliminary_diagnosis: str):
    patient = normalise_patient_input(
        {
            "case_id": "routing-regression",
            "note_subject": "Emergency post-diagnosis plan",
            "note_type": "Emergency Department",
            "clinical_information_input": {
                "clerking_information": {},
                "patient_information": {},
                "chief_complaint": preliminary_diagnosis,
                "history_information": {},
                "examination_information": {},
                "preliminary_diagnosis": [preliminary_diagnosis],
            },
        }
    )
    client = StructuredLLMStub()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    services = ServiceIdentificationAgent(
        registry=load_default_clinical_registry(), llm_client=client
    ).run(patient, frame)
    return frame, services


def _conservative_fracture_route() -> PathwayRoute:
    route_id = "route_001"
    step_id = f"{route_id}_step_001"
    stage = LifecycleStage.DELIVERY
    return PathwayRoute(
        route_id=route_id,
        plausibility=RoutePlausibility.LEADING,
        activation_condition="",
        primary_treatment_strategy=TreatmentStrategy.MEDICAL_CONSERVATIVE,
        route_narrative="Deliver non-operative fracture management.",
        expected_endpoint="Symptoms controlled and ongoing care arranged.",
        steps=[
            PathwayStep(
                step_id=step_id,
                lifecycle_stage=stage,
                step_description="Decide and deliver non-operative treatment.",
                care_delivery_mode=CareDeliveryMode.INPATIENT,
                care_needs=[
                    CareNeed(
                        need_id=f"{step_id}_need_001",
                        clinical_purpose="Establish the non-operative fracture plan.",
                        capability_description=(
                            "Orthopaedic decision on non-operative fracture management."
                        ),
                        work_type="specialty_decision",
                        supporting_patient_evidence=["Confirmed displaced hip fracture."],
                        activation_condition="",
                        route_id=route_id,
                        step_id=step_id,
                        lifecycle_stage=stage,
                    ),
                    CareNeed(
                        need_id=f"{step_id}_need_002",
                        clinical_purpose="Control fracture-related pain.",
                        capability_description=(
                            "Prescribe and review non-operative symptom treatment."
                        ),
                        work_type="medicines_treatment",
                        supporting_patient_evidence=["Severe fracture-related pain."],
                        activation_condition="",
                        route_id=route_id,
                        step_id=step_id,
                        lifecycle_stage=stage,
                    ),
                ],
            )
        ],
    )


def _conservative_fracture_service_output(route: PathwayRoute) -> dict:
    decision_need_id, medicines_need_id = route.care_need_ids
    return {
        "route_id": route.route_id,
        "selected_services": [
            {
                "code": "110",
                "title": "Trauma and Orthopaedics",
                "team_role": "lead",
                "priority": "urgent",
                "involvement_status": "required",
                "activation_condition": "",
                "supports_need_ids": [decision_need_id],
                "responsibility": "Lead non-operative fracture management.",
                "selection_reason": (
                    "The service owns the fracture treatment decision."
                ),
            },
            {
                "code": "326",
                "title": "Acute Internal Medicine",
                "team_role": "core",
                "priority": "urgent",
                "involvement_status": "required",
                "activation_condition": "",
                "supports_need_ids": [medicines_need_id],
                "responsibility": "Prescribe and review symptom treatment.",
                "selection_reason": (
                    "The service contributes the route's medicines treatment."
                ),
            },
        ],
    }


def test_fracture_routes_to_trauma_and_orthopaedics_not_general_surgery() -> None:
    frame, services = _generate_core(
        "Displaced proximal femoral fracture confirmed after emergency assessment."
    )

    assert len(frame.routes) == 2
    names = {service.service_name for service in services.selected_services}
    assert "Trauma and Orthopaedics" in names
    assert "General Surgery" not in names
    orthopaedic = next(
        service
        for service in services.selected_services
        if service.title == "Trauma and Orthopaedics"
    )
    assert orthopaedic.agent_code == orthopaedic.code == "110"


def test_changing_input_changes_service_mapping_without_changing_taxonomy() -> None:
    fracture_frame, fracture_services = _generate_core(
        "Closed ankle fracture confirmed in the emergency department."
    )
    medical_frame, medical_services = _generate_core(
        "Cellulitis confirmed in the emergency department."
    )

    assert (
        fracture_frame.leading_route().primary_treatment_strategy.value == "operative"
    )
    assert (
        medical_frame.leading_route().primary_treatment_strategy.value
        == "medical_conservative"
    )
    assert "Trauma and Orthopaedics" in {
        item.service_name for item in fracture_services.selected_services
    }
    assert "Acute Internal Medicine" in {
        item.service_name for item in medical_services.selected_services
    }


def test_observation_route_can_use_assessment_as_primary_capability_fallback() -> None:
    frame, services = _generate_core(
        "Confirmed condition with diagnostic uncertainty requiring observation."
    )

    assert frame.leading_route().primary_treatment_strategy.value == (
        "medical_conservative"
    )
    lead_services = [
        service
        for service in services.services_for_route(frame.leading_route().route_id)
        for assignment in service.route_assignments
        if assignment.route_id == frame.leading_route().route_id
        and assignment.team_role == "lead"
    ]
    assert [service.service_name for service in lead_services] == [
        "Acute Internal Medicine"
    ]


def test_architect_output_never_contains_service_or_agent_identity() -> None:
    frame, _ = _generate_core(
        "Displaced wrist fracture confirmed in the emergency department."
    )
    output = str(frame.to_dict())
    assert "MSC:" not in output
    assert "TFC:" not in output
    assert "_agent" not in output
    assert "General Surgery" not in output
    assert "Trauma and Orthopaedics" not in output


def test_each_route_can_have_a_different_lead_service() -> None:
    patient = normalise_patient_input(
        {
            "case_id": "different-route-leads",
            "clinical_information_input": {
                "clerking_information": {},
                "patient_information": {},
                "history_information": {},
                "examination_information": {},
                "preliminary_diagnosis": ["Confirmed displaced hip fracture"],
            },
        }
    )
    client = _DifferentRouteLeadStub()
    registry = load_default_clinical_registry()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    services = ServiceIdentificationAgent(
        registry=registry,
        llm_client=client,
    ).run(patient, frame)

    leads_by_route = {
        route.route_id: {
            assignment.agent_id
            for service in services.services_for_route(route.route_id)
            for route_assignment in service.route_assignments
            if route_assignment.route_id == route.route_id
            for assignment in route_assignment.agent_assignments
            if assignment.team_role == "lead"
        }
        for route in frame.routes
    }
    assert all(len(leads) == 1 for leads in leads_by_route.values())
    assert len(set.union(*leads_by_route.values())) == 2

    assert all(
        next(
            assignment
            for service in services.services_for_route(route.route_id)
            for assignment in service.route_assignments
            if assignment.route_id == route.route_id
            and assignment.team_role == "lead"
        ).involvement_status.value
        == "required"
        for route in frame.routes
    )


def test_one_need_can_have_multiple_service_contributors() -> None:
    patient = normalise_patient_input(
        {
            "case_id": "shared-service-support",
            "clinical_information_input": {
                "clerking_information": {},
                "patient_information": {},
                "history_information": {},
                "examination_information": {},
                "preliminary_diagnosis": ["Confirmed displaced hip fracture"],
            },
        }
    )
    client = _SharedNeedStub()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    services = ServiceIdentificationAgent(
        registry=load_default_clinical_registry(), llm_client=client
    ).run(patient, frame)
    leading = frame.leading_route()
    shared_need_id = leading.care_need_ids[0]

    contributors = [
        assignment
        for service in services.services_for_route(leading.route_id)
        for assignment in service.route_assignments
        if shared_need_id in assignment.supports_need_ids
    ]
    assert len(contributors) == 2


def test_duplicate_service_code_fails_closed_without_parser_merge() -> None:
    patient = normalise_patient_input(
        {
            "case_id": "duplicate-service-code",
            "clinical_information_input": {
                "clerking_information": {},
                "patient_information": {},
                "history_information": {},
                "examination_information": {},
                "preliminary_diagnosis": ["Confirmed displaced hip fracture"],
            },
        }
    )
    client = _DuplicateServiceStub()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)

    with pytest.raises(
        LLMResponseError, match="all route responsibilities consolidated"
    ):
        ServiceIdentificationAgent(
            registry=load_default_clinical_registry(), llm_client=client
        ).run(patient, frame)


def test_unmapped_non_primary_need_does_not_trigger_parser_completion() -> None:
    patient = normalise_patient_input(
        {
            "case_id": "partial-need-mapping",
            "clinical_information_input": {
                "clerking_information": {},
                "patient_information": {},
                "history_information": {},
                "examination_information": {},
                "preliminary_diagnosis": ["Confirmed displaced hip fracture"],
            },
        }
    )
    client = _PartialNeedMappingStub()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)
    result = ServiceIdentificationAgent(
        registry=load_default_clinical_registry(), llm_client=client
    ).run(patient, frame)
    route = frame.leading_route()
    omitted_need_id = route.steps[-1].care_needs[-1].need_id
    mapped_need_ids = {
        need_id
        for service in result.services_for_route(route.route_id)
        for assignment in service.route_assignments
        for need_id in assignment.supports_need_ids
    }

    assert omitted_need_id not in mapped_need_ids


def test_route_wide_service_can_be_selected_without_forced_need_mapping() -> None:
    patient = normalise_patient_input(
        {
            "case_id": "route-only-service",
            "clinical_information_input": {
                "clerking_information": {},
                "patient_information": {"age": "82 years"},
                "history_information": {},
                "examination_information": {},
                "preliminary_diagnosis": ["Confirmed displaced hip fracture"],
            },
        }
    )
    client = _RouteOnlyServiceStub()
    frame = ClinicalPathwayArchitectAgent(llm_client=client).run(patient)

    services = ServiceIdentificationAgent(
        registry=load_default_clinical_registry(), llm_client=client
    ).run(patient, frame)

    diagnostic = next(item for item in services.selected_services if item.code == "812")
    assert diagnostic.agent_code == "812"
    assert all(
        not assignment.supports_need_ids
        and not assignment.agent_assignments[0].assigned_need_ids
        for assignment in diagnostic.route_assignments
    )


def test_conservative_route_lead_can_own_decision_while_another_service_owns_medicines() -> None:
    registry = load_default_clinical_registry()
    route = _conservative_fracture_route()
    catalog = [
        registry.require_service(code).to_dict() for code in ("110", "326")
    ]

    services = build_route_service_assignments(
        _conservative_fracture_service_output(route),
        catalog=catalog,
        route=route,
        registry=registry,
        selected_group_ids={"G01", "G02"},
    )

    lead = next(
        service
        for service in services
        if service.route_assignments[0].team_role == "lead"
    )
    assert lead.code == "110"
    assert lead.route_assignments[0].supports_need_ids == [route.care_need_ids[0]]


def test_lead_service_must_support_at_least_one_route_need() -> None:
    registry = load_default_clinical_registry()
    route = _conservative_fracture_route()
    output = _conservative_fracture_service_output(route)
    output["selected_services"][0]["supports_need_ids"] = []
    catalog = [
        registry.require_service(code).to_dict() for code in ("110", "326")
    ]

    with pytest.raises(
        LLMResponseError,
        match="lead service must support at least one route care need",
    ):
        build_route_service_assignments(
            output,
            catalog=catalog,
            route=route,
            registry=registry,
            selected_group_ids={"G01", "G02"},
        )
