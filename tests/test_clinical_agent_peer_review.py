from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from pathway_agent.clinical_plan.agents.clinical_agent.agent import ClinicalAgent
from pathway_agent.clinical_plan.agents.clinical_agent.peer_review.output_schema import (
    build_output_schema,
)
from pathway_agent.clinical_plan.agents.clinical_agent.peer_review.parser import (
    _parse_gap,
    parse_peer_review_opinion,
)
from pathway_agent.clinical_plan.agents.clinical_agent.peer_review.prompt import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
)
from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review import (
    build_mdt_peer_review_panel,
    build_mdt_review_snapshot,
    build_mdt_route_review_inputs,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    ACTIVITY_PEER_ISSUE_TYPES,
    SERVICE_PEER_ISSUE_TYPES,
)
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
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError
from tests.structured_llm_stub import StructuredLLMStub


def _build_peer_review_context(*, case_name: str, multiple_routes: bool):
    client = StructuredLLMStub(multiple_treatment_paths=multiple_routes)
    registry = load_default_clinical_registry()
    patient = normalise_patient_input(load_patient_case(case_name))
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
    return registry, snapshot, build_mdt_route_review_inputs(snapshot)


@pytest.fixture(scope="module")
def peer_review_context():
    registry, snapshot, route_inputs = _build_peer_review_context(
        case_name="clinical_data94.json",
        multiple_routes=False,
    )
    assert len(route_inputs) == 1
    return registry, snapshot, route_inputs[0]


@pytest.fixture(scope="module")
def multi_route_peer_review_context():
    registry, snapshot, route_inputs = _build_peer_review_context(
        case_name="clinical_data1.json",
        multiple_routes=True,
    )
    assert len(route_inputs) > 1
    return registry, snapshot, route_inputs


def _valid_response(review_input):
    return StructuredLLMStub._mdt_peer_review(
        {"review_input": review_input.to_dict()}
    )


def _run_peer_review(registry, review_input, reviewer_agent_id, *, client=None):
    return ClinicalAgent(
        definition=registry.require_agent_for_code(reviewer_agent_id),
        llm_client=client or StructuredLLMStub(),
    ).peer_review(review_input)


def test_peer_review_uses_one_route_input_and_one_reviewer_identity(
    peer_review_context,
) -> None:
    registry, snapshot, review_input = peer_review_context
    reviewer_id = review_input.reviewer_agent_ids[0]
    client = StructuredLLMStub()

    opinion = _run_peer_review(
        registry,
        review_input,
        reviewer_id,
        client=client,
    )

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["validation_retries"] == 0
    assert call["user_payload"]["stage"] == "mdt_peer_review"
    assert set(call["user_payload"]) == {
        "stage",
        "reviewer_context",
        "review_input",
    }
    assert call["user_payload"]["review_input"] == review_input.to_dict()
    reviewer_context = call["user_payload"]["reviewer_context"]
    assert reviewer_context["agent_id"] == reviewer_id
    assert {
        service["code"] for service in reviewer_context["selected_services"]
    } == set(reviewer_context["service_codes"])

    route_payload = review_input.to_dict()
    expected_services = [item["code"] for item in route_payload["selected_services"]]
    expected_activities = [
        activity["activity_id"]
        for contribution in route_payload["contributions"]
        for activity in contribution["activities"]
    ]
    assert opinion.snapshot_id == snapshot.snapshot_id
    assert opinion.snapshot_content_hash == snapshot.content_hash
    assert opinion.route_id == review_input.route_id
    assert opinion.route_input_version == review_input.input_version
    assert opinion.reviewer_agent_id == reviewer_id
    assert opinion.prompt_version == PROMPT_VERSION
    assert [item.service_code for item in opinion.service_assessments] == (
        expected_services
    )
    assert [item.activity_id for item in opinion.activity_assessments] == (
        expected_activities
    )
    assert not opinion.coverage_gaps

    schema = call["output_schema"].schema
    assert schema["properties"]["service_assessments"]["minItems"] == len(
        expected_services
    )
    assert schema["properties"]["activity_assessments"]["minItems"] == len(
        expected_activities
    )


def test_multi_route_peer_review_inputs_are_isolated_and_reusable_per_agent(
    multi_route_peer_review_context,
) -> None:
    registry, snapshot, route_inputs = multi_route_peer_review_context
    first, second = route_inputs[:2]
    shared_reviewers = set(first.reviewer_agent_ids) & set(second.reviewer_agent_ids)
    assert shared_reviewers
    reviewer_id = sorted(shared_reviewers)[0]

    first_opinion = _run_peer_review(registry, first, reviewer_id)
    second_opinion = _run_peer_review(registry, second, reviewer_id)

    assert first_opinion.snapshot_id == second_opinion.snapshot_id == snapshot.snapshot_id
    assert first_opinion.route_id == first.route_id
    assert second_opinion.route_id == second.route_id
    assert first_opinion.route_id != second_opinion.route_id

    first_payload = first.to_dict()
    second_payload = second.to_dict()
    first_service_ids = {item["code"] for item in first_payload["selected_services"]}
    second_service_ids = {
        item["code"] for item in second_payload["selected_services"]
    }
    first_activity_ids = {
        activity["activity_id"]
        for contribution in first_payload["contributions"]
        for activity in contribution["activities"]
    }
    second_activity_ids = {
        activity["activity_id"]
        for contribution in second_payload["contributions"]
        for activity in contribution["activities"]
    }
    assert not first_activity_ids & second_activity_ids

    first_schema = build_output_schema(first).schema
    assert set(first_schema["$defs"]["service_code"]["enum"]) == first_service_ids
    assert set(first_schema["$defs"]["activity_id"]["enum"]) == first_activity_ids
    assert not (
        second_service_ids - first_service_ids
    ) & set(first_schema["$defs"]["service_code"]["enum"])
    assert not second_activity_ids & set(
        first_schema["$defs"]["activity_id"]["enum"]
    )
    assert [
        route["route_id"] for route in first_payload["pathway_frame"]["routes"]
    ] == [first.route_id]

    cross_route_activity = _valid_response(first)
    cross_route_activity["activity_assessments"][0]["activity_id"] = sorted(
        second_activity_ids
    )[0]
    with pytest.raises(LLMResponseError, match="assess every target exactly once"):
        parse_peer_review_opinion(
            cross_route_activity,
            review_input=first,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )

    second_care_need_id = str(
        second_payload["pathway_frame"]["routes"][0]["steps"][0]["care_needs"][0][
            "need_id"
        ]
    )
    cross_route_need = _valid_response(first)
    service_assessment = cross_route_need["service_assessments"][0]
    service_assessment["recommendation"] = "revise"
    service_assessment["issue_types"] = ["scope_mismatch"]
    service_assessment["affected_care_need_ids"] = [second_care_need_id]
    service_assessment["suggested_change"] = "Revise the route-local service scope."
    with pytest.raises(LLMResponseError, match="contains unknown IDs"):
        parse_peer_review_opinion(
            cross_route_need,
            review_input=first,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )

    cross_route_gap = _valid_response(first)
    first_step_id = str(
        first_payload["pathway_frame"]["routes"][0]["steps"][0]["step_id"]
    )
    cross_route_gap["coverage_gaps"] = [
        {
            "gap_type": "missing_activity",
            "step_id": first_step_id,
            "care_need_ids": [second_care_need_id],
            "missing_clinical_work": "Add absent route-local clinical work.",
            "patient_evidence": ["The patient state supports the missing work."],
            "suggested_agent_ids": [reviewer_id],
            "recommendation": "Add the missing work within the current route.",
        }
    ]
    with pytest.raises(LLMResponseError, match="care needs are outside its route"):
        parse_peer_review_opinion(
            cross_route_gap,
            review_input=first,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )


def test_peer_review_rejects_agent_outside_the_route_before_llm_call(
    multi_route_peer_review_context,
) -> None:
    registry, _, route_inputs = multi_route_peer_review_context
    target = route_inputs[0]
    other_agent_ids = {
        definition.code for definition in registry.agents()
    } - set(target.reviewer_agent_ids)
    assert other_agent_ids
    client = StructuredLLMStub()

    with pytest.raises(
        SchemaValidationError,
        match="not one selected peer reviewer",
    ):
        _run_peer_review(
            registry,
            target,
            sorted(other_agent_ids)[0],
            client=client,
        )

    assert not client.calls


def test_peer_review_rejects_the_global_snapshot_input(
    peer_review_context,
) -> None:
    registry, snapshot, review_input = peer_review_context
    client = StructuredLLMStub()

    with pytest.raises(
        SchemaValidationError,
        match="requires one MDTRouteReviewInput",
    ):
        ClinicalAgent(
            definition=registry.require_agent_for_code(
                review_input.reviewer_agent_ids[0]
            ),
            llm_client=client,
        ).peer_review(snapshot)  # type: ignore[arg-type]

    assert not client.calls


@pytest.mark.parametrize("target", ["service", "activity"])
def test_peer_review_parser_requires_every_route_target_exactly_once(
    peer_review_context,
    target: str,
) -> None:
    _, _, review_input = peer_review_context
    reviewer_id = review_input.reviewer_agent_ids[0]
    raw = _valid_response(review_input)
    field = f"{target}_assessments"
    raw[field] = list(reversed(raw[field]))
    opinion = parse_peer_review_opinion(
        raw,
        review_input=review_input,
        reviewer_agent_id=reviewer_id,
        prompt_version=PROMPT_VERSION,
    )
    route_payload = review_input.to_dict()
    expected_ids = (
        [item["code"] for item in route_payload["selected_services"]]
        if target == "service"
        else [
            activity["activity_id"]
            for contribution in route_payload["contributions"]
            for activity in contribution["activities"]
        ]
    )
    observed_ids = [
        getattr(item, f"{target}_code" if target == "service" else "activity_id")
        for item in getattr(opinion, field)
    ]
    assert observed_ids == expected_ids

    missing = deepcopy(raw)
    missing[field].pop()
    with pytest.raises(
        LLMResponseError,
        match=r"cannot be empty|assess every target exactly once",
    ):
        parse_peer_review_opinion(
            missing,
            review_input=review_input,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )

    duplicate = deepcopy(raw)
    if len(duplicate[field]) == 1:
        duplicate[field].append(deepcopy(duplicate[field][0]))
    else:
        duplicate[field][-1] = deepcopy(duplicate[field][0])
    with pytest.raises(LLMResponseError, match="duplicate target IDs"):
        parse_peer_review_opinion(
            duplicate,
            review_input=review_input,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )


def test_peer_review_enforces_recommendation_consistency_and_own_accountability(
    peer_review_context,
) -> None:
    _, _, review_input = peer_review_context
    reviewer_id = review_input.reviewer_agent_ids[0]
    reviewer = next(
        item
        for item in review_input.to_dict()["clinical_agents"]
        if item["agent_id"] == reviewer_id
    )

    own_service_no_opinion = _valid_response(review_input)
    own_service = next(
        item
        for item in own_service_no_opinion["service_assessments"]
        if item["service_code"] in reviewer["service_codes"]
    )
    own_service["recommendation"] = "no_opinion"
    with pytest.raises(LLMResponseError, match="cannot use no_opinion for its service"):
        parse_peer_review_opinion(
            own_service_no_opinion,
            review_input=review_input,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )

    own_activity_no_opinion = _valid_response(review_input)
    own_activity = next(
        item
        for item in own_activity_no_opinion["activity_assessments"]
        if next(
            activity["responsible_agent_id"]
            for contribution in review_input.to_dict()["contributions"]
            for activity in contribution["activities"]
            if activity["activity_id"] == item["activity_id"]
        )
        == reviewer_id
    )
    own_activity["recommendation"] = "no_opinion"
    with pytest.raises(
        LLMResponseError, match="cannot use no_opinion for its activity"
    ):
        parse_peer_review_opinion(
            own_activity_no_opinion,
            review_input=review_input,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )

    inconsistent = _valid_response(review_input)
    inconsistent["service_assessments"][0]["recommendation"] = "revise"
    with pytest.raises(
        LLMResponseError, match="requires issues and a suggested change"
    ):
        parse_peer_review_opinion(
            inconsistent,
            review_input=review_input,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )


def test_peer_review_accepts_material_whole_activity_issue(
    peer_review_context,
) -> None:
    _, _, review_input = peer_review_context
    raw = _valid_response(review_input)
    assessment = raw["activity_assessments"][0]
    assessment["recommendation"] = "revise"
    assessment["issue_types"] = ["clinically_inappropriate"]
    assessment["reason"] = (
        "The activity remains necessary, but its current specification would make "
        "the complete clinical proposal unsafe."
    )
    assessment["suggested_change"] = (
        "Retain the clinical action while revising its specification for safe delivery."
    )

    opinion = parse_peer_review_opinion(
        raw,
        review_input=review_input,
        reviewer_agent_id=review_input.reviewer_agent_ids[0],
        prompt_version=PROMPT_VERSION,
    )

    parsed = next(
        item
        for item in opinion.activity_assessments
        if item.activity_id == assessment["activity_id"]
    )
    assert parsed.recommendation == "revise"
    assert parsed.issue_types == ("clinically_inappropriate",)


@pytest.mark.parametrize(
    ("target", "deprecated_issue"),
    [
        ("service", "care_need_mismatch"),
        ("service", "involvement_or_activation"),
        ("activity", "route_or_step_mismatch"),
        ("activity", "care_need_mismatch"),
        ("activity", "activation_mismatch"),
        ("activity", "clinical_content"),
        ("activity", "timing"),
        ("activity", "dependency"),
        ("activity", "completion_or_safety"),
    ],
)
def test_peer_review_rejects_deprecated_field_level_issue_types(
    peer_review_context,
    target: str,
    deprecated_issue: str,
) -> None:
    _, _, review_input = peer_review_context
    raw = _valid_response(review_input)
    assessment = raw[f"{target}_assessments"][0]
    assessment["recommendation"] = "revise"
    assessment["issue_types"] = [deprecated_issue]
    assessment["suggested_change"] = "Revise the complete clinical proposal."

    with pytest.raises(LLMResponseError, match="unknown values"):
        parse_peer_review_opinion(
            raw,
            review_input=review_input,
            reviewer_agent_id=review_input.reviewer_agent_ids[0],
            prompt_version=PROMPT_VERSION,
        )


def test_peer_review_rejects_field_level_or_route_identity_output(
    peer_review_context,
) -> None:
    _, _, review_input = peer_review_context
    raw = _valid_response(review_input)
    raw["activity_assessments"][0]["timing_assessment"] = "incorrect"

    with pytest.raises(LLMResponseError, match="invalid fields"):
        parse_peer_review_opinion(
            raw,
            review_input=review_input,
            reviewer_agent_id=review_input.reviewer_agent_ids[0],
            prompt_version=PROMPT_VERSION,
        )

    route_claim = _valid_response(review_input)
    route_claim["service_assessments"][0]["affected_route_ids"] = [
        review_input.route_id
    ]
    with pytest.raises(LLMResponseError, match="invalid fields"):
        parse_peer_review_opinion(
            route_claim,
            review_input=review_input,
            reviewer_agent_id=review_input.reviewer_agent_ids[0],
            prompt_version=PROMPT_VERSION,
        )


def test_peer_review_parser_assigns_route_to_atomic_coverage_gaps(
    peer_review_context,
) -> None:
    _, _, review_input = peer_review_context
    reviewer_id = review_input.reviewer_agent_ids[0]
    route = review_input.to_dict()["pathway_frame"]["routes"][0]
    step = route["steps"][0]
    need_ids = [str(item["need_id"]) for item in step["care_needs"]]
    raw = _valid_response(review_input)
    raw["coverage_gaps"] = [
        {
            "gap_type": "missing_activity",
            "step_id": step["step_id"],
            "care_need_ids": need_ids[:1],
            "missing_clinical_work": "Add an absent route-specific safety review.",
            "patient_evidence": ["The patient state records a relevant safety risk."],
            "suggested_agent_ids": [reviewer_id],
            "recommendation": "The existing agent should add the bounded review.",
        },
        {
            "gap_type": "missing_service_capability",
            "step_id": "",
            "care_need_ids": [],
            "missing_clinical_work": "Provide a capability absent from the route MDT.",
            "patient_evidence": ["The patient state records the unmet indication."],
            "suggested_agent_ids": [],
            "recommendation": "Consider an appropriately qualified service.",
        },
    ]

    opinion = parse_peer_review_opinion(
        raw,
        review_input=review_input,
        reviewer_agent_id=reviewer_id,
        prompt_version=PROMPT_VERSION,
    )

    assert [item.gap_type for item in opinion.coverage_gaps] == [
        "missing_activity",
        "missing_service_capability",
    ]
    assert all(item.route_id == review_input.route_id for item in opinion.coverage_gaps)
    assert all(item.gap_id.startswith("peer-gap-") for item in opinion.coverage_gaps)

    invalid = deepcopy(raw)
    invalid["coverage_gaps"][0]["step_id"] = "unknown-step"
    with pytest.raises(LLMResponseError, match="step is outside its route"):
        parse_peer_review_opinion(
            invalid,
            review_input=review_input,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )

    route_claim = deepcopy(raw)
    route_claim["coverage_gaps"][0]["route_id"] = review_input.route_id
    with pytest.raises(LLMResponseError, match="invalid fields"):
        parse_peer_review_opinion(
            route_claim,
            review_input=review_input,
            reviewer_agent_id=reviewer_id,
            prompt_version=PROMPT_VERSION,
        )


def test_peer_review_gap_parser_allows_needs_from_another_step_on_same_route(
) -> None:
    gap = _parse_gap(
        {
            "gap_type": "missing_activity",
            "step_id": "step-1",
            "care_need_ids": ["need-2"],
            "missing_clinical_work": "Add work that affects a later-step care need.",
            "patient_evidence": ["The patient state supports the missing work."],
            "suggested_agent_ids": ["reviewer"],
            "recommendation": "Add the missing work at the identified step.",
        },
        position=1,
        reviewer_agent_id="reviewer",
        route_id="route-1",
        known_agent_ids={"reviewer"},
        known_step_ids={"step-1", "step-2"},
        needs_by_step={"step-1": {"need-1"}, "step-2": {"need-2"}},
    )

    assert gap.step_id == "step-1"
    assert gap.care_need_ids == ("need-2",)


def test_panel_collects_one_source_attributed_opinion_per_route_agent(
    peer_review_context,
) -> None:
    registry, snapshot, review_input = peer_review_context
    opinions = [
        _run_peer_review(registry, review_input, reviewer_id)
        for reviewer_id in reversed(review_input.reviewer_agent_ids)
    ]

    panel = build_mdt_peer_review_panel(review_input, opinions)

    assert [item.reviewer_agent_id for item in panel.opinions] == list(
        review_input.reviewer_agent_ids
    )
    assert panel.snapshot_id == snapshot.snapshot_id
    assert panel.snapshot_content_hash == snapshot.content_hash
    assert panel.route_id == review_input.route_id
    assert panel.route_input_version == review_input.input_version

    with pytest.raises(SchemaValidationError, match="exactly one opinion"):
        build_mdt_peer_review_panel(review_input, opinions[:-1])
    with pytest.raises(SchemaValidationError, match="another route input"):
        build_mdt_peer_review_panel(
            review_input,
            [replace(opinions[0], route_id="another-route"), *opinions[1:]],
        )


class _IncompletePeerReviewStub(StructuredLLMStub):
    @staticmethod
    def _mdt_peer_review(payload):
        result = StructuredLLMStub._mdt_peer_review(payload)
        result["activity_assessments"].pop()
        return result


def test_peer_review_parser_failure_does_not_retry_or_correct(
    peer_review_context,
) -> None:
    registry, _, review_input = peer_review_context
    client = _IncompletePeerReviewStub()

    with pytest.raises(LLMResponseError, match="assess every target exactly once"):
        _run_peer_review(
            registry,
            review_input,
            review_input.reviewer_agent_ids[0],
            client=client,
        )

    assert len(client.calls) == 1
    assert client.calls[0]["user_payload"]["stage"] == "mdt_peer_review"
    assert client.calls[0]["validation_retries"] == 0


def test_peer_review_prompt_and_schema_keep_route_review_bounded(
    peer_review_context,
) -> None:
    _, _, review_input = peer_review_context
    schema = build_output_schema(review_input)
    prompt = " ".join(SYSTEM_PROMPT.lower().split())

    assert "not a chair" in prompt
    assert "do not generate revised activities" in prompt
    assert "no repair, correction call or review rerun" in prompt
    assert PROMPT_VERSION == "mdt-peer-review-v1.2.0"
    assert "exactly one pathwayroute" in prompt
    assert "other routes are deliberately absent" in prompt
    assert "fixed scope for this review, not a separate review target" in prompt
    assert "contextual evidence, not separate review targets" in prompt
    assert "do not perform or return a field-by-field audit" in prompt
    assert "do not recommend revision merely" in prompt
    assert "do not require mechanical equality" in prompt
    assert set(schema.schema["properties"]) == {
        "reviewer_summary",
        "service_assessments",
        "activity_assessments",
        "coverage_gaps",
    }
    service_properties = schema.schema["properties"]["service_assessments"][
        "items"
    ]["properties"]
    gap_properties = schema.schema["properties"]["coverage_gaps"]["items"][
        "properties"
    ]
    assert "affected_route_ids" not in service_properties
    assert "route_id" not in gap_properties
    assert "votes" not in schema.schema["properties"]
    assert "revised_activities" not in schema.schema["properties"]

    service_issue_schema = service_properties["issue_types"]
    activity_issue_schema = schema.schema["properties"]["activity_assessments"][
        "items"
    ]["properties"]["issue_types"]
    assert set(service_issue_schema["items"]["enum"]) == set(
        SERVICE_PEER_ISSUE_TYPES
    )
    assert set(activity_issue_schema["items"]["enum"]) == set(
        ACTIVITY_PEER_ISSUE_TYPES
    )
    assert set(SERVICE_PEER_ISSUE_TYPES) == {
        "not_indicated",
        "insufficient_patient_basis",
        "scope_mismatch",
        "responsibility_overlap",
        "responsibility_gap",
        "other",
    }
    assert set(ACTIVITY_PEER_ISSUE_TYPES) == {
        "not_indicated",
        "insufficient_patient_basis",
        "not_future_work",
        "duplicate",
        "clinical_conflict",
        "wrong_owner",
        "out_of_scope",
        "clinically_inappropriate",
        "other",
    }
