from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator

from pathway_agent.clinical_plan.agents.clinical_agent.agent import ClinicalAgent
from pathway_agent.clinical_plan.agents.clinical_agent.generation.output_schema import (
    build_output_schema as build_generation_output_schema,
)
from pathway_agent.clinical_plan.agents.clinical_agent.revision.output_schema import (
    build_output_schema as build_revision_output_schema,
)
from pathway_agent.clinical_plan.agents.clinical_agent.revision.parser import (
    parse_route_revision,
)
from pathway_agent.clinical_plan.agents.clinical_agent.revision.prompt import (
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
    build_mdt_route_agent_revision_input,
    build_mdt_route_review_inputs,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    PeerReviewCoverageGap,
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


@pytest.fixture(scope="module")
def revision_context():
    baseline_client = StructuredLLMStub()
    registry = load_default_clinical_registry()
    patient = normalise_patient_input(load_patient_case("clinical_data1.json"))
    pathway = ClinicalPathwayArchitectAgent(llm_client=baseline_client).run(patient)
    services = ServiceIdentificationAgent(
        registry=registry,
        llm_client=baseline_client,
    ).run(patient, pathway)
    team = derive_clinical_agent_team(patient.case_id, services, registry)
    contributions = {
        member.agent_id: ClinicalAgent(
            definition=registry.require_agent_for_code(member.agent_id),
            llm_client=baseline_client,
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
    route_inputs = build_mdt_route_review_inputs(snapshot)
    assert len(route_inputs) == 1
    route_input = route_inputs[0]
    opinions = tuple(
        ClinicalAgent(
            definition=registry.require_agent_for_code(reviewer_id),
            llm_client=StructuredLLMStub(),
        ).peer_review(route_input)
        for reviewer_id in route_input.reviewer_agent_ids
    )
    panel = build_mdt_peer_review_panel(route_input, opinions)
    reviser_id = route_input.reviewer_agent_ids[0]
    revision_input = build_mdt_route_agent_revision_input(
        route_input,
        panel,
        reviser_id,
    )
    return registry, route_input, panel, revision_input


def _valid_response(revision_input):
    return StructuredLLMStub._mdt_peer_review_revision(revision_input.to_dict())


def test_revision_input_is_one_route_agent_service_thread(
    revision_context,
) -> None:
    _, route_input, panel, revision_input = revision_context
    payload = revision_input.to_dict()

    assert set(payload) == {"reviser_context", "revision_input"}
    reviser = payload["reviser_context"]
    evidence = payload["revision_input"]
    assert reviser["agent_id"] == revision_input.reviser_agent_id
    assert set(reviser) == {"agent_id", "agent_profile", "selected_service"}
    assert set(reviser["selected_service"]) == {
        "code",
        "title",
        "route_assignment",
    }
    assert evidence["route_id"] == route_input.route_id
    assert evidence["patient_state"] == route_input.to_dict()["patient_state"]
    assert evidence["pathway_route"]["route_id"] == route_input.route_id
    assert "selected_services" not in evidence
    assert "clinical_agents" not in evidence
    assert "contributions" not in evidence
    assert "reviewer_summary" not in str(evidence["review_threads"])
    assert "referenced_coordination_objects" not in str(payload)

    source_ids = [item["activity_id"] for item in evidence["original_activities"]]
    route_payload = route_input.to_dict()
    own_contribution = next(
        item
        for item in route_payload["contributions"]
        if item["agent_id"] == revision_input.reviser_agent_id
    )
    assert source_ids == [
        item["activity_id"] for item in own_contribution["activities"]
    ]
    assert all(
        set(item)
        == {
            "activity_id",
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
        for item in evidence["original_activities"]
    )

    threads = evidence["review_threads"]
    expected_reviewers = [item.reviewer_agent_id for item in panel.opinions]
    assert [
        item["reviewer_agent_id"]
        for item in threads["service_review_thread"]["assessments"]
    ] == expected_reviewers
    assert [item["activity_id"] for item in threads["activity_review_threads"]] == (
        source_ids
    )
    assert all(
        [item["reviewer_agent_id"] for item in thread["assessments"]]
        == expected_reviewers
        for thread in threads["activity_review_threads"]
    )


def test_revision_input_keeps_related_ids_as_labels_without_expanding_objects(
    revision_context,
) -> None:
    _, route_input, panel, revision_input = revision_context
    route_payload = route_input.to_dict()
    target_service = revision_input.service_code
    other_service = next(
        item["code"]
        for item in route_payload["selected_services"]
        if item["code"] != target_service
    )
    first_opinion = panel.opinions[0]
    changed_assessments = tuple(
        replace(
            assessment,
            recommendation="revise",
            issue_types=("responsibility_overlap",),
            related_service_codes=(other_service,),
            reason="A related service label is relevant to this target assessment.",
            suggested_change="Keep this agent within its own service responsibility.",
        )
        if assessment.service_code == target_service
        else assessment
        for assessment in first_opinion.service_assessments
    )
    changed_panel = build_mdt_peer_review_panel(
        route_input,
        (
            replace(first_opinion, service_assessments=changed_assessments),
            *panel.opinions[1:],
        ),
    )
    changed_input = build_mdt_route_agent_revision_input(
        route_input,
        changed_panel,
        revision_input.reviser_agent_id,
    )
    payload = changed_input.to_dict()
    assessment = payload["revision_input"]["review_threads"]["service_review_thread"][
        "assessments"
    ][0]

    assert assessment["related_service_codes"] == [other_service]
    assert payload["reviser_context"]["selected_service"]["code"] == target_service
    assert "referenced_coordination_objects" not in payload
    assert "selected_services" not in payload["revision_input"]
    assert "clinical_agents" not in payload["revision_input"]


def test_revision_input_includes_only_unambiguously_assigned_activity_gaps(
    revision_context,
) -> None:
    _, route_input, panel, revision_input = revision_context
    route = route_input.to_dict()["pathway_frame"]["routes"][0]
    step = route["steps"][0]
    target = revision_input.reviser_agent_id
    other = next(item for item in route_input.reviewer_agent_ids if item != target)
    first_opinion = panel.opinions[0]
    gaps = (
        PeerReviewCoverageGap(
            gap_id="assigned-gap",
            gap_type="missing_activity",
            route_id=route_input.route_id,
            step_id=step["step_id"],
            care_need_ids=(step["care_needs"][0]["need_id"],),
            missing_clinical_work="One route-local activity is absent.",
            patient_evidence=("Supplied patient evidence supports the activity.",),
            suggested_agent_ids=(target,),
            recommendation="Add the missing activity within the target scope.",
        ),
        PeerReviewCoverageGap(
            gap_id="ambiguous-gap",
            gap_type="missing_activity",
            route_id=route_input.route_id,
            step_id=step["step_id"],
            care_need_ids=(),
            missing_clinical_work="A separately ambiguous activity is absent.",
            patient_evidence=("The ownership is not uniquely assigned.",),
            suggested_agent_ids=(target, other),
            recommendation="Resolve ownership outside this revision call.",
        ),
        PeerReviewCoverageGap(
            gap_id="service-gap",
            gap_type="missing_service_capability",
            route_id=route_input.route_id,
            step_id="",
            care_need_ids=(),
            missing_clinical_work="A service capability is unavailable.",
            patient_evidence=("No selected agent owns this capability.",),
            suggested_agent_ids=(),
            recommendation="Handle this outside activity revision.",
        ),
    )
    changed_panel = build_mdt_peer_review_panel(
        route_input,
        (replace(first_opinion, coverage_gaps=gaps), *panel.opinions[1:]),
    )
    changed_input = build_mdt_route_agent_revision_input(
        route_input,
        changed_panel,
        target,
    )
    gap_threads = changed_input.to_dict()["revision_input"]["review_threads"][
        "assigned_coverage_gap_threads"
    ]

    assert len(gap_threads) == 1
    assert gap_threads[0]["reviewer_observations"][0]["gap_id"] == "assigned-gap"


def test_revise_after_peer_review_is_one_independent_agent_call(
    revision_context,
) -> None:
    registry, _, panel, revision_input = revision_context
    client = StructuredLLMStub()
    result = ClinicalAgent(
        definition=registry.require_agent_for_code(revision_input.reviser_agent_id),
        llm_client=client,
    ).revise_after_peer_review(revision_input)

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["validation_retries"] == 0
    assert call["system_prompt"] == SYSTEM_PROMPT
    assert call["user_payload"]["stage"] == "mdt_peer_review_revision"
    assert set(call["user_payload"]) == {
        "stage",
        "reviser_context",
        "revision_input",
    }
    assert result.prompt_version == PROMPT_VERSION
    assert result.source_snapshot_id == panel.snapshot_id
    assert result.route_id == revision_input.route_id
    assert result.agent_id == revision_input.reviser_agent_id
    assert result.service_disposition.decision == "retain"

    original_ids = [
        item["activity_id"]
        for item in revision_input.to_dict()["revision_input"]["original_activities"]
    ]
    assert [item.activity_id for item in result.activities] == original_ids
    assert [item.revision_status for item in result.activity_revision_records] == [
        "unchanged"
    ] * len(original_ids)
    assert [item.version for item in result.activity_revision_records] == [1] * len(
        original_ids
    )

    payload = revision_input.to_dict()
    route = payload["revision_input"]["pathway_route"]
    generation_schema = build_generation_output_schema(
        route_step_need_ids={
            payload["revision_input"]["route_id"]: {
                step["step_id"]: [need["need_id"] for need in step["care_needs"]]
                for step in route["steps"]
            }
        },
        allowed_activity_types=payload["reviser_context"]["agent_profile"][
            "allowed_activity_types"
        ],
    ).schema
    revision_schema = call["output_schema"].schema
    Draft202012Validator(revision_schema).validate(_valid_response(revision_input))
    assert (
        revision_schema["properties"]["activities"]["items"]
        == (generation_schema["properties"]["activities"]["items"])
    )


def test_revision_parser_derives_modified_and_added_identity_and_versions(
    revision_context,
) -> None:
    _, _, _, revision_input = revision_context
    response = _valid_response(revision_input)
    review_threads = revision_input.to_dict()["revision_input"]["review_threads"]
    activity_thread_id = review_threads["activity_review_threads"][0]["thread_id"]
    service_thread_id = review_threads["service_review_thread"]["thread_id"]
    response["activities"][0]["activity_name"] += " with peer-reviewed refinement"
    response["activity_change_records"][0].update(
        {
            "change_summary": "Refined the activity action.",
            "change_reason": "The activity review identified a material clarification.",
            "basis_review_thread_ids": [
                activity_thread_id,
                service_thread_id,
                activity_thread_id,
            ],
        }
    )
    added = deepcopy(response["activities"][0])
    added["activity_name"] = "Additional assigned peer-review activity"
    response["activities"].append(added)
    response["activity_change_records"].append(
        {
            "output_activity_position": len(response["activities"]),
            "source_activity_id": "",
            "change_summary": "Added one missing in-scope activity.",
            "change_reason": "The service review supports the additional work.",
            "basis_review_thread_ids": [service_thread_id],
        }
    )

    result = parse_route_revision(
        response,
        revision_input=revision_input,
        prompt_version=PROMPT_VERSION,
    )
    modified = result.activity_revision_records[0]
    added_record = result.activity_revision_records[-1]
    assert modified.revision_status == "modified"
    assert modified.version == 2
    assert modified.activity_id == modified.source_activity_id
    assert modified.changed_fields == ("activity_name",)
    assert modified.basis_review_thread_ids == (
        activity_thread_id,
        service_thread_id,
    )
    assert added_record.revision_status == "added"
    assert added_record.version == 1
    assert not added_record.source_activity_id
    assert added_record.activity_id == (
        f"{revision_input.route_id}:{revision_input.reviser_agent_id}:"
        "activity:revision:1:new:1"
    )


def test_revision_parser_supports_route_local_service_removal_with_tombstones(
    revision_context,
) -> None:
    _, _, _, revision_input = revision_context
    payload = revision_input.to_dict()["revision_input"]
    response = _valid_response(revision_input)
    response["service_disposition"] = {
        "decision": "remove",
        "reason": "Peer review established that this service is not indicated here.",
    }
    response["revision_summary"] = (
        "Removed this service contribution from this route and tombstoned its work."
    )
    response["activities"] = []
    response["activity_change_records"] = []
    thread_by_activity = {
        item["activity_id"]: item["thread_id"]
        for item in payload["review_threads"]["activity_review_threads"]
    }
    response["removed_activities"] = [
        {
            "source_activity_id": item["activity_id"],
            "reason": "This activity is no longer appropriate on this route.",
            "basis_review_thread_ids": [
                thread_by_activity[item["activity_id"]],
                thread_by_activity[item["activity_id"]],
            ],
        }
        for item in payload["original_activities"]
    ]

    result = parse_route_revision(
        response,
        revision_input=revision_input,
        prompt_version=PROMPT_VERSION,
    )
    assert result.service_disposition.decision == "remove"
    assert not result.activities
    assert not result.activity_revision_records
    assert [item.tombstone_version for item in result.removed_activities] == [2] * len(
        payload["original_activities"]
    )
    assert [item.basis_review_thread_ids for item in result.removed_activities] == [
        (thread_by_activity[item["activity_id"]],)
        for item in payload["original_activities"]
    ]


def test_revision_parser_still_rejects_unknown_thread_after_deduplication(
    revision_context,
) -> None:
    _, _, _, revision_input = revision_context
    response = _valid_response(revision_input)
    response["activities"][0]["activity_name"] += " with peer-reviewed refinement"
    response["activity_change_records"][0].update(
        {
            "change_summary": "Refined the activity action.",
            "change_reason": "The activity review identified a material clarification.",
            "basis_review_thread_ids": ["unknown-thread", "unknown-thread"],
        }
    )

    with pytest.raises(LLMResponseError, match="unknown review threads"):
        parse_route_revision(
            response,
            revision_input=revision_input,
            prompt_version=PROMPT_VERSION,
        )


def test_revision_parser_rejects_silent_source_omission(revision_context) -> None:
    _, _, _, revision_input = revision_context
    response = _valid_response(revision_input)
    response["activities"].pop()
    response["activity_change_records"].pop()

    with pytest.raises(LLMResponseError, match="retained or removed exactly once"):
        parse_route_revision(
            response,
            revision_input=revision_input,
            prompt_version=PROMPT_VERSION,
        )


def test_revise_after_peer_review_rejects_wrong_agent_before_call(
    revision_context,
) -> None:
    registry, route_input, _, revision_input = revision_context
    other_agent = next(
        item
        for item in route_input.reviewer_agent_ids
        if item != revision_input.reviser_agent_id
    )
    client = StructuredLLMStub()

    with pytest.raises(SchemaValidationError, match="is not revision target"):
        ClinicalAgent(
            definition=registry.require_agent_for_code(other_agent),
            llm_client=client,
        ).revise_after_peer_review(revision_input)

    assert not client.calls


def test_revision_contract_excludes_global_reconciliation_and_repair(
    revision_context,
) -> None:
    _, _, _, revision_input = revision_context
    schema = build_revision_output_schema(revision_input).schema

    assert "review_responses" not in schema["properties"]
    assert "activity_id" not in str(
        schema["properties"]["activities"]["items"]["anyOf"][0]["properties"]
    )
    assert "complete replacement" in SYSTEM_PROMPT.lower()
    assert "do not reconstruct" in SYSTEM_PROMPT.lower()
    assert "no parser repair" in SYSTEM_PROMPT.lower()
    assert "chair" in SYSTEM_PROMPT.lower()
    assert "include each supplied thread id at most once" in SYSTEM_PROMPT.lower()

    change_basis_schema = schema["properties"]["activity_change_records"]["items"][
        "properties"
    ]["basis_review_thread_ids"]
    removed_basis_schema = schema["properties"]["removed_activities"]["items"][
        "properties"
    ]["basis_review_thread_ids"]
    assert "at most once" in change_basis_schema["description"].lower()
    assert "at most once" in removed_basis_schema["description"].lower()
    assert "uniqueItems" not in change_basis_schema
    assert "uniqueItems" not in removed_basis_schema
