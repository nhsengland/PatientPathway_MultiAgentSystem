from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from pathway_agent import generate_treatment_plan
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.agent import (
    MDTPlanIntegratorAgent,
)
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.output_schema import (
    build_output_schema,
)
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.parser import (
    parse_route_integration,
)
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.prompt import SYSTEM_PROMPT
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    _build_temporal_edges,
)
from pathway_agent.clinical_plan.domain.mdt_integration import (
    MDTRouteIntegrationInput,
    build_mdt_route_integration_inputs,
)
from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    compute_route_integration_content_hash,
)
from pathway_agent.shared.validation import LLMResponseError
from tests.structured_llm_stub import StructuredLLMStub

ROOT = Path(__file__).resolve().parents[1]


def _result(*, multiple_routes: bool = False):
    client = StructuredLLMStub(multiple_treatment_paths=multiple_routes)
    patient = json.loads(
        (ROOT / "data/clinical_data/clinical_data1.json").read_text()
    )
    return generate_treatment_plan(patient, llm_client=client), client


def _integration_inputs(result) -> tuple[MDTRouteIntegrationInput, ...]:
    revisions = {
        f"{item.route_id}::{item.agent_id}": item
        for item in result.clinical_agent_route_revisions
    }
    return build_mdt_route_integration_inputs(
        result.patient_state,
        result.pathway_frame,
        result.service_identification,
        result.team,
        revisions,
    )


def _input_with_activities(
    source: MDTRouteIntegrationInput,
    activities,
) -> MDTRouteIntegrationInput:
    activities = tuple(activities)
    version_by_id = source.source_version_by_id
    provisional = replace(
        source,
        revised_activities=activities,
        source_activity_versions=tuple(
            (item.activity_id, version_by_id.get(item.activity_id, 1))
            for item in activities
        ),
        revised_route_content_hash="pending",
    )
    result = replace(
        provisional,
        revised_route_content_hash=compute_route_integration_content_hash(
            provisional.content_dict()
        ),
    )
    result.validate()
    return result


def _retained_output(
    integration_input: MDTRouteIntegrationInput,
    *,
    serial: bool = False,
) -> dict:
    activities = list(integration_input.revised_activities)
    final_activities = [
        {
            "activity_id": item.activity_id,
            "source_activity_ids": [item.activity_id],
            "activity": item.to_dict(),
        }
        for item in activities
    ]
    if serial:
        flow_steps = [
            {
                "step_number": 1,
                "route_step_id": activities[0].pathway_mapping.step_id,
                "step_name": "First activity",
                "activity_groups": [
                    {
                        "execution_relationship": "single",
                        "activity_ids": [activities[0].activity_id],
                        "parallelism_reason": "",
                    }
                ],
                "entry_relations": [],
                "ordering_reason": "This activity starts the route-local flow.",
            },
            {
                "step_number": 2,
                "route_step_id": activities[1].pathway_mapping.step_id,
                "step_name": "Second activity",
                "activity_groups": [
                    {
                        "execution_relationship": "single",
                        "activity_ids": [activities[1].activity_id],
                        "parallelism_reason": "",
                    }
                ],
                "entry_relations": [
                    {
                        "predecessor_activity_id": activities[0].activity_id,
                        "successor_activity_ids": [activities[1].activity_id],
                        "relation": "finish_to_start",
                        "strength": "required",
                        "reason": "The first activity provides the required result.",
                    }
                ],
                "ordering_reason": "The required result must be available first.",
            },
        ]
    else:
        relationship = "single" if len(activities) == 1 else "independent_parallel"
        flow_steps = [
            {
                "step_number": 1,
                "route_step_id": activities[0].pathway_mapping.step_id,
                "step_name": "Integrated route work",
                "activity_groups": [
                    {
                        "execution_relationship": relationship,
                        "activity_ids": [item.activity_id for item in activities],
                        "parallelism_reason": (
                            ""
                            if len(activities) == 1
                            else "No source-stated finish-before-start dependency."
                        ),
                    }
                ],
                "entry_relations": [],
                "ordering_reason": "This is the first route-local flow position.",
            }
        ]
    ids = [item.activity_id for item in activities]
    return {
        "route_plan_summary": {
            "text": "The revised route activities were integrated.",
            "source_activity_ids": ids,
        },
        "final_activities": final_activities,
        "integration_changes": [],
        "clinical_flow": {
            "flow_steps": flow_steps,
            "cross_step_parallel_groups": [],
            "ordering_summary": {
                "text": "The route-local clinical partial order is explicit.",
                "source_activity_ids": ids,
            },
        },
        "unresolved_integration_issues": [],
    }


def test_integrator_flow_contract_explains_first_step_entry_relations() -> None:
    result, client = _result()
    integration_input = _integration_inputs(result)[0]
    schema = build_output_schema(integration_input).schema
    flow_step = schema["properties"]["clinical_flow"]["properties"]["flow_steps"][
        "items"
    ]["properties"]
    prompt = " ".join(SYSTEM_PROMPT.split())

    assert (
        MDTPlanIntegratorAgent.PROMPT_VERSION
        == "route-mdt-activity-integrator-v1.0.2"
    )
    assert (
        "each activity_id may appear at most once in final_activities"
        in prompt.lower()
    )
    assert "step_number=1 is the route-local entry position" in prompt
    assert "must return entry_relations=[]" in prompt
    assert "step_number>1 must return one or more entry_relations" in prompt
    final_activities_schema = schema["properties"]["final_activities"]
    assert "exactly one entry per activity_id" in final_activities_schema[
        "description"
    ]
    assert "uniqueItems" not in final_activities_schema
    assert "position 1 is the entry step" in flow_step["step_number"]["description"]
    assert "Must be empty when step_number is 1" in flow_step["entry_relations"][
        "description"
    ]
    integration_calls = [
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "route_mdt_activity_integration"
    ]
    assert integration_calls
    assert all(call["validation_retries"] == 0 for call in integration_calls)


def test_graph_fans_out_one_route_isolated_integrator_input_per_route() -> None:
    result, client = _result(multiple_routes=True)
    calls = [
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "route_mdt_activity_integration"
    ]

    assert len(calls) == len(result.pathway_frame.routes)
    assert {item.route_id for item in result.route_integrations} == {
        item.route_id for item in result.pathway_frame.routes
    }
    for call in calls:
        integration_input = call["user_payload"]["integration_input"]
        assert set(integration_input) == {
            "integration_context",
            "patient_context",
            "route_context",
            "route_agents",
            "revised_activities",
        }
        route_id = integration_input["integration_context"]["route_id"]
        assert integration_input["route_context"]["route_id"] == route_id
        assert all(
            item["clinical_content"]["pathway_mapping"]["route_id"] == route_id
            for item in integration_input["revised_activities"]
        )
        assert all(
            item["agent_profile"]["allowed_activity_types"]
            and item["service_assignments"]
            for item in integration_input["route_agents"]
        )
        encoded = json.dumps(integration_input, sort_keys=True)
        assert "peer_review" not in encoded
        assert "original_activities" not in encoded
        assert "clinical_pathway_frame" not in encoded


def test_integrator_can_select_one_unchanged_canonical_duplicate() -> None:
    result, _ = _result()
    source_input = _integration_inputs(result)[0]
    canonical = copy.deepcopy(source_input.revised_activities[0])
    duplicate = copy.deepcopy(canonical)
    duplicate.activity_id = canonical.activity_id + ":duplicate"
    duplicate.sequence += 1
    integration_input = _input_with_activities(
        source_input, [canonical, duplicate]
    )
    data = _retained_output(_input_with_activities(source_input, [canonical]))
    data["final_activities"][0]["source_activity_ids"] = [
        canonical.activity_id,
        duplicate.activity_id,
    ]
    data["integration_changes"] = [
        {
            "decision": "select_canonical",
            "canonical_activity_id": canonical.activity_id,
            "source_activity_ids": [canonical.activity_id, duplicate.activity_id],
            "suppressed_activity_ids": [duplicate.activity_id],
            "change_summary": "Selected the more directly attributable source.",
            "decision_reason": (
                "Both sources describe the same route-step action and output."
            ),
            "field_changes": [],
        }
    ]

    plan = parse_route_integration(
        data,
        integration_input=integration_input,
        prompt_version="test-v1",
    )

    assert plan.activity_ids == [canonical.activity_id]
    assert plan.final_activities[0].to_dict() == canonical.to_dict()
    assert plan.activity_lineage[0].source_activity_ids == (
        canonical.activity_id,
        duplicate.activity_id,
    )
    assert plan.activity_lineage[0].integration_action == "select_canonical"


def test_integrator_deduplicates_identical_final_activity_wrappers() -> None:
    result, _ = _result()
    integration_input = _integration_inputs(result)[0]
    data = _retained_output(integration_input)
    data["final_activities"].insert(
        1,
        copy.deepcopy(data["final_activities"][0]),
    )

    plan = parse_route_integration(
        data,
        integration_input=integration_input,
        prompt_version="test-v1",
    )

    expected_ids = [item.activity_id for item in integration_input.revised_activities]
    assert plan.activity_ids == expected_ids
    assert [item.sequence for item in plan.final_activities] == list(
        range(1, len(expected_ids) + 1)
    )


def test_integrator_rejects_conflicting_duplicate_final_activity_wrappers() -> None:
    result, _ = _result()
    integration_input = _integration_inputs(result)[0]

    data = _retained_output(integration_input)
    duplicate = copy.deepcopy(data["final_activities"][0])
    duplicate["source_activity_ids"].append(
        integration_input.revised_activities[1].activity_id
    )
    data["final_activities"].insert(1, duplicate)
    with pytest.raises(
        LLMResponseError,
        match=r"positions 1 and 2; differing fields=\['source_activity_ids'\]",
    ):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v1",
        )

    data = _retained_output(integration_input)
    duplicate = copy.deepcopy(data["final_activities"][0])
    duplicate["activity"]["activity_name"] += " conflicting duplicate"
    data["final_activities"].insert(1, duplicate)
    with pytest.raises(
        LLMResponseError,
        match=r"positions 1 and 2; differing fields=\['activity'\]",
    ):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v1",
        )


def test_integrator_rejects_rewriting_a_single_source_activity() -> None:
    result, _ = _result()
    source_input = _integration_inputs(result)[0]
    integration_input = _input_with_activities(
        source_input, [source_input.revised_activities[0]]
    )
    data = _retained_output(integration_input)
    data["final_activities"][0]["activity"]["activity_name"] += " rewritten"

    with pytest.raises(LLMResponseError, match="Single-source activity"):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v1",
        )


def test_integrator_canonicalises_editorial_single_source_changes() -> None:
    result, _ = _result()
    source_input = _integration_inputs(result)[0]
    integration_input = _input_with_activities(
        source_input, [source_input.revised_activities[0]]
    )
    data = _retained_output(integration_input)
    activity = data["final_activities"][0]["activity"]
    criteria = activity["completion_and_safety"]["completion_criteria"]
    criteria[0] = criteria[0].replace("Complete", "Finish", 1)
    assessment_focus = activity["detail"]["assessment_focus"]
    assessment_focus[0] = assessment_focus[0].replace("Provide", "Review", 1)

    plan = parse_route_integration(
        data,
        integration_input=integration_input,
        prompt_version="test-v1",
    )

    source = integration_input.revised_activities[0].to_dict()
    retained = plan.final_activities[0].to_dict()
    assert retained["completion_and_safety"] == source["completion_and_safety"]
    assert retained["detail"] == source["detail"]
    assert plan.activity_lineage[0].integration_action == "retained"
    assert plan.activity_lineage[0].changed_fields == ()


def test_integrator_rejects_protected_single_source_text_changes() -> None:
    result, _ = _result()
    source_input = _integration_inputs(result)[0]
    integration_input = _input_with_activities(
        source_input, [source_input.revised_activities[0]]
    )
    data = _retained_output(integration_input)
    data["final_activities"][0]["activity"]["completion_and_safety"][
        "monitoring"
    ][0] += " without reassessment"

    with pytest.raises(
        LLMResponseError,
        match=r"completion_and_safety\.monitoring",
    ):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v1",
        )


def test_integrator_rejects_single_source_mapping_changes() -> None:
    result, _ = _result()
    source_input = _integration_inputs(result)[0]
    integration_input = _input_with_activities(
        source_input, [source_input.revised_activities[0]]
    )
    data = _retained_output(integration_input)
    data["final_activities"][0]["activity"]["pathway_mapping"][
        "care_need_ids"
    ] = []

    with pytest.raises(
        LLMResponseError,
        match=r"pathway_mapping\.care_need_ids",
    ):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v1",
        )


def test_integrator_rejects_material_single_source_safety_changes() -> None:
    result, _ = _result()
    source_input = _integration_inputs(result)[0]
    integration_input = _input_with_activities(
        source_input, [source_input.revised_activities[0]]
    )
    data = _retained_output(integration_input)
    data["final_activities"][0]["activity"]["completion_and_safety"][
        "completion_criteria"
    ][0] += " within 4 hours"

    with pytest.raises(
        LLMResponseError,
        match=r"completion_and_safety\.completion_criteria",
    ):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v1",
        )


def test_required_integrator_flow_becomes_the_handoff_temporal_edge() -> None:
    result, _ = _result()
    source_input = _integration_inputs(result)[0]
    first = copy.deepcopy(source_input.revised_activities[0])
    second = copy.deepcopy(first)
    second.activity_id = first.activity_id + ":successor"
    second.activity_name = first.activity_name + " follow-on"
    second.sequence += 1
    integration_input = _input_with_activities(source_input, [first, second])
    plan = parse_route_integration(
        _retained_output(integration_input, serial=True),
        integration_input=integration_input,
        prompt_version="test-v1",
    )
    frozen_ids = {
        first.activity_id: "frozen-first",
        second.activity_id: "frozen-second",
    }

    edges = _build_temporal_edges(
        [plan],
        source_to_frozen_id=frozen_ids,
    )

    assert len(edges) == 1
    assert edges[0].predecessor_activity_id == "frozen-first"
    assert edges[0].successor_activity_id == "frozen-second"
    assert edges[0].relation == "finish_to_start"
    assert edges[0].provenance == (
        f"route_mdt_activity_integration:{integration_input.route_id}"
    )
