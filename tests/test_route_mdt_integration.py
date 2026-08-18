from __future__ import annotations

import copy
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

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
from pathway_agent.clinical_plan.domain.clinical_handoff import _build_temporal_edges
from pathway_agent.clinical_plan.domain.mdt_integration import (
    MDTRouteIntegrationInput,
    build_mdt_route_integration_inputs,
)
from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    compute_route_integration_content_hash,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
)
from pathway_agent.shared.validation import LLMResponseError
from tests.structured_llm_stub import StructuredLLMStub

ROOT = Path(__file__).resolve().parents[1]


def _result(*, multiple_routes: bool = False):
    client = StructuredLLMStub(multiple_treatment_paths=multiple_routes)
    patient = json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text())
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


def _required_edge(first: str, second: str) -> dict:
    return {
        "from_activity_id": first,
        "to_activity_id": second,
        "relation": "required_before",
        "condition": "",
        "reason": "The predecessor provides a required result.",
    }


def _conditional_edge(first: str, second: str, condition: str) -> dict:
    return {
        "from_activity_id": first,
        "to_activity_id": second,
        "relation": "conditional_before",
        "condition": condition,
        "reason": "This directed path applies only under the stated condition.",
    }


def _retained_output(
    integration_input: MDTRouteIntegrationInput,
    *,
    serial: bool = False,
) -> dict:
    activity_ids = [item.activity_id for item in integration_input.revised_activities]
    edges = (
        [_required_edge(first, second) for first, second in pairwise(activity_ids)]
        if serial
        else []
    )
    return {
        "route_plan_summary": {
            "text": "The revised route activities were integrated into a clinical graph.",
        },
        "activity_decisions": [
            {
                "integration_action": "retained",
                "activity_id": activity_id,
            }
            for activity_id in activity_ids
        ],
        "activity_flow": {
            "edges": edges,
            "parallel_groups": [],
        },
        "unresolved_integration_issues": [],
    }


def test_integrator_v5_contract_uses_only_edges_and_parallel_groups() -> None:
    result, client = _result()
    integration_input = _integration_inputs(result)[0]
    schema = build_output_schema(integration_input).schema
    flow = schema["properties"]["activity_flow"]["properties"]
    edge_variants = flow["edges"]["items"]["anyOf"]
    edge_by_relation = {
        item["properties"]["relation"]["enum"][0]: item for item in edge_variants
    }
    variants = schema["properties"]["activity_decisions"]["items"]["anyOf"]
    variants_by_action = {
        item["properties"]["integration_action"]["enum"][0]: item for item in variants
    }
    Draft202012Validator(schema).validate(_retained_output(integration_input))

    assert MDTPlanIntegratorAgent.PROMPT_VERSION == (
        "route-mdt-activity-integrator-v5.0.0"
    )
    assert set(flow) == {"edges", "parallel_groups"}
    assert set(edge_by_relation) == {"required_before", "conditional_before"}
    assert edge_by_relation["required_before"]["properties"]["condition"]["enum"] == [
        ""
    ]
    assert (
        edge_by_relation["conditional_before"]["properties"]["condition"]["pattern"]
        == r"\S"
    )
    assert set(variants_by_action["retained"]["properties"]) == {
        "integration_action",
        "activity_id",
    }
    assert set(variants_by_action["select_canonical"]["properties"]) == {
        "integration_action",
        "activity_id",
        "source_activity_ids",
        "decision_reason",
    }
    prompt = " ".join(SYSTEM_PROMPT.split())
    assert "exactly two arrays: edges and parallel_groups" in prompt
    assert "A conditional activity is not automatically a branch" in prompt
    assert "A partial order is valid and preferred" in prompt
    assert (
        "Multiple outgoing conditional_before edges naturally express a split" in prompt
    )
    assert "Python derives graph entries, terminals, ordering layers" in prompt
    integration_calls = [
        call
        for call in client.calls
        if call["user_payload"]["stage"] == "route_mdt_activity_integration"
    ]
    assert set(
        integration_calls[0]["user_payload"]["required_output"]["activity_flow"]
    ) == {
        "edges",
        "parallel_groups",
    }


def test_integrator_schema_rejects_old_branch_flow_and_retained_content() -> None:
    result, _ = _result()
    integration_input = _integration_inputs(result)[0]
    validator = Draft202012Validator(build_output_schema(integration_input).schema)
    old = _retained_output(integration_input)
    old["activity_flow"] = {
        "entry_activity_ids": [integration_input.revised_activities[0].activity_id],
        "required_transitions": [],
        "conditional_branches": [],
        "parallel_groups": [],
        "terminal_activity_ids": [integration_input.revised_activities[-1].activity_id],
    }
    with pytest.raises(ValidationError):
        validator.validate(old)

    retained_content = _retained_output(integration_input)
    retained_content["activity_decisions"][0]["activity"] = (
        integration_input.revised_activities[0].to_dict()
    )
    with pytest.raises(ValidationError):
        validator.validate(retained_content)


def test_integrator_derives_entries_terminals_layers_and_linear_order() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    activities = list(source.revised_activities[:3])
    integration_input = _input_with_activities(source, activities)
    plan = parse_route_integration(
        _retained_output(integration_input, serial=True),
        integration_input=integration_input,
        prompt_version="test-v5",
    )

    ids = tuple(item.activity_id for item in activities)
    assert plan.activity_ids == list(ids)
    assert plan.activity_flow.activity_ids == ids
    assert plan.activity_flow.entry_activity_ids == ids[:1]
    assert plan.activity_flow.terminal_activity_ids == ids[-1:]
    assert plan.activity_flow.ordering_layers == tuple((item,) for item in ids)
    assert plan.activity_flow.linear_order == ids
    assert set(plan.activity_flow.to_dict()) == {"edges", "parallel_groups"}


def test_integrator_accepts_partial_order_without_forcing_parallel_or_branch() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    activities = list(source.revised_activities[:3])
    integration_input = _input_with_activities(source, activities)
    data = _retained_output(integration_input)
    data["activity_flow"]["edges"] = [
        _required_edge(activities[0].activity_id, activities[2].activity_id)
    ]

    plan = parse_route_integration(
        data,
        integration_input=integration_input,
        prompt_version="test-v5",
    )

    assert set(plan.activity_flow.entry_activity_ids) == {
        activities[0].activity_id,
        activities[1].activity_id,
    }
    assert plan.activity_flow.ordering_layers[0] == (
        activities[0].activity_id,
        activities[1].activity_id,
    )
    assert plan.activity_flow.parallel_groups == ()


def test_integrator_validation_accepts_checkpoint_restored_ordering_lists() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    integration_input = _input_with_activities(source, source.revised_activities[:3])
    plan = parse_route_integration(
        _retained_output(integration_input, serial=True),
        integration_input=integration_input,
        prompt_version="test-v5",
    )
    plan.activity_flow = replace(
        plan.activity_flow,
        activity_ids=list(plan.activity_flow.activity_ids),
        entry_activity_ids=list(plan.activity_flow.entry_activity_ids),
        terminal_activity_ids=list(plan.activity_flow.terminal_activity_ids),
        ordering_layers=[list(layer) for layer in plan.activity_flow.ordering_layers],
    )

    plan.validate()


def test_integrator_models_optional_path_and_rejoin_with_conditional_edges() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    activities = [copy.deepcopy(item) for item in source.revised_activities[:4]]
    condition = "If postoperative deterioration occurs"
    activities[2].activation_status = ActivityActivationStatus.CONDITIONAL
    activities[2].activation_condition = condition
    integration_input = _input_with_activities(source, activities)
    ids = [item.activity_id for item in activities]
    data = _retained_output(integration_input)
    data["activity_flow"]["edges"] = [
        _required_edge(ids[0], ids[1]),
        _required_edge(ids[1], ids[3]),
        _conditional_edge(ids[1], ids[2], condition),
        _conditional_edge(ids[2], ids[3], condition),
    ]

    plan = parse_route_integration(
        data,
        integration_input=integration_input,
        prompt_version="test-v5",
    )

    assert [edge.relation for edge in plan.activity_flow.edges] == [
        "required_before",
        "required_before",
        "conditional_before",
        "conditional_before",
    ]
    assert plan.activity_flow.entry_activity_ids == (ids[0],)
    assert plan.activity_flow.terminal_activity_ids == (ids[3],)
    assert plan.activity_flow.linear_order == tuple(ids)


@pytest.mark.parametrize(
    ("relation", "condition", "match"),
    [
        ("required_before", "If needed", "cannot carry a condition"),
        ("conditional_before", "", "requires a condition"),
    ],
)
def test_integrator_enforces_relation_condition_contract(
    relation: str,
    condition: str,
    match: str,
) -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    integration_input = _input_with_activities(source, source.revised_activities[:2])
    ids = [item.activity_id for item in integration_input.revised_activities]
    data = _retained_output(integration_input)
    data["activity_flow"]["edges"] = [
        {
            "from_activity_id": ids[0],
            "to_activity_id": ids[1],
            "relation": relation,
            "condition": condition,
            "reason": "Invalid relation and condition combination.",
        }
    ]

    with pytest.raises(LLMResponseError, match=match):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v5",
        )


def test_integrator_rejects_cycle() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    integration_input = _input_with_activities(source, source.revised_activities[:2])
    ids = [item.activity_id for item in integration_input.revised_activities]
    data = _retained_output(integration_input)
    data["activity_flow"]["edges"] = [
        _required_edge(ids[0], ids[1]),
        _required_edge(ids[1], ids[0]),
    ]

    with pytest.raises(LLMResponseError, match="contains a cycle"):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v5",
        )


def test_integrator_rejects_parallel_group_with_direct_or_indirect_path() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    activities = list(source.revised_activities[:3])
    integration_input = _input_with_activities(source, activities)
    data = _retained_output(integration_input, serial=True)
    data["activity_flow"]["parallel_groups"] = [
        {
            "activity_ids": [activities[0].activity_id, activities[2].activity_id],
            "reason": "Invalid overlap authorisation.",
        }
    ]

    with pytest.raises(LLMResponseError, match="conflicts with an activity-flow path"):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v5",
        )


def test_integrator_retries_cumulative_domain_validation_failures() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    integration_input = _input_with_activities(source, source.revised_activities[:2])
    valid = _retained_output(integration_input, serial=True)
    ids = [item.activity_id for item in integration_input.revised_activities]
    invalid_cycle = copy.deepcopy(valid)
    invalid_cycle["activity_flow"]["edges"].append(_required_edge(ids[1], ids[0]))
    invalid_parallel = copy.deepcopy(valid)
    invalid_parallel["activity_flow"]["parallel_groups"] = [
        {"activity_ids": ids, "reason": "Invalid overlap authorisation."}
    ]

    class RetryClient:
        def __init__(self) -> None:
            self.responses = [invalid_cycle, invalid_parallel, valid]
            self.calls: list[dict] = []

        def complete_json(self, **kwargs):
            self.calls.append(copy.deepcopy(kwargs))
            return self.responses.pop(0)

    client = RetryClient()
    plan = MDTPlanIntegratorAgent(llm_client=client).run(integration_input)

    assert plan.activity_ids == ids
    assert len(client.calls) == 3
    assert "correction_context" not in client.calls[0]["user_payload"]
    assert (
        "contains a cycle"
        in client.calls[1]["user_payload"]["correction_context"]["validation_failures"][
            0
        ]
    )
    assert (
        len(
            client.calls[2]["user_payload"]["correction_context"]["validation_failures"]
        )
        == 2
    )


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


def test_integrator_selects_unchanged_canonical_and_suppresses_duplicate() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    canonical = copy.deepcopy(source.revised_activities[0])
    duplicate = copy.deepcopy(canonical)
    duplicate.activity_id += ":duplicate"
    duplicate.sequence += 1
    integration_input = _input_with_activities(source, [canonical, duplicate])
    data = _retained_output(_input_with_activities(source, [canonical]))
    data["activity_decisions"][0] = {
        "integration_action": "select_canonical",
        "activity_id": canonical.activity_id,
        "source_activity_ids": [canonical.activity_id, duplicate.activity_id],
        "decision_reason": "Both sources describe the same complete activity.",
    }
    Draft202012Validator(build_output_schema(integration_input).schema).validate(data)

    plan = parse_route_integration(
        data,
        integration_input=integration_input,
        prompt_version="test-v5",
    )

    assert plan.activity_ids == [canonical.activity_id]
    assert plan.final_activities[0].to_dict() == canonical.to_dict()
    assert plan.activity_lineage[0].suppressed_activity_ids == (duplicate.activity_id,)
    assert plan.integration_changes[0].field_changes == ()


def test_integrator_rejects_duplicate_activity_decision() -> None:
    result, _ = _result()
    integration_input = _integration_inputs(result)[0]
    data = _retained_output(integration_input)
    data["activity_decisions"].insert(1, copy.deepcopy(data["activity_decisions"][0]))

    with pytest.raises(LLMResponseError, match="repeated final activity decision"):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v5",
        )


def test_integrator_rejects_suppressed_source_id_in_activity_flow() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    canonical = copy.deepcopy(source.revised_activities[0])
    duplicate = copy.deepcopy(canonical)
    duplicate.activity_id += ":duplicate"
    duplicate.sequence += 1
    integration_input = _input_with_activities(source, [canonical, duplicate])
    data = _retained_output(integration_input)
    data["activity_decisions"] = [
        {
            "integration_action": "select_canonical",
            "activity_id": canonical.activity_id,
            "source_activity_ids": [canonical.activity_id, duplicate.activity_id],
            "decision_reason": "Both sources describe the same activity.",
        }
    ]
    data["activity_flow"]["edges"] = [
        _required_edge(duplicate.activity_id, canonical.activity_id)
    ]

    with pytest.raises(LLMResponseError, match="references unknown IDs"):
        parse_route_integration(
            data,
            integration_input=integration_input,
            prompt_version="test-v5",
        )


def test_integrator_materialises_only_declared_source_bounded_consolidation() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    canonical = copy.deepcopy(source.revised_activities[0])
    duplicate = copy.deepcopy(canonical)
    duplicate.activity_id += ":duplicate"
    duplicate.sequence += 1
    duplicate.clinical_rationale += " Complementary source context."
    integration_input = _input_with_activities(source, [canonical, duplicate])
    data = _retained_output(_input_with_activities(source, [canonical]))
    data["activity_decisions"][0] = {
        "integration_action": "consolidate_duplicates",
        "activity_id": canonical.activity_id,
        "source_activity_ids": [canonical.activity_id, duplicate.activity_id],
        "decision_reason": "Both sources describe the same clinical action.",
        "field_changes": [
            {
                "field_path": "clinical_rationale",
                "operation": "select_source_value",
                "source_activity_ids": [duplicate.activity_id],
                "reason": "The duplicate contains the more complete rationale.",
            }
        ],
        "activity": duplicate.to_dict(),
    }
    Draft202012Validator(build_output_schema(integration_input).schema).validate(data)

    plan = parse_route_integration(
        data,
        integration_input=integration_input,
        prompt_version="test-v5",
    )

    assert plan.final_activities[0].clinical_rationale == duplicate.clinical_rationale
    assert plan.activity_lineage[0].changed_fields == ("clinical_rationale",)
    assert plan.integration_changes[0].decision_reason == (
        "Both sources describe the same clinical action."
    )


def test_only_required_before_edge_becomes_handoff_temporal_edge() -> None:
    result, _ = _result()
    source = _integration_inputs(result)[0]
    activities = [copy.deepcopy(source.revised_activities[0]) for _ in range(3)]
    for position, activity in enumerate(activities):
        activity.activity_id += f":{position}"
        activity.sequence += position
    activities[2].activation_status = ActivityActivationStatus.CONDITIONAL
    activities[2].activation_condition = "If escalation is required"
    integration_input = _input_with_activities(source, activities)
    data = _retained_output(integration_input)
    data["activity_flow"]["edges"] = [
        _required_edge(activities[0].activity_id, activities[1].activity_id),
        _conditional_edge(
            activities[1].activity_id,
            activities[2].activity_id,
            activities[2].activation_condition,
        ),
    ]
    plan = parse_route_integration(
        data,
        integration_input=integration_input,
        prompt_version="test-v5",
    )
    source_to_frozen_id = {
        activity.activity_id: f"frozen-{position}"
        for position, activity in enumerate(activities)
    }
    edges = _build_temporal_edges(
        [plan],
        source_to_frozen_id=source_to_frozen_id,
    )

    assert len(edges) == 1
    assert edges[0].predecessor_activity_id == "frozen-0"
    assert edges[0].successor_activity_id == "frozen-1"
    assert edges[0].relation == "finish_to_start"
