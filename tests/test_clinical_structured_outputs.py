from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from pathway_agent import generate_treatment_plan
from pathway_agent.shared.llm.client import StrictJSONSchema
from tests.structured_llm_stub import StructuredLLMStub

ROOT = Path(__file__).resolve().parents[1]


def _load_surgical_case() -> dict[str, Any]:
    return json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text())


def _assert_strict_object_contract(node: Any) -> None:
    if not isinstance(node, dict):
        return
    node_type = node.get("type")
    if node_type == "object" or (isinstance(node_type, list) and "object" in node_type):
        properties = node["properties"]
        assert set(node["required"]) == set(properties)
        assert node["additionalProperties"] is False
        for child in properties.values():
            _assert_strict_object_contract(child)
    for child in node.get("$defs", {}).values():
        _assert_strict_object_contract(child)
    if isinstance(node.get("items"), dict):
        _assert_strict_object_contract(node["items"])
    for child in node.get("anyOf", []):
        _assert_strict_object_contract(child)


def _enum_value_count(node: Any) -> int:
    if isinstance(node, dict):
        return len(node.get("enum", [])) + sum(
            _enum_value_count(value) for value in node.values()
        )
    if isinstance(node, list):
        return sum(_enum_value_count(value) for value in node)
    return 0


def test_every_clinical_stage_supplies_a_valid_strict_output_schema() -> None:
    client = StructuredLLMStub()

    result = generate_treatment_plan(_load_surgical_case(), llm_client=client)

    assert result.final_validation.valid
    stages = {call["user_payload"]["stage"] for call in client.calls}
    assert {
        "clinical_pathway_architecture",
        "service_identification",
        "specialist_contribution",
        "pathway_coverage_audit",
        "mdt_plan_integration",
    } <= stages
    for call in client.calls:
        schema = call["output_schema"]
        assert isinstance(schema, StrictJSONSchema)
        Draft202012Validator.check_schema(schema.schema)
        assert schema.text_format()["strict"] is True
        assert "anyOf" not in schema.schema
        assert _enum_value_count(schema.schema) <= 1_000
        _assert_strict_object_contract(schema.schema)


def test_schema_corrections_reuse_the_original_strict_contract() -> None:
    client = StructuredLLMStub(
        architect_schema_correction_duplicate_routes_once=True,
        invalid_candidate_once=True,
        invalid_clinical_activity_once=True,
    )

    result = generate_treatment_plan(_load_surgical_case(), llm_client=client)

    assert result.final_validation.valid
    by_stage: dict[str, list[dict[str, Any]]] = {}
    for call in client.calls:
        by_stage.setdefault(call["user_payload"]["stage"], []).append(call)

    assert (
        by_stage["clinical_pathway_architecture_schema_correction"][0]["output_schema"]
        is by_stage["clinical_pathway_architecture"][0]["output_schema"]
    )
    assert (
        by_stage["service_identification_correction"][0]["output_schema"]
        is by_stage["service_identification"][0]["output_schema"]
    )

    specialist_correction = by_stage["specialist_contribution_correction"][0]
    corrected_agent_id = specialist_correction["user_payload"]["selected_agent"][
        "agent_id"
    ]
    original_specialist = next(
        call
        for call in by_stage["specialist_contribution"]
        if call["user_payload"]["selected_agent"]["agent_id"] == corrected_agent_id
    )
    assert (
        specialist_correction["output_schema"] is original_specialist["output_schema"]
    )
