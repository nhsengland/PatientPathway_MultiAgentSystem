from __future__ import annotations

import asyncio
from pathlib import Path

from google.protobuf.json_format import MessageToDict
from starlette.testclient import TestClient

from pathway_agent.clinical_plan.api import generate_treatment_plan
from pathway_agent.clinical_plan.graph.builder import build_clinical_graph
from pathway_agent.clinical_plan.graph.state import merge_contributions
from pathway_agent.protocols.a2a.cards import (
    clinical_agent_card,
    resource_agent_card,
)
from pathway_agent.protocols.a2a.server import create_a2a_app
from pathway_agent.resource_management.graph.builder import build_resource_graph
from pathway_agent.resource_management.graph.state import merge_by_key


def test_clinical_graph_contains_generation_and_mdt_send_nodes() -> None:
    nodes = set(build_clinical_graph().get_graph().nodes)
    assert {
        "derive_agent_team",
        "run_specialist",
        "build_mdt_review_snapshot",
        "run_mdt_peer_review",
        "collect_mdt_peer_review_panels",
        "run_mdt_revision",
        "assemble_revised_contributions",
        "validate_revised_contributions",
        "build_frozen_handoff",
    } <= nodes
    assert {
        "pathway_coverage_audit",
        "prepare_correction",
        "correct_services",
        "correct_specialist",
        "validate_final_plan",
    }.isdisjoint(nodes)


def test_resource_graph_contains_all_request_and_commit_nodes() -> None:
    nodes = set(build_resource_graph().get_graph().nodes)
    assert {
        "prepare_plan",
        "prepare_resource_event",
        "prepare_condition_activation",
        "run_duration_agent",
        "run_resource_agent",
        "solve_schedule",
        "policy_guard",
        "commit_result",
    } <= nodes


def test_fanout_reducers_merge_by_stable_domain_identity() -> None:
    left = {"a": 1, "b": 2}
    right = {"b": 3, "c": 4}
    assert merge_by_key(left, right) == {"a": 1, "b": 3, "c": 4}
    assert merge_contributions(left, right) == {"a": 1, "b": 3, "c": 4}


def test_sync_facade_rejects_an_active_event_loop() -> None:
    async def invoke() -> None:
        try:
            generate_treatment_plan({})
        except RuntimeError as exc:
            assert "async clinical API" in str(exc)
        else:
            raise AssertionError("sync API accepted an active event loop")

    asyncio.run(invoke())


def test_agent_cards_publish_only_a2a_1_http_json() -> None:
    for card in (
        clinical_agent_card("http://localhost:8101"),
        resource_agent_card("http://localhost:8102"),
    ):
        payload = MessageToDict(card)
        assert payload["supportedInterfaces"] == [
            {
                "url": payload["supportedInterfaces"][0]["url"],
                "protocolBinding": "HTTP+JSON",
                "protocolVersion": "1.0",
            }
        ]
        assert payload["capabilities"]["streaming"] is True
        assert payload["capabilities"]["pushNotifications"] is False


def test_a2a_invalid_graph_request_is_a_failed_task_without_artifact(
    tmp_path: Path,
) -> None:
    app = create_a2a_app("clinical", task_database=tmp_path / "clinical-a2a.sqlite3")
    with TestClient(app) as client:
        response = client.post(
            "/message:send",
            headers={"A2A-Version": "1.0"},
            json={
                "message": {
                    "messageId": "invalid-request",
                    "role": "ROLE_USER",
                    "parts": [
                        {
                            "data": {"missing": "patient_case"},
                            "mediaType": "application/json",
                        }
                    ],
                },
                "configuration": {"returnImmediately": False},
            },
        )
    assert response.status_code == 200
    task = response.json()["task"]
    assert task["status"]["state"] == "TASK_STATE_FAILED"
    assert "artifacts" not in task
