from __future__ import annotations

from pathway_agent.clinical_plan.api import generate_treatment_plan_for_case
from pathway_agent.clinical_plan.graph.builder import build_clinical_graph
from tests.structured_llm_stub import StructuredLLMStub


def test_clinical_graph_contains_mdt_peer_review_and_revision_round() -> None:
    graph = build_clinical_graph().get_graph()
    nodes = set(graph.nodes)
    assert {
        "build_mdt_review_snapshot",
        "run_mdt_peer_review",
        "collect_mdt_peer_review_panels",
        "run_mdt_revision",
        "assemble_revised_contributions",
        "validate_revised_contributions",
    } <= nodes

    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert {
        ("validate_contributions", "build_mdt_review_snapshot"),
        ("build_mdt_review_snapshot", "run_mdt_peer_review"),
        ("run_mdt_peer_review", "collect_mdt_peer_review_panels"),
        ("collect_mdt_peer_review_panels", "run_mdt_revision"),
        ("run_mdt_revision", "assemble_revised_contributions"),
        ("assemble_revised_contributions", "validate_revised_contributions"),
        ("validate_revised_contributions", "build_route_integration_inputs"),
        ("build_route_integration_inputs", "run_route_mdt_integration"),
        ("run_route_mdt_integration", "collect_route_integrations"),
        ("collect_route_integrations", "assemble_final_clinical_plan"),
        ("assemble_final_clinical_plan", "semantic_firewall"),
    } <= edges
    assert {
        "pathway_coverage_audit",
        "prepare_correction",
        "correct_services",
        "correct_specialist",
        "validate_final_plan",
    }.isdisjoint(nodes)


def test_graph_runs_one_complete_source_attributed_mdt_round() -> None:
    client = StructuredLLMStub()
    result = generate_treatment_plan_for_case(
        "clinical_data1.json",
        llm_client=client,
    )
    stages = [call["user_payload"]["stage"] for call in client.calls]
    peer_review_indexes = [
        index for index, stage in enumerate(stages) if stage == "mdt_peer_review"
    ]
    revision_indexes = [
        index
        for index, stage in enumerate(stages)
        if stage == "mdt_peer_review_revision"
    ]

    assert peer_review_indexes
    assert revision_indexes
    assert "route_pathway_coverage_audit" not in stages
    assert max(
        index
        for index, stage in enumerate(stages)
        if stage == "clinical_activity_generation"
    ) < min(peer_review_indexes)
    assert max(peer_review_indexes) < min(revision_indexes)
    integration_indexes = [
        index
        for index, stage in enumerate(stages)
        if stage == "route_mdt_activity_integration"
    ]
    assert integration_indexes
    assert max(revision_indexes) < min(integration_indexes)
    assert len(integration_indexes) == len(result.pathway_frame.routes)

    expected_task_count = sum(
        len(panel.opinions) for panel in result.mdt_peer_review_panels
    )
    assert len(peer_review_indexes) == expected_task_count
    assert len(revision_indexes) == expected_task_count
    assert len(result.clinical_agent_route_revisions) == expected_task_count

    snapshot_id = result.mdt_review_snapshot["snapshot_id"]
    snapshot_hash = result.mdt_review_snapshot["content_hash"]
    assert all(panel.snapshot_id == snapshot_id for panel in result.mdt_peer_review_panels)
    assert all(
        panel.snapshot_content_hash == snapshot_hash
        for panel in result.mdt_peer_review_panels
    )
    assert all(
        revision.source_snapshot_id == snapshot_id
        and revision.source_snapshot_content_hash == snapshot_hash
        for revision in result.clinical_agent_route_revisions
    )

    revised_activity_ids = {
        activity.activity_id
        for contribution in result.specialist_contributions
        for activity in contribution.activities
    }
    assert revised_activity_ids == {
        activity.activity_id for activity in result.final_plan.integrated_activities
    }
    serialised = result.to_dict()
    assert serialised["mdt_review_snapshot"]["snapshot_id"] == snapshot_id
    assert len(serialised["mdt_peer_review_panels"]) == len(
        result.mdt_peer_review_panels
    )
    assert len(serialised["clinical_agent_route_revisions"]) == expected_task_count


def test_graph_fans_out_review_and_revision_per_route_agent() -> None:
    client = StructuredLLMStub(multiple_treatment_paths=True)
    result = generate_treatment_plan_for_case(
        "clinical_data1.json",
        llm_client=client,
    )

    expected_tasks = {
        (panel.route_id, opinion.reviewer_agent_id)
        for panel in result.mdt_peer_review_panels
        for opinion in panel.opinions
    }
    review_tasks = {
        (
            call["user_payload"]["review_input"]["route_id"],
            call["user_payload"]["reviewer_context"]["agent_id"],
        )
        for call in client.calls
        if call["user_payload"]["stage"] == "mdt_peer_review"
    }
    revision_tasks = {
        (
            call["user_payload"]["revision_input"]["route_id"],
            call["user_payload"]["reviser_context"]["agent_id"],
        )
        for call in client.calls
        if call["user_payload"]["stage"] == "mdt_peer_review_revision"
    }
    result_tasks = {
        (revision.route_id, revision.agent_id)
        for revision in result.clinical_agent_route_revisions
    }

    assert len(result.pathway_frame.routes) == 2
    assert review_tasks == revision_tasks == result_tasks == expected_tasks
    assert len(review_tasks) == sum(
        len(panel.opinions) for panel in result.mdt_peer_review_panels
    )
