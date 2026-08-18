from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _code(name: str) -> str:
    notebook = json.loads((ROOT / "notebooks" / name).read_text())
    code = "\n\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    compile(code, f"notebooks/{name}", "exec", flags=0x2000)
    return code


def _cell_code(name: str, cell_id: str) -> str:
    notebook = json.loads((ROOT / "notebooks" / name).read_text())
    cell = next(item for item in notebook["cells"] if item.get("id") == cell_id)
    return "".join(cell["source"])


def test_clinical_notebook_connects_service_identification_after_architect() -> None:
    notebook = json.loads((ROOT / "notebooks/clinical_plan.ipynb").read_text())
    code = _code("clinical_plan.ipynb")

    material_cells = [
        cell
        for cell in notebook["cells"]
        if cell["cell_type"] != "code" or "".join(cell["source"]).strip()
    ]
    assert [cell.get("id") for cell in material_cells] == [
        "clinical-overview",
        "clinical-setup",
        "pathway-architect-heading",
        "pathway-architect-run",
        "service-identification-heading",
        "service-identification-run",
        "clinical-agent-activities-heading",
        "clinical-agent-activities",
        "mdt-review-snapshot-heading",
        "mdt-review-snapshot",
        "clinical-agent-peer-review-heading",
        "clinical-agent-peer-review",
        "clinical-agent-revision-heading",
        "clinical-agent-revision",
        "mdt-route-integrator-heading",
        "mdt-route-integrator-v5-reload",
        "mdt-route-integrator-direct",
        "integrated-clinical-handoff-heading",
        "integrated-clinical-handoff-export",
    ]
    assert "ClinicalPathwayArchitectAgent" in code
    assert ".run(patient_state)" in code
    assert "pathway_frame.to_dict()" in code
    assert "build_default_llm_client" in code
    assert "ServiceIdentificationAgent" in code
    assert ").run(patient_state, pathway_frame)" in code
    assert "service_identification.to_dict()" in code
    assert "agenerate_treatment_plan_for_case" not in code
    assert "load_default_clinical_registry" in code
    assert "derive_clinical_agent_team" in code
    assert "clinical_agent_team" in code
    assert "ClinicalAgent(" in code
    assert "clinical_agent_tasks" in code
    assert "generate_clinical_agent_activities" in code
    assert ").generate_activities(" in code
    assert "clinical_agent_outputs" in code
    assert "contribution.to_dict()" in code
    assert "build_mdt_review_snapshot" in code
    assert "mdt_review_snapshot" in code
    assert "mdt_review_snapshot.to_dict()" in code
    assert "build_mdt_route_review_inputs" in code
    assert "mdt_route_review_inputs" in code
    assert "run_clinical_agent_peer_review" in code
    assert ").peer_review(route_input)" in code
    assert "build_mdt_peer_review_panel" in code
    assert "mdt_peer_review_panels" in code
    assert "mdt_peer_review_outputs" in code
    assert "build_mdt_route_agent_revision_input" in code
    assert "mdt_route_agent_revision_inputs" in code
    assert "run_clinical_agent_revision" in code
    assert ").revise_after_peer_review(revision_input)" in code
    assert "clinical_agent_revision_results" in code
    assert "clinical_agent_route_revisions" in code
    assert "mdt_revision_outputs" in code
    assert "MDTPlanIntegratorAgent" in code
    assert "activity_ordering" in code
    assert "activity_flow_normalization" not in code
    assert "route-mdt-activity-integrator-v5.0.0" in code
    assert "assemble_clinical_treatment_plan" in code
    assert "build_integrated_clinical_handoff" in code
    assert "save_integrated_clinical_handoff_json" in code
    assert "INTEGRATED_CLINICAL_HANDOFF_PATH" in code
    assert "PathwayCoverageAuditAgent" not in code
    assert "frozen_resource_handoff" not in code
    assert "pathway_coverage_audit_history" not in code
    assert "Pipeline" not in code
    assert ".application" not in code
    assert "ThreadPoolExecutor" in code
    assert "asyncio.run" not in code

    integrator_cell = _cell_code(
        "clinical_plan.ipynb", "mdt-route-integrator-direct"
    )
    handoff_cell = _cell_code(
        "clinical_plan.ipynb", "integrated-clinical-handoff-export"
    )
    assert '"route_integrations": mdt_route_integration_outputs' in integrator_cell
    assert '"route_integration_inputs"' not in integrator_cell
    assert '"final_clinical_plan"' not in integrator_cell
    assert "assemble_clinical_treatment_plan" not in integrator_cell
    assert "assemble_clinical_treatment_plan" in handoff_cell


def test_clinical_graph_notebook_runs_mdt_flow_without_coverage_audit() -> None:
    code = _code("clinical_plan_graph.ipynb")

    assert "build_clinical_graph" in code
    assert "clinical_graph.astream" in code
    assert '"validate_contributions"' in code
    assert '"build_mdt_review_snapshot"' in code
    assert '"run_mdt_peer_review"' in code
    assert '"run_mdt_revision"' in code
    assert "build_integrated_clinical_handoff" in code
    assert "save_integrated_clinical_handoff_json" in code
    assert "INTEGRATED_CLINICAL_HANDOFF_PATH" in code
    assert "pathway_coverage_audit" not in code
    assert "audit_round" not in code
    assert "correction_history" not in code
    assert "correct_services" not in code
    assert "correct_specialist" not in code

    integrator_cell = _cell_code(
        "clinical_plan_graph.ipynb", "mdt-route-integration-graph-run"
    )
    handoff_cell = _cell_code(
        "clinical_plan_graph.ipynb", "integrated-clinical-handoff-graph-export"
    )
    assert '"route_integrations"' in integrator_cell
    assert '"route_integration_inputs"' not in integrator_cell
    assert "show_stage_trace=False" in integrator_cell
    assert "final_plan_state = await run_graph_stage" in handoff_cell
    assert "show_stage_trace=False" in handoff_cell


def test_resource_notebook_only_consumes_the_frozen_handoff_graph_api() -> None:
    code = _code("resource_management_plan.ipynb")
    assert "FrozenClinicalPlanHandoffV7.from_dict" in code
    assert "await agenerate_resource_plan(" in code
    assert "duration_decisions" in code
    assert "domain_contributions" in code
    assert "solver_candidate_proposals" in code
    assert "agent_traces" in code
    assert "mcp_calls" in code
    assert "patient_journey" in code
    assert "site_manager_actions" in code
    assert "conflict_certificate" in code
    assert "generate_treatment_plan" not in code
    assert "Pipeline" not in code
    assert ".application" not in code
    assert "ReadOnlyPlanningMCPService" not in code
    assert "asyncio.run" not in code
