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


def test_clinical_notebook_connects_service_identification_after_architect() -> None:
    notebook = json.loads((ROOT / "notebooks/clinical_plan.ipynb").read_text())
    code = _code("clinical_plan.ipynb")

    assert [cell.get("id") for cell in notebook["cells"]] == [
        "clinical-overview",
        "clinical-setup",
        "pathway-architect-heading",
        "pathway-architect-run",
        "service-identification-heading",
        "service-identification-run",
        "clinical-agent-activities-heading",
        "clinical-agent-activities",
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
    assert "derive_clinical_agent_team" not in code
    assert "clinical_agent_team" not in code
    assert "ClinicalAgent(" in code
    assert "clinical_agent_tasks" in code
    assert "services_for_route(route.route_id)" in code
    assert "run_route_clinical_agent" in code
    assert '"route_outputs": route_outputs' in code
    assert "clinical_agent_outputs" in code
    assert "contribution.to_dict()" in code
    assert "PathwayCoverageAuditAgent" not in code
    assert "frozen_resource_handoff" not in code
    assert "pathway_coverage_audit_history" not in code
    assert "Pipeline" not in code
    assert ".application" not in code
    assert "ThreadPoolExecutor" in code
    assert "asyncio.run" not in code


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
