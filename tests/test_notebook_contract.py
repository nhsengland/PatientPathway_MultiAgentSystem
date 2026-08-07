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


def test_clinical_notebook_awaits_the_public_graph_api() -> None:
    code = _code("clinical_plan.ipynb")
    assert "await agenerate_treatment_plan_for_case(" in code
    assert "build_default_llm_client" in code
    assert "frozen_resource_handoff" in code
    assert "pathway_coverage_audit_history" in code
    assert "semantic_validation" in code
    assert "PATHWAY_AGENT_PLANNING_ANCHOR" in code
    assert "Pipeline" not in code
    assert ".application" not in code
    assert "Thread" not in code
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
