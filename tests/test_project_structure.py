from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "pathway_agent"
MAX_AGENT_GRAPH_MODULE_LINES = 900
AGENT_PACKAGE_MODULES = {
    "agent.py",
    "output_schema.py",
    "parser.py",
    "prompt.py",
}
CLINICAL_AGENT_MODE_MODULES = {
    "__init__.py",
    "output_schema.py",
    "parser.py",
    "prompt.py",
}


def test_shared_paths_resolve_from_the_project_package() -> None:
    from pathway_agent.shared.paths import DATA_ROOT, PROJECT_ROOT

    assert PROJECT_ROOT == ROOT
    assert DATA_ROOT == ROOT / "data"


def test_planning_stages_have_explicit_package_boundaries() -> None:
    assert (PACKAGE_ROOT / "clinical_plan" / "__init__.py").is_file()
    assert (PACKAGE_ROOT / "resource_management" / "__init__.py").is_file()
    assert (PACKAGE_ROOT / "shared" / "__init__.py").is_file()
    assert (PACKAGE_ROOT / "integration.py").is_file()

    removed_mixed_boundaries = {
        "agents",
        "application",
        "domain",
        "infrastructure",
        "utils",
        "workflow",
    }
    assert not removed_mixed_boundaries.intersection(
        path.name for path in PACKAGE_ROOT.iterdir() if path.is_dir()
    )

    resource_root = PACKAGE_ROOT / "resource_management"
    resource_layers = {
        "agents",
        "domain",
        "graph",
        "infrastructure",
        "orchestration",
    }
    assert resource_layers == {
        path.name
        for path in resource_root.iterdir()
        if path.is_dir() and not path.name.startswith("__")
    }
    assert {path.name for path in resource_root.glob("*.py")} == {
        "__init__.py",
        "api.py",
        "evaluation.py",
    }
    assert (PACKAGE_ROOT / "protocols" / "a2a" / "server.py").is_file()
    assert (PACKAGE_ROOT / "runtime" / "checkpoints.py").is_file()


def test_source_uses_only_current_package_paths() -> None:
    retired_imports = (
        "pathway_agent.agents",
        "pathway_agent.application",
        "pathway_agent.domain",
        "pathway_agent.infrastructure",
        "pathway_agent.utils",
        "pathway_agent.workflow",
        "pathway_agent.resource_management.agent_contracts",
        "pathway_agent.resource_management.prompt_agents",
        "pathway_agent.resource_management.models",
        "pathway_agent.resource_management.pipeline",
        "pathway_agent.resource_management.service",
        "pathway_agent.resource_management.data",
        "pathway_agent.resource_management.mcp",
        "pathway_agent.resource_management.agents.contracts",
        "pathway_agent.resource_management.agents.coordination",
        "pathway_agent.resource_management.agents.domains",
        "pathway_agent.resource_management.agents.duration",
        "pathway_agent.resource_management.agents.planning",
        "pathway_agent.resource_management.agents.prompt_runtime",
        "pathway_agent.resource_management.agents.prompt_validation",
        "pathway_agent.resource_management.graph.engine",
        "pathway_agent.resource_management.graph.support",
        ".app" + "lication.",
    )
    offenders: list[str] = []
    source_paths = (
        *PACKAGE_ROOT.rglob("*.py"),
        *Path(__file__).parent.rglob("*.py"),
    )
    for path in sorted(source_paths):
        if path == Path(__file__):
            continue
        text = path.read_text(encoding="utf-8")
        for retired_import in retired_imports:
            if retired_import in text:
                offenders.append(f"{path.relative_to(ROOT)}: {retired_import}")
    assert not offenders, "\n".join(offenders)


def test_agent_and_graph_modules_remain_focused() -> None:
    """Keep orchestration modules small enough to review as one responsibility."""

    source_roots = (
        PACKAGE_ROOT / "clinical_plan" / "agents",
        PACKAGE_ROOT / "clinical_plan" / "graph",
        PACKAGE_ROOT / "resource_management" / "agents",
        PACKAGE_ROOT / "resource_management" / "graph",
        PACKAGE_ROOT / "resource_management" / "orchestration",
    )
    offenders: list[str] = []
    for source_root in source_roots:
        for path in sorted(source_root.rglob("*.py")):
            line_count = len(path.read_text(encoding="utf-8").splitlines())
            if line_count > MAX_AGENT_GRAPH_MODULE_LINES:
                offenders.append(
                    f"{path.relative_to(ROOT)}: {line_count} lines "
                    f"(limit {MAX_AGENT_GRAPH_MODULE_LINES})"
                )
    assert not offenders, "\n".join(offenders)


def test_each_agent_has_one_predictable_package_shape() -> None:
    agent_roots = (
        PACKAGE_ROOT / "clinical_plan" / "agents",
        PACKAGE_ROOT / "resource_management" / "agents",
    )
    offenders: list[str] = []
    for agent_root in agent_roots:
        for package in sorted(agent_root.iterdir()):
            if not package.is_dir() or package.name.startswith(("_", "__")):
                continue
            if package.name == "clinical_agent":
                top_level_modules = {path.name for path in package.glob("*.py")}
                if top_level_modules != {"__init__.py", "agent.py"}:
                    offenders.append(
                        f"{package.relative_to(ROOT)} has invalid mode-aware root "
                        f"{sorted(top_level_modules)}"
                    )
                for mode_name in ("generation", "peer_review", "revision"):
                    mode_root = package / mode_name
                    present = {path.name for path in mode_root.glob("*.py")}
                    missing = CLINICAL_AGENT_MODE_MODULES - present
                    if missing:
                        offenders.append(
                            f"{mode_root.relative_to(ROOT)} missing {sorted(missing)}"
                        )
                continue
            present = {path.name for path in package.glob("*.py")}
            missing = AGENT_PACKAGE_MODULES - present
            if missing:
                offenders.append(
                    f"{package.relative_to(ROOT)} missing {sorted(missing)}"
                )
    assert not offenders, "\n".join(offenders)


def test_graph_packages_only_own_langgraph_concerns() -> None:
    allowed_graph_modules = {
        "__init__.py",
        "builder.py",
        "routing.py",
        "state.py",
    }
    for stage in ("clinical_plan", "resource_management"):
        graph_root = PACKAGE_ROOT / stage / "graph"
        assert {path.name for path in graph_root.glob("*.py")} == (
            allowed_graph_modules
        )
        assert (graph_root / "nodes" / "__init__.py").is_file()


def test_graph_schemas_hide_internal_channels() -> None:
    from pathway_agent.clinical_plan.graph.builder import build_clinical_graph
    from pathway_agent.resource_management.graph.builder import build_resource_graph

    clinical = build_clinical_graph()
    resource = build_resource_graph()

    assert set(clinical.get_input_jsonschema()["properties"]) == {
        "patient_input",
        "planning_anchor",
    }
    assert set(resource.get_input_jsonschema()["properties"]) == {
        "agent_configuration",
        "duration_evidence_mode",
        "enable_domain_agents",
        "enable_duration_agents",
        "enable_explanation_agent",
        "enable_site_manager_agent",
        "event",
        "handoff",
        "idempotency_key",
        "max_agent_concurrency",
        "mode",
        "planning_anchor",
        "previous_result",
        "random_seed",
        "request_kind",
        "scenario_id",
        "supplied_snapshot",
        "use_llm",
    }
    assert set(clinical.get_output_jsonschema()["properties"]) == {
        "error",
        "result",
    }
    assert set(resource.get_output_jsonschema()["properties"]) == {
        "error",
        "result",
    }
