from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "pathway_agent"
PROMPT_METADATA = {
    "SYSTEM_PROMPT",
    "REQUIRED_OUTPUT",
    "PROMPT_VERSION",
}
CLINICAL_AGENT_PROMPT_METADATA = {
    f"{mode}_{field}"
    for mode in ("GENERATION", "PEER_REVIEW", "REVISION")
    for field in PROMPT_METADATA
}


def _assigned_names(node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for item in node.body:
        if isinstance(item, (ast.Assign, ast.AnnAssign)):
            targets = item.targets if isinstance(item, ast.Assign) else [item.target]
            names.update(
                target.id for target in targets if isinstance(target, ast.Name)
            )
    return names


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _has_structured_llm_path(
    class_name: str,
    classes: dict[str, ast.ClassDef],
    *,
    visited: frozenset[str] = frozenset(),
) -> bool:
    if class_name in visited:
        return False
    node = classes.get(class_name)
    if node is None:
        return False
    if any(
        (isinstance(item, ast.Attribute) and item.attr == "complete_json")
        or (isinstance(item, ast.Name) and item.id == "complete_json_for_agent")
        for item in ast.walk(node)
    ):
        return True
    next_visited = visited | {class_name}
    return any(
        base is not None
        and _has_structured_llm_path(
            base,
            classes,
            visited=next_visited,
        )
        for base in (_base_name(item) for item in node.bases)
    )


def test_every_agent_named_class_is_prompt_driven() -> None:
    """Reserve the Agent suffix for executable prompt/LLM components."""

    classes: dict[str, ast.ClassDef] = {}
    locations: dict[str, Path] = {}
    for path in PACKAGE_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                classes[node.name] = node
                locations[node.name] = path

    agent_names = sorted(name for name in classes if name.endswith("Agent"))
    assert agent_names, "the architecture audit found no Agent classes"

    failures: list[str] = []
    for name in agent_names:
        node = classes[name]
        expected_metadata = (
            CLINICAL_AGENT_PROMPT_METADATA
            if name == "ClinicalAgent"
            else PROMPT_METADATA
        )
        missing = expected_metadata - _assigned_names(node)
        if missing:
            failures.append(
                f"{locations[name]}:{node.lineno} {name} lacks "
                + ", ".join(sorted(missing))
            )
        if not _has_structured_llm_path(name, classes):
            failures.append(
                f"{locations[name]}:{node.lineno} {name} has no "
                "structured complete_json execution path"
            )

    assert not failures, "\n".join(failures)
