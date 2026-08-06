"""Official A2A 1.0 HTTP+JSON boundary for both planning graphs."""

from pathlib import Path

from starlette.applications import Starlette

from .cards import clinical_agent_card, resource_agent_card

__all__ = ["clinical_agent_card", "create_a2a_app", "resource_agent_card"]


def create_a2a_app(
    stage: str,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    task_database: Path | None = None,
) -> Starlette:
    """Create a stage service without importing the CLI module eagerly."""
    from .server import create_a2a_app as create

    return create(stage, host=host, port=port, task_database=task_database)
