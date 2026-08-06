"""Typed failures raised by public graph entrypoints."""

from __future__ import annotations


class GraphExecutionError(RuntimeError):
    """A LangGraph run reached a fail-closed terminal state."""

    def __init__(self, *, stage: str, code: str, message: str) -> None:
        self.stage = stage
        self.code = code
        self.message = message
        super().__init__(f"{stage} [{code}]: {message}")
