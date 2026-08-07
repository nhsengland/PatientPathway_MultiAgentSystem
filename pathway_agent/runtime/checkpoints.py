"""Checkpoint factories for transient and explicitly durable graph runs.

The public planning APIs use a fresh in-memory saver for each invocation.  SQLite
is intentionally opt-in: persisting every one-shot run under a random thread ID
creates checkpoints that cannot be resumed and allows the local databases to
grow without bound.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from pathway_agent.shared.paths import PROJECT_ROOT

CHECKPOINT_ROOT = PROJECT_ROOT / "artifacts" / "checkpoints"
CLINICAL_CHECKPOINT_PATH = CHECKPOINT_ROOT / "clinical.sqlite3"
RESOURCE_CHECKPOINT_PATH = CHECKPOINT_ROOT / "resource.sqlite3"
RESOURCE_RESULT_PATH = (
    PROJECT_ROOT / "artifacts" / "runtime" / "resource-results.sqlite3"
)
A2A_TASK_ROOT = PROJECT_ROOT / "artifacts" / "a2a"


def transient_checkpoint() -> InMemorySaver:
    """Return an isolated, strict saver whose lifetime is one API invocation."""

    return InMemorySaver(serde=_strict_serializer())


def _prepare(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


@asynccontextmanager
async def clinical_checkpoint() -> AsyncIterator[Any]:
    async with aiosqlite.connect(_prepare(CLINICAL_CHECKPOINT_PATH)) as connection:
        yield AsyncSqliteSaver(connection, serde=_strict_serializer())


@asynccontextmanager
async def resource_checkpoint() -> AsyncIterator[Any]:
    async with aiosqlite.connect(_prepare(RESOURCE_CHECKPOINT_PATH)) as connection:
        yield AsyncSqliteSaver(connection, serde=_strict_serializer())


@contextmanager
def clinical_checkpoint_sync() -> Iterator[SqliteSaver]:
    with sqlite3.connect(_prepare(CLINICAL_CHECKPOINT_PATH)) as connection:
        yield SqliteSaver(connection, serde=_strict_serializer())


@contextmanager
def resource_checkpoint_sync() -> Iterator[SqliteSaver]:
    with sqlite3.connect(_prepare(RESOURCE_CHECKPOINT_PATH)) as connection:
        yield SqliteSaver(connection, serde=_strict_serializer())


def _strict_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(pickle_fallback=False)
