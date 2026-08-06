"""SQLite single-writer repository for resource plans and audit traces."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from pathway_agent.resource_management.domain.models import (
    ResourcePlanningResult,
    ResourceSnapshot,
    canonical_json,
)


class RepositoryError(RuntimeError):
    pass


class SnapshotConflictError(RepositoryError):
    pass


class IdempotencyConflictError(RepositoryError):
    pass


class SimulationStateRepository:
    """Commit a complete schedule and its audit record in one transaction."""

    schema_version = "3"

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def commit(
        self,
        result: ResourcePlanningResult,
        *,
        expected_snapshot_id: str,
        snapshot: ResourceSnapshot,
        current_snapshot_id: str | None = None,
        expected_authority_snapshot_id: str | None = None,
    ) -> ResourcePlanningResult:
        """Persist or replay a result by idempotency key.

        ``current_snapshot_id`` must be freshly read from the resource MCP
        immediately before commit. ``expected_authority_snapshot_id`` is the
        immutable source snapshot used to start the run; it may differ from
        ``expected_snapshot_id`` when a PolicyGuard-authorised capacity action
        creates a derived solver snapshot.
        """

        authority_snapshot_id = expected_authority_snapshot_id or expected_snapshot_id
        if current_snapshot_id is not None and (
            current_snapshot_id != authority_snapshot_id
        ):
            raise SnapshotConflictError(
                f"expected authority snapshot {authority_snapshot_id}, "
                f"found {current_snapshot_id}"
            )
        if result.snapshot_id != expected_snapshot_id:
            raise SnapshotConflictError(
                "result was solved against a different snapshot"
            )
        payload = canonical_json(result)
        request_signature = _request_signature(result)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT request_signature, canonical_result_json
                FROM planning_runs
                WHERE idempotency_key = ?
                """,
                (result.idempotency_key,),
            ).fetchone()
            if existing:
                if existing["request_signature"] != request_signature:
                    raise IdempotencyConflictError(
                        "idempotency key was already used for a different request"
                    )
                replay = ResourcePlanningResult.model_validate_json(
                    existing["canonical_result_json"]
                )
                connection.commit()
                return replay

            self._verify_capacity_inside_transaction(
                connection, result=result, snapshot=snapshot
            )

            connection.execute(
                """
                INSERT INTO planning_runs (
                    run_id, idempotency_key, request_signature,
                    clinical_plan_hash, scenario_id, snapshot_id,
                    planning_anchor, random_seed, mode,
                    prompt_configuration_hash, status,
                    canonical_result_json, result_content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.idempotency_key,
                    request_signature,
                    result.clinical_plan_hash,
                    result.scenario_id,
                    result.snapshot_id,
                    result.planning_anchor.isoformat(),
                    result.random_seed,
                    result.mode.value,
                    result.prompt_configuration_hash,
                    result.status.value,
                    payload,
                    sha256(payload.encode("utf-8")).hexdigest(),
                    datetime.now(UTC).isoformat(),
                ),
            )
            for trace in result.mcp_calls:
                connection.execute(
                    """
                    INSERT INTO planning_audit_artifacts (
                        run_id, artifact_type, artifact_id,
                        canonical_artifact_json
                    ) VALUES (?, 'mcp_call', ?, ?)
                    """,
                    (result.run_id, trace.call_id, canonical_json(trace)),
                )
            for trace in result.agent_traces:
                connection.execute(
                    """
                    INSERT INTO planning_audit_artifacts (
                        run_id, artifact_type, artifact_id,
                        canonical_artifact_json
                    ) VALUES (?, 'agent_trace', ?, ?)
                    """,
                    (result.run_id, trace.trace_id, canonical_json(trace)),
                )
            for entry in result.entries:
                for allocation in entry.allocations:
                    connection.execute(
                        """
                        INSERT INTO schedule_allocations (
                            run_id, activity_id, requirement_id, resource_id,
                            start_slot, end_slot, quantity, disposition
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            result.run_id,
                            entry.activity_id,
                            allocation.requirement_id,
                            allocation.resource_id,
                            allocation.start_slot,
                            allocation.end_slot,
                            allocation.quantity,
                            entry.disposition.value,
                        ),
                    )
            for action in result.site_manager_actions:
                connection.execute(
                    """
                    INSERT INTO site_manager_actions (
                        action_instance_id, run_id, definition_id, action_type,
                        source_resource_id, target_resource_id,
                        start_slot, end_slot, quantity, round_index,
                        canonical_action_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        action.action_instance_id,
                        result.run_id,
                        action.definition_id,
                        action.action_type.value,
                        action.source_resource_id,
                        action.target_resource_id,
                        action.start_slot,
                        action.end_slot,
                        action.quantity,
                        action.round_index,
                        canonical_json(action),
                    ),
                )
            connection.execute(
                """
                INSERT INTO immutable_event_log (
                    event_id, run_id, event_type, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"event:{result.run_id}:committed",
                    result.run_id,
                    "schedule_committed",
                    json.dumps(
                        {
                            "snapshot_id": result.snapshot_id,
                            "status": result.status.value,
                            "entry_count": len(result.entries),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    datetime.now(UTC).isoformat(),
                ),
            )
            connection.commit()
            return result
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _verify_capacity_inside_transaction(
        connection: sqlite3.Connection,
        *,
        result: ResourcePlanningResult,
        snapshot: ResourceSnapshot,
    ) -> None:
        """Reject different-key schedules that would overbook one snapshot."""

        if snapshot.snapshot_id != result.snapshot_id:
            raise SnapshotConflictError(
                "capacity proof snapshot does not match the result"
            )
        available = snapshot.capacity_index()
        usage: dict[tuple[str, int], int] = {}
        committed = connection.execute(
            """
            SELECT a.resource_id, a.start_slot, a.end_slot, a.quantity
            FROM schedule_allocations AS a
            JOIN planning_runs AS r ON r.run_id = a.run_id
            WHERE r.snapshot_id = ?
            """,
            (snapshot.snapshot_id,),
        ).fetchall()
        for row in committed:
            for slot in range(row["start_slot"], row["end_slot"]):
                key = (row["resource_id"], slot)
                usage[key] = usage.get(key, 0) + row["quantity"]
        for entry in result.entries:
            for allocation in entry.allocations:
                for slot in range(allocation.start_slot, allocation.end_slot):
                    key = (allocation.resource_id, slot)
                    usage[key] = usage.get(key, 0) + allocation.quantity
        exceeded = [
            (resource_id, slot, quantity, available.get((resource_id, slot), 0))
            for (resource_id, slot), quantity in usage.items()
            if quantity > available.get((resource_id, slot), 0)
        ]
        if exceeded:
            resource_id, slot, quantity, capacity = min(exceeded)
            raise SnapshotConflictError(
                f"atomic commit would overbook {resource_id} at slot {slot}: "
                f"{quantity}>{capacity}"
            )

    def get_by_idempotency_key(
        self, idempotency_key: str
    ) -> ResourcePlanningResult | None:
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT canonical_result_json
                FROM planning_runs
                WHERE idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()
            return (
                ResourcePlanningResult.model_validate_json(row["canonical_result_json"])
                if row
                else None
            )
        finally:
            connection.close()

    def allocation_count(self, run_id: str) -> int:
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM schedule_allocations
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
            return int(row["count"])
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=30,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def _initialise(self) -> None:
        connection = self._connect()
        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS resource_schema_metadata (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    schema_version TEXT NOT NULL
                );

                INSERT OR IGNORE INTO resource_schema_metadata (
                    singleton, schema_version
                ) VALUES (1, '3');

                CREATE TABLE IF NOT EXISTS planning_runs (
                    run_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    request_signature TEXT NOT NULL,
                    clinical_plan_hash TEXT NOT NULL,
                    scenario_id TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    planning_anchor TEXT NOT NULL,
                    random_seed INTEGER NOT NULL,
                    mode TEXT NOT NULL,
                    prompt_configuration_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    canonical_result_json TEXT NOT NULL,
                    result_content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS schedule_allocations (
                    allocation_row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    activity_id TEXT NOT NULL,
                    requirement_id TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    start_slot INTEGER NOT NULL,
                    end_slot INTEGER NOT NULL,
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    disposition TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES planning_runs(run_id),
                    UNIQUE (
                        run_id, activity_id, requirement_id, resource_id
                    )
                );

                CREATE TABLE IF NOT EXISTS site_manager_actions (
                    action_instance_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    definition_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    source_resource_id TEXT,
                    target_resource_id TEXT NOT NULL,
                    start_slot INTEGER NOT NULL,
                    end_slot INTEGER NOT NULL,
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    round_index INTEGER NOT NULL CHECK (
                        round_index BETWEEN 1 AND 3
                    ),
                    canonical_action_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES planning_runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS immutable_event_log (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES planning_runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS planning_audit_artifacts (
                    audit_row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    artifact_id TEXT NOT NULL,
                    canonical_artifact_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES planning_runs(run_id),
                    UNIQUE (run_id, artifact_type, artifact_id)
                );

                CREATE TRIGGER IF NOT EXISTS immutable_event_no_update
                BEFORE UPDATE ON immutable_event_log
                BEGIN
                    SELECT RAISE(ABORT, 'immutable_event_log cannot be updated');
                END;

                CREATE TRIGGER IF NOT EXISTS immutable_event_no_delete
                BEFORE DELETE ON immutable_event_log
                BEGIN
                    SELECT RAISE(ABORT, 'immutable_event_log cannot be deleted');
                END;
                """
            )
            version = connection.execute(
                """
                SELECT schema_version
                FROM resource_schema_metadata
                WHERE singleton = 1
                """
            ).fetchone()["schema_version"]
            if version != self.schema_version:
                raise RepositoryError(
                    "unsupported resource database schema "
                    f"{version}; create a fresh schema-{self.schema_version} "
                    "simulation database"
                )
        finally:
            connection.close()


def _request_signature(result: ResourcePlanningResult) -> str:
    payload: dict[str, Any] = {
        "clinical_plan_hash": result.clinical_plan_hash,
        "scenario_id": result.scenario_id,
        "snapshot_id": result.snapshot_id,
        "planning_anchor": result.planning_anchor.isoformat(),
        "random_seed": result.random_seed,
        "mode": result.mode.value,
        "prompt_configuration_hash": result.prompt_configuration_hash,
        "models": sorted({trace.model_id for trace in result.agent_traces}),
        "prompt_versions": sorted(
            {
                (
                    trace.agent_id,
                    trace.prompt_version,
                    trace.profile_id,
                    trace.profile_version,
                )
                for trace in result.agent_traces
            }
        ),
    }
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
