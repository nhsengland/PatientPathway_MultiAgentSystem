"""Validate immutable MCP identities and normalize planning evidence."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from pathway_agent.resource_management.domain.models import (
    MCPCallTrace,
    ResourceSnapshot,
    ResultTurnaroundEstimate,
    ScheduleEntry,
)
from pathway_agent.resource_management.infrastructure.repository import (
    SnapshotConflictError,
)


def mcp_traces(planning_mcp: Any | None) -> tuple[MCPCallTrace, ...]:
    if planning_mcp is None:
        return ()
    return tuple(
        MCPCallTrace.model_validate(
            trace.model_dump(mode="json")
            if isinstance(trace, BaseModel)
            else trace.to_dict()
            if hasattr(trace, "to_dict")
            else trace
        )
        for trace in getattr(planning_mcp, "calls", ())
    )


def fresh_authority_snapshot_id(
    planning_mcp: Any | None,
    expected: ResourceSnapshot,
) -> str | None:
    """Re-read the run's source snapshot through MCP immediately pre-commit."""

    if planning_mcp is None:
        return None
    try:
        response = planning_mcp.invoke(
            "get_resource_snapshot",
            {
                "scenario_id": getattr(
                    planning_mcp,
                    "scenario_id",
                    expected.scenario_id,
                ),
                "expected_hospital_model_id": expected.hospital_model_id,
                "expected_snapshot_id": expected.snapshot_id,
            },
        )
    except Exception as exc:
        raise SnapshotConflictError(
            "commit-time resource MCP snapshot re-read failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(response, Mapping):
        raise SnapshotConflictError(
            "commit-time resource MCP snapshot response is invalid"
        )
    metadata = response.get("metadata")
    identity = metadata if isinstance(metadata, Mapping) else response
    expected_identity = {
        "hospital_model_id": expected.hospital_model_id,
        "site_id": expected.site_id,
        "scenario_id": expected.scenario_id,
        "snapshot_id": expected.snapshot_id,
        "content_hash": expected.content_hash,
    }
    actual_identity = {
        "hospital_model_id": identity.get("hospital_model_id"),
        "site_id": identity.get("site_id"),
        "scenario_id": identity.get("scenario_id"),
        "snapshot_id": identity.get("snapshot_id"),
        "content_hash": (
            identity.get("resource_content_hash") or identity.get("content_hash")
        ),
    }
    mismatches = [
        field_name
        for field_name, expected_value in expected_identity.items()
        if str(actual_identity[field_name] or "") != str(expected_value)
    ]
    if mismatches:
        raise SnapshotConflictError(
            "commit-time resource MCP identity changed: " + ", ".join(mismatches)
        )
    return str(actual_identity["snapshot_id"])


def indexed_mcp_activity_rows(
    response: Any,
    *,
    activity_ids: Sequence[str],
    response_name: str,
) -> dict[str, Mapping[str, Any]]:
    """Require exact one-row-per-activity coverage from a planning MCP call."""

    if not isinstance(response, Mapping):
        raise ValueError(f"{response_name} MCP response must be an object")
    rows = response.get("activities")
    if not isinstance(rows, (list, tuple)):
        raise ValueError(f"{response_name} MCP response must contain activities")
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{response_name} activities[{index}] must be an object")
        activity_id = str(row.get("activity_id") or "").strip()
        if not activity_id:
            raise ValueError(f"{response_name} activities[{index}] has no activity_id")
        if activity_id in indexed:
            raise ValueError(
                f"{response_name} contains duplicate activity {activity_id}"
            )
        indexed[activity_id] = row
    expected = set(activity_ids)
    actual = set(indexed)
    if actual != expected:
        raise ValueError(
            f"{response_name} activity coverage mismatch: "
            f"missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}"
        )
    return indexed


def result_turnaround_estimates(
    activity_ids: Sequence[str],
    evidence_rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, ResultTurnaroundEstimate]:
    """Select grounded p50 reporting latency without polluting execution time."""

    result: dict[str, ResultTurnaroundEstimate] = {}
    for activity_id in activity_ids:
        evidence = evidence_rows[activity_id].get("duration_evidence", ())
        if not isinstance(evidence, (list, tuple)):
            raise ValueError(f"duration evidence for {activity_id} must be an array")
        candidates: list[Mapping[str, Any]] = []
        for index, item in enumerate(evidence):
            if not isinstance(item, Mapping):
                raise ValueError(
                    f"duration evidence {activity_id}[{index}] must be an object"
                )
            if (
                str(item.get("role") or "") != "result_turnaround"
                or str(item.get("measure") or "") != "result_turnaround_p50"
            ):
                continue
            minutes = item.get("minutes")
            if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 1:
                raise ValueError(
                    f"result-turnaround p50 for {activity_id} must be a "
                    "strict positive integer"
                )
            if str(item.get("quality_status") or "").lower() == "invalid":
                continue
            for field_name in ("evidence_id", "provenance"):
                if not str(item.get(field_name) or "").strip():
                    raise ValueError(
                        f"result-turnaround evidence for {activity_id} "
                        f"requires {field_name}"
                    )
            candidates.append(item)
        if not candidates:
            continue
        selected = min(
            candidates,
            key=lambda item: (-int(item["minutes"]), str(item["evidence_id"])),
        )
        quality = str(selected.get("quality_status") or "unspecified")
        result[activity_id] = ResultTurnaroundEstimate(
            activity_id=activity_id,
            minutes=selected["minutes"],
            evidence_id=str(selected["evidence_id"]),
            provenance=str(selected["provenance"]),
            rationale=(
                "Deterministically selected the maximum applicable MCP p50 "
                "result-turnaround reference "
                f"(quality={quality}); excluded it from unconstrained "
                "execution duration."
            ),
        )
    return result


def locked_result_turnaround_estimates(
    entries: Sequence[ScheduleEntry],
) -> dict[str, ResultTurnaroundEstimate]:
    """Reconstruct immutable turnaround inputs from a prior solver result."""

    return {
        entry.activity_id: ResultTurnaroundEstimate(
            activity_id=entry.activity_id,
            minutes=entry.result_turnaround_minutes,
            evidence_id=entry.result_turnaround_evidence_id,
            measure=entry.result_turnaround_measure,
            provenance=entry.result_turnaround_provenance,
            rationale=entry.result_turnaround_rationale,
        )
        for entry in entries
        if entry.result_turnaround_minutes != 0
    }


def fork_planning_mcp_for_snapshot(
    planning_mcp: Any,
    snapshot: ResourceSnapshot,
) -> Any:
    """Bind resource queries to an immutable event-derived snapshot."""

    if planning_mcp is None:
        raise ValueError(
            "prompt event replan requires a run-bound planning MCP context"
        )
    if str(getattr(planning_mcp, "snapshot_id", "")) == snapshot.snapshot_id:
        return planning_mcp
    fork = getattr(planning_mcp, "fork_for_snapshot", None)
    if not callable(fork):
        raise ValueError(
            "planning MCP cannot fork read-only context for an event-derived snapshot"
        )
    derived = fork(snapshot=snapshot)
    if inspect.isawaitable(derived):
        raise ValueError("planning MCP fork_for_snapshot must be synchronous")
    if derived is None or not callable(getattr(derived, "invoke", None)):
        raise ValueError("planning MCP fork returned an invalid context")
    if str(getattr(derived, "source_plan_hash", "")) != str(
        getattr(planning_mcp, "source_plan_hash", "")
    ):
        raise ValueError("planning MCP fork changed source_plan_hash")
    if str(getattr(derived, "snapshot_id", "")) != snapshot.snapshot_id:
        raise ValueError("planning MCP fork did not bind the derived snapshot")
    derived_scenario = str(
        getattr(
            derived,
            "canonical_scenario_id",
            getattr(derived, "scenario_id", ""),
        )
    )
    if derived_scenario != snapshot.scenario_id:
        raise ValueError("planning MCP fork changed scenario identity")
    return derived
