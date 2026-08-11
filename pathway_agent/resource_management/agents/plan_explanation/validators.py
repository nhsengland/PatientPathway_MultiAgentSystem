"""Grounding and immutable-solver-fact validation helpers for prompt agents."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pathway_agent.resource_management.agents._shared.runtime import (
    canonical_hash,
    sequence_of_mappings,
)

_SOLVER_FACT_TOKEN_PREFIX = "SOLVER_FACTS_SHA256:"
_EXPLICIT_SCHEDULE_TIME_RE = re.compile(
    r"(?ix)"
    r"(?:\b\d{4}-\d{2}-\d{2}(?:[tT ]\d{2}:\d{2})?)|"
    r"(?:\b(?:[01]\d|2[0-3]):[0-5]\d\b)|"
    r"(?:\b(?:planned[_ -]?(?:start|end)|start[_ -]?slot|"
    r"end[_ -]?slot)\b)|"
    r"(?:\bslot\s*(?:\#|number|no\.?)?\s*\d+\b)"
)
_EXPLICIT_DISPOSITION_RE = re.compile(
    r"(?ix)(?<![a-z0-9_])(?:"
    r"confirmed|provisional|estimated|deferred|"
    r"inactive[_ -]?conditional|informational|unmapped|"
    r"configuration[_ -]?blocked|unresolved|cancelled|canceled"
    r")(?![a-z0-9_])"
)
_RESOURCE_IDENTIFIER_CLAIM_RE = re.compile(
    r"(?ix)(?<![a-z0-9_.:-])(?:"
    r"resource|bed|ward|scanner|theatre|theater|lab|laboratory|"
    r"pharmacy|transport|workforce|monitor|clinic|critical[_ -]?care"
    r")[#:/-][a-z0-9_.:-]+(?![a-z0-9_.:-])"
)
_ASSIGNMENT_CLAIM_RE = re.compile(
    r"(?ix)\b(?:assigned|allocated|booked|scheduled)"
    r"\s+(?:to|on|at)\b"
)


def neutralise_disposition_labels(text: str) -> str:
    """Replace mutable solver-state labels with non-claiming narrative text."""

    return _EXPLICIT_DISPOSITION_RE.sub("solver-determined state", text)


def neutralise_mutable_solver_language(text: str) -> str:
    """Remove harmless mutable-state labels while retaining unsafe fact checks."""

    return _ASSIGNMENT_CLAIM_RE.sub(
        "handled through",
        neutralise_disposition_labels(text),
    )


def normalise_explanation_rationale(
    item: Mapping[str, Any],
    *,
    duration_id_by_activity: Mapping[str, str],
    evidence_ids: set[str],
    solver_fact_tokens: Mapping[str, str],
) -> dict[str, Any]:
    """Copy opaque solver bindings; leave clinical prose subject to validation."""

    rationale = dict(item)
    activity_id = str(rationale.get("activity_id") or "").strip()
    text = str(rationale.get("scheduling_rationale") or "").strip()
    if text.startswith(_SOLVER_FACT_TOKEN_PREFIX):
        _supplied_token, separator, supplied_prose = text.partition(" ")
        text = supplied_prose.strip() if separator else ""
    text = neutralise_mutable_solver_language(text)
    if activity_id in solver_fact_tokens:
        rationale["duration_decision_id"] = duration_id_by_activity[activity_id]
        rationale["scheduling_rationale"] = (
            solver_fact_tokens[activity_id] + " " + text
        ).strip()
    else:
        rationale["scheduling_rationale"] = text
    supplied_evidence = rationale.get("evidence_ids", ())
    rationale["evidence_ids"] = (
        [
            str(evidence_id)
            for evidence_id in supplied_evidence
            if str(evidence_id) in evidence_ids
        ]
        if isinstance(supplied_evidence, (list, tuple))
        else []
    )
    return rationale


def solver_fact_token(entry: Mapping[str, Any]) -> str:
    """Create an opaque, deterministic commitment to immutable solver facts."""

    allocations = sequence_of_mappings(
        entry.get("allocations", ()), "solver_entry.allocations"
    )
    facts = {
        "activity_id": entry.get("activity_id"),
        "duration_decision_id": entry.get("duration_decision_id"),
        "disposition": entry.get("disposition"),
        "start_slot": entry.get("start_slot"),
        "end_slot": entry.get("end_slot"),
        "planned_start": entry.get("planned_start"),
        "planned_end": entry.get("planned_end"),
        "allocations": sorted(
            allocations,
            key=lambda item: (
                str(item.get("requirement_id") or ""),
                str(item.get("resource_id") or ""),
                int(item.get("start_slot") or 0),
            ),
        ),
        "clinical_readiness_wait_minutes": entry.get("clinical_readiness_wait_minutes"),
        "resource_queue_wait_minutes": entry.get("resource_queue_wait_minutes"),
        "service_duration_minutes": entry.get("service_duration_minutes"),
        "result_turnaround_minutes": entry.get("result_turnaround_minutes"),
        "wait_p50_minutes": entry.get("wait_p50_minutes"),
        "wait_p90_minutes": entry.get("wait_p90_minutes"),
        "deadline_breach_minutes": entry.get("deadline_breach_minutes"),
        "reason": entry.get("reason"),
    }
    return _SOLVER_FACT_TOKEN_PREFIX + canonical_hash(facts)


def validate_solver_grounded_rationale(
    rationale: str,
    *,
    expected_token: str,
    locked_resource_ids: set[str],
) -> None:
    prefix = expected_token + " "
    if not rationale.startswith(prefix):
        raise ValueError("scheduling rationale is not bound to the exact solver facts")
    prose = rationale[len(prefix) :].strip()
    if not prose:
        raise ValueError(
            "scheduling rationale requires prose after its solver fact token"
        )
    if _SOLVER_FACT_TOKEN_PREFIX in prose:
        raise ValueError(
            "scheduling rationale contains an unexpected solver fact token"
        )
    reject_mutable_schedule_claims(
        prose,
        locked_resource_ids=locked_resource_ids,
    )


def reject_mutable_schedule_claims(
    text: str,
    *,
    locked_resource_ids: set[str],
) -> None:
    """Reject narrative attempts to restate mutable canonical solver facts."""

    if _EXPLICIT_SCHEDULE_TIME_RE.search(text):
        raise ValueError(
            "explanation prose must not state a calendar time or solver slot"
        )
    if _EXPLICIT_DISPOSITION_RE.search(text):
        raise ValueError("explanation prose must not state a disposition value")
    if _RESOURCE_IDENTIFIER_CLAIM_RE.search(text):
        raise ValueError("explanation prose must not state a resource identifier")
    if _ASSIGNMENT_CLAIM_RE.search(text):
        raise ValueError("explanation prose must not state a resource assignment")
    lowered = text.casefold()
    for resource_id in locked_resource_ids:
        if not resource_id:
            continue
        pattern = re.compile(
            r"(?<![a-z0-9_.:-])"
            + re.escape(resource_id.casefold())
            + r"(?![a-z0-9_.:-])"
        )
        if pattern.search(lowered):
            raise ValueError("explanation prose must not restate a locked resource ID")
