"""Structured output contract for this resource-planning Agent."""

from __future__ import annotations

from typing import Any

REQUIRED_OUTPUT: dict[str, Any] = {
    "activity_id": "exact supplied activity ID",
    "agent_id": "exact supplied responsible duration agent ID",
    "unconstrained_minutes_per_occurrence": (
        "strict positive integer, or null when not estimable/applicable"
    ),
    "occurrence_count": "exact supplied strict positive integer or null",
    "basis": ("clinical, clinical_plus_resource_reference, or resource_reference"),
    "rationale": "professional evidence-grounded rationale",
    "evidence_ids": [
        "only intrinsic_service_reference evidence IDs used in the estimate"
    ],
    "excluded_evidence_ids": [
        "supplied non-intrinsic evidence IDs excluded from execution duration"
    ],
    "disagreement": "boolean indicating material clinical/reference disagreement",
}
