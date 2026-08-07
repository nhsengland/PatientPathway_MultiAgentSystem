"""Structured output contract for this resource-planning Agent."""

from __future__ import annotations

from typing import Any

REQUIRED_OUTPUT: dict[str, Any] = {
    "contribution_id": "exact expected contribution ID",
    "activity_id": "exact supplied activity ID",
    "requirement_id": "exact supplied requirement ID",
    "agent_id": "exact supplied domain agent ID",
    "resource_kind": "exact supplied resource kind",
    "options": [
        {
            "option_id": "stable unique option ID",
            "requirement_id": "exact supplied requirement ID",
            "resource_id": "one candidate resource returned by MCP",
            "rank": "strict integer contiguous from 1",
            "candidate_start_slot": (
                "optional advisory slot within the requested query window"
            ),
            "candidate_end_slot": (
                "optional advisory exclusive slot; never a canonical time"
            ),
            "rationale": "domain-professional rationale",
            "evidence_ids": ["one or more exact MCP evidence IDs"],
        }
    ],
    "hard_failures": ["explicit grounded reason when no valid option exists"],
    "professional_rationale": "concise domain-level reasoning",
}
