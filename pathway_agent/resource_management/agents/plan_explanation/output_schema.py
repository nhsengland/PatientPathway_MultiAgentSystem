"""Structured output contract for this resource-planning Agent."""

from __future__ import annotations

from typing import Any

REQUIRED_OUTPUT: dict[str, Any] = {
    "activity_rationales": [
        {
            "activity_id": "exact solver entry activity ID",
            "duration_decision_id": (
                "exact locked duration decision ID from the solver entry"
            ),
            "scheduling_rationale": (
                "must begin with the exact supplied SOLVER_FACTS_SHA256 token, "
                "then explain duration/resource reasoning without restating "
                "calendar times, resource IDs, or a disposition value"
            ),
            "evidence_ids": ["only supplied evidence IDs"],
        }
    ],
    "summary": "concise explanation of the locked resource plan",
}
