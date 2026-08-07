"""Structured output contract for this resource-planning Agent."""

from __future__ import annotations

from typing import Any

REQUIRED_OUTPUT: dict[str, Any] = {
    "choices": [
        {
            "requirement_id": "exact supplied requirement ID",
            "contribution_id": "exact supplied contribution ID",
            "selected_option_id": (
                "one option from that contribution, or null if none is safe"
            ),
            "alternate_option_ids": [
                "remaining option IDs from that same contribution"
            ],
            "rationale": "cross-domain coordination rationale",
        }
    ],
    "coordination_rationale": "overall bounded coordination rationale",
}
