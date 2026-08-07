"""Structured output contract for this resource-planning Agent."""

from __future__ import annotations

from typing import Any

REQUIRED_OUTPUT: dict[str, Any] = {
    "decision": "apply_authorized_action or no_safe_action",
    "authorized_action_id": (
        "exact supplied authorized action ID, or null for no_safe_action"
    ),
    "rationale": "operational rationale grounded in the conflict and policy",
    "evidence_ids": ["exact supplied evidence IDs"],
}
