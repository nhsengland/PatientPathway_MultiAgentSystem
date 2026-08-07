"""Stable identifiers and timestamps shared by both planning stages."""

from __future__ import annotations

from datetime import UTC, datetime


def utc_now_iso() -> str:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(UTC).isoformat()
