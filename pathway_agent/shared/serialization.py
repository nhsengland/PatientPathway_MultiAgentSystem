"""JSON serialisation shared by both planning stages."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from typing import Any

JsonDict = dict[str, Any]


def to_jsonable(value: Any) -> Any:
    """Convert dataclasses, enums, and nested objects to JSON-compatible data."""

    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): to_jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(child) for child in value]
    if isinstance(value, datetime):
        return value.isoformat()
    return value
