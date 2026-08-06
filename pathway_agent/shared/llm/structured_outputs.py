"""Helpers for OpenAI-compatible strict Structured Outputs schemas."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pathway_agent.shared.serialization import JsonDict


def strict_schema_from_example(example: JsonDict) -> JsonDict:
    """Turn an existing visible output example into a strict object schema.

    Every object is closed and every displayed property is required, matching
    the subset required by OpenAI strict Structured Outputs.  Stage modules may
    then add enums, nullable scalar types, and relationally useful bounds.
    """

    schema = _schema_for_value(example)
    if schema.get("type") != "object":  # pragma: no cover - guarded by annotation
        raise ValueError("Structured output example must be a JSON object")
    return schema


def object_array_schema(
    properties: dict[str, JsonDict],
    *,
    description: str = "",
    min_items: int | None = None,
) -> JsonDict:
    """Build an array whose items are closed, all-required objects."""

    item_schema: JsonDict = {
        "type": "object",
        "properties": deepcopy(properties),
        "required": list(properties),
        "additionalProperties": False,
    }
    result: JsonDict = {"type": "array", "items": item_schema}
    if description:
        result["description"] = description
    if min_items is not None:
        result["minItems"] = min_items
    return result


def string_schema(
    description: str = "",
    *,
    enum: list[str] | tuple[str, ...] | None = None,
) -> JsonDict:
    result: JsonDict = {"type": "string"}
    if description:
        result["description"] = description
    if enum is not None:
        values = list(dict.fromkeys(str(item) for item in enum))
        if not values:
            raise ValueError("String enum must contain at least one value")
        result["enum"] = values
    return result


def string_array_schema(
    description: str = "",
    *,
    enum: list[str] | tuple[str, ...] | None = None,
    min_items: int | None = None,
) -> JsonDict:
    result: JsonDict = {
        "type": "array",
        "items": string_schema(enum=enum),
    }
    if description:
        result["description"] = description
    if min_items is not None:
        result["minItems"] = min_items
    return result


def add_string_enum_definition(
    schema: JsonDict,
    name: str,
    values: list[str] | tuple[str, ...],
    *,
    description: str = "",
) -> None:
    """Add one reusable enum so repeated references do not inflate API limits."""

    definitions = schema.setdefault("$defs", {})
    if name in definitions:
        raise ValueError(f"Duplicate strict schema definition: {name}")
    definitions[name] = string_schema(description, enum=values)


def schema_ref(name: str) -> JsonDict:
    return {"$ref": f"#/$defs/{name}"}


def ref_array_schema(
    name: str,
    description: str = "",
    *,
    min_items: int | None = None,
) -> JsonDict:
    result: JsonDict = {
        "type": "array",
        "items": schema_ref(name),
    }
    if description:
        result["description"] = description
    if min_items is not None:
        result["minItems"] = min_items
    return result


def _schema_for_value(value: Any) -> JsonDict:
    if isinstance(value, dict):
        properties = {
            str(key): _schema_for_value(child) for key, child in value.items()
        }
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
    if isinstance(value, list):
        item_schema = _schema_for_value(value[0]) if value else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if value is None:
        return {"type": "null"}
    text = str(value)
    result: JsonDict = {"type": "string"}
    if text:
        result["description"] = text
    return result
