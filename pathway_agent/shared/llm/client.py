"""Provider-neutral structured JSON client shared by both stages."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import Any, Protocol

from jsonschema import Draft202012Validator

from pathway_agent.shared.llm.agent_llm_settings import llm_settings_for_agent
from pathway_agent.shared.serialization import JsonDict


class JSONCompletion(dict[str, Any]):
    """JSON object with optional provider-reported token accounting.

    It remains a normal ``dict`` for all existing clinical-agent parsers.  The
    resource-agent runner can additionally persist usage without coupling its
    contracts to a specific LLM SDK.
    """

    def __init__(
        self,
        value: JsonDict,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        super().__init__(value)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


@dataclass(frozen=True, slots=True)
class StrictJSONSchema:
    """Provider-neutral OpenAI Structured Outputs contract.

    The schema is validated locally when the contract is constructed.  The
    provider sends it as a Responses API ``json_schema`` text format with
    strict constrained decoding enabled.
    """

    name: str
    schema: JsonDict
    description: str = ""

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.name):
            raise ValueError(
                "StrictJSONSchema.name must contain 1-64 letters, digits, "
                "underscores, or hyphens"
            )
        if self.schema.get("type") != "object":
            raise ValueError("StrictJSONSchema root must have type=object")
        if "anyOf" in self.schema:
            raise ValueError("StrictJSONSchema root must not use anyOf")
        Draft202012Validator.check_schema(self.schema)
        _validate_openai_strict_subset(self.schema)

    def text_format(self) -> JsonDict:
        """Return an isolated Responses API ``text.format`` payload."""

        result: JsonDict = {
            "type": "json_schema",
            "name": self.name,
            "strict": True,
            "schema": deepcopy(self.schema),
        }
        if self.description:
            result["description"] = self.description
        return result


class LLMClient(Protocol):
    """Minimal structured-completion client."""

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_payload: JsonDict,
        output_schema: StrictJSONSchema | None = None,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
        validation_retries: int | None = None,
    ) -> JsonDict:
        """Return one JSON object for a structured prompt."""


def completion_kwargs_for_agent(
    completion_method: Any,
    *,
    agent_id: str,
    system_prompt: str,
    user_payload: JsonDict,
    output_schema: StrictJSONSchema | None = None,
    validation_retries: int | None = None,
) -> dict[str, Any]:
    """Build one agent call, preserving compatibility with legacy clients."""

    kwargs: dict[str, Any] = {
        "system_prompt": system_prompt,
        "user_payload": user_payload,
    }
    if output_schema is not None:
        kwargs["output_schema"] = output_schema
    settings = llm_settings_for_agent(agent_id)
    overrides = {
        "model": settings.model,
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "reasoning_effort": settings.reasoning_effort,
        "max_output_tokens": settings.max_output_tokens,
    }
    for keyword, value in overrides.items():
        if value is not None and _accepts_keyword(completion_method, keyword):
            kwargs[keyword] = value
    if validation_retries is not None and _accepts_keyword(
        completion_method, "validation_retries"
    ):
        kwargs["validation_retries"] = validation_retries
    return kwargs


def complete_json_for_agent(
    llm_client: LLMClient,
    *,
    agent_id: str,
    system_prompt: str,
    user_payload: JsonDict,
    output_schema: StrictJSONSchema | None = None,
    validation_retries: int | None = None,
) -> JsonDict:
    """Complete JSON using the configured temperature for ``agent_id``."""

    method = llm_client.complete_json
    return method(
        **completion_kwargs_for_agent(
            method,
            agent_id=agent_id,
            system_prompt=system_prompt,
            user_payload=user_payload,
            output_schema=output_schema,
            validation_retries=validation_retries,
        )
    )


def _accepts_keyword(method: Any, keyword: str) -> bool:
    try:
        parameters = signature(method).parameters
    except (TypeError, ValueError):
        return False
    return keyword in parameters or any(
        parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def ensure_json_object(value: Any, stage: str) -> JsonDict:
    """Return a dict or raise a stage-specific response error."""

    from pathway_agent.shared.validation import LLMResponseError

    if not isinstance(value, dict):
        raise LLMResponseError(f"{stage} LLM response must be a JSON object")
    return value


def _validate_openai_strict_subset(schema: JsonDict) -> None:
    """Fail locally when a schema violates documented strict-mode limits."""

    forbidden = {
        "allOf",
        "oneOf",
        "not",
        "dependentRequired",
        "dependentSchemas",
        "if",
        "then",
        "else",
    }
    property_count = 0
    enum_value_count = 0
    counted_string_length = 0
    maximum_nesting = 0

    def visit(node: Any, *, path: str, nesting: int) -> None:
        nonlocal property_count
        nonlocal enum_value_count
        nonlocal counted_string_length
        nonlocal maximum_nesting
        if not isinstance(node, dict):
            return
        unsupported = forbidden.intersection(node)
        if unsupported:
            raise ValueError(
                f"Strict JSON Schema uses unsupported keywords at {path}: "
                f"{sorted(unsupported)}"
            )

        node_type = node.get("type")
        is_object = node_type == "object" or (
            isinstance(node_type, list) and "object" in node_type
        )
        next_nesting = nesting + 1 if is_object else nesting
        maximum_nesting = max(maximum_nesting, next_nesting)
        if is_object:
            properties = node.get("properties")
            if not isinstance(properties, dict):
                raise ValueError(f"Strict object schema lacks properties at {path}")
            required = node.get("required")
            if not isinstance(required, list) or set(required) != set(properties):
                raise ValueError(f"Strict object must require every property at {path}")
            if node.get("additionalProperties") is not False:
                raise ValueError(
                    f"Strict object must set additionalProperties=false at {path}"
                )
            property_count += len(properties)
            counted_string_length += sum(len(str(key)) for key in properties)
            for key, child in properties.items():
                visit(child, path=f"{path}.properties.{key}", nesting=next_nesting)

        enum = node.get("enum")
        if isinstance(enum, list):
            enum_value_count += len(enum)
            enum_strings = [str(item) for item in enum if isinstance(item, str)]
            enum_string_length = sum(len(item) for item in enum_strings)
            counted_string_length += enum_string_length
            if len(enum) > 250 and enum_string_length > 15_000:
                raise ValueError(
                    f"Strict enum exceeds the 15,000-character limit at {path}"
                )
        const = node.get("const")
        if isinstance(const, str):
            counted_string_length += len(const)

        definitions = node.get("$defs")
        if isinstance(definitions, dict):
            counted_string_length += sum(len(str(key)) for key in definitions)
            for key, child in definitions.items():
                visit(child, path=f"{path}.$defs.{key}", nesting=nesting)
        items = node.get("items")
        if isinstance(items, dict):
            visit(items, path=f"{path}.items", nesting=nesting)
        alternatives = node.get("anyOf")
        if isinstance(alternatives, list):
            for index, child in enumerate(alternatives):
                visit(child, path=f"{path}.anyOf[{index}]", nesting=nesting)

    visit(schema, path="$", nesting=0)
    if maximum_nesting > 10:
        raise ValueError("Strict JSON Schema exceeds 10 levels of object nesting")
    if property_count > 5_000:
        raise ValueError("Strict JSON Schema exceeds 5,000 object properties")
    if enum_value_count > 1_000:
        raise ValueError("Strict JSON Schema exceeds 1,000 enum values")
    if counted_string_length > 120_000:
        raise ValueError(
            "Strict JSON Schema exceeds the 120,000-character identifier/enum limit"
        )
