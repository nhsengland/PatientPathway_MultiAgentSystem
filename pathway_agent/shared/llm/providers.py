"""Optional OpenAI provider for structured planning agents."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from pathway_agent.shared.llm.client import (
    JSONCompletion,
    StrictJSONSchema,
    ensure_json_object,
)
from pathway_agent.shared.paths import PROJECT_ROOT
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import ConfigurationError, LLMResponseError


def load_project_dotenv() -> None:
    """Load project .env if python-dotenv is installed."""

    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for path in (Path.cwd() / ".env", PROJECT_ROOT / ".env"):
        if path.exists():
            load_dotenv(dotenv_path=path, override=False)
            return


def llm_enabled_from_env() -> bool:
    """Return whether environment asks for LLM-backed execution."""

    load_project_dotenv()
    return os.getenv("PATHWAY_AGENT_USE_LLM", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


class OpenAIResponsesLLMClient:
    """JSON completion client backed by the OpenAI Responses API."""

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        max_output_tokens: int | None = None,
        max_retries: int | None = None,
        temperature: float | None = None,
    ) -> None:
        load_project_dotenv()
        self.model = (
            model
            or os.getenv("PATHWAY_AGENT_OPENAI_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "gpt-4.1-mini"
        )
        # Agent calls normally override this from agent_llm_settings.py. Keep the
        # same fixed default for direct provider calls; do not silently expand it.
        self.max_output_tokens = (
            16000 if max_output_tokens is None else max_output_tokens
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("PATHWAY_AGENT_LLM_MAX_RETRIES", "2"))
        )
        self.transport_max_retries = int(
            os.getenv("PATHWAY_AGENT_LLM_TRANSPORT_MAX_RETRIES", "2")
        )
        self.timeout_seconds = float(
            os.getenv("PATHWAY_AGENT_LLM_TIMEOUT_SECONDS", "180")
        )
        self.temperature = 0.0 if temperature is None else float(temperature)
        self.client = client or self._build_client(
            timeout_seconds=self.timeout_seconds,
            max_retries=self.transport_max_retries,
        )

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
        base_payload = json.dumps(user_payload, ensure_ascii=True, default=str)
        request_model = self.model if model is None else str(model).strip()
        if not request_model:
            raise ValueError("model must be a non-empty string")
        request_temperature = (
            self.temperature if temperature is None else float(temperature)
        )
        if not 0.0 <= request_temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        request_top_p = None if top_p is None else float(top_p)
        if request_top_p is not None and not 0.0 <= request_top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1")
        if reasoning_effort not in {None, "minimal", "low", "medium", "high"}:
            raise ValueError(
                "reasoning_effort must be minimal, low, medium, high, or None"
            )
        request_output_tokens = (
            self.max_output_tokens if max_output_tokens is None else max_output_tokens
        )
        if (
            isinstance(request_output_tokens, bool)
            or not isinstance(request_output_tokens, int)
            or request_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        request_validation_retries = (
            self.max_retries
            if validation_retries is None
            else validation_retries
        )
        if (
            isinstance(request_validation_retries, bool)
            or not isinstance(request_validation_retries, int)
            or request_validation_retries < 0
        ):
            raise ValueError("validation_retries must be a non-negative integer")
        last_error: Exception | None = None
        total_input_tokens = 0
        total_output_tokens = 0
        usage_observed = False
        for attempt in range(request_validation_retries + 1):
            retry_note = (
                ""
                if attempt == 0
                else (
                    "\n\nPrevious response failed technical JSON validation. "
                    "Regenerate the same clinical content as one complete valid JSON object only."
                )
            )
            request_input = (
                "Return one valid JSON object for this request.\n\nPayload:\n"
                + base_payload
                + retry_note
            )
            try:
                request_kwargs: dict[str, Any] = {
                    "model": request_model,
                    "instructions": system_prompt,
                    "input": request_input,
                    "max_output_tokens": request_output_tokens,
                    "text": {
                        "format": (
                            output_schema.text_format()
                            if output_schema is not None
                            else {"type": "json_object"}
                        )
                    },
                    "store": False,
                }
                if reasoning_effort is None:
                    request_kwargs["temperature"] = request_temperature
                else:
                    request_kwargs["reasoning"] = {"effort": reasoning_effort}
                if request_top_p is not None and reasoning_effort is None:
                    request_kwargs["top_p"] = request_top_p
                response = self.client.responses.create(**request_kwargs)
            except Exception as exc:
                if _is_openai_transport_error(exc):
                    raise LLMResponseError(
                        "OpenAI request failed after transport retries "
                        f"(model={request_model}, timeout={self.timeout_seconds}s): "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                raise
            input_tokens, output_tokens = _response_usage(response)
            if input_tokens is not None or output_tokens is not None:
                usage_observed = True
                total_input_tokens += input_tokens or 0
                total_output_tokens += output_tokens or 0
            incomplete_reason = _response_incomplete_reason(response)
            if incomplete_reason:
                raise LLMResponseError(
                    "OpenAI response was incomplete before a complete JSON object "
                    f"was returned (reason={incomplete_reason}, "
                    f"max_output_tokens={request_output_tokens})"
                )
            refusal = _response_refusal(response)
            if refusal:
                raise LLMResponseError(
                    "OpenAI model refused the structured-output request: "
                    f"{refusal[:500]}"
                )
            text = getattr(response, "output_text", None) or _extract_response_text(
                response
            )
            if not text:
                last_error = LLMResponseError(
                    "OpenAI response did not include text output"
                )
                continue
            try:
                parsed = _loads_json_with_safe_repair(text)
                parsed_object = ensure_json_object(parsed, "openai_completion")
                if output_schema is not None:
                    Draft202012Validator(output_schema.schema).validate(parsed_object)
                return JSONCompletion(
                    parsed_object,
                    input_tokens=(total_input_tokens if usage_observed else None),
                    output_tokens=(total_output_tokens if usage_observed else None),
                )
            except (json.JSONDecodeError, LLMResponseError, ValidationError) as exc:
                last_error = LLMResponseError(
                    "OpenAI response did not satisfy the requested structured output "
                    f"contract after safe repair: {type(exc).__name__}: {exc}; "
                    f"response={text[:500]}"
                )
                if attempt >= request_validation_retries:
                    raise last_error from exc
        raise LLMResponseError(
            f"OpenAI structured completion failed after retries: {last_error}"
        ) from last_error

    @staticmethod
    def _build_client(timeout_seconds: float, max_retries: int) -> Any:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ConfigurationError(
                "The openai package is required for LLM-backed execution"
            ) from exc
        return OpenAI(timeout=timeout_seconds, max_retries=max_retries)


def build_default_llm_client() -> OpenAIResponsesLLMClient:
    """Build the default configured LLM client."""

    return OpenAIResponsesLLMClient()


def _extract_response_text(response: Any) -> str:
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                chunks.append(str(text))
    return "".join(chunks)


def _response_refusal(response: Any) -> str:
    """Return a Structured Outputs refusal without treating it as malformed JSON."""

    direct_refusal = _get_response_field(response, "refusal")
    if direct_refusal:
        return str(direct_refusal)
    for item in _get_response_field(response, "output") or []:
        for content in _get_response_field(item, "content") or []:
            refusal = _get_response_field(content, "refusal")
            if refusal:
                return str(refusal)
    return ""


def _get_response_field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _response_incomplete_reason(response: Any) -> str:
    """Return the API's incomplete reason, preserving it for retry decisions."""

    status = str(getattr(response, "status", "") or "").lower()
    details = getattr(response, "incomplete_details", None)
    reason = (
        str(getattr(details, "reason", "") or "").lower() if details is not None else ""
    )
    if reason:
        return reason
    if status in {"incomplete", "truncated"}:
        return status
    return ""


def _response_usage(response: Any) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    return (
        int(input_tokens) if input_tokens is not None else None,
        int(output_tokens) if output_tokens is not None else None,
    )


def _is_openai_transport_error(exc: Exception) -> bool:
    """Identify SDK transport failures without exposing SDK exceptions upstream."""

    try:
        from openai import APIConnectionError, APITimeoutError
    except ImportError:
        return False
    return isinstance(exc, (APITimeoutError, APIConnectionError))


def _loads_json_with_safe_repair(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = _safe_json_repair(text)
        return json.loads(repaired)


def _safe_json_repair(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?", "", value, flags=re.IGNORECASE).strip()
        value = re.sub(r"```$", "", value).strip()
    start = value.find("{")
    end = value.rfind("}")
    if start >= 0 and end > start:
        value = value[start : end + 1]
    value = re.sub(r",(\s*[}\]])", r"\1", value)
    return value
