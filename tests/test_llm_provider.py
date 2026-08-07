from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import ClassVar

import httpx
import pytest
from openai import APITimeoutError

from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.llm.providers import OpenAIResponsesLLMClient
from pathway_agent.shared.validation import LLMResponseError

STRICT_OK_SCHEMA = StrictJSONSchema(
    name="test_payload",
    description="A small test response.",
    schema={
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    },
)


class _TimeoutResponses:
    def create(self, **kwargs):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        raise APITimeoutError(request=request)


class _TimeoutClient:
    responses = _TimeoutResponses()


class _IncompleteDetails:
    reason = "max_output_tokens"


class _IncompleteResponse:
    status = "incomplete"
    incomplete_details = _IncompleteDetails()
    output_text = ""
    output: ClassVar[list[object]] = []


class _CompleteResponse:
    status = "completed"
    incomplete_details = None
    output_text = '{"ok": true}'
    output: ClassVar[list[object]] = []


class _AdaptiveResponses:
    def __init__(self) -> None:
        self.output_budgets: list[int] = []

    def create(self, **kwargs):
        self.output_budgets.append(kwargs["max_output_tokens"])
        if len(self.output_budgets) < 3:
            return _IncompleteResponse()
        return _CompleteResponse()


class _AdaptiveClient:
    def __init__(self) -> None:
        self.responses = _AdaptiveResponses()


class _CapturingResponses:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class _CapturingClient:
    def __init__(self, response: object) -> None:
        self.responses = _CapturingResponses(response)


def test_provider_wraps_transport_timeout_with_runtime_context() -> None:
    client = OpenAIResponsesLLMClient(
        model="test-model",
        client=_TimeoutClient(),
        max_retries=0,
    )
    with pytest.raises(
        LLMResponseError,
        match=r"model=test-model, timeout=.*APITimeoutError",
    ):
        client.complete_json(
            system_prompt="Return JSON.",
            user_payload={"stage": "test"},
        )


def test_provider_expands_output_budget_after_max_token_truncation() -> None:
    sdk_client = _AdaptiveClient()
    client = OpenAIResponsesLLMClient(
        model="test-model",
        client=sdk_client,
        max_output_tokens=8000,
        max_retry_output_tokens=24000,
        max_retries=2,
    )
    assert client.complete_json(
        system_prompt="Return JSON.",
        user_payload={"stage": "test"},
    ) == {"ok": True}
    assert sdk_client.responses.output_budgets == [8000, 16000, 24000]


def test_provider_sends_strict_json_schema_as_responses_text_format() -> None:
    sdk_client = _CapturingClient(_CompleteResponse())
    client = OpenAIResponsesLLMClient(
        model="test-model",
        client=sdk_client,
        max_retries=0,
    )

    assert client.complete_json(
        system_prompt="Return JSON.",
        user_payload={"stage": "test"},
        output_schema=STRICT_OK_SCHEMA,
    ) == {"ok": True}

    assert sdk_client.responses.calls[0]["text"] == {
        "format": {
            "type": "json_schema",
            "name": "test_payload",
            "description": "A small test response.",
            "strict": True,
            "schema": deepcopy(STRICT_OK_SCHEMA.schema),
        }
    }


def test_provider_keeps_json_object_fallback_without_schema() -> None:
    sdk_client = _CapturingClient(_CompleteResponse())
    client = OpenAIResponsesLLMClient(
        model="test-model",
        client=sdk_client,
        max_retries=0,
    )

    client.complete_json(
        system_prompt="Return JSON.",
        user_payload={"stage": "resource_test"},
    )

    assert sdk_client.responses.calls[0]["text"] == {"format": {"type": "json_object"}}


def test_provider_retries_when_response_violates_local_schema() -> None:
    invalid_response = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        output_text='{"unexpected": true}',
        output=[],
    )
    sdk_client = _CapturingClient(invalid_response)
    client = OpenAIResponsesLLMClient(
        model="test-model",
        client=sdk_client,
        max_retries=1,
    )

    with pytest.raises(LLMResponseError, match="structured output contract"):
        client.complete_json(
            system_prompt="Return JSON.",
            user_payload={"stage": "test"},
            output_schema=STRICT_OK_SCHEMA,
        )

    assert len(sdk_client.responses.calls) == 2


def test_provider_reports_structured_output_refusal_without_retrying() -> None:
    refusal_response = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        output_text="",
        output=[
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="refusal",
                        refusal="I cannot help with that request.",
                    )
                ]
            )
        ],
    )
    sdk_client = _CapturingClient(refusal_response)
    client = OpenAIResponsesLLMClient(
        model="test-model",
        client=sdk_client,
        max_retries=2,
    )

    with pytest.raises(LLMResponseError, match=r"model refused.*I cannot help"):
        client.complete_json(
            system_prompt="Return JSON.",
            user_payload={"stage": "test"},
            output_schema=STRICT_OK_SCHEMA,
        )

    assert len(sdk_client.responses.calls) == 1


def test_strict_schema_rejects_root_any_of() -> None:
    with pytest.raises(ValueError, match="root must not use anyOf"):
        StrictJSONSchema(
            name="invalid_root",
            schema={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False,
                    }
                ],
            },
        )
