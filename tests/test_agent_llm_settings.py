from __future__ import annotations

from pathway_agent.resource_management.agents.registry import PROMPT_AGENT_CLASSES
from pathway_agent.shared.llm.agent_llm_settings import (
    AGENT_LLM_SETTINGS,
    CLINICAL_AGENT_LLM_SETTINGS,
    AgentLLMSettings,
)
from pathway_agent.shared.llm.client import complete_json_for_agent


def test_every_agent_group_has_an_explicit_llm_configuration() -> None:
    resource_agent_ids = {agent.AGENT_ID for agent in PROMPT_AGENT_CLASSES}
    expected_clinical_ids = {
        "clinical_pathway_architect_agent",
        "service_identification_agent",
        "clinical_agent",
        "mdt_plan_integrator_agent",
    }

    assert expected_clinical_ids == set(CLINICAL_AGENT_LLM_SETTINGS)
    assert expected_clinical_ids | resource_agent_ids <= set(AGENT_LLM_SETTINGS)


def test_agent_settings_default_to_fixed_16000_output_limit() -> None:
    assert AgentLLMSettings().max_output_tokens == 16000


def test_service_identification_uses_luna_for_scope_reconciliation() -> None:
    settings = CLINICAL_AGENT_LLM_SETTINGS["service_identification_agent"]

    assert settings.model == "gpt-5.6-luna"
    assert settings.temperature == 0.0
    assert settings.reasoning_effort == "medium"


def test_route_integrator_uses_deterministic_high_capacity_settings() -> None:
    settings = CLINICAL_AGENT_LLM_SETTINGS["mdt_plan_integrator_agent"]

    assert settings.temperature == 0.0
    assert settings.reasoning_effort == "medium"
    assert settings.max_output_tokens == 32000


def test_agent_temperature_is_forwarded_when_client_supports_it(monkeypatch) -> None:
    calls: list[dict] = []

    class Client:
        def complete_json(
            self,
            *,
            system_prompt: str,
            user_payload: dict,
            temperature: float | None = None,
        ) -> dict:
            calls.append(
                {
                    "system_prompt": system_prompt,
                    "user_payload": user_payload,
                    "temperature": temperature,
                }
            )
            return {"ok": True}

    monkeypatch.setitem(
        AGENT_LLM_SETTINGS,
        "imaging_agent",
        AgentLLMSettings(temperature=0.37),
    )

    assert complete_json_for_agent(
        Client(),
        agent_id="imaging_agent",
        system_prompt="Return JSON.",
        user_payload={"stage": "test"},
    ) == {"ok": True}
    assert calls[0]["temperature"] == 0.37


def test_all_agent_request_settings_are_forwarded(monkeypatch) -> None:
    calls: list[dict] = []

    class Client:
        def complete_json(self, **kwargs) -> dict:
            calls.append(kwargs)
            return {"ok": True}

    monkeypatch.setitem(
        AGENT_LLM_SETTINGS,
        "imaging_agent",
        AgentLLMSettings(
            model="test-model-for-imaging",
            temperature=0.25,
            top_p=0.8,
            reasoning_effort="medium",
            max_output_tokens=3210,
        ),
    )

    assert complete_json_for_agent(
        Client(),
        agent_id="imaging_agent",
        system_prompt="Return JSON.",
        user_payload={"stage": "test"},
    ) == {"ok": True}
    assert calls[0] == {
        "system_prompt": "Return JSON.",
        "user_payload": {"stage": "test"},
        "model": "test-model-for-imaging",
        "temperature": 0.25,
        "top_p": 0.8,
        "reasoning_effort": "medium",
        "max_output_tokens": 3210,
    }


def test_legacy_client_without_agent_settings_remains_compatible() -> None:
    class LegacyClient:
        def complete_json(self, *, system_prompt: str, user_payload: dict) -> dict:
            return {"ok": True}

    assert complete_json_for_agent(
        LegacyClient(),
        agent_id="imaging_agent",
        system_prompt="Return JSON.",
        user_payload={"stage": "test"},
    ) == {"ok": True}
