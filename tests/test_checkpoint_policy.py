from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from langgraph.checkpoint.memory import InMemorySaver

from pathway_agent.clinical_plan import api as clinical_api
from pathway_agent.resource_management import api as resource_api
from pathway_agent.runtime.checkpoints import transient_checkpoint


class _FakeGraph:
    def __init__(self, result: object) -> None:
        self._result = result

    async def ainvoke(self, values, *, config):
        return {"result": self._result, "error": None}


def test_transient_checkpoint_is_fresh_for_every_run() -> None:
    first = transient_checkpoint()
    second = transient_checkpoint()

    assert isinstance(first, InMemorySaver)
    assert isinstance(second, InMemorySaver)
    assert first is not second


def test_clinical_api_uses_transient_checkpoint_by_default(monkeypatch) -> None:
    sentinel_result = object()
    seen: list[object] = []

    def checkpoint_factory() -> InMemorySaver:
        saver = transient_checkpoint()
        seen.append(saver)
        return saver

    def graph_factory(*, dependencies, checkpointer):
        assert dependencies.llm_client is not None
        assert checkpointer is seen[-1]
        return _FakeGraph(sentinel_result)

    monkeypatch.setattr(clinical_api, "transient_checkpoint", checkpoint_factory)
    monkeypatch.setattr(clinical_api, "build_clinical_graph", graph_factory)

    result = asyncio.run(clinical_api.agenerate_treatment_plan({}, llm_client=object()))

    assert result is sentinel_result
    assert len(seen) == 1


def test_resource_api_uses_transient_checkpoint_by_default(monkeypatch) -> None:
    sentinel_result = object()
    seen: list[object] = []

    def checkpoint_factory() -> InMemorySaver:
        saver = transient_checkpoint()
        seen.append(saver)
        return saver

    def graph_factory(*, dependencies, checkpointer):
        assert dependencies is not None
        assert checkpointer is seen[-1]
        return _FakeGraph(sentinel_result)

    monkeypatch.setattr(resource_api, "transient_checkpoint", checkpoint_factory)
    monkeypatch.setattr(resource_api, "build_resource_graph", graph_factory)

    result = asyncio.run(
        resource_api.agenerate_resource_plan(
            {},
            planning_anchor=datetime(2026, 7, 28, tzinfo=UTC),
            idempotency_key="checkpoint-policy-test",
            mode="DETERMINISTIC_BASELINE",
            use_llm=False,
        )
    )

    assert result is sentinel_result
    assert len(seen) == 1
