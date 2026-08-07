"""Test-only convenience harness for invoking the production resource graph."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from pathway_agent.resource_management.api import (
    activate_condition,
    generate_resource_plan,
    replan_resource_event,
)
from pathway_agent.resource_management.domain.models import ResourcePlanningMode
from pathway_agent.resource_management.graph.builder import ResourceGraphDependencies


class _NoCommitRepository:
    def commit(self, result: Any, **kwargs: Any) -> Any:
        return result


class _BoundPlanningMCP:
    def __init__(self, handoff: Any, snapshot: Any) -> None:
        self.source_plan_hash = _field(handoff, "source_plan_hash")
        self.scenario_id = snapshot.scenario_id
        self.canonical_scenario_id = snapshot.scenario_id
        self.snapshot_id = snapshot.snapshot_id
        self.hospital_model_id = snapshot.hospital_model_id
        self.site_id = snapshot.site_id
        self.resource_content_hash = snapshot.content_hash
        self.calls = ()
        self._handoff = handoff
        self._snapshot = snapshot

    def fork_for_snapshot(self, snapshot: Any) -> _BoundPlanningMCP:
        return _BoundPlanningMCP(self._handoff, snapshot)

    def invoke(self, tool_name: str, arguments: dict | None = None) -> dict:
        if tool_name != "get_resource_snapshot":
            raise AssertionError(
                f"baseline graph unexpectedly called MCP tool {tool_name}"
            )
        return {
            "hospital_model_id": self.hospital_model_id,
            "site_id": self.site_id,
            "scenario_id": self.scenario_id,
            "snapshot_id": self.snapshot_id,
            "content_hash": self.resource_content_hash,
        }


class ResourceGraphRunner:
    def __init__(
        self,
        *,
        random_seed: int = 42,
        llm_client: Any | None = None,
        mode: ResourcePlanningMode | str = ResourcePlanningMode.PROMPT_MULTI_AGENT,
        use_llm: bool | None = None,
        agent_configuration: Any | None = None,
        enable_duration_agents: bool = True,
        enable_domain_agents: bool = True,
        enable_site_manager_agent: bool = True,
        enable_explanation_agent: bool = True,
        duration_evidence_mode: str = "clinical_plus_mcp",
        max_agent_concurrency: int = 8,
        repository: Any | None = None,
        scheduler: Any | None = None,
    ) -> None:
        self.options = {
            "random_seed": random_seed,
            "llm_client": llm_client,
            "mode": mode,
            "use_llm": use_llm,
            "agent_configuration": agent_configuration,
            "enable_duration_agents": enable_duration_agents,
            "enable_domain_agents": enable_domain_agents,
            "enable_site_manager_agent": enable_site_manager_agent,
            "enable_explanation_agent": enable_explanation_agent,
            "duration_evidence_mode": duration_evidence_mode,
            "max_agent_concurrency": max_agent_concurrency,
        }
        self.repository = repository or _NoCommitRepository()
        self.scheduler = scheduler
        ResourceGraphDependencies(
            llm_client=llm_client, scheduler=scheduler
        ).create_engine(self.options)

    def _configuration_hash(self, handoff: Any) -> str:
        dependencies = ResourceGraphDependencies(
            llm_client=self.options["llm_client"], scheduler=self.scheduler
        )
        return dependencies.create_engine(self.options)._configuration_hash(handoff)

    def run(
        self,
        handoff: Any,
        *,
        snapshot: Any,
        mapping_rules: Any = (),
        idempotency_key: str,
        planning_anchor: Any | None = None,
        previous_result: Any | None = None,
        planning_mcp: Any | None = None,
    ) -> Any:
        anchor = planning_anchor or _field(handoff, "planning_anchor")
        if isinstance(anchor, str):
            from datetime import datetime

            anchor = datetime.fromisoformat(anchor)
        service = planning_mcp or _BoundPlanningMCP(handoff, snapshot)
        _complete_identity(service, handoff, snapshot)
        dependencies = ResourceGraphDependencies(
            llm_client=self.options["llm_client"],
            planning_mcp_factory=lambda *args, **kwargs: service,
            context_acquirer_factory=lambda value: _FixedAcquirer(
                value, snapshot, mapping_rules
            ),
            repository_factory=lambda: self.repository,
            scheduler=self.scheduler,
        )
        return generate_resource_plan(
            handoff,
            scenario_id=snapshot.scenario_id,
            planning_anchor=anchor,
            idempotency_key=idempotency_key,
            snapshot=snapshot,
            previous_result=previous_result,
            dependencies=dependencies,
            checkpointer=InMemorySaver(),
            thread_id=f"test:{uuid4().hex}",
            **self.options,
        )

    def replan_after_event(self, handoff: Any, **kwargs: Any) -> Any:
        return self._replan(replan_resource_event, handoff, **kwargs)

    def replan_after_condition_activation(self, handoff: Any, **kwargs: Any) -> Any:
        return self._replan(activate_condition, handoff, **kwargs)

    def _replan(self, function: Any, handoff: Any, **kwargs: Any) -> Any:
        snapshot = kwargs["snapshot"]
        mapping_rules = kwargs.pop("mapping_rules", ())
        planning_mcp = kwargs.pop("planning_mcp", None)
        service = planning_mcp or _BoundPlanningMCP(handoff, snapshot)
        _complete_identity(service, handoff, snapshot)
        dependencies = ResourceGraphDependencies(
            llm_client=self.options["llm_client"],
            planning_mcp_factory=lambda *args, **values: service,
            context_acquirer_factory=lambda value: _FixedAcquirer(
                value, snapshot, mapping_rules
            ),
            repository_factory=lambda: self.repository,
            scheduler=self.scheduler,
        )
        planning_anchor = kwargs.pop("planning_anchor", None) or _field(
            handoff, "planning_anchor"
        )
        if isinstance(planning_anchor, str):
            from datetime import datetime

            planning_anchor = datetime.fromisoformat(planning_anchor)
        return function(
            handoff,
            dependencies=dependencies,
            checkpointer=InMemorySaver(),
            thread_id=f"test:{uuid4().hex}",
            scenario_id=snapshot.scenario_id,
            planning_anchor=planning_anchor,
            **kwargs,
            **self.options,
        )


class _FixedAcquirer:
    def __init__(self, service: Any, snapshot: Any, mapping_rules: Any) -> None:
        self.service = service
        self.snapshot = snapshot
        self.mapping_rules = mapping_rules

    def acquire(self, handoff: Any, *, scenario_id: str) -> Any:
        if not getattr(self.service, "calls", ()):
            identity = {
                "source_plan_hash": self.service.source_plan_hash,
                "hospital_model_id": self.snapshot.hospital_model_id,
                "site_id": self.snapshot.site_id,
                "scenario_id": self.snapshot.scenario_id,
                "snapshot_id": self.snapshot.snapshot_id,
                "resource_content_hash": self.snapshot.content_hash,
                "request_hash": "a" * 64,
                "response_hash": "b" * 64,
                "status": "ok",
            }
            self.service.calls = tuple(
                {
                    **identity,
                    "call_id": f"test:{index}",
                    "sequence": index,
                    "tool_name": tool,
                }
                for index, tool in enumerate(
                    ("get_resource_snapshot", "get_resource_quality"), start=1
                )
            )
        return SimpleNamespace(
            snapshot=self.snapshot,
            mapping_rules=self.mapping_rules,
        )


def _complete_identity(service: Any, handoff: Any, snapshot: Any) -> None:
    defaults = {
        "source_plan_hash": _field(handoff, "source_plan_hash"),
        "scenario_id": snapshot.scenario_id,
        "canonical_scenario_id": snapshot.scenario_id,
        "snapshot_id": snapshot.snapshot_id,
        "hospital_model_id": snapshot.hospital_model_id,
        "site_id": snapshot.site_id,
        "resource_content_hash": snapshot.content_hash,
        "calls": (),
    }
    for name, value in defaults.items():
        if not hasattr(service, name):
            setattr(service, name, value)


def _field(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else getattr(value, key)


class ResourceGraphService:
    """Dependency-injected facade used only to test the graph boundary."""

    def __init__(
        self,
        *,
        planning_mcp_factory: Any = None,
        context_acquirer_factory: Any = None,
        repository_factory: Any = None,
    ) -> None:
        self.dependencies = ResourceGraphDependencies()
        if planning_mcp_factory is not None:
            self.dependencies.planning_mcp_factory = planning_mcp_factory
        if context_acquirer_factory is not None:
            self.dependencies.context_acquirer_factory = context_acquirer_factory
        if repository_factory is not None:
            self.dependencies.repository_factory = repository_factory

    def generate(self, handoff: Any, **kwargs: Any) -> Any:
        return generate_resource_plan(
            handoff,
            dependencies=self.dependencies,
            checkpointer=InMemorySaver(),
            thread_id=f"test:{uuid4().hex}",
            **kwargs,
        )
