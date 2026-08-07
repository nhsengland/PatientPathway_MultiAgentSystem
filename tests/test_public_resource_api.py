from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

from pathway_agent import (
    ResourcePlanningStatus,
    generate_resource_plan,
)
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    ClinicalTimeWindow,
    FrozenClinicalActivity,
    FrozenClinicalPlanHandoffV7,
    FrozenPathwayRoute,
    compute_clinical_plan_hash_v7,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityDuration,
    ActivityDurationStatus,
)
from pathway_agent.integration import (
    generate_integrated_patient_journey_for_case,
)
from pathway_agent.resource_management.domain.models import (
    ResourcePlanningMode,
    ResourceSnapshot,
)
from pathway_agent.resource_management.infrastructure.data.errors import (
    ResourceStateCompatibilityError,
)
from pathway_agent.resource_management.infrastructure.repository import (
    SimulationStateRepository,
)
from tests.resource_graph_runner import ResourceGraphService
from tests.structured_llm_stub import StructuredLLMStub

ANCHOR = datetime(2026, 7, 28, 8, tzinfo=UTC)


def _informational_handoff() -> FrozenClinicalPlanHandoffV7:
    activity = FrozenClinicalActivity(
        activity_id="activity:frozen:education",
        source_activity_id="activity:source:education",
        care_need_id="need:education",
        route_ids=["route:main"],
        phase_id="phase:discharge",
        activity_name="Explain the discharge plan",
        activity_type="patient_education",
        treatment_option_id="option:common",
        responsible_agent_id="nursing_agent",
        responsible_service="Nursing",
        responsible_service_codes=["MSC:824"],
        semantic_scope_key="patient_education|discharge",
        clinical_priority="routine",
        priority_provenance=["service:MSC:824"],
        decision_status="recommended",
        activation_status="active",
        condition_id="",
        timing_text="Before discharge",
        clinical_window=ClinicalTimeWindow(
            status="CLINICAL_WINDOW_UNSPECIFIED",
            source_text="Before discharge",
        ),
        activity_duration=ActivityDuration(
            status=ActivityDurationStatus.ESTIMATED,
            minutes_per_occurrence=10,
            occurrence_count=1,
            estimation_rationale=(
                "Ten minutes of resource-independent education time."
            ),
        ),
        clinical_setting_or_location_need="Inpatient ward",
        resource_requirements=[],
        monitoring_requirements=[],
        prerequisite_text=[],
    )
    route = FrozenPathwayRoute(
        route_id="route:main",
        route_name="Main inpatient route",
        route_type="primary",
        route_status="active",
        condition_id="",
        disposition="execute",
        treatment_option_id="option:common",
        phase_ids=["phase:discharge"],
        care_need_ids=["need:education"],
        activity_ids=[activity.activity_id],
    )
    handoff = FrozenClinicalPlanHandoffV7(
        handoff_id="pending",
        pseudonymous_case_id="case-pseudonymous",
        source_plan_hash="0" * 64,
        planning_anchor=ANCHOR.isoformat(),
        timezone="Europe/London",
        freeze_mode="simulation_auto_frozen",
        simulation_only=True,
        route_graph=[route],
        activities=[activity],
        temporal_edges=[],
        conditions=[],
        placement_envelopes=[],
        unresolved_fields=[f"activity:{activity.activity_id}:clinical_window"],
        semantic_validation_digest="b" * 64,
        provenance={"source": "test"},
    )
    digest = compute_clinical_plan_hash_v7(handoff)
    handoff = replace(
        handoff,
        handoff_id=f"handoff-{digest[:20]}",
        source_plan_hash=digest,
    )
    handoff.validate()
    return handoff


def _empty_snapshot() -> ResourceSnapshot:
    return ResourceSnapshot(
        hospital_model_id="DGH_AUTONOMOUS_SIM_V1",
        site_id="SITE_DGH_AUTONOMOUS",
        scenario_id="baseline_dgh_7d",
        snapshot_id="snapshot:test:1",
        as_of=ANCHOR,
        timezone="Europe/London",
        horizon_start_utc=ANCHOR,
        horizon_end_utc=ANCHOR + timedelta(days=7),
        slot_minutes=15,
        horizon_slots=672,
        quality_status="valid",
        content_hash="b" * 64,
        resources=(),
        capacity_calendar=(),
    )


class _PlanningMCP:
    def __init__(self, snapshot: ResourceSnapshot) -> None:
        self.snapshot = snapshot
        self.calls: tuple[object, ...] = ()
        self.source_plan_hash = ""
        self.hospital_model_id = snapshot.hospital_model_id
        self.site_id = snapshot.site_id
        self.canonical_scenario_id = snapshot.scenario_id
        self.snapshot_id = snapshot.snapshot_id
        self.scenario_id = snapshot.scenario_id
        self.resource_content_hash = snapshot.content_hash

    def invoke(
        self,
        tool_name: str,
        arguments: dict | None = None,
    ) -> dict:
        if tool_name != "get_resource_snapshot":
            raise ValueError(f"unsupported test MCP tool {tool_name}")
        identity = {
            "source_plan_hash": self.source_plan_hash,
            "hospital_model_id": self.hospital_model_id,
            "site_id": self.site_id,
            "scenario_id": self.canonical_scenario_id,
            "snapshot_id": self.snapshot_id,
            "resource_content_hash": self.resource_content_hash,
            "request_hash": "c" * 64,
            "response_hash": "d" * 64,
            "status": "ok",
        }
        self.calls = (
            *self.calls,
            {
                **identity,
                "call_id": f"mcp:test:commit:{len(self.calls) + 1}",
                "sequence": len(self.calls) + 1,
                "tool_name": tool_name,
            },
        )
        return self.snapshot.model_dump(mode="json")


class _Acquirer:
    calls: ClassVar[list[tuple[str, str]]] = []

    def __init__(self, service: _PlanningMCP) -> None:
        self.service = service

    def acquire(self, handoff: object, *, scenario_id: str) -> object:
        self.calls.append(("mcp_context", scenario_id))
        identity = {
            "source_plan_hash": self.service.source_plan_hash,
            "hospital_model_id": self.service.hospital_model_id,
            "site_id": self.service.site_id,
            "scenario_id": self.service.canonical_scenario_id,
            "snapshot_id": self.service.snapshot_id,
            "resource_content_hash": self.service.resource_content_hash,
            "request_hash": "a" * 64,
            "response_hash": "b" * 64,
            "status": "ok",
        }
        self.service.calls = (
            {
                **identity,
                "call_id": "mcp:test:snapshot",
                "sequence": 1,
                "tool_name": "get_resource_snapshot",
            },
            {
                **identity,
                "call_id": "mcp:test:quality",
                "sequence": 2,
                "tool_name": "get_resource_quality",
            },
        )
        return SimpleNamespace(
            snapshot=self.service.snapshot,
            mapping_rules=(),
            mcp_calls=(),
        )


def test_public_api_orchestrates_mcp_graph_and_repository(tmp_path: Path) -> None:
    handoff = _informational_handoff()
    snapshot = _empty_snapshot()
    planning_mcp = _PlanningMCP(snapshot)
    planning_mcp.source_plan_hash = handoff.source_plan_hash
    repository = SimulationStateRepository(tmp_path / "resource-graph.sqlite3")
    service = ResourceGraphService(
        planning_mcp_factory=lambda *args, **kwargs: planning_mcp,
        context_acquirer_factory=_Acquirer,
        repository_factory=lambda: repository,
    )

    result = service.generate(
        handoff,
        scenario_id="baseline_dgh_7d",
        planning_anchor=ANCHOR,
        random_seed=17,
        idempotency_key="request-17",
        mode=ResourcePlanningMode.DETERMINISTIC_BASELINE,
        use_llm=False,
    )

    assert result.status == ResourcePlanningStatus.COMPLETED
    assert _Acquirer.calls[-1] == ("mcp_context", "baseline_dgh_7d")
    assert repository.get_by_idempotency_key("request-17") == result


def test_public_api_replays_same_idempotent_request_without_duplicate_run(
    tmp_path: Path,
) -> None:
    handoff = _informational_handoff()
    planning_mcp = _PlanningMCP(_empty_snapshot())
    planning_mcp.source_plan_hash = handoff.source_plan_hash
    database = tmp_path / "resource_management_v3.db"
    service = ResourceGraphService(
        planning_mcp_factory=lambda *args, **kwargs: planning_mcp,
        context_acquirer_factory=_Acquirer,
        repository_factory=lambda: SimulationStateRepository(database),
    )

    first = service.generate(
        handoff,
        scenario_id="baseline_dgh_7d",
        planning_anchor=ANCHOR,
        idempotency_key="same-request",
        mode=ResourcePlanningMode.DETERMINISTIC_BASELINE,
        use_llm=False,
    )
    second = service.generate(
        handoff,
        scenario_id="baseline_dgh_7d",
        planning_anchor=ANCHOR,
        idempotency_key="same-request",
        mode=ResourcePlanningMode.DETERMINISTIC_BASELINE,
        use_llm=False,
    )

    assert first.status == ResourcePlanningStatus.COMPLETED
    assert second == first
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM planning_runs").fetchone()[0] == 1
        )


def test_public_api_returns_transaction_conflict_for_reused_key(
    tmp_path: Path,
) -> None:
    handoff = _informational_handoff()
    planning_mcp = _PlanningMCP(_empty_snapshot())
    planning_mcp.source_plan_hash = handoff.source_plan_hash
    database = tmp_path / "resource_management_v3.db"
    service = ResourceGraphService(
        planning_mcp_factory=lambda *args, **kwargs: planning_mcp,
        context_acquirer_factory=_Acquirer,
        repository_factory=lambda: SimulationStateRepository(database),
    )
    first = service.generate(
        handoff,
        planning_anchor=ANCHOR,
        idempotency_key="conflicting-request",
        random_seed=42,
        mode=ResourcePlanningMode.DETERMINISTIC_BASELINE,
        use_llm=False,
    )
    conflicting = service.generate(
        handoff,
        planning_anchor=ANCHOR,
        idempotency_key="conflicting-request",
        random_seed=43,
        mode=ResourcePlanningMode.DETERMINISTIC_BASELINE,
        use_llm=False,
    )

    assert first.status == ResourcePlanningStatus.COMPLETED
    assert conflicting.status == ResourcePlanningStatus.TRANSACTION_CONFLICT


def test_public_api_rechecks_mcp_snapshot_immediately_before_commit(
    tmp_path: Path,
) -> None:
    class _ChangedAtCommitMCP(_PlanningMCP):
        def invoke(
            self,
            tool_name: str,
            arguments: dict | None = None,
        ) -> dict:
            payload = super().invoke(tool_name, arguments)
            payload["snapshot_id"] = "snapshot:test:changed"
            payload["content_hash"] = "e" * 64
            return payload

    handoff = _informational_handoff()
    planning_mcp = _ChangedAtCommitMCP(_empty_snapshot())
    planning_mcp.source_plan_hash = handoff.source_plan_hash
    repository = SimulationStateRepository(tmp_path / "resource_management_v3.db")
    service = ResourceGraphService(
        planning_mcp_factory=lambda *args, **kwargs: planning_mcp,
        context_acquirer_factory=_Acquirer,
        repository_factory=lambda: repository,
    )

    result = service.generate(
        handoff,
        planning_anchor=ANCHOR,
        idempotency_key="stale-at-commit",
        mode=ResourcePlanningMode.DETERMINISTIC_BASELINE,
        use_llm=False,
    )

    assert result.status == ResourcePlanningStatus.TRANSACTION_CONFLICT
    assert "commit-time resource MCP identity changed" in result.warnings[-1]
    assert repository.get_by_idempotency_key("stale-at-commit") is None


def test_anchor_mismatch_fails_before_loading_resources() -> None:
    class MCPMustNotRun:
        def __init__(self) -> None:
            raise AssertionError("resource MCP must not run")

    service = ResourceGraphService(
        planning_mcp_factory=MCPMustNotRun,  # type: ignore[arg-type]
    )
    result = service.generate(
        _informational_handoff(),
        planning_anchor=ANCHOR + timedelta(minutes=15),
        idempotency_key="anchor-mismatch",
    )

    assert result.status == ResourcePlanningStatus.INVALID_HANDOFF
    assert result.entries == ()
    assert result.provenance["failure_stage"] == "handoff_validation"
    assert "does not match" in result.warnings[0]


def test_canonical_hash_mismatch_fails_before_constructing_mcp() -> None:
    handoff = replace(
        _informational_handoff(),
        source_plan_hash="a" * 64,
        handoff_id="handoff-" + "a" * 20,
    )
    called = False

    class MCPMustNotRun:
        def __init__(self, *args: object, **kwargs: object) -> None:
            nonlocal called
            called = True

    result = ResourceGraphService(
        planning_mcp_factory=MCPMustNotRun,  # type: ignore[arg-type]
    ).generate(
        handoff,
        planning_anchor=ANCHOR,
        idempotency_key="tampered-handoff",
    )

    assert not called
    assert result.status == ResourcePlanningStatus.INVALID_HANDOFF
    assert result.provenance["failure_stage"] == "handoff_validation"
    assert "canonical" in result.warnings[0] or "source_plan_hash" in result.warnings[0]


def test_di_planning_context_cannot_cross_hospital_identity() -> None:
    handoff = _informational_handoff()
    planning_mcp = _PlanningMCP(_empty_snapshot())
    planning_mcp.source_plan_hash = handoff.source_plan_hash
    planning_mcp.hospital_model_id = "ICB_MEDIUM_50K"

    result = ResourceGraphService(
        planning_mcp_factory=lambda *args, **kwargs: planning_mcp,
        context_acquirer_factory=_Acquirer,
        repository_factory=lambda: object(),  # type: ignore[arg-type]
    ).generate(
        handoff,
        scenario_id="baseline_dgh_7d",
        planning_anchor=ANCHOR,
        idempotency_key="cross-hospital-di",
    )

    assert result.status == ResourcePlanningStatus.RESOURCE_STATE_INCOMPATIBLE
    assert "hospital_model_id" in result.warnings[0]


def test_di_planning_context_cannot_omit_auditable_snapshot_traces() -> None:
    handoff = _informational_handoff()
    planning_mcp = _PlanningMCP(_empty_snapshot())
    planning_mcp.source_plan_hash = handoff.source_plan_hash

    class UntracedAcquirer:
        def __init__(self, service: object) -> None:
            self.service = service

        def acquire(self, handoff: object, *, scenario_id: str) -> object:
            return SimpleNamespace(
                snapshot=planning_mcp.snapshot,
                mapping_rules=(),
                mcp_calls=(),
            )

    result = ResourceGraphService(
        planning_mcp_factory=lambda *args, **kwargs: planning_mcp,
        context_acquirer_factory=UntracedAcquirer,
        repository_factory=lambda: object(),  # type: ignore[arg-type]
    ).generate(
        handoff,
        scenario_id="baseline_dgh_7d",
        planning_anchor=ANCHOR,
        idempotency_key="untraced-di",
    )

    assert result.status == ResourcePlanningStatus.RESOURCE_STATE_INCOMPATIBLE
    assert "no auditable call traces" in result.warnings[0]


def test_resource_loader_failure_is_a_typed_operational_result() -> None:
    class IncompatibleMCP:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise ResourceStateCompatibilityError(
                "cross-model snapshot",
                details=("DGH", "ICB"),
            )

    service = ResourceGraphService(
        planning_mcp_factory=IncompatibleMCP,  # type: ignore[arg-type]
    )
    result = service.generate(
        _informational_handoff(),
        planning_anchor=ANCHOR,
        idempotency_key="cross-model",
    )

    assert result.status == ResourcePlanningStatus.RESOURCE_STATE_INCOMPATIBLE
    assert result.entries == ()
    assert result.patient_journey == ()
    assert result.warnings == ("cross-model snapshot", "DGH", "ICB")


def test_real_mcp_binding_failure_is_preserved_in_public_trace() -> None:
    result = ResourceGraphService().generate(
        _informational_handoff(),
        scenario_id="invalid_cross_model",
        planning_anchor=ANCHOR,
        idempotency_key="cross-model-binding-trace",
    )

    assert result.status == ResourcePlanningStatus.RESOURCE_STATE_INCOMPATIBLE
    assert len(result.mcp_calls) == 1
    trace = result.mcp_calls[0]
    assert trace.tool_name == "bind_resource_snapshot"
    assert trace.status == "error"
    assert trace.hospital_model_id == "DGH_AUTONOMOUS_SIM_V1"
    assert trace.site_id is None
    assert trace.resource_content_hash is None
    assert trace.source_plan_hash == result.clinical_plan_hash


def test_top_level_api_rejects_naive_anchor_as_typed_result() -> None:
    result = generate_resource_plan(
        _informational_handoff(),
        planning_anchor=datetime(2026, 7, 28, 8),  # noqa: DTZ001 - invalid input
        idempotency_key="naive-anchor",
    )

    assert result.status == ResourcePlanningStatus.INVALID_HANDOFF
    assert result.solver_status == "not_run"


def test_public_prompt_mode_uses_llm_agents_and_run_bound_mcp(
    tmp_path: Path,
) -> None:
    service = ResourceGraphService(
        repository_factory=lambda: SimulationStateRepository(
            tmp_path / "prompt-resource-v3.db"
        )
    )

    result = service.generate(
        _informational_handoff(),
        scenario_id="baseline_dgh_7d",
        planning_anchor=ANCHOR,
        idempotency_key="prompt-public",
        use_llm=True,
        llm_client=StructuredLLMStub(),
    )

    assert result.status == ResourcePlanningStatus.COMPLETED
    assert result.mode == ResourcePlanningMode.PROMPT_MULTI_AGENT
    assert len(result.duration_decisions) == len(result.entries) == 1
    assert {trace.agent_id for trace in result.agent_traces} == {
        "unconstrained_duration_agent:duration:nursing_agent",
        "resource_plan_explanation_agent",
    }
    assert result.mcp_calls
    assert all(
        trace.hospital_model_id == "DGH_AUTONOMOUS_SIM_V1"
        and trace.site_id == "SITE_DGH_AUTONOMOUS"
        and trace.resource_content_hash
        for trace in result.mcp_calls
    )
    assert result.entries[0].scheduling_rationale
    assert "SOLVER_FACTS_SHA256:" not in (result.entries[0].scheduling_rationale)


def test_integrated_api_preserves_phase_one_result(
    monkeypatch,
) -> None:
    import pathway_agent.integration as service

    handoff = _informational_handoff()
    clinical = SimpleNamespace(frozen_resource_handoff=handoff)
    resource = SimpleNamespace(
        patient_journey=("segment",),
        status=ResourcePlanningStatus.DEFERRED_AWAITING_CAPACITY,
    )
    captured: dict[str, object] = {}

    async def fake_clinical(*args: object, **kwargs: object) -> object:
        captured["clinical_args"] = args
        captured["clinical_kwargs"] = kwargs
        return clinical

    async def fake_resource(*args: object, **kwargs: object) -> object:
        captured["resource_args"] = args
        captured["resource_kwargs"] = kwargs
        return resource

    monkeypatch.setattr(service, "agenerate_treatment_plan_for_case", fake_clinical)
    monkeypatch.setattr(service, "agenerate_resource_plan", fake_resource)
    client = StructuredLLMStub()

    result = generate_integrated_patient_journey_for_case(
        "surgical_case",
        planning_anchor=ANCHOR,
        idempotency_key="journey-request",
        scenario_id="pressure_dgh_7d",
        random_seed=7,
        mode=ResourcePlanningMode.PROMPT_MULTI_AGENT,
        use_llm=True,
        llm_client=client,
    )

    assert result.clinical_plan is clinical
    assert result.resource_plan is resource
    assert result.patient_journey == ("segment",)
    assert captured["resource_args"] == (handoff,)
    assert captured["resource_kwargs"] == {
        "scenario_id": "pressure_dgh_7d",
        "planning_anchor": ANCHOR,
        "random_seed": 7,
        "idempotency_key": "journey-request",
        "mode": ResourcePlanningMode.PROMPT_MULTI_AGENT,
        "use_llm": True,
        "llm_client": client,
        "agent_configuration": None,
    }
    assert captured["clinical_kwargs"] == {
        "registry": None,
        "use_llm": True,
        "llm_client": client,
        "protocol_context": None,
        "planning_anchor": ANCHOR,
    }


def test_integrated_api_resolves_one_client_for_both_prompt_stages(
    monkeypatch,
) -> None:
    import pathway_agent.integration as service

    handoff = _informational_handoff()
    clinical = SimpleNamespace(frozen_resource_handoff=handoff)
    resource = SimpleNamespace(
        patient_journey=(),
        status=ResourcePlanningStatus.COMPLETED,
    )
    shared_client = StructuredLLMStub()
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        service,
        "build_default_llm_client",
        lambda: shared_client,
    )

    async def fake_clinical(*args: object, **kwargs: object) -> object:
        captured["clinical_client"] = kwargs["llm_client"]
        return clinical

    async def fake_resource(*args: object, **kwargs: object) -> object:
        captured["resource_client"] = kwargs["llm_client"]
        captured["resource_use_llm"] = kwargs["use_llm"]
        return resource

    monkeypatch.setattr(service, "agenerate_treatment_plan_for_case", fake_clinical)
    monkeypatch.setattr(service, "agenerate_resource_plan", fake_resource)

    generate_integrated_patient_journey_for_case(
        "surgical_case",
        planning_anchor=ANCHOR,
        idempotency_key="shared-client",
        use_llm=True,
    )

    assert captured == {
        "clinical_client": shared_client,
        "resource_client": shared_client,
        "resource_use_llm": True,
    }


def test_integrated_baseline_keeps_clinical_llm_and_disables_resource_llm(
    monkeypatch,
) -> None:
    import pathway_agent.integration as service

    handoff = _informational_handoff()
    clinical = SimpleNamespace(frozen_resource_handoff=handoff)
    resource = SimpleNamespace(
        patient_journey=(),
        status=ResourcePlanningStatus.COMPLETED,
    )
    shared_client = StructuredLLMStub()
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        service,
        "build_default_llm_client",
        lambda: shared_client,
    )

    async def fake_clinical(*args: object, **kwargs: object) -> object:
        captured["clinical_use_llm"] = kwargs["use_llm"]
        captured["clinical_client"] = kwargs["llm_client"]
        return clinical

    async def fake_resource(*args: object, **kwargs: object) -> object:
        captured["resource_mode"] = kwargs["mode"]
        captured["resource_use_llm"] = kwargs["use_llm"]
        captured["resource_client"] = kwargs["llm_client"]
        return resource

    monkeypatch.setattr(service, "agenerate_treatment_plan_for_case", fake_clinical)
    monkeypatch.setattr(service, "agenerate_resource_plan", fake_resource)

    generate_integrated_patient_journey_for_case(
        "surgical_case",
        planning_anchor=ANCHOR,
        idempotency_key="baseline-shared-client",
        mode=ResourcePlanningMode.DETERMINISTIC_BASELINE,
        use_llm=True,
    )

    assert captured == {
        "clinical_use_llm": True,
        "clinical_client": shared_client,
        "resource_mode": ResourcePlanningMode.DETERMINISTIC_BASELINE,
        "resource_use_llm": False,
        "resource_client": shared_client,
    }
