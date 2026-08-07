from __future__ import annotations

import asyncio

import pytest

from pathway_agent.resource_management.agents._shared.contracts import (
    AgentExecutionFailure,
    PromptAgentConfiguration,
)
from pathway_agent.resource_management.agents.registry import (
    ImagingAgent,
    ResourcePlanExplanationAgent,
    UnconstrainedDurationAgent,
    assert_prompt_driven_agent_contracts,
)
from pathway_agent.resource_management.domain.models import (
    DurationDecisionBasis,
    OperationalDurationDecision,
)
from pathway_agent.resource_management.evaluation import (
    evaluate_duration_decisions,
)
from pathway_agent.shared.llm.client import JSONCompletion


class SequenceClient:
    def __init__(self, *responses: dict) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.model_id = "structured-test-model"

    def complete_json(self, *, system_prompt: str, user_payload: dict) -> dict:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_payload": user_payload,
            }
        )
        return self.responses.pop(0)


CONFIG = PromptAgentConfiguration(
    model_id="structured-test-model",
    profile_id="radiology",
    profile_version="1",
)


def _duration_output(*, activity_id: str = "activity:ct") -> dict:
    return {
        "activity_id": activity_id,
        "agent_id": "unconstrained_duration_agent:radiology",
        "unconstrained_minutes_per_occurrence": 30,
        "occurrence_count": 1,
        "basis": "clinical",
        "rationale": (
            "The clinical 30-minute intrinsic execution estimate is retained."
        ),
        "evidence_ids": [],
        "excluded_evidence_ids": ["evidence:theatre-hold"],
        "disagreement": False,
    }


def _duration_context() -> dict:
    return {
        "activity_id": "activity:ct",
        "activity_type": "diagnostic_imaging",
        "activity_duration": {
            "status": "estimated",
            "minutes_per_occurrence": 30,
            "occurrence_count": 1,
            "estimation_rationale": "Clinical intrinsic estimate.",
        },
    }


def _duration_evidence() -> list[dict]:
    return [
        {
            "evidence_id": "evidence:theatre-hold",
            "role": "resource_hold",
            "minutes": 120,
        },
        {
            "evidence_id": "evidence:ct-service",
            "role": "intrinsic_service_reference",
            "minutes": 35,
        },
    ]


def test_prompt_agent_class_audit_passes() -> None:
    assert_prompt_driven_agent_contracts()


def test_duration_agent_corrects_once_and_keeps_resource_hold_separate() -> None:
    client = SequenceClient(
        _duration_output(activity_id="activity:invented"),
        _duration_output(),
    )
    agent = UnconstrainedDurationAgent(
        llm_client=client,
        configuration=CONFIG,
    )

    run = asyncio.run(
        agent.run(
            activity_context=_duration_context(),
            duration_evidence=_duration_evidence(),
            responsible_profile={"agent_id": "radiology"},
        )
    )

    assert run.output.unconstrained_minutes_per_occurrence == 30
    assert run.output.excluded_evidence_ids == ("evidence:theatre-hold",)
    assert run.trace.attempts == 2
    assert run.trace.correction_used is True


def test_duration_agent_canonicalises_locked_clinical_basis_fields() -> None:
    response = _duration_output()
    response["unconstrained_minutes_per_occurrence"] = 45
    response["occurrence_count"] = 7
    response["evidence_ids"] = ["estimation_rationale"]
    response["excluded_evidence_ids"] = ["evidence:ct-service"]
    client = SequenceClient(response)
    agent = UnconstrainedDurationAgent(
        llm_client=client,
        configuration=CONFIG,
    )

    run = asyncio.run(
        agent.run(
            activity_context=_duration_context(),
            duration_evidence=_duration_evidence(),
            responsible_profile={"agent_id": "radiology"},
        )
    )

    assert run.output.unconstrained_minutes_per_occurrence == 30
    assert run.output.occurrence_count == 1
    assert run.output.evidence_ids == ()
    assert run.output.excluded_evidence_ids == ("evidence:theatre-hold",)
    assert run.trace.attempts == 1


def test_duration_agent_fails_after_two_invalid_outputs() -> None:
    client = SequenceClient(
        _duration_output(activity_id="activity:invented"),
        _duration_output(activity_id="activity:still-invented"),
    )
    agent = UnconstrainedDurationAgent(
        llm_client=client,
        configuration=CONFIG,
    )

    with pytest.raises(AgentExecutionFailure) as raised:
        asyncio.run(
            agent.run(
                activity_context=_duration_context(),
                duration_evidence=_duration_evidence(),
                responsible_profile={"agent_id": "radiology"},
            )
        )

    assert raised.value.status == "AGENT_FAILURE"
    assert raised.value.trace.attempts == 2


def test_duration_agent_rejects_queue_input_before_llm_call() -> None:
    client = SequenceClient(_duration_output())
    agent = UnconstrainedDurationAgent(
        llm_client=client,
        configuration=CONFIG,
    )
    evidence = [
        {
            "evidence_id": "evidence:queue",
            "role": "queue_wait",
            "minutes": 90,
        }
    ]

    with pytest.raises(ValueError, match="queue_wait"):
        asyncio.run(
            agent.run(
                activity_context=_duration_context(),
                duration_evidence=evidence,
                responsible_profile={"agent_id": "radiology"},
            )
        )

    assert client.calls == []


def test_domain_agent_rejects_invented_candidate_then_corrects() -> None:
    invalid = {
        "contribution_id": "placeholder",
        "activity_id": "activity:ct",
        "requirement_id": "requirement:ct",
        "agent_id": "imaging_agent",
        "resource_kind": "imaging",
        "options": [
            {
                "option_id": "option:invented",
                "requirement_id": "requirement:ct",
                "resource_id": "scanner:invented",
                "rank": 1,
                "candidate_start_slot": None,
                "candidate_end_slot": None,
                "rationale": "Invented candidate.",
                "evidence_ids": ["unknown:evidence"],
            }
        ],
        "hard_failures": [],
        "professional_rationale": "Invalid first attempt.",
    }

    class DomainClient:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def complete_json(self, *, system_prompt: str, user_payload: dict) -> dict:
            self.calls.append(user_payload)
            expected = user_payload["expected_contribution_id"]
            if len(self.calls) == 1:
                return {**invalid, "contribution_id": expected}
            evidence_id = user_payload["mcp_evidence"][0]["evidence_id"]
            return {
                **invalid,
                "contribution_id": expected,
                "options": [
                    {
                        **invalid["options"][0],
                        "option_id": "option:scanner-1",
                        "resource_id": "scanner:1",
                        "evidence_ids": [evidence_id],
                        "rationale": "Grounded MCP candidate.",
                    }
                ],
                "professional_rationale": "Grounded correction.",
            }

    metadata = {
        "scenario_id": "tiny_golden",
        "snapshot_id": "snapshot:1",
    }

    def mcp_query(tool_name: str, arguments: dict) -> dict:
        if tool_name == "list_candidate_resources":
            return {
                "metadata": metadata,
                "candidates": [{"resource": {"resource_id": "scanner:1"}}],
            }
        return {"metadata": metadata, "rows": [], "statistics": []}

    client = DomainClient()
    agent = ImagingAgent(llm_client=client, configuration=CONFIG)
    run = asyncio.run(
        agent.run(
            activity={
                "activity_id": "activity:ct",
                "activity_type": "diagnostic_imaging",
            },
            requirement={
                "requirement_id": "requirement:ct",
                "resource_kind": "imaging",
                "required_capabilities": [],
                "duration_minutes": 30,
            },
            mcp_query=mcp_query,
            scenario_id="tiny_golden",
            expected_snapshot_id="snapshot:1",
        )
    )

    assert run.output.options[0].resource_id == "scanner:1"
    assert run.trace.correction_used is True


def test_domain_agent_binds_valid_candidate_to_acquired_evidence() -> None:
    metadata = {
        "scenario_id": "tiny_golden",
        "snapshot_id": "snapshot:1",
    }

    def mcp_query(tool_name: str, arguments: dict) -> dict:
        if tool_name == "list_candidate_resources":
            return {
                "metadata": metadata,
                "candidates": [{"resource": {"resource_id": "scanner:1"}}],
            }
        return {"metadata": metadata, "rows": [], "statistics": []}

    class EvidenceTypoClient:
        def complete_json(self, *, system_prompt: str, user_payload: dict) -> dict:
            return {
                "contribution_id": user_payload["expected_contribution_id"],
                "activity_id": "activity:ct",
                "requirement_id": "requirement:ct",
                "agent_id": "imaging_agent",
                "resource_kind": "imaging",
                "options": [
                    {
                        "option_id": "option:scanner-1",
                        "requirement_id": "copied:incorrectly",
                        "resource_id": "scanner:1",
                        "rank": 9,
                        "candidate_start_slot": None,
                        "candidate_end_slot": None,
                        "rationale": "Ranked the MCP-returned candidate.",
                        "evidence_ids": ["mcp:evidence:typo"],
                    }
                ],
                "hard_failures": [],
                "professional_rationale": "Used only the discovered scanner.",
            }

    run = asyncio.run(
        ImagingAgent(llm_client=EvidenceTypoClient(), configuration=CONFIG).run(
            activity={
                "activity_id": "activity:ct",
                "activity_type": "diagnostic_imaging",
            },
            requirement={
                "requirement_id": "requirement:ct",
                "resource_kind": "imaging",
                "required_capabilities": [],
                "duration_minutes": 30,
            },
            mcp_query=mcp_query,
            scenario_id="tiny_golden",
            expected_snapshot_id="snapshot:1",
        )
    )

    option = run.output.options[0]
    assert option.requirement_id == "requirement:ct"
    assert option.rank == 1
    assert option.evidence_ids
    assert "mcp:evidence:typo" not in option.evidence_ids
    assert run.trace.attempts == 1


def test_duration_evaluation_reports_error_and_contamination() -> None:
    decisions = [
        OperationalDurationDecision(
            decision_id="duration:a",
            activity_id="activity:a",
            clinical_status="ESTIMATED",
            clinical_minutes_per_occurrence=30,
            unconstrained_minutes_per_occurrence=35,
            occurrence_count=1,
            basis=DurationDecisionBasis.CLINICAL_PLUS_RESOURCE_REFERENCE,
            rationale="Used a classified intrinsic service reference.",
            evidence_ids=("evidence:intrinsic",),
            agent_ids=("duration-agent",),
        ),
        OperationalDurationDecision(
            decision_id="duration:b",
            activity_id="activity:b",
            clinical_status="UNKNOWN",
            occurrence_count=1,
            unconstrained_minutes_per_occurrence=None,
            basis=DurationDecisionBasis.RESOURCE_REFERENCE,
            rationale="No intrinsic duration evidence was available.",
            evidence_ids=("evidence:queue",),
            agent_ids=("duration-agent",),
            configuration_blocked_reason="unresolved",
        ),
    ]

    metrics = evaluate_duration_decisions(
        decisions,
        gold_minutes_per_occurrence={
            "activity:a": 30,
            "activity:b": 20,
        },
        evidence_roles={
            "evidence:intrinsic": "intrinsic_service_reference",
            "evidence:queue": "queue_wait",
        },
    )

    assert metrics.mean_absolute_error_minutes == 5
    assert metrics.median_absolute_error_minutes == 5
    assert metrics.unresolved_rate == 0.5
    assert metrics.wait_capacity_contamination_rate == 0.5


@pytest.mark.parametrize("invalid_minutes", ["30", 30.0, True])
def test_operational_duration_decision_rejects_coerced_numbers(
    invalid_minutes: object,
) -> None:
    with pytest.raises(ValueError, match="strict integers"):
        OperationalDurationDecision(
            decision_id="duration:strict",
            activity_id="activity:strict",
            clinical_status="ESTIMATED",
            clinical_minutes_per_occurrence=30,
            unconstrained_minutes_per_occurrence=invalid_minutes,
            occurrence_count=1,
            basis=DurationDecisionBasis.CLINICAL,
            rationale="A strict-integer clinical duration.",
            agent_ids=("duration-agent",),
        )


def test_prompt_trace_preserves_provider_token_usage() -> None:
    response = _duration_output()
    client = SequenceClient(
        JSONCompletion(response, input_tokens=101, output_tokens=23)
    )
    agent = UnconstrainedDurationAgent(
        llm_client=client,
        configuration=CONFIG,
    )

    run = asyncio.run(
        agent.run(
            activity_context=_duration_context(),
            duration_evidence=_duration_evidence(),
            responsible_profile={"specialty": "surgery"},
        )
    )

    assert run.trace.input_tokens == 101
    assert run.trace.output_tokens == 23


def _explanation_entry() -> dict:
    return {
        "activity_id": "activity:ct",
        "duration_decision_id": "duration:ct",
        "disposition": "confirmed",
        "start_slot": 0,
        "end_slot": 2,
        "planned_start": "2026-01-05T08:00:00Z",
        "planned_end": "2026-01-05T08:30:00Z",
        "allocations": [
            {
                "requirement_id": "requirement:ct",
                "resource_id": "scanner:1",
                "quantity": 1,
                "start_slot": 0,
                "end_slot": 2,
            }
        ],
    }


def test_explanation_agent_binds_exact_solver_fact_commitment() -> None:
    class ExplanationClient:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def complete_json(self, *, system_prompt: str, user_payload: dict) -> dict:
            self.calls.append(user_payload)
            expected = user_payload["required_solver_fact_tokens"]["activity:ct"]
            token = (
                "SOLVER_FACTS_SHA256:" + "0" * 64 if len(self.calls) == 1 else expected
            )
            return {
                "activity_rationales": [
                    {
                        "activity_id": "activity:ct",
                        "duration_decision_id": "duration:ct",
                        "scheduling_rationale": (
                            token + " Execution duration and resource occupancy "
                            "remain separate."
                        ),
                        "evidence_ids": ["mcp:invented:evidence"],
                    }
                ],
                "summary": "The narrative is bound to immutable solver facts.",
            }

    client = ExplanationClient()
    run = asyncio.run(
        ResourcePlanExplanationAgent(
            llm_client=client,
            configuration=CONFIG,
        ).run(
            locked_schedule_entries=[_explanation_entry()],
            duration_decisions=[],
            domain_contributions=[],
            known_evidence_ids=[],
        )
    )

    assert run.trace.attempts == 1
    assert run.trace.correction_used is False
    assert run.output.activity_rationales[0].scheduling_rationale.startswith(
        "SOLVER_FACTS_SHA256:"
    )
    assert run.output.activity_rationales[0].evidence_ids == ()


def test_explanation_agent_neutralises_disposition_labels() -> None:
    class DispositionLabelClient:
        def complete_json(self, *, system_prompt: str, user_payload: dict) -> dict:
            token = user_payload["required_solver_fact_tokens"]["activity:ct"]
            return {
                "activity_rationales": [
                    {
                        "activity_id": "activity:ct",
                        "duration_decision_id": "duration:ct",
                        "scheduling_rationale": (
                            token + " The estimated duration was allocated to the "
                            "resource workflow separately from occupancy."
                        ),
                        "evidence_ids": [],
                    }
                ],
                "summary": "Confirmed facts remain bound to the solver token.",
            }

    run = asyncio.run(
        ResourcePlanExplanationAgent(
            llm_client=DispositionLabelClient(),
            configuration=CONFIG,
        ).run(
            locked_schedule_entries=[_explanation_entry()],
            duration_decisions=[],
            domain_contributions=[],
            known_evidence_ids=[],
        )
    )

    assert run.trace.attempts == 1
    assert "estimated" not in run.output.activity_rationales[0].scheduling_rationale
    assert "allocated to" not in run.output.activity_rationales[0].scheduling_rationale
    assert "handled through" in run.output.activity_rationales[0].scheduling_rationale
    assert run.output.activity_rationales[0].evidence_ids == ()
    assert "confirmed" not in run.output.summary.casefold()
    assert "solver-determined state" in run.output.summary


def test_explanation_agent_fails_closed_on_false_solver_claims() -> None:
    class FalseClaimClient:
        def complete_json(self, *, system_prompt: str, user_payload: dict) -> dict:
            token = user_payload["required_solver_fact_tokens"]["activity:ct"]
            return {
                "activity_rationales": [
                    {
                        "activity_id": "activity:ct",
                        "duration_decision_id": "duration:ct",
                        "scheduling_rationale": (
                            token + " Scheduled at 2026-01-06T10:00 on "
                            "scanner:fake with deferred disposition."
                        ),
                        "evidence_ids": [],
                    }
                ],
                "summary": "No mutable values are added here.",
            }

    with pytest.raises(AgentExecutionFailure) as raised:
        asyncio.run(
            ResourcePlanExplanationAgent(
                llm_client=FalseClaimClient(),
                configuration=CONFIG,
            ).run(
                locked_schedule_entries=[_explanation_entry()],
                duration_decisions=[],
                domain_contributions=[],
                known_evidence_ids=[],
            )
        )

    assert raised.value.trace.attempts == 2
    assert raised.value.trace.status.value == "failed"
