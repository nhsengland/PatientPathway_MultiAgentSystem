from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from pathway_agent import generate_treatment_plan
from pathway_agent.clinical_plan.agents.clinical_agent.prompt import (
    SYSTEM_PROMPT as CLINICAL_PROMPT,
)
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    FrozenClinicalPlanHandoffV7,
    build_frozen_clinical_handoff,
)
from pathway_agent.clinical_plan.domain.treatment.activity_builder import (
    activity_from_agent_output,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityDuration,
    ActivityDurationStatus,
    MonitoringDetail,
)
from pathway_agent.resource_management.domain.compiler import (
    OperationalPathwayCompiler,
)
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError
from tests.structured_llm_stub import StructuredLLMStub

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def clinical_result():
    case = json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text())
    return generate_treatment_plan(case, llm_client=StructuredLLMStub())


@pytest.mark.parametrize(
    ("status", "minutes", "count"),
    [
        (ActivityDurationStatus.ESTIMATED, 30, 1),
        (ActivityDurationStatus.ESTIMATED, 20, 3),
        (ActivityDurationStatus.ESTIMATED, 5, None),
        (ActivityDurationStatus.NOT_APPLICABLE, None, None),
        (ActivityDurationStatus.UNKNOWN, None, None),
        (ActivityDurationStatus.UNKNOWN, None, 3),
    ],
)
def test_activity_duration_accepts_supported_states(
    status: ActivityDurationStatus,
    minutes: int | None,
    count: int | None,
) -> None:
    duration = ActivityDuration(
        status=status,
        minutes_per_occurrence=minutes,
        occurrence_count=count,
        estimation_rationale="Clinical estimate under ideal availability.",
    )

    payload = duration.to_dict()

    assert payload == {
        "status": status.value,
        "minutes_per_occurrence": minutes,
        "occurrence_count": count,
        "estimation_rationale": "Clinical estimate under ideal availability.",
    }


@pytest.mark.parametrize(
    "duration",
    [
        ActivityDuration(status="invalid"),
        ActivityDuration(
            status=ActivityDurationStatus.ESTIMATED,
            minutes_per_occurrence=None,
            occurrence_count=1,
        ),
        ActivityDuration(
            status=ActivityDurationStatus.NOT_APPLICABLE,
            minutes_per_occurrence=5,
        ),
        ActivityDuration(
            status=ActivityDurationStatus.NOT_APPLICABLE,
            occurrence_count=1,
        ),
        ActivityDuration(
            status=ActivityDurationStatus.UNKNOWN,
            minutes_per_occurrence=5,
        ),
        ActivityDuration(
            status=ActivityDurationStatus.ESTIMATED,
            minutes_per_occurrence=True,
        ),
        ActivityDuration(
            status=ActivityDurationStatus.ESTIMATED,
            minutes_per_occurrence=0,
        ),
        ActivityDuration(
            status=ActivityDurationStatus.ESTIMATED,
            minutes_per_occurrence=-1,
        ),
        ActivityDuration(
            status=ActivityDurationStatus.ESTIMATED,
            minutes_per_occurrence=5,
            occurrence_count=False,
        ),
        ActivityDuration(
            status=ActivityDurationStatus.ESTIMATED,
            minutes_per_occurrence=5,
            occurrence_count=0,
        ),
    ],
)
def test_activity_duration_rejects_invalid_states(
    duration: ActivityDuration,
) -> None:
    with pytest.raises(SchemaValidationError):
        duration.validate()


@pytest.mark.parametrize(
    "duration_payload",
    [
        {
            "status": "estimated",
            "minutes_per_occurrence": "30",
            "occurrence_count": 1,
        },
        {
            "status": "estimated",
            "minutes_per_occurrence": True,
            "occurrence_count": 1,
        },
        {
            "status": "estimated",
            "minutes_per_occurrence": 30,
            "occurrence_count": "1",
        },
        {
            "status": "estimated",
            "minutes_per_occurrence": 30,
        },
    ],
)
def test_activity_builder_rejects_invalid_duration_payloads(
    clinical_result,
    duration_payload: dict,
) -> None:
    source = clinical_result.specialist_contributions[0].recommended_activities[0]
    raw = deepcopy(source.to_dict())
    duration_payload["estimation_rationale"] = (
        "Clinical estimate under ideal availability."
    )
    raw["activity_duration"] = duration_payload

    with pytest.raises(LLMResponseError, match="activity_duration"):
        activity_from_agent_output(
            raw,
            activity_id=source.activity_id,
            expected_agent_id=source.responsible_agent_id,
            allowed_services={source.responsible_service},
            assigned_needs={
                source.care_need_id: clinical_result.pathway_frame.care_need_by_id()[
                    source.care_need_id
                ]
            },
            allowed_protocol_ids=set(),
        )


def test_duration_is_preserved_without_changing_typed_details(
    clinical_result,
) -> None:
    candidates = {
        activity.activity_id: activity
        for contribution in clinical_result.specialist_contributions
        for activity in contribution.recommended_activities
    }
    assert candidates
    assert all(
        activity.activity_duration.status == ActivityDurationStatus.ESTIMATED
        and activity.activity_duration.minutes_per_occurrence == 30
        and activity.activity_duration.occurrence_count == 1
        for activity in candidates.values()
    )
    assert all(
        activity.activity_duration.to_dict()
        == candidates[activity.activity_id].activity_duration.to_dict()
        for activity in clinical_result.final_plan.integrated_activities
    )

    monitoring = next(
        activity
        for activity in candidates.values()
        if isinstance(activity.activity_detail, MonitoringDetail)
    )
    monitoring_payload = monitoring.to_dict()
    assert monitoring_payload["activity_duration"] == {
        "status": "estimated",
        "minutes_per_occurrence": 30,
        "occurrence_count": 1,
        "estimation_rationale": (
            "Structured clinical stub estimate under ideal immediate "
            "resource availability."
        ),
    }
    assert set(monitoring_payload["activity_detail"]) == {
        "detail_type",
        "parameters",
        "frequency",
        "duration",
        "targets",
    }
    assert monitoring_payload["activity_detail"]["duration"]
    source_by_id = {activity.activity_id: activity for activity in candidates.values()}
    for frozen in clinical_result.frozen_resource_handoff.activities:
        source = source_by_id[frozen.source_activity_id]
        assert frozen.activity_duration.to_dict() == (
            source.activity_duration.to_dict()
        )
        assert "expected_duration_minutes" not in (frozen.clinical_window.to_dict())


def test_invalid_duration_uses_existing_clinical_correction_pass() -> None:
    case = json.loads((ROOT / "data/clinical_data/clinical_data1.json").read_text())
    client = StructuredLLMStub(invalid_activity_duration_once=True)

    result = generate_treatment_plan(case, llm_client=client)

    stages = [call["user_payload"]["stage"] for call in client.calls]
    assert "specialist_contribution_correction" in stages
    assert all(
        activity.activity_duration.status == ActivityDurationStatus.ESTIMATED
        for contribution in result.specialist_contributions
        for activity in contribution.recommended_activities
    )


def test_handoff_preserves_recurrence_without_flattening_total_duration(
    clinical_result,
) -> None:
    final_plan = deepcopy(clinical_result.final_plan)
    repeated, unknown = final_plan.integrated_activities[:2]
    repeated.activity_duration = ActivityDuration(
        status=ActivityDurationStatus.ESTIMATED,
        minutes_per_occurrence=20,
        occurrence_count=3,
        estimation_rationale="Twenty minutes per occurrence clinically.",
    )
    unknown.activity_duration = ActivityDuration(
        status=ActivityDurationStatus.UNKNOWN,
        minutes_per_occurrence=None,
        occurrence_count=2,
        estimation_rationale="Duration cannot yet be clinically estimated.",
    )

    handoff = build_frozen_clinical_handoff(
        pathway_frame=clinical_result.pathway_frame,
        service_result=clinical_result.service_identification,
        final_plan=final_plan,
        planning_anchor=clinical_result.frozen_resource_handoff.planning_anchor,
    )
    frozen_by_source = {
        activity.source_activity_id: activity for activity in handoff.activities
    }
    frozen_repeated = frozen_by_source[repeated.activity_id]
    frozen_unknown = frozen_by_source[unknown.activity_id]

    assert frozen_repeated.activity_duration.occurrence_count == 3
    assert "expected_duration_minutes" not in (
        frozen_repeated.clinical_window.to_dict()
    )
    assert (
        f"activity:{frozen_repeated.activity_id}:activity_duration_occurrences"
        in handoff.unresolved_fields
    )
    assert frozen_unknown.activity_duration.occurrence_count == 2
    assert "expected_duration_minutes" not in (frozen_unknown.clinical_window.to_dict())
    assert (
        f"activity:{frozen_unknown.activity_id}:activity_duration"
        in handoff.unresolved_fields
    )
    compiled = OperationalPathwayCompiler().compile(handoff)
    operational_by_id = {
        activity.activity_id: activity for activity in compiled.activities
    }
    assert operational_by_id[frozen_repeated.activity_id].duration_minutes == 20
    assert "occurrence_count=3" in (
        operational_by_id[frozen_repeated.activity_id].configuration_blocked_reason
        or ""
    )
    assert operational_by_id[frozen_unknown.activity_id].duration_minutes is None
    assert (
        operational_by_id[frozen_unknown.activity_id].configuration_blocked_reason
        == "unconstrained execution duration is unresolved"
    )


def test_clinical_prompt_uses_generic_intrinsic_duration_principles() -> None:
    prompt = " ".join(CLINICAL_PROMPT.split())
    assert "For every activity, return one common activity_duration object" in (prompt)
    assert "Use your professional specialty knowledge" in prompt
    assert "under ideal resource availability" in prompt
    assert "time belonging to other separately modelled activities" in (prompt)
    assert "Do not add these fields to activity_detail" in prompt


def test_v7_handoff_rejects_duration_duplicated_in_clinical_window(
    clinical_result,
) -> None:
    payload = deepcopy(clinical_result.frozen_resource_handoff.to_dict())
    payload["activities"][0]["clinical_window"]["expected_duration_minutes"] = 30

    with pytest.raises(
        SchemaValidationError,
        match="invalid clinical_window",
    ):
        FrozenClinicalPlanHandoffV7.from_dict(payload)
