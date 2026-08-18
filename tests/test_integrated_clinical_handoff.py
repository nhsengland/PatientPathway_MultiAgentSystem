from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pathway_agent import generate_treatment_plan_for_case
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    FrozenIntegratedClinicalPlanHandoffV1,
    build_integrated_clinical_handoff,
)
from pathway_agent.clinical_plan.infrastructure.clinical_handoff_store import (
    load_integrated_clinical_handoff_json,
    save_integrated_clinical_handoff_json,
)
from pathway_agent.shared.validation import SchemaValidationError
from tests.structured_llm_stub import StructuredLLMStub


@pytest.fixture(scope="module")
def clinical_result():
    return generate_treatment_plan_for_case(
        "clinical_data1.json",
        llm_client=StructuredLLMStub(),
    )


def test_integrated_handoff_preserves_final_activities_and_clinical_flow(
    clinical_result,
) -> None:
    handoff = build_integrated_clinical_handoff(
        clinical_result.final_plan,
        frozen_at="2026-08-13T00:00:00+00:00",
    )

    assert len(handoff.routes) == len(clinical_result.final_plan.route_plans)
    for frozen_route, route_plan in zip(
        handoff.routes,
        clinical_result.final_plan.route_plans,
        strict=True,
    ):
        assert [item["activity_id"] for item in frozen_route.final_activities] == [
            activity.activity_id for activity in route_plan.final_activities
        ]
        for frozen_activity, activity in zip(
            frozen_route.final_activities,
            route_plan.final_activities,
            strict=True,
        ):
            assert frozen_activity["pathway_mapping"] == {
                "route_id": activity.pathway_mapping.route_id,
            }
            assert "care_need_ids" not in frozen_activity["dependencies"]
            assert frozen_activity["responsibilities"]
            assert frozen_activity["clinical_timing"]["duration"] == {
                "status": activity.timing.duration.status.value,
                "minutes_per_occurrence": (
                    activity.timing.duration.minutes_per_occurrence
                ),
                "occurrence_count": activity.timing.duration.occurrence_count,
            }
            assert frozen_activity["delivery_requirements"]
            assert frozen_activity["completion_and_safety"]
            assert frozen_activity["decision_status"] == activity.decision_status.value

        assert frozen_route.clinical_flow == {
            "edges": [
                {
                    "from_activity_id": edge.from_activity_id,
                    "to_activity_id": edge.to_activity_id,
                    "relation": edge.relation,
                    "condition": edge.condition,
                }
                for edge in route_plan.clinical_flow.edges
            ],
            "parallel_groups": [
                {
                    "group_id": group.group_id,
                    "activity_ids": list(group.activity_ids),
                }
                for group in route_plan.clinical_flow.parallel_groups
            ],
        }

    encoded = json.dumps(handoff.to_dict(), sort_keys=True)
    assert "temporal_edges" not in encoded
    assert "allow_parallel" not in encoded
    assert '"care_need_ids"' not in encoded
    assert '"step_id"' not in encoded
    assert '"reason"' not in encoded
    assert '"route_plan_summary"' not in encoded
    assert '"activity_lineage"' not in encoded
    assert '"integration_changes"' not in encoded


def test_integrated_handoff_json_round_trip(
    clinical_result,
    tmp_path: Path,
) -> None:
    handoff = build_integrated_clinical_handoff(
        clinical_result.final_plan,
        frozen_at="2026-08-13T00:00:00+00:00",
    )
    target = tmp_path / "clinical-handoff.json"

    written = save_integrated_clinical_handoff_json(handoff, target)
    loaded = load_integrated_clinical_handoff_json(written)

    assert written == target
    assert loaded.to_dict() == handoff.to_dict()


def test_integrated_handoff_rejects_modified_clinical_content(
    clinical_result,
) -> None:
    handoff = build_integrated_clinical_handoff(
        clinical_result.final_plan,
        frozen_at="2026-08-13T00:00:00+00:00",
    )
    payload = copy.deepcopy(handoff.to_dict())
    payload["routes"][0]["final_activities"][0]["activity_name"] += " changed"

    with pytest.raises(SchemaValidationError, match="content hash"):
        FrozenIntegratedClinicalPlanHandoffV1.from_dict(payload)
