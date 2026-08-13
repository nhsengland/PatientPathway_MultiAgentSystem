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
        assert list(frozen_route.final_activities) == [
            activity.to_runtime_dict() for activity in route_plan.final_activities
        ]
        assert frozen_route.clinical_flow == route_plan.clinical_flow.to_dict()

    encoded = json.dumps(handoff.to_dict(), sort_keys=True)
    assert "temporal_edges" not in encoded
    assert "allow_parallel" not in encoded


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
