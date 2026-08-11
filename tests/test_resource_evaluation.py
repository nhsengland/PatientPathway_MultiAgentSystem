from __future__ import annotations

from pathway_agent.resource_management.domain.compiler import (
    OperationalPathwayCompiler,
)
from pathway_agent.resource_management.domain.evaluators import (
    HospitalBedFlowCoordinator,
)
from pathway_agent.resource_management.domain.models import ResourceKind
from pathway_agent.resource_management.evaluation import (
    AblationMode,
    run_ablation,
    summarise_repeated_run_variance,
    verify_fixed_agent_artifact_solver_replay,
)
from tests.test_resource_management_core import (
    _activity,
    _baseline_graph,
    _handoff,
    _resource,
    _rule,
    _snapshot,
)


def test_fixed_agent_artifacts_replay_solver_byte_stably() -> None:
    handoff = _handoff(_activity("activity:ct", "diagnostic_imaging"))
    snapshot = _snapshot(_resource("scanner:1", ResourceKind.IMAGING))
    mapping_rules = (_rule("diagnostic_imaging", ResourceKind.IMAGING),)
    pathway = OperationalPathwayCompiler(mapping_rules).compile(handoff)
    result = _baseline_graph().run(
        handoff,
        snapshot=snapshot,
        mapping_rules=mapping_rules,
        idempotency_key="fixed-artifact-replay",
    )
    expected_proposals = (
        HospitalBedFlowCoordinator().coordinate(pathway, snapshot).proposals
    )
    assert result.solver_candidate_proposals == expected_proposals

    replay = verify_fixed_agent_artifact_solver_replay(
        pathway,
        snapshot=snapshot,
        proposals=result.solver_candidate_proposals,
        replay_count=3,
    )

    assert replay.byte_stable is True
    assert len(set(replay.canonical_payload_hashes)) == 1


def test_repeated_run_variance_is_reported_for_one_ablation_mode() -> None:
    handoff = _handoff(_activity("activity:ct", "diagnostic_imaging"))
    snapshot = _snapshot(_resource("scanner:1", ResourceKind.IMAGING))
    mapping_rules = (_rule("diagnostic_imaging", ResourceKind.IMAGING),)
    runs = tuple(
        run_ablation(
            handoff,
            snapshot=snapshot,
            mapping_rules=mapping_rules,
            mode=AblationMode.DETERMINISTIC_SOLVER_BASELINE,
            idempotency_key=f"variance:{seed}",
            random_seed=seed,
            verify_determinism=False,
        )
        for seed in (41, 42, 43)
    )

    summary = summarise_repeated_run_variance(runs)

    assert summary.run_count == 3
    assert summary.ablation_mode == (AblationMode.DETERMINISTIC_SOLVER_BASELINE)
    assert summary.runtime_variance_ms2 >= 0
    assert summary.activity_feasibility_rate_variance >= 0
    assert summary.input_tokens_mean is None
    assert summary.output_tokens_variance is None
