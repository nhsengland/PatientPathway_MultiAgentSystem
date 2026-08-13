"""LangGraph nodes for one immutable MDT peer-review and revision round."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import SpecialistContribution
from pathway_agent.clinical_plan.agents.clinical_agent.agent import ClinicalAgent
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    require_semantic_validation,
    validate_specialist_contributions_semantics,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review import (
    build_mdt_peer_review_panel,
    build_mdt_review_snapshot,
    build_mdt_route_agent_revision_input,
    build_mdt_route_review_input,
    build_mdt_route_review_inputs,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_schemas import (
    ClinicalAgentRouteRevision,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.schemas import (
    MDTReviewSnapshot,
    MDTRouteReviewInput,
)
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState
from pathway_agent.shared.validation import SchemaValidationError


def review_task_key(route_id: str, agent_id: str) -> str:
    """Return one stable reducer key for a route-agent graph task."""

    return f"{route_id}::{agent_id}"


def build_review_snapshot(state: ClinicalGraphState) -> dict:
    """Freeze the validated post-generation baseline before any peer review."""

    snapshot = _domain_review_snapshot(state)
    return {"mdt_review_snapshot": snapshot.to_dict()}


def review_route_inputs(state: ClinicalGraphState) -> tuple[MDTRouteReviewInput, ...]:
    """Rebuild the immutable non-owning route views from graph-owned inputs.

    ``MDTReviewSnapshot`` contains read-only mapping proxies and is deliberately not
    stored directly in checkpointed state.  Its canonical JSON payload is stored for
    provenance, while the domain view is deterministically rebuilt inside each node.
    """

    return build_mdt_route_review_inputs(_domain_review_snapshot(state))


def run_peer_review(state: ClinicalGraphState, llm_client, registry) -> dict:
    route_input = build_mdt_route_review_input(
        _domain_review_snapshot(state),
        state["mdt_review_route_id"],
    )
    reviewer_agent_id = state["mdt_reviewer_agent_id"]
    opinion = ClinicalAgent(
        definition=registry.require_agent_for_code(reviewer_agent_id),
        llm_client=llm_client,
    ).peer_review(route_input)
    return {
        "mdt_peer_review_opinions": {
            review_task_key(route_input.route_id, reviewer_agent_id): opinion
        }
    }


def collect_peer_review_panels(state: ClinicalGraphState) -> dict:
    opinions_by_key = state["mdt_peer_review_opinions"]
    expected_keys: set[str] = set()
    panels = {}
    for route_input in review_route_inputs(state):
        route_keys = [
            review_task_key(route_input.route_id, reviewer_agent_id)
            for reviewer_agent_id in route_input.reviewer_agent_ids
        ]
        expected_keys.update(route_keys)
        panels[route_input.route_id] = build_mdt_peer_review_panel(
            route_input,
            [opinions_by_key[key] for key in route_keys if key in opinions_by_key],
        )
    _require_exact_task_keys(
        observed=set(opinions_by_key),
        expected=expected_keys,
        stage="MDT peer review",
    )
    return {"mdt_peer_review_panels": panels}


def run_revision(state: ClinicalGraphState, llm_client, registry) -> dict:
    route_id = state["mdt_revision_route_id"]
    reviser_agent_id = state["mdt_reviser_agent_id"]
    route_input = build_mdt_route_review_input(
        _domain_review_snapshot(state),
        route_id,
    )
    revision_input = build_mdt_route_agent_revision_input(
        route_input,
        state["mdt_peer_review_panels"][route_id],
        reviser_agent_id,
    )
    revision = ClinicalAgent(
        definition=registry.require_agent_for_code(reviser_agent_id),
        llm_client=llm_client,
    ).revise_after_peer_review(revision_input)
    return {
        "mdt_route_revisions": {
            review_task_key(route_id, reviser_agent_id): revision
        }
    }


def assemble_revised_contributions(state: ClinicalGraphState) -> dict:
    """Combine complete route-local replacements into final agent contributions."""

    revisions_by_key = state["mdt_route_revisions"]
    expected_keys: set[str] = set()
    ordered_revisions: list[ClinicalAgentRouteRevision] = []
    for route_input in review_route_inputs(state):
        for reviser_agent_id in route_input.reviewer_agent_ids:
            key = review_task_key(route_input.route_id, reviser_agent_id)
            expected_keys.add(key)
            if key in revisions_by_key:
                ordered_revisions.append(revisions_by_key[key])
    _require_exact_task_keys(
        observed=set(revisions_by_key),
        expected=expected_keys,
        stage="MDT peer-review revision",
    )

    activities_by_agent: dict[str, list] = {
        member.agent_id: [] for member in state["team"].members
    }
    snapshot_id = state["mdt_review_snapshot"]["snapshot_id"]
    snapshot_hash = state["mdt_review_snapshot"]["content_hash"]
    for revision in ordered_revisions:
        revision.validate()
        if (
            revision.source_snapshot_id != snapshot_id
            or revision.source_snapshot_content_hash != snapshot_hash
        ):
            raise SchemaValidationError(
                "MDT route revision does not belong to the graph review snapshot"
            )
        if revision.agent_id not in activities_by_agent:
            raise SchemaValidationError(
                f"MDT route revision has unknown ClinicalAgent {revision.agent_id}"
            )
        activities_by_agent[revision.agent_id].extend(revision.activities)

    revised = {}
    for member in state["team"].members:
        activities = activities_by_agent[member.agent_id]
        if not activities:
            # A route-local service removal legitimately yields no contribution for
            # an agent that was selected on no other retained route.  Its explicit
            # tombstones remain available in ``mdt_route_revisions``.
            continue
        contribution = SpecialistContribution(
            agent_id=member.agent_id,
            activities=activities,
        )
        contribution.validate()
        revised[member.agent_id] = contribution
    if not revised:
        raise SchemaValidationError(
            "MDT peer-review revision removed every candidate clinical activity"
        )
    return {"revised_contributions": revised}


def validate_revised_contributions(state: ClinicalGraphState) -> dict:
    require_semantic_validation(
        validate_specialist_contributions_semantics(
            state["pathway_frame"],
            ordered_revised_contributions(state),
            allowed_agent_ids={member.agent_id for member in state["team"].members},
            allowed_service_codes={
                service.code for service in state["service_result"].selected_services
            },
        )
    )
    return {}


def ordered_revised_contributions(
    state: ClinicalGraphState,
) -> list[SpecialistContribution]:
    by_id = state["revised_contributions"]
    return [
        by_id[member.agent_id]
        for member in state["team"].members
        if member.agent_id in by_id
    ]


def _domain_review_snapshot(state: ClinicalGraphState) -> MDTReviewSnapshot:
    snapshot = build_mdt_review_snapshot(
        state["patient_state"],
        state["pathway_frame"],
        state["service_result"],
        state["team"],
        state["contributions"],
    )
    stored = state.get("mdt_review_snapshot")
    if stored and stored != snapshot.to_dict():
        raise SchemaValidationError(
            "Graph MDT review snapshot differs from the validated frozen baseline"
        )
    return snapshot


def _require_exact_task_keys(
    *,
    observed: set[str],
    expected: set[str],
    stage: str,
) -> None:
    if observed == expected:
        return
    missing = sorted(expected - observed)
    unknown = sorted(observed - expected)
    details = []
    if missing:
        details.append(f"missing {missing}")
    if unknown:
        details.append(f"unknown {unknown}")
    raise SchemaValidationError(
        f"{stage} requires exactly one result per route-agent task: "
        + "; ".join(details)
    )


__all__ = [
    "assemble_revised_contributions",
    "build_review_snapshot",
    "collect_peer_review_panels",
    "ordered_revised_contributions",
    "review_route_inputs",
    "review_task_key",
    "run_peer_review",
    "run_revision",
    "validate_revised_contributions",
]
