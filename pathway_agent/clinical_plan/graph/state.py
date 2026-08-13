"""Typed input, internal channels, and public output for the clinical graph."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from typing_extensions import TypedDict

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
    TeamMember,
)
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    FrozenClinicalPlanHandoffV7,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    ClinicalSemanticValidationResult,
)
from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
)
from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    IntegratedRoutePlan,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    MDTPeerReviewOpinion,
    MDTPeerReviewPanel,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_schemas import (
    ClinicalAgentRouteRevision,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import ClinicalTreatmentPlan
from pathway_agent.clinical_plan.result import IntegratedTreatmentPlanResult
from pathway_agent.shared.serialization import JsonDict


def merge_contributions(
    left: dict[str, SpecialistContribution],
    right: dict[str, SpecialistContribution],
) -> dict[str, SpecialistContribution]:
    return {**left, **right}


def merge_peer_review_opinions(
    left: dict[str, MDTPeerReviewOpinion],
    right: dict[str, MDTPeerReviewOpinion],
) -> dict[str, MDTPeerReviewOpinion]:
    return {**left, **right}


def merge_route_revisions(
    left: dict[str, ClinicalAgentRouteRevision],
    right: dict[str, ClinicalAgentRouteRevision],
) -> dict[str, ClinicalAgentRouteRevision]:
    return {**left, **right}


def merge_route_integrations(
    left: dict[str, IntegratedRoutePlan],
    right: dict[str, IntegratedRoutePlan],
) -> dict[str, IntegratedRoutePlan]:
    overlap = set(left).intersection(right)
    if overlap:
        raise ValueError(f"Duplicate route integration results: {sorted(overlap)}")
    return {**left, **right}


class ClinicalGraphInput(TypedDict, total=False):
    """Values accepted when starting a new clinical planning run."""

    patient_input: JsonDict
    planning_anchor: datetime | str | None


class ClinicalGraphError(TypedDict):
    stage: str
    code: str
    message: str


class ClinicalGraphState(ClinicalGraphInput, total=False):
    """Serializable graph-owned state; runtime dependencies live outside it."""

    patient_state: PatientState
    pathway_frame: ClinicalPathwayFrame
    service_result: ServiceIdentificationResult
    team: ClinicalAgentTeam
    contributions: Annotated[dict[str, SpecialistContribution], merge_contributions]
    specialist_member: TeamMember
    mdt_review_snapshot: JsonDict
    mdt_review_route_id: str
    mdt_reviewer_agent_id: str
    mdt_peer_review_opinions: Annotated[
        dict[str, MDTPeerReviewOpinion], merge_peer_review_opinions
    ]
    mdt_peer_review_panels: dict[str, MDTPeerReviewPanel]
    mdt_revision_route_id: str
    mdt_reviser_agent_id: str
    mdt_route_revisions: Annotated[
        dict[str, ClinicalAgentRouteRevision], merge_route_revisions
    ]
    revised_contributions: dict[str, SpecialistContribution]
    route_integration_inputs: dict[str, MDTRouteIntegrationInput]
    route_integration_input: MDTRouteIntegrationInput
    route_integration_route_id: str
    route_integrations: Annotated[
        dict[str, IntegratedRoutePlan], merge_route_integrations
    ]
    final_plan: ClinicalTreatmentPlan
    semantic_validation: ClinicalSemanticValidationResult
    frozen_handoff: FrozenClinicalPlanHandoffV7
    warnings: list[str]
    result: IntegratedTreatmentPlanResult
    error: ClinicalGraphError | None


class ClinicalGraphOutput(TypedDict, total=False):
    result: IntegratedTreatmentPlanResult
    error: ClinicalGraphError | None
