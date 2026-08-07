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
from pathway_agent.clinical_plan.domain.audit import (
    AuditCorrectionHistory,
    FinalValidationResult,
    PathwayCoverageAuditResult,
)
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    FrozenClinicalPlanHandoffV7,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    ClinicalSemanticValidationResult,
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


class ClinicalGraphInput(TypedDict, total=False):
    """Values accepted when starting a new clinical planning run."""

    patient_input: JsonDict
    protocol_context: list[JsonDict]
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
    audits: list[PathwayCoverageAuditResult]
    correction_history: list[AuditCorrectionHistory]
    audit_round: int
    correction_stage: str
    correction_agent_ids: list[str]
    specialist_member: TeamMember
    specialist_agent_id: str
    specialist_findings: list[JsonDict]
    final_plan: ClinicalTreatmentPlan
    final_validation: FinalValidationResult
    semantic_validation: ClinicalSemanticValidationResult
    frozen_handoff: FrozenClinicalPlanHandoffV7
    warnings: list[str]
    result: IntegratedTreatmentPlanResult
    error: ClinicalGraphError | None


class ClinicalGraphOutput(TypedDict, total=False):
    result: IntegratedTreatmentPlanResult
    error: ClinicalGraphError | None
