"""Result returned by the clinical planning graph."""

from __future__ import annotations

from dataclasses import dataclass, field

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    FrozenClinicalPlanHandoffV7,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    ClinicalSemanticValidationResult,
)
from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    IntegratedRoutePlan,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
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
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION


@dataclass(slots=True)
class IntegratedTreatmentPlanResult:
    patient_state: PatientState
    pathway_frame: ClinicalPathwayFrame
    service_identification: ServiceIdentificationResult
    team: ClinicalAgentTeam
    specialist_contributions: list[SpecialistContribution]
    mdt_review_snapshot: JsonDict
    mdt_peer_review_panels: list[MDTPeerReviewPanel]
    clinical_agent_route_revisions: list[ClinicalAgentRouteRevision]
    route_integrations: list[IntegratedRoutePlan]
    final_plan: ClinicalTreatmentPlan
    semantic_validation: ClinicalSemanticValidationResult
    frozen_resource_handoff: FrozenClinicalPlanHandoffV7
    warnings: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> JsonDict:
        return {
            "patient_state": self.patient_state.to_dict(),
            "pathway_frame": self.pathway_frame.to_dict(),
            "service_identification": self.service_identification.to_dict(),
            "mdt_team": self.team.to_dict(),
            "specialist_contributions": [
                contribution.to_dict() for contribution in self.specialist_contributions
            ],
            "mdt_review_snapshot": dict(self.mdt_review_snapshot),
            "mdt_peer_review_panels": [
                panel.to_dict() for panel in self.mdt_peer_review_panels
            ],
            "clinical_agent_route_revisions": [
                revision.to_dict()
                for revision in self.clinical_agent_route_revisions
            ],
            "route_integrations": [
                route_plan.to_dict() for route_plan in self.route_integrations
            ],
            "clinical_treatment_plan": self.final_plan.to_dict(),
            "semantic_validation": self.semantic_validation.to_dict(),
            "frozen_resource_handoff": self.frozen_resource_handoff.to_dict(),
            "warnings": list(self.warnings),
            "schema_version": self.schema_version,
        }
