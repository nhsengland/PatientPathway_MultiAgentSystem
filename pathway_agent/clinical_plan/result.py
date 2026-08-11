"""Result returned by the clinical planning graph."""

from __future__ import annotations

from dataclasses import dataclass, field

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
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
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION


@dataclass(slots=True)
class IntegratedTreatmentPlanResult:
    patient_state: PatientState
    pathway_frame: ClinicalPathwayFrame
    service_identification: ServiceIdentificationResult
    team: ClinicalAgentTeam
    specialist_contributions: list[SpecialistContribution]
    pathway_coverage_audit_history: list[PathwayCoverageAuditResult]
    audit_correction_history: list[AuditCorrectionHistory]
    final_plan: ClinicalTreatmentPlan
    final_validation: FinalValidationResult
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
            "pathway_coverage_audit_history": [
                audit.to_dict() for audit in self.pathway_coverage_audit_history
            ],
            "audit_correction_history": [
                correction.to_dict() for correction in self.audit_correction_history
            ],
            "clinical_treatment_plan": self.final_plan.to_dict(),
            "final_validation": self.final_validation.to_dict(),
            "semantic_validation": self.semantic_validation.to_dict(),
            "frozen_resource_handoff": self.frozen_resource_handoff.to_dict(),
            "warnings": list(self.warnings),
            "schema_version": self.schema_version,
        }
