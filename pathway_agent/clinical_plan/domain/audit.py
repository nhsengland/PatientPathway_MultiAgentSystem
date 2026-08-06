"""Clinical coverage-audit and final-validation schemas."""

from __future__ import annotations

from dataclasses import dataclass, field

from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError


@dataclass(slots=True)
class CoverageAuditFinding:
    finding_id: str
    category: str
    severity: str
    target_stage: str
    target_agent_ids: list[str]
    affected_service_ids: list[str]
    care_need_ids: list[str]
    patient_evidence: str
    review_rule: str
    required_correction: str

    def validate(self) -> None:
        if not all(
            [
                self.finding_id,
                self.category,
                self.severity,
                self.target_stage,
                self.patient_evidence,
                self.review_rule,
                self.required_correction,
            ]
        ):
            raise SchemaValidationError(
                "CoverageAuditFinding requires all audit fields"
            )
        if self.severity not in {"blocking", "warning", "review"}:
            raise SchemaValidationError(
                f"CoverageAuditFinding {self.finding_id} has invalid severity"
            )
        if self.target_stage not in {
            "clinical_pathway_architect",
            "service_identification",
            "clinical_agent",
            "clinician_review",
        }:
            raise SchemaValidationError(
                f"CoverageAuditFinding {self.finding_id} has invalid target stage"
            )
        if self.target_stage == "clinical_agent" and not self.target_agent_ids:
            raise SchemaValidationError(
                f"CoverageAuditFinding {self.finding_id} requires target agents"
            )

    def signature(self) -> str:
        return "|".join(
            [
                self.category,
                self.target_stage,
                ",".join(sorted(self.target_agent_ids)),
                ",".join(sorted(self.affected_service_ids)),
                ",".join(sorted(self.care_need_ids)),
                self.review_rule.strip().lower(),
            ]
        )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ServiceSelectionAssessment:
    domain_id: str
    assessment_status: str
    service_ids: list[str]
    agent_ids: list[str]
    reason: str

    def validate(self) -> None:
        if not self.domain_id or not self.reason:
            raise SchemaValidationError(
                "ServiceSelectionAssessment requires domain and reason"
            )
        if self.assessment_status not in {
            "complete",
            "incomplete",
            "over_selected",
            "conditional",
            "not_applicable",
        }:
            raise SchemaValidationError("ServiceSelectionAssessment has invalid status")

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class AgentContributionAssessment:
    agent_id: str
    service_ids: list[str]
    assessment_status: str
    covered_domain_ids: list[str]
    missing_domain_ids: list[str]
    reason: str

    def validate(self) -> None:
        if not self.agent_id or not self.reason:
            raise SchemaValidationError(
                "AgentContributionAssessment requires agent and reason"
            )
        if self.assessment_status not in {"complete", "incomplete", "unsafe", "review"}:
            raise SchemaValidationError(
                "AgentContributionAssessment has invalid status"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class PathwayCoverageAuditResult:
    round: int
    audit_status: str
    review_summary: str
    activated_review_packs: list[str]
    service_selection_assessment: list[ServiceSelectionAssessment]
    agent_contribution_assessments: list[AgentContributionAssessment]
    findings: list[CoverageAuditFinding]
    clinician_review_items: list[str]
    resolved_finding_ids: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if self.round not in {1, 2, 3} or not self.review_summary:
            raise SchemaValidationError(
                "PathwayCoverageAuditResult requires round and summary"
            )
        if self.audit_status not in {
            "passed",
            "correction_required",
            "blocked_for_clinician_review",
        }:
            raise SchemaValidationError("PathwayCoverageAuditResult has invalid status")
        blocking = any(item.severity == "blocking" for item in self.findings)
        if self.audit_status == "passed" and blocking:
            raise SchemaValidationError("Audit cannot pass with blocking findings")
        if self.audit_status == "correction_required" and not blocking:
            raise SchemaValidationError("Audit correction requires a blocking finding")
        for item in self.findings:
            item.validate()
        for item in self.service_selection_assessment:
            item.validate()
        for item in self.agent_contribution_assessments:
            item.validate()

    @property
    def blocking_findings(self) -> list[CoverageAuditFinding]:
        return [item for item in self.findings if item.severity == "blocking"]

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class AuditCorrectionHistory:
    round: int
    target_stage: str
    target_agent_ids: list[str]
    finding_ids: list[str]
    resolved_finding_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> JsonDict:
        return to_jsonable(self)


@dataclass(slots=True)
class FinalValidationResult:
    valid: bool
    checks: dict[str, bool]
    errors: list[str]
    warnings: list[str]
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if self.valid != (not self.errors and all(self.checks.values())):
            raise SchemaValidationError(
                "FinalValidationResult valid flag is inconsistent"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)
