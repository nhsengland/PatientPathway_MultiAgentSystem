"""Structured models shared by clinical-plan agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pathway_agent.clinical_plan.domain.treatment.schemas import ClinicalActivity
from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import (
    DRAFT_REQUIRES_CLINICIAN_VALIDATION,
    SCHEMA_VERSION,
    SchemaValidationError,
)


@dataclass(frozen=True, slots=True)
class ClinicalAgentDefinition:
    """One active clinical agent loaded from the canonical registry."""

    agent_id: str
    display_name: str
    clinical_role: str
    specialty: str
    capabilities: list[str]
    decision_scope: str
    clinical_limitations: list[str]
    active: bool

    @classmethod
    def from_dict(cls, data: JsonDict) -> ClinicalAgentDefinition:
        return cls(
            agent_id=str(data["agent_id"]),
            display_name=str(data["display_name"]),
            clinical_role=str(data["clinical_role"]),
            specialty=str(data["specialty"]),
            capabilities=[str(item) for item in data["capabilities"]],
            decision_scope=str(data["decision_scope"]),
            clinical_limitations=[str(item) for item in data["clinical_limitations"]],
            active=bool(data["active"]),
        )

    def to_dict(self) -> JsonDict:
        return to_jsonable(self)


class TeamRole(str, Enum):
    LEAD = "lead"
    CORE = "core"
    SUPPORTING = "supporting"
    SAFETY = "safety"


@dataclass(slots=True)
class TeamMember:
    """One ranked member derived from service agent assignments."""

    rank: int
    agent_id: str
    display_name: str
    specialty: str
    team_role: TeamRole
    clinical_priority: str
    participation_reason: str
    service_candidate_ids: list[str]
    owned_need_ids: list[str] = field(default_factory=list)
    accountable_need_ids: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if self.rank < 1:
            raise SchemaValidationError("TeamMember.rank must be positive")
        if not self.agent_id or not self.participation_reason:
            raise SchemaValidationError(
                "TeamMember requires agent_id and participation_reason"
            )
        if not self.service_candidate_ids:
            raise SchemaValidationError(
                f"{self.agent_id} must reference at least one selected service"
            )
        if not self.owned_need_ids:
            raise SchemaValidationError(
                f"{self.agent_id} must own at least one care need"
            )
        if set(self.accountable_need_ids) - set(self.owned_need_ids):
            raise SchemaValidationError(
                f"{self.agent_id} has accountable needs outside its assignment"
            )
        if self.clinical_priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"{self.agent_id} has invalid clinical_priority"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ClinicalAgentTeam:
    """Ranked MDT team derived deterministically from selected services."""

    case_id: str
    members: list[TeamMember]
    team_summary: str
    assumptions: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not self.case_id:
            raise SchemaValidationError("ClinicalAgentTeam.case_id is required")
        if not self.members:
            raise SchemaValidationError(
                "ClinicalAgentTeam must contain at least one member"
            )
        agent_ids = [member.agent_id for member in self.members]
        if len(agent_ids) != len(set(agent_ids)):
            raise SchemaValidationError(
                "ClinicalAgentTeam contains duplicate agent_ids"
            )
        ranks = [member.rank for member in self.members]
        if ranks != list(range(1, len(self.members) + 1)):
            raise SchemaValidationError(
                "ClinicalAgentTeam ranks must be consecutive and start at 1"
            )
        if sum(member.team_role == TeamRole.LEAD for member in self.members) != 1:
            raise SchemaValidationError(
                "ClinicalAgentTeam must contain exactly one lead"
            )
        for member in self.members:
            member.validate()

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


class CareNeedCoverageStatus(str, Enum):
    INCLUDED = "included"
    ALREADY_COMPLETED = "already_completed"
    CONDITIONAL = "conditional"
    OWNED_BY_OTHER_SERVICE = "owned_by_other_service"
    INFORMATION_MISSING = "information_missing"
    NOT_APPLICABLE = "not_applicable"


@dataclass(slots=True)
class CareNeedCoverage:
    care_need_id: str
    coverage_status: CareNeedCoverageStatus
    activity_ids: list[str]
    reason: str
    other_owner_agent_id: str = ""
    other_owner_service: str = ""

    def validate(self) -> None:
        if not self.care_need_id or not self.reason:
            raise SchemaValidationError("CareNeedCoverage requires need ID and reason")
        if (
            self.coverage_status
            in {
                CareNeedCoverageStatus.INCLUDED,
                CareNeedCoverageStatus.CONDITIONAL,
            }
            and not self.activity_ids
        ):
            raise SchemaValidationError(
                f"CareNeedCoverage {self.care_need_id} requires activity IDs"
            )
        if (
            self.coverage_status == CareNeedCoverageStatus.OWNED_BY_OTHER_SERVICE
            and not self.other_owner_service
        ):
            raise SchemaValidationError(
                f"CareNeedCoverage {self.care_need_id} requires other owner"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class SpecialtyDomainCoverage:
    domain_id: str
    coverage_status: str
    activity_ids: list[str]
    reason: str

    def validate(self) -> None:
        if not self.domain_id or not self.reason:
            raise SchemaValidationError(
                "SpecialtyDomainCoverage requires domain and reason"
            )
        if self.coverage_status not in {
            "included",
            "already_completed",
            "conditional",
            "information_missing",
            "not_applicable",
            "owned_by_other_service",
        }:
            raise SchemaValidationError(
                f"SpecialtyDomainCoverage {self.domain_id} has invalid status"
            )
        if (
            self.coverage_status in {"included", "conditional"}
            and not self.activity_ids
        ):
            raise SchemaValidationError(
                f"SpecialtyDomainCoverage {self.domain_id} requires activities"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class SpecialistContribution:
    """Structured output from one selected ClinicalAgent."""

    agent_id: str
    team_role: str
    service_names: list[str]
    specialist_summary: str
    clinical_reasoning: str
    recommended_activities: list[ClinicalActivity]
    coverage_assessment: list[CareNeedCoverage]
    domain_coverage_assessment: list[SpecialtyDomainCoverage]
    risks_or_safety_points: list[str] = field(default_factory=list)
    coordination_needs: list[str] = field(default_factory=list)
    validation_status: str = DRAFT_REQUIRES_CLINICIAN_VALIDATION

    def validate(self) -> None:
        if not self.agent_id or not self.team_role or not self.service_names:
            raise SchemaValidationError(
                "SpecialistContribution requires agent, role, and services"
            )
        if not self.specialist_summary or not self.clinical_reasoning:
            raise SchemaValidationError(
                f"{self.agent_id} contribution requires summary and reasoning"
            )
        if not self.recommended_activities:
            raise SchemaValidationError(
                f"{self.agent_id} contribution requires at least one activity"
            )
        if not self.coverage_assessment:
            raise SchemaValidationError(
                f"{self.agent_id} contribution requires care need coverage"
            )
        if not self.domain_coverage_assessment:
            raise SchemaValidationError(
                f"{self.agent_id} contribution requires specialty domain coverage"
            )
        if self.validation_status != DRAFT_REQUIRES_CLINICIAN_VALIDATION:
            raise SchemaValidationError(
                "SpecialistContribution must remain a clinician-review draft"
            )
        for activity in self.recommended_activities:
            activity.validate()
        activity_ids = {item.activity_id for item in self.recommended_activities}
        need_ids = [item.care_need_id for item in self.coverage_assessment]
        if len(need_ids) != len(set(need_ids)):
            raise SchemaValidationError(
                f"{self.agent_id} has duplicate care need coverage records"
            )
        for coverage in self.coverage_assessment:
            coverage.validate()
            unknown = set(coverage.activity_ids) - activity_ids
            if unknown:
                raise SchemaValidationError(
                    f"{self.agent_id} coverage references unknown activities: {sorted(unknown)}"
                )
        for coverage in self.domain_coverage_assessment:
            coverage.validate()
            unknown = set(coverage.activity_ids) - activity_ids
            if unknown:
                raise SchemaValidationError(
                    f"{self.agent_id} domain coverage references unknown activities: {sorted(unknown)}"
                )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ConflictSummary:
    """A genuine conflict identified by MDTPlanIntegratorAgent."""

    agents_involved: list[str]
    clinical_issue: str
    recommended_resolution: str
    hard_safety_block: bool
    affected_activity_ids: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.clinical_issue or not self.recommended_resolution:
            raise SchemaValidationError(
                "ConflictSummary requires an issue and recommended resolution"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ActivityDuplicateDecision:
    """Auditable duplicate decision made by MDTPlanIntegratorAgent."""

    duplicate_activity_id: str
    canonical_activity_id: str
    reason: str

    def to_dict(self) -> JsonDict:
        return to_jsonable(self)
