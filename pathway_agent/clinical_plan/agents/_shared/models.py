"""Structured models shared by clinical-plan agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pathway_agent.clinical_plan.domain.treatment.schemas import ClinicalActivity
from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import SchemaValidationError


@dataclass(frozen=True, slots=True)
class ClinicalAgentProfile:
    """Static registry knowledge supplied to one selected ClinicalAgent."""

    agent_name: str
    expertise_scope: str
    allowed_activity_types: list[str]
    constraints: list[str]

    def validate(self) -> None:
        if not self.agent_name or not self.expertise_scope:
            raise SchemaValidationError(
                "ClinicalAgentProfile requires an agent name and expertise scope"
            )
        if not self.allowed_activity_types:
            raise SchemaValidationError(
                f"ClinicalAgentProfile {self.agent_name} requires activity types"
            )
        if len(self.allowed_activity_types) != len(set(self.allowed_activity_types)):
            raise SchemaValidationError(
                f"ClinicalAgentProfile {self.agent_name} has duplicate activity types"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


class TeamRole(str, Enum):
    LEAD = "lead"
    CORE = "core"
    SUPPORTING = "supporting"


@dataclass(slots=True)
class TeamMember:
    """One selected Registry agent with its frozen static profile."""

    rank: int
    agent_id: str
    agent_profile: ClinicalAgentProfile
    team_role: TeamRole
    clinical_priority: str
    service_codes: list[str]

    def validate(self) -> None:
        if self.rank < 1:
            raise SchemaValidationError("TeamMember.rank must be positive")
        if not self.agent_id:
            raise SchemaValidationError("TeamMember requires agent_id")
        if not self.service_codes:
            raise SchemaValidationError(
                f"{self.agent_id} must reference at least one selected service"
            )
        if self.clinical_priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"{self.agent_id} has invalid clinical_priority"
            )
        self.agent_profile.validate()

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ClinicalAgentTeam:
    """Ranked MDT team derived deterministically from selected services."""

    case_id: str
    members: list[TeamMember]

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
                "ClinicalAgentTeam must contain exactly one leading-route lead"
            )
        for member in self.members:
            member.validate()

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class SpecialistContribution:
    """Canonical parsed activities from one selected ClinicalAgent."""

    agent_id: str
    activities: list[ClinicalActivity]

    @property
    def recommended_activities(self) -> list[ClinicalActivity]:
        """Backward-compatible alias for the canonical activity collection."""

        return self.activities

    def validate(self) -> None:
        if not self.agent_id:
            raise SchemaValidationError("SpecialistContribution requires agent_id")
        if not self.activities:
            raise SchemaValidationError(
                f"{self.agent_id} contribution requires at least one activity"
            )
        for activity in self.activities:
            activity.validate()
        activity_ids = [item.activity_id for item in self.activities]
        if len(activity_ids) != len(set(activity_ids)):
            raise SchemaValidationError(
                f"{self.agent_id} contribution has duplicate activity IDs"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "agent_id": self.agent_id,
            "activities": [activity.to_dict() for activity in self.activities],
        }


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
