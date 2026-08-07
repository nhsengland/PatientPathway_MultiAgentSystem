"""Structured clinical service-selection output."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError


class CodeSystem(str, Enum):
    MSC = "MSC"
    TFC = "TFC"


class ServiceInvolvementStatus(str, Enum):
    REQUIRED = "required"
    CONDITIONAL = "conditional"


@dataclass(slots=True)
class AgentAssignment:
    agent_id: str
    owned_need_ids: list[str]
    team_role: str
    responsibility: str
    accountable_need_ids: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.agent_id or not self.owned_need_ids or not self.responsibility:
            raise SchemaValidationError(
                "AgentAssignment requires agent, needs and responsibility"
            )
        if self.team_role not in {"lead", "core", "supporting"}:
            raise SchemaValidationError(
                f"AgentAssignment {self.agent_id} has invalid team_role"
            )
        if set(self.accountable_need_ids) - set(self.owned_need_ids):
            raise SchemaValidationError(
                f"AgentAssignment {self.agent_id} is accountable for unassigned needs"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ServiceDomainCoverage:
    domain_id: str
    care_need_ids: list[str]
    coverage_status: str
    selected_service_ids: list[str]
    assigned_agent_ids: list[str]
    selection_rationale: str

    def validate(self) -> None:
        if not self.domain_id or not self.selection_rationale:
            raise SchemaValidationError(
                "ServiceDomainCoverage requires domain and rationale"
            )
        if self.coverage_status not in {
            "covered",
            "operational_owner",
            "conditional",
            "completed",
            "not_applicable",
            "information_missing",
            "uncovered",
        }:
            raise SchemaValidationError(
                f"ServiceDomainCoverage {self.domain_id} has invalid status"
            )
        if self.coverage_status in {"covered", "conditional"} and (
            not self.selected_service_ids or not self.assigned_agent_ids
        ):
            raise SchemaValidationError(
                f"ServiceDomainCoverage {self.domain_id} lacks service/agent coverage"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class SelectedService:
    """One legal registry service selected by ServiceIdentificationAgent."""

    candidate_id: str
    code_system: CodeSystem
    service_code: str
    service_name: str
    clinical_reason: str
    pathway_role: str
    planned_responsibility: str
    trigger_evidence: str
    involvement_status: ServiceInvolvementStatus
    activation_condition: str
    severity: str
    priority: str
    care_phases: list[str]
    mapped_agent_ids: list[str]
    covers_need_ids: list[str]
    agent_assignments: list[AgentAssignment]

    def validate(self) -> None:
        if self.candidate_id != f"{self.code_system.value}:{self.service_code}":
            raise SchemaValidationError(
                f"Invalid service candidate_id: {self.candidate_id}"
            )
        if not all(
            [
                self.service_name,
                self.clinical_reason,
                self.pathway_role,
                self.planned_responsibility,
                self.trigger_evidence,
            ]
        ):
            raise SchemaValidationError(
                f"{self.candidate_id} requires its service-selection audit fields"
            )
        if not isinstance(self.involvement_status, ServiceInvolvementStatus):
            raise SchemaValidationError(
                f"{self.candidate_id} has invalid involvement status"
            )
        if (
            self.involvement_status == ServiceInvolvementStatus.CONDITIONAL
            and not self.activation_condition
        ):
            raise SchemaValidationError(
                f"{self.candidate_id} conditional involvement requires an activation condition"
            )
        if self.priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"{self.candidate_id} has invalid priority: {self.priority}"
            )
        if not self.care_phases:
            raise SchemaValidationError(
                f"{self.candidate_id} requires at least one care phase"
            )
        if not self.mapped_agent_ids:
            raise SchemaValidationError(
                f"{self.candidate_id} has no registry-mapped clinical agents"
            )
        if not self.covers_need_ids:
            raise SchemaValidationError(
                f"{self.candidate_id} must cover at least one pathway care need"
            )
        if not self.agent_assignments:
            raise SchemaValidationError(
                f"{self.candidate_id} requires at least one accountable agent assignment"
            )
        assigned = []
        for assignment in self.agent_assignments:
            assignment.validate()
            if assignment.agent_id not in self.mapped_agent_ids:
                raise SchemaValidationError(
                    f"{assignment.agent_id} is not registry-mapped to {self.candidate_id}"
                )
            unknown = set(assignment.owned_need_ids) - set(self.covers_need_ids)
            if unknown:
                raise SchemaValidationError(
                    f"{assignment.agent_id} owns unreferenced needs on {self.candidate_id}: {sorted(unknown)}"
                )
            assigned.extend(assignment.owned_need_ids)
        if set(assigned) != set(self.covers_need_ids):
            raise SchemaValidationError(
                f"{self.candidate_id} assignments must own every covered care need"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ServiceIdentificationResult:
    """Complete structured output from ServiceIdentificationAgent."""

    selected_services: list[SelectedService]
    case_summary: str
    assumptions: list[str] = field(default_factory=list)
    clinician_review_items: list[str] = field(default_factory=list)
    coverage_gaps: list[str] = field(default_factory=list)
    domain_coverage_assessment: list[ServiceDomainCoverage] = field(
        default_factory=list
    )
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not self.selected_services:
            raise SchemaValidationError(
                "ServiceIdentificationAgent must select at least one service"
            )
        candidate_ids = [item.candidate_id for item in self.selected_services]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise SchemaValidationError(
                "ServiceIdentificationAgent returned duplicate services"
            )
        for service in self.selected_services:
            service.validate()
        accountable: dict[str, list[str]] = {}
        covered = {
            need_id
            for service in self.selected_services
            for need_id in service.covers_need_ids
        }
        for service in self.selected_services:
            for assignment in service.agent_assignments:
                for need_id in assignment.accountable_need_ids:
                    accountable.setdefault(need_id, []).append(assignment.agent_id)
        invalid_accountability = {
            need_id: owners
            for need_id in covered
            if len(owners := accountable.get(need_id, [])) != 1
        }
        if invalid_accountability:
            raise SchemaValidationError(
                "Every covered care need requires exactly one accountable agent: "
                f"{invalid_accountability}"
            )
        if not self.domain_coverage_assessment:
            raise SchemaValidationError(
                "ServiceIdentificationAgent requires domain_coverage_assessment"
            )
        for assessment in self.domain_coverage_assessment:
            assessment.validate()

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)
