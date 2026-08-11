"""Deterministic route-aware coverage checks used by the global audit."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.domain.audit import (
    AgentContributionAssessment,
    CoverageAuditFinding,
    RouteServiceAssessment,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    activity_covers_expected_type,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    ClinicalPathwayFrame,
    RoutePlausibility,
)
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def normalise_route_service_assessments(
    assessments: list[RouteServiceAssessment],
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
) -> None:
    """Derive structural route coverage from exact route assignments."""

    route_by_id = pathway_frame.route_by_id()
    for assessment in assessments:
        route = route_by_id[assessment.route_id]
        route_services = service_result.services_for_route(route.route_id)
        route_need_ids = set(route.care_need_ids)
        covered_need_ids = {
            need_id
            for service in route_services
            for assignment in service.route_assignments
            if assignment.route_id == route.route_id
            for need_id in assignment.supports_need_ids
        }
        assessment.service_ids = [item.candidate_id for item in route_services]
        assessment.agent_ids = list(
            dict.fromkeys(
                agent.agent_id
                for service in route_services
                for assignment in service.route_assignments
                if assignment.route_id == route.route_id
                for agent in assignment.agent_assignments
            )
        )
        if route_need_ids != covered_need_ids:
            assessment.assessment_status = "incomplete"
        elif route.plausibility == RoutePlausibility.LEADING:
            assessment.assessment_status = "complete"
        else:
            assessment.assessment_status = "conditional"


def normalise_agent_assessments(
    assessments: list[AgentContributionAssessment],
    team: ClinicalAgentTeam,
    contributions: list[SpecialistContribution],
    pathway_frame: ClinicalPathwayFrame,
) -> None:
    member_by_id = {item.agent_id: item for item in team.members}
    contribution_by_id = {item.agent_id: item for item in contributions}
    need_by_id = pathway_frame.care_need_by_id()
    for assessment in assessments:
        member = member_by_id[assessment.agent_id]
        assigned_route_ids = list(
            dict.fromkeys(
                need_by_id[need_id].route_id for need_id in member.owned_need_ids
            )
        )
        contribution = contribution_by_id.get(assessment.agent_id)
        if contribution is None:
            assessment.covered_route_ids = []
            assessment.missing_route_ids = assigned_route_ids
            assessment.assessment_status = "incomplete"
            continue
        activity_need_ids = {
            activity.care_need_id for activity in contribution.recommended_activities
        }
        covered_routes = [
            route_id
            for route_id in assigned_route_ids
            if all(
                need_id in activity_need_ids
                for need_id in member.accountable_need_ids
                if need_by_id[need_id].route_id == route_id
            )
        ]
        assessment.covered_route_ids = covered_routes
        assessment.missing_route_ids = [
            route_id
            for route_id in assigned_route_ids
            if route_id not in covered_routes
        ]
        if assessment.assessment_status != "unsafe":
            assessment.assessment_status = (
                "complete" if not assessment.missing_route_ids else "incomplete"
            )


def deterministic_findings(
    round_number: int,
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
    team: ClinicalAgentTeam,
    contributions: list[SpecialistContribution],
) -> list[CoverageAuditFinding]:
    findings: list[CoverageAuditFinding] = []
    need_by_id = pathway_frame.care_need_by_id()
    service_ids_by_need = {
        need_id: [
            service.candidate_id
            for service in service_result.selected_services
            if need_id in service.supports_need_ids
        ]
        for need_id in need_by_id
    }
    contribution_by_id = {item.agent_id: item for item in contributions}
    for member in team.members:
        contribution = contribution_by_id.get(member.agent_id)
        if contribution is None:
            findings.append(
                _finding(
                    round_number,
                    f"missing_contribution_{member.agent_id}",
                    "activity_gap",
                    "clinical_agent",
                    [member.agent_id],
                    member.service_candidate_ids,
                    member.accountable_need_ids,
                    "The selected agent has accountable route care needs.",
                    "Every selected agent must return one service-scoped contribution.",
                    "Generate the missing contribution for the assigned care needs.",
                )
            )
            continue
        coverage_by_need = {
            item.care_need_id: item for item in contribution.coverage_assessment
        }
        activities_by_need: dict[str, list] = {}
        for activity in contribution.recommended_activities:
            activities_by_need.setdefault(activity.care_need_id, []).append(activity)
        for need_id in member.accountable_need_ids:
            need = need_by_id[need_id]
            coverage = coverage_by_need.get(need_id)
            activities = activities_by_need.get(need_id, [])
            valid_coverage = coverage is not None and coverage.coverage_status in {
                "included",
                "conditional",
            }
            compatible = (
                valid_coverage
                and bool(activities)
                and activity_covers_expected_type(need.work_type, activities)
            )
            if compatible:
                continue
            findings.append(
                _finding(
                    round_number,
                    f"activity_gap_{member.agent_id}_{need_id}",
                    "activity_gap",
                    "clinical_agent",
                    [member.agent_id],
                    service_ids_by_need[need_id],
                    [need_id],
                    " | ".join(need.supporting_patient_evidence),
                    "An accountable care need requires at least one compatible activity.",
                    (
                        "Add a patient-supported activity compatible with: "
                        + need.work_type
                    ),
                )
            )
    return findings


def assessment_findings(
    round_number: int,
    route_assessments: list[RouteServiceAssessment],
    agent_assessments: list[AgentContributionAssessment],
    team: ClinicalAgentTeam,
    pathway_frame: ClinicalPathwayFrame,
) -> list[CoverageAuditFinding]:
    findings: list[CoverageAuditFinding] = []
    route_by_id = pathway_frame.route_by_id()
    member_by_id = {item.agent_id: item for item in team.members}
    for assessment in route_assessments:
        if assessment.assessment_status != "incomplete":
            continue
        route = route_by_id[assessment.route_id]
        findings.append(
            _finding(
                round_number,
                f"route_service_gap_{route.route_id}",
                "service_gap",
                "service_identification",
                [],
                assessment.service_ids,
                route.care_need_ids,
                " | ".join(route.supporting_patient_evidence),
                "Every care need in every predicted route requires service ownership.",
                "Correct service and mapped-agent coverage for this route.",
            )
        )
    for assessment in agent_assessments:
        if assessment.assessment_status not in {"incomplete", "unsafe"}:
            continue
        member = member_by_id[assessment.agent_id]
        findings.append(
            _finding(
                round_number,
                f"{assessment.assessment_status}_agent_{assessment.agent_id}",
                "safety_issue"
                if assessment.assessment_status == "unsafe"
                else "activity_gap",
                "clinical_agent",
                [assessment.agent_id],
                assessment.service_ids,
                member.accountable_need_ids,
                assessment.reason,
                "Selected agents must safely cover their accountable route care needs.",
                "Correct the bounded service-scoped contribution.",
            )
        )
    return findings


def parse_finding(
    data: JsonDict,
    *,
    known_agents: set[str],
    known_services: set[str],
    known_needs: set[str],
) -> CoverageAuditFinding:
    finding = CoverageAuditFinding(
        finding_id=required_text(data, "finding_id"),
        category=required_text(data, "category"),
        severity=required_text(data, "severity").lower(),
        target_stage=required_text(data, "target_stage"),
        target_agent_ids=strings(data.get("target_agent_ids"), "target_agent_ids"),
        affected_service_ids=strings(
            data.get("affected_service_ids"), "affected_service_ids"
        ),
        care_need_ids=strings(data.get("care_need_ids"), "care_need_ids"),
        patient_evidence=required_text(data, "patient_evidence"),
        review_rule=required_text(data, "review_rule"),
        required_correction=required_text(data, "required_correction"),
    )
    if set(finding.target_agent_ids) - known_agents:
        raise LLMResponseError("Audit finding references an unknown agent")
    if set(finding.affected_service_ids) - known_services:
        raise LLMResponseError("Audit finding references an unknown service")
    if set(finding.care_need_ids) - known_needs:
        raise LLMResponseError("Audit finding references an unknown care need")
    finding.validate()
    return finding


def dedupe_findings(findings: list[CoverageAuditFinding]) -> list[CoverageAuditFinding]:
    result: list[CoverageAuditFinding] = []
    seen: set[str] = set()
    for finding in findings:
        if finding.signature() not in seen:
            seen.add(finding.signature())
            result.append(finding)
    return result


def _finding(
    round_number: int,
    suffix: str,
    category: str,
    target_stage: str,
    target_agent_ids: list[str],
    service_ids: list[str],
    need_ids: list[str],
    evidence: str,
    rule: str,
    correction: str,
) -> CoverageAuditFinding:
    return CoverageAuditFinding(
        finding_id=f"audit_r{round_number}_{suffix}",
        category=category,
        severity="blocking",
        target_stage=target_stage,
        target_agent_ids=target_agent_ids,
        affected_service_ids=service_ids,
        care_need_ids=need_ids,
        patient_evidence=evidence,
        review_rule=rule,
        required_correction=correction,
    )


def objects(value: Any, field_name: str) -> list[JsonDict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(f"{field_name} must be an object array")
    return [dict(item) for item in value]


def strings(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise LLMResponseError(f"{field_name} must be a string array")
    return list(dict.fromkeys(item.strip() for item in value if item.strip()))


def required_text(data: JsonDict, field_name: str) -> str:
    value = str(data.get(field_name) or "").strip()
    if not value:
        raise LLMResponseError(f"Missing required field: {field_name}")
    return value


__all__ = [
    "assessment_findings",
    "dedupe_findings",
    "deterministic_findings",
    "normalise_agent_assessments",
    "normalise_route_service_assessments",
    "objects",
    "parse_finding",
    "required_text",
    "strings",
]
