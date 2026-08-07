"""Deterministic validators for pathway coverage audits."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.agents._shared.models import (
    CareNeedCoverageStatus,
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.domain.audit import (
    AgentContributionAssessment,
    CoverageAuditFinding,
    ServiceSelectionAssessment,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    activity_covers_expected_type,
)
from pathway_agent.clinical_plan.domain.pathway.policy import (
    eligible_service_candidates,
    route_service_requirements,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def assessment_consistency_findings(
    round_number: int,
    pathway_frame: ClinicalPathwayFrame,
    team: ClinicalAgentTeam,
    service_assessments: list[ServiceSelectionAssessment],
    agent_assessments: list[AgentContributionAssessment],
) -> list[CoverageAuditFinding]:
    """Do not allow an incomplete/unsafe assessment to coexist with a passed audit."""

    findings: list[CoverageAuditFinding] = []
    needs_by_domain = {
        item.domain_id: list(item.care_need_ids)
        for item in pathway_frame.pathway_domain_assessment
    }
    member_by_id = {member.agent_id: member for member in team.members}
    for assessment in service_assessments:
        if assessment.assessment_status != "incomplete":
            continue
        findings.append(
            _finding(
                round_number,
                f"det_incomplete_service_domain_{assessment.domain_id}",
                "service_gap",
                "service_identification",
                [],
                assessment.service_ids,
                needs_by_domain.get(assessment.domain_id, []),
                assessment.reason,
                "audit-assessment-consistency-v7: incomplete service assessments require a correction finding",
                "Correct service/agent coverage for this pathway domain.",
            )
        )
    for assessment in agent_assessments:
        if assessment.assessment_status not in {"incomplete", "unsafe"}:
            continue
        member = member_by_id[assessment.agent_id]
        affected_needs = [
            need_id
            for need_id in member.owned_need_ids
            if set(pathway_frame.care_need_by_id()[need_id].domain_ids).intersection(
                assessment.missing_domain_ids
            )
        ] or list(member.accountable_need_ids)
        findings.append(
            _finding(
                round_number,
                f"det_{assessment.assessment_status}_agent_{assessment.agent_id}",
                (
                    "safety_issue"
                    if assessment.assessment_status == "unsafe"
                    else "activity_gap"
                ),
                "clinical_agent",
                [assessment.agent_id],
                assessment.service_ids,
                affected_needs,
                assessment.reason,
                "audit-assessment-consistency-v7: incomplete or unsafe agent assessments require correction",
                "Regenerate the bounded service contribution and resolve the stated assessment.",
            )
        )
    return findings


def normalise_service_assessments(
    assessments: list[ServiceSelectionAssessment],
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
) -> None:
    """Derive domain service coverage from exact need-to-service references."""

    domain_by_id = {
        item.domain_id: item for item in pathway_frame.pathway_domain_assessment
    }
    active_need_ids = {need.need_id for need in pathway_frame.active_service_needs()}
    service_by_need: dict[str, list] = {}
    for service in service_result.selected_services:
        for need_id in service.covers_need_ids:
            service_by_need.setdefault(need_id, []).append(service)
    for assessment in assessments:
        domain = domain_by_id[assessment.domain_id]
        domain_active_needs = [
            need_id for need_id in domain.care_need_ids if need_id in active_need_ids
        ]
        services = list(
            dict.fromkeys(
                service.candidate_id
                for need_id in domain_active_needs
                for service in service_by_need.get(need_id, [])
            )
        )
        agents = list(
            dict.fromkeys(
                assignment.agent_id
                for need_id in domain_active_needs
                for service in service_by_need.get(need_id, [])
                for assignment in service.agent_assignments
            )
        )
        assessment.service_ids = services
        assessment.agent_ids = agents
        if not domain_active_needs:
            assessment.assessment_status = "not_applicable"
        elif all(need_id in service_by_need for need_id in domain_active_needs):
            assessment.assessment_status = (
                "conditional" if domain.status.value == "conditional" else "complete"
            )
        else:
            assessment.assessment_status = "incomplete"


def collect_deterministic_findings(
    round_number: int,
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
    team: ClinicalAgentTeam,
    contributions: list[SpecialistContribution],
    catalog_by_id: dict[str, JsonDict],
) -> list[CoverageAuditFinding]:
    findings: list[CoverageAuditFinding] = []
    member_by_id = {item.agent_id: item for item in team.members}
    contribution_by_id = {item.agent_id: item for item in contributions}
    service_by_need: dict[str, list[str]] = {}
    for service in service_result.selected_services:
        for need_id in service.covers_need_ids:
            service_by_need.setdefault(need_id, []).append(service.candidate_id)
    for requirement in route_service_requirements(pathway_frame):
        required_need_ids = {str(item) for item in requirement["care_need_ids"]}
        capability = str(requirement["service_capability"])
        eligible, _ = eligible_service_candidates(
            catalog_by_id.values(),
            capability,
        )
        eligible_candidate_ids = {str(item["candidate_id"]) for item in eligible}
        for need_id in required_need_ids:
            covering_services = [
                service
                for service in service_result.selected_services
                if need_id in service.covers_need_ids
            ]
            matching_services = [
                service
                for service in covering_services
                if service.candidate_id in eligible_candidate_ids
            ]
            if not matching_services:
                findings.append(
                    _finding(
                        round_number,
                        (
                            f"det_route_service_gap_{requirement['route_id']}_"
                            f"{need_id}_" + "_".join(capability.casefold().split())
                        ),
                        "service_gap",
                        "service_identification",
                        [],
                        [service.candidate_id for service in covering_services],
                        [need_id],
                        (
                            f"Pathway route {requirement['route_id']} requires the "
                            f"{capability} professional capability for {need_id}."
                        ),
                        "route-service-capability-v7: distinct professional care needs require a matching registry service",
                        (
                            "Select one of the eligible registry candidates "
                            f"{sorted(eligible_candidate_ids)} and a mapped agent; "
                            "do not assign this care need across a professional boundary."
                        ),
                    )
                )
    for need_id in service_result.coverage_gaps:
        findings.append(
            _finding(
                round_number,
                f"det_service_gap_{need_id}",
                "service_gap",
                "service_identification",
                [],
                [],
                [need_id],
                pathway_frame.care_need_by_id()[need_id].trigger_evidence,
                "active-need-accountability-v7: every active care need requires an accountable owner",
                "Select a registry-valid service and agent or correct the pathway need status.",
            )
        )
    for agent_id, member in member_by_id.items():
        contribution = contribution_by_id.get(agent_id)
        if contribution is None:
            findings.append(
                _finding(
                    round_number,
                    f"det_missing_contribution_{agent_id}",
                    "activity_gap",
                    "clinical_agent",
                    [agent_id],
                    member.service_candidate_ids,
                    member.owned_need_ids,
                    "The agent has accountable assigned care needs.",
                    "selected-agent-contribution-v7: every selected agent returns one contribution",
                    "Generate the complete service-scoped contribution.",
                )
            )
            continue
        activities_by_need: dict[str, list] = {}
        for activity in contribution.recommended_activities:
            activities_by_need.setdefault(activity.care_need_id, []).append(activity)
        coverage_by_need = {
            item.care_need_id: item for item in contribution.coverage_assessment
        }
        for need_id in member.owned_need_ids:
            need = pathway_frame.care_need_by_id()[need_id]
            activities = activities_by_need.get(need_id, [])
            coverage = coverage_by_need.get(need_id)
            activity_coverage = coverage is not None and coverage.coverage_status in {
                CareNeedCoverageStatus.INCLUDED,
                CareNeedCoverageStatus.CONDITIONAL,
            }
            is_accountable = need_id in member.accountable_need_ids
            has_expected_type = (
                any(
                    activity_covers_expected_type(expected_type, activities)
                    for expected_type in need.expected_activity_types
                )
                if is_accountable and activity_coverage
                else True
            )
            missing_declared_activities = activity_coverage and not activities
            unresolved_accountable_need = is_accountable and (
                coverage is None
                or coverage.coverage_status
                in {
                    CareNeedCoverageStatus.INFORMATION_MISSING,
                    CareNeedCoverageStatus.NOT_APPLICABLE,
                    CareNeedCoverageStatus.OWNED_BY_OTHER_SERVICE,
                }
            )
            if (
                missing_declared_activities
                or not has_expected_type
                or unresolved_accountable_need
            ):
                findings.append(
                    _finding(
                        round_number,
                        f"det_activity_gap_{agent_id}_{need_id}",
                        "activity_gap",
                        "clinical_agent",
                        [agent_id],
                        service_by_need.get(need_id, []),
                        [need_id],
                        need.trigger_evidence,
                        "care-need-activity-scope-v7: expected activity types must be delivered or explicitly re-framed",
                        (
                            "Add at least one patient-supported activity compatible "
                            "with this care need's controlled type scope: "
                            + ", ".join(sorted(need.expected_activity_types))
                            if is_accountable and activity_coverage
                            else "Add the service-scoped activities declared by this contribution."
                        ),
                    )
                )
    return findings


def normalise_agent_assessments(
    assessments: list[AgentContributionAssessment],
    team: ClinicalAgentTeam,
    contributions: list[SpecialistContribution],
) -> None:
    """Derive completeness from accountable-need coverage, preserving unsafe reviews."""

    member_by_id = {member.agent_id: member for member in team.members}
    contribution_by_id = {
        contribution.agent_id: contribution for contribution in contributions
    }
    for assessment in assessments:
        if assessment.assessment_status == "unsafe":
            continue
        member = member_by_id[assessment.agent_id]
        contribution = contribution_by_id.get(assessment.agent_id)
        if contribution is None:
            assessment.assessment_status = "incomplete"
            continue
        coverage_by_need = {
            item.care_need_id: item for item in contribution.coverage_assessment
        }
        complete = all(
            need_id in coverage_by_need
            and coverage_by_need[need_id].coverage_status
            in {
                CareNeedCoverageStatus.INCLUDED,
                CareNeedCoverageStatus.CONDITIONAL,
            }
            and bool(coverage_by_need[need_id].activity_ids)
            for need_id in member.accountable_need_ids
        )
        assessment.assessment_status = "complete" if complete else "incomplete"


def downgrade_uncorroborated_structural_findings(
    model_findings: list[CoverageAuditFinding],
    deterministic_findings: list[CoverageAuditFinding],
    *,
    round_number: int,
) -> None:
    """Keep novel structural LLM concerns visible without creating retry loops."""

    if round_number == 1:
        return
    structural_categories = {
        "activity_gap",
        "service_gap",
        "ownership_gap",
        "status_mismatch",
    }
    for finding in model_findings:
        if (
            finding.severity != "blocking"
            or finding.category not in structural_categories
        ):
            continue
        corroborated = any(
            deterministic.target_stage == finding.target_stage
            and (
                bool(
                    set(deterministic.care_need_ids).intersection(finding.care_need_ids)
                )
                or bool(
                    set(deterministic.target_agent_ids).intersection(
                        finding.target_agent_ids
                    )
                )
            )
            for deterministic in deterministic_findings
        )
        if corroborated:
            continue
        finding.severity = "review"
        finding.required_correction = (
            "Clinician review (not an automatic structural block): "
            + finding.required_correction
        )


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
        raise LLMResponseError("Audit finding references unknown agent")
    if set(finding.affected_service_ids) - known_services:
        raise LLMResponseError("Audit finding references unknown service")
    if set(finding.care_need_ids) - known_needs:
        raise LLMResponseError("Audit finding references unknown care need")
    finding.validate()
    return finding


def dedupe_findings(
    findings: list[CoverageAuditFinding],
) -> list[CoverageAuditFinding]:
    result: list[CoverageAuditFinding] = []
    seen: set[str] = set()
    for finding in findings:
        signature = finding.signature()
        if signature not in seen:
            seen.add(signature)
            result.append(finding)
    return result


def objects(value: Any, field: str) -> list[JsonDict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            f"PathwayCoverageAuditAgent {field} must be an object array"
        )
    return [dict(item) for item in value]


def strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise LLMResponseError(f"PathwayCoverageAuditAgent {field} must be an array")
    return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))


def required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(f"PathwayCoverageAuditAgent missing {field}")
    return value
