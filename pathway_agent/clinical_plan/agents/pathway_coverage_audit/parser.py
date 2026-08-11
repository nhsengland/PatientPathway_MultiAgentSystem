"""Parse and deterministically normalise route-aware audit responses."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.agents.pathway_coverage_audit.validators import (
    assessment_findings,
    dedupe_findings,
    deterministic_findings,
    normalise_agent_assessments,
    normalise_route_service_assessments,
    objects,
    parse_finding,
    required_text,
    strings,
)
from pathway_agent.clinical_plan.domain.audit import (
    AgentContributionAssessment,
    PathwayCoverageAuditResult,
    RouteServiceAssessment,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def parse_result(
    data: JsonDict,
    *,
    round_number: int,
    pathway_frame: ClinicalPathwayFrame,
    service_result: ServiceIdentificationResult,
    team: ClinicalAgentTeam,
    contributions: list[SpecialistContribution],
    review_contract_versions: list[str],
    previous_audits: list[PathwayCoverageAuditResult],
) -> PathwayCoverageAuditResult:
    known_routes = set(pathway_frame.route_by_id())
    known_needs = set(pathway_frame.care_need_by_id())
    known_services = {item.candidate_id for item in service_result.selected_services}
    known_agents = {item.agent_id for item in team.members}

    route_assessments = [
        RouteServiceAssessment(
            route_id=required_text(item, "route_id"),
            assessment_status=required_text(item, "assessment_status").lower(),
            service_ids=strings(item.get("service_ids"), "service_ids"),
            agent_ids=strings(item.get("agent_ids"), "agent_ids"),
            reason=required_text(item, "reason"),
        )
        for item in objects(
            data.get("route_service_assessments"), "route_service_assessments"
        )
    ]
    if {item.route_id for item in route_assessments} != known_routes or len(
        route_assessments
    ) != len(known_routes):
        raise LLMResponseError("Audit must assess every route exactly once")
    if any(set(item.service_ids) - known_services for item in route_assessments):
        raise LLMResponseError("Route assessment references an unknown service")
    if any(set(item.agent_ids) - known_agents for item in route_assessments):
        raise LLMResponseError("Route assessment references an unknown agent")
    normalise_route_service_assessments(
        route_assessments, pathway_frame, service_result
    )

    agent_assessments = [
        AgentContributionAssessment(
            agent_id=required_text(item, "agent_id"),
            service_ids=strings(item.get("service_ids"), "service_ids"),
            assessment_status=required_text(item, "assessment_status").lower(),
            covered_route_ids=strings(
                item.get("covered_route_ids"), "covered_route_ids"
            ),
            missing_route_ids=strings(
                item.get("missing_route_ids"), "missing_route_ids"
            ),
            reason=required_text(item, "reason"),
        )
        for item in objects(
            data.get("agent_contribution_assessments"),
            "agent_contribution_assessments",
        )
    ]
    if {item.agent_id for item in agent_assessments} != known_agents or len(
        agent_assessments
    ) != len(known_agents):
        raise LLMResponseError("Audit must assess every selected agent exactly once")
    if any(set(item.service_ids) - known_services for item in agent_assessments):
        raise LLMResponseError("Agent assessment references an unknown service")
    if any(
        {*item.covered_route_ids, *item.missing_route_ids} - known_routes
        for item in agent_assessments
    ):
        raise LLMResponseError("Agent assessment references an unknown route")
    normalise_agent_assessments(agent_assessments, team, contributions, pathway_frame)

    model_findings = [
        parse_finding(
            item,
            known_agents=known_agents,
            known_services=known_services,
            known_needs=known_needs,
        )
        for item in objects(data.get("findings"), "findings")
    ]
    findings = dedupe_findings(
        [
            *model_findings,
            *assessment_findings(
                round_number,
                route_assessments,
                agent_assessments,
                team,
                pathway_frame,
            ),
            *deterministic_findings(
                round_number,
                pathway_frame,
                service_result,
                team,
                contributions,
            ),
        ]
    )
    blocking = any(item.severity == "blocking" for item in findings)
    audit_status = (
        "blocked_for_clinician_review"
        if blocking and round_number == 3
        else "correction_required"
        if blocking
        else "passed"
    )
    current_signatures = {item.signature() for item in findings}
    resolved_ids = {
        item.finding_id
        for audit in previous_audits
        for item in audit.findings
        if item.signature() not in current_signatures
    }
    result = PathwayCoverageAuditResult(
        round=round_number,
        audit_status=audit_status,
        review_summary=required_text(data, "review_summary"),
        review_contract_versions=review_contract_versions,
        route_service_assessments=route_assessments,
        agent_contribution_assessments=agent_assessments,
        findings=findings,
        clinician_review_items=strings(
            data.get("clinician_review_items"), "clinician_review_items"
        ),
        resolved_finding_ids=sorted(resolved_ids),
    )
    result.validate()
    return result


__all__ = ["parse_result"]
