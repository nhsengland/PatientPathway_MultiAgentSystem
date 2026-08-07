"""Parse PathwayCoverageAuditAgent responses into validated domain results."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.agents.pathway_coverage_audit.validators import (
    assessment_consistency_findings,
    collect_deterministic_findings,
    dedupe_findings,
    downgrade_uncorroborated_structural_findings,
    normalise_agent_assessments,
    normalise_service_assessments,
    objects,
    parse_finding,
    required_text,
    strings,
)
from pathway_agent.clinical_plan.domain.audit import (
    AgentContributionAssessment,
    PathwayCoverageAuditResult,
    ServiceSelectionAssessment,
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
    activated_packs: list[str],
    previous_audits: list[PathwayCoverageAuditResult],
    catalog_by_id: dict[str, JsonDict],
) -> PathwayCoverageAuditResult:
    known_domains = {item.domain_id for item in pathway_frame.pathway_domain_assessment}
    known_needs = set(pathway_frame.care_need_by_id())
    known_services = {item.candidate_id for item in service_result.selected_services}
    known_agents = {item.agent_id for item in team.members}
    service_assessments = [
        ServiceSelectionAssessment(
            domain_id=required_text(item, "domain_id"),
            assessment_status=required_text(item, "assessment_status").lower(),
            service_ids=strings(item.get("service_ids"), "service_ids"),
            agent_ids=strings(item.get("agent_ids"), "agent_ids"),
            reason=required_text(item, "reason"),
        )
        for item in objects(
            data.get("service_selection_assessment"),
            "service_selection_assessment",
        )
    ]
    if {item.domain_id for item in service_assessments} != known_domains or len(
        service_assessments
    ) != len(known_domains):
        raise LLMResponseError("Audit must assess every pathway domain exactly once")
    if any(set(item.service_ids) - known_services for item in service_assessments):
        raise LLMResponseError("Audit service assessment references unknown service")
    if any(set(item.agent_ids) - known_agents for item in service_assessments):
        raise LLMResponseError("Audit service assessment references unknown agent")
    normalise_service_assessments(
        service_assessments,
        pathway_frame,
        service_result,
    )
    agent_assessments = [
        AgentContributionAssessment(
            agent_id=required_text(item, "agent_id"),
            service_ids=strings(item.get("service_ids"), "service_ids"),
            assessment_status=required_text(item, "assessment_status").lower(),
            covered_domain_ids=strings(
                item.get("covered_domain_ids"), "covered_domain_ids"
            ),
            missing_domain_ids=strings(
                item.get("missing_domain_ids"), "missing_domain_ids"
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
    normalise_agent_assessments(
        agent_assessments,
        team,
        contributions,
    )
    model_findings = [
        parse_finding(
            item,
            known_agents=known_agents,
            known_services=known_services,
            known_needs=known_needs,
        )
        for item in objects(data.get("findings"), "findings")
    ]
    consistency_findings = assessment_consistency_findings(
        round_number,
        pathway_frame,
        team,
        service_assessments,
        agent_assessments,
    )
    deterministic_findings = collect_deterministic_findings(
        round_number,
        pathway_frame,
        service_result,
        team,
        contributions,
        catalog_by_id,
    )
    downgrade_uncorroborated_structural_findings(
        model_findings,
        deterministic_findings,
        round_number=round_number,
    )
    findings = [
        *model_findings,
        *consistency_findings,
        *deterministic_findings,
    ]
    findings = dedupe_findings(findings)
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
        activated_review_packs=activated_packs,
        service_selection_assessment=service_assessments,
        agent_contribution_assessments=agent_assessments,
        findings=findings,
        clinician_review_items=strings(
            data.get("clinician_review_items"), "clinician_review_items"
        ),
        resolved_finding_ids=sorted(resolved_ids),
    )
    result.validate()
    return result
