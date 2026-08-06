"""Audit clinical pathways, service selection, activities, and safety."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.agents.clinical_pathway_architect_agent import (
    PATHWAY_DOMAIN_PACKS,
    PATHWAY_PROMPT_PACKS,
)
from pathway_agent.clinical_plan.agents.schemas import (
    CareNeedCoverageStatus,
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.agents.specialty_profiles import specialty_profile
from pathway_agent.clinical_plan.domain.audit import (
    AgentContributionAssessment,
    CoverageAuditFinding,
    PathwayCoverageAuditResult,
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
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    StrictJSONSchema,
    ensure_json_object,
)
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError

SYSTEM_PROMPT = """You are PathwayCoverageAuditAgent, the single independent global reviewer before
integration. Review the whole patient_state, pathway frame, registry-valid service/agent assignments and all
specialist contributions together. Do not create services, agents, care needs or clinical activities.

Use activated pathway packs to check whether the frame covers every clinically supported phase and domain.
Use the service domain matrix and registry candidates to find missing, excessive or wrongly conditional
services and unsuitable agent ownership. Treat route_service_requirements as mandatory professional
boundaries for both active and conditional routes. Then assess each selected agent against its specialty coverage
contract: all assigned needs must be addressed and definitive treatment must include preparation where
needed, delivery, response monitoring and recovery/transition as applicable. Preserve complementary work by
different professions.

Also check patient-specific safety: diagnostic certainty, medicines, allergies, contraindications,
interactions, organ-function constraints, prerequisites, deterioration, consent/capacity or refusal,
conditional branches and unsupported exact orders. A blocking finding must cite both patient evidence and a
versioned review rule. Do not demand a service or activity merely because it might help.

specialty_coverage_contracts.mandatory_coverage_domains require an explicit assessment row, not a separate
activity for every domain. A not_applicable, information_missing or owned_by_other_service assessment is
valid when supported by the assigned care needs and contribution. One clinically atomic activity may cover
compatible assessment/consent, delivery/monitoring or discharge/education concepts when its structured
content explicitly contains them; do not demand duplicate activities solely to obtain extra type labels.
For a non-accountable supporting agent, do not require the accountable owner's complete activity set.
care_need.expected_activity_types is a controlled scope and planning hint, not a checklist requiring one
activity per label. An active accountable care need requires at least one compatible activity and any
clinically definitive delivery explicitly required by that need's intent.

Return one assessment for every pathway domain and every selected agent. Target each finding at the earliest
stage that can correct it: clinical_pathway_architect, service_identification, clinical_agent or
clinician_review. Use exact IDs from the payload. Return exactly one JSON object matching required_output.
This is draft decision support and does not replace clinician validation."""


REQUIRED_OUTPUT: JsonDict = {
    "review_summary": "concise global coverage and safety review",
    "audit_status": "passed or correction_required",
    "service_selection_assessment": [
        {
            "domain_id": "exact pathway domain ID",
            "assessment_status": "complete, incomplete, over_selected, conditional or not_applicable",
            "service_ids": [],
            "agent_ids": [],
            "reason": "patient-specific assessment",
        }
    ],
    "agent_contribution_assessments": [
        {
            "agent_id": "exact selected agent ID",
            "service_ids": [],
            "assessment_status": "complete, incomplete, unsafe or review",
            "covered_domain_ids": [],
            "missing_domain_ids": [],
            "reason": "specialty-contract assessment",
        }
    ],
    "findings": [
        {
            "finding_id": "stable finding ID",
            "category": "pathway_need_gap, service_gap, service_overselection, activity_gap, activity_overreach, ownership_gap, status_mismatch or safety_issue",
            "severity": "blocking, warning or review",
            "target_stage": "clinical_pathway_architect, service_identification, clinical_agent or clinician_review",
            "target_agent_ids": [],
            "affected_service_ids": [],
            "care_need_ids": [],
            "patient_evidence": "specific supplied evidence",
            "review_rule": "versioned pathway/specialty/protocol rule",
            "required_correction": "bounded correction request",
        }
    ],
    "clinician_review_items": [],
}


def _build_output_schema(
    *,
    domain_ids: set[str],
    service_ids: set[str],
    agent_ids: set[str],
    care_need_ids: set[str],
) -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    known_domains = sorted(domain_ids)
    known_services = sorted(service_ids)
    known_agents = sorted(agent_ids)
    known_needs = sorted(care_need_ids)
    add_string_enum_definition(schema, "domain_id", known_domains)
    add_string_enum_definition(schema, "service_id", known_services)
    add_string_enum_definition(schema, "agent_id", known_agents)
    add_string_enum_definition(schema, "care_need_id", known_needs)

    properties["audit_status"] = string_schema(enum=["passed", "correction_required"])
    properties["service_selection_assessment"]["minItems"] = 1
    service_properties = properties["service_selection_assessment"]["items"][
        "properties"
    ]
    service_properties["domain_id"] = schema_ref("domain_id")
    service_properties["assessment_status"] = string_schema(
        enum=[
            "complete",
            "incomplete",
            "over_selected",
            "conditional",
            "not_applicable",
        ]
    )
    service_properties["service_ids"] = ref_array_schema(
        "service_id",
        "Exact selected service IDs",
    )
    service_properties["agent_ids"] = ref_array_schema(
        "agent_id",
        "Exact selected agent IDs",
    )

    properties["agent_contribution_assessments"]["minItems"] = 1
    agent_properties = properties["agent_contribution_assessments"]["items"][
        "properties"
    ]
    agent_properties["agent_id"] = schema_ref("agent_id")
    agent_properties["service_ids"] = ref_array_schema(
        "service_id",
        "Exact selected service IDs",
    )
    agent_properties["assessment_status"] = string_schema(
        enum=["complete", "incomplete", "unsafe", "review"]
    )
    agent_properties["covered_domain_ids"] = ref_array_schema(
        "domain_id",
        "Exact covered pathway domain IDs",
    )
    agent_properties["missing_domain_ids"] = ref_array_schema(
        "domain_id",
        "Exact missing pathway domain IDs",
    )

    finding_properties = properties["findings"]["items"]["properties"]
    finding_properties["category"] = string_schema(
        enum=[
            "pathway_need_gap",
            "service_gap",
            "service_overselection",
            "activity_gap",
            "activity_overreach",
            "ownership_gap",
            "status_mismatch",
            "safety_issue",
        ]
    )
    finding_properties["severity"] = string_schema(
        enum=["blocking", "warning", "review"]
    )
    finding_properties["target_stage"] = string_schema(
        enum=[
            "clinical_pathway_architect",
            "service_identification",
            "clinical_agent",
            "clinician_review",
        ]
    )
    finding_properties["target_agent_ids"] = ref_array_schema(
        "agent_id",
        "Exact selected agents targeted for correction",
    )
    finding_properties["affected_service_ids"] = ref_array_schema(
        "service_id",
        "Exact selected services affected by the finding",
    )
    finding_properties["care_need_ids"] = ref_array_schema(
        "care_need_id",
        "Exact pathway care-need IDs affected by the finding",
    )
    return StrictJSONSchema(
        name="pathway_coverage_audit",
        description="Strict output contract for PathwayCoverageAuditAgent",
        schema=schema,
    )


class PathwayCoverageAuditAgent:
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "pathway-coverage-audit-v7.0.0"

    def __init__(
        self,
        *,
        registry: ClinicalRegistry,
        llm_client: LLMClient,
    ) -> None:
        self.registry = registry
        self.llm_client = llm_client

    def run(
        self,
        *,
        round_number: int,
        patient_state: PatientState,
        pathway_frame: ClinicalPathwayFrame,
        service_result: ServiceIdentificationResult,
        team: ClinicalAgentTeam,
        contributions: list[SpecialistContribution],
        protocol_context: list[JsonDict],
        previous_audits: list[PathwayCoverageAuditResult],
        correction_history: list[JsonDict],
    ) -> PathwayCoverageAuditResult:
        selected_ids = {
            service.candidate_id for service in service_result.selected_services
        }
        relevant_catalog = self.registry.prioritised_service_catalog(
            capability_types=[
                need.capability_type for need in pathway_frame.care_needs
            ],
            owner_types=[
                need.accountable_owner_type for need in pathway_frame.care_needs
            ],
            archetypes=[
                pathway_frame.primary_archetype,
                *pathway_frame.secondary_modules,
            ],
        )
        catalog_by_id = {
            item["candidate_id"]: item for item in self.registry.service_catalog()
        }
        for candidate_id in selected_ids:
            if candidate_id not in {item["candidate_id"] for item in relevant_catalog}:
                relevant_catalog.append(catalog_by_id[candidate_id])
        profiles = {
            member.agent_id: specialty_profile(
                self.registry.require_agent(member.agent_id)
            )
            for member in team.members
        }
        activated_packs = [
            f"{pack_id}_v1"
            for pack_id in [
                pathway_frame.primary_archetype,
                *pathway_frame.secondary_modules,
            ]
        ] + [
            f"{agent_id}:{profile['profile_version']}"
            for agent_id, profile in profiles.items()
        ]
        payload = {
            "stage": "pathway_coverage_audit",
            "round": round_number,
            "patient_state": patient_state.to_dict(),
            "clinical_pathway_frame": pathway_frame.to_dict(),
            "selected_services": service_result.to_dict(),
            "route_service_requirements": route_service_requirements(pathway_frame),
            "selected_team": team.to_dict(),
            "specialist_contributions": [item.to_dict() for item in contributions],
            "relevant_service_catalog": relevant_catalog,
            "activated_pathway_packs": {
                pack_id: {
                    "instruction": PATHWAY_PROMPT_PACKS.get(pack_id, ""),
                    "domains": PATHWAY_DOMAIN_PACKS.get(pack_id, []),
                }
                for pack_id in [
                    pathway_frame.primary_archetype,
                    *pathway_frame.secondary_modules,
                ]
            },
            "specialty_coverage_contracts": profiles,
            "protocol_context": protocol_context,
            "previous_audits": [item.to_dict() for item in previous_audits],
            "correction_history": correction_history,
            "required_output": REQUIRED_OUTPUT,
        }
        output_schema = _build_output_schema(
            domain_ids={
                item.domain_id for item in pathway_frame.pathway_domain_assessment
            },
            service_ids=selected_ids,
            agent_ids={item.agent_id for item in team.members},
            care_need_ids=set(pathway_frame.care_need_by_id()),
        )
        data = ensure_json_object(
            self.llm_client.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=output_schema,
            ),
            "pathway_coverage_audit",
        )
        try:
            return self._parse_result(
                data,
                round_number=round_number,
                pathway_frame=pathway_frame,
                service_result=service_result,
                team=team,
                contributions=contributions,
                activated_packs=activated_packs,
                previous_audits=previous_audits,
                catalog_by_id=catalog_by_id,
            )
        except (LLMResponseError, SchemaValidationError) as first_error:
            corrected = ensure_json_object(
                self.llm_client.complete_json(
                    system_prompt=(
                        SYSTEM_PROMPT
                        + "\n\nThe previous audit failed strict reference/schema validation. "
                        "Return one complete corrected audit only."
                    ),
                    user_payload={
                        **payload,
                        "stage": "pathway_coverage_audit_schema_correction",
                        "previous_response": data,
                        "validation_error": str(first_error),
                    },
                    output_schema=output_schema,
                ),
                "pathway_coverage_audit_schema_correction",
            )
            return self._parse_result(
                corrected,
                round_number=round_number,
                pathway_frame=pathway_frame,
                service_result=service_result,
                team=team,
                contributions=contributions,
                activated_packs=activated_packs,
                previous_audits=previous_audits,
                catalog_by_id=catalog_by_id,
            )

    @staticmethod
    def _parse_result(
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
        known_domains = {
            item.domain_id for item in pathway_frame.pathway_domain_assessment
        }
        known_needs = set(pathway_frame.care_need_by_id())
        known_services = {
            item.candidate_id for item in service_result.selected_services
        }
        known_agents = {item.agent_id for item in team.members}
        service_assessments = [
            ServiceSelectionAssessment(
                domain_id=_required_text(item, "domain_id"),
                assessment_status=_required_text(item, "assessment_status").lower(),
                service_ids=_strings(item.get("service_ids"), "service_ids"),
                agent_ids=_strings(item.get("agent_ids"), "agent_ids"),
                reason=_required_text(item, "reason"),
            )
            for item in _objects(
                data.get("service_selection_assessment"),
                "service_selection_assessment",
            )
        ]
        if {item.domain_id for item in service_assessments} != known_domains or len(
            service_assessments
        ) != len(known_domains):
            raise LLMResponseError(
                "Audit must assess every pathway domain exactly once"
            )
        if any(set(item.service_ids) - known_services for item in service_assessments):
            raise LLMResponseError(
                "Audit service assessment references unknown service"
            )
        if any(set(item.agent_ids) - known_agents for item in service_assessments):
            raise LLMResponseError("Audit service assessment references unknown agent")
        _normalise_service_assessments(
            service_assessments,
            pathway_frame,
            service_result,
        )
        agent_assessments = [
            AgentContributionAssessment(
                agent_id=_required_text(item, "agent_id"),
                service_ids=_strings(item.get("service_ids"), "service_ids"),
                assessment_status=_required_text(item, "assessment_status").lower(),
                covered_domain_ids=_strings(
                    item.get("covered_domain_ids"), "covered_domain_ids"
                ),
                missing_domain_ids=_strings(
                    item.get("missing_domain_ids"), "missing_domain_ids"
                ),
                reason=_required_text(item, "reason"),
            )
            for item in _objects(
                data.get("agent_contribution_assessments"),
                "agent_contribution_assessments",
            )
        ]
        if {item.agent_id for item in agent_assessments} != known_agents or len(
            agent_assessments
        ) != len(known_agents):
            raise LLMResponseError(
                "Audit must assess every selected agent exactly once"
            )
        _normalise_agent_assessments(
            agent_assessments,
            team,
            contributions,
        )
        model_findings = [
            _parse_finding(
                item,
                known_agents=known_agents,
                known_services=known_services,
                known_needs=known_needs,
            )
            for item in _objects(data.get("findings"), "findings")
        ]
        consistency_findings = _assessment_consistency_findings(
            round_number,
            pathway_frame,
            team,
            service_assessments,
            agent_assessments,
        )
        deterministic_findings = _deterministic_findings(
            round_number,
            pathway_frame,
            service_result,
            team,
            contributions,
            catalog_by_id,
        )
        _downgrade_uncorroborated_structural_findings(
            model_findings,
            deterministic_findings,
            round_number=round_number,
        )
        findings = [
            *model_findings,
            *consistency_findings,
            *deterministic_findings,
        ]
        findings = _dedupe_findings(findings)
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
            review_summary=_required_text(data, "review_summary"),
            activated_review_packs=activated_packs,
            service_selection_assessment=service_assessments,
            agent_contribution_assessments=agent_assessments,
            findings=findings,
            clinician_review_items=_strings(
                data.get("clinician_review_items"), "clinician_review_items"
            ),
            resolved_finding_ids=sorted(resolved_ids),
        )
        result.validate()
        return result


def _assessment_consistency_findings(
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
                "v5_audit_consistency_contract: incomplete service assessments require a correction finding",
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
                "v5_audit_consistency_contract: incomplete or unsafe agent assessments require correction",
                "Regenerate the bounded service contribution and resolve the stated assessment.",
            )
        )
    return findings


def _normalise_service_assessments(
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


def _deterministic_findings(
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
                        "v6_route_service_contract: distinct professional care needs require a matching registry service",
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
                "v5_service_contract: every active care need requires an accountable owner",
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
                    "v5_contribution_contract: every selected agent returns one contribution",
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
                        "v5_care_need_contract: expected activity types must be delivered or explicitly re-framed",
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


def _normalise_agent_assessments(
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


def _downgrade_uncorroborated_structural_findings(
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


def _parse_finding(
    data: JsonDict,
    *,
    known_agents: set[str],
    known_services: set[str],
    known_needs: set[str],
) -> CoverageAuditFinding:
    finding = CoverageAuditFinding(
        finding_id=_required_text(data, "finding_id"),
        category=_required_text(data, "category"),
        severity=_required_text(data, "severity").lower(),
        target_stage=_required_text(data, "target_stage"),
        target_agent_ids=_strings(data.get("target_agent_ids"), "target_agent_ids"),
        affected_service_ids=_strings(
            data.get("affected_service_ids"), "affected_service_ids"
        ),
        care_need_ids=_strings(data.get("care_need_ids"), "care_need_ids"),
        patient_evidence=_required_text(data, "patient_evidence"),
        review_rule=_required_text(data, "review_rule"),
        required_correction=_required_text(data, "required_correction"),
    )
    if set(finding.target_agent_ids) - known_agents:
        raise LLMResponseError("Audit finding references unknown agent")
    if set(finding.affected_service_ids) - known_services:
        raise LLMResponseError("Audit finding references unknown service")
    if set(finding.care_need_ids) - known_needs:
        raise LLMResponseError("Audit finding references unknown care need")
    finding.validate()
    return finding


def _dedupe_findings(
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


def _objects(value: Any, field: str) -> list[JsonDict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            f"PathwayCoverageAuditAgent {field} must be an object array"
        )
    return [dict(item) for item in value]


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise LLMResponseError(f"PathwayCoverageAuditAgent {field} must be an array")
    return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(f"PathwayCoverageAuditAgent missing {field}")
    return value
