"""Executable route-aware PathwayCoverageAuditAgent."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.agents.clinical_agent.agent import ClinicalAgent
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    ARCHITECT_VERSION,
)
from pathway_agent.clinical_plan.agents.pathway_coverage_audit.output_schema import (
    REQUIRED_OUTPUT,
    build_output_schema,
)
from pathway_agent.clinical_plan.agents.pathway_coverage_audit.parser import (
    parse_result,
)
from pathway_agent.clinical_plan.agents.pathway_coverage_audit.prompt import (
    SYSTEM_PROMPT,
)
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.domain.audit import PathwayCoverageAuditResult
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
    complete_json_for_agent,
    ensure_json_object,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError


class PathwayCoverageAuditAgent:
    AGENT_ID = "pathway_coverage_audit_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "route-pathway-coverage-audit-v8.0.0"

    def __init__(self, *, registry: ClinicalRegistry, llm_client: LLMClient) -> None:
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
        previous_audits: list[PathwayCoverageAuditResult],
        correction_history: list[JsonDict],
    ) -> PathwayCoverageAuditResult:
        service_ids = {
            service.candidate_id for service in service_result.selected_services
        }
        agent_ids = {member.agent_id for member in team.members}
        profiles = {
            member.agent_id: member.agent_profile.to_dict()
            for member in team.members
        }
        review_contract_versions = [
            ARCHITECT_VERSION,
            ServiceIdentificationAgent.PROMPT_VERSION,
            ClinicalAgent.PROMPT_VERSION,
        ]
        payload = {
            "stage": "route_pathway_coverage_audit",
            "round": round_number,
            "patient_state": patient_state.to_dict(),
            "clinical_pathway_frame": pathway_frame.to_dict(),
            "route_service_selections": service_result.to_dict(),
            "selected_team": team.to_dict(),
            "specialist_contributions": [item.to_dict() for item in contributions],
            "full_service_catalog": self.registry.service_catalog(),
            "specialty_coverage_contracts": profiles,
            "review_contract_versions": review_contract_versions,
            "previous_audits": [item.to_dict() for item in previous_audits],
            "correction_history": correction_history,
            "required_output": REQUIRED_OUTPUT,
        }
        output_schema = build_output_schema(
            route_ids=set(pathway_frame.route_by_id()),
            service_ids=service_ids,
            agent_ids=agent_ids,
            care_need_ids=set(pathway_frame.care_need_by_id()),
        )
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=output_schema,
            ),
            "route_pathway_coverage_audit",
        )
        parse_kwargs = {
            "round_number": round_number,
            "pathway_frame": pathway_frame,
            "service_result": service_result,
            "team": team,
            "contributions": contributions,
            "review_contract_versions": review_contract_versions,
            "previous_audits": previous_audits,
        }
        try:
            return parse_result(data, **parse_kwargs)
        except (LLMResponseError, SchemaValidationError) as first_error:
            corrected = ensure_json_object(
                complete_json_for_agent(
                    self.llm_client,
                    agent_id=self.AGENT_ID,
                    system_prompt=(
                        SYSTEM_PROMPT
                        + "\n\nThe previous audit failed strict validation. Return one "
                        "complete corrected audit only."
                    ),
                    user_payload={
                        **payload,
                        "stage": "route_pathway_coverage_audit_schema_correction",
                        "previous_response": data,
                        "validation_error": str(first_error),
                    },
                    output_schema=output_schema,
                ),
                "route_pathway_coverage_audit_schema_correction",
            )
            return parse_result(corrected, **parse_kwargs)


__all__ = ["SYSTEM_PROMPT", "PathwayCoverageAuditAgent"]
