"""Executable pathway coverage audit Agent."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.agents._shared.specialty_profiles import (
    specialty_profile,
)
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    PATHWAY_DOMAIN_PACKS,
    PATHWAY_PACK_VERSION,
    PATHWAY_PROMPT_PACKS,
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
from pathway_agent.clinical_plan.domain.audit import (
    PathwayCoverageAuditResult,
)
from pathway_agent.clinical_plan.domain.pathway.policy import (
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
    ensure_json_object,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError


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
            f"{pack_id}:{PATHWAY_PACK_VERSION}"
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
        output_schema = build_output_schema(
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
            return parse_result(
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
            return parse_result(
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
