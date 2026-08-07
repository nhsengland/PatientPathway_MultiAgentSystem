"""Executable clinical specialist Agent."""

from __future__ import annotations

import json

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentDefinition,
    ClinicalAgentTeam,
    SpecialistContribution,
    TeamMember,
)
from pathway_agent.clinical_plan.agents._shared.specialty_profiles import (
    specialty_profile,
)
from pathway_agent.clinical_plan.agents.clinical_agent.output_schema import (
    ACTIVITY_DETAIL_CONTRACTS,
    _build_output_schema,
    required_output,
)
from pathway_agent.clinical_plan.agents.clinical_agent.parser import (
    _merge_non_regressive_schema_correction,
    _parse_contribution,
)
from pathway_agent.clinical_plan.agents.clinical_agent.prompt import SYSTEM_PROMPT
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    PATHWAY_PROMPT_PACKS,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    TreatmentActivityType,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    ensure_json_object,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import (
    LLMResponseError,
    SchemaValidationError,
)


class ClinicalAgent:
    """One dynamically configured registry clinical specialist."""

    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = staticmethod(required_output)
    PROMPT_VERSION = "clinical-agent-v7.0.0"

    def __init__(
        self,
        *,
        definition: ClinicalAgentDefinition,
        llm_client: LLMClient,
    ) -> None:
        self.definition = definition
        self.llm_client = llm_client

    def run(
        self,
        patient_state: PatientState,
        member: TeamMember,
        team: ClinicalAgentTeam,
        service_result: ServiceIdentificationResult,
        pathway_frame: ClinicalPathwayFrame,
        protocol_context: list[JsonDict] | None = None,
        audit_findings: list[JsonDict] | None = None,
        previous_contribution: SpecialistContribution | None = None,
    ) -> SpecialistContribution:
        service_by_id = {
            service.candidate_id: service
            for service in service_result.selected_services
        }
        assigned_services = [
            service_by_id[candidate_id] for candidate_id in member.service_candidate_ids
        ]
        service_names = [service.service_name for service in assigned_services]
        assigned_need_ids = list(member.owned_need_ids)
        need_by_id = pathway_frame.care_need_by_id()
        assigned_needs = {need_id: need_by_id[need_id] for need_id in assigned_need_ids}
        profile = specialty_profile(self.definition)
        pathway_pack = PATHWAY_PROMPT_PACKS.get(
            pathway_frame.primary_archetype,
            "Use the supplied phases and assigned care needs without inventing a fixed pathway.",
        )
        payload = {
            "stage": (
                "specialist_contribution_audit_correction"
                if audit_findings
                else "specialist_contribution"
            ),
            "patient_state": patient_state.to_dict(),
            "selected_agent": {
                **self.definition.to_dict(),
                "team_role": member.team_role.value,
                "rank": member.rank,
                "clinical_priority": member.clinical_priority,
                "participation_reason": member.participation_reason,
                "accountable_need_ids": member.accountable_need_ids,
            },
            "assigned_services": [service.to_dict() for service in assigned_services],
            "clinical_pathway_frame": pathway_frame.to_dict(),
            "assigned_care_needs": [need.to_dict() for need in assigned_needs.values()],
            "specialty_profile": profile,
            "pathway_prompt_pack": pathway_pack,
            "condition_context": list(patient_state.preliminary_diagnosis),
            "protocol_context": protocol_context or [],
            "other_mdt_members": [
                item.to_dict()
                for item in team.members
                if item.agent_id != member.agent_id
            ],
            "controlled_activity_types": [
                activity_type.value for activity_type in TreatmentActivityType
            ],
            "activity_detail_contracts": ACTIVITY_DETAIL_CONTRACTS,
            "required_output": required_output(member.agent_id, service_names),
            "audit_findings": audit_findings or [],
            "previous_contribution": (
                previous_contribution.to_dict() if previous_contribution else None
            ),
        }
        output_schema = _build_output_schema(
            agent_id=member.agent_id,
            service_names=service_names,
            assigned_needs=assigned_needs,
            known_need_ids=set(need_by_id),
            mandatory_domains=list(profile["mandatory_coverage_domains"]),
            allowed_activity_types=set(profile["allowed_activity_types"]),
            allowed_protocol_ids={
                str(item["protocol_id"]) for item in (protocol_context or [])
            },
            known_agent_ids=[item.agent_id for item in team.members],
        )
        composed_prompt = (
            SYSTEM_PROMPT
            + "\n\nPATHWAY PACK\n"
            + pathway_pack
            + "\n\nSPECIALTY PROFILE\n"
            + json.dumps(profile, ensure_ascii=False, sort_keys=True)
            + "\n\nCONDITION AND VERSIONED PROTOCOL PACK\n"
            + json.dumps(
                {
                    "conditions": list(patient_state.preliminary_diagnosis),
                    "protocol_context": protocol_context or [],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + (
                "\n\nAUDIT CORRECTION\nReturn one complete replacement contribution. "
                "Resolve only the supported structured findings and preserve valid prior work. "
                "For every finding care_need_id, include at least one activity compatible "
                "with that care need's expected_activity_types.\n"
                + json.dumps(audit_findings, ensure_ascii=False, sort_keys=True)
                if audit_findings
                else ""
            )
        )
        data = ensure_json_object(
            self.llm_client.complete_json(
                system_prompt=composed_prompt,
                user_payload=payload,
                output_schema=output_schema,
            ),
            "specialist_contribution",
        )
        parse_kwargs = {
            "member": member,
            "service_names": service_names,
            "assigned_need_ids": assigned_need_ids,
            "assigned_needs": assigned_needs,
            "known_need_ids": set(need_by_id),
            "allowed_protocol_ids": {
                str(item["protocol_id"]) for item in (protocol_context or [])
            },
            "mandatory_domains": list(profile["mandatory_coverage_domains"]),
            "allowed_activity_types": set(profile["allowed_activity_types"]),
        }
        try:
            return _parse_contribution(data, **parse_kwargs)
        except (LLMResponseError, SchemaValidationError) as first_error:
            correction_payload = {
                "stage": "specialist_contribution_correction",
                "patient_state": patient_state.to_dict(),
                "selected_agent": payload["selected_agent"],
                "assigned_services": payload["assigned_services"],
                "assigned_care_needs": payload["assigned_care_needs"],
                "specialty_profile": profile,
                "pathway_prompt_pack": pathway_pack,
                "condition_context": payload["condition_context"],
                "protocol_context": protocol_context or [],
                "controlled_activity_types": payload["controlled_activity_types"],
                "activity_detail_contracts": ACTIVITY_DETAIL_CONTRACTS,
                "required_output": payload["required_output"],
                "audit_findings": audit_findings or [],
                "previous_contribution": (
                    previous_contribution.to_dict() if previous_contribution else None
                ),
                "validation_error": str(first_error),
                "correction_instruction": (
                    "Regenerate one concise complete replacement contribution from the "
                    "authoritative inputs. Cover every assigned care need, correct the "
                    "validation error literally, use a positive integer sequence for every "
                    "activity, include a valid common activity_duration with a non-empty "
                    "resource-independent estimation_rationale for every activity, and "
                    "avoid repetitive activities."
                ),
            }
            corrected = ensure_json_object(
                self.llm_client.complete_json(
                    system_prompt=(
                        composed_prompt
                        + "\n\nThe previous contribution failed strict schema validation. "
                        "Correct it once using validation_error; do not add services or "
                        "unassigned care needs."
                    ),
                    user_payload=correction_payload,
                    output_schema=output_schema,
                ),
                "specialist_contribution_correction",
            )
            corrected = _merge_non_regressive_schema_correction(
                data,
                corrected,
                accountable_need_ids=set(member.accountable_need_ids),
            )
            try:
                return _parse_contribution(corrected, **parse_kwargs)
            except (LLMResponseError, SchemaValidationError) as final_error:
                raise LLMResponseError(
                    f"ClinicalAgent {member.agent_id} response remained invalid after "
                    f"one correction attempt: {final_error}"
                ) from final_error


__all__ = [
    "SYSTEM_PROMPT",
    "ClinicalAgent",
    "required_output",
]
