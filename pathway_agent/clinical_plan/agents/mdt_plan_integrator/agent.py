"""Executable MDT treatment-plan integrator Agent."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    SpecialistContribution,
)
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.output_schema import (
    REQUIRED_OUTPUT,
    _build_output_schema,
)
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.parser import (
    _dedupe,
    _narrative_items,
    _parse_conflicts,
    _parse_duplicates,
    _parse_treatment_paths,
    _path_referenced_activity_ids,
    _require_known_ids,
    _required_narrative_items,
    _required_text,
    _resource_requirements,
    _strings,
)
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.prompt import SYSTEM_PROMPT
from pathway_agent.clinical_plan.agents.mdt_plan_integrator.validators import (
    normalise_path_activation,
    validate_path_activation,
    validate_pathway_coverage,
)
from pathway_agent.clinical_plan.domain.audit import PathwayCoverageAuditResult
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    require_semantic_validation,
    validate_integrated_plan_semantics,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ActivityIntegrationStatus,
    ClinicalTreatmentPlan,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    complete_json_for_agent,
    ensure_json_object,
)
from pathway_agent.shared.validation import LLMResponseError


class MDTPlanIntegratorAgent:
    """Make final activity inclusion, duplicate, conflict, and narrative decisions."""

    AGENT_ID = "mdt_plan_integrator_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "route-aware-mdt-plan-integrator-v8.0.0"

    def __init__(self, *, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def run(
        self,
        patient_state: PatientState,
        service_result: ServiceIdentificationResult,
        team: ClinicalAgentTeam,
        contributions: list[SpecialistContribution],
        pathway_frame: ClinicalPathwayFrame,
        final_audit: PathwayCoverageAuditResult,
    ) -> ClinicalTreatmentPlan:
        candidates = [
            activity
            for contribution in contributions
            for activity in contribution.recommended_activities
        ]
        if not candidates:
            raise LLMResponseError(
                "MDTPlanIntegratorAgent requires candidate clinical activities"
            )
        candidate_by_id = {activity.activity_id: activity for activity in candidates}
        payload = {
            "stage": "mdt_plan_integration",
            "patient_state": patient_state.to_dict(),
            "clinical_pathway_frame": pathway_frame.to_dict(),
            "selected_services": service_result.to_dict(),
            "selected_team": team.to_dict(),
            "specialist_contributions": [
                contribution.to_dict() for contribution in contributions
            ],
            "candidate_activities": [activity.to_dict() for activity in candidates],
            "pathway_coverage_audit": final_audit.to_dict(),
            "required_output": REQUIRED_OUTPUT,
        }
        output_schema = _build_output_schema(
            candidate_activity_ids=list(candidate_by_id),
            selected_agent_ids=[member.agent_id for member in team.members],
        )
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=output_schema,
            ),
            "mdt_plan_integration",
        )
        included_ids = _strings(
            data.get("included_activity_ids"), "included_activity_ids"
        )
        included_ids = list(
            dict.fromkeys(
                [
                    *included_ids,
                    *_path_referenced_activity_ids(
                        data.get("treatment_paths"), candidate_by_id
                    ),
                ]
            )
        )
        if not included_ids:
            raise LLMResponseError(
                "MDTPlanIntegratorAgent must include at least one activity"
            )
        _require_known_ids(included_ids, candidate_by_id, "included_activity_ids")
        duplicates = _parse_duplicates(
            data.get("duplicate_activities"), candidate_by_id, set(included_ids)
        )
        duplicate_ids = {item.duplicate_activity_id for item in duplicates}
        conflicts = _parse_conflicts(data.get("conflict_summaries"), candidate_by_id)
        hard_blocked_ids = {
            activity_id
            for conflict in conflicts
            if conflict.hard_safety_block
            for activity_id in conflict.affected_activity_ids
        }
        included_ids = list(
            dict.fromkeys(
                [
                    *included_ids,
                    *candidate_by_id,
                ]
            )
        )
        excluded_ids = duplicate_ids | hard_blocked_ids
        included_ids = [
            activity_id
            for activity_id in included_ids
            if activity_id not in excluded_ids
        ]
        if not included_ids:
            raise LLMResponseError(
                "MDTPlanIntegratorAgent excluded every candidate activity"
            )
        treatment_paths = _parse_treatment_paths(
            data.get("treatment_paths"),
            candidate_by_id,
            set(included_ids),
            excluded_ids=excluded_ids,
        )
        activities = [candidate_by_id[activity_id] for activity_id in included_ids]
        validate_pathway_coverage(
            activities,
            pathway_frame,
            blocked_need_ids={
                candidate_by_id[activity_id].care_need_id
                for activity_id in hard_blocked_ids
            },
        )
        treatment_paths = normalise_path_activation(treatment_paths, activities)
        validate_path_activation(treatment_paths, activities)
        for activity in activities:
            activity.integration_status = (
                ActivityIntegrationStatus.INCLUDED_WITH_CLINICIAN_REVIEW
            )
        plan = ClinicalTreatmentPlan(
            case_id=patient_state.case_id,
            diagnosis_for_planning=list(patient_state.preliminary_diagnosis),
            patient_summary=_required_text(data, "patient_summary"),
            selected_services=[
                service.to_dict() for service in service_result.selected_services
            ],
            selected_agents=[member.to_dict() for member in team.members],
            mdt_summary=_required_text(data, "mdt_summary"),
            integrated_activities=activities,
            treatment_paths=treatment_paths,
            primary_treatment_plan=_required_narrative_items(
                data.get("primary_treatment_plan"),
                "primary_treatment_plan",
                set(included_ids),
                excluded_activity_ids=excluded_ids,
                fallback=[
                    {
                        "text": activity.activity_name,
                        "source_activity_ids": [activity.activity_id],
                    }
                    for activity in activities
                    if activity.activation_status == ActivityActivationStatus.ACTIVE
                    and activity.activity_id not in hard_blocked_ids
                ],
            ),
            monitoring_and_escalation=_narrative_items(
                data.get("monitoring_and_escalation"),
                "monitoring_and_escalation",
                set(included_ids),
                excluded_activity_ids=excluded_ids,
            ),
            post_treatment_or_follow_up_plan=_narrative_items(
                data.get("post_treatment_or_follow_up_plan"),
                "post_treatment_or_follow_up_plan",
                set(included_ids),
                excluded_activity_ids=excluded_ids,
            ),
            clinician_review_items=_dedupe(
                [
                    *_strings(
                        data.get("clinician_review_items"), "clinician_review_items"
                    ),
                    *final_audit.clinician_review_items,
                    *[
                        finding.required_correction
                        for finding in final_audit.findings
                        if finding.severity != "blocking"
                    ],
                ]
            ),
            clinical_requirements_for_next_layer=_resource_requirements(activities),
            activity_integration_decisions=[item.to_dict() for item in duplicates],
            conflict_summaries=[item.to_dict() for item in conflicts],
            hard_safety_blocks=[
                conflict.clinical_issue
                for conflict in conflicts
                if conflict.hard_safety_block
            ],
        )
        plan.validate()
        require_semantic_validation(
            validate_integrated_plan_semantics(
                pathway_frame,
                plan,
                candidate_activities=candidates,
            )
        )
        return plan


__all__ = ["SYSTEM_PROMPT", "MDTPlanIntegratorAgent"]
