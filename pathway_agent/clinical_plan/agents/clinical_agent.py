"""Generate one clinical-plan contribution for a selected MDT member."""

from __future__ import annotations

import json
from typing import Any

from pathway_agent.clinical_plan.agents.clinical_pathway_architect_agent import (
    PATHWAY_PROMPT_PACKS,
)
from pathway_agent.clinical_plan.agents.schemas import (
    CareNeedCoverage,
    CareNeedCoverageStatus,
    ClinicalAgentDefinition,
    ClinicalAgentTeam,
    SpecialistContribution,
    SpecialtyDomainCoverage,
    TeamMember,
)
from pathway_agent.clinical_plan.agents.specialty_profiles import specialty_profile
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    activity_covers_expected_type,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.domain.treatment.activity_builder import (
    activity_from_agent_output,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ActivityDecisionStatus,
    ActivityDurationStatus,
    TreatmentActivityType,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    StrictJSONSchema,
    ensure_json_object,
)
from pathway_agent.shared.llm.structured_outputs import (
    strict_schema_from_example,
    string_array_schema,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import (
    DRAFT_REQUIRES_CLINICIAN_VALIDATION,
    LLMResponseError,
    SchemaValidationError,
)

SYSTEM_PROMPT = """
You are a registry-defined ClinicalAgent contributing specialist judgment to an
NHS emergency or inpatient treatment plan.

Your task is to produce a complete SERVICE-SCOPED clinical contribution from the
patient's current state onward. You are not responsible for writing the whole
hospital pathway. Generate only activities that require the judgment, decision,
procedure, treatment, care delivery, monitoring or follow-up capability of your
assigned service.

Treat the following as hard boundaries:
1. patient_state is the source of truth for known diagnoses, completed assessments,
   completed investigations, current treatment, risks and patient circumstances.
2. selected_agent registry scope and assigned_services define what you may own.
3. other_mdt_members show which work should be coordinated with, rather than
   duplicated from, another service.
4. Do not invent diagnoses, disease severity, test results, treatment decisions,
   local protocols, allocated resources or completed actions.

selected_agent.accountable_need_ids identifies needs for which this agent is the
single accountable owner. Other assigned needs are legitimate contributing
responsibilities: generate only this service's professional component and make
the coordination boundary explicit rather than duplicating the accountable owner's
decision or activity.

You receive assigned_care_needs from an upstream pathway frame. Return exactly one
coverage_assessment record for every assigned need. Do not omit a need. activity_key
is only a response-local linkage aid: make it unique when supplied, but local code
will derive stable activity IDs and coverage from care_need_id if it is omitted.
Also return exactly one domain_coverage_assessment for every mandatory domain in
the supplied specialty_profile, including an explicit not_applicable or
information_missing decision when no activity is supported.

For each assigned care need listed in selected_agent.accountable_need_ids, generate
the clinically necessary activity or activities within that need's
expected_activity_types scope. This list is a controlled type boundary and planning
hint, not an instruction to manufacture one activity for every label. At least one
compatible activity must operationalise each active accountable need. Assessment,
discussion, preparation or consent do not replace a definitive treatment delivery
when the care need itself requires delivery. For a non-accountable contributing
assignment, generate only this service professional component; use
owned_by_other_service when there is no separate component instead of duplicating
the accountable activity.

ACTIVITY GENERATION RULES

Generate activities from the patient's current state forward. Each activity must:

- describe one clinically meaningful and accountable unit of work;
- reference one exact assigned care_need_id, its phase_id and treatment_option_id;
- begin with a concrete action rather than a vague label;
- have one clear responsible_agent_id and exact assigned service;
- state why it is needed for this patient;
- state its clinical timing or sequence;
- distinguish prerequisites from the activity itself;
- state observable completion_criteria;
- preserve the care need's domain_ids and state a stable semantic_scope_key,
  accountability_role and source_specificity;
- state relevant monitoring, follow-up and escalation criteria;
- identify patient or representative participation where applicable;
- state communication, shared-decision or consent requirements where applicable;
- state only capability and setting requirements for the next layer, not bookings,
  available capacity or allocated resources.

Do not split minor bedside steps into separate activities when they belong to one
clinical stage. Conversely, do not combine clinically distinct decision,
preparation, treatment execution, recovery and discharge stages into one activity
when they have different owners, timing or completion criteria.

A definitive procedure, treatment, anaesthetic, therapy or nursing intervention
must include an execution or delivery activity. Referral, discussion, preparation
or consent alone is not treatment delivery.

ACTIVITY DURATION

For every activity, return one common activity_duration object outside
activity_detail. Use your professional specialty knowledge and the supplied
patient context to give a reasonable rounded planning estimate under ideal
resource availability. Always include a non-empty estimation_rationale explaining
why the selected status, minutes per occurrence and occurrence count are clinically
appropriate. The rationale must remain clinical and resource-independent; do not
cite local capacity, queues, bookings, staffing availability or allocated assets.

Intrinsic activity duration means the active clinical execution time plus any
unavoidable technical processing intrinsic to that activity. Exclude booking,
queueing, transport, resource allocation or availability delays, capacity delays,
intervals between repeated occurrences, result-delivery waiting, and time belonging
to other separately modelled activities.

Set activity_duration.status to:
- estimated when a defensible duration per occurrence can be estimated;
- not_applicable when the activity has no meaningful intrinsic duration;
- unknown when intrinsic duration is meaningful but a defensible estimate cannot
  be made.

For estimated, minutes_per_occurrence must be a positive whole number. Use
occurrence_count=1 for a known single occurrence, a positive whole number for a
known fixed repetition count, or null for open-ended or genuinely unknown
repetition. For not_applicable, both numeric fields must be null. For unknown,
minutes_per_occurrence must be null and occurrence_count may be supplied only when
known. Use existing timing or typed frequency fields for intervals between
occurrences. Do not return a total duration or the string "N/A" in a numeric field.
For not_applicable or unknown, estimation_rationale must explain why intrinsic
execution duration has no meaningful value or cannot be defensibly estimated.

This is planning metadata, not a treatment order or a prescribed treatment-course
duration. Do not add these fields to activity_detail; its type-specific contracts
and the meaning of MonitoringDetail.duration remain unchanged.

INVESTIGATIONS

Do not regenerate investigations already completed in patient_state as future
tasks. You may generate:
- review and interpretation of existing results;
- action based on an existing result;
- an outstanding test supported by the current clinical state;
- repeat monitoring when clinically justified;
- a conditional investigation with an explicit activation trigger.

Distinguish ordering, performing, interpreting and acting on a result according
to professional ownership.

MEDICINES, FLUIDS AND OTHER SUPPORTIVE TREATMENT

When within your assigned needs and service scope, consider medicines reconciliation, allergies,
prescribing or treatment selection, administration, response monitoring and
transition communication. State therapeutic intent and clinically relevant
constraints. Do not invent an exact drug, dose, route, duration or local protocol
unless supplied by patient_state or required by the task context.

For fasting, perioperative or acutely unwell patients, consider whether hydration,
fluid balance, electrolytes, glucose, nutritional support or symptom control are
clinically relevant. Include them only when supported and within service scope.

TREATMENT OPTIONS AND DECISION STATUS

Preserve materially different supported treatment options with stable
option-specific treatment_option_id values. Use option_common only for activities
shared across options.

Every activity must state decision_status as one of:
- recommended;
- pending_responsible_clinician_confirmation;
- pending_patient_decision_or_consent;
- confirmed;
- not_applicable.

Do not present an agent recommendation as an already confirmed treatment decision.

CONDITIONAL SERVICES AND ACTIVITIES

If an assigned service is conditional:
- activities must have activation_status="conditional";
- activation_condition must restate the patient-specific trigger;
- do not present the activity as currently required;
- resource needs must also remain conditional.

For non-conditional activities, use activation_status="active" only when supported
by the current clinical state and decision status.

PATIENT PARTICIPATION

Describe patient_participation and communication_or_consent_requirements wherever
the patient or lawful representative has a role. Adapt communication, capacity,
consent, education and self-management to the individual patient. Do not assume
that consent is equivalent to obtaining a signature.

COORDINATION AND DUPLICATION

Do not generate another service's activity. Instead, record the dependency or
coordination need.

Activities from different services may contribute to the same clinical stage,
but avoid duplicating an activity when your service is only a participant rather
than the accountable clinical owner.

Use the activity_detail contract matching activity_type. Exact medicine, dose,
route, duration or fluid orders require an applicable versioned protocol reference;
otherwise state therapeutic intent/class and pending clinician confirmation.
For medication and fluid_nutrition details, order_specificity must be exactly
therapeutic_intent_or_class when protocol_reference_ids is empty, or exactly
exact_protocol_order when valid protocol_reference_ids are supplied.
Use generic detail for consent_and_capacity and shared_decision_making; their specific
participation and consent requirements belong in the common activity fields. Use
discharge_follow_up detail for discharge, follow-up, safety-netting and education work.

Return exactly one JSON object matching required_output. Set validation_status to
draft_requires_clinician_validation.
"""


ACTIVITY_DETAIL_CONTRACTS: JsonDict = {
    "investigation": {
        "detail_type": "investigation",
        "test_or_specimen": "",
        "urgency": "",
        "ordering_responsibility": "",
        "performance_responsibility": "",
        "interpretation_responsibility": "",
        "action_responsibility": "",
    },
    "medication": {
        "detail_type": "medication",
        "therapeutic_intent": "",
        "medicine_or_class": "",
        "prescribing_responsibility": "",
        "administration_responsibility": "",
        "timing_window": "",
        "adjustment_or_stop_rules": [],
        "order_specificity": "therapeutic_intent_or_class or exact_protocol_order",
        "protocol_reference_ids": [],
    },
    "monitoring": {
        "detail_type": "monitoring",
        "parameters": [],
        "frequency": "",
        "duration": "",
        "targets": [],
    },
    "procedure": {
        "detail_type": "procedure",
        "indication": "",
        "approach": "",
        "contingency_plan": [],
        "intraoperative_or_procedural_decisions": [],
        "specimen_disposition": [],
    },
    "nursing_care": {
        "detail_type": "nursing_care",
        "care_components": [],
        "frequency": "",
        "documentation_requirements": [],
        "handover_requirements": [],
    },
    "fluid_nutrition": {
        "detail_type": "fluid_nutrition",
        "indication": "",
        "strategy": "",
        "balance_or_nutrition_targets": [],
        "review_conditions": [],
        "order_specificity": "therapeutic_intent_or_class or exact_protocol_order",
        "protocol_reference_ids": [],
    },
    "discharge_follow_up": {
        "detail_type": "discharge_follow_up",
        "readiness_criteria": [],
        "education_items": [],
        "follow_up_actions": [],
        "safety_netting": [],
    },
    "generic": {
        "detail_type": "generic",
        "description": "",
        "delivery_requirements": [],
    },
}


def required_output(agent_id: str, service_names: list[str]) -> JsonDict:
    """Visible output contract for ClinicalAgent."""

    return {
        "specialist_summary": "concise specialty contribution",
        "clinical_reasoning": "patient-specific reasoning within registry scope",
        "recommended_activities": [
            {
                "activity_key": "optional unique key local to this response",
                "care_need_id": "exact assigned care need ID",
                "phase_id": "exact care need phase ID",
                "activity_name": "concrete clinical action",
                "activity_type": "one controlled_activity_type",
                "treatment_option_id": "option_common or a stable option-specific ID",
                "responsible_agent_id": agent_id,
                "responsible_service": "one exact assigned service name",
                "domain_ids": ["copied from the assigned care need"],
                "semantic_scope_key": "stable clinical scope used for duplicate review",
                "accountability_role": "decision, execution, interpretation, monitoring, education or coordination",
                "source_specificity": "patient_evidence, versioned_protocol, professional_standard or responsible_clinician_confirmation_required",
                "clinical_purpose": "",
                "clinical_rationale": "",
                "decision_status": "recommended",
                "activation_status": "active or conditional",
                "activation_condition": "",
                "sequence": 1,
                "timing": "clinical timing requirement",
                "activity_duration": {
                    "status": "estimated",
                    "minutes_per_occurrence": 30,
                    "occurrence_count": 1,
                    "estimation_rationale": (
                        "Patient- and specialty-specific rationale for the "
                        "resource-independent duration estimate"
                    ),
                },
                "clinical_setting_or_location_need": "clinical setting or capability",
                "patient_participation": [],
                "communication_or_consent_requirements": [],
                "prerequisites": [],
                "dependencies": [],
                "completion_criteria": [],
                "monitoring": [],
                "escalation_criteria": [],
                "evidence_references": [],
                "resource_needs_for_next_layer": [],
                "clinician_review_items": [],
                "activity_detail": {"detail_type": "matching typed detail"},
            }
        ],
        "coverage_assessment": [
            {
                "care_need_id": "exact assigned care need ID",
                "coverage_status": "included, already_completed, conditional, owned_by_other_service, information_missing or not_applicable",
                "activity_keys": [],
                "reason": "patient-specific coverage decision",
                "other_owner_agent_id": "",
                "other_owner_service": "",
            }
        ],
        "domain_coverage_assessment": [
            {
                "domain_id": "exact mandatory_coverage_domain from specialty_profile",
                "coverage_status": "included, already_completed, conditional, information_missing, not_applicable or owned_by_other_service",
                "activity_keys": [],
                "reason": "patient-specific domain coverage decision",
            }
        ],
        "risks_or_safety_points": [],
        "coordination_needs": [],
        "validation_status": DRAFT_REQUIRES_CLINICIAN_VALIDATION,
    }


def _build_output_schema(
    *,
    agent_id: str,
    service_names: list[str],
    assigned_needs: dict,
    known_need_ids: set[str],
    mandatory_domains: list[str],
    allowed_activity_types: set[str],
    allowed_protocol_ids: set[str],
    known_agent_ids: list[str],
) -> StrictJSONSchema:
    schema = strict_schema_from_example(required_output(agent_id, service_names))
    properties = schema["properties"]
    need_ids = list(assigned_needs)
    phase_ids = list(dict.fromkeys(need.phase_id for need in assigned_needs.values()))
    option_ids = list(
        dict.fromkeys(need.treatment_option_id for need in assigned_needs.values())
    )
    domain_ids = sorted(
        {domain_id for need in assigned_needs.values() for domain_id in need.domain_ids}
    )

    properties["recommended_activities"]["minItems"] = 1
    activity_properties = properties["recommended_activities"]["items"]["properties"]
    activity_properties["care_need_id"] = string_schema(
        "Exact assigned care-need ID",
        enum=need_ids,
    )
    activity_properties["phase_id"] = string_schema(
        "Exact phase ID from the assigned care need",
        enum=phase_ids,
    )
    activity_properties["activity_type"] = string_schema(
        "Controlled activity type within the specialty profile",
        enum=(
            sorted(allowed_activity_types)
            or [item.value for item in TreatmentActivityType]
        ),
    )
    activity_properties["treatment_option_id"] = string_schema(
        "Exact treatment option ID from the assigned care need",
        enum=option_ids,
    )
    activity_properties["responsible_agent_id"] = string_schema(
        "Exact selected agent ID",
        enum=[agent_id],
    )
    activity_properties["responsible_service"] = string_schema(
        "One exact assigned service name",
        enum=service_names,
    )
    activity_properties["domain_ids"] = string_array_schema(
        "Exact domains copied from the assigned care need",
        enum=domain_ids,
        min_items=1,
    )
    activity_properties["accountability_role"] = string_schema(
        enum=[
            "decision",
            "execution",
            "interpretation",
            "monitoring",
            "education",
            "coordination",
        ]
    )
    activity_properties["source_specificity"] = string_schema(
        enum=[
            "patient_evidence",
            "versioned_protocol",
            "professional_standard",
            "responsible_clinician_confirmation_required",
        ]
    )
    activity_properties["decision_status"] = string_schema(
        enum=[item.value for item in ActivityDecisionStatus]
    )
    activity_properties["activation_status"] = string_schema(
        enum=[item.value for item in ActivityActivationStatus]
    )
    activity_properties["sequence"] = {"type": "integer", "minimum": 1}
    activity_properties["dependencies"] = string_array_schema(
        "Exact care-need dependency IDs",
        enum=sorted(known_need_ids),
    )
    activity_properties["completion_criteria"]["minItems"] = 1
    activity_properties["activity_duration"] = _activity_duration_output_schema()
    activity_properties["activity_detail"] = _activity_detail_output_schema(
        allowed_protocol_ids
    )

    properties["coverage_assessment"]["minItems"] = 1
    coverage_properties = properties["coverage_assessment"]["items"]["properties"]
    coverage_properties["care_need_id"] = string_schema(
        "Exact assigned care-need ID",
        enum=need_ids,
    )
    coverage_properties["coverage_status"] = string_schema(
        enum=[item.value for item in CareNeedCoverageStatus]
    )
    coverage_properties["other_owner_agent_id"] = string_schema(
        enum=list(dict.fromkeys(["", *known_agent_ids]))
    )

    properties["domain_coverage_assessment"]["minItems"] = 1
    domain_properties = properties["domain_coverage_assessment"]["items"]["properties"]
    domain_properties["domain_id"] = string_schema(
        "Exact mandatory specialty domain",
        enum=mandatory_domains,
    )
    domain_properties["coverage_status"] = string_schema(
        enum=[
            "included",
            "already_completed",
            "conditional",
            "information_missing",
            "not_applicable",
            "owned_by_other_service",
        ]
    )
    properties["validation_status"] = string_schema(
        enum=[DRAFT_REQUIRES_CLINICIAN_VALIDATION]
    )
    return StrictJSONSchema(
        name="specialist_contribution",
        description="Strict output contract for one ClinicalAgent contribution",
        schema=schema,
    )


def _activity_detail_output_schema(
    allowed_protocol_ids: set[str],
) -> JsonDict:
    branches: list[JsonDict] = []
    for detail_type, example in ACTIVITY_DETAIL_CONTRACTS.items():
        branch = strict_schema_from_example(example)
        branch_properties = branch["properties"]
        branch_properties["detail_type"] = string_schema(enum=[detail_type])
        if "order_specificity" in branch_properties:
            branch_properties["order_specificity"] = string_schema(
                enum=(
                    ["therapeutic_intent_or_class", "exact_protocol_order"]
                    if allowed_protocol_ids
                    else ["therapeutic_intent_or_class"]
                )
            )
        if "protocol_reference_ids" in branch_properties:
            if allowed_protocol_ids:
                branch_properties["protocol_reference_ids"] = string_array_schema(
                    "Exact supplied protocol IDs",
                    enum=sorted(allowed_protocol_ids),
                )
            else:
                branch_properties["protocol_reference_ids"] = {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 0,
                }
        branches.append(branch)
    return {
        "description": "Typed detail matching the selected activity_type",
        "anyOf": branches,
    }


def _activity_duration_output_schema() -> JsonDict:
    branches: list[JsonDict] = []
    for status in ActivityDurationStatus:
        branch = strict_schema_from_example(
            {
                "status": status.value,
                "minutes_per_occurrence": None,
                "occurrence_count": None,
                "estimation_rationale": "Clinical, resource-independent rationale",
            }
        )
        branch_properties = branch["properties"]
        branch_properties["status"] = string_schema(enum=[status.value])
        if status == ActivityDurationStatus.ESTIMATED:
            branch_properties["minutes_per_occurrence"] = {
                "type": "integer",
                "minimum": 1,
            }
            branch_properties["occurrence_count"] = {
                "type": ["integer", "null"],
                "minimum": 1,
            }
        elif status == ActivityDurationStatus.UNKNOWN:
            branch_properties["occurrence_count"] = {
                "type": ["integer", "null"],
                "minimum": 1,
            }
        branches.append(branch)
    return {
        "description": "Resource-independent intrinsic activity duration",
        "anyOf": branches,
    }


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


def _merge_non_regressive_schema_correction(
    previous: JsonDict,
    corrected: JsonDict,
    *,
    accountable_need_ids: set[str],
) -> JsonDict:
    """Retain prior need-scoped work when a complete schema rewrite regresses.

    The first response may be structurally sound except for omitted accountable
    needs.  Asking for a complete replacement can fix those omissions while
    accidentally dropping different, already supplied needs.  Only raw
    activities for those newly regressed accountable needs are retained here;
    the normal parser still validates every clinical field and activity-type
    contract afterwards, so invalid clinical content is never made valid by the
    merge.
    """

    previous_activities = previous.get("recommended_activities")
    corrected_activities = corrected.get("recommended_activities")
    if not isinstance(previous_activities, list) or not isinstance(
        corrected_activities, list
    ):
        return corrected
    if any(
        not isinstance(item, dict)
        for item in [
            *previous_activities,
            *corrected_activities,
        ]
    ):
        return corrected

    previous_need_ids = {
        str(item.get("care_need_id") or "").strip() for item in previous_activities
    }
    corrected_need_ids = {
        str(item.get("care_need_id") or "").strip() for item in corrected_activities
    }
    regressed_need_ids = (accountable_need_ids & previous_need_ids) - corrected_need_ids
    if not regressed_need_ids:
        return corrected

    merged = dict(corrected)
    used_keys = {
        str(item.get("activity_key") or "").strip()
        for item in corrected_activities
        if str(item.get("activity_key") or "").strip()
    }
    key_remap: dict[str, str] = {}
    retained_activities: list[JsonDict] = []
    for item in previous_activities:
        need_id = str(item.get("care_need_id") or "").strip()
        if need_id not in regressed_need_ids:
            continue
        retained = dict(item)
        old_key = str(retained.get("activity_key") or "").strip()
        new_key = old_key
        if not new_key or new_key in used_keys:
            base = f"preserved_activity_{len(retained_activities) + 1}"
            new_key = base
            suffix = 2
            while new_key in used_keys:
                new_key = f"{base}_{suffix}"
                suffix += 1
        retained["activity_key"] = new_key
        retained["sequence"] = len(corrected_activities) + len(retained_activities) + 1
        used_keys.add(new_key)
        if old_key:
            key_remap[old_key] = new_key
        retained_activities.append(retained)
    merged["recommended_activities"] = [
        *corrected_activities,
        *retained_activities,
    ]

    previous_coverage = _raw_rows_by_id(
        previous.get("coverage_assessment"), "care_need_id"
    )
    corrected_coverage = corrected.get("coverage_assessment")
    if isinstance(corrected_coverage, list) and all(
        isinstance(item, dict) for item in corrected_coverage
    ):
        merged_coverage = []
        seen_need_ids: set[str] = set()
        for item in corrected_coverage:
            need_id = str(item.get("care_need_id") or "").strip()
            source = (
                previous_coverage.get(need_id, item)
                if need_id in regressed_need_ids
                else item
            )
            merged_coverage.append(_remap_raw_activity_keys(dict(source), key_remap))
            seen_need_ids.add(need_id)
        for need_id in sorted(regressed_need_ids - seen_need_ids):
            if need_id in previous_coverage:
                merged_coverage.append(
                    _remap_raw_activity_keys(
                        dict(previous_coverage[need_id]), key_remap
                    )
                )
        merged["coverage_assessment"] = merged_coverage

    previous_domains = _raw_rows_by_id(
        previous.get("domain_coverage_assessment"), "domain_id"
    )
    corrected_domains = corrected.get("domain_coverage_assessment")
    if isinstance(corrected_domains, list) and all(
        isinstance(item, dict) for item in corrected_domains
    ):
        merged_domains = []
        seen_domains: set[str] = set()
        retained_keys = set(key_remap.values())
        for item in corrected_domains:
            domain_id = str(item.get("domain_id") or "").strip()
            row = dict(item)
            previous_row = previous_domains.get(domain_id)
            if previous_row is not None:
                remapped_previous = _remap_raw_activity_keys(
                    dict(previous_row), key_remap
                )
                prior_keys = [
                    key
                    for key in remapped_previous.get("activity_keys", [])
                    if key in retained_keys
                ]
                if prior_keys:
                    row["activity_keys"] = list(
                        dict.fromkeys(
                            [
                                *(
                                    row.get("activity_keys", [])
                                    if isinstance(row.get("activity_keys"), list)
                                    else []
                                ),
                                *prior_keys,
                            ]
                        )
                    )
                    if str(row.get("coverage_status") or "").lower() not in {
                        "included",
                        "conditional",
                    }:
                        row["coverage_status"] = remapped_previous.get(
                            "coverage_status", "included"
                        )
                        row["reason"] = remapped_previous.get(
                            "reason", row.get("reason")
                        )
            merged_domains.append(row)
            seen_domains.add(domain_id)
        for domain_id in sorted(set(previous_domains) - seen_domains):
            merged_domains.append(
                _remap_raw_activity_keys(dict(previous_domains[domain_id]), key_remap)
            )
        merged["domain_coverage_assessment"] = merged_domains

    return merged


def _raw_rows_by_id(value: Any, field_name: str) -> dict[str, JsonDict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        return {}
    return {
        str(item.get(field_name) or "").strip(): item
        for item in value
        if str(item.get(field_name) or "").strip()
    }


def _remap_raw_activity_keys(
    row: JsonDict,
    key_remap: dict[str, str],
) -> JsonDict:
    keys = row.get("activity_keys")
    if isinstance(keys, list):
        row["activity_keys"] = [key_remap.get(str(key), str(key)) for key in keys]
    return row


def _parse_contribution(
    data: JsonDict,
    *,
    member: TeamMember,
    service_names: list[str],
    assigned_need_ids: list[str],
    assigned_needs: dict,
    known_need_ids: set[str],
    allowed_protocol_ids: set[str],
    mandatory_domains: list[str],
    allowed_activity_types: set[str],
) -> SpecialistContribution:
    proposals = data.get("recommended_activities")
    if not isinstance(proposals, list) or not proposals:
        raise LLMResponseError(
            f"ClinicalAgent {member.agent_id} must return recommended_activities"
        )
    if any(not isinstance(item, dict) for item in proposals):
        raise LLMResponseError(
            f"ClinicalAgent {member.agent_id} activities must be JSON objects"
        )
    activity_keys = _normalised_activity_keys(proposals, member.agent_id)
    activity_id_by_key = {
        key: f"{member.agent_id}:activity:{index}"
        for index, key in enumerate(activity_keys, start=1)
    }
    activities = []
    for position, (proposal, key) in enumerate(
        zip(proposals, activity_keys, strict=True),
        start=1,
    ):
        proposal = _normalise_activity_sequence(proposal, position)
        proposal = _normalise_activity_type_for_need(
            proposal,
            assigned_needs=assigned_needs,
            allowed_activity_types=allowed_activity_types,
        )
        activity = activity_from_agent_output(
            proposal,
            activity_id=activity_id_by_key[key],
            expected_agent_id=member.agent_id,
            allowed_services=set(service_names),
            assigned_needs=assigned_needs,
            allowed_protocol_ids=allowed_protocol_ids,
        )
        if (
            allowed_activity_types
            and activity.activity_type.value not in allowed_activity_types
        ):
            raise LLMResponseError(
                f"ClinicalAgent {member.agent_id} returned activity type "
                f"{activity.activity_type.value} outside its specialty profile; "
                f"allowed={sorted(allowed_activity_types)}"
            )
        activities.append(activity)
    _normalise_activity_dependencies(
        activities,
        known_need_ids=known_need_ids,
    )
    _validate_accountable_need_contracts(
        member,
        activities,
        assigned_needs=assigned_needs,
    )
    coverage = _parse_coverage(
        data.get("coverage_assessment"),
        assigned_need_ids=set(assigned_need_ids),
        activity_id_by_key=activity_id_by_key,
        activities=activities,
    )
    contribution = SpecialistContribution(
        agent_id=member.agent_id,
        team_role=member.team_role.value,
        service_names=service_names,
        specialist_summary=_required_text(data, "specialist_summary"),
        clinical_reasoning=_required_text(data, "clinical_reasoning"),
        recommended_activities=activities,
        coverage_assessment=coverage,
        domain_coverage_assessment=_parse_domain_coverage(
            data.get("domain_coverage_assessment"),
            mandatory_domains=set(mandatory_domains),
            activity_id_by_key=activity_id_by_key,
            activities=activities,
        ),
        risks_or_safety_points=_strings(
            data.get("risks_or_safety_points"), "risks_or_safety_points"
        ),
        coordination_needs=_strings(
            data.get("coordination_needs"), "coordination_needs"
        ),
        validation_status=_required_text(data, "validation_status"),
    )
    contribution.validate()
    return contribution


def _normalise_activity_sequence(data: JsonDict, position: int) -> JsonDict:
    """Repair only the positional index, never model-authored clinical content."""

    sequence = data.get("sequence")
    if isinstance(sequence, int) and not isinstance(sequence, bool) and sequence >= 1:
        return data
    return {**data, "sequence": position}


def _normalise_activity_dependencies(
    activities: list,
    *,
    known_need_ids: set[str],
) -> None:
    """Remove unresolved model labels without inventing care-need dependencies."""

    for activity in activities:
        unresolved = [
            dependency
            for dependency in activity.dependencies
            if dependency not in known_need_ids
        ]
        if not unresolved:
            continue
        activity.dependencies = [
            dependency
            for dependency in activity.dependencies
            if dependency in known_need_ids
        ]
        activity.clinician_review_items.append(
            "Parser removed unresolved care-need dependency labels; phase ordering "
            "remains authoritative: " + ", ".join(unresolved)
        )


def _validate_accountable_need_coverage(
    member: TeamMember,
    activities: list,
) -> None:
    """Fail into the existing correction pass when accountable work was omitted."""

    covered_need_ids = {activity.care_need_id for activity in activities}
    missing = sorted(set(member.accountable_need_ids) - covered_need_ids)
    if missing:
        raise LLMResponseError(
            f"ClinicalAgent {member.agent_id} omitted activities for accountable "
            f"care needs: {missing}"
        )


def _validate_accountable_need_contracts(
    member: TeamMember,
    activities: list,
    *,
    assigned_needs: dict,
) -> None:
    """Report every accountable-need defect in one bounded correction request."""

    errors: list[str] = []
    try:
        _validate_accountable_need_coverage(member, activities)
    except LLMResponseError as exc:
        errors.append(str(exc))
    try:
        _validate_accountable_need_activity_type_coverage(
            member,
            activities,
            assigned_needs=assigned_needs,
        )
    except LLMResponseError as exc:
        errors.append(str(exc))
    if errors:
        raise LLMResponseError(" | ".join(errors))


def _validate_accountable_need_activity_type_coverage(
    member: TeamMember,
    activities: list,
    *,
    assigned_needs: dict,
) -> None:
    """Reject semantically mismatched accountable work into the correction pass."""

    activities_by_need: dict[str, list] = {}
    for activity in activities:
        activities_by_need.setdefault(activity.care_need_id, []).append(activity)
    failures: list[str] = []
    for need_id in member.accountable_need_ids:
        need = assigned_needs[need_id]
        need_activities = activities_by_need.get(need_id, [])
        if not need_activities:
            continue
        if any(
            activity_covers_expected_type(expected_type, need_activities)
            for expected_type in need.expected_activity_types
        ):
            continue
        returned_types = sorted(
            {activity.activity_type.value for activity in need_activities}
        )
        failures.append(
            f"{need_id} expects one compatible type from "
            f"{sorted(need.expected_activity_types)}, returned {returned_types}"
        )
    if failures:
        raise LLMResponseError(
            f"ClinicalAgent {member.agent_id} activity types do not satisfy "
            "accountable care-need contracts: " + "; ".join(failures)
        )


def _parse_coverage(
    value: Any,
    *,
    assigned_need_ids: set[str],
    activity_id_by_key: dict[str, str],
    activities: list,
) -> list[CareNeedCoverage]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            "ClinicalAgent coverage_assessment must be an object array"
        )
    result: list[CareNeedCoverage] = []
    for item in value:
        need_id = _required_text(item, "care_need_id")
        try:
            status = CareNeedCoverageStatus(_required_text(item, "coverage_status"))
        except ValueError as exc:
            raise LLMResponseError("ClinicalAgent has invalid coverage_status") from exc
        keys = _strings(item.get("activity_keys"), "activity_keys")
        # activity_keys are an optional model-facing self-check. care_need_id is
        # authoritative, so stale or omitted local keys must not invalidate an
        # otherwise well-scoped clinical contribution.
        activity_ids = [
            activity_id_by_key[key] for key in keys if key in activity_id_by_key
        ]
        if status in {
            CareNeedCoverageStatus.INCLUDED,
            CareNeedCoverageStatus.CONDITIONAL,
        }:
            # The parsed activity's care_need_id is authoritative. Rebuild this
            # self-check linkage from all activities for the need so an LLM key
            # copied into the wrong coverage row cannot corrupt audit provenance.
            # This adds or changes no clinical activity.
            activity_ids = [
                activity.activity_id
                for activity in activities
                if activity.care_need_id == need_id
            ]
            if not activity_ids:
                status = CareNeedCoverageStatus.INFORMATION_MISSING
                item["reason"] = (
                    _required_text(item, "reason")
                    + " Parser found no valid linked activity and therefore did not "
                    "preserve an unsupported included/conditional claim."
                )
        else:
            activity_ids = []
        result.append(
            CareNeedCoverage(
                care_need_id=need_id,
                coverage_status=status,
                activity_ids=activity_ids,
                reason=_required_text(item, "reason"),
                other_owner_agent_id=str(
                    item.get("other_owner_agent_id") or ""
                ).strip(),
                other_owner_service=str(item.get("other_owner_service") or "").strip(),
            )
        )
    returned_need_ids = {item.care_need_id for item in result}
    extra_need_ids = returned_need_ids - assigned_need_ids
    if extra_need_ids:
        raise LLMResponseError(
            "ClinicalAgent coverage references unassigned care needs: "
            f"{sorted(extra_need_ids)}"
        )
    for need_id in sorted(assigned_need_ids - returned_need_ids):
        linked_ids = [
            activity.activity_id
            for activity in activities
            if activity.care_need_id == need_id
        ]
        if linked_ids:
            linked = [
                activity for activity in activities if activity.care_need_id == need_id
            ]
            status = (
                CareNeedCoverageStatus.CONDITIONAL
                if any(
                    activity.activation_status.value == "conditional"
                    for activity in linked
                )
                else CareNeedCoverageStatus.INCLUDED
            )
            reason = (
                "Parser rebuilt the omitted self-check row from authoritative "
                "activity care_need_id links; global audit must confirm adequacy."
            )
        else:
            status = CareNeedCoverageStatus.INFORMATION_MISSING
            reason = (
                "ClinicalAgent omitted this assigned-need coverage row and supplied "
                "no linked activity; preserved as information_missing for global audit."
            )
        result.append(
            CareNeedCoverage(
                care_need_id=need_id,
                coverage_status=status,
                activity_ids=linked_ids,
                reason=reason,
            )
        )
    return result


def _normalise_activity_type_for_need(
    proposal: JsonDict,
    *,
    assigned_needs: dict,
    allowed_activity_types: set[str],
) -> JsonDict:
    """Repair an out-of-profile type only when the care-need contract is unambiguous."""

    raw_type = str(proposal.get("activity_type") or "").strip().lower()
    if not allowed_activity_types or raw_type in allowed_activity_types:
        return proposal
    need_id = str(proposal.get("care_need_id") or "").strip()
    need = assigned_needs.get(need_id)
    if need is None:
        return proposal
    valid_expected_types = [
        activity_type
        for activity_type in need.expected_activity_types
        if activity_type in allowed_activity_types
    ]
    if len(valid_expected_types) != 1:
        return proposal
    normalised = dict(proposal)
    normalised["activity_type"] = valid_expected_types[0]
    review_items = _strings(
        normalised.get("clinician_review_items"),
        "clinician_review_items",
    )
    review_items.append(
        "Parser aligned the model's out-of-profile activity type "
        f"{raw_type or '<missing>'} to the care-need contract "
        f"{valid_expected_types[0]}; clinician review is required."
    )
    normalised["clinician_review_items"] = review_items
    return normalised


def _parse_domain_coverage(
    value: Any,
    *,
    mandatory_domains: set[str],
    activity_id_by_key: dict[str, str],
    activities: list,
) -> list[SpecialtyDomainCoverage]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            "ClinicalAgent domain_coverage_assessment must be an object array"
        )
    result: list[SpecialtyDomainCoverage] = []
    for item in value:
        keys = _strings(item.get("activity_keys"), "activity_keys")
        domain_id = _required_text(item, "domain_id")
        coverage_status = _required_text(item, "coverage_status").lower()
        reason = _required_text(item, "reason")
        activity_ids = [
            activity_id_by_key[key] for key in keys if key in activity_id_by_key
        ]
        if coverage_status not in {"included", "conditional"}:
            activity_ids = []
        if coverage_status in {"included", "conditional"} and not activity_ids:
            domain_roots = _domain_roots(domain_id)
            scored = []
            for activity in activities:
                searchable = " ".join(
                    [
                        *activity.domain_ids,
                        activity.activity_name,
                        activity.activity_type.value,
                        activity.semantic_scope_key,
                        activity.clinical_purpose,
                    ]
                )
                score = len(domain_roots.intersection(_domain_roots(searchable)))
                if score:
                    scored.append((score, activity.activity_id))
            if scored:
                best_score = max(score for score, _ in scored)
                activity_ids = [
                    activity_id for score, activity_id in scored if score == best_score
                ]
            elif len(activities) == 1:
                activity_ids = [activities[0].activity_id]
        if coverage_status in {"included", "conditional"} and not activity_ids:
            coverage_status = "information_missing"
            reason += (
                " Parser found no valid activity linked to this specialty domain "
                "and therefore did not preserve an unsupported coverage claim."
            )
        coverage = SpecialtyDomainCoverage(
            domain_id=domain_id,
            coverage_status=coverage_status,
            activity_ids=activity_ids,
            reason=reason,
        )
        coverage.validate()
        result.append(coverage)
    returned = [item.domain_id for item in result]
    if set(returned) != mandatory_domains or len(returned) != len(set(returned)):
        raise LLMResponseError(
            "ClinicalAgent domain coverage must represent every specialty mandatory domain: "
            f"missing={sorted(mandatory_domains - set(returned))}, "
            f"extra={sorted(set(returned) - mandatory_domains)}"
        )
    known_ids = {activity.activity_id for activity in activities}
    if any(set(item.activity_ids) - known_ids for item in result):
        raise LLMResponseError(
            "ClinicalAgent domain coverage references unknown activity"
        )
    return result


def _domain_roots(value: str) -> set[str]:
    words = "".join(
        character.lower() if character.isalnum() else " " for character in str(value)
    ).split()
    ignored = {"and", "care", "clinical", "the"}
    return {word[:5] for word in words if len(word) >= 4 and word not in ignored}


def _normalised_activity_keys(
    proposals: list[JsonDict],
    agent_id: str,
) -> list[str]:
    """Return unique local keys, generating only missing technical identifiers."""

    explicit = [
        str(item.get("activity_key") or "").strip()
        for item in proposals
        if str(item.get("activity_key") or "").strip()
    ]
    if len(explicit) != len(set(explicit)):
        raise LLMResponseError(f"ClinicalAgent {agent_id} has duplicate activity keys")
    reserved = set(explicit)
    used: set[str] = set()
    result: list[str] = []
    for index, item in enumerate(proposals, start=1):
        key = str(item.get("activity_key") or "").strip()
        if not key:
            base = f"generated_activity_{index}"
            key = base
            suffix = 2
            while key in reserved or key in used:
                key = f"{base}_{suffix}"
                suffix += 1
        used.add(key)
        result.append(key)
    return result


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(f"ClinicalAgent missing required field: {field}")
    return value


def _strings(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if not isinstance(value, list):
        raise LLMResponseError(f"ClinicalAgent {field} must be an array")
    return [str(item).strip() for item in value if str(item).strip()]


def _dedupe(values) -> list[str]:
    return list(
        dict.fromkeys(str(item).strip() for item in values if str(item).strip())
    )
