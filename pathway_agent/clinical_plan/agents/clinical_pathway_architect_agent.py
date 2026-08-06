"""Frame the clinical-plan episode before service-code selection."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

from pathway_agent.clinical_plan.agents.activity_scope import (
    OWNER_ACTIVITY_CONTRACTS,
    OWNER_FORBIDDEN_ACTIVITY_TYPES,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    require_semantic_validation,
    validate_pathway_frame_semantics,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeed,
    CareNeedRequiredness,
    ClinicalPathwayFrame,
    PathwayDisposition,
    PathwayDomainAssessment,
    PathwayDomainStatus,
    PathwayPhase,
    PathwayRoute,
    PathwayRouteStatus,
    PathwayRouteType,
    TreatmentOption,
)
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.treatment.schemas import TreatmentActivityType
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
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError

PATHWAY_PROMPT_PACKS: dict[str, str] = {
    "emergency_surgical": (
        "Check diagnostic certainty, treatment options, preoperative readiness, "
        "anaesthesia, perioperative medicines/fluids/symptom control, VTE assessment, "
        "procedure delivery, specimen handling, postoperative recovery and discharge."
    ),
    "acute_medical": (
        "Check diagnosis, acute treatment, medicines, physiological support, serial "
        "response monitoring, deterioration, functional recovery and transition."
    ),
    "critical_care": (
        "Check organ support, invasive/non-invasive monitoring, medicines, nursing, "
        "communication/representation, de-escalation and rehabilitation."
    ),
    "diagnostic_observation": (
        "Check outstanding diagnostics, observation targets, result interpretation, "
        "decision thresholds and conditional treatment branches."
    ),
    "ambulatory_treatment": (
        "Check treatment delivery, self-management, safety netting and timed review."
    ),
    "rehabilitation": (
        "Check functional assessment, therapy, equipment/support, goals and transition."
    ),
    "discharge_transition": (
        "Check readiness criteria, medicines communication, education, safety netting, "
        "community support and follow-up."
    ),
    "palliative_supportive": (
        "Check symptom control, goals/preferences, capacity/representation, family "
        "support, care setting and anticipatory planning."
    ),
}


PATHWAY_DOMAIN_PACKS: dict[str, list[str]] = {
    "emergency_surgical": [
        "diagnostic_certainty",
        "treatment_options",
        "preoperative_readiness",
        "anaesthesia_assessment",
        "anaesthesia_delivery",
        "perioperative_support",
        "vte_assessment",
        "procedure_delivery",
        "specimen_handling",
        "post_anaesthetic_recovery",
        "nursing_preparation",
        "nursing_medicines",
        "nursing_recovery",
        "postoperative_recovery",
        "patient_education_safety_net",
        "discharge_transition",
    ],
    "acute_medical": [
        "diagnostic_synthesis",
        "acute_treatment_delivery",
        "medicines_safety",
        "physiological_support",
        "response_monitoring",
        "deterioration_escalation",
        "functional_recovery",
        "discharge_transition",
    ],
    "critical_care": [
        "organ_support",
        "critical_monitoring",
        "critical_care_medicines",
        "critical_nursing",
        "communication_representation",
        "de_escalation",
        "rehabilitation_transition",
    ],
    "diagnostic_observation": [
        "outstanding_diagnostics",
        "observation_targets",
        "result_interpretation",
        "decision_thresholds",
        "conditional_treatment",
    ],
    "ambulatory_treatment": [
        "treatment_delivery",
        "response_review",
        "self_management",
        "safety_netting",
        "timed_follow_up",
    ],
    "rehabilitation": [
        "functional_assessment",
        "therapy_delivery",
        "equipment_support",
        "patient_goals",
        "rehabilitation_transition",
    ],
    "discharge_transition": [
        "readiness",
        "medicines_communication",
        "patient_education",
        "safety_netting",
        "community_support",
        "follow_up",
    ],
    "palliative_supportive": [
        "symptom_control",
        "goals_preferences",
        "capacity_representation",
        "family_support",
        "care_setting",
        "anticipatory_planning",
    ],
}


SYSTEM_PROMPT = """You are ClinicalPathwayArchitectAgent. Frame the clinically supported care episode
from the supplied patient_state's current assessment point onward. You must not select service codes.

Choose one primary_archetype and any composable secondary_modules using only exact pathway prompt-pack keys.
For every domain in every activated
pathway_domain_pack return one pathway_domain_assessment. Build ordered phases, supported treatment
options, explicit pathway_routes and atomic care_needs. A pathway route is one executable direction such
as operative treatment, non-operative treatment, inpatient care, diagnostic observation, scheduled
follow-up or discharge home. Separate treatment strategy from disposition when both matter. Mark the
currently selected route active and every patient-supported alternative conditional with its exact trigger.
Each route must reference its phases and all common or option-specific active care needs.

A care need describes a required capability or accountable clinical intent,
not a service code, booking or invented order. Mark each need required, conditional, completed,
not_applicable or information_missing. Conditional needs require a patient-specific activation condition.
Return phases in clinical order and number sequence with the exact consecutive integers 1..N.
Set requires_distinct_service only when a separate professional/service capability is genuinely needed;
do not merge work across professional boundaries merely because it occurs in one episode. In particular,
an operative inpatient route must separately represent surgical delivery, anaesthesia assessment/delivery/
recovery, perioperative or postoperative nursing preparation/monitoring/medicines administration,
specimen pathology when tissue is removed, and discharge education/safety-netting. Nursing bedside work
must not be assigned to the surgical or anaesthetic service.

Use preliminary diagnoses with their documented certainty. Do not convert suspected or preliminary findings
to confirmed diagnoses. Preserve meaningful alternatives and conditional branches. Include trigger evidence,
preferred owner type, dependencies, domain_ids, lifecycle_stage, expected_activity_types, an accountable
owner type and an observable completion expectation for every need. Use stable unique
IDs and option_common for shared work. Every retained treatment option must have at least one option-specific
care need; care for a pending alternative is conditional unless the patient-specific record makes it active.
Every expected_activity_types entry must be copied exactly from activity_type_taxonomy. Never invent a
free-text activity type. Documentation, handover and multidisciplinary communication are completion or
coordination requirements, not standalone activity types unless another taxonomy ID genuinely applies.
General Surgery may own non_pharmacological_treatment when it denotes a supported non-operative surgical
management component. Use surgery for operative delivery. Nursing must express its bedside component as
nursing_care, nursing_monitoring, medication_administration or another Nursing-owned taxonomy value; do
not move accountability for a medical or surgical treatment decision to Nursing merely to satisfy an
owner/activity contract. In particular, vte_prophylaxis represents the accountable VTE assessment and
prophylaxis decision under General Surgery; Nursing may separately own medication_administration of an
authorised prophylaxis order, but must not own vte_prophylaxis.
Explicitly inspect documented conditional investigation plans (for example imaging if the course becomes
atypical or response is poor) and represent them as conditional care needs with the documented trigger.
Consider the supplied pathway prompt packs and versioned protocol
context, but do not invent exact medicines, doses, fluids, tests or local policy. Return exactly one JSON
object matching required_output. This remains draft decision support requiring clinician validation."""


REQUIRED_OUTPUT: JsonDict = {
    "care_context": "emergency_inpatient, ambulatory, critical_care or other setting",
    "primary_archetype": "one pathway prompt-pack key",
    "secondary_modules": [],
    "treatment_options": [
        {
            "option_id": "stable option ID",
            "option_name": "supported option",
            "decision_status": "recommended, pending confirmation/decision, confirmed or not applicable",
            "indication_or_condition": "patient-specific use condition",
        }
    ],
    "pathway_routes": [
        {
            "route_id": "stable route ID",
            "route_name": "clinically recognisable route name",
            "route_type": (
                "operative, non_operative_treatment, inpatient_care, "
                "diagnostic_observation, scheduled_follow_up, discharge_home, "
                "critical_care, rehabilitation, supportive_care or other"
            ),
            "route_status": "active or conditional",
            "activation_condition": "required only for a conditional route",
            "disposition": (
                "admit_inpatient, observe, discharge_home, outpatient_follow_up, "
                "critical_care, transfer or not_applicable"
            ),
            "treatment_option_id": "exact option ID or option_common",
            "phase_ids": ["exact phase IDs"],
            "care_need_ids": ["all executable care needs for this route"],
        }
    ],
    "phases": [
        {
            "phase_id": "stable phase ID",
            "phase_name": "phase name",
            "sequence": 1,
            "entry_criteria": [],
            "exit_criteria": [],
            "timing": "clinical timing",
        }
    ],
    "pathway_domain_assessment": [
        {
            "domain_id": "exact domain from an activated pathway_domain_pack",
            "status": "included, completed, conditional, not_applicable or information_missing",
            "evidence_or_reason": "patient-specific evidence or explicit reason",
            "care_need_ids": [
                "exact care need IDs, empty only when no active need applies"
            ],
            "activation_condition": "required only for conditional status",
        }
    ],
    "care_needs": [
        {
            "need_id": "stable unique need ID",
            "phase_id": "exact phase ID",
            "capability_type": "clinical capability",
            "clinical_intent": "patient-specific intent",
            "requiredness": "required",
            "activation_condition": "",
            "trigger_evidence": "patient-state evidence",
            "preferred_owner_type": "professional/service capability",
            "requires_distinct_service": True,
            "treatment_option_id": "option_common",
            "dependencies": [],
            "completion_expectation": "observable completion expectation",
            "domain_ids": ["exact pathway domain IDs"],
            "lifecycle_stage": "assessment, preparation, delivery, monitoring, recovery or transition",
            "expected_activity_types": ["one or more controlled activity type values"],
            "accountable_owner_type": "single accountable professional/service capability",
        }
    ],
    "missing_information": [],
    "clinician_review_items": [],
}


def _build_output_schema() -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    properties["care_context"] = string_schema(
        "Care setting for the framed episode",
        enum=["emergency_inpatient", "ambulatory", "critical_care", "other"],
    )
    pack_ids = list(PATHWAY_DOMAIN_PACKS)
    properties["primary_archetype"] = string_schema(
        "Primary pathway prompt-pack key",
        enum=pack_ids,
    )
    properties["secondary_modules"] = string_array_schema(
        "Additional pathway prompt-pack keys",
        enum=pack_ids,
    )

    option_properties = properties["treatment_options"]["items"]["properties"]
    option_properties["decision_status"] = string_schema(
        enum=[
            "recommended",
            "pending confirmation/decision",
            "confirmed",
            "not applicable",
        ]
    )
    route_properties = properties["pathway_routes"]["items"]["properties"]
    route_properties["route_type"] = string_schema(
        enum=[item.value for item in PathwayRouteType]
    )
    route_properties["route_status"] = string_schema(
        enum=[item.value for item in PathwayRouteStatus]
    )
    route_properties["disposition"] = string_schema(
        enum=[item.value for item in PathwayDisposition]
    )
    route_properties["phase_ids"]["minItems"] = 1
    route_properties["care_need_ids"]["minItems"] = 1
    properties["pathway_routes"]["minItems"] = 1

    phase_properties = properties["phases"]["items"]["properties"]
    phase_properties["sequence"] = {"type": "integer", "minimum": 1}
    properties["phases"]["minItems"] = 1

    domain_properties = properties["pathway_domain_assessment"]["items"]["properties"]
    domain_properties["domain_id"] = string_schema(
        "Exact domain from an activated pathway pack",
        enum=sorted(
            {domain for values in PATHWAY_DOMAIN_PACKS.values() for domain in values}
        ),
    )
    domain_properties["status"] = string_schema(
        enum=[item.value for item in PathwayDomainStatus]
    )
    properties["pathway_domain_assessment"]["minItems"] = 1

    need_properties = properties["care_needs"]["items"]["properties"]
    need_properties["requiredness"] = string_schema(
        enum=[item.value for item in CareNeedRequiredness]
    )
    need_properties["lifecycle_stage"] = string_schema(
        enum=[
            "assessment",
            "preparation",
            "delivery",
            "monitoring",
            "recovery",
            "transition",
        ]
    )
    need_properties["domain_ids"] = string_array_schema(
        "Exact activated pathway domain IDs",
        enum=sorted(
            {domain for values in PATHWAY_DOMAIN_PACKS.values() for domain in values}
        ),
        min_items=1,
    )
    need_properties["expected_activity_types"] = string_array_schema(
        "Controlled activity type values",
        enum=[item.value for item in TreatmentActivityType],
        min_items=1,
    )
    properties["care_needs"]["minItems"] = 1
    return StrictJSONSchema(
        name="clinical_pathway_frame",
        description="Strict output contract for ClinicalPathwayArchitectAgent",
        schema=schema,
    )


OUTPUT_SCHEMA = _build_output_schema()


class ClinicalPathwayArchitectAgent:
    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "clinical-pathway-architect-v7.0.0"

    def __init__(self, *, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def run(
        self,
        patient_state: PatientState,
        *,
        protocol_context: list[JsonDict] | None = None,
    ) -> ClinicalPathwayFrame:
        payload = self._payload(
            stage="clinical_pathway_architecture",
            patient_state=patient_state,
            protocol_context=protocol_context or [],
        )
        data = ensure_json_object(
            self.llm_client.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=OUTPUT_SCHEMA,
            ),
            "clinical_pathway_architecture",
        )
        try:
            return _parse_frame(patient_state.case_id, data, protocol_context or [])
        except (LLMResponseError, SchemaValidationError) as first_error:
            correction_payload = {
                **payload,
                "stage": "clinical_pathway_architecture_schema_correction",
                "previous_response": data,
                "validation_error": str(first_error),
                "correction_instruction": (
                    "Return one complete replacement frame. Correct the validation "
                    "error literally; ensure each retained option has option-specific "
                    "care needs and preserve documented conditional investigations."
                ),
            }
            corrected = ensure_json_object(
                self.llm_client.complete_json(
                    system_prompt=(
                        SYSTEM_PROMPT
                        + "\n\nThe previous frame failed strict schema validation. "
                        "Return one corrected complete frame only."
                    ),
                    user_payload=correction_payload,
                    output_schema=OUTPUT_SCHEMA,
                ),
                "clinical_pathway_architecture_schema_correction",
            )
            try:
                return _parse_frame(
                    patient_state.case_id, corrected, protocol_context or []
                )
            except (LLMResponseError, SchemaValidationError) as final_error:
                raise LLMResponseError(
                    "ClinicalPathwayArchitectAgent response remained invalid after "
                    f"one correction attempt: {final_error}"
                ) from final_error

    def correct(
        self,
        patient_state: PatientState,
        previous_frame: ClinicalPathwayFrame,
        review: Any,
        *,
        protocol_context: list[JsonDict] | None = None,
    ) -> ClinicalPathwayFrame:
        payload = self._payload(
            stage="clinical_pathway_architecture_correction",
            patient_state=patient_state,
            protocol_context=protocol_context or [],
        )
        payload.update(
            {
                "previous_pathway_frame": previous_frame.to_dict(),
                "coverage_review": review.to_dict(),
                "correction_instruction": (
                    "Return one complete replacement frame. Correct clinically supported "
                    "omissions or overreach without deleting valid needs."
                ),
            }
        )
        data = ensure_json_object(
            self.llm_client.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=OUTPUT_SCHEMA,
            ),
            "clinical_pathway_architecture_correction",
        )
        return _parse_frame(patient_state.case_id, data, protocol_context or [])

    @staticmethod
    def _payload(
        *,
        stage: str,
        patient_state: PatientState,
        protocol_context: list[JsonDict],
    ) -> JsonDict:
        return {
            "stage": stage,
            "patient_state": patient_state.to_dict(),
            "pathway_prompt_packs": PATHWAY_PROMPT_PACKS,
            "pathway_domain_packs": PATHWAY_DOMAIN_PACKS,
            "activity_type_taxonomy": [item.value for item in TreatmentActivityType],
            "owner_activity_contracts": OWNER_ACTIVITY_CONTRACTS,
            "owner_forbidden_activity_types": OWNER_FORBIDDEN_ACTIVITY_TYPES,
            "prompt_pack_versions": ["clinical_pathway_archetypes_v1"],
            "protocol_context": protocol_context,
            "required_output": REQUIRED_OUTPUT,
        }


def _parse_frame(
    case_id: str,
    data: JsonDict,
    protocol_context: list[JsonDict],
) -> ClinicalPathwayFrame:
    primary_archetype = _required_text(data, "primary_archetype")
    secondary_modules = _strings(data.get("secondary_modules"), "secondary_modules")
    unknown_packs = {
        primary_archetype,
        *secondary_modules,
    } - set(PATHWAY_DOMAIN_PACKS)
    if unknown_packs:
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent returned unknown pathway packs: {sorted(unknown_packs)}"
        )
    options = _object_list(data.get("treatment_options"), "treatment_options")
    phases = _object_list(data.get("phases"), "phases")
    needs = _object_list(data.get("care_needs"), "care_needs")
    parsed_phases = [
        PathwayPhase(
            phase_id=_required_text(item, "phase_id"),
            phase_name=_required_text(item, "phase_name"),
            sequence=_positive_int(item, "sequence"),
            entry_criteria=_strings(item.get("entry_criteria"), "entry_criteria"),
            exit_criteria=_strings(item.get("exit_criteria"), "exit_criteria"),
            timing=_required_text(item, "timing"),
        )
        for item in phases
    ]
    parsed_options = [
        TreatmentOption(
            option_id=_required_text(item, "option_id"),
            option_name=_required_text(item, "option_name"),
            decision_status=_required_text(item, "decision_status"),
            indication_or_condition=_required_text(item, "indication_or_condition"),
        )
        for item in options
    ]
    parsed_needs = [_parse_need(item) for item in needs]
    materialised_phase_ids = _materialise_referenced_phases(
        parsed_phases,
        parsed_needs,
    )
    # Phase sequence is presentation/order metadata. Models sometimes return a
    # clinically ordered list with gaps (for example 1, 2, 4) or repeated
    # numbers. Preserve every phase and its stable ID, sort by the supplied
    # order (with response order as the tie-breaker), then canonicalise to 1..N.
    # References and clinical content use phase_id and therefore remain intact.
    parsed_phases = sorted(
        enumerate(parsed_phases), key=lambda pair: (pair[1].sequence, pair[0])
    )
    canonical_phases = [
        PathwayPhase(
            phase_id=phase.phase_id,
            phase_name=phase.phase_name,
            sequence=index,
            entry_criteria=phase.entry_criteria,
            exit_criteria=phase.exit_criteria,
            timing=phase.timing,
        )
        for index, (_, phase) in enumerate(parsed_phases, start=1)
    ]
    care_context = _required_text(data, "care_context")
    route_data = data.get("pathway_routes")
    parsed_routes = (
        [_parse_route(item) for item in _object_list(route_data, "pathway_routes")]
        if route_data is not None
        else _derive_pathway_routes(
            options=parsed_options,
            phases=canonical_phases,
            needs=parsed_needs,
            care_context=care_context,
            primary_archetype=primary_archetype,
        )
    )
    frame = ClinicalPathwayFrame(
        case_id=case_id,
        care_context=care_context,
        primary_archetype=primary_archetype,
        secondary_modules=secondary_modules,
        treatment_options=parsed_options,
        phases=canonical_phases,
        care_needs=parsed_needs,
        pathway_routes=parsed_routes,
        pathway_domain_assessment=[
            _parse_domain_assessment(item)
            for item in _object_list(
                data.get("pathway_domain_assessment"),
                "pathway_domain_assessment",
            )
        ],
        missing_information=_strings(
            data.get("missing_information"), "missing_information"
        ),
        clinician_review_items=_strings(
            data.get("clinician_review_items"), "clinician_review_items"
        ),
        prompt_pack_versions=["clinical_pathway_archetypes_v1"],
        protocol_references=[dict(item) for item in protocol_context],
    )
    if materialised_phase_ids:
        frame.clinician_review_items.append(
            "Parser materialised phase placeholders referenced by care needs but "
            "omitted from the phase array; timing requires clinician confirmation: "
            + ", ".join(materialised_phase_ids)
        )
    _normalise_need_dependencies(frame)
    _normalise_required_need_activation(frame)
    _normalise_treatment_option_activation(frame)
    split_need_parent_ids = _split_cross_boundary_activity_ownership(frame)
    _apply_pathway_pack_defaults(frame)
    _restore_split_need_contract(frame, split_need_parent_ids)
    _materialise_referenced_pack_domains(frame)
    _normalise_inactive_unlinked_options(frame)
    _synchronise_pathway_routes(frame)
    _normalise_duplicate_pathway_route_ids(frame)
    _normalise_domain_need_links(frame)
    _normalise_domain_statuses(frame)
    _validate_owner_activity_contracts(frame)
    frame.validate()
    _validate_domain_pack_coverage(frame)
    _validate_pathway_pack_coverage(frame)
    require_semantic_validation(validate_pathway_frame_semantics(frame))
    return frame


def _materialise_referenced_phases(
    phases: list[PathwayPhase],
    needs: list[CareNeed],
) -> list[str]:
    """Preserve exact need-to-phase references when the phase row was omitted."""

    known_phase_ids = {phase.phase_id for phase in phases}
    missing_phase_ids = list(
        dict.fromkeys(
            need.phase_id for need in needs if need.phase_id not in known_phase_ids
        )
    )
    fallback_sequence = max((phase.sequence for phase in phases), default=0) + 1
    for offset, phase_id in enumerate(missing_phase_ids):
        parts = phase_id.split("_")
        sequence_hint = (
            int(parts[1])
            if len(parts) > 1 and parts[0].casefold() == "phase" and parts[1].isdigit()
            else fallback_sequence + offset
        )
        phases.append(
            PathwayPhase(
                phase_id=phase_id,
                phase_name=phase_id.replace("_", " ").strip().title(),
                sequence=max(1, sequence_hint),
                entry_criteria=[],
                exit_criteria=[],
                timing="Timing requires clinician confirmation",
            )
        )
    return missing_phase_ids


def _normalise_need_dependencies(frame: ClinicalPathwayFrame) -> None:
    """Keep exact need-ID links and deterministically break model-created cycles."""

    known_need_ids = {need.need_id for need in frame.care_needs}
    unresolved: list[str] = []
    for need in frame.care_needs:
        retained: list[str] = []
        for dependency in need.dependencies:
            if dependency not in known_need_ids:
                unresolved.append(f"{need.need_id}->{dependency}")
            elif dependency not in retained:
                retained.append(dependency)
        need.dependencies = retained
    if unresolved:
        frame.clinician_review_items.append(
            "Parser removed unresolved care-need dependency labels; phase ordering "
            "remains authoritative: " + ", ".join(unresolved)
        )

    need_by_id = frame.care_need_by_id()
    phase_sequence = {phase.phase_id: phase.sequence for phase in frame.phases}
    need_order = {need.need_id: index for index, need in enumerate(frame.care_needs)}
    removed_cycles: list[str] = []
    while cycle := _need_dependency_cycle(frame):
        cycle_edges = list(pairwise(cycle))

        def order_delta(edge: tuple[str, str]) -> tuple[int, int, str, str]:
            source_id, dependency_id = edge
            source = need_by_id[source_id]
            dependency = need_by_id[dependency_id]
            return (
                phase_sequence.get(dependency.phase_id, 0)
                - phase_sequence.get(source.phase_id, 0),
                need_order[dependency_id] - need_order[source_id],
                source_id,
                dependency_id,
            )

        # Every directed cycle contains an edge pointing forward in a stable total
        # order. Prefer removing the strongest phase/order violation so genuine
        # prerequisite edges that point backwards are retained.
        source_id, dependency_id = max(cycle_edges, key=order_delta)
        need_by_id[source_id].dependencies.remove(dependency_id)
        removed_cycles.append(f"{source_id}->{dependency_id}")
    if removed_cycles:
        frame.clinician_review_items.append(
            "Parser removed cyclic care-need dependency edges; canonical phase and "
            "response ordering remain authoritative: " + ", ".join(removed_cycles)
        )


def _need_dependency_cycle(frame: ClinicalPathwayFrame) -> list[str]:
    graph = {need.need_id: need.dependencies for need in frame.care_needs}
    visited: set[str] = set()
    active: set[str] = set()
    trail: list[str] = []

    def visit(need_id: str) -> list[str]:
        if need_id in active:
            return [*trail[trail.index(need_id) :], need_id]
        if need_id in visited:
            return []
        active.add(need_id)
        trail.append(need_id)
        for dependency_id in graph.get(need_id, []):
            cycle = visit(dependency_id)
            if cycle:
                return cycle
        trail.pop()
        active.remove(need_id)
        visited.add(need_id)
        return []

    for need_id in graph:
        cycle = visit(need_id)
        if cycle:
            return cycle
    return []


def _normalise_required_need_activation(frame: ClinicalPathwayFrame) -> None:
    """Canonicalise the unambiguous required/active state combination."""

    normalised: list[str] = []
    for need in frame.care_needs:
        if (
            need.requiredness == CareNeedRequiredness.REQUIRED
            and need.activation_condition
        ):
            normalised.append(f"{need.need_id}: {need.activation_condition}")
            need.activation_condition = ""
    if normalised:
        frame.clinician_review_items.append(
            "Parser cleared activation_condition from required care needs because "
            "required denotes an active need; original text retained here: "
            + "; ".join(normalised)
        )


def _normalise_treatment_option_activation(frame: ClinicalPathwayFrame) -> None:
    """Keep option-specific work conditional until that option is selected."""

    active_statuses = {"active", "confirmed", "recommended", "selected"}
    option_by_id = {option.option_id: option for option in frame.treatment_options}
    normalised: list[str] = []
    for need in frame.care_needs:
        option = option_by_id.get(need.treatment_option_id)
        if (
            option is None
            or option.decision_status.strip().casefold() in active_statuses
            or need.requiredness != CareNeedRequiredness.REQUIRED
        ):
            continue
        need.requiredness = CareNeedRequiredness.CONDITIONAL
        need.activation_condition = option.indication_or_condition
        normalised.append(need.need_id)
    if normalised:
        frame.clinician_review_items.append(
            "Parser kept work for unselected treatment options conditional: "
            + ", ".join(normalised)
        )


def _split_cross_boundary_activity_ownership(
    frame: ClinicalPathwayFrame,
) -> dict[str, str]:
    """Split common prescribing/administration ownership errors deterministically."""

    if frame.primary_archetype != "emergency_surgical":
        return {}
    transfer_rules = {
        ("general surgery", "medication_administration"): "Nursing",
        ("general surgery", "anaesthesia"): "Anaesthetics",
        ("general surgery", "laboratory_test"): "General Pathology",
        ("general surgery", "diagnostic_imaging"): "Radiology",
        ("anaesthetics", "medication_administration"): "Nursing",
        ("nursing", "medication_prescription"): "General Surgery",
        ("nursing", "vte_prophylaxis"): "General Surgery",
        ("nursing", "laboratory_test"): "General Pathology",
        ("nursing", "anaesthesia"): "Anaesthetics",
        ("nursing", "surgery"): "General Surgery",
    }
    additions: list[CareNeed] = []
    split_need_parent_ids: dict[str, str] = {}
    review_items: list[str] = []
    for need in list(frame.care_needs):
        grouped: dict[str, list[str]] = {}
        owner_key = need.accountable_owner_type.strip().casefold()
        for activity_type in list(need.expected_activity_types):
            target_owner = transfer_rules.get((owner_key, activity_type))
            if target_owner is not None:
                grouped.setdefault(target_owner, []).append(activity_type)
        for target_owner, activity_types in grouped.items():
            remaining = [
                item
                for item in need.expected_activity_types
                if item not in activity_types
            ]
            if not remaining:
                need.preferred_owner_type = target_owner
                need.accountable_owner_type = target_owner
                need.requires_distinct_service = True
                review_items.append(
                    f"{need.need_id}: {', '.join(activity_types)} -> {target_owner}"
                )
                continue
            need.expected_activity_types = remaining
            child_need_id = _unique_need_id(
                frame,
                f"{need.need_id}_{target_owner.casefold().replace(' ', '_')}",
            )
            additions.append(
                CareNeed(
                    need_id=child_need_id,
                    phase_id=need.phase_id,
                    capability_type=(
                        f"{target_owner} professional component of "
                        f"{need.capability_type}"
                    ),
                    clinical_intent=(
                        f"Provide the {target_owner} component required for: "
                        f"{need.clinical_intent}"
                    ),
                    requiredness=need.requiredness,
                    activation_condition=need.activation_condition,
                    trigger_evidence=need.trigger_evidence,
                    preferred_owner_type=target_owner,
                    requires_distinct_service=True,
                    treatment_option_id=need.treatment_option_id,
                    dependencies=list(need.dependencies),
                    completion_expectation=(
                        f"The {target_owner} component is completed and documented: "
                        f"{need.completion_expectation}"
                    ),
                    domain_ids=list(need.domain_ids),
                    lifecycle_stage=need.lifecycle_stage,
                    expected_activity_types=activity_types,
                    accountable_owner_type=target_owner,
                )
            )
            split_need_parent_ids[child_need_id] = need.need_id
            review_items.append(
                f"{need.need_id}: {', '.join(activity_types)} split to {target_owner}"
            )
    frame.care_needs.extend(additions)
    frame.split_need_parent_ids.update(split_need_parent_ids)
    if review_items:
        frame.clinician_review_items.append(
            "Parser split cross-boundary activity ownership: " + "; ".join(review_items)
        )
    return split_need_parent_ids


def _restore_split_need_contract(
    frame: ClinicalPathwayFrame,
    split_need_parent_ids: dict[str, str],
) -> None:
    """Restore branch guards after pathway packs enrich split child needs.

    Pack defaults may make genuine perioperative nursing capabilities active.
    They must never promote a child that was split from a conditional clinical
    need, so the reviewed parent branch contract is reapplied verbatim.
    """

    need_by_id = frame.care_need_by_id()
    for child_need_id, parent_need_id in split_need_parent_ids.items():
        child = need_by_id[child_need_id]
        parent = need_by_id[parent_need_id]
        child.requiredness = parent.requiredness
        child.activation_condition = parent.activation_condition
        child.treatment_option_id = parent.treatment_option_id


def _normalise_domain_need_links(frame: ClinicalPathwayFrame) -> None:
    """Rebuild the reverse domain links from authoritative care-need domain IDs."""

    needs_by_domain: dict[str, list[str]] = {
        assessment.domain_id: [] for assessment in frame.pathway_domain_assessment
    }
    for need in frame.care_needs:
        for domain_id in need.domain_ids:
            if domain_id in needs_by_domain:
                needs_by_domain[domain_id].append(need.need_id)
    for assessment in frame.pathway_domain_assessment:
        assessment.care_need_ids = list(
            dict.fromkeys(needs_by_domain[assessment.domain_id])
        )


def _normalise_domain_statuses(frame: ClinicalPathwayFrame) -> None:
    """Synchronise domain status metadata with its authoritative linked needs."""

    need_by_id = frame.care_need_by_id()
    for assessment in frame.pathway_domain_assessment:
        linked_needs = [
            need_by_id[need_id]
            for need_id in assessment.care_need_ids
            if need_id in need_by_id
        ]
        if any(
            need.requiredness == CareNeedRequiredness.REQUIRED for need in linked_needs
        ):
            assessment.status = PathwayDomainStatus.INCLUDED
            assessment.activation_condition = ""
            continue
        conditional_needs = [
            need
            for need in linked_needs
            if need.requiredness == CareNeedRequiredness.CONDITIONAL
        ]
        if conditional_needs:
            assessment.status = PathwayDomainStatus.CONDITIONAL
            conditions = list(
                dict.fromkeys(
                    need.activation_condition
                    for need in conditional_needs
                    if need.activation_condition
                )
            )
            assessment.activation_condition = " OR ".join(conditions)
            continue
        if (
            assessment.status == PathwayDomainStatus.CONDITIONAL
            and not assessment.activation_condition
        ):
            assessment.status = PathwayDomainStatus.INFORMATION_MISSING
            assessment.evidence_or_reason += (
                " No linked conditional care need supplied an activation condition."
            )


def _materialise_referenced_pack_domains(frame: ClinicalPathwayFrame) -> None:
    """Repair a missing assessment when an explicit care need cites the domain.

    The model occasionally emits the clinically meaningful care need but omits the
    reverse domain-assessment row.  Rebuilding that row is a structural repair based
    on explicit model evidence; it does not infer a new need. Pathway packs define
    mandatory domains but are intentionally extensible, so a patient-supported
    rehabilitation or other additional domain is legal when an atomic care need
    explicitly references it. Pack domains with no care-need or assessment evidence
    still reach the correction flow.
    """

    assessed = {item.domain_id for item in frame.pathway_domain_assessment}
    needs_by_domain: dict[str, list[CareNeed]] = {}
    for need in frame.care_needs:
        for domain_id in need.domain_ids:
            if domain_id not in assessed:
                needs_by_domain.setdefault(domain_id, []).append(need)

    status_priority = {
        CareNeedRequiredness.REQUIRED: 0,
        CareNeedRequiredness.CONDITIONAL: 1,
        CareNeedRequiredness.COMPLETED: 2,
        CareNeedRequiredness.INFORMATION_MISSING: 3,
        CareNeedRequiredness.NOT_APPLICABLE: 4,
    }
    status_mapping = {
        CareNeedRequiredness.REQUIRED: PathwayDomainStatus.INCLUDED,
        CareNeedRequiredness.CONDITIONAL: PathwayDomainStatus.CONDITIONAL,
        CareNeedRequiredness.COMPLETED: PathwayDomainStatus.COMPLETED,
        CareNeedRequiredness.INFORMATION_MISSING: PathwayDomainStatus.INFORMATION_MISSING,
        CareNeedRequiredness.NOT_APPLICABLE: PathwayDomainStatus.NOT_APPLICABLE,
    }
    for domain_id, linked_needs in needs_by_domain.items():
        representative = min(
            linked_needs, key=lambda item: status_priority[item.requiredness]
        )
        status = status_mapping[representative.requiredness]
        frame.pathway_domain_assessment.append(
            PathwayDomainAssessment(
                domain_id=domain_id,
                status=status,
                evidence_or_reason=(
                    "Structurally materialised from explicit care need(s): "
                    + ", ".join(need.need_id for need in linked_needs)
                ),
                care_need_ids=[need.need_id for need in linked_needs],
                activation_condition=(
                    representative.activation_condition
                    if status == PathwayDomainStatus.CONDITIONAL
                    else ""
                ),
            )
        )

    represented = {
        assessment.domain_id for assessment in frame.pathway_domain_assessment
    }
    required_pack_domains: set[str] = set()
    for pack_id in [frame.primary_archetype, *frame.secondary_modules]:
        required_pack_domains.update(PATHWAY_DOMAIN_PACKS.get(pack_id, []))
    omitted_pack_domains = sorted(required_pack_domains - represented)
    for domain_id in omitted_pack_domains:
        frame.pathway_domain_assessment.append(
            PathwayDomainAssessment(
                domain_id=domain_id,
                status=PathwayDomainStatus.INFORMATION_MISSING,
                evidence_or_reason=(
                    "The activated pathway pack requires this domain, but the model "
                    "omitted its assessment; clinician confirmation is required."
                ),
                care_need_ids=[],
                activation_condition="",
            )
        )
    if omitted_pack_domains:
        frame.clinician_review_items.append(
            "Parser represented omitted mandatory pathway-pack domains as "
            "information_missing without inventing care needs: "
            + ", ".join(omitted_pack_domains)
        )


def _normalise_inactive_unlinked_options(frame: ClinicalPathwayFrame) -> None:
    """Remove non-executable option labels that have no option-specific care need.

    Active, recommended, confirmed or conditional options remain strict schema
    errors when their branch is missing. Only clearly non-selected/considered
    alternatives are moved to the clinician-review record, avoiding fabricated
    services or activities for an empty branch.
    """

    represented = {
        need.treatment_option_id
        for need in frame.care_needs
        if need.treatment_option_id != "option_common"
    }
    inactive_statuses = {
        "alternative",
        "considered",
        "deferred",
        "rejected",
        "not selected",
        "not_selected",
        "not recommended",
        "not_recommended",
        "not applicable",
        "not_applicable",
    }
    retained: list[TreatmentOption] = []
    moved: list[str] = []
    for option in frame.treatment_options:
        status = option.decision_status.strip().lower()
        if option.option_id == "option_common":
            moved.append(
                f"option_common ({option.option_name}; reserved shared-work scope, not a treatment option)"
            )
            continue
        if option.option_id not in represented and status in inactive_statuses:
            moved.append(
                f"{option.option_id} ({option.option_name}; {option.decision_status}; "
                f"{option.indication_or_condition})"
            )
            continue
        retained.append(option)
    frame.treatment_options = retained
    if moved:
        frame.clinician_review_items.append(
            "Parser kept unlinked, explicitly inactive treatment alternatives out "
            "of executable pathway branches: " + "; ".join(moved)
        )


def _parse_route(data: JsonDict) -> PathwayRoute:
    try:
        route_type = PathwayRouteType(_required_text(data, "route_type"))
        route_status = PathwayRouteStatus(_required_text(data, "route_status"))
        disposition = PathwayDisposition(_required_text(data, "disposition"))
    except ValueError as exc:
        raise LLMResponseError(
            "PathwayRoute contains an invalid controlled value"
        ) from exc
    activation_condition = str(data.get("activation_condition") or "").strip()
    if route_status == PathwayRouteStatus.ACTIVE:
        activation_condition = ""
    return PathwayRoute(
        route_id=_required_text(data, "route_id"),
        route_name=_required_text(data, "route_name"),
        route_type=route_type,
        route_status=route_status,
        activation_condition=activation_condition,
        disposition=disposition,
        treatment_option_id=_required_text(data, "treatment_option_id"),
        phase_ids=_required_strings(data.get("phase_ids"), "phase_ids"),
        care_need_ids=_required_strings(data.get("care_need_ids"), "care_need_ids"),
    )


def _derive_pathway_routes(
    *,
    options: list[TreatmentOption],
    phases: list[PathwayPhase],
    needs: list[CareNeed],
    care_context: str,
    primary_archetype: str,
) -> list[PathwayRoute]:
    executable_needs = [
        need
        for need in needs
        if need.requiredness
        in {CareNeedRequiredness.REQUIRED, CareNeedRequiredness.CONDITIONAL}
    ]
    if not options:
        route_type = _infer_route_type(
            f"{primary_archetype} {care_context}",
            primary_archetype=primary_archetype,
        )
        required_needs = [
            need
            for need in executable_needs
            if need.requiredness == CareNeedRequiredness.REQUIRED
        ]
        routes = []
        if required_needs:
            routes.append(
                PathwayRoute(
                    route_id="route_primary",
                    route_name=primary_archetype.replace("_", " ").title(),
                    route_type=route_type,
                    route_status=PathwayRouteStatus.ACTIVE,
                    activation_condition="",
                    disposition=_infer_disposition(route_type, care_context),
                    treatment_option_id="option_common",
                    phase_ids=[
                        phase.phase_id
                        for phase in phases
                        if any(
                            need.phase_id == phase.phase_id for need in required_needs
                        )
                    ],
                    care_need_ids=[need.need_id for need in required_needs],
                )
            )
        routes.extend(
            _derive_conditional_routes(
                needs=executable_needs,
                phases=phases,
                care_context=care_context,
                primary_archetype=primary_archetype,
                already_routed=set(),
            )
        )
        return routes

    routes: list[PathwayRoute] = []
    for index, option in enumerate(options, start=1):
        status_text = option.decision_status.strip().lower()
        if status_text in {"not applicable", "not_applicable"}:
            continue
        route_status = (
            PathwayRouteStatus.ACTIVE
            if status_text in {"active", "confirmed", "recommended", "selected"}
            else PathwayRouteStatus.CONDITIONAL
        )
        route_type = _infer_route_type(
            f"{option.option_name} {option.indication_or_condition}",
            primary_archetype=primary_archetype,
        )
        route_needs = [
            need
            for need in executable_needs
            if (
                need.treatment_option_id == "option_common"
                and need.requiredness == CareNeedRequiredness.REQUIRED
            )
            or (
                need.treatment_option_id == option.option_id
                and (
                    route_status == PathwayRouteStatus.CONDITIONAL
                    or need.requiredness == CareNeedRequiredness.REQUIRED
                )
            )
        ]
        routes.append(
            PathwayRoute(
                route_id=f"route_{option.option_id or index}",
                route_name=option.option_name,
                route_type=route_type,
                route_status=route_status,
                activation_condition=(
                    ""
                    if route_status == PathwayRouteStatus.ACTIVE
                    else option.indication_or_condition
                ),
                disposition=_infer_disposition(route_type, care_context),
                treatment_option_id=option.option_id,
                phase_ids=[
                    phase.phase_id
                    for phase in phases
                    if any(need.phase_id == phase.phase_id for need in route_needs)
                ],
                care_need_ids=[need.need_id for need in route_needs],
            )
        )
    routes.extend(
        _derive_conditional_routes(
            needs=executable_needs,
            phases=phases,
            care_context=care_context,
            primary_archetype=primary_archetype,
            already_routed={
                need_id for route in routes for need_id in route.care_need_ids
            },
        )
    )
    return routes


def _derive_conditional_routes(
    *,
    needs: list[CareNeed],
    phases: list[PathwayPhase],
    care_context: str,
    primary_archetype: str,
    already_routed: set[str],
) -> list[PathwayRoute]:
    groups: dict[tuple[str, str], list[CareNeed]] = {}
    for need in needs:
        if (
            need.requiredness != CareNeedRequiredness.CONDITIONAL
            or need.need_id in already_routed
        ):
            continue
        key = (need.treatment_option_id, need.activation_condition)
        groups.setdefault(key, []).append(need)
    result: list[PathwayRoute] = []
    for index, ((option_id, condition), grouped_needs) in enumerate(
        groups.items(), start=1
    ):
        route_text = " ".join(
            f"{need.capability_type} {need.clinical_intent}" for need in grouped_needs
        )
        route_type = _infer_route_type(
            route_text,
            primary_archetype=primary_archetype,
        )
        result.append(
            PathwayRoute(
                route_id=f"route_conditional_{index}",
                route_name=f"Conditional {grouped_needs[0].capability_type}",
                route_type=route_type,
                route_status=PathwayRouteStatus.CONDITIONAL,
                activation_condition=condition,
                disposition=_infer_disposition(route_type, care_context),
                treatment_option_id=option_id,
                phase_ids=[
                    phase.phase_id
                    for phase in phases
                    if any(need.phase_id == phase.phase_id for need in grouped_needs)
                ],
                care_need_ids=[need.need_id for need in grouped_needs],
            )
        )
    return result


def _infer_route_type(text: str, *, primary_archetype: str) -> PathwayRouteType:
    lowered = text.lower()
    rules = (
        (("surg", "operat", "procedure", "appendect"), PathwayRouteType.OPERATIVE),
        (
            ("conservative", "non-operative", "nonoperative", "antibiotic"),
            PathwayRouteType.NON_OPERATIVE_TREATMENT,
        ),
        (("critical", "intensive care"), PathwayRouteType.CRITICAL_CARE),
        (("rehab", "therapy"), PathwayRouteType.REHABILITATION),
        (("palliative", "supportive"), PathwayRouteType.SUPPORTIVE_CARE),
        (
            ("follow-up", "follow up", "review clinic"),
            PathwayRouteType.SCHEDULED_FOLLOW_UP,
        ),
        (("discharge", "home"), PathwayRouteType.DISCHARGE_HOME),
        (("observ", "diagnostic", "imaging"), PathwayRouteType.DIAGNOSTIC_OBSERVATION),
        (("admit", "inpatient", "ward"), PathwayRouteType.INPATIENT_CARE),
    )
    for terms, route_type in rules:
        if any(term in lowered for term in terms):
            return route_type
    archetype_default = {
        "emergency_surgical": PathwayRouteType.OPERATIVE,
        "critical_care": PathwayRouteType.CRITICAL_CARE,
        "diagnostic_observation": PathwayRouteType.DIAGNOSTIC_OBSERVATION,
        "rehabilitation": PathwayRouteType.REHABILITATION,
        "discharge_transition": PathwayRouteType.DISCHARGE_HOME,
        "palliative_supportive": PathwayRouteType.SUPPORTIVE_CARE,
    }
    return archetype_default.get(primary_archetype, PathwayRouteType.OTHER)


def _infer_disposition(
    route_type: PathwayRouteType,
    care_context: str,
) -> PathwayDisposition:
    mapping = {
        PathwayRouteType.OPERATIVE: PathwayDisposition.ADMIT_INPATIENT,
        PathwayRouteType.INPATIENT_CARE: PathwayDisposition.ADMIT_INPATIENT,
        PathwayRouteType.DIAGNOSTIC_OBSERVATION: PathwayDisposition.OBSERVE,
        PathwayRouteType.SCHEDULED_FOLLOW_UP: PathwayDisposition.OUTPATIENT_FOLLOW_UP,
        PathwayRouteType.DISCHARGE_HOME: PathwayDisposition.DISCHARGE_HOME,
        PathwayRouteType.CRITICAL_CARE: PathwayDisposition.CRITICAL_CARE,
    }
    if route_type in mapping:
        return mapping[route_type]
    lowered = care_context.lower()
    if "inpatient" in lowered or "emergency" in lowered:
        return PathwayDisposition.ADMIT_INPATIENT
    if "ambulatory" in lowered or "outpatient" in lowered:
        return PathwayDisposition.OUTPATIENT_FOLLOW_UP
    return PathwayDisposition.NOT_APPLICABLE


def _synchronise_pathway_routes(frame: ClinicalPathwayFrame) -> None:
    """Keep routes executable after deterministic pack materialisation."""

    allowed_options = {option.option_id for option in frame.treatment_options}
    frame.pathway_routes = [
        route
        for route in frame.pathway_routes
        if route.treatment_option_id == "option_common"
        or route.treatment_option_id in allowed_options
    ]
    executable = {need.need_id: need for need in frame.active_service_needs()}
    phases_by_sequence = {phase.phase_id: phase.sequence for phase in frame.phases}

    def synchronise_memberships() -> None:
        """Make route membership an exact projection of its branch contract."""

        retained: list[PathwayRoute] = []
        for route in frame.pathway_routes:
            route.care_need_ids = [
                need.need_id
                for need in executable.values()
                if (
                    route.route_status == PathwayRouteStatus.ACTIVE
                    and need.requiredness == CareNeedRequiredness.REQUIRED
                    and need.treatment_option_id
                    in {"option_common", route.treatment_option_id}
                )
                or (
                    route.route_status == PathwayRouteStatus.CONDITIONAL
                    and need.requiredness == CareNeedRequiredness.CONDITIONAL
                    and need.activation_condition == route.activation_condition
                    and need.treatment_option_id
                    in {"option_common", route.treatment_option_id}
                )
            ]
            if not route.care_need_ids:
                continue
            route.phase_ids = sorted(
                {executable[need_id].phase_id for need_id in route.care_need_ids},
                key=lambda phase_id: phases_by_sequence.get(
                    phase_id, len(phases_by_sequence) + 1
                ),
            )
            retained.append(route)
        frame.pathway_routes = retained

    synchronise_memberships()
    routed_options = {
        route.treatment_option_id
        for route in frame.pathway_routes
        if route.treatment_option_id != "option_common"
    }
    missing_options = [
        option
        for option in frame.treatment_options
        if option.option_id not in routed_options
    ]
    if missing_options:
        frame.pathway_routes.extend(
            _derive_pathway_routes(
                options=missing_options,
                phases=frame.phases,
                needs=frame.care_needs,
                care_context=frame.care_context,
                primary_archetype=frame.primary_archetype,
            )
        )
        synchronise_memberships()
    if not frame.pathway_routes:
        frame.pathway_routes = _derive_pathway_routes(
            options=[],
            phases=frame.phases,
            needs=frame.care_needs,
            care_context=frame.care_context,
            primary_archetype=frame.primary_archetype,
        )
        synchronise_memberships()

    for route in frame.pathway_routes:
        phase_ids = {executable[need_id].phase_id for need_id in route.care_need_ids}
        route.phase_ids = sorted(
            phase_ids,
            key=lambda phase_id: phases_by_sequence.get(
                phase_id, len(phases_by_sequence) + 1
            ),
        )
    routed_need_ids = {
        need_id for route in frame.pathway_routes for need_id in route.care_need_ids
    }
    missing_conditional_routes = _derive_conditional_routes(
        needs=list(executable.values()),
        phases=frame.phases,
        care_context=frame.care_context,
        primary_archetype=frame.primary_archetype,
        already_routed=routed_need_ids,
    )
    frame.pathway_routes.extend(missing_conditional_routes)
    routed_need_ids.update(
        need_id
        for route in missing_conditional_routes
        for need_id in route.care_need_ids
    )
    unrouted_required = [
        need
        for need in executable.values()
        if need.requiredness == CareNeedRequiredness.REQUIRED
        and need.need_id not in routed_need_ids
    ]
    for need in unrouted_required:
        candidates = [
            route
            for route in frame.pathway_routes
            if route.route_status == PathwayRouteStatus.ACTIVE
            and route.treatment_option_id in {"option_common", need.treatment_option_id}
        ]
        if not candidates and frame.primary_archetype == "emergency_surgical":
            candidates = [
                route
                for route in frame.pathway_routes
                if route.route_status == PathwayRouteStatus.ACTIVE
                and route.route_type == PathwayRouteType.OPERATIVE
            ]
        if not candidates:
            candidates = [
                route
                for route in frame.pathway_routes
                if route.route_status == PathwayRouteStatus.ACTIVE
            ]
        if candidates:
            candidates[0].care_need_ids.append(need.need_id)
            continue
        route_type = _infer_route_type(
            f"{frame.primary_archetype} {need.capability_type}",
            primary_archetype=frame.primary_archetype,
        )
        frame.pathway_routes.append(
            PathwayRoute(
                route_id="route_active_shared",
                route_name="Active shared care",
                route_type=route_type,
                route_status=PathwayRouteStatus.ACTIVE,
                activation_condition="",
                disposition=_infer_disposition(route_type, frame.care_context),
                treatment_option_id="option_common",
                phase_ids=[need.phase_id],
                care_need_ids=[need.need_id],
            )
        )
    for route in frame.pathway_routes:
        route.care_need_ids = list(dict.fromkeys(route.care_need_ids))
        route.phase_ids = sorted(
            {
                executable[need_id].phase_id
                for need_id in route.care_need_ids
                if need_id in executable
            },
            key=lambda phase_id: phases_by_sequence.get(
                phase_id, len(phases_by_sequence) + 1
            ),
        )


def _normalise_duplicate_pathway_route_ids(frame: ClinicalPathwayFrame) -> None:
    """Canonicalise duplicate technical IDs without changing route semantics.

    Routes are parsed before any downstream object can reference their IDs.  A
    model correction can therefore safely retain every distinct route while the
    parser assigns a unique suffix to copied IDs.  Membership, option, condition,
    disposition and clinical content remain unchanged.
    """

    used_ids: set[str] = set()
    renamed: list[str] = []
    for route in frame.pathway_routes:
        original_id = route.route_id
        if original_id not in used_ids:
            used_ids.add(original_id)
            continue
        suffix = 2
        candidate_id = f"{original_id}_{suffix}"
        while candidate_id in used_ids:
            suffix += 1
            candidate_id = f"{original_id}_{suffix}"
        route.route_id = candidate_id
        used_ids.add(candidate_id)
        renamed.append(f"{original_id} -> {candidate_id}")
    if renamed:
        frame.clinician_review_items.append(
            "Parser assigned unique technical IDs to duplicated pathway routes; "
            "route clinical semantics and membership were preserved: "
            + "; ".join(renamed)
        )


def _validate_domain_pack_coverage(frame: ClinicalPathwayFrame) -> None:
    expected: set[str] = set()
    for pack_id in [frame.primary_archetype, *frame.secondary_modules]:
        expected.update(PATHWAY_DOMAIN_PACKS.get(pack_id, []))
    returned = {item.domain_id for item in frame.pathway_domain_assessment}
    missing = expected - returned
    if missing:
        raise SchemaValidationError(
            f"ClinicalPathwayFrame omitted activated pathway domains: {sorted(missing)}"
        )


def _validate_owner_activity_contracts(frame: ClinicalPathwayFrame) -> None:
    """Reject care needs that cross explicit professional boundaries."""

    errors: list[str] = []
    contract_by_owner = {
        owner.casefold(): set(activity_types)
        for owner, activity_types in OWNER_ACTIVITY_CONTRACTS.items()
    }
    forbidden_by_owner = {
        owner.casefold(): set(activity_types)
        for owner, activity_types in OWNER_FORBIDDEN_ACTIVITY_TYPES.items()
    }
    for need in frame.active_service_needs():
        owner = need.accountable_owner_type.strip()
        if any(separator in owner.casefold() for separator in (" and ", "/", ",")):
            errors.append(
                f"{need.need_id} has multiple accountable owners ({owner}); split it "
                "into atomic single-owner care needs"
            )
            continue
        allowed = contract_by_owner.get(owner.casefold())
        if allowed is None:
            continue
        # A known owner contract is authoritative. All stages consume the same
        # allowlist, so an Architect-valid care need cannot become impossible
        # merely because a downstream specialty profile uses a different list.
        unsupported = set(need.expected_activity_types) - allowed
        unsupported.update(
            set(need.expected_activity_types).intersection(
                forbidden_by_owner.get(owner.casefold(), set())
            )
        )
        if unsupported:
            errors.append(
                f"{need.need_id} assigns {sorted(unsupported)} to {owner}; split or "
                "assign the appropriate accountable professional capability"
            )
    if errors:
        raise SchemaValidationError(
            "ClinicalPathwayFrame violates owner/activity contracts: "
            + "; ".join(errors)
        )


def _apply_pathway_pack_defaults(frame: ClinicalPathwayFrame) -> None:
    """Materialise mandatory pack capabilities omitted by the model."""

    if frame.primary_archetype != "emergency_surgical":
        return
    operative_terms = ("surgery", "surgical", "procedure", "appendect", "operation")
    operative_options = [
        option
        for option in frame.treatment_options
        if any(
            term in f"{option.option_name} {option.indication_or_condition}".lower()
            for term in operative_terms
        )
    ]
    operative_needs = [
        need
        for need in frame.care_needs
        if any(
            term
            in (
                f"{need.capability_type} {need.clinical_intent} "
                f"{need.completion_expectation}"
            ).lower()
            for term in operative_terms
        )
    ]
    if not operative_options and not operative_needs:
        return
    operative_option = next(
        (
            option
            for option in operative_options
            if option.decision_status.strip().lower() in {"recommended", "confirmed"}
        ),
        operative_options[0] if operative_options else None,
    )
    operative_need = operative_needs[0] if operative_needs else None
    is_required = bool(
        operative_option
        and operative_option.decision_status.strip().lower()
        in {"recommended", "confirmed"}
    ) or bool(
        operative_need and operative_need.requiredness == CareNeedRequiredness.REQUIRED
    )
    _split_mandatory_lifecycle_needs(frame, operative_need)
    if not any(
        "vte_assessment" in need.domain_ids
        or "vte_prophylaxis" in need.expected_activity_types
        for need in frame.care_needs
    ):
        frame.care_needs.append(
            CareNeed(
                need_id=_unique_need_id(frame, "need_pack_vte_assessment"),
                phase_id=_phase_id_for_stage(frame, "preparation", operative_need),
                capability_type="perioperative VTE risk assessment and prophylaxis decision",
                clinical_intent=(
                    "Assess perioperative venous thromboembolism risk and make an "
                    "accountable prophylaxis decision for clinician confirmation."
                ),
                requiredness=(
                    CareNeedRequiredness.REQUIRED
                    if is_required
                    else CareNeedRequiredness.CONDITIONAL
                ),
                activation_condition=_operative_activation_condition(
                    is_required,
                    operative_option,
                    operative_need,
                ),
                trigger_evidence="The framed pathway contains an operative inpatient option.",
                preferred_owner_type="General Surgery",
                requires_distinct_service=False,
                treatment_option_id=_operative_option_id(
                    operative_option,
                    operative_need,
                ),
                dependencies=(
                    [operative_need.need_id] if operative_need is not None else []
                ),
                completion_expectation=(
                    "VTE risk, contraindications and the responsible clinician's "
                    "prophylaxis decision are documented."
                ),
                domain_ids=["vte_assessment"],
                lifecycle_stage="preparation",
                expected_activity_types=["vte_prophylaxis"],
                accountable_owner_type="General Surgery",
            )
        )
    pathology_needs = [
        need for need in frame.care_needs if _is_histopathology_need(need)
    ]
    if pathology_needs:
        for need in pathology_needs:
            need.requires_distinct_service = True
            need.preferred_owner_type = "Histopathology"
            need.accountable_owner_type = "Histopathology"
            if is_required:
                need.requiredness = CareNeedRequiredness.REQUIRED
                need.activation_condition = ""
    else:
        frame.care_needs.append(
            CareNeed(
                need_id=_unique_need_id(frame, "need_pack_specimen_histopathology"),
                phase_id=_phase_id_for_stage(frame, "recovery", operative_need),
                capability_type="surgical specimen handling and histopathology",
                clinical_intent=(
                    "Provide accountable labelling, transfer, histopathology analysis, "
                    "reporting and clinical result communication for tissue removed "
                    "during the operative procedure."
                ),
                requiredness=(
                    CareNeedRequiredness.REQUIRED
                    if is_required
                    else CareNeedRequiredness.CONDITIONAL
                ),
                activation_condition=_operative_activation_condition(
                    is_required, operative_option, operative_need
                ),
                trigger_evidence=(
                    "The framed pathway contains an operative tissue-removal option."
                ),
                preferred_owner_type="Histopathology",
                requires_distinct_service=True,
                treatment_option_id=_operative_option_id(
                    operative_option, operative_need
                ),
                dependencies=(
                    [operative_need.need_id] if operative_need is not None else []
                ),
                completion_expectation=(
                    "Specimen disposition and the authorised histopathology report are "
                    "documented and communicated to the responsible clinical team."
                ),
                domain_ids=["specimen_handling"],
                lifecycle_stage="delivery",
                expected_activity_types=["laboratory_test", "diagnostic_result_review"],
                accountable_owner_type="Histopathology",
            )
        )

    anaesthesia_needs = [
        need for need in frame.care_needs if _is_anaesthesia_need(need)
    ]
    for need in anaesthesia_needs:
        need.requires_distinct_service = True
        need.preferred_owner_type = "Anaesthetics"
        need.accountable_owner_type = "Anaesthetics"
        anaesthesia_lifecycle = {
            "anaesthesia_assessment": "preparation",
            "anaesthesia_delivery": "delivery",
            "post_anaesthetic_recovery": "recovery",
        }
        for domain_id in need.domain_ids:
            expected_stage = anaesthesia_lifecycle.get(domain_id)
            if expected_stage is not None:
                need.lifecycle_stage = expected_stage
        if is_required:
            need.requiredness = CareNeedRequiredness.REQUIRED
            need.activation_condition = ""

    anaesthesia_specs = [
        (
            "need_pack_anaesthesia_assessment",
            "anaesthesia_assessment",
            "preparation",
            ["preoperative_assessment"],
            "Assess anaesthetic risk and agree a patient-specific anaesthetic plan.",
            "Anaesthetic assessment and readiness decision are documented.",
        ),
        (
            "need_pack_anaesthesia_delivery",
            "anaesthesia_delivery",
            "delivery",
            ["anaesthesia"],
            "Deliver the agreed anaesthetic with accountable physiological management.",
            "Anaesthetic delivery and intraoperative management are documented.",
        ),
        (
            "need_pack_post_anaesthetic_recovery",
            "post_anaesthetic_recovery",
            "recovery",
            ["post_anaesthetic_recovery"],
            "Provide accountable immediate post-anaesthetic recovery and handover.",
            "Recovery criteria and handover to the next care setting are documented.",
        ),
    ]
    represented_anaesthesia_domains = {
        domain_id for need in anaesthesia_needs for domain_id in need.domain_ids
    }
    for (
        need_id,
        domain_id,
        lifecycle_stage,
        expected_types,
        intent,
        completion,
    ) in anaesthesia_specs:
        if domain_id in represented_anaesthesia_domains:
            continue
        frame.care_needs.append(
            CareNeed(
                need_id=_unique_need_id(frame, need_id),
                phase_id=_phase_id_for_stage(frame, lifecycle_stage, operative_need),
                capability_type=domain_id.replace("_", " "),
                clinical_intent=intent,
                requiredness=(
                    CareNeedRequiredness.REQUIRED
                    if is_required
                    else CareNeedRequiredness.CONDITIONAL
                ),
                activation_condition=_operative_activation_condition(
                    is_required, operative_option, operative_need
                ),
                trigger_evidence="The framed pathway contains an operative option.",
                preferred_owner_type="Anaesthetics",
                requires_distinct_service=True,
                treatment_option_id=_operative_option_id(
                    operative_option, operative_need
                ),
                dependencies=(
                    [operative_need.need_id] if operative_need is not None else []
                ),
                completion_expectation=completion,
                domain_ids=[domain_id],
                lifecycle_stage=lifecycle_stage,
                expected_activity_types=expected_types,
                accountable_owner_type="Anaesthetics",
            )
        )

    nursing_needs = [need for need in frame.care_needs if _is_nursing_need(need)]
    nursing_lifecycle = {
        "nursing_preparation": "preparation",
        "nursing_medicines": "delivery",
        "nursing_recovery": "recovery",
        "patient_education_safety_net": "transition",
    }
    for need in nursing_needs:
        need.requires_distinct_service = True
        need.preferred_owner_type = "Nursing"
        need.accountable_owner_type = "Nursing"
        for domain_id in need.domain_ids:
            expected_stage = nursing_lifecycle.get(domain_id)
            if expected_stage is not None:
                need.lifecycle_stage = expected_stage
        if (
            is_required
            and set(need.domain_ids).intersection(
                {"nursing_preparation", "nursing_medicines", "nursing_recovery"}
            )
            and need.treatment_option_id
            in {
                "option_common",
                _operative_option_id(operative_option, operative_need),
            }
        ):
            need.requiredness = CareNeedRequiredness.REQUIRED
            need.activation_condition = ""

    nursing_specs = [
        (
            "need_pack_nursing_preparation",
            "nursing_preparation",
            "preparation",
            ["preoperative_preparation"],
            "Provide accountable bedside preoperative nursing preparation and readiness checks.",
            "Required bedside preparation and readiness checks are completed and documented.",
        ),
        (
            "need_pack_nursing_medicines",
            "nursing_medicines",
            "delivery",
            ["medication_administration"],
            "Provide accountable nursing administration of prescribed perioperative medicines.",
            "Administration, omissions, response and required escalation are documented.",
        ),
        (
            "need_pack_nursing_recovery",
            "nursing_recovery",
            "recovery",
            ["nursing_monitoring"],
            "Provide postoperative ward nursing observations, recovery support and escalation.",
            "Postoperative observations, recovery progress and escalation decisions are documented.",
        ),
        (
            "need_pack_nursing_education",
            "patient_education_safety_net",
            "transition",
            ["patient_education"],
            "Provide patient-specific discharge education and recovery advice.",
            "The patient receives and understands documented recovery advice.",
        ),
        (
            "need_pack_nursing_safety_netting",
            "patient_education_safety_net",
            "transition",
            ["safety_netting"],
            "Provide patient-specific postoperative safety netting and escalation routes.",
            "Warning signs, escalation routes and urgent contact instructions are understood.",
        ),
    ]
    represented_nursing_domains = {
        domain_id for need in nursing_needs for domain_id in need.domain_ids
    }
    nursing_capability_names = {
        "nursing_preparation": "preoperative nursing preparation",
        "nursing_medicines": "perioperative nursing medication administration",
        "nursing_recovery": "postoperative nursing monitoring",
        "patient_education_safety_net": "nursing discharge education and safety netting",
    }
    for (
        need_id,
        domain_id,
        lifecycle_stage,
        expected_types,
        intent,
        completion,
    ) in nursing_specs:
        if domain_id in represented_nursing_domains:
            continue
        frame.care_needs.append(
            CareNeed(
                need_id=_unique_need_id(frame, need_id),
                phase_id=_phase_id_for_stage(frame, lifecycle_stage, operative_need),
                capability_type=nursing_capability_names[domain_id],
                clinical_intent=intent,
                requiredness=(
                    CareNeedRequiredness.REQUIRED
                    if is_required
                    else CareNeedRequiredness.CONDITIONAL
                ),
                activation_condition=_operative_activation_condition(
                    is_required, operative_option, operative_need
                ),
                trigger_evidence="The framed pathway contains an operative inpatient route.",
                preferred_owner_type="Nursing",
                requires_distinct_service=True,
                treatment_option_id=_operative_option_id(
                    operative_option, operative_need
                ),
                dependencies=(
                    [operative_need.need_id] if operative_need is not None else []
                ),
                completion_expectation=completion,
                domain_ids=[domain_id],
                lifecycle_stage=lifecycle_stage,
                expected_activity_types=expected_types,
                accountable_owner_type="Nursing",
            )
        )


def _split_mandatory_lifecycle_needs(
    frame: ClinicalPathwayFrame,
    operative_need: CareNeed | None,
) -> None:
    """Split model-combined perioperative lifecycle domains into atomic needs."""

    domain_specs = {
        "anaesthesia_assessment": (
            "Anaesthetics",
            "preparation",
            ["preoperative_assessment"],
        ),
        "anaesthesia_delivery": (
            "Anaesthetics",
            "delivery",
            ["anaesthesia"],
        ),
        "post_anaesthetic_recovery": (
            "Anaesthetics",
            "recovery",
            ["post_anaesthetic_recovery"],
        ),
        "nursing_preparation": (
            "Nursing",
            "preparation",
            ["preoperative_preparation"],
        ),
        "nursing_medicines": (
            "Nursing",
            "delivery",
            ["medication_administration"],
        ),
        "nursing_recovery": (
            "Nursing",
            "recovery",
            ["nursing_monitoring"],
        ),
        "patient_education_safety_net": (
            "Nursing",
            "transition",
            ["patient_education", "safety_netting"],
        ),
    }
    additions: list[CareNeed] = []
    split_items: list[str] = []
    for need in list(frame.care_needs):
        lifecycle_domains = [
            domain_id for domain_id in need.domain_ids if domain_id in domain_specs
        ]
        owners = {domain_specs[domain_id][0] for domain_id in lifecycle_domains}
        if len(lifecycle_domains) < 2 or len(owners) != 1:
            continue
        other_domains = [
            domain_id for domain_id in need.domain_ids if domain_id not in domain_specs
        ]
        for index, domain_id in enumerate(lifecycle_domains):
            owner, lifecycle_stage, expected_types = domain_specs[domain_id]
            target = need
            if index:
                target = CareNeed(
                    need_id=_unique_need_id(
                        frame,
                        f"{need.need_id}_{domain_id}",
                    ),
                    phase_id=need.phase_id,
                    capability_type=domain_id.replace("_", " "),
                    clinical_intent=(
                        f"Provide the {domain_id.replace('_', ' ')} component of: "
                        f"{need.clinical_intent}"
                    ),
                    requiredness=need.requiredness,
                    activation_condition=need.activation_condition,
                    trigger_evidence=need.trigger_evidence,
                    preferred_owner_type=owner,
                    requires_distinct_service=True,
                    treatment_option_id=need.treatment_option_id,
                    dependencies=list(need.dependencies),
                    completion_expectation=(
                        f"Complete and document {domain_id.replace('_', ' ')}: "
                        f"{need.completion_expectation}"
                    ),
                    domain_ids=[domain_id],
                    lifecycle_stage=lifecycle_stage,
                    expected_activity_types=list(expected_types),
                    accountable_owner_type=owner,
                )
                additions.append(target)
            else:
                target.domain_ids = [*other_domains, domain_id]
                target.preferred_owner_type = owner
                target.accountable_owner_type = owner
                target.requires_distinct_service = True
                target.lifecycle_stage = lifecycle_stage
                target.expected_activity_types = list(expected_types)
            target.phase_id = _phase_id_for_stage(
                frame,
                lifecycle_stage,
                operative_need,
            )
        split_items.append(f"{need.need_id} -> {', '.join(lifecycle_domains)}")
    frame.care_needs.extend(additions)
    if split_items:
        frame.clinician_review_items.append(
            "Parser split combined mandatory perioperative lifecycle domains into "
            "atomic single-owner care needs: " + "; ".join(split_items)
        )


def _phase_id_for_stage(
    frame: ClinicalPathwayFrame,
    lifecycle_stage: str,
    operative_need: CareNeed | None,
) -> str:
    keywords = {
        "assessment": ("assessment", "decision"),
        "preparation": ("preop", "pre-op", "preoperative", "preparation"),
        "delivery": ("procedure", "operation", "surgery", "treatment"),
        "recovery": ("recovery", "postoperative", "post-operative"),
        "transition": ("discharge", "transition", "follow"),
    }.get(lifecycle_stage, ())
    for phase in frame.phases:
        text = f"{phase.phase_id} {phase.phase_name}".lower()
        if any(keyword in text for keyword in keywords):
            return phase.phase_id
    if operative_need is not None:
        operative_phase = next(
            (
                phase
                for phase in frame.phases
                if phase.phase_id == operative_need.phase_id
            ),
            None,
        )
        if operative_phase is not None and lifecycle_stage == "recovery":
            later = [
                phase
                for phase in frame.phases
                if phase.sequence > operative_phase.sequence
            ]
            if later:
                return later[0].phase_id
        return operative_need.phase_id
    return frame.phases[-1].phase_id


def _unique_need_id(frame: ClinicalPathwayFrame, base_id: str) -> str:
    known_ids = {need.need_id for need in frame.care_needs}
    need_id = base_id
    suffix = 2
    while need_id in known_ids:
        need_id = f"{base_id}_{suffix}"
        suffix += 1
    return need_id


def _is_histopathology_need(need: CareNeed) -> bool:
    """Match accountable specimen pathology, not generic mentions of pathology."""

    expected_activity_types = set(need.expected_activity_types)
    histopathology_types = set(OWNER_ACTIVITY_CONTRACTS["Histopathology"])
    if not expected_activity_types or not expected_activity_types.issubset(
        histopathology_types
    ):
        return False

    owner_text = f"{need.preferred_owner_type} {need.accountable_owner_type}".lower()
    if any(
        competing_owner in owner_text
        for competing_owner in (
            "microbiology",
            "virology",
            "transfusion",
            "haematology",
        )
    ):
        return False

    evidence_text = " ".join(
        [
            need.capability_type,
            need.clinical_intent,
            need.completion_expectation,
            owner_text,
        ]
    ).lower()
    if any(
        term in evidence_text
        for term in (
            "histopath",
            "histology",
            "histological",
            "surgical pathology",
            "tissue analysis",
            "tissue diagnosis",
        )
    ):
        return True
    return "specimen_handling" in need.domain_ids


def _is_anaesthesia_need(need: CareNeed) -> bool:
    """Match an atomic anaesthetic activity, not inherited capability wording."""

    expected_activity_types = set(need.expected_activity_types)
    if not expected_activity_types or not expected_activity_types.issubset(
        set(OWNER_ACTIVITY_CONTRACTS["Anaesthetics"])
    ):
        return False
    explicit_owner_text = (
        f"{need.preferred_owner_type} {need.accountable_owner_type}"
    ).lower()
    if any(term in explicit_owner_text for term in ("anaesth", "anesth")):
        return True
    if need.accountable_owner_type.casefold() in {
        owner.casefold() for owner in OWNER_ACTIVITY_CONTRACTS
    }:
        return False
    capability_text = need.capability_type.lower()
    return any(term in capability_text for term in ("anaesth", "anesth"))


def _is_nursing_need(need: CareNeed) -> bool:
    """Match atomic Nursing-owned work without recapturing split decisions."""

    expected_activity_types = set(need.expected_activity_types)
    if not expected_activity_types or not expected_activity_types.issubset(
        set(OWNER_ACTIVITY_CONTRACTS["Nursing"])
    ):
        return False
    explicit_owner_text = (
        f"{need.preferred_owner_type} {need.accountable_owner_type}"
    ).lower()
    if any(term in explicit_owner_text for term in ("nurs", "bedside care")):
        return True
    if need.accountable_owner_type.casefold() in {
        owner.casefold() for owner in OWNER_ACTIVITY_CONTRACTS
    }:
        return False
    capability_text = need.capability_type.lower()
    return any(term in capability_text for term in ("nurs", "bedside care"))


def _operative_option_id(
    operative_option: TreatmentOption | None,
    operative_need: CareNeed | None,
) -> str:
    if operative_option is not None:
        return operative_option.option_id
    if operative_need is not None:
        return operative_need.treatment_option_id
    return "option_common"


def _operative_activation_condition(
    is_required: bool,
    operative_option: TreatmentOption | None,
    operative_need: CareNeed | None,
) -> str:
    if is_required:
        return ""
    if operative_option is not None:
        return operative_option.indication_or_condition
    if operative_need is not None:
        return operative_need.activation_condition
    return "If the operative option proceeds"


def _validate_pathway_pack_coverage(frame: ClinicalPathwayFrame) -> None:
    """Enforce only mandatory capability checks declared by a pathway pack."""

    if frame.primary_archetype != "emergency_surgical":
        return
    option_text = " ".join(
        f"{option.option_name} {option.indication_or_condition}"
        for option in frame.treatment_options
    ).lower()
    need_text = " ".join(
        f"{need.capability_type} {need.clinical_intent} {need.completion_expectation}"
        for need in frame.care_needs
    ).lower()
    has_operative_path = any(
        term in f"{option_text} {need_text}"
        for term in ("surgery", "surgical", "procedure", "appendect", "operation")
    )
    has_specimen_handling = any(
        need.requiredness
        in {CareNeedRequiredness.REQUIRED, CareNeedRequiredness.CONDITIONAL}
        and need.requires_distinct_service
        and _is_histopathology_need(need)
        for need in frame.care_needs
    )
    has_anaesthesia = any(
        need.requiredness
        in {CareNeedRequiredness.REQUIRED, CareNeedRequiredness.CONDITIONAL}
        and need.requires_distinct_service
        and _is_anaesthesia_need(need)
        for need in frame.care_needs
    )
    has_nursing = any(
        need.requiredness
        in {CareNeedRequiredness.REQUIRED, CareNeedRequiredness.CONDITIONAL}
        and need.requires_distinct_service
        and _is_nursing_need(need)
        for need in frame.care_needs
    )
    if has_operative_path and not has_specimen_handling:
        raise SchemaValidationError(
            "emergency_surgical pathway with an operative option requires an explicit "
            "required distinct-service specimen disposition/pathology care need"
        )
    if has_operative_path and not has_anaesthesia:
        raise SchemaValidationError(
            "emergency_surgical pathway with an operative option requires an explicit "
            "required distinct-service anaesthesia care need"
        )
    if has_operative_path and not has_nursing:
        raise SchemaValidationError(
            "emergency_surgical pathway with an operative option requires an explicit "
            "distinct-service perioperative nursing care need"
        )
    if has_operative_path:
        required_lifecycle = {
            "anaesthesia_assessment": "preparation",
            "anaesthesia_delivery": "delivery",
            "post_anaesthetic_recovery": "recovery",
        }
        represented: dict[str, CareNeed] = {}
        for need in frame.care_needs:
            for domain_id in need.domain_ids:
                if domain_id in required_lifecycle and need.requiredness in {
                    CareNeedRequiredness.REQUIRED,
                    CareNeedRequiredness.CONDITIONAL,
                }:
                    represented[domain_id] = need
        missing = set(required_lifecycle) - set(represented)
        if missing:
            raise SchemaValidationError(
                "emergency_surgical operative pathway requires separate anaesthesia "
                f"lifecycle care needs: {sorted(missing)}"
            )
        if len({need.need_id for need in represented.values()}) != len(represented):
            raise SchemaValidationError(
                "Anaesthesia assessment, delivery and recovery must be separate care needs"
            )
        for domain_id, lifecycle_stage in required_lifecycle.items():
            if represented[domain_id].lifecycle_stage != lifecycle_stage:
                raise SchemaValidationError(
                    f"{domain_id} must use lifecycle_stage={lifecycle_stage}"
                )
        required_nursing_domains = {
            "nursing_preparation": "preparation",
            "nursing_medicines": "delivery",
            "nursing_recovery": "recovery",
            "patient_education_safety_net": "transition",
        }
        represented_nursing: dict[str, CareNeed] = {}
        for need in frame.care_needs:
            for domain_id in need.domain_ids:
                if (
                    domain_id in required_nursing_domains
                    and need.requiredness
                    in {CareNeedRequiredness.REQUIRED, CareNeedRequiredness.CONDITIONAL}
                    and _is_nursing_need(need)
                ):
                    represented_nursing[domain_id] = need
        missing_nursing = set(required_nursing_domains) - set(represented_nursing)
        if missing_nursing:
            raise SchemaValidationError(
                "emergency_surgical operative pathway requires separate nursing "
                f"care needs: {sorted(missing_nursing)}"
            )
        for domain_id, lifecycle_stage in required_nursing_domains.items():
            if represented_nursing[domain_id].lifecycle_stage != lifecycle_stage:
                raise SchemaValidationError(
                    f"{domain_id} must use lifecycle_stage={lifecycle_stage}"
                )


def _parse_need(data: JsonDict) -> CareNeed:
    try:
        requiredness = CareNeedRequiredness(_required_text(data, "requiredness"))
    except ValueError as exc:
        raise LLMResponseError("CareNeed has invalid requiredness") from exc
    distinct = data.get("requires_distinct_service")
    if not isinstance(distinct, bool):
        raise LLMResponseError("CareNeed requires_distinct_service must be boolean")
    capability_type = _required_text(data, "capability_type")
    clinical_intent = _required_text(data, "clinical_intent")
    lifecycle_stage = _required_text(data, "lifecycle_stage")
    return CareNeed(
        need_id=_required_text(data, "need_id"),
        phase_id=_required_text(data, "phase_id"),
        capability_type=capability_type,
        clinical_intent=clinical_intent,
        requiredness=requiredness,
        activation_condition=str(data.get("activation_condition") or "").strip(),
        trigger_evidence=(
            str(data.get("trigger_evidence") or "").strip()
            or "Architect clinical intent based on the supplied PatientState; "
            "specific evidence linkage requires clinician review: "
            + _required_text(data, "clinical_intent")
        ),
        preferred_owner_type=_required_text(data, "preferred_owner_type"),
        requires_distinct_service=distinct,
        treatment_option_id=_required_text(data, "treatment_option_id"),
        dependencies=_strings(data.get("dependencies"), "dependencies"),
        completion_expectation=_required_text(data, "completion_expectation"),
        domain_ids=_required_strings(data.get("domain_ids"), "domain_ids"),
        lifecycle_stage=lifecycle_stage,
        expected_activity_types=_normalise_expected_activity_types(
            _required_strings(
                data.get("expected_activity_types"), "expected_activity_types"
            ),
            lifecycle_stage=lifecycle_stage,
            capability_type=capability_type,
            clinical_intent=clinical_intent,
        ),
        accountable_owner_type=_required_text(data, "accountable_owner_type"),
    )


def _normalise_expected_activity_types(
    values: list[str],
    *,
    lifecycle_stage: str,
    capability_type: str = "",
    clinical_intent: str = "",
) -> list[str]:
    """Map common LLM phrases onto the controlled activity taxonomy."""

    allowed = {item.value for item in TreatmentActivityType}
    canonical: list[str] = []
    for raw in values:
        value = "_".join(
            part
            for part in "".join(
                character.lower() if character.isalnum() else "_" for character in raw
            ).split("_")
            if part
        )
        mapped: str | None
        if value == TreatmentActivityType.OTHER.value:
            mapped = _generic_activity_type_from_context(
                lifecycle_stage=lifecycle_stage,
                context=f"{capability_type} {clinical_intent}",
            )
        elif value in allowed:
            mapped = value
        elif "specimen" in value:
            mapped = TreatmentActivityType.LABORATORY_TEST.value
        elif "imaging" in value and any(
            term in value for term in ("interpret", "result", "report", "review")
        ):
            mapped = TreatmentActivityType.DIAGNOSTIC_RESULT_REVIEW.value
        elif "imaging" in value:
            mapped = TreatmentActivityType.DIAGNOSTIC_IMAGING.value
        elif any(
            term in value
            for term in (
                "laboratory_interpret",
                "laboratory_test_review",
                "result_interpret",
                "result_review",
            )
        ):
            mapped = TreatmentActivityType.DIAGNOSTIC_RESULT_REVIEW.value
        elif "laboratory" in value or value.startswith("test_"):
            mapped = TreatmentActivityType.LABORATORY_TEST.value
        elif "consent" in value or "capacity" in value:
            mapped = TreatmentActivityType.CONSENT_AND_CAPACITY.value
        elif "medication_recon" in value or "medicines_recon" in value:
            mapped = TreatmentActivityType.MEDICATION_RECONCILIATION.value
        elif "medication_admin" in value or "medicine_admin" in value:
            mapped = TreatmentActivityType.MEDICATION_ADMINISTRATION.value
        elif "patient_education" in value or value == "education":
            mapped = TreatmentActivityType.PATIENT_EDUCATION.value
        elif "safety_net" in value:
            mapped = TreatmentActivityType.SAFETY_NETTING.value
        elif "follow" in value:
            mapped = TreatmentActivityType.FOLLOW_UP.value
        elif "discharge" in value:
            mapped = TreatmentActivityType.DISCHARGE.value
        elif "mobil" in value or "rehabil" in value:
            mapped = TreatmentActivityType.REHABILITATION.value
        elif "pain" in value:
            mapped = TreatmentActivityType.PAIN_MANAGEMENT.value
        elif "wound" in value:
            mapped = TreatmentActivityType.POSTOPERATIVE_MONITORING.value
        elif any(term in value for term in ("vital", "observation", "monitor")):
            mapped = TreatmentActivityType.CLINICAL_MONITORING.value
        elif "intravenous" in value or "fluid" in value or "hydration" in value:
            mapped = TreatmentActivityType.FLUID_NUTRITION_MANAGEMENT.value
        elif "anaest" in value or "anest" in value:
            mapped = (
                TreatmentActivityType.PREOPERATIVE_ASSESSMENT.value
                if any(term in value for term in ("plan", "risk", "assess"))
                else TreatmentActivityType.ANAESTHESIA.value
            )
        elif "surg" in value or "operat" in value or "procedure" in value:
            mapped = TreatmentActivityType.SURGERY.value
        elif any(
            term in value
            for term in (
                "history",
                "physical_examination",
                "clinical_evaluation",
                "risk_evaluation",
                "risk_assessment",
                "risk_stratification",
            )
        ):
            mapped = TreatmentActivityType.CLINICAL_ASSESSMENT.value
        elif "clinical_review" in value or "specialist_review" in value:
            mapped = TreatmentActivityType.SPECIALIST_REVIEW.value
        elif any(
            term in value
            for term in ("documentation", "multidisciplinary_discussion", "handover")
        ):
            mapped = None
        elif "treatment" in value or "therapy" in value:
            mapped = TreatmentActivityType.NON_PHARMACOLOGICAL_TREATMENT.value
        else:
            mapped = TreatmentActivityType.OTHER.value
        if mapped == TreatmentActivityType.OTHER.value:
            mapped = _generic_activity_type_from_context(
                lifecycle_stage=lifecycle_stage,
                context=f"{capability_type} {clinical_intent}",
            )
        if mapped is not None and mapped not in canonical:
            canonical.append(mapped)
    if canonical:
        redundant_parent_types = {
            TreatmentActivityType.PROCEDURE.value: {
                TreatmentActivityType.SURGERY.value,
            },
            TreatmentActivityType.DIAGNOSTIC_TEST.value: {
                TreatmentActivityType.LABORATORY_TEST.value,
                TreatmentActivityType.DIAGNOSTIC_IMAGING.value,
            },
            TreatmentActivityType.CLINICAL_MONITORING.value: {
                TreatmentActivityType.NURSING_MONITORING.value,
                TreatmentActivityType.POSTOPERATIVE_MONITORING.value,
                TreatmentActivityType.POST_ANAESTHETIC_RECOVERY.value,
            },
            TreatmentActivityType.MEDICATION.value: {
                TreatmentActivityType.MEDICATION_PRESCRIPTION.value,
                TreatmentActivityType.MEDICATION_ADMINISTRATION.value,
                TreatmentActivityType.MEDICATION_REVIEW.value,
            },
        }
        present = set(canonical)
        return [
            item
            for item in canonical
            if not (
                item in redundant_parent_types
                and present.intersection(redundant_parent_types[item])
            )
        ]
    fallback = {
        "assessment": TreatmentActivityType.CLINICAL_ASSESSMENT.value,
        "preparation": TreatmentActivityType.PREOPERATIVE_PREPARATION.value,
        "delivery": TreatmentActivityType.OTHER.value,
        "monitoring": TreatmentActivityType.CLINICAL_MONITORING.value,
        "recovery": TreatmentActivityType.POSTOPERATIVE_MONITORING.value,
        "transition": TreatmentActivityType.DISCHARGE.value,
    }
    return [fallback.get(lifecycle_stage, TreatmentActivityType.OTHER.value)]


def _generic_activity_type_from_context(
    *,
    lifecycle_stage: str,
    context: str,
) -> str:
    """Resolve a generic model category without inventing clinical content."""

    text = " ".join(str(context).lower().replace("-", " ").split())
    if any(term in text for term in ("follow up", "appointment", "scheduled review")):
        return TreatmentActivityType.FOLLOW_UP.value
    if any(
        term in text
        for term in (
            "discharge",
            "transition of care",
            "transfer of care",
            "handover",
            "community support",
            "community care",
            "care coordination",
        )
    ):
        return TreatmentActivityType.DISCHARGE.value
    if "safety net" in text or "warning sign" in text:
        return TreatmentActivityType.SAFETY_NETTING.value
    if any(term in text for term in ("education", "advice", "teach")):
        return TreatmentActivityType.PATIENT_EDUCATION.value
    if any(term in text for term in ("medicine", "medication", "prescription")):
        return TreatmentActivityType.MEDICATION_REVIEW.value
    if any(term in text for term in ("monitor", "observation", "surveillance")):
        return TreatmentActivityType.CLINICAL_MONITORING.value
    if any(term in text for term in ("assessment", "evaluate", "evaluation")):
        return TreatmentActivityType.CLINICAL_ASSESSMENT.value
    fallback = {
        "assessment": TreatmentActivityType.CLINICAL_ASSESSMENT.value,
        "preparation": TreatmentActivityType.PREOPERATIVE_ASSESSMENT.value,
        "delivery": TreatmentActivityType.NON_PHARMACOLOGICAL_TREATMENT.value,
        "monitoring": TreatmentActivityType.CLINICAL_MONITORING.value,
        "recovery": TreatmentActivityType.POSTOPERATIVE_MONITORING.value,
        "transition": TreatmentActivityType.DISCHARGE.value,
    }
    return fallback.get(lifecycle_stage, TreatmentActivityType.OTHER.value)


def _parse_domain_assessment(data: JsonDict) -> PathwayDomainAssessment:
    try:
        status = PathwayDomainStatus(_required_text(data, "status"))
    except ValueError as exc:
        raise LLMResponseError("Pathway domain assessment has invalid status") from exc
    return PathwayDomainAssessment(
        domain_id=_required_text(data, "domain_id"),
        status=status,
        evidence_or_reason=_required_text(data, "evidence_or_reason"),
        care_need_ids=_strings(data.get("care_need_ids"), "care_need_ids"),
        activation_condition=str(data.get("activation_condition") or "").strip(),
    )


def _object_list(value: Any, field: str) -> list[JsonDict]:
    if not isinstance(value, list):
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must be an array"
        )
    if any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must contain objects"
        )
    return [dict(item) for item in value]


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(f"ClinicalPathwayArchitectAgent missing {field}")
    return value


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must be an array"
        )
    return [str(item).strip() for item in value if str(item).strip()]


def _required_strings(value: Any, field: str) -> list[str]:
    result = _strings(value, field)
    if not result:
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must not be empty"
        )
    return result


def _positive_int(data: JsonDict, field: str) -> int:
    value = data.get(field)
    if not isinstance(value, int) or value < 1:
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent {field} must be positive"
        )
    return value
