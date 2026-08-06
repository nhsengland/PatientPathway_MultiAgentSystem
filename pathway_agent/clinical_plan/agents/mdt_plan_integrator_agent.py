"""Integrate clinical activities, duplicates, conflicts, and readable plan text."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from pathway_agent.clinical_plan.agents.schemas import (
    ActivityDuplicateDecision,
    ClinicalAgentTeam,
    ConflictSummary,
    SpecialistContribution,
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
    ClinicalActivity,
    ClinicalRequirementsForResourceManagement,
    ClinicalTreatmentPlan,
    TreatmentActivityType,
    TreatmentPath,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    StrictJSONSchema,
    ensure_json_object,
)
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    object_array_schema,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError

SYSTEM_PROMPT = """You are MDTPlanIntegratorAgent. Build one coherent draft treatment plan from the supplied
clinical_pathway_frame, services, MDT and candidate_activities.

Use only exact candidate activity IDs; do not create or rewrite clinical activities. Include every clinically
useful activity by default, including future diagnostics, treatment delivery, monitoring, patient
participation, recovery, discharge and follow-up. Exclude an activity only when it is a true duplicate or is
blocked by a direct safety conflict. Complementary work by different professions is not duplication.

Preserve materially different treatment options as separate treatment_paths. Include option_common
activities in every applicable path and retain conditional activities in the path where their trigger applies.
An active path must not contain conditional activities. A conditional path must retain the exact activation
condition shared by its conditional activities. Copy that condition character-for-character; do not paraphrase it.
Each path must state when it is used, its advantages, trade-offs and review needs, and must reference exact
included activity IDs.

Check the integrated plan against patient_state and selected_services. Relevant phases should form a usable
course of care rather than stop at assessment or referral. If a planned treatment depends on a missing
enabling service or specialist activity, record that gap in clinician_review_items; do not silently write the
missing action into narrative text.

Record genuine duplicates and clinical conflicts auditably. Use a hard safety block only for a direct
contraindication or unsafe incompatibility; place uncertainty in clinician review. Readable plan sections must
summarise included activities without internal IDs or new actions. Preserve each activity's patient
participation and communication or consent details.

Return one JSON object matching required_output. Use empty duplicate/conflict arrays when none exist. The plan
remains a draft requiring clinician validation."""


REQUIRED_OUTPUT: JsonDict = {
    "patient_summary": "concise case summary",
    "mdt_summary": "how the MDT contributions combine",
    "included_activity_ids": ["exact candidate activity IDs"],
    "treatment_paths": [
        {
            "path_id": "stable path ID",
            "path_name": "path name",
            "when_to_use": "patient-specific indication or condition",
            "path_status": "active or conditional",
            "activation_condition": "empty for active; exact trigger for conditional",
            "activity_ids": ["exact included activity IDs for this path"],
            "advantages": [],
            "tradeoffs_or_limitations": [],
            "clinician_review_items": [],
        }
    ],
    "duplicate_activities": [],
    "primary_treatment_plan": [
        {
            "text": "concise action",
            "source_activity_ids": ["exact included activity IDs"],
        }
    ],
    "monitoring_and_escalation": [
        {
            "text": "concise monitoring/escalation action",
            "source_activity_ids": ["exact included activity IDs"],
        }
    ],
    "post_treatment_or_follow_up_plan": [
        {
            "text": "concise recovery/follow-up action",
            "source_activity_ids": ["exact included activity IDs"],
        }
    ],
    "clinician_review_items": [],
    "conflict_summaries": [],
}


def _build_output_schema(
    *,
    candidate_activity_ids: list[str],
    selected_agent_ids: list[str],
) -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    add_string_enum_definition(
        schema,
        "candidate_activity_id",
        candidate_activity_ids,
    )
    add_string_enum_definition(schema, "selected_agent_id", selected_agent_ids)

    properties["included_activity_ids"] = ref_array_schema(
        "candidate_activity_id",
        "Exact candidate activity IDs selected for integration",
        min_items=1,
    )
    properties["treatment_paths"]["minItems"] = 1
    path_properties = properties["treatment_paths"]["items"]["properties"]
    path_properties["path_status"] = string_schema(enum=["active", "conditional"])
    path_properties["activity_ids"] = ref_array_schema(
        "candidate_activity_id",
        "Exact included activity IDs assigned to this treatment path",
        min_items=1,
    )

    properties["duplicate_activities"] = object_array_schema(
        {
            "duplicate_activity_id": schema_ref("candidate_activity_id"),
            "canonical_activity_id": schema_ref("candidate_activity_id"),
            "reason": string_schema("Auditable duplicate decision"),
        },
        description="Genuine duplicate activity decisions; empty when none",
    )
    properties["conflict_summaries"] = object_array_schema(
        {
            "agents_involved": ref_array_schema(
                "selected_agent_id",
                "Exact selected agent IDs involved in the conflict",
            ),
            "clinical_issue": string_schema("Patient-specific clinical conflict"),
            "recommended_resolution": string_schema(
                "Bounded recommended resolution requiring clinician review"
            ),
            "hard_safety_block": {"type": "boolean"},
            "affected_activity_ids": ref_array_schema(
                "candidate_activity_id",
                "Exact candidate activity IDs affected by the conflict",
            ),
        },
        description="Genuine clinical conflicts; empty when none",
    )

    for section_name in (
        "primary_treatment_plan",
        "monitoring_and_escalation",
        "post_treatment_or_follow_up_plan",
    ):
        narrative_properties = properties[section_name]["items"]["properties"]
        narrative_properties["source_activity_ids"] = ref_array_schema(
            "candidate_activity_id",
            "Exact included activity IDs grounding this narrative",
            min_items=1,
        )
    properties["primary_treatment_plan"]["minItems"] = 1
    return StrictJSONSchema(
        name="mdt_plan_integration",
        description="Strict output contract for MDTPlanIntegratorAgent",
        schema=schema,
    )


class MDTPlanIntegratorAgent:
    """Make final activity inclusion, duplicate, conflict, and narrative decisions."""

    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "mdt-plan-integrator-v7.0.0"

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
            self.llm_client.complete_json(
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
        _validate_pathway_coverage(
            activities,
            pathway_frame,
            blocked_need_ids={
                candidate_by_id[activity_id].care_need_id
                for activity_id in hard_blocked_ids
            },
        )
        treatment_paths = _normalise_path_activation(treatment_paths, activities)
        _validate_path_activation(treatment_paths, activities)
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


def _parse_duplicates(
    value: Any,
    candidates: dict[str, ClinicalActivity],
    included_ids: set[str],
) -> list[ActivityDuplicateDecision]:
    if not isinstance(value, list):
        raise LLMResponseError(
            "MDTPlanIntegratorAgent duplicate_activities must be an array"
        )
    result: list[ActivityDuplicateDecision] = []
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("duplicate_activities must contain JSON objects")
        duplicate_id = _required_text(item, "duplicate_activity_id")
        canonical_id = _required_text(item, "canonical_activity_id")
        _require_known_ids(
            [duplicate_id, canonical_id], candidates, "duplicate_activities"
        )
        if canonical_id not in included_ids:
            raise LLMResponseError(
                f"Duplicate canonical activity is not included: {canonical_id}"
            )
        if duplicate_id == canonical_id:
            raise LLMResponseError("Duplicate and canonical activity IDs must differ")
        result.append(
            ActivityDuplicateDecision(
                duplicate_activity_id=duplicate_id,
                canonical_activity_id=canonical_id,
                reason=_required_text(item, "reason"),
            )
        )
    return result


def _path_referenced_activity_ids(
    value: Any,
    candidates: dict[str, ClinicalActivity],
) -> list[str]:
    """Treat an exact path reference as authoritative inclusion evidence."""

    if not isinstance(value, list):
        raise LLMResponseError(
            "MDTPlanIntegratorAgent treatment_paths must be an array"
        )
    result: list[str] = []
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("treatment_paths must contain JSON objects")
        activity_ids = _strings(item.get("activity_ids"), "activity_ids")
        _require_known_ids(activity_ids, candidates, "treatment_paths.activity_ids")
        result.extend(activity_ids)
    return _dedupe(result)


def _parse_treatment_paths(
    value: Any,
    candidates: dict[str, ClinicalActivity],
    included_ids: set[str],
    *,
    excluded_ids: set[str] | None = None,
) -> list[TreatmentPath]:
    if not isinstance(value, list) or not value:
        raise LLMResponseError(
            "MDTPlanIntegratorAgent treatment_paths must be a non-empty array"
        )
    result: list[TreatmentPath] = []
    excluded_ids = excluded_ids or set()
    path_ids: set[str] = set()
    referenced_ids: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("treatment_paths must contain JSON objects")
        path_id = _required_text(item, "path_id")
        if path_id in path_ids:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent returned duplicate treatment path: {path_id}"
            )
        path_ids.add(path_id)
        activity_ids = _strings(item.get("activity_ids"), "activity_ids")
        if not activity_ids:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent treatment path {path_id} has no activities"
            )
        _require_known_ids(activity_ids, candidates, "treatment_paths.activity_ids")
        activity_ids = [
            activity_id
            for activity_id in activity_ids
            if activity_id not in excluded_ids
        ]
        if not activity_ids:
            continue
        unknown_included = set(activity_ids) - included_ids
        if unknown_included:
            raise LLMResponseError(
                f"Treatment path {path_id} references excluded activities: "
                f"{sorted(unknown_included)}"
            )
        path = TreatmentPath(
            path_id=path_id,
            path_name=_required_text(item, "path_name"),
            when_to_use=_required_text(item, "when_to_use"),
            path_status=_required_text(item, "path_status"),
            activation_condition=str(item.get("activation_condition") or "").strip(),
            activity_ids=activity_ids,
            advantages=_strings(item.get("advantages"), "advantages"),
            tradeoffs_or_limitations=_strings(
                item.get("tradeoffs_or_limitations"),
                "tradeoffs_or_limitations",
            ),
            clinician_review_items=_strings(
                item.get("clinician_review_items"),
                "clinician_review_items",
            ),
        )
        path.validate()
        result.append(path)
        referenced_ids.update(activity_ids)
    missing_ids = included_ids - referenced_ids
    if not result:
        active_ids = [
            activity_id
            for activity_id in sorted(included_ids)
            if candidates[activity_id].activation_status
            == ActivityActivationStatus.ACTIVE
        ]
        if active_ids:
            result.append(
                TreatmentPath(
                    path_id="path_active_frozen",
                    path_name="Active frozen clinical pathway",
                    when_to_use="The active clinical plan remains in force.",
                    path_status="active",
                    activation_condition="",
                    activity_ids=active_ids,
                )
            )
            referenced_ids.update(active_ids)
        conditional_by_trigger: dict[str, list[str]] = {}
        for activity_id in sorted(included_ids - referenced_ids):
            activity = candidates[activity_id]
            conditional_by_trigger.setdefault(
                activity.activation_condition,
                [],
            ).append(activity_id)
        for index, (condition, activity_ids) in enumerate(
            conditional_by_trigger.items(),
            start=1,
        ):
            result.append(
                TreatmentPath(
                    path_id=f"path_conditional_frozen_{index}",
                    path_name="Conditional frozen clinical pathway",
                    when_to_use=condition,
                    path_status="conditional",
                    activation_condition=condition,
                    activity_ids=activity_ids,
                )
            )
            referenced_ids.update(activity_ids)
        missing_ids = included_ids - referenced_ids
    for activity_id in sorted(missing_ids):
        activity = candidates[activity_id]
        target: TreatmentPath | None = None
        if activity.activation_status == ActivityActivationStatus.CONDITIONAL:
            target = next(
                (
                    path
                    for path in result
                    if path.path_status == "conditional"
                    and path.activation_condition == activity.activation_condition
                ),
                None,
            )
        else:
            target = next(
                (path for path in result if path.path_status == "active"),
                None,
            )
        # A later activation normalisation pass will split a conditional
        # activity out if no matching conditional path exists yet.
        target = target or result[0]
        target.activity_ids.append(activity_id)
    return result


def _parse_conflicts(
    value: Any,
    candidates: dict[str, ClinicalActivity],
) -> list[ConflictSummary]:
    if not isinstance(value, list):
        raise LLMResponseError(
            "MDTPlanIntegratorAgent conflict_summaries must be an array"
        )
    result: list[ConflictSummary] = []
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("conflict_summaries must contain JSON objects")
        agents = _strings(item.get("agents_involved", []), "agents_involved")
        affected = _strings(
            item.get("affected_activity_ids", []), "affected_activity_ids"
        )
        clinical_issue = str(item.get("clinical_issue") or "").strip()
        resolution = str(item.get("recommended_resolution") or "").strip()
        hard_safety_block = item.get("hard_safety_block", False)
        if not isinstance(hard_safety_block, bool):
            raise LLMResponseError(
                "MDTPlanIntegratorAgent hard_safety_block must be boolean"
            )
        if not any((agents, affected, clinical_issue, resolution, hard_safety_block)):
            continue
        _require_known_ids(affected, candidates, "affected_activity_ids")
        conflict = ConflictSummary(
            agents_involved=agents,
            clinical_issue=_required_text(item, "clinical_issue"),
            recommended_resolution=_required_text(item, "recommended_resolution"),
            hard_safety_block=hard_safety_block,
            affected_activity_ids=affected,
        )
        conflict.validate()
        result.append(conflict)
    return result


def _resource_requirements(
    activities: list[ClinicalActivity],
) -> ClinicalRequirementsForResourceManagement:
    active_activities = [
        activity
        for activity in activities
        if activity.activation_status == ActivityActivationStatus.ACTIVE
    ]
    conditional_activities = [
        activity
        for activity in activities
        if activity.activation_status == ActivityActivationStatus.CONDITIONAL
    ]
    procedure_types = {
        TreatmentActivityType.SURGERY,
        TreatmentActivityType.PROCEDURE,
        TreatmentActivityType.ANAESTHESIA,
    }
    diagnostic_types = {
        TreatmentActivityType.DIAGNOSTIC_TEST,
        TreatmentActivityType.LABORATORY_TEST,
        TreatmentActivityType.DIAGNOSTIC_IMAGING,
        TreatmentActivityType.DIAGNOSTIC_RESULT_REVIEW,
    }
    medication_types = {
        TreatmentActivityType.MEDICATION,
        TreatmentActivityType.MEDICATION_RECONCILIATION,
        TreatmentActivityType.MEDICATION_PRESCRIPTION,
        TreatmentActivityType.MEDICATION_ADMINISTRATION,
        TreatmentActivityType.MEDICATION_REVIEW,
        TreatmentActivityType.VTE_PROPHYLAXIS,
    }
    recovery_types = {
        TreatmentActivityType.POST_ANAESTHETIC_RECOVERY,
        TreatmentActivityType.POSTOPERATIVE_MONITORING,
        TreatmentActivityType.REHABILITATION,
    }
    return ClinicalRequirementsForResourceManagement(
        required_clinical_settings=_dedupe(
            activity.clinical_setting_or_location_need for activity in active_activities
        ),
        required_procedure_capabilities=_dedupe(
            item
            for activity in active_activities
            if activity.activity_type in procedure_types
            for item in activity.resource_needs_for_next_layer
        ),
        required_diagnostics=_dedupe(
            activity.activity_name
            for activity in active_activities
            if activity.activity_type in diagnostic_types
        ),
        required_medication_support=_dedupe(
            activity.responsible_service
            for activity in active_activities
            if activity.activity_type in medication_types
        ),
        required_monitoring=_dedupe(
            item for activity in active_activities for item in activity.monitoring
        ),
        required_recovery_support=_dedupe(
            item
            for activity in active_activities
            if activity.activity_type in recovery_types
            for item in [
                activity.clinical_setting_or_location_need,
                *activity.resource_needs_for_next_layer,
            ]
        ),
        required_patient_support=_dedupe(
            item
            for activity in active_activities
            for item in activity.patient_participation
        ),
        required_communication_or_consent_support=_dedupe(
            item
            for activity in active_activities
            for item in activity.communication_or_consent_requirements
        ),
        timing_requirements=_dedupe(activity.timing for activity in active_activities),
        dependencies=_dedupe(
            item for activity in active_activities for item in activity.dependencies
        ),
        conditional_requirements=[
            {
                "activity_id": activity.activity_id,
                "care_need_id": activity.care_need_id,
                "activation_status": activity.activation_status.value,
                "activation_condition": activity.activation_condition,
                "clinical_setting_or_location_need": activity.clinical_setting_or_location_need,
                "resource_needs_for_next_layer": list(
                    activity.resource_needs_for_next_layer
                ),
            }
            for activity in conditional_activities
        ],
    )


def _require_known_ids(
    values: list[str],
    candidates: dict[str, ClinicalActivity],
    field: str,
) -> None:
    unknown = set(values) - set(candidates)
    if unknown:
        raise LLMResponseError(
            f"MDTPlanIntegratorAgent {field} contains unknown IDs: {sorted(unknown)}"
        )


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(
            f"MDTPlanIntegratorAgent missing required field: {field}"
        )
    return value


def _required_strings(value: Any, field: str) -> list[str]:
    result = _strings(value, field)
    if not result:
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must not be empty")
    return result


def _validate_pathway_coverage(
    activities: list[ClinicalActivity],
    pathway_frame: ClinicalPathwayFrame,
    *,
    blocked_need_ids: set[str] | None = None,
) -> None:
    covered_need_ids = {item.care_need_id for item in activities}
    blocked_need_ids = blocked_need_ids or set()
    missing = [
        need.need_id
        for need in pathway_frame.active_service_needs()
        if need.need_id not in covered_need_ids and need.need_id not in blocked_need_ids
    ]
    if missing:
        raise LLMResponseError(
            "MDTPlanIntegratorAgent left active pathway care needs without activities: "
            f"{sorted(missing)}"
        )


def _validate_path_activation(
    paths: list[TreatmentPath],
    activities: list[ClinicalActivity],
) -> None:
    activity_by_id = {item.activity_id: item for item in activities}
    for path in paths:
        conditional = [
            activity_by_id[activity_id]
            for activity_id in path.activity_ids
            if activity_by_id[activity_id].activation_status
            == ActivityActivationStatus.CONDITIONAL
        ]
        if path.path_status == "active" and conditional:
            raise LLMResponseError(
                f"Active treatment path {path.path_id} contains conditional activities"
            )
        if path.path_status == "conditional":
            if not conditional:
                raise LLMResponseError(
                    f"Conditional treatment path {path.path_id} has no conditional activity"
                )
            conditions = {item.activation_condition for item in conditional}
            if len(conditions) == 1:
                path.activation_condition = next(iter(conditions))
            else:
                raise LLMResponseError(
                    f"Treatment path {path.path_id} mixes multiple activation conditions: "
                    f"{sorted(conditions)}"
                )


def _normalise_path_activation(
    paths: list[TreatmentPath],
    activities: list[ClinicalActivity],
) -> list[TreatmentPath]:
    """Separate conditional activities from active paths without rewriting care."""

    activity_by_id = {item.activity_id: item for item in activities}
    result: list[TreatmentPath] = []
    pending: dict[str, tuple[list[str], TreatmentPath]] = {}
    used_path_ids: set[str] = set()

    def add(path: TreatmentPath) -> None:
        if path.path_id in used_path_ids:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent returned duplicate treatment path: {path.path_id}"
            )
        used_path_ids.add(path.path_id)
        result.append(path)

    for path in paths:
        active_ids = [
            activity_id
            for activity_id in path.activity_ids
            if activity_by_id[activity_id].activation_status
            == ActivityActivationStatus.ACTIVE
        ]
        conditional_by_trigger: dict[str, list[str]] = {}
        for activity_id in path.activity_ids:
            activity = activity_by_id[activity_id]
            if activity.activation_status == ActivityActivationStatus.CONDITIONAL:
                conditional_by_trigger.setdefault(
                    activity.activation_condition, []
                ).append(activity_id)

        if path.path_status == "active":
            if active_ids:
                path.activity_ids = active_ids
                path.activation_condition = ""
                add(path)
            for condition, activity_ids in conditional_by_trigger.items():
                prior_ids, source = pending.setdefault(condition, ([], path))
                prior_ids.extend(
                    activity_id
                    for activity_id in activity_ids
                    if activity_id not in prior_ids
                )
            continue

        if not conditional_by_trigger:
            # A conditional label without conditional content is purely a model
            # classification error; preserve the path as active.
            path.path_status = "active"
            path.activation_condition = ""
            add(path)
            continue

        for index, (condition, conditional_ids) in enumerate(
            conditional_by_trigger.items(), start=1
        ):
            split_path = (
                path
                if len(conditional_by_trigger) == 1
                else TreatmentPath(
                    path_id=f"{path.path_id}__trigger_{index}",
                    path_name=path.path_name,
                    when_to_use=condition,
                    path_status="conditional",
                    activation_condition=condition,
                    activity_ids=[],
                    advantages=list(path.advantages),
                    tradeoffs_or_limitations=list(path.tradeoffs_or_limitations),
                    clinician_review_items=list(path.clinician_review_items),
                )
            )
            split_path.path_status = "conditional"
            split_path.activation_condition = condition
            split_path.when_to_use = condition
            split_path.activity_ids = list(
                dict.fromkeys([*active_ids, *conditional_ids])
            )
            add(split_path)

    conditional_path_by_trigger = {
        path.activation_condition: path
        for path in result
        if path.path_status == "conditional"
    }
    for index, (condition, (activity_ids, source)) in enumerate(
        pending.items(), start=1
    ):
        existing = conditional_path_by_trigger.get(condition)
        if existing is not None:
            existing.activity_ids = list(
                dict.fromkeys([*existing.activity_ids, *activity_ids])
            )
            continue
        path_id = f"{source.path_id}__conditional_{index}"
        while path_id in used_path_ids:
            path_id += "_x"
        generated = TreatmentPath(
            path_id=path_id,
            path_name=f"Conditional branch — {source.path_name}",
            when_to_use=condition,
            path_status="conditional",
            activation_condition=condition,
            activity_ids=activity_ids,
            advantages=list(source.advantages),
            tradeoffs_or_limitations=list(source.tradeoffs_or_limitations),
            clinician_review_items=[
                *source.clinician_review_items,
                "Conditional activities were separated from the active path by schema validation.",
            ],
        )
        add(generated)
        conditional_path_by_trigger[condition] = generated
    return result


def _narrative_strings(
    value: Any,
    field: str,
    activity_ids: set[str],
) -> list[str]:
    result = _strings(value, field)
    readable: list[str] = []
    for item in result:
        if item in activity_ids:
            continue
        for activity_id in sorted(activity_ids, key=len, reverse=True):
            item = item.replace(activity_id, "")
        item = re.sub(r"\(\s*\)", "", item)
        item = re.sub(r"\s+", " ", item).strip()
        if item:
            readable.append(item)
    return _dedupe(readable)


def _narrative_items(
    value: Any,
    field: str,
    activity_ids: set[str],
    *,
    excluded_activity_ids: set[str] | None = None,
) -> list[JsonDict]:
    if not isinstance(value, list):
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must be an array")
    result: list[JsonDict] = []
    excluded_activity_ids = excluded_activity_ids or set()
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent {field} must contain narrative objects"
            )
        text = str(item.get("text") or "").strip()
        source_ids = _strings(
            item.get("source_activity_ids"), f"{field}.source_activity_ids"
        )
        if not text or not source_ids:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent {field} narrative requires text and sources"
            )
        unknown = set(source_ids) - activity_ids - excluded_activity_ids
        if unknown:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent {field} references unavailable activities: {sorted(unknown)}"
            )
        source_ids = [
            activity_id for activity_id in source_ids if activity_id in activity_ids
        ]
        if source_ids:
            result.append({"text": text, "source_activity_ids": source_ids})
    return result


def _required_narrative_items(
    value: Any,
    field: str,
    activity_ids: set[str],
    *,
    excluded_activity_ids: set[str] | None = None,
    fallback: Iterable[JsonDict] = (),
) -> list[JsonDict]:
    result = _narrative_items(
        value,
        field,
        activity_ids,
        excluded_activity_ids=excluded_activity_ids,
    )
    if not result:
        result = [dict(item) for item in fallback]
    if not result:
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must not be empty")
    return result


def _required_narrative_strings(
    value: Any,
    field: str,
    activity_ids: set[str],
    *,
    fallback: Iterable[str] = (),
) -> list[str]:
    result = _narrative_strings(value, field, activity_ids)
    if not result:
        result = _dedupe(str(item).strip() for item in fallback if str(item).strip())
    if not result:
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must not be empty")
    return result


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise LLMResponseError(f"MDTPlanIntegratorAgent {field} must be an array")
    return _dedupe(str(item).strip() for item in value if str(item).strip())


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return result
