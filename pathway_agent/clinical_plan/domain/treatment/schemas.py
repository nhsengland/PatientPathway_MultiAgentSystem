"""Activity-centred schemas for the clinical treatment plan."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pathway_agent.shared.ids import utc_now_iso
from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import (
    DRAFT_REQUIRES_CLINICIAN_VALIDATION,
    SCHEMA_VERSION,
    SchemaValidationError,
)


class TreatmentActivityType(str, Enum):
    CLINICAL_ASSESSMENT = "clinical_assessment"
    SPECIALIST_REVIEW = "specialist_review"
    DIAGNOSTIC_TEST = "diagnostic_test"
    LABORATORY_TEST = "laboratory_test"
    DIAGNOSTIC_IMAGING = "diagnostic_imaging"
    DIAGNOSTIC_RESULT_REVIEW = "diagnostic_result_review"
    MEDICATION_RECONCILIATION = "medication_reconciliation"
    MEDICATION = "medication"
    MEDICATION_PRESCRIPTION = "medication_prescription"
    MEDICATION_ADMINISTRATION = "medication_administration"
    MEDICATION_REVIEW = "medication_review"
    NON_PHARMACOLOGICAL_TREATMENT = "non_pharmacological_treatment"
    NURSING_CARE = "nursing_care"
    NURSING_MONITORING = "nursing_monitoring"
    CLINICAL_MONITORING = "clinical_monitoring"
    PAIN_MANAGEMENT = "pain_management"
    VTE_PROPHYLAXIS = "vte_prophylaxis"
    FLUID_NUTRITION_MANAGEMENT = "fluid_nutrition_management"
    PREOPERATIVE_ASSESSMENT = "preoperative_assessment"
    PREOPERATIVE_PREPARATION = "preoperative_preparation"
    ANAESTHESIA = "anaesthesia"
    SURGERY = "surgery"
    PROCEDURE = "procedure"
    POST_ANAESTHETIC_RECOVERY = "post_anaesthetic_recovery"
    POSTOPERATIVE_MONITORING = "postoperative_monitoring"
    REHABILITATION = "rehabilitation"
    DISCHARGE = "discharge"
    FOLLOW_UP = "follow_up"
    SAFETY_NETTING = "safety_netting"
    PALLIATIVE_OR_SUPPORTIVE_CARE = "palliative_or_supportive_care"
    SHARED_DECISION_MAKING = "shared_decision_making"
    CONSENT_AND_CAPACITY = "consent_and_capacity"
    PATIENT_EDUCATION = "patient_education"
    SUPPORTED_SELF_MANAGEMENT = "supported_self_management"
    OTHER = "other"


class ActivityIntegrationStatus(str, Enum):
    INCLUDED = "included"
    INCLUDED_WITH_CLINICIAN_REVIEW = "included_with_clinician_review"
    BLOCKED_BY_HARD_SAFETY_ISSUE = "blocked_by_hard_safety_issue"


class ActivityDecisionStatus(str, Enum):
    RECOMMENDED = "recommended"
    PENDING_RESPONSIBLE_CLINICIAN_CONFIRMATION = (
        "pending_responsible_clinician_confirmation"
    )
    PENDING_PATIENT_DECISION_OR_CONSENT = "pending_patient_decision_or_consent"
    CONFIRMED = "confirmed"
    NOT_APPLICABLE = "not_applicable"


class ActivityActivationStatus(str, Enum):
    ACTIVE = "active"
    CONDITIONAL = "conditional"


class ActivityDurationStatus(str, Enum):
    ESTIMATED = "estimated"
    NOT_APPLICABLE = "not_applicable"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class ActivityDuration:
    """Resource-independent duration metadata shared by every activity type."""

    status: ActivityDurationStatus = ActivityDurationStatus.UNKNOWN
    minutes_per_occurrence: int | None = None
    occurrence_count: int | None = None
    estimation_rationale: str = ""

    def validate(self) -> None:
        if (
            not isinstance(self.estimation_rationale, str)
            or not self.estimation_rationale.strip()
        ):
            raise SchemaValidationError(
                "ActivityDuration.estimation_rationale must be non-empty"
            )
        status = (
            self.status.value
            if isinstance(self.status, ActivityDurationStatus)
            else str(self.status)
        )
        if status not in {item.value for item in ActivityDurationStatus}:
            raise SchemaValidationError("ActivityDuration has invalid status")
        if self.minutes_per_occurrence is not None and (
            isinstance(self.minutes_per_occurrence, bool)
            or not isinstance(self.minutes_per_occurrence, int)
            or self.minutes_per_occurrence < 1
        ):
            raise SchemaValidationError(
                "ActivityDuration.minutes_per_occurrence must be a positive integer or null"
            )
        if self.occurrence_count is not None and (
            isinstance(self.occurrence_count, bool)
            or not isinstance(self.occurrence_count, int)
            or self.occurrence_count < 1
        ):
            raise SchemaValidationError(
                "ActivityDuration.occurrence_count must be a positive integer or null"
            )
        if status == ActivityDurationStatus.ESTIMATED.value:
            if self.minutes_per_occurrence is None:
                raise SchemaValidationError(
                    "Estimated ActivityDuration requires minutes_per_occurrence"
                )
            return
        if self.minutes_per_occurrence is not None:
            raise SchemaValidationError(
                "Only estimated ActivityDuration may include minutes_per_occurrence"
            )
        if (
            status == ActivityDurationStatus.NOT_APPLICABLE.value
            and self.occurrence_count is not None
        ):
            raise SchemaValidationError(
                "Not-applicable ActivityDuration cannot include occurrence_count"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class InvestigationDetail:
    detail_type: str
    test_or_specimen: str
    urgency: str
    ordering_responsibility: str
    performance_responsibility: str
    interpretation_responsibility: str
    action_responsibility: str

    def validate(self) -> None:
        if self.detail_type != "investigation":
            raise SchemaValidationError(
                "InvestigationDetail.detail_type must be investigation"
            )
        if not all(
            str(item).strip()
            for item in [
                self.test_or_specimen,
                self.urgency,
                self.ordering_responsibility,
                self.performance_responsibility,
                self.interpretation_responsibility,
                self.action_responsibility,
            ]
        ):
            raise SchemaValidationError(
                "InvestigationDetail requires all responsibilities"
            )


@dataclass(slots=True)
class MedicationDetail:
    detail_type: str
    therapeutic_intent: str
    medicine_or_class: str
    prescribing_responsibility: str
    administration_responsibility: str
    timing_window: str
    adjustment_or_stop_rules: list[str]
    order_specificity: str
    protocol_reference_ids: list[str]

    def validate(self) -> None:
        if self.detail_type != "medication":
            raise SchemaValidationError(
                "MedicationDetail.detail_type must be medication"
            )
        if not all(
            str(item).strip()
            for item in [
                self.therapeutic_intent,
                self.medicine_or_class,
                self.prescribing_responsibility,
                self.administration_responsibility,
                self.timing_window,
            ]
        ):
            raise SchemaValidationError(
                "MedicationDetail requires treatment responsibilities"
            )
        if self.order_specificity not in {
            "therapeutic_intent_or_class",
            "exact_protocol_order",
        }:
            raise SchemaValidationError(
                "MedicationDetail has invalid order specificity"
            )
        if (
            self.order_specificity == "exact_protocol_order"
            and not self.protocol_reference_ids
        ):
            raise SchemaValidationError(
                "Exact medication orders require protocol references"
            )


@dataclass(slots=True)
class MonitoringDetail:
    detail_type: str
    parameters: list[str]
    frequency: str
    duration: str
    targets: list[str]

    def validate(self) -> None:
        if self.detail_type != "monitoring":
            raise SchemaValidationError(
                "MonitoringDetail.detail_type must be monitoring"
            )
        if not self.parameters or not self.frequency or not self.duration:
            raise SchemaValidationError(
                "MonitoringDetail requires parameters, frequency and duration"
            )


@dataclass(slots=True)
class ProcedureDetail:
    detail_type: str
    indication: str
    approach: str
    contingency_plan: list[str]
    intraoperative_or_procedural_decisions: list[str]
    specimen_disposition: list[str]

    def validate(self) -> None:
        if self.detail_type != "procedure":
            raise SchemaValidationError("ProcedureDetail.detail_type must be procedure")
        if not self.indication or not self.approach:
            raise SchemaValidationError(
                "ProcedureDetail requires indication and approach"
            )


@dataclass(slots=True)
class NursingCareDetail:
    detail_type: str
    care_components: list[str]
    frequency: str
    documentation_requirements: list[str]
    handover_requirements: list[str]

    def validate(self) -> None:
        if self.detail_type != "nursing_care":
            raise SchemaValidationError(
                "NursingCareDetail.detail_type must be nursing_care"
            )
        if not self.care_components or not self.frequency:
            raise SchemaValidationError(
                "NursingCareDetail requires components and frequency"
            )


@dataclass(slots=True)
class FluidNutritionDetail:
    detail_type: str
    indication: str
    strategy: str
    balance_or_nutrition_targets: list[str]
    review_conditions: list[str]
    order_specificity: str
    protocol_reference_ids: list[str]

    def validate(self) -> None:
        if self.detail_type != "fluid_nutrition":
            raise SchemaValidationError(
                "FluidNutritionDetail.detail_type must be fluid_nutrition"
            )
        if not self.indication or not self.strategy:
            raise SchemaValidationError(
                "FluidNutritionDetail requires indication and strategy"
            )
        if self.order_specificity not in {
            "therapeutic_intent_or_class",
            "exact_protocol_order",
        }:
            raise SchemaValidationError(
                "FluidNutritionDetail has invalid order specificity"
            )
        if (
            self.order_specificity == "exact_protocol_order"
            and not self.protocol_reference_ids
        ):
            raise SchemaValidationError(
                "Exact fluid or nutrition orders require protocol references"
            )


@dataclass(slots=True)
class DischargeFollowUpDetail:
    detail_type: str
    readiness_criteria: list[str]
    education_items: list[str]
    follow_up_actions: list[str]
    safety_netting: list[str]

    def validate(self) -> None:
        if self.detail_type != "discharge_follow_up":
            raise SchemaValidationError(
                "DischargeFollowUpDetail.detail_type must be discharge_follow_up"
            )
        if not any(
            [
                self.readiness_criteria,
                self.education_items,
                self.follow_up_actions,
                self.safety_netting,
            ]
        ):
            raise SchemaValidationError("DischargeFollowUpDetail cannot be empty")


@dataclass(slots=True)
class GenericActivityDetail:
    detail_type: str
    description: str
    delivery_requirements: list[str]

    def validate(self) -> None:
        if self.detail_type != "generic" or not self.description:
            raise SchemaValidationError("GenericActivityDetail requires description")


ClinicalActivityDetail = (
    InvestigationDetail
    | MedicationDetail
    | MonitoringDetail
    | ProcedureDetail
    | NursingCareDetail
    | FluidNutritionDetail
    | DischargeFollowUpDetail
    | GenericActivityDetail
)


@dataclass(slots=True)
class ClinicalActivity:
    """One concrete clinical activity proposed by a selected ClinicalAgent."""

    activity_id: str
    care_need_id: str
    phase_id: str
    activity_name: str
    activity_type: TreatmentActivityType
    treatment_option_id: str
    responsible_agent_id: str
    responsible_service: str
    domain_ids: list[str]
    semantic_scope_key: str
    accountability_role: str
    source_specificity: str
    clinical_purpose: str
    clinical_rationale: str
    decision_status: ActivityDecisionStatus
    activation_status: ActivityActivationStatus
    activation_condition: str
    sequence: int
    timing: str
    activity_duration: ActivityDuration = field(
        default_factory=ActivityDuration,
        kw_only=True,
    )
    clinical_setting_or_location_need: str
    patient_participation: list[str]
    communication_or_consent_requirements: list[str]
    prerequisites: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    completion_criteria: list[str] = field(default_factory=list)
    monitoring: list[str] = field(default_factory=list)
    escalation_criteria: list[str] = field(default_factory=list)
    evidence_references: list[str] = field(default_factory=list)
    resource_needs_for_next_layer: list[str] = field(default_factory=list)
    clinician_review_items: list[str] = field(default_factory=list)
    activity_detail: ClinicalActivityDetail = field(
        default_factory=lambda: GenericActivityDetail(
            detail_type="generic",
            description="Clinical activity detail",
            delivery_requirements=[],
        )
    )
    integration_status: ActivityIntegrationStatus = (
        ActivityIntegrationStatus.INCLUDED_WITH_CLINICIAN_REVIEW
    )

    def validate(self) -> None:
        required = {
            "activity_id": self.activity_id,
            "care_need_id": self.care_need_id,
            "phase_id": self.phase_id,
            "activity_name": self.activity_name,
            "treatment_option_id": self.treatment_option_id,
            "responsible_agent_id": self.responsible_agent_id,
            "responsible_service": self.responsible_service,
            "semantic_scope_key": self.semantic_scope_key,
            "accountability_role": self.accountability_role,
            "source_specificity": self.source_specificity,
            "clinical_purpose": self.clinical_purpose,
            "clinical_rationale": self.clinical_rationale,
            "timing": self.timing,
            "clinical_setting_or_location_need": self.clinical_setting_or_location_need,
        }
        missing = [name for name, value in required.items() if not str(value).strip()]
        if missing:
            raise SchemaValidationError(
                f"ClinicalActivity missing required fields: {', '.join(missing)}"
            )
        if self.sequence < 1:
            raise SchemaValidationError(
                f"ClinicalActivity {self.activity_id} sequence must be positive"
            )
        if not self.domain_ids:
            raise SchemaValidationError(
                f"ClinicalActivity {self.activity_id} requires domain_ids"
            )
        if self.source_specificity not in {
            "patient_evidence",
            "versioned_protocol",
            "professional_standard",
            "responsible_clinician_confirmation_required",
        }:
            raise SchemaValidationError(
                f"ClinicalActivity {self.activity_id} has invalid source_specificity"
            )
        if (
            self.activation_status == ActivityActivationStatus.CONDITIONAL
            and not self.activation_condition
        ):
            raise SchemaValidationError(
                f"Conditional activity {self.activity_id} requires activation_condition"
            )
        if not self.completion_criteria:
            raise SchemaValidationError(
                f"ClinicalActivity {self.activity_id} requires completion criteria"
            )
        self.activity_duration.validate()
        self.activity_detail.validate()
        patient_facing_types = {
            TreatmentActivityType.SHARED_DECISION_MAKING,
            TreatmentActivityType.CONSENT_AND_CAPACITY,
            TreatmentActivityType.PATIENT_EDUCATION,
            TreatmentActivityType.SUPPORTED_SELF_MANAGEMENT,
        }
        if (
            self.activity_type in patient_facing_types
            and not self.patient_participation
        ):
            raise SchemaValidationError(
                f"ClinicalActivity {self.activity_id} requires patient participation details"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ClinicalRequirementsForResourceManagement:
    """Human-readable projection of resource-relevant clinical intent.

    Resource planning consumes ``FrozenClinicalPlanHandoffV7``; this projection
    remains part of the clinician-facing treatment-plan output only.
    """

    required_clinical_settings: list[str] = field(default_factory=list)
    required_procedure_capabilities: list[str] = field(default_factory=list)
    required_diagnostics: list[str] = field(default_factory=list)
    required_medication_support: list[str] = field(default_factory=list)
    required_monitoring: list[str] = field(default_factory=list)
    required_recovery_support: list[str] = field(default_factory=list)
    required_patient_support: list[str] = field(default_factory=list)
    required_communication_or_consent_support: list[str] = field(default_factory=list)
    timing_requirements: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    conditional_requirements: list[JsonDict] = field(default_factory=list)

    def to_dict(self) -> JsonDict:
        return to_jsonable(self)


@dataclass(slots=True)
class TreatmentPath:
    """One supported treatment option assembled from candidate activities."""

    path_id: str
    path_name: str
    when_to_use: str
    path_status: str
    activation_condition: str
    activity_ids: list[str]
    advantages: list[str] = field(default_factory=list)
    tradeoffs_or_limitations: list[str] = field(default_factory=list)
    clinician_review_items: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.path_id or not self.path_name or not self.when_to_use:
            raise SchemaValidationError(
                "TreatmentPath requires path_id, path_name and when_to_use"
            )
        if self.path_status not in {"active", "conditional"}:
            raise SchemaValidationError(
                f"TreatmentPath {self.path_id} has invalid path_status"
            )
        if self.path_status == "conditional" and not self.activation_condition:
            raise SchemaValidationError(
                f"Conditional TreatmentPath {self.path_id} requires activation_condition"
            )
        if not self.activity_ids:
            raise SchemaValidationError(
                f"TreatmentPath {self.path_id} requires activity_ids"
            )
        if len(self.activity_ids) != len(set(self.activity_ids)):
            raise SchemaValidationError(
                f"TreatmentPath {self.path_id} contains duplicate activity_ids"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ClinicalTreatmentPlan:
    """Final output assembled from MDTPlanIntegratorAgent decisions."""

    case_id: str
    diagnosis_for_planning: list[str]
    patient_summary: str
    selected_services: list[JsonDict]
    selected_agents: list[JsonDict]
    mdt_summary: str
    integrated_activities: list[ClinicalActivity]
    treatment_paths: list[TreatmentPath]
    primary_treatment_plan: list[JsonDict]
    monitoring_and_escalation: list[JsonDict]
    post_treatment_or_follow_up_plan: list[JsonDict]
    clinician_review_items: list[str]
    clinical_requirements_for_next_layer: ClinicalRequirementsForResourceManagement
    activity_integration_decisions: list[JsonDict] = field(default_factory=list)
    conflict_summaries: list[JsonDict] = field(default_factory=list)
    hard_safety_blocks: list[str] = field(default_factory=list)
    validation_status: str = DRAFT_REQUIRES_CLINICIAN_VALIDATION
    requires_clinician_validation: bool = True
    generated_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not self.case_id or not self.diagnosis_for_planning:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan requires case_id and diagnosis_for_planning"
            )
        if not self.selected_services or not self.selected_agents:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan requires selected services and agents"
            )
        if not self.integrated_activities or not self.primary_treatment_plan:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan requires activities and a primary plan"
            )
        if self.validation_status != DRAFT_REQUIRES_CLINICIAN_VALIDATION:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan must remain a clinician-review draft"
            )
        if not self.requires_clinician_validation:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan must require clinician validation"
            )
        activity_ids = [activity.activity_id for activity in self.integrated_activities]
        if len(activity_ids) != len(set(activity_ids)):
            raise SchemaValidationError(
                "ClinicalTreatmentPlan contains duplicate activity_ids"
            )
        for activity in self.integrated_activities:
            activity.validate()
        if not self.treatment_paths:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan requires at least one treatment path"
            )
        path_ids = [path.path_id for path in self.treatment_paths]
        if len(path_ids) != len(set(path_ids)):
            raise SchemaValidationError(
                "ClinicalTreatmentPlan contains duplicate treatment path IDs"
            )
        referenced_ids = set()
        for path in self.treatment_paths:
            path.validate()
            unknown = set(path.activity_ids) - set(activity_ids)
            if unknown:
                raise SchemaValidationError(
                    f"TreatmentPath {path.path_id} references unknown activities: {sorted(unknown)}"
                )
            referenced_ids.update(path.activity_ids)
        if referenced_ids != set(activity_ids):
            raise SchemaValidationError(
                "ClinicalTreatmentPlan treatment paths do not represent every integrated activity"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)
