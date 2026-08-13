"""Activity-centred schemas for the clinical treatment plan."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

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


CLINICAL_SETTINGS = (
    "unspecified_clinical_setting",
    "emergency_department",
    "ambulatory_specialty",
    "short_stay_observation",
    "inpatient_ward",
    "critical_care",
    "operating_theatre",
    "procedure_room",
    "diagnostic_imaging",
    "laboratory",
    "rehabilitation",
    "community",
    "home",
    "virtual",
)


CLINICAL_CAPABILITIES = (
    "anaesthetic_support",
    "continuous_monitoring",
    "telemetry",
    "transport_monitor",
    "oxygen",
    "isolation",
    "negative_pressure",
    "resuscitation",
    "sterile_procedure",
    "diagnostic_imaging",
    "laboratory_testing",
    "rehabilitation_space",
    "medicines_administration",
    "communication_support",
)


CLINICAL_TIMING_URGENCIES = (
    "time_critical",
    "urgent",
    "routine",
    "flexible",
    "unspecified",
)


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
    diagnostic_subject: str
    result_action: str

    def validate(self) -> None:
        if self.detail_type != "investigation":
            raise SchemaValidationError(
                "InvestigationDetail.detail_type must be investigation"
            )
        if not all(
            str(item).strip() for item in [self.diagnostic_subject, self.result_action]
        ):
            raise SchemaValidationError("InvestigationDetail is incomplete")


@dataclass(slots=True)
class MedicationPlanDetail:
    detail_type: str
    therapeutic_intent: str
    medicine_or_class: str
    adjustment_or_stop_rules: list[str]

    def validate(self) -> None:
        if self.detail_type != "medication_plan":
            raise SchemaValidationError(
                "MedicationPlanDetail.detail_type must be medication_plan"
            )
        if not all(
            str(item).strip()
            for item in [self.therapeutic_intent, self.medicine_or_class]
        ):
            raise SchemaValidationError("MedicationPlanDetail is incomplete")


@dataclass(slots=True)
class MedicationAdministrationDetail:
    detail_type: str
    therapeutic_intent: str
    medicine_or_class: str
    administration_requirements: list[str]

    def validate(self) -> None:
        if self.detail_type != "medication_administration":
            raise SchemaValidationError(
                "MedicationAdministrationDetail.detail_type must be "
                "medication_administration"
            )
        if (
            not self.therapeutic_intent.strip()
            or not self.medicine_or_class.strip()
            or not self.administration_requirements
        ):
            raise SchemaValidationError("MedicationAdministrationDetail is incomplete")


@dataclass(slots=True)
class MedicationReviewDetail:
    detail_type: str
    medicines_scope: list[str]
    review_focus: list[str]
    decision_output: str

    def validate(self) -> None:
        if self.detail_type != "medication_review":
            raise SchemaValidationError(
                "MedicationReviewDetail.detail_type must be medication_review"
            )
        if (
            not self.medicines_scope
            or not self.review_focus
            or not self.decision_output
        ):
            raise SchemaValidationError("MedicationReviewDetail is incomplete")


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
    approach: str
    contingencies: list[str]

    def validate(self) -> None:
        if self.detail_type != "procedure":
            raise SchemaValidationError("ProcedureDetail.detail_type must be procedure")
        if not self.approach:
            raise SchemaValidationError("ProcedureDetail requires approach")


@dataclass(slots=True)
class NursingCareDetail:
    detail_type: str
    care_components: list[str]
    frequency: str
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
    strategy: str
    targets: list[str]
    review_conditions: list[str]

    def validate(self) -> None:
        if self.detail_type != "fluid_nutrition":
            raise SchemaValidationError(
                "FluidNutritionDetail.detail_type must be fluid_nutrition"
            )
        if not self.strategy:
            raise SchemaValidationError("FluidNutritionDetail requires strategy")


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
class AssessmentReviewDetail:
    detail_type: str
    assessment_focus: list[str]
    expected_decision_or_output: str

    def validate(self) -> None:
        if self.detail_type != "assessment_review":
            raise SchemaValidationError(
                "AssessmentReviewDetail.detail_type must be assessment_review"
            )
        if not self.assessment_focus or not self.expected_decision_or_output:
            raise SchemaValidationError("AssessmentReviewDetail is incomplete")


@dataclass(slots=True)
class TherapeuticSupportDetail:
    detail_type: str
    intervention_components: list[str]
    intended_outcomes: list[str]

    def validate(self) -> None:
        if self.detail_type != "therapeutic_support":
            raise SchemaValidationError(
                "TherapeuticSupportDetail.detail_type must be therapeutic_support"
            )
        if not self.intervention_components or not self.intended_outcomes:
            raise SchemaValidationError("TherapeuticSupportDetail is incomplete")


@dataclass(slots=True)
class DecisionConsentDetail:
    detail_type: str
    discussion_or_assessment_focus: list[str]
    decision_or_consent_output: str

    def validate(self) -> None:
        if self.detail_type != "decision_consent":
            raise SchemaValidationError(
                "DecisionConsentDetail.detail_type must be decision_consent"
            )
        if (
            not self.discussion_or_assessment_focus
            or not self.decision_or_consent_output
        ):
            raise SchemaValidationError("DecisionConsentDetail is incomplete")


@dataclass(slots=True)
class GenericActivityDetail:
    detail_type: str
    description: str

    def validate(self) -> None:
        if self.detail_type != "generic" or not self.description:
            raise SchemaValidationError("GenericActivityDetail requires description")


ClinicalActivityDetail = (
    InvestigationDetail
    | MedicationPlanDetail
    | MedicationAdministrationDetail
    | MedicationReviewDetail
    | MonitoringDetail
    | ProcedureDetail
    | NursingCareDetail
    | FluidNutritionDetail
    | DischargeFollowUpDetail
    | AssessmentReviewDetail
    | TherapeuticSupportDetail
    | DecisionConsentDetail
    | GenericActivityDetail
)


@dataclass(slots=True)
class PathwayActivityMapping:
    route_id: str
    step_id: str
    care_need_ids: list[str]

    def validate(self) -> None:
        if not self.route_id or not self.step_id:
            raise SchemaValidationError(
                "PathwayActivityMapping requires route_id and step_id"
            )
        if len(self.care_need_ids) != len(set(self.care_need_ids)):
            raise SchemaValidationError(
                "PathwayActivityMapping has duplicate care_need_ids"
            )


@dataclass(slots=True)
class ActivityTiming:
    urgency: str
    clinical_window: str
    duration: ActivityDuration

    def validate(self) -> None:
        if self.urgency not in CLINICAL_TIMING_URGENCIES:
            raise SchemaValidationError("ActivityTiming has invalid urgency")
        if self.urgency == "unspecified":
            if self.clinical_window:
                raise SchemaValidationError(
                    "Unspecified ActivityTiming cannot claim a clinical window"
                )
        elif not self.clinical_window:
            raise SchemaValidationError(
                "Specified ActivityTiming requires a clinical window"
            )
        self.duration.validate()


@dataclass(slots=True)
class ActivityResponsibility:
    responsibility_name: str
    responsible_personnel: list[str]

    def validate(self) -> None:
        if not self.responsibility_name.strip():
            raise SchemaValidationError(
                "ActivityResponsibility requires responsibility_name"
            )
        if not self.responsible_personnel or any(
            not item.strip() for item in self.responsible_personnel
        ):
            raise SchemaValidationError(
                "ActivityResponsibility requires specific responsible personnel"
            )
        if len(self.responsible_personnel) != len(set(self.responsible_personnel)):
            raise SchemaValidationError(
                "ActivityResponsibility has duplicate responsible personnel"
            )


@dataclass(slots=True)
class ActivityDeliveryRequirements:
    clinical_setting: str
    required_capabilities: list[str]

    def validate(self) -> None:
        if self.clinical_setting not in CLINICAL_SETTINGS:
            raise SchemaValidationError(
                f"Unknown clinical setting: {self.clinical_setting}"
            )
        unknown = set(self.required_capabilities) - set(CLINICAL_CAPABILITIES)
        if unknown:
            raise SchemaValidationError(
                f"Unknown clinical capabilities: {sorted(unknown)}"
            )
        if len(self.required_capabilities) != len(set(self.required_capabilities)):
            raise SchemaValidationError(
                "ActivityDeliveryRequirements has duplicate capabilities"
            )


@dataclass(slots=True)
class ActivityDependencies:
    care_need_ids: list[str]
    clinical_prerequisites: list[str]

    def validate(self) -> None:
        if len(self.care_need_ids) != len(set(self.care_need_ids)):
            raise SchemaValidationError("ActivityDependencies has duplicate care needs")


@dataclass(slots=True)
class ActivityCompletionAndSafety:
    completion_criteria: list[str]
    monitoring: list[str]
    escalation_criteria: list[str]

    def validate(self) -> None:
        if not self.completion_criteria:
            raise SchemaValidationError(
                "ActivityCompletionAndSafety requires completion criteria"
            )


@dataclass(slots=True)
class ClinicalActivity:
    """One parsed activity plus deterministic assignment metadata."""

    activity_id: str
    pathway_mapping: PathwayActivityMapping
    activity_name: str
    activity_type: TreatmentActivityType
    clinical_rationale: str
    responsibilities: list[ActivityResponsibility]
    timing: ActivityTiming
    delivery_requirements: ActivityDeliveryRequirements
    dependencies: ActivityDependencies
    completion_and_safety: ActivityCompletionAndSafety
    detail: ClinicalActivityDetail
    responsible_agent_id: str
    responsible_service_code: str
    responsible_service_name: str
    clinical_priority: str
    activation_status: ActivityActivationStatus
    activation_condition: str
    sequence: int
    decision_status: ActivityDecisionStatus = ActivityDecisionStatus.RECOMMENDED
    integration_status: ActivityIntegrationStatus = ActivityIntegrationStatus.INCLUDED

    @property
    def care_need_id(self) -> str:
        """Compatibility projection for consumers that require one primary need."""

        return self.pathway_mapping.care_need_ids[0]

    @property
    def treatment_option_id(self) -> str:
        return self.pathway_mapping.route_id

    @property
    def phase_id(self) -> str:
        return self.pathway_mapping.step_id

    @property
    def responsible_service(self) -> str:
        return self.responsible_service_name

    @property
    def semantic_scope_key(self) -> str:
        return "|".join(
            (
                self.pathway_mapping.route_id,
                self.pathway_mapping.step_id,
                ",".join(self.pathway_mapping.care_need_ids),
                self.activity_type.value,
                self.responsible_agent_id,
            )
        )

    @property
    def activity_duration(self) -> ActivityDuration:
        return self.timing.duration

    @activity_duration.setter
    def activity_duration(self, value: ActivityDuration) -> None:
        self.timing.duration = value

    @property
    def activity_detail(self) -> ClinicalActivityDetail:
        return self.detail

    @property
    def clinical_setting_or_location_need(self) -> str:
        return self.delivery_requirements.clinical_setting

    @property
    def resource_needs_for_next_layer(self) -> list[str]:
        return self.delivery_requirements.required_capabilities

    @property
    def monitoring(self) -> list[str]:
        return self.completion_and_safety.monitoring

    @property
    def prerequisites(self) -> list[str]:
        return self.dependencies.clinical_prerequisites

    @property
    def patient_participation(self) -> list[str]:
        return []

    @property
    def communication_or_consent_requirements(self) -> list[str]:
        return []

    def validate(self) -> None:
        required = {
            "activity_id": self.activity_id,
            "activity_name": self.activity_name,
            "clinical_rationale": self.clinical_rationale,
            "responsible_agent_id": self.responsible_agent_id,
            "responsible_service_code": self.responsible_service_code,
            "responsible_service_name": self.responsible_service_name,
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
        if self.clinical_priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"ClinicalActivity {self.activity_id} has invalid priority"
            )
        if (
            self.activation_status == ActivityActivationStatus.CONDITIONAL
            and not self.activation_condition
        ):
            raise SchemaValidationError(
                f"Conditional activity {self.activity_id} requires a condition"
            )
        if (
            self.activation_status == ActivityActivationStatus.ACTIVE
            and self.activation_condition
        ):
            raise SchemaValidationError(
                f"Active activity {self.activity_id} cannot carry a condition"
            )
        self.pathway_mapping.validate()
        if not self.responsibilities:
            raise SchemaValidationError(
                f"ClinicalActivity {self.activity_id} requires responsibilities"
            )
        for responsibility in self.responsibilities:
            responsibility.validate()
        responsibility_names = [
            item.responsibility_name for item in self.responsibilities
        ]
        if len(responsibility_names) != len(set(responsibility_names)):
            raise SchemaValidationError(
                f"ClinicalActivity {self.activity_id} has duplicate responsibilities"
            )
        self.timing.validate()
        self.delivery_requirements.validate()
        self.dependencies.validate()
        self.completion_and_safety.validate()
        self.detail.validate()

    def to_dict(self) -> JsonDict:
        self.validate()
        detail_payload = to_jsonable(self.detail)
        detail_payload.pop("detail_type", None)
        return {
            "pathway_mapping": to_jsonable(self.pathway_mapping),
            "activity_name": self.activity_name,
            "activity_type": self.activity_type.value,
            "clinical_rationale": self.clinical_rationale,
            "responsibilities": to_jsonable(self.responsibilities),
            "clinical_timing": {
                "urgency": self.timing.urgency,
                "clinical_window": self.timing.clinical_window,
            },
            "delivery_requirements": to_jsonable(self.delivery_requirements),
            "completion_and_safety": to_jsonable(self.completion_and_safety),
            "detail": detail_payload,
        }

    def to_runtime_dict(self) -> JsonDict:
        """Return model content plus graph-assigned identity and ownership metadata."""

        return {
            "activity_id": self.activity_id,
            **self.to_dict(),
            "dependencies": to_jsonable(self.dependencies),
            "responsible_agent_id": self.responsible_agent_id,
            "responsible_service_code": self.responsible_service_code,
            "responsible_service_name": self.responsible_service_name,
            "clinical_priority": self.clinical_priority,
            "activation_status": self.activation_status.value,
            "activation_condition": self.activation_condition,
            "sequence": self.sequence,
            "treatment_option_id": self.treatment_option_id,
        }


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
    """Deterministically assembled set of independently integrated routes."""

    case_id: str
    diagnosis_for_planning: list[str]
    selected_services: list[JsonDict]
    selected_agents: list[JsonDict]
    # ``IntegratedRoutePlan`` owns ``ClinicalActivity`` and therefore imports
    # this module.  Keeping this one aggregate boundary runtime-generic avoids
    # a circular forward reference in LangGraph/Pydantic JSON-schema building;
    # ``validate`` still enforces every route plan's concrete contract.
    route_plans: list[Any]
    clinical_requirements_for_next_layer: ClinicalRequirementsForResourceManagement
    validation_status: str = DRAFT_REQUIRES_CLINICIAN_VALIDATION
    requires_clinician_validation: bool = True
    generated_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    @property
    def integrated_activities(self) -> list[ClinicalActivity]:
        return [
            activity
            for route_plan in self.route_plans
            for activity in route_plan.final_activities
        ]

    @property
    def patient_summary(self) -> str:
        return "; ".join(self.diagnosis_for_planning)

    @property
    def mdt_summary(self) -> str:
        return " ".join(item.route_plan_summary for item in self.route_plans)

    @property
    def treatment_paths(self) -> list[TreatmentPath]:
        return [
            TreatmentPath(
                path_id=item.route_id,
                path_name=f"Integrated route {item.route_id}",
                when_to_use=item.route_plan_summary,
                path_status=item.route_status,
                activation_condition=item.activation_condition,
                activity_ids=item.activity_ids,
                clinician_review_items=[
                    issue.description
                    for issue in item.unresolved_integration_issues
                ],
            )
            for item in self.route_plans
        ]

    @property
    def primary_treatment_plan(self) -> list[JsonDict]:
        return [
            {
                "text": step.step_name,
                "source_activity_ids": list(step.activity_ids),
            }
            for route_plan in self.route_plans
            for step in route_plan.clinical_flow.flow_steps
        ]

    @property
    def monitoring_and_escalation(self) -> list[JsonDict]:
        monitoring_types = {
            TreatmentActivityType.NURSING_MONITORING,
            TreatmentActivityType.CLINICAL_MONITORING,
            TreatmentActivityType.POSTOPERATIVE_MONITORING,
            TreatmentActivityType.POST_ANAESTHETIC_RECOVERY,
            TreatmentActivityType.SAFETY_NETTING,
        }
        return [
            {
                "text": item.activity_name,
                "source_activity_ids": [item.activity_id],
            }
            for item in self.integrated_activities
            if item.activity_type in monitoring_types
        ]

    @property
    def post_treatment_or_follow_up_plan(self) -> list[JsonDict]:
        follow_up_types = {
            TreatmentActivityType.REHABILITATION,
            TreatmentActivityType.DISCHARGE,
            TreatmentActivityType.FOLLOW_UP,
            TreatmentActivityType.SAFETY_NETTING,
            TreatmentActivityType.SUPPORTED_SELF_MANAGEMENT,
        }
        return [
            {
                "text": item.activity_name,
                "source_activity_ids": [item.activity_id],
            }
            for item in self.integrated_activities
            if item.activity_type in follow_up_types
        ]

    @property
    def clinician_review_items(self) -> list[str]:
        return list(
            dict.fromkeys(
                issue.description
                for route_plan in self.route_plans
                for issue in route_plan.unresolved_integration_issues
            )
        )

    @property
    def activity_integration_decisions(self) -> list[JsonDict]:
        return [
            change.to_dict()
            for route_plan in self.route_plans
            for change in route_plan.integration_changes
        ]

    @property
    def conflict_summaries(self) -> list[JsonDict]:
        return []

    @property
    def hard_safety_blocks(self) -> list[str]:
        return [
            issue.description
            for route_plan in self.route_plans
            for issue in route_plan.blocking_issues
        ]

    def validate(self) -> None:
        if not self.case_id or not self.diagnosis_for_planning:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan requires case_id and diagnosis_for_planning"
            )
        if not self.selected_services or not self.selected_agents:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan requires selected services and agents"
            )
        if not self.route_plans or not self.integrated_activities:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan requires independently integrated routes"
            )
        if self.validation_status != DRAFT_REQUIRES_CLINICIAN_VALIDATION:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan must remain a clinician-review draft"
            )
        if not self.requires_clinician_validation:
            raise SchemaValidationError(
                "ClinicalTreatmentPlan must require clinician validation"
            )
        route_ids = [item.route_id for item in self.route_plans]
        if len(route_ids) != len(set(route_ids)):
            raise SchemaValidationError(
                "ClinicalTreatmentPlan contains duplicate integrated route IDs"
            )
        for route_plan in self.route_plans:
            route_plan.validate()
            if route_plan.blocking_issues:
                raise SchemaValidationError(
                    f"Integrated route {route_plan.route_id} has blocking issues"
                )
        activity_ids = [activity.activity_id for activity in self.integrated_activities]
        if len(activity_ids) != len(set(activity_ids)):
            raise SchemaValidationError(
                "ClinicalTreatmentPlan contains duplicate activity_ids"
            )
        for activity in self.integrated_activities:
            activity.validate()
        for path in self.treatment_paths:
            path.validate()

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "case_id": self.case_id,
            "diagnosis_for_planning": list(self.diagnosis_for_planning),
            "patient_summary": self.patient_summary,
            "selected_services": list(self.selected_services),
            "selected_agents": list(self.selected_agents),
            "mdt_summary": self.mdt_summary,
            "route_plans": [item.to_dict() for item in self.route_plans],
            "integrated_activities": [
                item.to_runtime_dict() for item in self.integrated_activities
            ],
            "treatment_paths": [item.to_dict() for item in self.treatment_paths],
            "primary_treatment_plan": list(self.primary_treatment_plan),
            "monitoring_and_escalation": list(self.monitoring_and_escalation),
            "post_treatment_or_follow_up_plan": list(
                self.post_treatment_or_follow_up_plan
            ),
            "clinician_review_items": list(self.clinician_review_items),
            "clinical_requirements_for_next_layer": (
                self.clinical_requirements_for_next_layer.to_dict()
            ),
            "activity_integration_decisions": list(
                self.activity_integration_decisions
            ),
            "conflict_summaries": [],
            "hard_safety_blocks": list(self.hard_safety_blocks),
            "validation_status": self.validation_status,
            "requires_clinician_validation": self.requires_clinician_validation,
            "generated_at": self.generated_at,
            "schema_version": self.schema_version,
        }
