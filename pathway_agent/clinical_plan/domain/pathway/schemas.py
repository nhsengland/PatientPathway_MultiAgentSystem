"""Clinical-plan episode framing and service-coverage schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError


class CareNeedRequiredness(str, Enum):
    REQUIRED = "required"
    CONDITIONAL = "conditional"
    COMPLETED = "completed"
    NOT_APPLICABLE = "not_applicable"
    INFORMATION_MISSING = "information_missing"


class PathwayDomainStatus(str, Enum):
    INCLUDED = "included"
    COMPLETED = "completed"
    CONDITIONAL = "conditional"
    NOT_APPLICABLE = "not_applicable"
    INFORMATION_MISSING = "information_missing"


class PathwayRouteStatus(str, Enum):
    ACTIVE = "active"
    CONDITIONAL = "conditional"


class PathwayRouteType(str, Enum):
    OPERATIVE = "operative"
    NON_OPERATIVE_TREATMENT = "non_operative_treatment"
    INPATIENT_CARE = "inpatient_care"
    DIAGNOSTIC_OBSERVATION = "diagnostic_observation"
    SCHEDULED_FOLLOW_UP = "scheduled_follow_up"
    DISCHARGE_HOME = "discharge_home"
    CRITICAL_CARE = "critical_care"
    REHABILITATION = "rehabilitation"
    SUPPORTIVE_CARE = "supportive_care"
    OTHER = "other"


class PathwayDisposition(str, Enum):
    ADMIT_INPATIENT = "admit_inpatient"
    OBSERVE = "observe"
    DISCHARGE_HOME = "discharge_home"
    OUTPATIENT_FOLLOW_UP = "outpatient_follow_up"
    CRITICAL_CARE = "critical_care"
    TRANSFER = "transfer"
    NOT_APPLICABLE = "not_applicable"


@dataclass(slots=True)
class PathwayRoute:
    """One active or conditional route through the framed care episode."""

    route_id: str
    route_name: str
    route_type: PathwayRouteType
    route_status: PathwayRouteStatus
    activation_condition: str
    disposition: PathwayDisposition
    treatment_option_id: str
    phase_ids: list[str]
    care_need_ids: list[str]

    def validate(self) -> None:
        if not self.route_id or not self.route_name or not self.treatment_option_id:
            raise SchemaValidationError(
                "PathwayRoute requires id, name and treatment option"
            )
        if not self.phase_ids or not self.care_need_ids:
            raise SchemaValidationError(
                f"PathwayRoute {self.route_id} requires phases and care needs"
            )
        if (
            self.route_status == PathwayRouteStatus.CONDITIONAL
            and not self.activation_condition
        ):
            raise SchemaValidationError(
                f"Conditional PathwayRoute {self.route_id} requires activation_condition"
            )
        if self.route_status == PathwayRouteStatus.ACTIVE and self.activation_condition:
            raise SchemaValidationError(
                f"Active PathwayRoute {self.route_id} cannot have activation_condition"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class PathwayDomainAssessment:
    domain_id: str
    status: PathwayDomainStatus
    evidence_or_reason: str
    care_need_ids: list[str] = field(default_factory=list)
    activation_condition: str = ""

    def validate(self) -> None:
        if not self.domain_id or not self.evidence_or_reason:
            raise SchemaValidationError(
                "PathwayDomainAssessment requires domain and reason"
            )
        if (
            self.status == PathwayDomainStatus.CONDITIONAL
            and not self.activation_condition
        ):
            raise SchemaValidationError(
                f"Conditional pathway domain {self.domain_id} requires activation_condition"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class TreatmentOption:
    option_id: str
    option_name: str
    decision_status: str
    indication_or_condition: str

    def validate(self) -> None:
        if not all(
            [
                self.option_id,
                self.option_name,
                self.decision_status,
                self.indication_or_condition,
            ]
        ):
            raise SchemaValidationError("TreatmentOption requires all fields")

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class PathwayPhase:
    phase_id: str
    phase_name: str
    sequence: int
    entry_criteria: list[str]
    exit_criteria: list[str]
    timing: str

    def validate(self) -> None:
        if not self.phase_id or not self.phase_name or not self.timing:
            raise SchemaValidationError("PathwayPhase requires id, name and timing")
        if self.sequence < 1:
            raise SchemaValidationError("PathwayPhase.sequence must be positive")

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class CareNeed:
    need_id: str
    phase_id: str
    capability_type: str
    clinical_intent: str
    requiredness: CareNeedRequiredness
    activation_condition: str
    trigger_evidence: str
    preferred_owner_type: str
    requires_distinct_service: bool
    treatment_option_id: str
    dependencies: list[str]
    completion_expectation: str
    domain_ids: list[str]
    lifecycle_stage: str
    expected_activity_types: list[str]
    accountable_owner_type: str

    def validate(self) -> None:
        required = [
            self.need_id,
            self.phase_id,
            self.capability_type,
            self.clinical_intent,
            self.trigger_evidence,
            self.preferred_owner_type,
            self.treatment_option_id,
            self.completion_expectation,
        ]
        if not all(str(item).strip() for item in required):
            raise SchemaValidationError(
                f"CareNeed {self.need_id or '<unknown>'} is incomplete"
            )
        if (
            not self.domain_ids
            or not self.lifecycle_stage
            or not self.expected_activity_types
        ):
            raise SchemaValidationError(
                f"CareNeed {self.need_id} requires domains, lifecycle stage and expected activity types"
            )
        if not self.accountable_owner_type:
            raise SchemaValidationError(
                f"CareNeed {self.need_id} requires accountable_owner_type"
            )
        if (
            self.requiredness == CareNeedRequiredness.REQUIRED
            and self.activation_condition
        ):
            raise SchemaValidationError(
                f"Required CareNeed {self.need_id} cannot have activation_condition"
            )
        if (
            self.requiredness == CareNeedRequiredness.CONDITIONAL
            and not self.activation_condition
        ):
            raise SchemaValidationError(
                f"Conditional CareNeed {self.need_id} requires activation_condition"
            )
        if self.need_id in self.dependencies:
            raise SchemaValidationError(
                f"CareNeed {self.need_id} cannot depend on itself"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class ClinicalPathwayFrame:
    case_id: str
    care_context: str
    primary_archetype: str
    secondary_modules: list[str]
    treatment_options: list[TreatmentOption]
    phases: list[PathwayPhase]
    care_needs: list[CareNeed]
    pathway_routes: list[PathwayRoute]
    pathway_domain_assessment: list[PathwayDomainAssessment]
    missing_information: list[str]
    clinician_review_items: list[str]
    prompt_pack_versions: list[str] = field(default_factory=list)
    protocol_references: list[JsonDict] = field(default_factory=list)
    split_need_parent_ids: dict[str, str] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not self.case_id or not self.care_context or not self.primary_archetype:
            raise SchemaValidationError(
                "ClinicalPathwayFrame requires case, care context and archetype"
            )
        if not self.phases or not self.care_needs or not self.pathway_routes:
            raise SchemaValidationError(
                "ClinicalPathwayFrame requires phases, care needs and pathway routes"
            )
        phase_ids = [item.phase_id for item in self.phases]
        if len(phase_ids) != len(set(phase_ids)):
            raise SchemaValidationError("ClinicalPathwayFrame has duplicate phase IDs")
        sequences = [item.sequence for item in self.phases]
        if sequences != list(range(1, len(self.phases) + 1)):
            raise SchemaValidationError(
                "ClinicalPathwayFrame phase sequence must be consecutive"
            )
        need_ids = [item.need_id for item in self.care_needs]
        if len(need_ids) != len(set(need_ids)):
            raise SchemaValidationError(
                "ClinicalPathwayFrame has duplicate care need IDs"
            )
        option_ids = [item.option_id for item in self.treatment_options]
        if len(option_ids) != len(set(option_ids)):
            raise SchemaValidationError("ClinicalPathwayFrame has duplicate option IDs")
        allowed_options = {"option_common", *option_ids}
        known_phases = set(phase_ids)
        known_needs = set(need_ids)
        domain_ids = [item.domain_id for item in self.pathway_domain_assessment]
        if not domain_ids or len(domain_ids) != len(set(domain_ids)):
            raise SchemaValidationError(
                "ClinicalPathwayFrame requires unique pathway domain assessments"
            )
        for phase in self.phases:
            phase.validate()
        for option in self.treatment_options:
            option.validate()
        for need in self.care_needs:
            need.validate()
            if need.phase_id not in known_phases:
                raise SchemaValidationError(
                    f"CareNeed {need.need_id} references unknown phase {need.phase_id}"
                )
            unknown_domains = set(need.domain_ids) - set(domain_ids)
            if unknown_domains:
                raise SchemaValidationError(
                    f"CareNeed {need.need_id} references unknown domains: {sorted(unknown_domains)}"
                )
            if need.treatment_option_id not in allowed_options:
                raise SchemaValidationError(
                    f"CareNeed {need.need_id} references unknown treatment option"
                )
            unknown_dependencies = set(need.dependencies) - known_needs
            if unknown_dependencies:
                raise SchemaValidationError(
                    f"CareNeed {need.need_id} has unknown dependencies: "
                    f"{sorted(unknown_dependencies)}"
                )
        route_ids = [item.route_id for item in self.pathway_routes]
        if len(route_ids) != len(set(route_ids)):
            raise SchemaValidationError(
                "ClinicalPathwayFrame has duplicate pathway route IDs"
            )
        routed_active_needs: set[str] = set()
        routed_options: set[str] = set()
        for route in self.pathway_routes:
            route.validate()
            unknown_route_phases = set(route.phase_ids) - known_phases
            unknown_route_needs = set(route.care_need_ids) - known_needs
            if unknown_route_phases or unknown_route_needs:
                raise SchemaValidationError(
                    f"PathwayRoute {route.route_id} has unknown references: "
                    f"phases={sorted(unknown_route_phases)}, "
                    f"needs={sorted(unknown_route_needs)}"
                )
            if route.treatment_option_id not in allowed_options:
                raise SchemaValidationError(
                    f"PathwayRoute {route.route_id} references unknown treatment option"
                )
            routed_active_needs.update(route.care_need_ids)
            if route.treatment_option_id != "option_common":
                routed_options.add(route.treatment_option_id)
        unrouted_active_needs = {
            need.need_id
            for need in self.active_service_needs()
            if need.need_id not in routed_active_needs
        }
        if unrouted_active_needs:
            raise SchemaValidationError(
                "ClinicalPathwayFrame has active care needs outside every route: "
                f"{sorted(unrouted_active_needs)}"
            )
        represented_options = {
            need.treatment_option_id
            for need in self.care_needs
            if need.treatment_option_id != "option_common"
        }
        unsupported_options = [
            option.option_id
            for option in self.treatment_options
            if option.decision_status.strip().lower()
            not in {
                "not applicable",
                "not_applicable",
            }
            and option.option_id not in represented_options
        ]
        if unsupported_options:
            raise SchemaValidationError(
                "ClinicalPathwayFrame treatment options lack option-specific care needs: "
                f"{unsupported_options}"
            )
        unrouted_options = [
            option.option_id
            for option in self.treatment_options
            if option.decision_status.strip().lower()
            not in {"not applicable", "not_applicable"}
            and option.option_id not in routed_options
        ]
        if unrouted_options:
            raise SchemaValidationError(
                "ClinicalPathwayFrame treatment options lack pathway routes: "
                f"{unrouted_options}"
            )
        for assessment in self.pathway_domain_assessment:
            assessment.validate()
            unknown = set(assessment.care_need_ids) - known_needs
            if unknown:
                raise SchemaValidationError(
                    f"Pathway domain {assessment.domain_id} references unknown needs: {sorted(unknown)}"
                )
        unknown_split_children = set(self.split_need_parent_ids) - known_needs
        unknown_split_parents = set(self.split_need_parent_ids.values()) - known_needs
        if unknown_split_children or unknown_split_parents:
            raise SchemaValidationError(
                "ClinicalPathwayFrame has invalid split-need provenance: "
                f"children={sorted(unknown_split_children)}, "
                f"parents={sorted(unknown_split_parents)}"
            )

    def care_need_by_id(self) -> dict[str, CareNeed]:
        return {item.need_id: item for item in self.care_needs}

    def active_service_needs(self) -> list[CareNeed]:
        return [
            item
            for item in self.care_needs
            if item.requiredness
            in {CareNeedRequiredness.REQUIRED, CareNeedRequiredness.CONDITIONAL}
        ]

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)
