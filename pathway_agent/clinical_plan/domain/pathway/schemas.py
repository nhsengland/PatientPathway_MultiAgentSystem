"""Route-first clinical pathway schemas.

The Architect predicts patient-supported treatment routes.  It deliberately
does not name services, service codes or clinical agents.  Downstream stages
resolve the route-scoped capability needs against the local registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError


class RoutePlausibility(str, Enum):
    LEADING = "leading"
    PLAUSIBLE_ALTERNATIVE = "plausible_alternative"
    CONTINGENCY = "contingency"


class TreatmentStrategy(str, Enum):
    OPERATIVE = "operative"
    INTERVENTIONAL_PROCEDURAL = "interventional_procedural"
    MEDICAL_CONSERVATIVE = "medical_conservative"
    REHABILITATIVE = "rehabilitative"
    SUPPORTIVE_PALLIATIVE = "supportive_palliative"
    OTHER = "other"


class CareDeliveryMode(str, Enum):
    CRITICAL_CARE = "critical_care"
    INPATIENT = "inpatient"
    SHORT_STAY_OBSERVATION = "short_stay_observation"
    AMBULATORY_SPECIALTY = "ambulatory_specialty"
    SINGLE_EPISODE_DISCHARGE = "single_episode_discharge"
    COMMUNITY_OR_LONG_TERM = "community_or_long_term"
    TRANSFER = "transfer"


class LifecycleStage(str, Enum):
    ASSESSMENT = "assessment"
    PREPARATION = "preparation"
    DELIVERY = "delivery"
    MONITORING = "monitoring"
    RECOVERY = "recovery"
    TRANSITION = "transition"


class ClinicalWorkType(str, Enum):
    CLINICAL_ASSESSMENT = "clinical_assessment"
    DIAGNOSTICS = "diagnostics"
    SPECIALTY_DECISION = "specialty_decision"
    MEDICINES_TREATMENT = "medicines_treatment"
    PROCEDURE = "procedure"
    SURGERY = "surgery"
    ANAESTHESIA = "anaesthesia"
    MONITORING = "monitoring"
    BEDSIDE_CARE = "bedside_care"
    REHABILITATION = "rehabilitation"
    SUPPORTIVE_CARE = "supportive_care"
    TRANSITION_FOLLOW_UP = "transition_follow_up"
    PATIENT_DECISION_CAPACITY = "patient_decision_capacity"
    OTHER = "other"


class CareNeedRequiredness(str, Enum):
    REQUIRED = "required"
    CONDITIONAL = "conditional"


class PathwayRouteStatus(str, Enum):
    ACTIVE = "active"
    CONDITIONAL = "conditional"


@dataclass(slots=True)
class CareNeed:
    """One atomic, route-scoped clinical capability requirement."""

    need_id: str
    clinical_purpose: str
    capability_description: str
    work_type: str
    supporting_patient_evidence: list[str]
    activation_condition: str
    route_id: str
    step_id: str
    lifecycle_stage: LifecycleStage

    def validate(self) -> None:
        required = {
            "need_id": self.need_id,
            "clinical_purpose": self.clinical_purpose,
            "capability_description": self.capability_description,
            "route_id": self.route_id,
            "step_id": self.step_id,
        }
        missing = [name for name, value in required.items() if not str(value).strip()]
        if missing:
            raise SchemaValidationError(
                f"CareNeed {self.need_id or '<unknown>'} is missing: {', '.join(missing)}"
            )
        if not self.work_type or not self.supporting_patient_evidence:
            raise SchemaValidationError(
                f"CareNeed {self.need_id} requires a work type and patient evidence"
            )
        if self.work_type not in {item.value for item in ClinicalWorkType}:
            raise SchemaValidationError(
                f"CareNeed {self.need_id} has unknown work type: {self.work_type}"
            )

    @property
    def requiredness(self) -> CareNeedRequiredness:
        return (
            CareNeedRequiredness.CONDITIONAL
            if self.activation_condition
            else CareNeedRequiredness.REQUIRED
        )

    # Downstream activities use these route-first projections.  They avoid
    # duplicating clinical meaning in a second pathway model.
    @property
    def phase_id(self) -> str:
        return self.step_id

    @property
    def treatment_option_id(self) -> str:
        return self.route_id

    @property
    def expected_activity_types(self) -> list[str]:
        return [self.work_type]

    @property
    def domain_ids(self) -> list[str]:
        return [self.lifecycle_stage.value]

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "need_id": self.need_id,
            "clinical_purpose": self.clinical_purpose,
            "capability_description": self.capability_description,
            "work_type": self.work_type,
            "supporting_patient_evidence": list(self.supporting_patient_evidence),
            "activation_condition": self.activation_condition,
            "route_id": self.route_id,
            "step_id": self.step_id,
            "lifecycle_stage": self.lifecycle_stage.value,
        }

    def to_nested_dict(self) -> JsonDict:
        result = self.to_dict()
        for key in ("route_id", "step_id", "lifecycle_stage"):
            result.pop(key)
        return result


@dataclass(slots=True)
class PathwayStep:
    """One ordered part of a predicted route."""

    step_id: str
    lifecycle_stage: LifecycleStage
    step_description: str
    care_delivery_mode: CareDeliveryMode
    care_needs: list[CareNeed]

    def validate(self) -> None:
        if not all([self.step_id, self.step_description]):
            raise SchemaValidationError("PathwayStep requires id and description")
        if not self.care_needs:
            raise SchemaValidationError(
                f"PathwayStep {self.step_id} requires at least one care need"
            )
        for need in self.care_needs:
            need.validate()
            if need.step_id != self.step_id:
                raise SchemaValidationError(
                    f"CareNeed {need.need_id} is attached to the wrong step"
                )
            if need.lifecycle_stage != self.lifecycle_stage:
                raise SchemaValidationError(
                    f"CareNeed {need.need_id} lifecycle stage differs from its step"
                )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "step_id": self.step_id,
            "lifecycle_stage": self.lifecycle_stage.value,
            "step_description": self.step_description,
            "care_delivery_mode": self.care_delivery_mode.value,
            "care_needs": [need.to_nested_dict() for need in self.care_needs],
        }


@dataclass(slots=True)
class PathwayRoute:
    """One self-contained, patient-supported predicted treatment route."""

    route_id: str
    plausibility: RoutePlausibility
    activation_condition: str
    primary_treatment_strategy: TreatmentStrategy
    route_narrative: str
    expected_endpoint: str
    steps: list[PathwayStep]

    def validate(self) -> None:
        required = {
            "route_id": self.route_id,
            "route_narrative": self.route_narrative,
            "expected_endpoint": self.expected_endpoint,
        }
        missing = [name for name, value in required.items() if not str(value).strip()]
        if missing:
            raise SchemaValidationError(
                f"PathwayRoute {self.route_id or '<unknown>'} is missing: {', '.join(missing)}"
            )
        if self.plausibility == RoutePlausibility.LEADING and self.activation_condition:
            raise SchemaValidationError(
                f"Leading PathwayRoute {self.route_id} cannot have activation_condition"
            )
        if self.plausibility != RoutePlausibility.LEADING and not self.activation_condition:
            raise SchemaValidationError(
                f"Non-leading PathwayRoute {self.route_id} requires activation_condition"
            )
        if not self.steps:
            raise SchemaValidationError(
                f"PathwayRoute {self.route_id} requires at least one step"
            )
        for step in self.steps:
            step.validate()
            if any(need.route_id != self.route_id for need in step.care_needs):
                raise SchemaValidationError(
                    f"PathwayRoute {self.route_id} contains a care need from another route"
                )

    @property
    def route_status(self) -> PathwayRouteStatus:
        return (
            PathwayRouteStatus.ACTIVE
            if self.plausibility == RoutePlausibility.LEADING
            else PathwayRouteStatus.CONDITIONAL
        )

    @property
    def route_name(self) -> str:
        """Derive the display label; it is not part of the Architect artifact."""

        route_kind = self.plausibility.value.replace("_", " ").title()
        route_strategy = self.primary_treatment_strategy.value.replace("_", " ")
        return f"{route_kind} {route_strategy} route"

    @property
    def treatment_option_id(self) -> str:
        return self.route_id

    @property
    def route_type(self) -> TreatmentStrategy:
        return self.primary_treatment_strategy

    @property
    def expected_care_delivery_sequence(self) -> list[CareDeliveryMode]:
        return [step.care_delivery_mode for step in self.steps]

    @property
    def supporting_patient_evidence(self) -> list[str]:
        return list(
            dict.fromkeys(
                evidence
                for step in self.steps
                for need in step.care_needs
                for evidence in need.supporting_patient_evidence
            )
        )

    @property
    def phase_ids(self) -> list[str]:
        return [step.step_id for step in self.steps]

    @property
    def care_need_ids(self) -> list[str]:
        return [need.need_id for step in self.steps for need in step.care_needs]

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "route_id": self.route_id,
            "plausibility": self.plausibility.value,
            "activation_condition": self.activation_condition,
            "primary_treatment_strategy": self.primary_treatment_strategy.value,
            "route_narrative": self.route_narrative,
            "expected_endpoint": self.expected_endpoint,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(slots=True)
class ClinicalPathwayFrame:
    """The complete set of predicted post-diagnosis treatment routes."""

    case_id: str
    routes: list[PathwayRoute]
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not self.case_id or not self.routes:
            raise SchemaValidationError(
                "ClinicalPathwayFrame requires a case ID and at least one route"
            )
        route_ids = [route.route_id for route in self.routes]
        if len(route_ids) != len(set(route_ids)):
            raise SchemaValidationError("ClinicalPathwayFrame has duplicate route IDs")
        leading = [
            route
            for route in self.routes
            if route.plausibility == RoutePlausibility.LEADING
        ]
        if len(leading) != 1 or self.routes[0] is not leading[0]:
            raise SchemaValidationError(
                "ClinicalPathwayFrame requires exactly one leading route in first position"
            )
        for route in self.routes:
            route.validate()
        step_ids = [step.step_id for route in self.routes for step in route.steps]
        if len(step_ids) != len(set(step_ids)):
            raise SchemaValidationError("ClinicalPathwayFrame has duplicate step IDs")
        need_ids = [need.need_id for need in self.care_needs]
        if len(need_ids) != len(set(need_ids)):
            raise SchemaValidationError(
                "ClinicalPathwayFrame has duplicate care-need IDs"
            )
        signatures = [
            (
                route.primary_treatment_strategy.value,
                tuple(item.value for item in route.expected_care_delivery_sequence),
                tuple(
                    need.capability_description.casefold()
                    for need in self.route_needs(route.route_id)
                ),
            )
            for route in self.routes
        ]
        if len(signatures) != len(set(signatures)):
            raise SchemaValidationError(
                "ClinicalPathwayFrame contains duplicate treatment routes"
            )

    @property
    def care_needs(self) -> list[CareNeed]:
        return [
            need
            for route in self.routes
            for step in route.steps
            for need in step.care_needs
        ]

    def leading_route(self) -> PathwayRoute:
        return next(
            route
            for route in self.routes
            if route.plausibility == RoutePlausibility.LEADING
        )

    def care_need_by_id(self) -> dict[str, CareNeed]:
        return {need.need_id: need for need in self.care_needs}

    def route_by_id(self) -> dict[str, PathwayRoute]:
        return {route.route_id: route for route in self.routes}

    def route_needs(self, route_id: str) -> list[CareNeed]:
        route = self.route_by_id()[route_id]
        return [need for step in route.steps for need in step.care_needs]

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "routes": [route.to_dict() for route in self.routes],
            "schema_version": self.schema_version,
        }
