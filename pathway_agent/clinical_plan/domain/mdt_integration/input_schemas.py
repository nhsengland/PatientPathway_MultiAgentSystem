"""Immutable input contract for one route-level MDT integration call."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pathway_agent.clinical_plan.domain.pathway.schemas import PathwayRoute
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.treatment.schemas import ClinicalActivity
from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError

MDT_ROUTE_INTEGRATION_INPUT_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class MDTRouteIntegrationInput:
    """One complete, route-isolated view over final revised activities."""

    patient_state: PatientState
    route: PathwayRoute
    route_agents: tuple[JsonDict, ...]
    revised_activities: tuple[ClinicalActivity, ...]
    source_activity_versions: tuple[tuple[str, int], ...]
    source_snapshot_id: str
    source_snapshot_content_hash: str
    source_revision_keys: tuple[str, ...]
    revised_route_content_hash: str
    input_version: str = MDT_ROUTE_INTEGRATION_INPUT_VERSION
    schema_version: str = SCHEMA_VERSION

    @property
    def case_id(self) -> str:
        return self.patient_state.case_id

    @property
    def route_id(self) -> str:
        return self.route.route_id

    @property
    def candidate_by_id(self) -> dict[str, ClinicalActivity]:
        return {item.activity_id: item for item in self.revised_activities}

    @property
    def source_version_by_id(self) -> dict[str, int]:
        return dict(self.source_activity_versions)

    @property
    def agent_by_id(self) -> dict[str, JsonDict]:
        return {str(item["agent_id"]): item for item in self.route_agents}

    def content_dict(self) -> JsonDict:
        return {
            "patient_context": self.patient_state.to_dict(),
            "route_context": _route_context(self.route),
            "route_agents": [to_jsonable(item) for item in self.route_agents],
            "revised_activities": [
                _activity_context(item) for item in self.revised_activities
            ],
        }

    def to_model_payload(self) -> JsonDict:
        self.validate()
        return {
            "integration_context": {
                "case_id": self.case_id,
                "route_id": self.route_id,
                "input_version": self.input_version,
                "revised_route_content_hash": self.revised_route_content_hash,
            },
            **self.content_dict(),
        }

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "case_id": self.case_id,
            "route_id": self.route_id,
            "source_snapshot_id": self.source_snapshot_id,
            "source_snapshot_content_hash": self.source_snapshot_content_hash,
            "source_revision_keys": list(self.source_revision_keys),
            "source_activity_versions": dict(self.source_activity_versions),
            "revised_route_content_hash": self.revised_route_content_hash,
            "input_version": self.input_version,
            "schema_version": self.schema_version,
            **self.content_dict(),
        }

    def validate(self) -> None:
        self.patient_state.validate()
        self.route.validate()
        if self.input_version != MDT_ROUTE_INTEGRATION_INPUT_VERSION:
            raise SchemaValidationError("Route integration input has unknown version")
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaValidationError("Route integration input has unknown schema version")
        if (
            not self.source_snapshot_id
            or len(self.source_snapshot_content_hash) != 64
            or not self.source_revision_keys
            or not self.route_agents
            or not self.revised_activities
        ):
            raise SchemaValidationError("Route integration input is incomplete")

        activity_ids = [item.activity_id for item in self.revised_activities]
        if len(activity_ids) != len(set(activity_ids)):
            raise SchemaValidationError(
                f"Route integration input {self.route_id} has duplicate activity IDs"
            )
        version_ids = [item[0] for item in self.source_activity_versions]
        version_by_id = self.source_version_by_id
        if (
            len(version_ids) != len(set(version_ids))
            or set(version_by_id) != set(activity_ids)
            or any(version < 1 for version in version_by_id.values())
        ):
            raise SchemaValidationError(
                "Route integration input activity versions do not match candidates"
            )
        if len(self.source_revision_keys) != len(set(self.source_revision_keys)):
            raise SchemaValidationError(
                "Route integration input has duplicate source revision keys"
            )
        agent_ids = [str(item.get("agent_id") or "") for item in self.route_agents]
        if any(not item for item in agent_ids) or len(agent_ids) != len(set(agent_ids)):
            raise SchemaValidationError("Route integration input has invalid agents")
        known_agents = set(agent_ids)
        step_need_ids = {
            step.step_id: {need.need_id for need in step.care_needs}
            for step in self.route.steps
        }
        for activity in self.revised_activities:
            activity.validate()
            if activity.pathway_mapping.route_id != self.route_id:
                raise SchemaValidationError(
                    f"Integration candidate {activity.activity_id} is outside route "
                    f"{self.route_id}"
                )
            if activity.responsible_agent_id not in known_agents:
                raise SchemaValidationError(
                    f"Integration candidate {activity.activity_id} has no agent profile"
                )
            if activity.pathway_mapping.step_id not in step_need_ids:
                raise SchemaValidationError(
                    f"Integration candidate {activity.activity_id} has an unknown step"
                )
            if (
                set(activity.pathway_mapping.care_need_ids)
                - step_need_ids[activity.pathway_mapping.step_id]
            ):
                raise SchemaValidationError(
                    f"Integration candidate {activity.activity_id} has care needs "
                    "outside its route step"
                )
            agent_context = self.agent_by_id[activity.responsible_agent_id]
            profile = agent_context.get("agent_profile")
            assignments = agent_context.get("service_assignments")
            if not isinstance(profile, dict) or not isinstance(assignments, list):
                raise SchemaValidationError(
                    "Route integration agent context is incomplete"
                )
            allowed_types = set(profile.get("allowed_activity_types", []))
            service_codes = {
                str(item.get("service_code") or "")
                for item in assignments
                if isinstance(item, dict)
            }
            if activity.activity_type.value not in allowed_types:
                raise SchemaValidationError(
                    f"Integration candidate {activity.activity_id} is outside its "
                    "owner profile"
                )
            if activity.responsible_service_code not in service_codes:
                raise SchemaValidationError(
                    f"Integration candidate {activity.activity_id} has an unknown "
                    "route service assignment"
                )

        expected_hash = compute_route_integration_content_hash(self.content_dict())
        if self.revised_route_content_hash != expected_hash:
            raise SchemaValidationError(
                "Route integration input hash does not match its canonical content"
            )


def compute_route_integration_content_hash(content: JsonDict) -> str:
    return hashlib.sha256(
        json.dumps(
            content,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _route_context(route: PathwayRoute) -> JsonDict:
    route.validate()
    return {
        "route_id": route.route_id,
        "route_status": route.route_status.value,
        "plausibility": route.plausibility.value,
        "activation_condition": route.activation_condition,
        "primary_treatment_strategy": route.primary_treatment_strategy.value,
        "route_narrative": route.route_narrative,
        "expected_endpoint": route.expected_endpoint,
        "steps": [
            {
                "step_id": step.step_id,
                "step_order": position,
                "lifecycle_stage": step.lifecycle_stage.value,
                "step_description": step.step_description,
                "care_delivery_mode": step.care_delivery_mode.value,
                "care_needs": [
                    {
                        "need_id": need.need_id,
                        "clinical_purpose": need.clinical_purpose,
                        "capability_description": need.capability_description,
                        "work_type": need.work_type,
                        "requiredness": need.requiredness.value,
                        "activation_condition": need.activation_condition,
                    }
                    for need in step.care_needs
                ],
            }
            for position, step in enumerate(route.steps, start=1)
        ],
    }


def _activity_context(activity: ClinicalActivity) -> JsonDict:
    activity.validate()
    content = activity.to_dict()
    content["clinical_timing"]["duration"] = to_jsonable(activity.timing.duration)
    return {
        "activity_id": activity.activity_id,
        "clinical_content": content,
        "dependencies": to_jsonable(activity.dependencies),
        "ownership": {
            "responsible_agent_id": activity.responsible_agent_id,
            "responsible_service_code": activity.responsible_service_code,
            "responsible_service_name": activity.responsible_service_name,
        },
        "activation": {
            "status": activity.activation_status.value,
            "condition": activity.activation_condition,
        },
        "clinical_priority": activity.clinical_priority,
        "source_sequence": activity.sequence,
    }


__all__ = [
    "MDT_ROUTE_INTEGRATION_INPUT_VERSION",
    "MDTRouteIntegrationInput",
    "compute_route_integration_content_hash",
]
