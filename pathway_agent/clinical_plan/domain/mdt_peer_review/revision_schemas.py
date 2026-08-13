"""Immutable contracts for one route-agent peer-review revision."""

from __future__ import annotations

from dataclasses import dataclass

from pathway_agent.clinical_plan.domain.mdt_peer_review.review_schemas import (
    MDTPeerReviewPanel,
)
from pathway_agent.clinical_plan.domain.mdt_peer_review.schemas import (
    MDTRouteReviewInput,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import ClinicalActivity
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError

MDT_ROUTE_AGENT_REVISION_INPUT_VERSION = "1.0.0"
MDT_PEER_REVISION_ROUND = 1
GENERATION_ACTIVITY_VERSION = 1
PEER_REVISED_ACTIVITY_VERSION = 2

SERVICE_REVISION_DECISIONS = ("retain", "remove")
ACTIVITY_REVISION_STATUSES = ("unchanged", "modified", "added")


@dataclass(frozen=True, slots=True)
class MDTRouteAgentRevisionInput:
    """A non-owning view of one agent's revision evidence for exactly one route."""

    source_route_review_input: MDTRouteReviewInput
    source_peer_review_panel: MDTPeerReviewPanel
    reviser_agent_id: str
    input_version: str = MDT_ROUTE_AGENT_REVISION_INPUT_VERSION

    @property
    def source_snapshot_id(self) -> str:
        return self.source_route_review_input.source_snapshot_id

    @property
    def source_snapshot_content_hash(self) -> str:
        return self.source_route_review_input.source_snapshot_content_hash

    @property
    def route_id(self) -> str:
        return self.source_route_review_input.route_id

    @property
    def service_code(self) -> str:
        return str(self.to_dict()["reviser_context"]["selected_service"]["code"])

    def validate(self) -> None:
        from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_input import (
            project_mdt_route_agent_revision_payload,
        )

        project_mdt_route_agent_revision_payload(self)

    def to_dict(self) -> JsonDict:
        from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_input import (
            project_mdt_route_agent_revision_payload,
        )

        return project_mdt_route_agent_revision_payload(self)


@dataclass(frozen=True, slots=True)
class ServiceRevisionDisposition:
    """The final route-local disposition of the reviser's selected service."""

    decision: str
    reason: str

    def validate(self) -> None:
        if self.decision not in SERVICE_REVISION_DECISIONS:
            raise SchemaValidationError("Service revision has an invalid decision")
        if not self.reason.strip():
            raise SchemaValidationError("Service revision requires a reason")

    def to_dict(self) -> JsonDict:
        self.validate()
        return {"decision": self.decision, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class ActivityRevisionRecord:
    """Deterministic identity and version metadata for one output activity."""

    output_activity_position: int
    activity_id: str
    source_activity_id: str
    revision_status: str
    version: int
    changed_fields: tuple[str, ...]
    change_summary: str
    change_reason: str
    basis_review_thread_ids: tuple[str, ...]

    def validate(self) -> None:
        if self.output_activity_position < 1 or not self.activity_id:
            raise SchemaValidationError("ActivityRevisionRecord is incomplete")
        if self.revision_status not in ACTIVITY_REVISION_STATUSES:
            raise SchemaValidationError(
                f"Activity {self.activity_id} has an invalid revision status"
            )
        if len(self.changed_fields) != len(set(self.changed_fields)):
            raise SchemaValidationError(
                f"Activity {self.activity_id} has duplicate changed fields"
            )
        if len(self.basis_review_thread_ids) != len(set(self.basis_review_thread_ids)):
            raise SchemaValidationError(
                f"Activity {self.activity_id} has duplicate review-thread references"
            )

        if self.revision_status == "unchanged":
            if (
                not self.source_activity_id
                or self.version != GENERATION_ACTIVITY_VERSION
                or self.changed_fields
                or self.change_summary
                or self.change_reason
                or self.basis_review_thread_ids
            ):
                raise SchemaValidationError(
                    f"Unchanged activity {self.activity_id} has revision metadata"
                )
        elif self.revision_status == "modified":
            if (
                not self.source_activity_id
                or self.version != PEER_REVISED_ACTIVITY_VERSION
                or not self.changed_fields
                or not self.change_summary.strip()
                or not self.change_reason.strip()
                or not self.basis_review_thread_ids
            ):
                raise SchemaValidationError(
                    f"Modified activity {self.activity_id} lacks revision provenance"
                )
        elif (
            self.source_activity_id
            or self.version != GENERATION_ACTIVITY_VERSION
            or not self.changed_fields
            or not self.change_summary.strip()
            or not self.change_reason.strip()
            or not self.basis_review_thread_ids
        ):
            raise SchemaValidationError(
                f"Added activity {self.activity_id} lacks revision provenance"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "output_activity_position": self.output_activity_position,
            "activity_id": self.activity_id,
            "source_activity_id": self.source_activity_id,
            "revision_status": self.revision_status,
            "version": self.version,
            "changed_fields": list(self.changed_fields),
            "change_summary": self.change_summary,
            "change_reason": self.change_reason,
            "basis_review_thread_ids": list(self.basis_review_thread_ids),
        }


@dataclass(frozen=True, slots=True)
class RemovedActivityRecord:
    """A source activity deliberately omitted from the revised contribution."""

    source_activity_id: str
    tombstone_version: int
    reason: str
    basis_review_thread_ids: tuple[str, ...]

    def validate(self) -> None:
        if (
            not self.source_activity_id
            or self.tombstone_version != PEER_REVISED_ACTIVITY_VERSION
            or not self.reason.strip()
            or not self.basis_review_thread_ids
        ):
            raise SchemaValidationError("RemovedActivityRecord is incomplete")
        if len(self.basis_review_thread_ids) != len(set(self.basis_review_thread_ids)):
            raise SchemaValidationError(
                f"Removed activity {self.source_activity_id} has duplicate thread IDs"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "source_activity_id": self.source_activity_id,
            "tombstone_version": self.tombstone_version,
            "reason": self.reason,
            "basis_review_thread_ids": list(self.basis_review_thread_ids),
        }


@dataclass(frozen=True, slots=True)
class ClinicalAgentRouteRevision:
    """One ClinicalAgent's complete post-review replacement for one route."""

    source_snapshot_id: str
    source_snapshot_content_hash: str
    route_id: str
    agent_id: str
    service_code: str
    revision_input_version: str
    prompt_version: str
    service_disposition: ServiceRevisionDisposition
    revision_summary: str
    activities: tuple[ClinicalActivity, ...]
    activity_revision_records: tuple[ActivityRevisionRecord, ...]
    removed_activities: tuple[RemovedActivityRecord, ...]
    revision_round: int = MDT_PEER_REVISION_ROUND
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not all(
            (
                self.source_snapshot_id,
                self.route_id,
                self.agent_id,
                self.service_code,
                self.revision_input_version,
                self.prompt_version,
                self.revision_summary.strip(),
            )
        ):
            raise SchemaValidationError("ClinicalAgentRouteRevision is incomplete")
        if len(self.source_snapshot_content_hash) != 64:
            raise SchemaValidationError(
                "ClinicalAgentRouteRevision requires a canonical snapshot hash"
            )
        if self.revision_round != MDT_PEER_REVISION_ROUND:
            raise SchemaValidationError(
                "ClinicalAgentRouteRevision has an unknown round"
            )
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaValidationError(
                "ClinicalAgentRouteRevision has an unknown schema version"
            )
        self.service_disposition.validate()
        for activity in self.activities:
            activity.validate()
            if (
                activity.pathway_mapping.route_id != self.route_id
                or activity.responsible_agent_id != self.agent_id
                or activity.responsible_service_code != self.service_code
            ):
                raise SchemaValidationError(
                    f"Revised activity {activity.activity_id} has invalid ownership"
                )
        activity_ids = [item.activity_id for item in self.activities]
        if len(activity_ids) != len(set(activity_ids)):
            raise SchemaValidationError(
                "ClinicalAgentRouteRevision has duplicate activity IDs"
            )

        for record in self.activity_revision_records:
            record.validate()
        positions = [
            record.output_activity_position for record in self.activity_revision_records
        ]
        if positions != list(range(1, len(self.activities) + 1)):
            raise SchemaValidationError(
                "ClinicalAgentRouteRevision records must follow output activity order"
            )
        if [record.activity_id for record in self.activity_revision_records] != (
            activity_ids
        ):
            raise SchemaValidationError(
                "ClinicalAgentRouteRevision records and activities differ"
            )

        for removed in self.removed_activities:
            removed.validate()
        removed_ids = [item.source_activity_id for item in self.removed_activities]
        if len(removed_ids) != len(set(removed_ids)):
            raise SchemaValidationError(
                "ClinicalAgentRouteRevision has duplicate removed activities"
            )
        retained_source_ids = {
            item.source_activity_id
            for item in self.activity_revision_records
            if item.source_activity_id
        }
        if retained_source_ids.intersection(removed_ids):
            raise SchemaValidationError(
                "ClinicalAgentRouteRevision both retains and removes one activity"
            )

        if self.service_disposition.decision == "retain" and not self.activities:
            raise SchemaValidationError(
                "A retained route service requires revised activities"
            )
        if self.service_disposition.decision == "remove" and (
            self.activities or self.activity_revision_records
        ):
            raise SchemaValidationError(
                "A removed route service cannot retain revised activities"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        version_by_id = {
            record.activity_id: record.version
            for record in self.activity_revision_records
        }
        return {
            "source_snapshot_id": self.source_snapshot_id,
            "source_snapshot_content_hash": self.source_snapshot_content_hash,
            "route_id": self.route_id,
            "agent_id": self.agent_id,
            "service_code": self.service_code,
            "revision_input_version": self.revision_input_version,
            "prompt_version": self.prompt_version,
            "revision_round": self.revision_round,
            "service_disposition": self.service_disposition.to_dict(),
            "revision_summary": self.revision_summary,
            "activities": [
                {
                    "activity_id": activity.activity_id,
                    "activity_version": version_by_id[activity.activity_id],
                    **activity.to_dict(),
                }
                for activity in self.activities
            ],
            "activity_revision_records": [
                item.to_dict() for item in self.activity_revision_records
            ],
            "removed_activities": [item.to_dict() for item in self.removed_activities],
            "schema_version": self.schema_version,
        }


__all__ = [
    "ACTIVITY_REVISION_STATUSES",
    "GENERATION_ACTIVITY_VERSION",
    "MDT_PEER_REVISION_ROUND",
    "MDT_ROUTE_AGENT_REVISION_INPUT_VERSION",
    "PEER_REVISED_ACTIVITY_VERSION",
    "SERVICE_REVISION_DECISIONS",
    "ActivityRevisionRecord",
    "ClinicalAgentRouteRevision",
    "MDTRouteAgentRevisionInput",
    "RemovedActivityRecord",
    "ServiceRevisionDisposition",
]
