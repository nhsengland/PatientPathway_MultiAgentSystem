"""Immutable, source-attributed outputs from one-round MDT peer review."""

from __future__ import annotations

from dataclasses import dataclass

from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError

PEER_REVIEW_RECOMMENDATIONS = (
    "keep",
    "revise",
    "remove",
    "no_opinion",
)
SERVICE_PEER_ISSUE_TYPES = (
    "not_indicated",
    "insufficient_patient_basis",
    "scope_mismatch",
    "responsibility_overlap",
    "responsibility_gap",
    "other",
)
ACTIVITY_PEER_ISSUE_TYPES = (
    "not_indicated",
    "insufficient_patient_basis",
    "not_future_work",
    "duplicate",
    "clinical_conflict",
    "wrong_owner",
    "out_of_scope",
    "clinically_inappropriate",
    "other",
)
PEER_REVIEW_GAP_TYPES = (
    "missing_activity",
    "missing_service_capability",
)


@dataclass(frozen=True, slots=True)
class ServicePeerAssessment:
    """One reviewer's whole-object assessment of one selected service."""

    service_code: str
    recommendation: str
    issue_types: tuple[str, ...]
    related_service_codes: tuple[str, ...]
    affected_care_need_ids: tuple[str, ...]
    reason: str
    suggested_change: str

    def validate(self) -> None:
        if not self.service_code or not self.reason:
            raise SchemaValidationError("ServicePeerAssessment is incomplete")
        _validate_recommendation(
            self.recommendation,
            self.issue_types,
            self.suggested_change,
            location=f"service {self.service_code}",
        )
        _validate_controlled_values(
            self.issue_types,
            SERVICE_PEER_ISSUE_TYPES,
            location=f"service {self.service_code} issue_types",
        )
        _require_unique(self.issue_types, f"service {self.service_code} issue_types")
        _require_unique(
            self.related_service_codes,
            f"service {self.service_code} related_service_codes",
        )
        _require_unique(
            self.affected_care_need_ids,
            f"service {self.service_code} affected_care_need_ids",
        )
        if self.service_code in self.related_service_codes:
            raise SchemaValidationError(
                f"Service {self.service_code} cannot reference itself as related"
            )
        if self.recommendation in {"keep", "no_opinion"} and any(
            (
                self.related_service_codes,
                self.affected_care_need_ids,
            )
        ):
            raise SchemaValidationError(
                f"Service {self.service_code} {self.recommendation} cannot carry "
                "related or affected care-need IDs"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "service_code": self.service_code,
            "recommendation": self.recommendation,
            "issue_types": list(self.issue_types),
            "related_service_codes": list(self.related_service_codes),
            "affected_care_need_ids": list(self.affected_care_need_ids),
            "reason": self.reason,
            "suggested_change": self.suggested_change,
        }


@dataclass(frozen=True, slots=True)
class ActivityPeerAssessment:
    """One reviewer's whole-object assessment of one generated activity."""

    activity_id: str
    recommendation: str
    issue_types: tuple[str, ...]
    related_activity_ids: tuple[str, ...]
    reason: str
    suggested_change: str

    def validate(self) -> None:
        if not self.activity_id or not self.reason:
            raise SchemaValidationError("ActivityPeerAssessment is incomplete")
        _validate_recommendation(
            self.recommendation,
            self.issue_types,
            self.suggested_change,
            location=f"activity {self.activity_id}",
        )
        _validate_controlled_values(
            self.issue_types,
            ACTIVITY_PEER_ISSUE_TYPES,
            location=f"activity {self.activity_id} issue_types",
        )
        _require_unique(
            self.issue_types,
            f"activity {self.activity_id} issue_types",
        )
        _require_unique(
            self.related_activity_ids,
            f"activity {self.activity_id} related_activity_ids",
        )
        if self.activity_id in self.related_activity_ids:
            raise SchemaValidationError(
                f"Activity {self.activity_id} cannot reference itself as related"
            )
        if self.recommendation in {"keep", "no_opinion"} and self.related_activity_ids:
            raise SchemaValidationError(
                f"Activity {self.activity_id} {self.recommendation} cannot carry "
                "related IDs"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "activity_id": self.activity_id,
            "recommendation": self.recommendation,
            "issue_types": list(self.issue_types),
            "related_activity_ids": list(self.related_activity_ids),
            "reason": self.reason,
            "suggested_change": self.suggested_change,
        }


@dataclass(frozen=True, slots=True)
class PeerReviewCoverageGap:
    """One atomic clinical omission absent from the reviewed snapshot."""

    gap_id: str
    gap_type: str
    route_id: str
    step_id: str
    care_need_ids: tuple[str, ...]
    missing_clinical_work: str
    patient_evidence: tuple[str, ...]
    suggested_agent_ids: tuple[str, ...]
    recommendation: str

    def validate(self) -> None:
        if not all(
            [
                self.gap_id,
                self.route_id,
                self.missing_clinical_work,
                self.patient_evidence,
                self.recommendation,
            ]
        ):
            raise SchemaValidationError("PeerReviewCoverageGap is incomplete")
        if self.gap_type not in PEER_REVIEW_GAP_TYPES:
            raise SchemaValidationError(
                f"Peer review gap {self.gap_id} has invalid gap_type"
            )
        _require_unique(
            self.care_need_ids,
            f"peer review gap {self.gap_id} care_need_ids",
        )
        _require_unique(
            self.patient_evidence,
            f"peer review gap {self.gap_id} patient_evidence",
        )
        _require_unique(
            self.suggested_agent_ids,
            f"peer review gap {self.gap_id} suggested_agent_ids",
        )
        if self.gap_type == "missing_service_capability" and self.suggested_agent_ids:
            raise SchemaValidationError(
                f"Missing service gap {self.gap_id} cannot claim an existing owner"
            )

    def signature(self) -> str:
        return "|".join(
            [
                self.gap_type,
                self.route_id,
                self.step_id,
                ",".join(sorted(self.care_need_ids)),
                self.missing_clinical_work.strip().casefold(),
            ]
        )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "gap_id": self.gap_id,
            "gap_type": self.gap_type,
            "route_id": self.route_id,
            "step_id": self.step_id,
            "care_need_ids": list(self.care_need_ids),
            "missing_clinical_work": self.missing_clinical_work,
            "patient_evidence": list(self.patient_evidence),
            "suggested_agent_ids": list(self.suggested_agent_ids),
            "recommendation": self.recommendation,
        }


@dataclass(frozen=True, slots=True)
class MDTPeerReviewOpinion:
    """One ClinicalAgent's complete opinion about exactly one pathway route."""

    snapshot_id: str
    snapshot_content_hash: str
    route_id: str
    route_input_version: str
    reviewer_agent_id: str
    prompt_version: str
    reviewer_summary: str
    service_assessments: tuple[ServicePeerAssessment, ...]
    activity_assessments: tuple[ActivityPeerAssessment, ...]
    coverage_gaps: tuple[PeerReviewCoverageGap, ...]
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not all(
            [
                self.snapshot_id,
                self.snapshot_content_hash,
                self.route_id,
                self.route_input_version,
                self.reviewer_agent_id,
                self.prompt_version,
                self.reviewer_summary,
                self.service_assessments,
            ]
        ):
            raise SchemaValidationError("MDTPeerReviewOpinion is incomplete")
        if len(self.snapshot_content_hash) != 64:
            raise SchemaValidationError(
                "MDTPeerReviewOpinion requires a canonical snapshot hash"
            )
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaValidationError(
                "MDTPeerReviewOpinion has an unknown schema version"
            )
        for assessment in self.service_assessments:
            assessment.validate()
        for assessment in self.activity_assessments:
            assessment.validate()
        for gap in self.coverage_gaps:
            gap.validate()
        _require_unique(
            tuple(item.service_code for item in self.service_assessments),
            f"reviewer {self.reviewer_agent_id} service assessments",
        )
        _require_unique(
            tuple(item.activity_id for item in self.activity_assessments),
            f"reviewer {self.reviewer_agent_id} activity assessments",
        )
        gap_ids = tuple(item.gap_id for item in self.coverage_gaps)
        _require_unique(gap_ids, f"reviewer {self.reviewer_agent_id} coverage gaps")
        gap_signatures = tuple(item.signature() for item in self.coverage_gaps)
        _require_unique(
            gap_signatures,
            f"reviewer {self.reviewer_agent_id} coverage gap signatures",
        )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "snapshot_id": self.snapshot_id,
            "snapshot_content_hash": self.snapshot_content_hash,
            "route_id": self.route_id,
            "route_input_version": self.route_input_version,
            "reviewer_agent_id": self.reviewer_agent_id,
            "prompt_version": self.prompt_version,
            "reviewer_summary": self.reviewer_summary,
            "service_assessments": [
                item.to_dict() for item in self.service_assessments
            ],
            "activity_assessments": [
                item.to_dict() for item in self.activity_assessments
            ],
            "coverage_gaps": [item.to_dict() for item in self.coverage_gaps],
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True, slots=True)
class MDTPeerReviewPanel:
    """All independent peer opinions for one route of an immutable snapshot."""

    snapshot_id: str
    snapshot_content_hash: str
    route_id: str
    route_input_version: str
    opinions: tuple[MDTPeerReviewOpinion, ...]
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if (
            not self.snapshot_id
            or len(self.snapshot_content_hash) != 64
            or not self.route_id
            or not self.route_input_version
        ):
            raise SchemaValidationError(
                "MDTPeerReviewPanel requires snapshot and route identity"
            )
        if not self.opinions:
            raise SchemaValidationError("MDTPeerReviewPanel requires peer opinions")
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaValidationError("MDTPeerReviewPanel has unknown schema version")
        reviewer_ids: list[str] = []
        for opinion in self.opinions:
            opinion.validate()
            reviewer_ids.append(opinion.reviewer_agent_id)
            if (
                opinion.snapshot_id != self.snapshot_id
                or opinion.snapshot_content_hash != self.snapshot_content_hash
                or opinion.route_id != self.route_id
                or opinion.route_input_version != self.route_input_version
            ):
                raise SchemaValidationError(
                    "MDTPeerReviewPanel contains an opinion for another route input"
                )
        _require_unique(tuple(reviewer_ids), "MDT peer-review panel reviewers")

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "snapshot_id": self.snapshot_id,
            "snapshot_content_hash": self.snapshot_content_hash,
            "route_id": self.route_id,
            "route_input_version": self.route_input_version,
            "opinions": [item.to_dict() for item in self.opinions],
            "schema_version": self.schema_version,
        }


def _validate_recommendation(
    recommendation: str,
    issue_types: tuple[str, ...],
    suggested_change: str,
    *,
    location: str,
) -> None:
    if recommendation not in PEER_REVIEW_RECOMMENDATIONS:
        raise SchemaValidationError(f"{location} has invalid recommendation")
    if recommendation in {"keep", "no_opinion"}:
        if issue_types or suggested_change:
            raise SchemaValidationError(
                f"{location} {recommendation} cannot carry issues or a change"
            )
    elif not issue_types or not suggested_change:
        raise SchemaValidationError(
            f"{location} {recommendation} requires issues and a suggested change"
        )


def _validate_controlled_values(
    values: tuple[str, ...],
    allowed: tuple[str, ...],
    *,
    location: str,
) -> None:
    unknown = set(values) - set(allowed)
    if unknown:
        raise SchemaValidationError(f"{location} contains unknown values: {unknown}")


def _require_unique(values: tuple[str, ...], location: str) -> None:
    if len(values) != len(set(values)):
        raise SchemaValidationError(f"{location} contains duplicate values")


__all__ = [
    "ACTIVITY_PEER_ISSUE_TYPES",
    "PEER_REVIEW_GAP_TYPES",
    "PEER_REVIEW_RECOMMENDATIONS",
    "SERVICE_PEER_ISSUE_TYPES",
    "ActivityPeerAssessment",
    "MDTPeerReviewOpinion",
    "MDTPeerReviewPanel",
    "PeerReviewCoverageGap",
    "ServicePeerAssessment",
]
