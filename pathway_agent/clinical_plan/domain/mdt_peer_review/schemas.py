"""Immutable schemas for the post-generation MDT review baseline."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError

MDT_REVIEW_SNAPSHOT_VERSION = "1.1.0"
MDT_ROUTE_REVIEW_INPUT_VERSION = "1.0.0"


def freeze_review_json(value: Any) -> Any:
    """Return a recursively immutable copy of a JSON-compatible value."""

    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): freeze_review_json(child) for key, child in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(freeze_review_json(child) for child in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(
        "MDT review snapshot values must already be JSON-compatible; "
        f"received {type(value).__name__}"
    )


def thaw_review_json(value: Any) -> Any:
    """Return a detached, JSON-serialisable copy of frozen review data."""

    if isinstance(value, Mapping):
        return {str(key): thaw_review_json(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [thaw_review_json(child) for child in value]
    return value


def compute_mdt_review_content_hash(payload: Mapping[str, Any]) -> str:
    """Hash only the canonical snapshot content, never its derived identity."""

    return hashlib.sha256(
        json.dumps(
            thaw_review_json(payload),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class MDTReviewAgentRecord:
    """One selected ClinicalAgent and its complete registry-defined profile."""

    rank: int
    agent_id: str
    team_role: str
    clinical_priority: str
    service_codes: tuple[str, ...]
    agent_profile: Mapping[str, Any]

    def validate(self) -> None:
        if self.rank < 1 or not self.agent_id or not self.service_codes:
            raise SchemaValidationError("MDTReviewAgentRecord is incomplete")
        if self.team_role not in {"lead", "core", "supporting"}:
            raise SchemaValidationError(
                f"MDT review agent {self.agent_id} has invalid team_role"
            )
        if self.clinical_priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"MDT review agent {self.agent_id} has invalid clinical_priority"
            )
        if len(self.service_codes) != len(set(self.service_codes)):
            raise SchemaValidationError(
                f"MDT review agent {self.agent_id} has duplicate service codes"
            )
        required_profile_fields = {
            "agent_name",
            "expertise_scope",
            "allowed_activity_types",
            "constraints",
        }
        if set(self.agent_profile) != required_profile_fields:
            raise SchemaValidationError(
                f"MDT review agent {self.agent_id} has an incomplete profile"
            )
        if (
            not str(self.agent_profile["agent_name"]).strip()
            or not str(self.agent_profile["expertise_scope"]).strip()
        ):
            raise SchemaValidationError(
                f"MDT review agent {self.agent_id} requires profile identity"
            )
        allowed = self.agent_profile["allowed_activity_types"]
        if not isinstance(allowed, tuple) or not allowed:
            raise SchemaValidationError(
                f"MDT review agent {self.agent_id} requires allowed activity types"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "rank": self.rank,
            "agent_id": self.agent_id,
            "team_role": self.team_role,
            "clinical_priority": self.clinical_priority,
            "service_codes": list(self.service_codes),
            "agent_profile": thaw_review_json(self.agent_profile),
        }


@dataclass(frozen=True, slots=True)
class MDTReviewServiceRecord:
    """One selected service without the Identification Agent's search history."""

    code: str
    title: str
    group_id: str
    paediatric: bool
    agent_code: str
    route_assignments: tuple[Mapping[str, Any], ...]

    def validate(self) -> None:
        if not all(
            [
                self.code,
                self.title,
                self.group_id,
                self.agent_code,
                self.route_assignments,
            ]
        ):
            raise SchemaValidationError("MDTReviewServiceRecord is incomplete")
        if type(self.paediatric) is not bool:
            raise SchemaValidationError(
                f"MDT review service {self.code} paediatric must be boolean"
            )
        expected_assignment_fields = {
            "route_id",
            "route_plausibility",
            "team_role",
            "priority",
            "supports_need_ids",
            "responsibility",
            "selection_reason",
            "care_steps",
            "involvement_status",
            "activation_condition",
            "selected_agents",
        }
        for assignment in self.route_assignments:
            if set(assignment) != expected_assignment_fields:
                raise SchemaValidationError(
                    f"MDT review service {self.code} has an invalid route assignment"
                )
            supports_need_ids = assignment["supports_need_ids"]
            care_steps = assignment["care_steps"]
            selected_agents = assignment["selected_agents"]
            if (
                not isinstance(supports_need_ids, tuple)
                or not isinstance(care_steps, tuple)
                or not isinstance(selected_agents, tuple)
                or not selected_agents
            ):
                raise SchemaValidationError(
                    f"MDT review service {self.code} has malformed route assignment "
                    "collections"
                )
            if len(supports_need_ids) != len(set(supports_need_ids)):
                raise SchemaValidationError(
                    f"MDT review service {self.code} has duplicate supported care needs"
                )
            if len(care_steps) != len(set(care_steps)):
                raise SchemaValidationError(
                    f"MDT review service {self.code} has duplicate care steps"
                )
        route_ids = [str(item.get("route_id") or "") for item in self.route_assignments]
        if any(not route_id for route_id in route_ids):
            raise SchemaValidationError(
                f"MDT review service {self.code} has an incomplete route assignment"
            )
        if len(route_ids) != len(set(route_ids)):
            raise SchemaValidationError(
                f"MDT review service {self.code} has duplicate route assignments"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "code": self.code,
            "title": self.title,
            "group_id": self.group_id,
            "paediatric": self.paediatric,
            "agent_code": self.agent_code,
            "route_assignments": [
                thaw_review_json(item) for item in self.route_assignments
            ],
        }


@dataclass(frozen=True, slots=True)
class MDTReviewActivityRecord:
    """Complete clinical activity content needed to review one generated activity.

    Execution-duration estimates are deliberately absent: generation leaves them
    unknown and the later resource-management stage owns their estimation.
    """

    activity_id: str
    pathway_mapping: Mapping[str, Any]
    activity_name: str
    activity_type: str
    clinical_rationale: str
    responsibilities: tuple[Mapping[str, Any], ...]
    clinical_timing: Mapping[str, Any]
    delivery_requirements: Mapping[str, Any]
    dependencies: Mapping[str, Any]
    completion_and_safety: Mapping[str, Any]
    detail: Mapping[str, Any]
    responsible_agent_id: str
    responsible_service_code: str
    responsible_service_name: str
    clinical_priority: str
    activation_status: str
    activation_condition: str
    sequence: int

    def validate(self) -> None:
        required = (
            self.activity_id,
            self.activity_name,
            self.activity_type,
            self.clinical_rationale,
            self.responsibilities,
            self.responsible_agent_id,
            self.responsible_service_code,
            self.responsible_service_name,
        )
        if not all(required):
            raise SchemaValidationError("MDTReviewActivityRecord is incomplete")
        if self.sequence < 1:
            raise SchemaValidationError(
                f"MDT review activity {self.activity_id} has invalid sequence"
            )
        if self.clinical_priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"MDT review activity {self.activity_id} has invalid priority"
            )
        if self.activation_status not in {"active", "conditional"}:
            raise SchemaValidationError(
                f"MDT review activity {self.activity_id} has invalid activation"
            )
        if self.activation_status == "active" and self.activation_condition:
            raise SchemaValidationError(
                f"Active MDT review activity {self.activity_id} cannot have a condition"
            )
        if self.activation_status == "conditional" and not self.activation_condition:
            raise SchemaValidationError(
                f"Conditional MDT review activity {self.activity_id} requires a condition"
            )
        route_id = str(self.pathway_mapping.get("route_id") or "")
        step_id = str(self.pathway_mapping.get("step_id") or "")
        care_need_ids = self.pathway_mapping.get("care_need_ids")
        if not route_id or not step_id or not isinstance(care_need_ids, tuple):
            raise SchemaValidationError(
                f"MDT review activity {self.activity_id} has incomplete pathway mapping"
            )
        if len(care_need_ids) != len(set(care_need_ids)):
            raise SchemaValidationError(
                f"MDT review activity {self.activity_id} has duplicate care-need "
                "mappings"
            )
        if set(self.clinical_timing) != {"urgency", "clinical_window"}:
            raise SchemaValidationError(
                f"MDT review activity {self.activity_id} has invalid clinical timing"
            )
        if set(self.dependencies) != {"care_need_ids", "clinical_prerequisites"}:
            raise SchemaValidationError(
                f"MDT review activity {self.activity_id} has invalid dependencies"
            )
        if set(self.completion_and_safety) != {
            "completion_criteria",
            "monitoring",
            "escalation_criteria",
        }:
            raise SchemaValidationError(
                f"MDT review activity {self.activity_id} has invalid safety content"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "activity_id": self.activity_id,
            "pathway_mapping": thaw_review_json(self.pathway_mapping),
            "activity_name": self.activity_name,
            "activity_type": self.activity_type,
            "clinical_rationale": self.clinical_rationale,
            "responsibilities": [
                thaw_review_json(item) for item in self.responsibilities
            ],
            "clinical_timing": thaw_review_json(self.clinical_timing),
            "delivery_requirements": thaw_review_json(self.delivery_requirements),
            "dependencies": thaw_review_json(self.dependencies),
            "completion_and_safety": thaw_review_json(self.completion_and_safety),
            "detail": thaw_review_json(self.detail),
            "responsible_agent_id": self.responsible_agent_id,
            "responsible_service_code": self.responsible_service_code,
            "responsible_service_name": self.responsible_service_name,
            "clinical_priority": self.clinical_priority,
            "activation_status": self.activation_status,
            "activation_condition": self.activation_condition,
            "sequence": self.sequence,
        }


@dataclass(frozen=True, slots=True)
class MDTReviewContributionRecord:
    """One ClinicalAgent's immutable pre-review activity contribution."""

    agent_id: str
    activities: tuple[MDTReviewActivityRecord, ...]

    def validate(self) -> None:
        if not self.agent_id or not self.activities:
            raise SchemaValidationError("MDTReviewContributionRecord is incomplete")
        for activity in self.activities:
            activity.validate()
            if activity.responsible_agent_id != self.agent_id:
                raise SchemaValidationError(
                    f"Contribution {self.agent_id} contains activity owned by "
                    f"{activity.responsible_agent_id}"
                )
        activity_ids = [activity.activity_id for activity in self.activities]
        if len(activity_ids) != len(set(activity_ids)):
            raise SchemaValidationError(
                f"MDT review contribution {self.agent_id} has duplicate activities"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "agent_id": self.agent_id,
            "activities": [activity.to_dict() for activity in self.activities],
        }


@dataclass(frozen=True, slots=True)
class MDTReviewSnapshot:
    """Deeply immutable, globally shared baseline for one review round.

    Validation protects the snapshot's structure, provenance and references.  It
    deliberately does not reconcile semantic claims made by different upstream
    stages: in particular, an activity's optional care-need mapping is not an
    assertion that its responsible service previously listed that need in
    ``supports_need_ids``.  Such disagreements are preserved for peer review.
    """

    snapshot_id: str
    content_hash: str
    case_id: str
    patient_state: Mapping[str, Any]
    pathway_frame: Mapping[str, Any]
    selected_services: tuple[MDTReviewServiceRecord, ...]
    clinical_agents: tuple[MDTReviewAgentRecord, ...]
    contributions: tuple[MDTReviewContributionRecord, ...]
    snapshot_version: str = MDT_REVIEW_SNAPSHOT_VERSION
    schema_version: str = SCHEMA_VERSION

    def content_dict(self) -> JsonDict:
        """Return the exact canonical content covered by ``content_hash``."""

        return {
            "case_id": self.case_id,
            "patient_state": thaw_review_json(self.patient_state),
            "pathway_frame": thaw_review_json(self.pathway_frame),
            "selected_services": [item.to_dict() for item in self.selected_services],
            "clinical_agents": [item.to_dict() for item in self.clinical_agents],
            "contributions": [item.to_dict() for item in self.contributions],
            "snapshot_version": self.snapshot_version,
            "schema_version": self.schema_version,
        }

    def validate(self) -> None:
        if not self.case_id:
            raise SchemaValidationError("MDTReviewSnapshot.case_id is required")
        if self.snapshot_version != MDT_REVIEW_SNAPSHOT_VERSION:
            raise SchemaValidationError("MDTReviewSnapshot has an unknown version")
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaValidationError(
                "MDTReviewSnapshot has an unknown schema version"
            )
        if self.patient_state.get("case_id") != self.case_id:
            raise SchemaValidationError(
                "MDTReviewSnapshot patient and snapshot case IDs differ"
            )
        if not self.pathway_frame.get("routes"):
            raise SchemaValidationError("MDTReviewSnapshot requires pathway routes")
        if (
            not self.selected_services
            or not self.clinical_agents
            or not self.contributions
        ):
            raise SchemaValidationError(
                "MDTReviewSnapshot requires services, agents and contributions"
            )
        for service in self.selected_services:
            service.validate()
        for agent in self.clinical_agents:
            agent.validate()
        for contribution in self.contributions:
            contribution.validate()

        agent_ids = [agent.agent_id for agent in self.clinical_agents]
        contribution_ids = [item.agent_id for item in self.contributions]
        if len(agent_ids) != len(set(agent_ids)):
            raise SchemaValidationError("MDTReviewSnapshot has duplicate agents")
        if contribution_ids != agent_ids:
            raise SchemaValidationError(
                "MDTReviewSnapshot requires one ordered contribution per selected agent"
            )
        ranks = [agent.rank for agent in self.clinical_agents]
        if ranks != list(range(1, len(self.clinical_agents) + 1)):
            raise SchemaValidationError(
                "MDTReviewSnapshot agent ranks must be consecutive"
            )

        services_by_code = {service.code: service for service in self.selected_services}
        if len(services_by_code) != len(self.selected_services):
            raise SchemaValidationError("MDTReviewSnapshot has duplicate services")
        agents_by_id = {agent.agent_id: agent for agent in self.clinical_agents}
        represented_service_codes = {
            code for agent in self.clinical_agents for code in agent.service_codes
        }
        if represented_service_codes != set(services_by_code):
            raise SchemaValidationError(
                "MDTReviewSnapshot service and ClinicalAgent rosters differ"
            )
        for service in self.selected_services:
            agent = agents_by_id.get(service.agent_code)
            if agent is None or service.code not in agent.service_codes:
                raise SchemaValidationError(
                    f"MDT review service {service.code} has no matching ClinicalAgent"
                )

        pathway_index = _pathway_index(self.pathway_frame)
        all_need_ids = {
            need_id for step_needs in pathway_index.values() for need_id in step_needs
        }
        selected_service_routes = _validate_service_assignment_references(
            self.selected_services,
            pathway_index,
        )
        activity_ids: list[str] = []
        for contribution in self.contributions:
            agent = agents_by_id[contribution.agent_id]
            allowed_types = set(agent.agent_profile["allowed_activity_types"])
            for activity in contribution.activities:
                activity_ids.append(activity.activity_id)
                service = services_by_code.get(activity.responsible_service_code)
                if (
                    service is None
                    or service.agent_code != contribution.agent_id
                    or service.title != activity.responsible_service_name
                ):
                    raise SchemaValidationError(
                        f"MDT review activity {activity.activity_id} has invalid service "
                        "ownership"
                    )
                if activity.activity_type not in allowed_types:
                    raise SchemaValidationError(
                        f"MDT review activity {activity.activity_id} is outside agent scope"
                    )
                route_id = str(activity.pathway_mapping["route_id"])
                step_id = str(activity.pathway_mapping["step_id"])
                care_need_ids = set(activity.pathway_mapping["care_need_ids"])
                if (
                    activity.responsible_service_code,
                    route_id,
                ) not in selected_service_routes:
                    raise SchemaValidationError(
                        f"MDT review activity {activity.activity_id} uses service "
                        f"{activity.responsible_service_code} outside its selected "
                        f"route {route_id}"
                    )
                step_needs = pathway_index.get((route_id, step_id))
                if step_needs is None or not care_need_ids <= step_needs:
                    raise SchemaValidationError(
                        f"MDT review activity {activity.activity_id} has invalid pathway "
                        "mapping"
                    )
                dependency_needs = set(activity.dependencies["care_need_ids"])
                if not dependency_needs <= all_need_ids:
                    raise SchemaValidationError(
                        f"MDT review activity {activity.activity_id} has unknown "
                        "dependency care needs"
                    )
        if len(activity_ids) != len(set(activity_ids)):
            raise SchemaValidationError(
                "MDTReviewSnapshot requires globally unique activity IDs"
            )

        expected_hash = compute_mdt_review_content_hash(self.content_dict())
        if self.content_hash != expected_hash:
            raise SchemaValidationError(
                "MDTReviewSnapshot content_hash does not match canonical content"
            )
        if self.snapshot_id != f"mdt-review-{self.content_hash[:20]}":
            raise SchemaValidationError(
                "MDTReviewSnapshot snapshot_id does not match content_hash"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "snapshot_id": self.snapshot_id,
            "content_hash": self.content_hash,
            **self.content_dict(),
        }


@dataclass(frozen=True, slots=True)
class MDTRouteReviewInput:
    """A non-owning, route-local view over one immutable review snapshot.

    The wrapper deliberately stores only the source snapshot reference and a
    route identifier.  Its JSON payload is projected on demand, so patient and
    review data remain stored exactly once in :class:`MDTReviewSnapshot`.
    """

    source_snapshot: MDTReviewSnapshot
    route_id: str
    input_version: str = MDT_ROUTE_REVIEW_INPUT_VERSION

    @property
    def source_snapshot_id(self) -> str:
        return self.source_snapshot.snapshot_id

    @property
    def source_snapshot_content_hash(self) -> str:
        return self.source_snapshot.content_hash

    @property
    def case_id(self) -> str:
        return self.source_snapshot.case_id

    @property
    def reviewer_agent_ids(self) -> tuple[str, ...]:
        payload = _project_route_review_payload(self)
        return tuple(
            str(agent["agent_id"]) for agent in payload["clinical_agents"]
        )

    def validate(self) -> None:
        _project_route_review_payload(self)

    def to_dict(self) -> JsonDict:
        return _project_route_review_payload(self)


def _project_route_review_payload(route_input: MDTRouteReviewInput) -> JsonDict:
    """Materialise one deterministic route-local peer-review input payload."""

    snapshot = route_input.source_snapshot
    snapshot.validate()
    if route_input.input_version != MDT_ROUTE_REVIEW_INPUT_VERSION:
        raise SchemaValidationError("MDTRouteReviewInput has an unknown version")
    if not route_input.route_id:
        raise SchemaValidationError("MDTRouteReviewInput.route_id is required")

    matching_routes = [
        route
        for route in snapshot.pathway_frame["routes"]
        if route.get("route_id") == route_input.route_id
    ]
    if len(matching_routes) != 1:
        raise SchemaValidationError(
            f"MDTRouteReviewInput references unknown route {route_input.route_id}"
        )
    route = matching_routes[0]
    route_need_ids = {
        str(need["need_id"])
        for step in route["steps"]
        for need in step["care_needs"]
    }

    agents_by_id = {agent.agent_id: agent for agent in snapshot.clinical_agents}
    route_agent_context: dict[str, dict[str, list[str]]] = {}
    route_services: list[JsonDict] = []
    for service in snapshot.selected_services:
        assignments = [
            assignment
            for assignment in service.route_assignments
            if assignment["route_id"] == route_input.route_id
        ]
        if not assignments:
            continue
        if len(assignments) != 1:
            raise SchemaValidationError(
                f"MDT review service {service.code} has ambiguous assignment for "
                f"route {route_input.route_id}"
            )
        assignment = assignments[0]
        service_payload = service.to_dict()
        service_payload["route_assignments"] = [thaw_review_json(assignment)]
        route_services.append(service_payload)

        for selected_agent in assignment["selected_agents"]:
            agent_id = str(selected_agent["agent_id"])
            if agent_id not in agents_by_id:
                raise SchemaValidationError(
                    f"Route {route_input.route_id} references unknown ClinicalAgent "
                    f"{agent_id}"
                )
            if agent_id != service.agent_code:
                raise SchemaValidationError(
                    f"Route {route_input.route_id} service {service.code} has an "
                    "inconsistent ClinicalAgent assignment"
                )
            context = route_agent_context.setdefault(
                agent_id,
                {"service_codes": [], "team_roles": [], "priorities": []},
            )
            context["service_codes"].append(service.code)
            context["team_roles"].append(str(selected_agent["team_role"]))
            context["priorities"].append(str(assignment["priority"]))

    if not route_services or not route_agent_context:
        raise SchemaValidationError(
            f"MDTRouteReviewInput route {route_input.route_id} requires selected "
            "services and ClinicalAgents"
        )

    role_rank = {"lead": 0, "core": 1, "supporting": 2}
    priority_rank = {"critical": 0, "urgent": 1, "routine": 2}

    def route_role(agent_id: str) -> str:
        roles = route_agent_context[agent_id]["team_roles"]
        try:
            return min(roles, key=role_rank.__getitem__)
        except (KeyError, ValueError) as exc:
            raise SchemaValidationError(
                f"Route {route_input.route_id} ClinicalAgent {agent_id} has an "
                "invalid route team role"
            ) from exc

    def route_priority(agent_id: str) -> str:
        priorities = route_agent_context[agent_id]["priorities"]
        try:
            return min(priorities, key=priority_rank.__getitem__)
        except (KeyError, ValueError) as exc:
            raise SchemaValidationError(
                f"Route {route_input.route_id} ClinicalAgent {agent_id} has an "
                "invalid route clinical priority"
            ) from exc

    ordered_agent_ids = sorted(
        route_agent_context,
        key=lambda agent_id: (
            role_rank[route_role(agent_id)],
            priority_rank[route_priority(agent_id)],
            agents_by_id[agent_id].rank,
            agent_id,
        ),
    )
    route_agents: list[JsonDict] = []
    for rank, agent_id in enumerate(ordered_agent_ids, start=1):
        source_agent = agents_by_id[agent_id]
        route_agents.append(
            {
                "rank": rank,
                "agent_id": agent_id,
                "team_role": route_role(agent_id),
                "clinical_priority": route_priority(agent_id),
                "service_codes": list(
                    dict.fromkeys(route_agent_context[agent_id]["service_codes"])
                ),
                "agent_profile": thaw_review_json(source_agent.agent_profile),
            }
        )

    contributions_by_id = {
        contribution.agent_id: contribution
        for contribution in snapshot.contributions
    }
    route_contributions: list[JsonDict] = []
    projected_activity_ids: list[str] = []
    for agent_id in ordered_agent_ids:
        contribution = contributions_by_id[agent_id]
        activities = [
            activity
            for activity in contribution.activities
            if activity.pathway_mapping["route_id"] == route_input.route_id
        ]
        activity_payloads: list[JsonDict] = []
        for activity in activities:
            dependency_need_ids = {
                str(need_id) for need_id in activity.dependencies["care_need_ids"]
            }
            cross_route_needs = dependency_need_ids - route_need_ids
            if cross_route_needs:
                raise SchemaValidationError(
                    f"MDT review activity {activity.activity_id} has dependencies "
                    f"outside route {route_input.route_id}: "
                    f"{sorted(cross_route_needs)}"
                )
            activity_payloads.append(activity.to_dict())
            projected_activity_ids.append(activity.activity_id)
        route_contributions.append(
            {
                "agent_id": agent_id,
                "activities": activity_payloads,
            }
        )

    expected_activity_ids = [
        activity.activity_id
        for contribution in snapshot.contributions
        for activity in contribution.activities
        if activity.pathway_mapping["route_id"] == route_input.route_id
    ]
    if set(projected_activity_ids) != set(expected_activity_ids):
        raise SchemaValidationError(
            f"MDTRouteReviewInput route {route_input.route_id} cannot account for "
            "all route activities"
        )

    return {
        "source_snapshot_id": snapshot.snapshot_id,
        "source_snapshot_content_hash": snapshot.content_hash,
        "case_id": snapshot.case_id,
        "route_id": route_input.route_id,
        "patient_state": thaw_review_json(snapshot.patient_state),
        "pathway_frame": {
            "routes": [thaw_review_json(route)],
            "schema_version": snapshot.pathway_frame["schema_version"],
        },
        "selected_services": route_services,
        "clinical_agents": route_agents,
        "contributions": route_contributions,
        "input_version": route_input.input_version,
        "schema_version": snapshot.schema_version,
    }


def _pathway_index(
    pathway_frame: Mapping[str, Any],
) -> dict[tuple[str, str], set[str]]:
    result: dict[tuple[str, str], set[str]] = {}
    for route in pathway_frame.get("routes", ()):  # type: ignore[union-attr]
        route_id = str(route.get("route_id") or "")
        for step in route.get("steps", ()):  # type: ignore[union-attr]
            step_id = str(step.get("step_id") or "")
            result[(route_id, step_id)] = {
                str(need.get("need_id") or "")
                for need in step.get("care_needs", ())
                if need.get("need_id")
            }
    return result


def _validate_service_assignment_references(
    services: tuple[MDTReviewServiceRecord, ...],
    pathway_index: Mapping[tuple[str, str], set[str]],
) -> set[tuple[str, str]]:
    """Validate the Service Identification claims without redefining activities.

    A service assignment must point into the frozen pathway, but its
    ``supports_need_ids`` remain an independent upstream mapping.  They are not
    used as an allow-list for later ClinicalAgent activity mappings.
    """

    route_steps: dict[str, set[str]] = {}
    route_needs: dict[str, set[str]] = {}
    for (route_id, step_id), need_ids in pathway_index.items():
        route_steps.setdefault(route_id, set()).add(step_id)
        route_needs.setdefault(route_id, set()).update(need_ids)

    selected_service_routes: set[tuple[str, str]] = set()
    for service in services:
        for assignment in service.route_assignments:
            route_id = str(assignment["route_id"])
            if route_id not in route_steps:
                raise SchemaValidationError(
                    f"MDT review service {service.code} references unknown route "
                    f"{route_id}"
                )
            selected_service_routes.add((service.code, route_id))

            supported_need_ids = {
                str(need_id) for need_id in assignment["supports_need_ids"]
            }
            unknown_supported_needs = supported_need_ids - route_needs[route_id]
            if unknown_supported_needs:
                raise SchemaValidationError(
                    f"MDT review service {service.code} references care needs outside "
                    f"route {route_id}: {sorted(unknown_supported_needs)}"
                )

            care_steps = {str(step_id) for step_id in assignment["care_steps"]}
            unknown_care_steps = care_steps - route_steps[route_id]
            if unknown_care_steps:
                raise SchemaValidationError(
                    f"MDT review service {service.code} references steps outside route "
                    f"{route_id}: {sorted(unknown_care_steps)}"
                )

    return selected_service_routes
