"""Route-level, registry-constrained service-selection models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from pathway_agent.clinical_plan.domain.pathway.schemas import RoutePlausibility
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError


class ServiceInvolvementStatus(str, Enum):
    REQUIRED = "required"
    CONDITIONAL = "conditional"


@dataclass(slots=True)
class AgentAssignment:
    """One selected agent's route-scoped service contribution."""

    agent_id: str
    assigned_need_ids: list[str]
    accountable_need_ids: list[str]
    team_role: str
    responsibility: str
    selection_reason: str

    def validate(self) -> None:
        if not all(
            [
                self.agent_id,
                self.responsibility,
                self.selection_reason,
            ]
        ):
            raise SchemaValidationError(
                "AgentAssignment requires an agent, responsibility and selection reason"
            )
        if self.team_role not in {"lead", "core", "supporting"}:
            raise SchemaValidationError(
                f"AgentAssignment {self.agent_id} has invalid team_role"
            )
        if len(self.assigned_need_ids) != len(set(self.assigned_need_ids)):
            raise SchemaValidationError(
                f"AgentAssignment {self.agent_id} has duplicate assigned needs"
            )
        if len(self.accountable_need_ids) != len(set(self.accountable_need_ids)):
            raise SchemaValidationError(
                f"AgentAssignment {self.agent_id} has duplicate accountable needs"
            )
        if set(self.accountable_need_ids) - set(self.assigned_need_ids):
            raise SchemaValidationError(
                f"AgentAssignment {self.agent_id} is accountable for unassigned needs"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "agent_id": self.agent_id,
            "assigned_need_ids": list(self.assigned_need_ids),
            "accountable_need_ids": list(self.accountable_need_ids),
            "team_role": self.team_role,
            "responsibility": self.responsibility,
            "selection_reason": self.selection_reason,
        }


@dataclass(slots=True)
class RouteServiceAssignment:
    """One service's responsibility within one complete predicted route."""

    route_id: str
    route_plausibility: RoutePlausibility
    team_role: str
    priority: str
    involvement_status: ServiceInvolvementStatus
    activation_condition: str
    supports_need_ids: list[str]
    responsibility: str
    selection_reason: str
    care_steps: list[str]
    agent_assignments: list[AgentAssignment]

    def validate(self) -> None:
        if not all(
            [
                self.route_id,
                self.responsibility,
                self.selection_reason,
                self.agent_assignments,
            ]
        ):
            raise SchemaValidationError(
                f"Route service assignment {self.route_id or '<unknown>'} is incomplete"
            )
        if self.team_role not in {"lead", "core", "supporting"}:
            raise SchemaValidationError(
                f"Route {self.route_id} service has invalid team_role: {self.team_role}"
            )
        if self.priority not in {"critical", "urgent", "routine"}:
            raise SchemaValidationError(
                f"Route {self.route_id} service has invalid priority: {self.priority}"
            )
        if self.involvement_status == ServiceInvolvementStatus.REQUIRED:
            if self.activation_condition:
                raise SchemaValidationError(
                    f"Required route service {self.route_id} cannot have activation"
                )
        elif self.involvement_status == ServiceInvolvementStatus.CONDITIONAL:
            if not self.activation_condition:
                raise SchemaValidationError(
                    f"Conditional route service {self.route_id} requires activation"
                )
        else:
            raise SchemaValidationError(
                f"Route {self.route_id} service has invalid involvement_status"
            )
        if self.team_role == "lead" and (
            self.involvement_status != ServiceInvolvementStatus.REQUIRED
        ):
            raise SchemaValidationError(
                f"Route {self.route_id} requires a required lead service"
            )

        agent_ids = [assignment.agent_id for assignment in self.agent_assignments]
        if len(agent_ids) != len(set(agent_ids)):
            raise SchemaValidationError(
                f"Route {self.route_id} service has duplicate agent assignments"
            )
        assigned: list[str] = []
        accountable: list[str] = []
        lead_agents: list[str] = []
        for assignment in self.agent_assignments:
            assignment.validate()
            if set(assignment.assigned_need_ids) - set(self.supports_need_ids):
                raise SchemaValidationError(
                    f"{assignment.agent_id} is assigned needs outside its service scope"
                )
            assigned.extend(assignment.assigned_need_ids)
            accountable.extend(assignment.accountable_need_ids)
            if assignment.team_role == "lead":
                lead_agents.append(assignment.agent_id)
        if set(assigned) != set(self.supports_need_ids):
            raise SchemaValidationError(
                f"Route {self.route_id} selected agents must support every service need"
            )
        duplicate_accountability = {
            need_id for need_id in accountable if accountable.count(need_id) > 1
        }
        if duplicate_accountability:
            raise SchemaValidationError(
                "A service cannot assign duplicate accountability for route care needs: "
                f"{sorted(duplicate_accountability)}"
            )
        if self.team_role == "lead" and len(lead_agents) != 1:
            raise SchemaValidationError(
                f"Lead service for route {self.route_id} requires exactly one lead agent"
            )
        if self.team_role != "lead" and lead_agents:
            raise SchemaValidationError(
                f"Non-lead service for route {self.route_id} cannot contain a lead agent"
            )
        if not any(
            assignment.team_role == self.team_role
            for assignment in self.agent_assignments
        ):
            raise SchemaValidationError(
                f"Route {self.route_id} service role has no matching selected agent"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "route_id": self.route_id,
            "route_plausibility": self.route_plausibility.value,
            "team_role": self.team_role,
            "priority": self.priority,
            "supports_need_ids": list(self.supports_need_ids),
            "responsibility": self.responsibility,
            "selection_reason": self.selection_reason,
            "care_steps": list(self.care_steps),
            "involvement_status": self.involvement_status.value,
            "activation_condition": self.activation_condition,
            "selected_agents": [item.to_dict() for item in self.agent_assignments],
        }


@dataclass(slots=True)
class SelectedService:
    """One legal registry service with route-specific responsibilities."""

    code: str
    title: str
    group_id: str
    paediatric: bool
    agent_code: str
    route_assignments: list[RouteServiceAssignment]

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
            raise SchemaValidationError(
                f"Service {self.code or '<unknown>'} requires registry metadata and "
                "route assignments"
            )
        if not isinstance(self.paediatric, bool):
            raise SchemaValidationError(
                f"Service {self.code} paediatric must be a boolean"
            )
        route_ids = [item.route_id for item in self.route_assignments]
        if len(route_ids) != len(set(route_ids)):
            raise SchemaValidationError(
                f"Service {self.code} has duplicate assignments for one route"
            )
        for route_assignment in self.route_assignments:
            route_assignment.validate()
            unknown_agents = {
                assignment.agent_id
                for assignment in route_assignment.agent_assignments
                if assignment.agent_id not in self.mapped_agent_ids
            }
            if unknown_agents:
                raise SchemaValidationError(
                    f"Service {self.code} has non-registry agents: "
                    f"{sorted(unknown_agents)}"
                )

    @property
    def candidate_id(self) -> str:
        """Backward-compatible runtime alias for the canonical service code."""

        return self.code

    @property
    def service_code(self) -> str:
        """Backward-compatible runtime alias for the canonical service code."""

        return self.code

    @property
    def service_name(self) -> str:
        """Backward-compatible runtime alias for the canonical service title."""

        return self.title

    @property
    def mapped_agent_ids(self) -> list[str]:
        """Expose the registry's deterministic one-service/one-agent mapping."""

        return [self.agent_code]

    @property
    def supports_need_ids(self) -> list[str]:
        return _dedupe(
            need_id
            for route_assignment in self.route_assignments
            for need_id in route_assignment.supports_need_ids
        )

    @property
    def care_phases(self) -> list[str]:
        return _dedupe(
            step_id
            for route_assignment in self.route_assignments
            for step_id in route_assignment.care_steps
        )

    @property
    def involvement_status(self) -> ServiceInvolvementStatus:
        if any(
            item.involvement_status == ServiceInvolvementStatus.REQUIRED
            for item in self.route_assignments
        ):
            return ServiceInvolvementStatus.REQUIRED
        return ServiceInvolvementStatus.CONDITIONAL

    @property
    def activation_condition(self) -> str:
        if self.involvement_status == ServiceInvolvementStatus.REQUIRED:
            return ""
        return "; ".join(
            _dedupe(
                item.activation_condition
                for item in self.route_assignments
                if item.activation_condition
            )
        )

    @property
    def priority(self) -> str:
        rank = {"critical": 0, "urgent": 1, "routine": 2}
        return min(
            (item.priority for item in self.route_assignments),
            key=rank.__getitem__,
        )

    @property
    def agent_assignments(self) -> list[AgentAssignment]:
        """Aggregate route assignments for the existing Clinical Agent stage."""

        grouped: dict[str, dict[str, list[str]]] = {}
        role_rank = {"lead": 0, "core": 1, "supporting": 2}
        for route_assignment in self.route_assignments:
            for assignment in route_assignment.agent_assignments:
                row = grouped.setdefault(
                    assignment.agent_id,
                    {
                        "roles": [],
                        "responsibilities": [],
                        "reasons": [],
                        "assigned": [],
                        "accountable": [],
                    },
                )
                aggregate_role = assignment.team_role
                if (
                    aggregate_role == "lead"
                    and route_assignment.route_plausibility != RoutePlausibility.LEADING
                ):
                    aggregate_role = "core"
                row["roles"].append(aggregate_role)
                row["responsibilities"].append(assignment.responsibility)
                row["reasons"].append(assignment.selection_reason)
                row["assigned"].extend(assignment.assigned_need_ids)
                row["accountable"].extend(assignment.accountable_need_ids)
        return [
            AgentAssignment(
                agent_id=agent_id,
                assigned_need_ids=_dedupe(row["assigned"]),
                accountable_need_ids=_dedupe(row["accountable"]),
                team_role=min(row["roles"], key=role_rank.__getitem__),
                responsibility=" | ".join(_dedupe(row["responsibilities"])),
                selection_reason=" | ".join(_dedupe(row["reasons"])),
            )
            for agent_id, row in grouped.items()
        ]

    @property
    def selection_reason(self) -> str:
        return " | ".join(
            _dedupe(item.selection_reason for item in self.route_assignments)
        )

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "code": self.code,
            "title": self.title,
            "group_id": self.group_id,
            "paediatric": self.paediatric,
            "agent_code": self.agent_code,
            "route_assignments": [item.to_dict() for item in self.route_assignments],
        }


@dataclass(slots=True)
class ServiceIdentificationResult:
    """Complete route-level service and agent selection."""

    selected_services: list[SelectedService]
    route_group_selections: dict[str, list[JsonDict]]
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not self.selected_services:
            raise SchemaValidationError(
                "ServiceIdentificationAgent requires selected services"
            )
        codes = [item.code for item in self.selected_services]
        if len(codes) != len(set(codes)):
            raise SchemaValidationError(
                "ServiceIdentificationAgent returned duplicate service codes"
            )
        for service in self.selected_services:
            service.validate()

        route_ids = _dedupe(
            assignment.route_id
            for service in self.selected_services
            for assignment in service.route_assignments
        )
        recorded_group_routes = set(self.route_group_selections)
        expected_group_routes = set(route_ids)
        missing_group_routes = expected_group_routes - recorded_group_routes
        unknown_group_routes = recorded_group_routes - expected_group_routes
        if missing_group_routes or unknown_group_routes:
            details: list[str] = []
            if missing_group_routes:
                details.append(f"missing {sorted(missing_group_routes)}")
            if unknown_group_routes:
                details.append(f"unknown {sorted(unknown_group_routes)}")
            raise SchemaValidationError(
                "ServiceIdentificationAgent must record one group selection for every "
                f"selected route: {'; '.join(details)}"
            )
        for route_id, group_rows in self.route_group_selections.items():
            if not isinstance(group_rows, list) or not group_rows:
                raise SchemaValidationError(
                    f"Route {route_id} group selections must be a non-empty object array"
                )
            if any(not isinstance(row, dict) for row in group_rows):
                raise SchemaValidationError(
                    f"Route {route_id} group selections must contain JSON objects"
                )
            group_ids = [str(row.get("group_id") or "").strip() for row in group_rows]
            if any(not group_id for group_id in group_ids):
                raise SchemaValidationError(
                    f"Route {route_id} group selections require group_id"
                )
            if len(group_ids) != len(set(group_ids)):
                raise SchemaValidationError(
                    f"Route {route_id} contains duplicate selected groups"
                )
            if any(
                not str(row.get("selection_reason") or "").strip() for row in group_rows
            ):
                raise SchemaValidationError(
                    f"Route {route_id} group selections require selection_reason"
                )
        for route_id in route_ids:
            route_assignments = [
                assignment
                for service in self.selected_services
                for assignment in service.route_assignments
                if assignment.route_id == route_id
            ]
            selected_group_ids = {
                str(row["group_id"]) for row in self.route_group_selections[route_id]
            }
            service_group_ids = {
                service.group_id for service in self.services_for_route(route_id)
            }
            unselected_groups = service_group_ids - selected_group_ids
            if unselected_groups:
                raise SchemaValidationError(
                    f"Route {route_id} contains services from unselected groups: "
                    f"{sorted(unselected_groups)}"
                )
            lead_services = [
                assignment
                for assignment in route_assignments
                if assignment.team_role == "lead"
            ]
            lead_agents = [
                agent
                for assignment in route_assignments
                for agent in assignment.agent_assignments
                if agent.team_role == "lead"
            ]
            if len(lead_services) != 1 or len(lead_agents) != 1:
                raise SchemaValidationError(
                    f"Route {route_id} requires exactly one lead service and lead agent"
                )

    def services_for_route(self, route_id: str) -> list[SelectedService]:
        return [
            service
            for service in self.selected_services
            if any(item.route_id == route_id for item in service.route_assignments)
        ]

    def to_dict(self) -> JsonDict:
        self.validate()
        route_ids = _dedupe(
            assignment.route_id
            for service in self.selected_services
            for assignment in service.route_assignments
        )
        return {
            "route_selections": [
                {
                    "route_id": route_id,
                    "selected_groups": [
                        dict(item)
                        for item in self.route_group_selections.get(route_id, [])
                    ],
                    "selected_services": [
                        {
                            "code": service.code,
                            "title": service.title,
                            "group_id": service.group_id,
                            "paediatric": service.paediatric,
                            "agent_code": service.agent_code,
                            **next(
                                assignment.to_dict()
                                for assignment in service.route_assignments
                                if assignment.route_id == route_id
                            ),
                        }
                        for service in self.services_for_route(route_id)
                    ],
                }
                for route_id in route_ids
            ],
            "schema_version": self.schema_version,
        }


def _dedupe(values) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value).strip()))
