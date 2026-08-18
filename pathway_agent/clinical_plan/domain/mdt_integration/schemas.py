"""Final route-level integration, lineage and clinical-flow schemas."""

from __future__ import annotations

from dataclasses import dataclass

from pathway_agent.clinical_plan.domain.treatment.schemas import ClinicalActivity
from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError

INTEGRATION_ACTIONS = ("retained", "select_canonical", "consolidate_duplicates")
ACTIVITY_FLOW_RELATIONS = ("required_before", "conditional_before")
FIELD_CHANGE_OPERATIONS = (
    "select_source_value",
    "union_and_deduplicate",
    "source_bounded_rewrite",
)
INTEGRATION_ISSUE_TYPES = (
    "duplicate_ambiguity",
    "temporal_conflict",
    "missing_prerequisite",
    "ownership_ambiguity",
    "activity_content_conflict",
)
INTEGRATION_ISSUE_SEVERITIES = ("clinician_review", "blocking")


@dataclass(frozen=True, slots=True)
class IntegrationFieldChange:
    field_path: str
    operation: str
    source_activity_ids: tuple[str, ...]
    reason: str

    def validate(self) -> None:
        if (
            not self.field_path
            or self.operation not in FIELD_CHANGE_OPERATIONS
            or not self.source_activity_ids
            or not self.reason.strip()
        ):
            raise SchemaValidationError("IntegrationFieldChange is incomplete")
        if len(self.source_activity_ids) != len(set(self.source_activity_ids)):
            raise SchemaValidationError(
                f"Integration field {self.field_path} has duplicate source IDs"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class ActivityIntegrationChange:
    change_id: str
    decision: str
    canonical_activity_id: str
    source_activity_ids: tuple[str, ...]
    suppressed_activity_ids: tuple[str, ...]
    change_summary: str
    decision_reason: str
    field_changes: tuple[IntegrationFieldChange, ...]

    def validate(self) -> None:
        if (
            not self.change_id
            or self.decision not in INTEGRATION_ACTIONS[1:]
            or not self.canonical_activity_id
            or len(self.source_activity_ids) < 2
            or not self.change_summary.strip()
            or not self.decision_reason.strip()
        ):
            raise SchemaValidationError("ActivityIntegrationChange is incomplete")
        if self.canonical_activity_id not in self.source_activity_ids:
            raise SchemaValidationError(
                "Integration canonical activity must be one of its sources"
            )
        if set(self.suppressed_activity_ids) != (
            set(self.source_activity_ids) - {self.canonical_activity_id}
        ):
            raise SchemaValidationError(
                "Integration suppressed activities must be all non-canonical sources"
            )
        if self.decision == "select_canonical" and self.field_changes:
            raise SchemaValidationError("select_canonical cannot contain field changes")
        if self.decision == "consolidate_duplicates" and not self.field_changes:
            raise SchemaValidationError("consolidate_duplicates requires field changes")
        for item in self.field_changes:
            item.validate()

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class IntegratedActivityLineage:
    final_activity_id: str
    canonical_source_activity_id: str
    source_activity_ids: tuple[str, ...]
    suppressed_activity_ids: tuple[str, ...]
    integration_action: str
    source_versions: tuple[tuple[str, int], ...]
    changed_fields: tuple[str, ...]

    def validate(self) -> None:
        if (
            not self.final_activity_id
            or self.final_activity_id != self.canonical_source_activity_id
            or self.integration_action not in INTEGRATION_ACTIONS
            or not self.source_activity_ids
        ):
            raise SchemaValidationError("IntegratedActivityLineage is incomplete")
        if self.canonical_source_activity_id not in self.source_activity_ids:
            raise SchemaValidationError("Lineage canonical source is absent")
        if len(self.source_activity_ids) != len(set(self.source_activity_ids)):
            raise SchemaValidationError("Lineage contains duplicate source IDs")
        if set(self.suppressed_activity_ids) != (
            set(self.source_activity_ids) - {self.canonical_source_activity_id}
        ):
            raise SchemaValidationError("Lineage suppressed source set is invalid")
        if set(dict(self.source_versions)) != set(self.source_activity_ids):
            raise SchemaValidationError("Lineage source versions are incomplete")
        if self.integration_action == "retained" and (
            len(self.source_activity_ids) != 1
            or self.suppressed_activity_ids
            or self.changed_fields
        ):
            raise SchemaValidationError("Retained lineage contains integration changes")
        if self.integration_action == "select_canonical" and (
            len(self.source_activity_ids) < 2 or self.changed_fields
        ):
            raise SchemaValidationError("Canonical selection lineage is inconsistent")
        if self.integration_action == "consolidate_duplicates" and (
            len(self.source_activity_ids) < 2 or not self.changed_fields
        ):
            raise SchemaValidationError("Consolidation lineage is inconsistent")

    def to_dict(self) -> JsonDict:
        self.validate()
        result = to_jsonable(self)
        result["source_versions"] = dict(self.source_versions)
        return result


@dataclass(frozen=True, slots=True)
class ActivityFlowEdge:
    from_activity_id: str
    to_activity_id: str
    relation: str
    condition: str
    reason: str

    def validate(self) -> None:
        if (
            not self.from_activity_id
            or not self.to_activity_id
            or self.relation not in ACTIVITY_FLOW_RELATIONS
            or not self.reason.strip()
        ):
            raise SchemaValidationError("ActivityFlowEdge is incomplete")
        if self.from_activity_id == self.to_activity_id:
            raise SchemaValidationError("Activity flow edge cannot be a self-edge")
        if self.relation == "required_before" and self.condition:
            raise SchemaValidationError(
                "required_before activity flow edge cannot carry a condition"
            )
        if self.relation == "conditional_before" and not self.condition.strip():
            raise SchemaValidationError(
                "conditional_before activity flow edge requires a condition"
            )

    @property
    def predecessor_activity_id(self) -> str:
        """Compatibility projection for hard temporal dependencies."""

        return self.from_activity_id

    @property
    def successor_activity_id(self) -> str:
        """Compatibility projection for hard temporal dependencies."""

        return self.to_activity_id

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class ParallelActivityGroup:
    group_id: str
    activity_ids: tuple[str, ...]
    reason: str

    def validate(self) -> None:
        if not self.group_id or len(self.activity_ids) < 2 or not self.reason.strip():
            raise SchemaValidationError("ParallelActivityGroup is incomplete")
        if len(self.activity_ids) != len(set(self.activity_ids)):
            raise SchemaValidationError("Parallel group has duplicate activities")

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(frozen=True, slots=True)
class RouteActivityFlow:
    edges: tuple[ActivityFlowEdge, ...]
    parallel_groups: tuple[ParallelActivityGroup, ...]
    activity_ids: tuple[str, ...]
    entry_activity_ids: tuple[str, ...]
    terminal_activity_ids: tuple[str, ...]
    ordering_layers: tuple[tuple[str, ...], ...]

    @property
    def linear_order(self) -> tuple[str, ...]:
        """Stable topological display order derived by Python."""

        return tuple(
            activity_id for layer in self.ordering_layers for activity_id in layer
        )

    @property
    def dependencies(self) -> tuple[ActivityFlowEdge, ...]:
        """Hard temporal dependencies safe for the resource handoff."""

        return tuple(edge for edge in self.edges if edge.relation == "required_before")

    def validate(self, *, expected_activity_ids: set[str]) -> None:
        if (
            not self.activity_ids
            or not self.entry_activity_ids
            or not self.terminal_activity_ids
            or not self.ordering_layers
        ):
            raise SchemaValidationError(
                "RouteActivityFlow requires derived graph ordering metadata"
            )
        if set(self.activity_ids) != expected_activity_ids:
            raise SchemaValidationError(
                "Activity flow node set differs from activities"
            )
        if len(self.activity_ids) != len(set(self.activity_ids)):
            raise SchemaValidationError("Activity flow repeats a graph node")
        if len(self.entry_activity_ids) != len(set(self.entry_activity_ids)):
            raise SchemaValidationError("Activity flow repeats an entry activity")
        if len(self.terminal_activity_ids) != len(set(self.terminal_activity_ids)):
            raise SchemaValidationError("Activity flow repeats a terminal activity")
        if set(self.entry_activity_ids) - expected_activity_ids:
            raise SchemaValidationError(
                "Activity flow entry references unknown activities"
            )
        if set(self.terminal_activity_ids) - expected_activity_ids:
            raise SchemaValidationError(
                "Activity flow terminal references unknown activities"
            )
        edge_pairs: list[tuple[str, str]] = []
        for edge in self.edges:
            edge.validate()
            edge_pairs.append((edge.from_activity_id, edge.to_activity_id))
            if {edge.from_activity_id, edge.to_activity_id} - expected_activity_ids:
                raise SchemaValidationError(
                    "Activity flow edge references unknown activities"
                )
        if len(edge_pairs) != len(set(edge_pairs)):
            raise SchemaValidationError("Activity flow repeats a directed edge")
        parallel_group_ids = [item.group_id for item in self.parallel_groups]
        if len(parallel_group_ids) != len(set(parallel_group_ids)):
            raise SchemaValidationError(
                "Clinical flow contains duplicate parallel group IDs"
            )
        for item in self.parallel_groups:
            item.validate()
            if set(item.activity_ids) - expected_activity_ids:
                raise SchemaValidationError(
                    f"Parallel group {item.group_id} references unknown activities"
                )
        flattened_layers = tuple(
            activity_id for layer in self.ordering_layers for activity_id in layer
        )
        if flattened_layers != tuple(self.activity_ids):
            raise SchemaValidationError(
                "Activity flow ordering layers differ from its stable activity order"
            )

    def to_dict(self) -> JsonDict:
        return {
            "edges": [item.to_dict() for item in self.edges],
            "parallel_groups": [item.to_dict() for item in self.parallel_groups],
        }


# Compatibility aliases for code that imports the v2 type names.
FlowDependencyEdge = ActivityFlowEdge
RequiredActivityTransition = ActivityFlowEdge
RouteClinicalFlow = RouteActivityFlow


@dataclass(frozen=True, slots=True)
class UnresolvedIntegrationIssue:
    issue_id: str
    issue_type: str
    severity: str
    activity_ids: tuple[str, ...]
    care_need_ids: tuple[str, ...]
    description: str
    recommended_action: str

    def validate(self) -> None:
        if (
            not self.issue_id
            or self.issue_type not in INTEGRATION_ISSUE_TYPES
            or self.severity not in INTEGRATION_ISSUE_SEVERITIES
            or not self.description.strip()
            or not self.recommended_action.strip()
        ):
            raise SchemaValidationError("UnresolvedIntegrationIssue is incomplete")

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)


@dataclass(slots=True)
class IntegratedRoutePlan:
    route_id: str
    route_status: str
    activation_condition: str
    route_plan_summary: str
    route_plan_summary_source_activity_ids: list[str]
    final_activities: list[ClinicalActivity]
    activity_lineage: list[IntegratedActivityLineage]
    integration_changes: list[ActivityIntegrationChange]
    activity_flow: RouteActivityFlow
    unresolved_integration_issues: list[UnresolvedIntegrationIssue]
    source_input_hash: str
    input_version: str
    prompt_version: str
    requires_clinician_validation: bool = True
    schema_version: str = SCHEMA_VERSION

    @property
    def activity_ids(self) -> list[str]:
        return [item.activity_id for item in self.final_activities]

    @property
    def blocking_issues(self) -> list[UnresolvedIntegrationIssue]:
        return [
            item
            for item in self.unresolved_integration_issues
            if item.severity == "blocking"
        ]

    @property
    def clinical_flow(self) -> RouteActivityFlow:
        """Compatibility alias while downstream handoffs migrate to activity_flow."""

        return self.activity_flow

    def validate(self) -> None:
        if (
            not self.route_id
            or self.route_status not in {"active", "conditional"}
            or not self.route_plan_summary.strip()
            or len(self.source_input_hash) != 64
            or not self.input_version
            or not self.prompt_version
            or not self.requires_clinician_validation
            or self.schema_version != SCHEMA_VERSION
        ):
            raise SchemaValidationError("IntegratedRoutePlan is incomplete")
        if self.route_status == "conditional" and not self.activation_condition:
            raise SchemaValidationError(
                f"Conditional integrated route {self.route_id} requires activation"
            )
        if self.route_status == "active" and self.activation_condition:
            raise SchemaValidationError(
                f"Active integrated route {self.route_id} cannot have activation"
            )
        if not self.final_activities:
            raise SchemaValidationError(
                f"Integrated route {self.route_id} requires final activities"
            )
        if len(self.activity_ids) != len(set(self.activity_ids)):
            raise SchemaValidationError(
                f"Integrated route {self.route_id} has duplicate activity IDs"
            )
        for activity in self.final_activities:
            activity.validate()
            if activity.pathway_mapping.route_id != self.route_id:
                raise SchemaValidationError(
                    f"Integrated activity {activity.activity_id} is outside route"
                )
        lineage_ids = [item.final_activity_id for item in self.activity_lineage]
        if lineage_ids != self.activity_ids:
            raise SchemaValidationError(
                f"Integrated route {self.route_id} lineage order differs from activities"
            )
        for item in self.activity_lineage:
            item.validate()
        for item in self.integration_changes:
            item.validate()
        change_ids = [item.change_id for item in self.integration_changes]
        if len(change_ids) != len(set(change_ids)):
            raise SchemaValidationError(
                f"Integrated route {self.route_id} has duplicate change IDs"
            )
        changes_by_activity = {
            item.canonical_activity_id: item for item in self.integration_changes
        }
        if len(changes_by_activity) != len(self.integration_changes):
            raise SchemaValidationError(
                f"Integrated route {self.route_id} repeats a canonical change"
            )
        for lineage_item in self.activity_lineage:
            change = changes_by_activity.pop(lineage_item.final_activity_id, None)
            if lineage_item.integration_action == "retained":
                if change is not None:
                    raise SchemaValidationError(
                        "Retained integration lineage cannot have a change record"
                    )
                continue
            if (
                change is None
                or change.decision != lineage_item.integration_action
                or change.source_activity_ids != lineage_item.source_activity_ids
                or change.suppressed_activity_ids
                != lineage_item.suppressed_activity_ids
                or {item.field_path for item in change.field_changes}
                != set(lineage_item.changed_fields)
            ):
                raise SchemaValidationError(
                    "Integration change record differs from activity lineage"
                )
        if changes_by_activity:
            raise SchemaValidationError(
                f"Integrated route {self.route_id} has changes without lineage"
            )
        for item in self.unresolved_integration_issues:
            item.validate()
        issue_ids = [item.issue_id for item in self.unresolved_integration_issues]
        if len(issue_ids) != len(set(issue_ids)):
            raise SchemaValidationError(
                f"Integrated route {self.route_id} has duplicate issue IDs"
            )
        known_ids = set(self.activity_ids)
        summary_sources = set(self.route_plan_summary_source_activity_ids)
        if not summary_sources or summary_sources - known_ids:
            raise SchemaValidationError("Route summary has invalid activity sources")
        self.activity_flow.validate(expected_activity_ids=known_ids)

    def to_dict(self) -> JsonDict:
        self.validate()
        return {
            "route_id": self.route_id,
            "route_status": self.route_status,
            "activation_condition": self.activation_condition,
            "route_plan_summary": {
                "text": self.route_plan_summary,
                "source_activity_ids": list(
                    self.route_plan_summary_source_activity_ids
                ),
            },
            "final_activities": [
                item.to_runtime_dict() for item in self.final_activities
            ],
            "activity_lineage": [item.to_dict() for item in self.activity_lineage],
            "integration_changes": [
                item.to_dict() for item in self.integration_changes
            ],
            "activity_flow": self.activity_flow.to_dict(),
            "unresolved_integration_issues": [
                item.to_dict() for item in self.unresolved_integration_issues
            ],
            "source_input_hash": self.source_input_hash,
            "input_version": self.input_version,
            "prompt_version": self.prompt_version,
            "requires_clinician_validation": self.requires_clinician_validation,
            "schema_version": self.schema_version,
        }


__all__ = [
    "ACTIVITY_FLOW_RELATIONS",
    "FIELD_CHANGE_OPERATIONS",
    "INTEGRATION_ACTIONS",
    "INTEGRATION_ISSUE_SEVERITIES",
    "INTEGRATION_ISSUE_TYPES",
    "ActivityFlowEdge",
    "ActivityIntegrationChange",
    "FlowDependencyEdge",
    "IntegratedActivityLineage",
    "IntegratedRoutePlan",
    "IntegrationFieldChange",
    "ParallelActivityGroup",
    "RequiredActivityTransition",
    "RouteActivityFlow",
    "RouteClinicalFlow",
    "UnresolvedIntegrationIssue",
]
