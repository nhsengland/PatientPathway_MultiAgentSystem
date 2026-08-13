"""Deterministic route-integration semantic validation."""

from __future__ import annotations

from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
)
from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    IntegratedRoutePlan,
)
from pathway_agent.shared.validation import SchemaValidationError


def validate_integrated_route_plan(
    plan: IntegratedRoutePlan,
    integration_input: MDTRouteIntegrationInput,
    *,
    reject_blocking_issues: bool = False,
) -> None:
    plan.validate()
    integration_input.validate()
    if plan.route_id != integration_input.route_id:
        raise SchemaValidationError("Integrated route result belongs to another route")
    if plan.source_input_hash != integration_input.revised_route_content_hash:
        raise SchemaValidationError("Integrated route result has a stale input hash")
    if plan.input_version != integration_input.input_version:
        raise SchemaValidationError("Integrated route result has a stale input version")

    candidate_by_id = integration_input.candidate_by_id
    candidate_ids = set(candidate_by_id)
    consumed: list[str] = []
    lineage_by_final_id = {
        item.final_activity_id: item for item in plan.activity_lineage
    }
    for activity in plan.final_activities:
        lineage = lineage_by_final_id[activity.activity_id]
        consumed.extend(lineage.source_activity_ids)
        canonical = candidate_by_id.get(lineage.canonical_source_activity_id)
        if canonical is None:
            raise SchemaValidationError(
                f"Integrated activity {activity.activity_id} has unknown canonical source"
            )
        if (
            activity.responsible_agent_id != canonical.responsible_agent_id
            or activity.responsible_service_code
            != canonical.responsible_service_code
            or activity.activity_type != canonical.activity_type
            or activity.activation_status != canonical.activation_status
            or activity.activation_condition != canonical.activation_condition
            or activity.pathway_mapping.route_id
            != canonical.pathway_mapping.route_id
            or activity.pathway_mapping.step_id != canonical.pathway_mapping.step_id
        ):
            raise SchemaValidationError(
                f"Integrated activity {activity.activity_id} changed immutable metadata"
            )
        source_activities = [candidate_by_id[item] for item in lineage.source_activity_ids]
        if any(
            item.pathway_mapping.step_id != canonical.pathway_mapping.step_id
            or item.activity_type != canonical.activity_type
            or item.activation_status != canonical.activation_status
            or item.activation_condition != canonical.activation_condition
            for item in source_activities
        ):
            raise SchemaValidationError(
                f"Integrated activity {activity.activity_id} consolidates incompatible sources"
            )

        profile = integration_input.agent_by_id[activity.responsible_agent_id][
            "agent_profile"
        ]
        allowed_types = set(profile.get("allowed_activity_types", []))
        if activity.activity_type.value not in allowed_types:
            raise SchemaValidationError(
                f"Integrated activity {activity.activity_id} is outside owner profile"
            )

    if set(consumed) != candidate_ids or len(consumed) != len(set(consumed)):
        missing = sorted(candidate_ids - set(consumed))
        repeated = sorted(
            item for item in set(consumed) if consumed.count(item) > 1
        )
        raise SchemaValidationError(
            f"Integrated route source accounting failed: missing={missing}, "
            f"repeated={repeated}"
        )

    input_need_ids = {
        need_id
        for item in integration_input.revised_activities
        for need_id in item.pathway_mapping.care_need_ids
    }
    output_need_ids = {
        need_id
        for item in plan.final_activities
        for need_id in item.pathway_mapping.care_need_ids
    }
    if input_need_ids != output_need_ids:
        raise SchemaValidationError(
            "Integration changed the set of revised activity care-need mappings"
        )

    known_need_ids = set(integration_input.route.care_need_ids)
    for issue in plan.unresolved_integration_issues:
        if set(issue.activity_ids) - candidate_ids:
            raise SchemaValidationError(
                f"Integration issue {issue.issue_id} references unknown activities"
            )
        if set(issue.care_need_ids) - known_need_ids:
            raise SchemaValidationError(
                f"Integration issue {issue.issue_id} references unknown care needs"
            )

    _validate_flow_against_route(plan, integration_input)
    if reject_blocking_issues and plan.blocking_issues:
        raise SchemaValidationError(
            f"Integrated route {plan.route_id} has blocking issues: "
            + "; ".join(item.description for item in plan.blocking_issues)
        )


def _validate_flow_against_route(
    plan: IntegratedRoutePlan,
    integration_input: MDTRouteIntegrationInput,
) -> None:
    step_order = {
        step.step_id: position
        for position, step in enumerate(integration_input.route.steps, start=1)
    }
    observed_route_step_orders: list[int] = []
    flow_step_by_activity: dict[str, int] = {}
    for flow_step in plan.clinical_flow.flow_steps:
        if flow_step.route_step_id not in step_order:
            raise SchemaValidationError(
                f"Flow step {flow_step.flow_step_id} references unknown route step"
            )
        observed_route_step_orders.append(step_order[flow_step.route_step_id])
        for activity_id in flow_step.activity_ids:
            flow_step_by_activity[activity_id] = flow_step.step_number
            activity = next(
                item for item in plan.final_activities if item.activity_id == activity_id
            )
            if activity.pathway_mapping.step_id != flow_step.route_step_id:
                raise SchemaValidationError(
                    f"Flow activity {activity_id} is assigned to the wrong route step"
                )
    if observed_route_step_orders != sorted(observed_route_step_orders):
        raise SchemaValidationError("Clinical flow reverses Architect route-step order")

    edges: list[tuple[str, str]] = []
    for flow_step in plan.clinical_flow.flow_steps:
        current_ids = set(flow_step.activity_ids)
        entry_successor_ids: set[str] = set()
        for relation in flow_step.entry_relations:
            predecessor_step = flow_step_by_activity.get(
                relation.predecessor_activity_id
            )
            if predecessor_step is None:
                raise SchemaValidationError(
                    "Clinical flow relation has an unknown predecessor"
                )
            if set(relation.successor_activity_ids) - current_ids:
                raise SchemaValidationError(
                    f"Flow entry relation for step {flow_step.flow_step_id} has "
                    "a successor outside the step"
                )
            entry_successor_ids.update(relation.successor_activity_ids)
            if relation.relation == "finish_to_start" and (
                predecessor_step >= flow_step.step_number
            ):
                raise SchemaValidationError(
                    "finish_to_start predecessor must be in an earlier flow step"
                )
            if relation.relation == "start_to_start" and (
                predecessor_step > flow_step.step_number
            ):
                raise SchemaValidationError(
                    "start_to_start predecessor cannot be in a later flow step"
                )
            edges.extend(
                (relation.predecessor_activity_id, successor)
                for successor in relation.successor_activity_ids
            )
        if flow_step.step_number > 1 and entry_successor_ids != current_ids:
            raise SchemaValidationError(
                f"Flow step {flow_step.flow_step_id} does not explicitly order "
                "every activity entering the step"
            )
    _require_acyclic(set(plan.activity_ids), edges)

    for group in plan.clinical_flow.cross_step_parallel_groups:
        if len({flow_step_by_activity[item] for item in group.activity_ids}) < 2:
            raise SchemaValidationError(
                f"Cross-step group {group.group_id} does not span flow steps"
            )


def _require_acyclic(nodes: set[str], edges: list[tuple[str, str]]) -> None:
    successors = {node: set() for node in nodes}
    indegree = dict.fromkeys(nodes, 0)
    for predecessor, successor in edges:
        if predecessor not in nodes or successor not in nodes:
            raise SchemaValidationError("Clinical flow edge references unknown activity")
        if successor not in successors[predecessor]:
            successors[predecessor].add(successor)
            indegree[successor] += 1
    ready = [node for node, value in indegree.items() if value == 0]
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        for successor in successors[node]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    if visited != len(nodes):
        raise SchemaValidationError("Clinical flow contains a temporal cycle")


__all__ = ["validate_integrated_route_plan"]
