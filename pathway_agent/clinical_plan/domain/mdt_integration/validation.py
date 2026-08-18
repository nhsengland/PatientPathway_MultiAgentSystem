"""Deterministic route-integration semantic validation."""

from __future__ import annotations

from pathway_agent.clinical_plan.domain.mdt_integration.activity_ordering import (
    order_route_activities,
)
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
            or activity.responsible_service_code != canonical.responsible_service_code
            or activity.activity_type != canonical.activity_type
            or activity.activation_status != canonical.activation_status
            or activity.activation_condition != canonical.activation_condition
            or activity.pathway_mapping.route_id != canonical.pathway_mapping.route_id
            or activity.pathway_mapping.step_id != canonical.pathway_mapping.step_id
        ):
            raise SchemaValidationError(
                f"Integrated activity {activity.activity_id} changed immutable metadata"
            )
        source_activities = [
            candidate_by_id[item] for item in lineage.source_activity_ids
        ]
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
        repeated = sorted(item for item in set(consumed) if consumed.count(item) > 1)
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

    _validate_activity_flow(plan, integration_input)
    if reject_blocking_issues and plan.blocking_issues:
        raise SchemaValidationError(
            f"Integrated route {plan.route_id} has blocking issues: "
            + "; ".join(item.description for item in plan.blocking_issues)
        )


def _validate_activity_flow(
    plan: IntegratedRoutePlan,
    integration_input: MDTRouteIntegrationInput,
) -> None:
    known_ids = set(plan.activity_ids)
    activity_order = {
        activity.activity_id: position
        for position, activity in enumerate(integration_input.revised_activities)
        if activity.activity_id in known_ids
    }
    expected_flow, expected_order = order_route_activities(
        route_id=plan.route_id,
        activities=plan.final_activities,
        activity_flow=plan.activity_flow,
        activity_order=activity_order,
        route_activation_condition=integration_input.route.activation_condition,
    )
    if tuple(plan.activity_ids) != expected_order:
        raise SchemaValidationError(
            "Final activity order differs from the validated activity flow"
        )
    actual_metadata = (
        tuple(plan.activity_flow.activity_ids),
        tuple(plan.activity_flow.entry_activity_ids),
        tuple(plan.activity_flow.terminal_activity_ids),
        tuple(tuple(layer) for layer in plan.activity_flow.ordering_layers),
    )
    expected_metadata = (
        expected_flow.activity_ids,
        expected_flow.entry_activity_ids,
        expected_flow.terminal_activity_ids,
        expected_flow.ordering_layers,
    )
    if actual_metadata != expected_metadata:
        raise SchemaValidationError(
            "Activity flow derived ordering metadata is inconsistent"
        )


__all__ = ["validate_integrated_route_plan"]
