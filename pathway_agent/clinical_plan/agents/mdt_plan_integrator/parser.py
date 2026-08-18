"""Strict parser for one route-level MDT integration response."""

from __future__ import annotations

import copy
import re
from typing import Any

from pathway_agent.clinical_plan.domain.mdt_integration.activity_ordering import (
    order_route_activities,
)
from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
)
from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    ActivityFlowEdge,
    ActivityIntegrationChange,
    IntegratedActivityLineage,
    IntegratedRoutePlan,
    IntegrationFieldChange,
    ParallelActivityGroup,
    RouteActivityFlow,
    UnresolvedIntegrationIssue,
)
from pathway_agent.clinical_plan.domain.mdt_integration.validation import (
    validate_integrated_route_plan,
)
from pathway_agent.clinical_plan.domain.treatment.activity_builder import (
    ActivityBuildContext,
    activity_from_model_output,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityIntegrationStatus,
    ClinicalActivity,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError

_OUTPUT_FIELDS = {
    "route_plan_summary",
    "activity_decisions",
    "activity_flow",
    "unresolved_integration_issues",
}
_ACTIVITY_DECISION_FIELDS = {
    "retained": {"integration_action", "activity_id"},
    "select_canonical": {
        "integration_action",
        "activity_id",
        "source_activity_ids",
        "decision_reason",
    },
    "consolidate_duplicates": {
        "integration_action",
        "activity_id",
        "source_activity_ids",
        "decision_reason",
        "field_changes",
        "activity",
    },
}
_FIELD_CHANGE_FIELDS = {
    "field_path",
    "operation",
    "source_activity_ids",
    "reason",
}
_MODEL_CONTENT_FIELDS = (
    "pathway_mapping",
    "activity_name",
    "activity_type",
    "clinical_rationale",
    "responsibilities",
    "clinical_timing",
    "delivery_requirements",
    "completion_and_safety",
    "detail",
)


def parse_route_integration(
    data: JsonDict,
    *,
    integration_input: MDTRouteIntegrationInput,
    prompt_version: str,
) -> IntegratedRoutePlan:
    integration_input.validate()
    _require_exact_fields(data, _OUTPUT_FIELDS, "integration output")
    candidate_by_id = integration_input.candidate_by_id

    raw_final = _object_array(data["activity_decisions"], "activity_decisions")
    if not raw_final:
        raise LLMResponseError("Integrator must return final activities")
    final_activities: list[ClinicalActivity] = []
    lineage: list[IntegratedActivityLineage] = []
    changes: list[ActivityIntegrationChange] = []
    consumed_sources: list[str] = []
    seen_final_wrappers: dict[str, tuple[int, JsonDict]] = {}

    for raw_position, wrapper in enumerate(raw_final, start=1):
        location = f"activity_decisions[{raw_position}]"
        action = _required_text(wrapper, "integration_action")
        expected_fields = _ACTIVITY_DECISION_FIELDS.get(action)
        if expected_fields is None:
            raise LLMResponseError(
                f"Unknown final activity integration action: {action}"
            )
        _require_exact_fields(wrapper, expected_fields, location)
        final_id = _required_text(wrapper, "activity_id")
        if final_id not in candidate_by_id:
            raise LLMResponseError(
                f"Integrator introduced unknown final activity {final_id}"
            )
        previous = seen_final_wrappers.get(final_id)
        if previous is not None:
            first_position, _ = previous
            raise LLMResponseError(
                f"Integrator repeated final activity decision {final_id} at "
                f"positions {first_position} and {raw_position}"
            )
        seen_final_wrappers[final_id] = (raw_position, wrapper)
        position = len(final_activities) + 1
        source_ids = (
            [final_id]
            if action == "retained"
            else _required_strings(
                wrapper["source_activity_ids"],
                f"{location}.source_activity_ids",
            )
        )
        if action != "retained" and len(source_ids) < 2:
            raise LLMResponseError(
                f"Final activity {final_id} action {action} requires at least "
                "two source activities"
            )
        unknown_sources = set(source_ids) - set(candidate_by_id)
        if unknown_sources:
            raise LLMResponseError(
                f"Final activity {final_id} has unknown sources: "
                f"{sorted(unknown_sources)}"
            )
        if final_id not in source_ids:
            raise LLMResponseError(
                f"Final activity {final_id} must be its own canonical source"
            )
        if set(source_ids).intersection(consumed_sources):
            raise LLMResponseError(
                f"Final activity {final_id} reuses an already consumed source"
            )
        consumed_sources.extend(source_ids)

        canonical = candidate_by_id[final_id]
        source_activities = [candidate_by_id[item] for item in source_ids]
        _require_compatible_sources(canonical, source_activities)
        if action == "retained":
            final_activity = _copy_retained_activity(
                canonical,
                sequence=position,
            )
            changed_fields: list[str] = []
        else:
            if action == "select_canonical":
                final_activity = _copy_retained_activity(
                    canonical,
                    sequence=position,
                )
                changed_fields = []
            else:
                activity_payload = _object(wrapper["activity"], f"{location}.activity")
                final_activity = _build_final_activity(
                    activity_payload,
                    canonical=canonical,
                    integration_input=integration_input,
                    sequence=position,
                )
                changed_fields = _changed_fields(canonical, final_activity)
            change = _materialise_change(
                wrapper,
                route_id=integration_input.route_id,
                position=len(changes) + 1,
                decision=action,
                expected_final_id=final_id,
                expected_source_ids=source_ids,
                actual_changed_fields=changed_fields,
                canonical=canonical,
                sources=source_activities,
                final_activity=final_activity,
            )
            changes.append(change)

        lineage.append(
            IntegratedActivityLineage(
                final_activity_id=final_id,
                canonical_source_activity_id=final_id,
                source_activity_ids=tuple(source_ids),
                suppressed_activity_ids=tuple(
                    item for item in source_ids if item != final_id
                ),
                integration_action=action,
                source_versions=tuple(
                    (item, integration_input.source_version_by_id[item])
                    for item in source_ids
                ),
                changed_fields=tuple(changed_fields),
            )
        )
        final_activities.append(final_activity)

    candidate_ids = set(candidate_by_id)
    if set(consumed_sources) != candidate_ids or len(consumed_sources) != len(
        set(consumed_sources)
    ):
        missing = sorted(candidate_ids - set(consumed_sources))
        repeated = sorted(
            item for item in set(consumed_sources) if consumed_sources.count(item) > 1
        )
        raise LLMResponseError(
            f"Integrator source accounting failed: missing={missing}, "
            f"repeated={repeated}"
        )

    final_by_id = {item.activity_id: item for item in final_activities}
    flow, ordered_ids = _parse_activity_flow(
        data["activity_flow"], integration_input, final_by_id
    )
    flattened_ids = list(ordered_ids)
    for sequence, activity_id in enumerate(flattened_ids, start=1):
        final_by_id[activity_id].sequence = sequence
    final_activities = [final_by_id[item] for item in flattened_ids]
    lineage_by_id = {item.final_activity_id: item for item in lineage}
    lineage = [lineage_by_id[item] for item in flattened_ids]

    summary = _object(data["route_plan_summary"], "route_plan_summary")
    _require_exact_fields(summary, {"text"}, "route_plan_summary")

    issues = _parse_issues(
        data["unresolved_integration_issues"],
        integration_input=integration_input,
    )
    plan = IntegratedRoutePlan(
        route_id=integration_input.route_id,
        route_status=integration_input.route.route_status.value,
        activation_condition=integration_input.route.activation_condition,
        route_plan_summary=_required_text(summary, "text"),
        route_plan_summary_source_activity_ids=list(flattened_ids),
        final_activities=final_activities,
        activity_lineage=lineage,
        integration_changes=changes,
        activity_flow=flow,
        unresolved_integration_issues=issues,
        source_input_hash=integration_input.revised_route_content_hash,
        input_version=integration_input.input_version,
        prompt_version=prompt_version,
    )
    try:
        validate_integrated_route_plan(plan, integration_input)
    except SchemaValidationError as exc:
        raise LLMResponseError(
            f"Integrator returned an invalid route plan: {exc}"
        ) from exc
    return plan


def _build_final_activity(
    data: JsonDict,
    *,
    canonical: ClinicalActivity,
    integration_input: MDTRouteIntegrationInput,
    sequence: int,
) -> ClinicalActivity:
    agent_context = integration_input.agent_by_id[canonical.responsible_agent_id]
    allowed_types = frozenset(
        str(item) for item in agent_context["agent_profile"]["allowed_activity_types"]
    )
    context = ActivityBuildContext(
        agent_id=canonical.responsible_agent_id,
        service_code=canonical.responsible_service_code,
        service_title=canonical.responsible_service_name,
        route_id=integration_input.route_id,
        route_activation_condition="",
        step_need_ids={
            step.step_id: frozenset(need.need_id for need in step.care_needs)
            for step in integration_input.route.steps
        },
        priority=canonical.clinical_priority,
        service_involvement_status="required",
        service_activation_condition="",
        allowed_activity_types=allowed_types,
    )
    activity = activity_from_model_output(
        data,
        activity_id=canonical.activity_id,
        sequence=sequence,
        context=context,
    )
    activity.timing.duration = copy.deepcopy(canonical.timing.duration)
    activity.dependencies = copy.deepcopy(canonical.dependencies)
    activity.activation_status = canonical.activation_status
    activity.activation_condition = canonical.activation_condition
    activity.decision_status = canonical.decision_status
    activity.integration_status = ActivityIntegrationStatus.INCLUDED
    activity.validate()
    return activity


def _copy_retained_activity(
    canonical: ClinicalActivity,
    *,
    sequence: int,
) -> ClinicalActivity:
    """Copy canonical content for an action that does not consolidate fields."""

    activity = copy.deepcopy(canonical)
    activity.sequence = sequence
    activity.integration_status = ActivityIntegrationStatus.INCLUDED
    activity.validate()
    return activity


def _materialise_change(
    raw: JsonDict,
    *,
    route_id: str,
    position: int,
    decision: str,
    expected_final_id: str,
    expected_source_ids: list[str],
    actual_changed_fields: list[str],
    canonical: ClinicalActivity,
    sources: list[ClinicalActivity],
    final_activity: ClinicalActivity,
) -> ActivityIntegrationChange:
    canonical_id = _required_text(raw, "activity_id")
    source_ids = _required_strings(
        raw["source_activity_ids"], "activity_decisions.source_activity_ids"
    )
    suppressed = [item for item in source_ids if item != canonical_id]
    if canonical_id != expected_final_id or source_ids != expected_source_ids:
        raise LLMResponseError(
            f"Activity decision for {expected_final_id} differs from final lineage"
        )
    raw_field_changes = (
        _object_array(raw["field_changes"], "activity_decisions.field_changes")
        if decision == "consolidate_duplicates"
        else []
    )
    field_changes: list[IntegrationFieldChange] = []
    for item in raw_field_changes:
        _require_exact_fields(
            item, _FIELD_CHANGE_FIELDS, "activity_decisions.field_changes[]"
        )
        field_change = IntegrationFieldChange(
            field_path=_required_text(item, "field_path"),
            operation=_required_text(item, "operation"),
            source_activity_ids=tuple(
                _required_strings(
                    item["source_activity_ids"],
                    "activity_decisions.field_changes.source_activity_ids",
                )
            ),
            reason=_required_text(item, "reason"),
        )
        field_change.validate()
        if set(field_change.source_activity_ids) - set(source_ids):
            raise LLMResponseError(
                f"Field change {field_change.field_path} has unrelated sources"
            )
        field_changes.append(field_change)
    declared_paths = [item.field_path for item in field_changes]
    if len(declared_paths) != len(set(declared_paths)):
        raise LLMResponseError("Integration change declares one field more than once")
    if set(declared_paths) != set(actual_changed_fields):
        raise LLMResponseError(
            f"Integration change for {expected_final_id} does not match actual diff: "
            f"declared={sorted(declared_paths)}, actual={sorted(actual_changed_fields)}"
        )
    if decision == "select_canonical":
        if actual_changed_fields or field_changes:
            raise LLMResponseError("select_canonical cannot rewrite activity content")
    elif decision == "consolidate_duplicates":
        if not actual_changed_fields:
            raise LLMResponseError(
                "consolidate_duplicates must make a declared source-bounded change"
            )
        for item in field_changes:
            _validate_source_bounded_change(
                item,
                canonical=canonical,
                sources=sources,
                final_activity=final_activity,
            )
    else:
        raise LLMResponseError(f"Unknown integration decision: {decision}")

    change = ActivityIntegrationChange(
        change_id=f"{route_id}:integration:change:{position:03d}",
        decision=decision,
        canonical_activity_id=canonical_id,
        source_activity_ids=tuple(source_ids),
        suppressed_activity_ids=tuple(suppressed),
        change_summary=(
            f"Selected canonical source {canonical_id} without content changes."
            if decision == "select_canonical"
            else "Consolidated duplicate sources into the canonical activity."
        ),
        decision_reason=_required_text(raw, "decision_reason"),
        field_changes=tuple(field_changes),
    )
    change.validate()
    return change


def _validate_source_bounded_change(
    change: IntegrationFieldChange,
    *,
    canonical: ClinicalActivity,
    sources: list[ClinicalActivity],
    final_activity: ClinicalActivity,
) -> None:
    final_content = final_activity.to_dict()
    source_contents = [item.to_dict() for item in sources]
    path = change.field_path
    final_value = _field_value(final_content, path)
    source_values = [_field_value(item, path) for item in source_contents]
    if change.operation == "select_source_value":
        if final_value not in source_values:
            raise LLMResponseError(
                f"Field {path} does not select an exact source value"
            )
        return
    if change.operation == "source_bounded_rewrite":
        if path not in {"activity_name", "clinical_rationale"}:
            raise LLMResponseError(
                f"Source-bounded prose rewrite is not allowed for {path}"
            )
        source_numbers = {
            value
            for source in source_values
            for value in re.findall(r"\b\d+(?:\.\d+)?\b", str(source))
        }
        final_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", str(final_value)))
        if final_numbers - source_numbers:
            raise LLMResponseError(
                f"Source-bounded rewrite for {path} introduced a numeric claim"
            )
        return
    if change.operation != "union_and_deduplicate":
        raise LLMResponseError(f"Unknown field-change operation {change.operation}")
    if path in {"activity_name", "clinical_rationale", "clinical_timing"}:
        raise LLMResponseError(f"Field {path} cannot use a union operation")
    if not _is_source_bounded(final_value, source_values):
        raise LLMResponseError(f"Field {path} contains content absent from its sources")


def _is_source_bounded(final_value: Any, source_values: list[Any]) -> bool:
    if isinstance(final_value, list):
        available = [
            item
            for source in source_values
            if isinstance(source, list)
            for item in source
        ]
        return all(item in available for item in final_value)
    if isinstance(final_value, dict):
        for key, value in final_value.items():
            child_sources = [
                source[key]
                for source in source_values
                if isinstance(source, dict) and key in source
            ]
            if not child_sources or not _is_source_bounded(value, child_sources):
                return False
        return True
    return final_value in source_values


def _parse_activity_flow(
    value: Any,
    integration_input: MDTRouteIntegrationInput,
    final_by_id: dict[str, ClinicalActivity],
) -> tuple[RouteActivityFlow, tuple[str, ...]]:
    data = _object(value, "activity_flow")
    _require_exact_fields(
        data,
        {"edges", "parallel_groups"},
        "activity_flow",
    )
    known_ids = set(final_by_id)
    edges = tuple(
        _parse_activity_flow_edge(item, known_ids)
        for item in _object_array(data["edges"], "activity_flow.edges")
    )
    parallel_groups: list[ParallelActivityGroup] = []
    for position, raw in enumerate(
        _object_array(data["parallel_groups"], "activity_flow.parallel_groups"),
        start=1,
    ):
        _require_exact_fields(
            raw,
            {"activity_ids", "reason"},
            "activity_flow.parallel_groups[]",
        )
        ids = _required_strings(raw["activity_ids"], "parallel_groups.activity_ids")
        _require_ids(ids, known_ids, "activity_flow.parallel_groups")
        parallel_groups.append(
            ParallelActivityGroup(
                group_id=(
                    f"{integration_input.route_id}:activity-flow:parallel:{position:03d}"
                ),
                activity_ids=tuple(ids),
                reason=_required_text(raw, "reason"),
            )
        )
    activity_order = {
        activity.activity_id: position
        for position, activity in enumerate(integration_input.revised_activities)
        if activity.activity_id in final_by_id
    }
    flow = RouteActivityFlow(
        edges=edges,
        parallel_groups=tuple(parallel_groups),
        activity_ids=tuple(final_by_id),
        entry_activity_ids=tuple(final_by_id),
        terminal_activity_ids=tuple(final_by_id),
        ordering_layers=(tuple(final_by_id),),
    )
    try:
        flow, ordered_ids = order_route_activities(
            route_id=integration_input.route_id,
            activities=list(final_by_id.values()),
            activity_flow=flow,
            activity_order=activity_order,
            route_activation_condition=integration_input.route.activation_condition,
        )
    except SchemaValidationError as exc:
        raise LLMResponseError(f"Integrator activity flow is invalid: {exc}") from exc
    return flow, ordered_ids


def _parse_activity_flow_edge(
    raw: JsonDict,
    known_final_ids: set[str],
) -> ActivityFlowEdge:
    _require_exact_fields(
        raw,
        {
            "from_activity_id",
            "to_activity_id",
            "relation",
            "condition",
            "reason",
        },
        "activity_flow.edges[]",
    )
    predecessor = _required_text(raw, "from_activity_id")
    successor = _required_text(raw, "to_activity_id")
    _require_ids(
        [predecessor, successor],
        known_final_ids,
        "activity_flow.edges",
    )
    edge = ActivityFlowEdge(
        from_activity_id=predecessor,
        to_activity_id=successor,
        relation=_required_text(raw, "relation"),
        condition=_text(raw, "condition"),
        reason=_required_text(raw, "reason"),
    )
    try:
        edge.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(f"Invalid activity flow edge: {exc}") from exc
    return edge


def _parse_issues(
    value: Any,
    *,
    integration_input: MDTRouteIntegrationInput,
) -> list[UnresolvedIntegrationIssue]:
    known_activities = set(integration_input.candidate_by_id)
    known_needs = set(integration_input.route.care_need_ids)
    issues: list[UnresolvedIntegrationIssue] = []
    for position, raw in enumerate(
        _object_array(value, "unresolved_integration_issues"), start=1
    ):
        _require_exact_fields(
            raw,
            {
                "issue_type",
                "severity",
                "activity_ids",
                "care_need_ids",
                "description",
                "recommended_action",
            },
            "unresolved_integration_issues[]",
        )
        activity_ids = _strings(raw["activity_ids"], "issue.activity_ids")
        care_need_ids = _strings(raw["care_need_ids"], "issue.care_need_ids")
        _require_ids(activity_ids, known_activities, "issue.activity_ids")
        _require_ids(care_need_ids, known_needs, "issue.care_need_ids")
        issue = UnresolvedIntegrationIssue(
            issue_id=f"{integration_input.route_id}:integration:issue:{position:03d}",
            issue_type=_required_text(raw, "issue_type"),
            severity=_required_text(raw, "severity"),
            activity_ids=tuple(activity_ids),
            care_need_ids=tuple(care_need_ids),
            description=_required_text(raw, "description"),
            recommended_action=_required_text(raw, "recommended_action"),
        )
        issue.validate()
        issues.append(issue)
    return issues


def _require_compatible_sources(
    canonical: ClinicalActivity,
    sources: list[ClinicalActivity],
) -> None:
    for source in sources:
        if (
            source.pathway_mapping.route_id != canonical.pathway_mapping.route_id
            or source.pathway_mapping.step_id != canonical.pathway_mapping.step_id
            or source.activity_type != canonical.activity_type
            or source.activation_status != canonical.activation_status
            or source.activation_condition != canonical.activation_condition
        ):
            raise LLMResponseError(
                f"Activity {canonical.activity_id} consolidates incompatible source "
                f"{source.activity_id}"
            )


def _changed_fields(
    source: ClinicalActivity,
    final: ClinicalActivity,
) -> list[str]:
    source_data = source.to_dict()
    final_data = final.to_dict()
    result: list[str] = []
    if (
        source_data["pathway_mapping"]["care_need_ids"]
        != final_data["pathway_mapping"]["care_need_ids"]
    ):
        result.append("pathway_mapping.care_need_ids")
    for field in _MODEL_CONTENT_FIELDS[1:]:
        if source_data[field] != final_data[field]:
            result.append(field)
    return result


def _field_value(data: JsonDict, path: str) -> Any:
    value: Any = data
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise LLMResponseError(f"Unknown integration field path: {path}")
        value = value[part]
    return value


def _require_exact_fields(data: JsonDict, expected: set[str], location: str) -> None:
    if set(data) != expected:
        raise LLMResponseError(
            f"{location} fields differ: missing={sorted(expected - set(data))}, "
            f"unexpected={sorted(set(data) - expected)}"
        )


def _object(value: Any, field: str) -> JsonDict:
    if not isinstance(value, dict):
        raise LLMResponseError(f"Integrator {field} must be an object")
    return value


def _object_array(value: Any, field: str) -> list[JsonDict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(f"Integrator {field} must be an object array")
    return value


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(f"Integrator field {field} must not be empty")
    return value


def _text(data: JsonDict, field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str):
        raise LLMResponseError(f"Integrator field {field} must be a string")
    return value.strip()


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise LLMResponseError(f"Integrator {field} must be an array")
    result = [str(item).strip() for item in value if str(item).strip()]
    if len(result) != len(set(result)):
        raise LLMResponseError(f"Integrator {field} contains duplicate values")
    return result


def _required_strings(value: Any, field: str) -> list[str]:
    result = _strings(value, field)
    if not result:
        raise LLMResponseError(f"Integrator {field} must not be empty")
    return result


def _require_ids(values: list[str], known: set[str], field: str) -> None:
    unknown = set(values) - known
    if unknown:
        raise LLMResponseError(
            f"Integrator {field} references unknown IDs: {sorted(unknown)}"
        )


__all__ = ["parse_route_integration"]
