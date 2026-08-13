"""Strict parser for one route-level MDT integration response."""

from __future__ import annotations

import copy
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from typing import Any

from pathway_agent.clinical_plan.domain.mdt_integration.input_schemas import (
    MDTRouteIntegrationInput,
)
from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    ActivityIntegrationChange,
    ClinicalFlowStep,
    CrossStepParallelGroup,
    FlowActivityGroup,
    FlowEntryRelation,
    IntegratedActivityLineage,
    IntegratedRoutePlan,
    IntegrationFieldChange,
    RouteClinicalFlow,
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
    "final_activities",
    "integration_changes",
    "clinical_flow",
    "unresolved_integration_issues",
}
_ACTIVITY_WRAPPER_FIELDS = {"activity_id", "source_activity_ids", "activity"}
_CHANGE_FIELDS = {
    "decision",
    "canonical_activity_id",
    "source_activity_ids",
    "suppressed_activity_ids",
    "change_summary",
    "decision_reason",
    "field_changes",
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
_SINGLE_SOURCE_STRICT_TEXT_PATHS = frozenset(
    {
        "pathway_mapping.route_id",
        "pathway_mapping.step_id",
        "activity_name",
        "activity_type",
        "clinical_timing.urgency",
        "delivery_requirements.clinical_setting",
    }
)
_SINGLE_SOURCE_EXACT_ARRAY_PATHS = frozenset(
    {
        "pathway_mapping.care_need_ids",
        "delivery_requirements.required_capabilities",
    }
)
_NEGATION_TOKENS = frozenset(
    {
        "avoid",
        "avoided",
        "contraindicated",
        "exclude",
        "excluded",
        "never",
        "no",
        "not",
        "omit",
        "omitted",
        "without",
    }
)
_LATERALITY_TOKENS = frozenset({"bilateral", "left", "right", "unilateral"})
_FREQUENCY_AND_URGENCY_TOKENS = frozenset(
    {
        "continuous",
        "critical",
        "daily",
        "flexible",
        "fortnightly",
        "hourly",
        "immediate",
        "immediately",
        "monthly",
        "prn",
        "routine",
        "stat",
        "time-critical",
        "twice",
        "urgent",
        "weekly",
    }
)
_DIRECTIONAL_ACTION_TOKENS = frozenset(
    {
        "administer",
        "administered",
        "continue",
        "continued",
        "decrease",
        "decreased",
        "discontinue",
        "discontinued",
        "escalate",
        "escalated",
        "hold",
        "increase",
        "increased",
        "start",
        "started",
        "stop",
        "stopped",
        "withhold",
        "withheld",
    }
)
_ADMINISTRATION_ROUTE_TOKENS = frozenset(
    {
        "inhaled",
        "intramuscular",
        "intravenous",
        "oral",
        "subcutaneous",
        "sublingual",
        "topical",
    }
)
_CONDITIONAL_TOKENS = frozenset({"except", "if", "only", "unless", "when"})
_MEASUREMENT_UNIT_TOKENS = frozenset(
    {
        "cm",
        "day",
        "days",
        "g",
        "hour",
        "hours",
        "kg",
        "l",
        "mcg",
        "mg",
        "min",
        "mins",
        "minute",
        "minutes",
        "ml",
        "mm",
        "mmol",
        "month",
        "months",
        "week",
        "weeks",
    }
)
_TEMPORAL_STAGE_TOKENS = frozenset(
    {
        "intraoperative",
        "postoperative",
        "postprocedural",
        "preoperative",
        "preprocedural",
    }
)
_PROTECTED_TOKEN_GROUPS = (
    _NEGATION_TOKENS,
    _LATERALITY_TOKENS,
    _FREQUENCY_AND_URGENCY_TOKENS,
    _DIRECTIONAL_ACTION_TOKENS,
    _ADMINISTRATION_ROUTE_TOKENS,
    _CONDITIONAL_TOKENS,
    _MEASUREMENT_UNIT_TOKENS,
)
_TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)?|[a-z]+(?:-[a-z]+)*|%")
_NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")


def parse_route_integration(
    data: JsonDict,
    *,
    integration_input: MDTRouteIntegrationInput,
    prompt_version: str,
) -> IntegratedRoutePlan:
    integration_input.validate()
    _require_exact_fields(data, _OUTPUT_FIELDS, "integration output")
    candidate_by_id = integration_input.candidate_by_id

    raw_changes = _parse_raw_changes(data["integration_changes"], candidate_by_id)
    change_by_canonical = {
        _required_text(item, "canonical_activity_id"): item
        for item in raw_changes
    }
    if len(change_by_canonical) != len(raw_changes):
        raise LLMResponseError("Integrator returned duplicate canonical change records")

    raw_final = _object_array(data["final_activities"], "final_activities")
    if not raw_final:
        raise LLMResponseError("Integrator must return final activities")
    final_activities: list[ClinicalActivity] = []
    lineage: list[IntegratedActivityLineage] = []
    changes: list[ActivityIntegrationChange] = []
    consumed_sources: list[str] = []
    seen_final_wrappers: dict[str, tuple[int, JsonDict]] = {}

    for raw_position, wrapper in enumerate(raw_final, start=1):
        location = f"final_activities[{raw_position}]"
        _require_exact_fields(wrapper, _ACTIVITY_WRAPPER_FIELDS, location)
        final_id = _required_text(wrapper, "activity_id")
        if final_id not in candidate_by_id:
            raise LLMResponseError(
                f"Integrator introduced unknown final activity {final_id}"
            )
        previous = seen_final_wrappers.get(final_id)
        if previous is not None:
            first_position, first_wrapper = previous
            if wrapper == first_wrapper:
                continue
            differing_fields = sorted(
                field
                for field in _ACTIVITY_WRAPPER_FIELDS
                if wrapper[field] != first_wrapper[field]
            )
            raise LLMResponseError(
                f"Integrator returned conflicting final activity {final_id} at "
                f"positions {first_position} and {raw_position}; differing fields="
                f"{differing_fields}"
            )
        seen_final_wrappers[final_id] = (raw_position, wrapper)
        position = len(final_activities) + 1
        source_ids = _required_strings(
            wrapper["source_activity_ids"],
            f"{location}.source_activity_ids",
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
        activity_payload = _object(
            wrapper["activity"], f"{location}.activity"
        )
        final_activity = _build_final_activity(
            activity_payload,
            canonical=canonical,
            integration_input=integration_input,
            sequence=position,
        )
        changed_fields = _changed_fields(canonical, final_activity)
        raw_change = change_by_canonical.pop(final_id, None)

        if len(source_ids) == 1:
            if raw_change is not None:
                raise LLMResponseError(
                    f"Retained activity {final_id} cannot have a change record"
                )
            protected_changed_paths = _protected_single_source_change_paths(
                canonical,
                final_activity,
            )
            if protected_changed_paths:
                raise LLMResponseError(
                    f"Single-source activity {final_id} changed protected or structural "
                    f"content: {protected_changed_paths}; exact top-level fields="
                    f"{sorted(changed_fields)}"
                )
            if changed_fields:
                final_activity = _copy_retained_activity(
                    canonical,
                    sequence=position,
                )
                changed_fields = []
            action = "retained"
        else:
            if raw_change is None:
                raise LLMResponseError(
                    f"Multi-source activity {final_id} requires a change record"
                )
            change = _materialise_change(
                raw_change,
                route_id=integration_input.route_id,
                position=len(changes) + 1,
                expected_final_id=final_id,
                expected_source_ids=source_ids,
                actual_changed_fields=changed_fields,
                canonical=canonical,
                sources=source_activities,
                final_activity=final_activity,
            )
            changes.append(change)
            action = change.decision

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

    if change_by_canonical:
        raise LLMResponseError(
            "Integration changes are not represented by final activities: "
            f"{sorted(change_by_canonical)}"
        )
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
    flow = _parse_flow(data["clinical_flow"], integration_input, final_by_id)
    flattened_ids = list(flow.activity_ids)
    for sequence, activity_id in enumerate(flattened_ids, start=1):
        final_by_id[activity_id].sequence = sequence
    final_activities = [final_by_id[item] for item in flattened_ids]
    lineage_by_id = {item.final_activity_id: item for item in lineage}
    lineage = [lineage_by_id[item] for item in flattened_ids]

    summary = _object(data["route_plan_summary"], "route_plan_summary")
    _require_exact_fields(
        summary, {"text", "source_activity_ids"}, "route_plan_summary"
    )
    summary_sources = _required_strings(
        summary["source_activity_ids"], "route_plan_summary.source_activity_ids"
    )
    _require_ids(summary_sources, set(final_by_id), "route_plan_summary")

    issues = _parse_issues(
        data["unresolved_integration_issues"],
        integration_input=integration_input,
    )
    plan = IntegratedRoutePlan(
        route_id=integration_input.route_id,
        route_status=integration_input.route.route_status.value,
        activation_condition=integration_input.route.activation_condition,
        route_plan_summary=_required_text(summary, "text"),
        route_plan_summary_source_activity_ids=summary_sources,
        final_activities=final_activities,
        activity_lineage=lineage,
        integration_changes=changes,
        clinical_flow=flow,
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
    """Return an exact canonical activity for a retained single-source result."""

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
    expected_final_id: str,
    expected_source_ids: list[str],
    actual_changed_fields: list[str],
    canonical: ClinicalActivity,
    sources: list[ClinicalActivity],
    final_activity: ClinicalActivity,
) -> ActivityIntegrationChange:
    decision = _required_text(raw, "decision")
    canonical_id = _required_text(raw, "canonical_activity_id")
    source_ids = _required_strings(
        raw["source_activity_ids"], "integration_changes.source_activity_ids"
    )
    suppressed = _required_strings(
        raw["suppressed_activity_ids"],
        "integration_changes.suppressed_activity_ids",
    )
    if canonical_id != expected_final_id or source_ids != expected_source_ids:
        raise LLMResponseError(
            f"Integration change for {expected_final_id} differs from final lineage"
        )
    if set(suppressed) != set(source_ids) - {canonical_id}:
        raise LLMResponseError(
            f"Integration change for {expected_final_id} has invalid suppressed IDs"
        )
    raw_field_changes = _object_array(
        raw["field_changes"], "integration_changes.field_changes"
    )
    field_changes: list[IntegrationFieldChange] = []
    for item in raw_field_changes:
        _require_exact_fields(
            item, _FIELD_CHANGE_FIELDS, "integration_changes.field_changes[]"
        )
        field_change = IntegrationFieldChange(
            field_path=_required_text(item, "field_path"),
            operation=_required_text(item, "operation"),
            source_activity_ids=tuple(
                _required_strings(
                    item["source_activity_ids"],
                    "integration_changes.field_changes.source_activity_ids",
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
        change_summary=_required_text(raw, "change_summary"),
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


def _parse_flow(
    value: Any,
    integration_input: MDTRouteIntegrationInput,
    final_by_id: dict[str, ClinicalActivity],
) -> RouteClinicalFlow:
    data = _object(value, "clinical_flow")
    _require_exact_fields(
        data,
        {"flow_steps", "cross_step_parallel_groups", "ordering_summary"},
        "clinical_flow",
    )
    steps: list[ClinicalFlowStep] = []
    group_position = 0
    for raw_step in _object_array(data["flow_steps"], "clinical_flow.flow_steps"):
        _require_exact_fields(
            raw_step,
            {
                "step_number",
                "route_step_id",
                "step_name",
                "activity_groups",
                "entry_relations",
                "ordering_reason",
            },
            "clinical_flow.flow_steps[]",
        )
        step_number = _positive_int(raw_step["step_number"], "step_number")
        groups: list[FlowActivityGroup] = []
        for raw_group in _object_array(
            raw_step["activity_groups"], "clinical_flow.activity_groups"
        ):
            _require_exact_fields(
                raw_group,
                {
                    "execution_relationship",
                    "activity_ids",
                    "parallelism_reason",
                },
                "clinical_flow.activity_groups[]",
            )
            group_position += 1
            ids = _required_strings(
                raw_group["activity_ids"], "clinical_flow.activity_groups.activity_ids"
            )
            _require_ids(ids, set(final_by_id), "clinical_flow.activity_groups")
            groups.append(
                FlowActivityGroup(
                    group_id=(
                        f"{integration_input.route_id}:flow:group:{group_position:03d}"
                    ),
                    execution_relationship=_required_text(
                        raw_group, "execution_relationship"
                    ),
                    activity_ids=tuple(ids),
                    parallelism_reason=str(
                        raw_group.get("parallelism_reason") or ""
                    ).strip(),
                )
            )
        relations = tuple(
            _parse_entry_relation(item, set(final_by_id))
            for item in _object_array(
                raw_step["entry_relations"], "clinical_flow.entry_relations"
            )
        )
        steps.append(
            ClinicalFlowStep(
                flow_step_id=(
                    f"{integration_input.route_id}:flow:step:{step_number:03d}"
                ),
                step_number=step_number,
                route_step_id=_required_text(raw_step, "route_step_id"),
                step_name=_required_text(raw_step, "step_name"),
                activity_groups=tuple(groups),
                entry_relations=relations,
                ordering_reason=_required_text(raw_step, "ordering_reason"),
            )
        )
    parallel_groups: list[CrossStepParallelGroup] = []
    for position, raw in enumerate(
        _object_array(
            data["cross_step_parallel_groups"],
            "clinical_flow.cross_step_parallel_groups",
        ),
        start=1,
    ):
        _require_exact_fields(
            raw,
            {"activity_ids", "relationship", "reason"},
            "clinical_flow.cross_step_parallel_groups[]",
        )
        ids = _required_strings(
            raw["activity_ids"], "cross_step_parallel_groups.activity_ids"
        )
        _require_ids(ids, set(final_by_id), "cross_step_parallel_groups")
        parallel_groups.append(
            CrossStepParallelGroup(
                group_id=(
                    f"{integration_input.route_id}:flow:parallel:{position:03d}"
                ),
                activity_ids=tuple(ids),
                relationship=_required_text(raw, "relationship"),
                reason=_required_text(raw, "reason"),
            )
        )
    summary = _object(data["ordering_summary"], "clinical_flow.ordering_summary")
    _require_exact_fields(
        summary, {"text", "source_activity_ids"}, "clinical_flow.ordering_summary"
    )
    summary_ids = _required_strings(
        summary["source_activity_ids"],
        "clinical_flow.ordering_summary.source_activity_ids",
    )
    _require_ids(summary_ids, set(final_by_id), "clinical_flow.ordering_summary")
    return RouteClinicalFlow(
        flow_steps=tuple(steps),
        cross_step_parallel_groups=tuple(parallel_groups),
        ordering_summary=_required_text(summary, "text"),
        ordering_summary_source_activity_ids=tuple(summary_ids),
    )


def _parse_entry_relation(
    raw: JsonDict,
    known_final_ids: set[str],
) -> FlowEntryRelation:
    _require_exact_fields(
        raw,
        {
            "predecessor_activity_id",
            "successor_activity_ids",
            "relation",
            "strength",
            "reason",
        },
        "clinical_flow.entry_relations[]",
    )
    predecessor = _required_text(raw, "predecessor_activity_id")
    successors = _required_strings(
        raw["successor_activity_ids"], "entry_relations.successor_activity_ids"
    )
    _require_ids([predecessor, *successors], known_final_ids, "entry_relations")
    return FlowEntryRelation(
        predecessor_activity_id=predecessor,
        successor_activity_ids=tuple(successors),
        relation=_required_text(raw, "relation"),
        strength=_required_text(raw, "strength"),
        reason=_required_text(raw, "reason"),
    )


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


def _parse_raw_changes(
    value: Any,
    candidates: dict[str, ClinicalActivity],
) -> list[JsonDict]:
    changes = _object_array(value, "integration_changes")
    for item in changes:
        _require_exact_fields(item, _CHANGE_FIELDS, "integration_changes[]")
        ids = [
            _required_text(item, "canonical_activity_id"),
            *_required_strings(
                item["source_activity_ids"], "integration_changes.source_activity_ids"
            ),
            *_required_strings(
                item["suppressed_activity_ids"],
                "integration_changes.suppressed_activity_ids",
            ),
        ]
        _require_ids(ids, set(candidates), "integration_changes")
    return changes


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


def _protected_single_source_change_paths(
    source: ClinicalActivity,
    final: ClinicalActivity,
) -> list[str]:
    """Return non-canonicalisable scope, structure, or protected-fact changes."""

    source_data = source.to_dict()
    final_data = final.to_dict()
    source_content = {
        "pathway_mapping": {
            "route_id": source_data["pathway_mapping"]["route_id"],
            "step_id": source_data["pathway_mapping"]["step_id"],
            "care_need_ids": source_data["pathway_mapping"]["care_need_ids"],
        },
        **{field: source_data[field] for field in _MODEL_CONTENT_FIELDS[1:]},
    }
    final_content = {
        "pathway_mapping": {
            "route_id": final_data["pathway_mapping"]["route_id"],
            "step_id": final_data["pathway_mapping"]["step_id"],
            "care_need_ids": final_data["pathway_mapping"]["care_need_ids"],
        },
        **{field: final_data[field] for field in _MODEL_CONTENT_FIELDS[1:]},
    }
    return _protected_single_source_paths(source_content, final_content)


def _protected_single_source_paths(
    source: Any,
    revised: Any,
    path: str = "",
) -> list[str]:
    """Allow disposable prose drift while protecting structure and clinical facts."""

    if source == revised:
        return []
    if isinstance(source, Mapping) and isinstance(revised, Mapping):
        result: list[str] = []
        for key in sorted(set(source) | set(revised)):
            child_path = f"{path}.{key}" if path else str(key)
            if key not in source or key not in revised:
                result.append(child_path)
            else:
                result.extend(
                    _protected_single_source_paths(
                        source[key],
                        revised[key],
                        child_path,
                    )
                )
        return result
    if isinstance(source, list) and isinstance(revised, list):
        return _protected_single_source_list_paths(source, revised, path=path)
    if isinstance(source, str) and isinstance(revised, str):
        if path in _SINGLE_SOURCE_STRICT_TEXT_PATHS:
            return (
                [] if _normalised_text(source) == _normalised_text(revised) else [path]
            )
        return (
            [path]
            if _protected_facts_changed(_tokens(source), _tokens(revised))
            else []
        )
    return [path]


def _protected_single_source_list_paths(
    source: list[Any],
    revised: list[Any],
    *,
    path: str,
) -> list[str]:
    if len(source) != len(revised):
        return [path]
    if path in _SINGLE_SOURCE_EXACT_ARRAY_PATHS or path.endswith(
        ".responsible_personnel"
    ):
        if not all(isinstance(item, str) for item in (*source, *revised)):
            return [path]
        source_values = Counter(_normalised_text(item) for item in source)
        revised_values = Counter(_normalised_text(item) for item in revised)
        return [] if source_values == revised_values else [path]
    if all(isinstance(item, str) for item in (*source, *revised)):
        source_values = Counter(_normalised_text(item) for item in source)
        revised_values = Counter(_normalised_text(item) for item in revised)
        if source_values == revised_values:
            return []
        return (
            [path]
            if any(
                _protected_facts_changed(_tokens(old), _tokens(new))
                for old, new in zip(source, revised, strict=True)
            )
            else []
        )
    if all(isinstance(item, Mapping) for item in (*source, *revised)):
        result: list[str] = []
        for index, (old, new) in enumerate(zip(source, revised, strict=True)):
            result.extend(
                _protected_single_source_paths(
                    old,
                    new,
                    f"{path}[{index}]",
                )
            )
        return result
    return [path]


def _protected_facts_changed(
    source_tokens: tuple[str, ...],
    revised_tokens: tuple[str, ...],
) -> bool:
    source_set = set(source_tokens)
    revised_set = set(revised_tokens)
    if {token for token in source_tokens if _NUMBER_PATTERN.fullmatch(token)} != {
        token for token in revised_tokens if _NUMBER_PATTERN.fullmatch(token)
    }:
        return True
    if any(
        source_set.intersection(group) != revised_set.intersection(group)
        for group in _PROTECTED_TOKEN_GROUPS
    ):
        return True

    source_stages = source_set.intersection(_TEMPORAL_STAGE_TOKENS)
    revised_stages = revised_set.intersection(_TEMPORAL_STAGE_TOKENS)
    return source_stages != revised_stages


def _normalised_text(value: str) -> str:
    normalised = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(_tokens(normalised))


def _tokens(value: str) -> tuple[str, ...]:
    normalised = unicodedata.normalize("NFKC", value).casefold()
    return tuple(_TOKEN_PATTERN.findall(normalised))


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


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise LLMResponseError(f"Integrator {field} must be a positive integer")
    return value


__all__ = ["parse_route_integration"]
