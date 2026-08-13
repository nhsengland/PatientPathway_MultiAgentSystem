"""Strict one-pass parser for one route-agent peer-review revision."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from difflib import SequenceMatcher
from typing import Any

from pathway_agent.clinical_plan.domain.mdt_peer_review.revision_schemas import (
    GENERATION_ACTIVITY_VERSION,
    MDT_PEER_REVISION_ROUND,
    PEER_REVISED_ACTIVITY_VERSION,
    ActivityRevisionRecord,
    ClinicalAgentRouteRevision,
    MDTRouteAgentRevisionInput,
    RemovedActivityRecord,
    ServiceRevisionDisposition,
)
from pathway_agent.clinical_plan.domain.treatment.activity_builder import (
    ACTIVITY_FIELDS,
    ActivityBuildContext,
    activity_from_model_output,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError

REVISION_FIELDS = {
    "service_disposition",
    "revision_summary",
    "activities",
    "activity_change_records",
    "removed_activities",
}
DISPOSITION_FIELDS = {"decision", "reason"}
CHANGE_RECORD_FIELDS = {
    "output_activity_position",
    "source_activity_id",
    "change_summary",
    "change_reason",
    "basis_review_thread_ids",
}
REMOVED_ACTIVITY_FIELDS = {
    "source_activity_id",
    "reason",
    "basis_review_thread_ids",
}

_STRICT_TEXT_PATHS = frozenset(
    {
        "activity_name",
        "activity_type",
        "clinical_timing.urgency",
        "delivery_requirements.clinical_setting",
        "pathway_mapping.route_id",
        "pathway_mapping.step_id",
    }
)
_IGNORED_MATERIAL_CHANGE_PATHS = frozenset(
    {
        "pathway_mapping.care_need_ids",
    }
)
_ORDER_INSENSITIVE_EXACT_ARRAY_PATHS = frozenset(
    {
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
_MIN_EDITORIAL_TEXT_SIMILARITY = 0.95
_MAX_EDITORIAL_TOKEN_CHANGE_FRACTION = 0.10


def parse_route_revision(
    data: JsonDict,
    *,
    revision_input: MDTRouteAgentRevisionInput,
    prompt_version: str,
) -> ClinicalAgentRouteRevision:
    """Validate one complete replacement; do not repair or infer model fields."""

    revision_input.validate()
    payload = revision_input.to_dict()
    context_payload = payload["reviser_context"]
    source_payload = payload["revision_input"]
    _require_exact_fields(data, REVISION_FIELDS, location="route revision")

    disposition_data = _object(data.get("service_disposition"), "service_disposition")
    _require_exact_fields(
        disposition_data,
        DISPOSITION_FIELDS,
        location="service_disposition",
    )
    disposition = ServiceRevisionDisposition(
        decision=_required_text(disposition_data, "decision").lower(),
        reason=_required_text(disposition_data, "reason"),
    )
    try:
        disposition.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(f"Service disposition is invalid: {exc}") from exc

    activity_values = _objects(data.get("activities"), "activities", allow_empty=True)
    change_values = _objects(
        data.get("activity_change_records"),
        "activity_change_records",
        allow_empty=True,
    )
    removed_values = _objects(
        data.get("removed_activities"),
        "removed_activities",
        allow_empty=True,
    )
    if len(activity_values) != len(change_values):
        raise LLMResponseError(
            "Revision activities and activity_change_records must have equal length"
        )

    source_activities = list(source_payload["original_activities"])
    source_by_id = {
        str(item["activity_id"]): {key: item[key] for key in ACTIVITY_FIELDS}
        for item in source_activities
    }
    source_ids = [str(item["activity_id"]) for item in source_activities]
    if len(source_by_id) != len(source_ids):
        raise LLMResponseError("Revision input contains duplicate source activity IDs")

    thread_ids = _thread_ids(source_payload["review_threads"])
    build_context = _activity_build_context(context_payload, source_payload)
    route_id = str(source_payload["route_id"])
    agent_id = str(context_payload["agent_id"])
    service_code = str(context_payload["selected_service"]["code"])

    activities = []
    records: list[ActivityRevisionRecord] = []
    mapped_source_ids: set[str] = set()
    added_ordinal = 0
    for position, (activity_value, change_value) in enumerate(
        zip(activity_values, change_values, strict=True),
        start=1,
    ):
        location = f"activity_change_records[{position}]"
        _require_exact_fields(change_value, CHANGE_RECORD_FIELDS, location=location)
        output_position = change_value.get("output_activity_position")
        if isinstance(output_position, bool) or not isinstance(output_position, int):
            raise LLMResponseError(f"{location} output position must be an integer")
        if output_position != position:
            raise LLMResponseError(
                "Revision activity_change_records must follow one-based output order"
            )
        source_activity_id = _optional_text(change_value, "source_activity_id")
        if source_activity_id:
            if source_activity_id not in source_by_id:
                raise LLMResponseError(
                    f"{location} references an unknown source activity"
                )
            if source_activity_id in mapped_source_ids:
                raise LLMResponseError(
                    f"Source activity {source_activity_id} is mapped more than once"
                )
            mapped_source_ids.add(source_activity_id)
            activity_id = source_activity_id
        else:
            added_ordinal += 1
            activity_id = (
                f"{route_id}:{agent_id}:activity:revision:"
                f"{MDT_PEER_REVISION_ROUND}:new:{added_ordinal}"
            )
            if activity_id in source_by_id:
                raise LLMResponseError(
                    f"Derived revision activity ID collides with {activity_id}"
                )

        try:
            activity = activity_from_model_output(
                activity_value,
                activity_id=activity_id,
                sequence=position,
                context=build_context,
            )
        except LLMResponseError as exc:
            raise LLMResponseError(
                f"ClinicalAgent {agent_id}, route {route_id}, service {service_code}, "
                f"revision activity {position}: {exc}"
            ) from exc

        change_summary = _optional_text(change_value, "change_summary")
        change_reason = _optional_text(change_value, "change_reason")
        basis_ids = tuple(
            _strings(
                change_value.get("basis_review_thread_ids"),
                f"{location}.basis_review_thread_ids",
            )
        )
        _require_known_threads(basis_ids, thread_ids, location=location)
        if source_activity_id:
            exact_changed_fields = tuple(
                _changed_paths(
                    source_by_id[source_activity_id],
                    activity.to_dict(),
                )
            )
            has_change_provenance = bool(change_summary or change_reason or basis_ids)
            if exact_changed_fields and has_change_provenance:
                revision_status = "modified"
                version = PEER_REVISED_ACTIVITY_VERSION
                changed_fields = exact_changed_fields
                _require_material_change_provenance(
                    change_summary,
                    change_reason,
                    basis_ids,
                    location=location,
                )
            elif exact_changed_fields:
                material_changed_fields = tuple(
                    _materially_changed_paths(
                        source_by_id[source_activity_id],
                        activity.to_dict(),
                    )
                )
                if material_changed_fields:
                    raise LLMResponseError(
                        f"{location} materially changes fields "
                        f"{list(material_changed_fields)} and requires a summary, "
                        "reason and review-thread provenance"
                    )
                revision_status = "unchanged"
                version = GENERATION_ACTIVITY_VERSION
                changed_fields = ()
            else:
                revision_status = "unchanged"
                version = GENERATION_ACTIVITY_VERSION
                changed_fields = ()
                if change_summary or change_reason or basis_ids:
                    raise LLMResponseError(
                        f"{location} adds provenance to an unchanged activity"
                    )
        else:
            revision_status = "added"
            version = GENERATION_ACTIVITY_VERSION
            changed_fields = tuple(sorted(ACTIVITY_FIELDS))
            _require_material_change_provenance(
                change_summary,
                change_reason,
                basis_ids,
                location=location,
            )

        activities.append(activity)
        records.append(
            ActivityRevisionRecord(
                output_activity_position=position,
                activity_id=activity_id,
                source_activity_id=source_activity_id,
                revision_status=revision_status,
                version=version,
                changed_fields=changed_fields,
                change_summary=change_summary,
                change_reason=change_reason,
                basis_review_thread_ids=basis_ids,
            )
        )

    removed_by_id: dict[str, RemovedActivityRecord] = {}
    for position, removed_value in enumerate(removed_values, start=1):
        location = f"removed_activities[{position}]"
        _require_exact_fields(
            removed_value,
            REMOVED_ACTIVITY_FIELDS,
            location=location,
        )
        source_activity_id = _required_text(removed_value, "source_activity_id")
        if source_activity_id not in source_by_id:
            raise LLMResponseError(f"{location} references an unknown source activity")
        if source_activity_id in removed_by_id:
            raise LLMResponseError(
                f"Source activity {source_activity_id} is removed more than once"
            )
        basis_ids = tuple(
            _strings(
                removed_value.get("basis_review_thread_ids"),
                f"{location}.basis_review_thread_ids",
            )
        )
        _require_known_threads(basis_ids, thread_ids, location=location)
        reason = _required_text(removed_value, "reason")
        if not basis_ids:
            raise LLMResponseError(f"{location} requires review-thread provenance")
        removed_by_id[source_activity_id] = RemovedActivityRecord(
            source_activity_id=source_activity_id,
            tombstone_version=PEER_REVISED_ACTIVITY_VERSION,
            reason=reason,
            basis_review_thread_ids=basis_ids,
        )

    removed_ids = set(removed_by_id)
    overlap = mapped_source_ids & removed_ids
    missing_source_ids = set(source_ids) - mapped_source_ids - removed_ids
    if overlap or missing_source_ids:
        raise LLMResponseError(
            "Every source activity must be retained or removed exactly once: "
            f"both={sorted(overlap)}, missing={sorted(missing_source_ids)}"
        )
    if disposition.decision == "retain" and not activities:
        raise LLMResponseError("A retained route service requires final activities")
    if disposition.decision == "remove":
        if activities or change_values:
            raise LLMResponseError(
                "A removed route service requires empty activities and change records"
            )
        if removed_ids != set(source_ids):
            raise LLMResponseError(
                "A removed route service must tombstone every source activity"
            )

    result = ClinicalAgentRouteRevision(
        source_snapshot_id=str(source_payload["source_snapshot_id"]),
        source_snapshot_content_hash=str(
            source_payload["source_snapshot_content_hash"]
        ),
        route_id=route_id,
        agent_id=agent_id,
        service_code=service_code,
        revision_input_version=str(source_payload["input_version"]),
        prompt_version=prompt_version,
        service_disposition=disposition,
        revision_summary=_required_text(data, "revision_summary"),
        activities=tuple(activities),
        activity_revision_records=tuple(records),
        removed_activities=tuple(
            removed_by_id[source_id]
            for source_id in source_ids
            if source_id in removed_by_id
        ),
    )
    try:
        result.validate()
    except SchemaValidationError as exc:
        raise LLMResponseError(
            f"ClinicalAgent {agent_id} route revision is invalid: {exc}"
        ) from exc
    return result


def _activity_build_context(
    context_payload: JsonDict,
    source_payload: JsonDict,
) -> ActivityBuildContext:
    service = context_payload["selected_service"]
    assignment = service["route_assignment"]
    route = source_payload["pathway_route"]
    return ActivityBuildContext(
        agent_id=str(context_payload["agent_id"]),
        service_code=str(service["code"]),
        service_title=str(service["title"]),
        route_id=str(source_payload["route_id"]),
        route_activation_condition=str(route["activation_condition"]),
        step_need_ids={
            str(step["step_id"]): frozenset(
                str(need["need_id"]) for need in step["care_needs"]
            )
            for step in route["steps"]
        },
        priority=str(assignment["priority"]),
        service_involvement_status=str(assignment["involvement_status"]),
        service_activation_condition=str(assignment["activation_condition"]),
        allowed_activity_types=frozenset(
            str(item)
            for item in context_payload["agent_profile"]["allowed_activity_types"]
        ),
    )


def _thread_ids(review_threads: JsonDict) -> set[str]:
    values = [str(review_threads["service_review_thread"]["thread_id"])]
    values.extend(
        str(item["thread_id"]) for item in review_threads["activity_review_threads"]
    )
    values.extend(
        str(item["thread_id"])
        for item in review_threads["assigned_coverage_gap_threads"]
    )
    if len(values) != len(set(values)):
        raise LLMResponseError("Revision input contains duplicate review thread IDs")
    return set(values)


def _changed_paths(source: Any, revised: Any, path: str = "") -> list[str]:
    if isinstance(source, Mapping) and isinstance(revised, Mapping):
        result: list[str] = []
        for key in sorted(set(source) | set(revised)):
            child_path = f"{path}.{key}" if path else str(key)
            if key not in source or key not in revised:
                result.append(child_path)
            else:
                result.extend(_changed_paths(source[key], revised[key], child_path))
        return result
    if isinstance(source, list) and isinstance(revised, list):
        if source == revised:
            return []
        return [path]
    return [] if source == revised else [path]


def _materially_changed_paths(
    source: Any,
    revised: Any,
    path: str = "",
) -> list[str]:
    """Return deterministic differences that can alter clinical meaning."""

    if source == revised:
        return []
    if path in _IGNORED_MATERIAL_CHANGE_PATHS:
        return []
    if isinstance(source, Mapping) and isinstance(revised, Mapping):
        result: list[str] = []
        for key in sorted(set(source) | set(revised)):
            child_path = f"{path}.{key}" if path else str(key)
            if key not in source or key not in revised:
                result.append(child_path)
            else:
                result.extend(
                    _materially_changed_paths(
                        source[key],
                        revised[key],
                        child_path,
                    )
                )
        return result
    if isinstance(source, list) and isinstance(revised, list):
        return _materially_changed_list_paths(source, revised, path=path)
    if isinstance(source, str) and isinstance(revised, str):
        if path in _STRICT_TEXT_PATHS:
            return (
                [] if _normalised_text(source) == _normalised_text(revised) else [path]
            )
        return [] if _text_change_is_editorial(source, revised) else [path]
    return [path]


def _materially_changed_list_paths(
    source: list[Any],
    revised: list[Any],
    *,
    path: str,
) -> list[str]:
    if len(source) != len(revised):
        return [path]
    if path in _ORDER_INSENSITIVE_EXACT_ARRAY_PATHS or path.endswith(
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
        if all(
            _text_change_is_editorial(old, new)
            for old, new in zip(source, revised, strict=True)
        ):
            return []
        return [path]
    if all(isinstance(item, Mapping) for item in (*source, *revised)):
        result: list[str] = []
        for index, (old, new) in enumerate(zip(source, revised, strict=True)):
            result.extend(
                _materially_changed_paths(
                    old,
                    new,
                    f"{path}[{index}]",
                )
            )
        return result
    return [path]


def _text_change_is_editorial(source: str, revised: str) -> bool:
    source_text = _normalised_text(source)
    revised_text = _normalised_text(revised)
    if source_text == revised_text:
        return True
    source_tokens = _tokens(source_text)
    revised_tokens = _tokens(revised_text)
    if not source_tokens or not revised_tokens:
        return False
    if _protected_facts_changed(source_tokens, revised_tokens):
        return False

    similarity = SequenceMatcher(
        None,
        source_text,
        revised_text,
        autojunk=False,
    ).ratio()
    if similarity < _MIN_EDITORIAL_TEXT_SIMILARITY:
        return False
    token_changes = _token_change_count(source_tokens, revised_tokens)
    maximum_token_count = max(len(source_tokens), len(revised_tokens))
    maximum_allowed_changes = 1 if maximum_token_count < 20 else 2
    return (
        token_changes <= maximum_allowed_changes
        and token_changes / maximum_token_count <= _MAX_EDITORIAL_TOKEN_CHANGE_FRACTION
    )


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
    return bool(source_stages and source_stages != revised_stages)


def _normalised_text(value: str) -> str:
    normalised = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(_tokens(normalised))


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(_TOKEN_PATTERN.findall(value))


def _token_change_count(
    source_tokens: tuple[str, ...],
    revised_tokens: tuple[str, ...],
) -> int:
    return sum(
        (source_end - source_start) + (revised_end - revised_start)
        for tag, source_start, source_end, revised_start, revised_end in SequenceMatcher(
            None,
            source_tokens,
            revised_tokens,
            autojunk=False,
        ).get_opcodes()
        if tag != "equal"
    )


def _require_material_change_provenance(
    summary: str,
    reason: str,
    basis_ids: tuple[str, ...],
    *,
    location: str,
) -> None:
    if not summary or not reason or not basis_ids:
        raise LLMResponseError(
            f"{location} requires a summary, reason and review-thread provenance"
        )


def _require_known_threads(
    values: tuple[str, ...],
    known: set[str],
    *,
    location: str,
) -> None:
    unknown = set(values) - known
    if unknown:
        raise LLMResponseError(
            f"{location} references unknown review threads: {sorted(unknown)}"
        )


def _object(value: Any, field: str) -> JsonDict:
    if not isinstance(value, dict):
        raise LLMResponseError(f"Revision {field} must be an object")
    return value


def _objects(value: Any, field: str, *, allow_empty: bool) -> list[JsonDict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(f"Revision {field} must be an array of objects")
    if not value and not allow_empty:
        raise LLMResponseError(f"Revision {field} must not be empty")
    return value


def _required_text(data: JsonDict, field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise LLMResponseError(f"Revision requires non-empty text: {field}")
    return value.strip()


def _optional_text(data: JsonDict, field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str):
        raise LLMResponseError(f"Revision {field} must be text")
    return value.strip()


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        if value == []:
            return []
        raise LLMResponseError(f"Revision {field} must be a string array")
    result = [item.strip() for item in value]
    return list(dict.fromkeys(result))


def _require_exact_fields(data: JsonDict, expected: set[str], *, location: str) -> None:
    missing = sorted(expected - set(data))
    unexpected = sorted(set(data) - expected)
    if missing or unexpected:
        raise LLMResponseError(
            f"Revision {location} has invalid fields: "
            f"missing={missing}, unexpected={unexpected}"
        )


__all__ = ["parse_route_revision"]
