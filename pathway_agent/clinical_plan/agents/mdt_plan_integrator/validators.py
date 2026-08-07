"""Deterministic validation for integrated MDT treatment paths."""

from __future__ import annotations

from pathway_agent.clinical_plan.domain.pathway.schemas import ClinicalPathwayFrame
from pathway_agent.clinical_plan.domain.treatment.schemas import (
    ActivityActivationStatus,
    ClinicalActivity,
    TreatmentPath,
)
from pathway_agent.shared.validation import LLMResponseError


def validate_pathway_coverage(
    activities: list[ClinicalActivity],
    pathway_frame: ClinicalPathwayFrame,
    *,
    blocked_need_ids: set[str] | None = None,
) -> None:
    covered_need_ids = {item.care_need_id for item in activities}
    blocked_need_ids = blocked_need_ids or set()
    missing = [
        need.need_id
        for need in pathway_frame.active_service_needs()
        if need.need_id not in covered_need_ids and need.need_id not in blocked_need_ids
    ]
    if missing:
        raise LLMResponseError(
            "MDTPlanIntegratorAgent left active pathway care needs without activities: "
            f"{sorted(missing)}"
        )


def validate_path_activation(
    paths: list[TreatmentPath],
    activities: list[ClinicalActivity],
) -> None:
    activity_by_id = {item.activity_id: item for item in activities}
    for path in paths:
        conditional = [
            activity_by_id[activity_id]
            for activity_id in path.activity_ids
            if activity_by_id[activity_id].activation_status
            == ActivityActivationStatus.CONDITIONAL
        ]
        if path.path_status == "active" and conditional:
            raise LLMResponseError(
                f"Active treatment path {path.path_id} contains conditional activities"
            )
        if path.path_status == "conditional":
            if not conditional:
                raise LLMResponseError(
                    f"Conditional treatment path {path.path_id} has no conditional activity"
                )
            conditions = {item.activation_condition for item in conditional}
            if len(conditions) == 1:
                path.activation_condition = next(iter(conditions))
            else:
                raise LLMResponseError(
                    f"Treatment path {path.path_id} mixes multiple activation conditions: "
                    f"{sorted(conditions)}"
                )


def normalise_path_activation(
    paths: list[TreatmentPath],
    activities: list[ClinicalActivity],
) -> list[TreatmentPath]:
    """Separate conditional activities from active paths without rewriting care."""

    activity_by_id = {item.activity_id: item for item in activities}
    result: list[TreatmentPath] = []
    pending: dict[str, tuple[list[str], TreatmentPath]] = {}
    used_path_ids: set[str] = set()

    def add(path: TreatmentPath) -> None:
        if path.path_id in used_path_ids:
            raise LLMResponseError(
                f"MDTPlanIntegratorAgent returned duplicate treatment path: {path.path_id}"
            )
        used_path_ids.add(path.path_id)
        result.append(path)

    for path in paths:
        active_ids = [
            activity_id
            for activity_id in path.activity_ids
            if activity_by_id[activity_id].activation_status
            == ActivityActivationStatus.ACTIVE
        ]
        conditional_by_trigger: dict[str, list[str]] = {}
        for activity_id in path.activity_ids:
            activity = activity_by_id[activity_id]
            if activity.activation_status == ActivityActivationStatus.CONDITIONAL:
                conditional_by_trigger.setdefault(
                    activity.activation_condition, []
                ).append(activity_id)

        if path.path_status == "active":
            if active_ids:
                path.activity_ids = active_ids
                path.activation_condition = ""
                add(path)
            for condition, activity_ids in conditional_by_trigger.items():
                prior_ids, source = pending.setdefault(condition, ([], path))
                prior_ids.extend(
                    activity_id
                    for activity_id in activity_ids
                    if activity_id not in prior_ids
                )
            continue

        if not conditional_by_trigger:
            # A conditional label without conditional content is purely a model
            # classification error; preserve the path as active.
            path.path_status = "active"
            path.activation_condition = ""
            add(path)
            continue

        for index, (condition, conditional_ids) in enumerate(
            conditional_by_trigger.items(), start=1
        ):
            split_path = (
                path
                if len(conditional_by_trigger) == 1
                else TreatmentPath(
                    path_id=f"{path.path_id}__trigger_{index}",
                    path_name=path.path_name,
                    when_to_use=condition,
                    path_status="conditional",
                    activation_condition=condition,
                    activity_ids=[],
                    advantages=list(path.advantages),
                    tradeoffs_or_limitations=list(path.tradeoffs_or_limitations),
                    clinician_review_items=list(path.clinician_review_items),
                )
            )
            split_path.path_status = "conditional"
            split_path.activation_condition = condition
            split_path.when_to_use = condition
            split_path.activity_ids = list(
                dict.fromkeys([*active_ids, *conditional_ids])
            )
            add(split_path)

    conditional_path_by_trigger = {
        path.activation_condition: path
        for path in result
        if path.path_status == "conditional"
    }
    for index, (condition, (activity_ids, source)) in enumerate(
        pending.items(), start=1
    ):
        existing = conditional_path_by_trigger.get(condition)
        if existing is not None:
            existing.activity_ids = list(
                dict.fromkeys([*existing.activity_ids, *activity_ids])
            )
            continue
        path_id = f"{source.path_id}__conditional_{index}"
        while path_id in used_path_ids:
            path_id += "_x"
        generated = TreatmentPath(
            path_id=path_id,
            path_name=f"Conditional branch — {source.path_name}",
            when_to_use=condition,
            path_status="conditional",
            activation_condition=condition,
            activity_ids=activity_ids,
            advantages=list(source.advantages),
            tradeoffs_or_limitations=list(source.tradeoffs_or_limitations),
            clinician_review_items=[
                *source.clinician_review_items,
                "Conditional activities were separated from the active path by schema validation.",
            ],
        )
        add(generated)
        conditional_path_by_trigger[condition] = generated
    return result
