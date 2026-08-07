"""Dynamic specialist fan-out, correction and semantic validation."""

from __future__ import annotations

from copy import deepcopy

from pathway_agent.clinical_plan.agents._shared.models import SpecialistContribution
from pathway_agent.clinical_plan.agents.clinical_agent.agent import ClinicalAgent
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    require_semantic_validation,
    validate_specialist_contributions_semantics,
)
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState


def ordered_contributions(state: ClinicalGraphState) -> list[SpecialistContribution]:
    by_id = state["contributions"]
    return [by_id[member.agent_id] for member in state["team"].members]


def run_specialist(state: ClinicalGraphState, llm_client, registry) -> dict:
    member = state["specialist_member"]
    contribution = ClinicalAgent(
        definition=registry.require_agent(member.agent_id),
        llm_client=llm_client,
    ).run(
        state["patient_state"],
        member,
        state["team"],
        state["service_result"],
        state["pathway_frame"],
        protocol_context=state["protocol_context"],
    )
    return {"contributions": {contribution.agent_id: contribution}}


def correct_specialist(state: ClinicalGraphState, llm_client, registry) -> dict:
    agent_id = state["specialist_agent_id"]
    member = next(item for item in state["team"].members if item.agent_id == agent_id)
    previous = state["contributions"].get(agent_id)
    corrected = ClinicalAgent(
        definition=registry.require_agent(agent_id),
        llm_client=llm_client,
    ).run(
        state["patient_state"],
        member,
        state["team"],
        state["service_result"],
        state["pathway_frame"],
        protocol_context=state["protocol_context"],
        audit_findings=state["specialist_findings"],
        previous_contribution=previous,
    )
    if previous is not None:
        corrected = merge_non_regressive_clinical_correction(
            previous,
            corrected,
            accountable_need_ids=set(member.accountable_need_ids),
        )
    return {"contributions": {agent_id: corrected}}


def validate_contributions(state: ClinicalGraphState) -> dict:
    contributions = ordered_contributions(state)
    require_semantic_validation(
        validate_specialist_contributions_semantics(
            state["pathway_frame"],
            contributions,
            allowed_agent_ids={member.agent_id for member in state["team"].members},
            allowed_service_names={
                service.service_name
                for service in state["service_result"].selected_services
            },
        )
    )
    return {}


def merge_non_regressive_clinical_correction(
    previous: SpecialistContribution,
    corrected: SpecialistContribution,
    *,
    accountable_need_ids: set[str],
) -> SpecialistContribution:
    previously_covered = _structurally_covered_need_ids(previous, accountable_need_ids)
    corrected_covered = _structurally_covered_need_ids(corrected, accountable_need_ids)
    regressed_need_ids = previously_covered - corrected_covered
    if not regressed_need_ids:
        return corrected

    selected_activities = [
        ("corrected", activity)
        for activity in corrected.recommended_activities
        if activity.care_need_id not in regressed_need_ids
    ]
    selected_activities.extend(
        ("previous", activity)
        for activity in previous.recommended_activities
        if activity.care_need_id in regressed_need_ids
    )
    remapped_ids: dict[tuple[str, str], str] = {}
    merged_activities = []
    for index, (source, activity) in enumerate(selected_activities, start=1):
        merged_activity = deepcopy(activity)
        merged_activity.activity_id = f"{corrected.agent_id}:activity:{index}"
        merged_activity.sequence = index
        remapped_ids[(source, activity.activity_id)] = merged_activity.activity_id
        merged_activities.append(merged_activity)

    corrected_coverage = {
        item.care_need_id: item for item in corrected.coverage_assessment
    }
    previous_coverage = {
        item.care_need_id: item for item in previous.coverage_assessment
    }
    coverage_order = [item.care_need_id for item in corrected.coverage_assessment] + [
        item.care_need_id
        for item in previous.coverage_assessment
        if item.care_need_id not in corrected_coverage
    ]
    merged_coverage = []
    for need_id in coverage_order:
        source = "previous" if need_id in regressed_need_ids else "corrected"
        source_rows = previous_coverage if source == "previous" else corrected_coverage
        row = deepcopy(source_rows.get(need_id) or previous_coverage[need_id])
        row.activity_ids = (
            [
                activity.activity_id
                for activity in merged_activities
                if activity.care_need_id == need_id
            ]
            if row.coverage_status.value in {"included", "conditional"}
            else []
        )
        merged_coverage.append(row)

    previous_domains = {
        item.domain_id: item for item in previous.domain_coverage_assessment
    }
    merged_domains = []
    for corrected_row in corrected.domain_coverage_assessment:
        previous_row = previous_domains.get(corrected_row.domain_id)
        corrected_links = [
            remapped_ids[("corrected", activity_id)]
            for activity_id in corrected_row.activity_ids
            if ("corrected", activity_id) in remapped_ids
        ]
        previous_links = (
            [
                remapped_ids[("previous", activity_id)]
                for activity_id in previous_row.activity_ids
                if ("previous", activity_id) in remapped_ids
            ]
            if previous_row is not None
            else []
        )
        row = deepcopy(corrected_row)
        row.activity_ids = list(dict.fromkeys([*corrected_links, *previous_links]))
        if (
            row.coverage_status in {"included", "conditional"}
            and not row.activity_ids
            and previous_row is not None
            and previous_row.coverage_status in {"included", "conditional"}
            and previous_links
        ):
            row.coverage_status = previous_row.coverage_status
            row.reason = previous_row.reason
            row.activity_ids = previous_links
        if row.coverage_status in {"included", "conditional"} and not row.activity_ids:
            row.coverage_status = "information_missing"
            row.reason += (
                " No valid activity remained linked after correction; "
                "global audit must review this specialty domain."
            )
        merged_domains.append(row)

    merged = SpecialistContribution(
        agent_id=corrected.agent_id,
        team_role=corrected.team_role,
        service_names=corrected.service_names,
        specialist_summary=corrected.specialist_summary,
        clinical_reasoning=corrected.clinical_reasoning,
        recommended_activities=merged_activities,
        coverage_assessment=merged_coverage,
        domain_coverage_assessment=merged_domains,
        risks_or_safety_points=_dedupe(
            [
                *corrected.risks_or_safety_points,
                *previous.risks_or_safety_points,
                "A bounded correction retained previously validated care-need work.",
            ]
        ),
        coordination_needs=_dedupe(
            [*corrected.coordination_needs, *previous.coordination_needs]
        ),
        validation_status=corrected.validation_status,
    )
    merged.validate()
    return merged


def _structurally_covered_need_ids(
    contribution: SpecialistContribution,
    accountable_need_ids: set[str],
) -> set[str]:
    activity_by_id = {
        activity.activity_id: activity
        for activity in contribution.recommended_activities
    }
    return {
        coverage.care_need_id
        for coverage in contribution.coverage_assessment
        if coverage.care_need_id in accountable_need_ids
        and coverage.coverage_status.value in {"included", "conditional"}
        and any(
            activity_id in activity_by_id
            and activity_by_id[activity_id].care_need_id == coverage.care_need_id
            for activity_id in coverage.activity_ids
        )
    }


def _dedupe(values) -> list[str]:
    return list(
        dict.fromkeys(str(item).strip() for item in values if str(item).strip())
    )
