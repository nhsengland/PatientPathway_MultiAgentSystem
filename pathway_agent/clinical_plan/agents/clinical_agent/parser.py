"""Parse and normalise ClinicalAgent responses."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.agents._shared.models import (
    CareNeedCoverage,
    CareNeedCoverageStatus,
    SpecialistContribution,
    SpecialtyDomainCoverage,
    TeamMember,
)
from pathway_agent.clinical_plan.agents.clinical_agent.validators import (
    normalise_activity_dependencies,
    normalise_activity_sequence,
    validate_accountable_need_contracts,
)
from pathway_agent.clinical_plan.domain.treatment.activity_builder import (
    activity_from_agent_output,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import (
    LLMResponseError,
)


def _merge_non_regressive_schema_correction(
    previous: JsonDict,
    corrected: JsonDict,
    *,
    accountable_need_ids: set[str],
) -> JsonDict:
    """Retain prior need-scoped work when a complete schema rewrite regresses.

    The first response may be structurally sound except for omitted accountable
    needs.  Asking for a complete replacement can fix those omissions while
    accidentally dropping different, already supplied needs.  Only raw
    activities for those newly regressed accountable needs are retained here;
    the normal parser still validates every clinical field and activity-type
    contract afterwards, so invalid clinical content is never made valid by the
    merge.
    """

    previous_activities = previous.get("recommended_activities")
    corrected_activities = corrected.get("recommended_activities")
    if not isinstance(previous_activities, list) or not isinstance(
        corrected_activities, list
    ):
        return corrected
    if any(
        not isinstance(item, dict)
        for item in [
            *previous_activities,
            *corrected_activities,
        ]
    ):
        return corrected

    previous_need_ids = {
        str(item.get("care_need_id") or "").strip() for item in previous_activities
    }
    corrected_need_ids = {
        str(item.get("care_need_id") or "").strip() for item in corrected_activities
    }
    regressed_need_ids = (accountable_need_ids & previous_need_ids) - corrected_need_ids
    if not regressed_need_ids:
        return corrected

    merged = dict(corrected)
    used_keys = {
        str(item.get("activity_key") or "").strip()
        for item in corrected_activities
        if str(item.get("activity_key") or "").strip()
    }
    key_remap: dict[str, str] = {}
    retained_activities: list[JsonDict] = []
    for item in previous_activities:
        need_id = str(item.get("care_need_id") or "").strip()
        if need_id not in regressed_need_ids:
            continue
        retained = dict(item)
        old_key = str(retained.get("activity_key") or "").strip()
        new_key = old_key
        if not new_key or new_key in used_keys:
            base = f"preserved_activity_{len(retained_activities) + 1}"
            new_key = base
            suffix = 2
            while new_key in used_keys:
                new_key = f"{base}_{suffix}"
                suffix += 1
        retained["activity_key"] = new_key
        retained["sequence"] = len(corrected_activities) + len(retained_activities) + 1
        used_keys.add(new_key)
        if old_key:
            key_remap[old_key] = new_key
        retained_activities.append(retained)
    merged["recommended_activities"] = [
        *corrected_activities,
        *retained_activities,
    ]

    previous_coverage = _raw_rows_by_id(
        previous.get("coverage_assessment"), "care_need_id"
    )
    corrected_coverage = corrected.get("coverage_assessment")
    if isinstance(corrected_coverage, list) and all(
        isinstance(item, dict) for item in corrected_coverage
    ):
        merged_coverage = []
        seen_need_ids: set[str] = set()
        for item in corrected_coverage:
            need_id = str(item.get("care_need_id") or "").strip()
            source = (
                previous_coverage.get(need_id, item)
                if need_id in regressed_need_ids
                else item
            )
            merged_coverage.append(_remap_raw_activity_keys(dict(source), key_remap))
            seen_need_ids.add(need_id)
        for need_id in sorted(regressed_need_ids - seen_need_ids):
            if need_id in previous_coverage:
                merged_coverage.append(
                    _remap_raw_activity_keys(
                        dict(previous_coverage[need_id]), key_remap
                    )
                )
        merged["coverage_assessment"] = merged_coverage

    previous_domains = _raw_rows_by_id(
        previous.get("domain_coverage_assessment"), "domain_id"
    )
    corrected_domains = corrected.get("domain_coverage_assessment")
    if isinstance(corrected_domains, list) and all(
        isinstance(item, dict) for item in corrected_domains
    ):
        merged_domains = []
        seen_domains: set[str] = set()
        retained_keys = set(key_remap.values())
        for item in corrected_domains:
            domain_id = str(item.get("domain_id") or "").strip()
            row = dict(item)
            previous_row = previous_domains.get(domain_id)
            if previous_row is not None:
                remapped_previous = _remap_raw_activity_keys(
                    dict(previous_row), key_remap
                )
                prior_keys = [
                    key
                    for key in remapped_previous.get("activity_keys", [])
                    if key in retained_keys
                ]
                if prior_keys:
                    row["activity_keys"] = list(
                        dict.fromkeys(
                            [
                                *(
                                    row.get("activity_keys", [])
                                    if isinstance(row.get("activity_keys"), list)
                                    else []
                                ),
                                *prior_keys,
                            ]
                        )
                    )
                    if str(row.get("coverage_status") or "").lower() not in {
                        "included",
                        "conditional",
                    }:
                        row["coverage_status"] = remapped_previous.get(
                            "coverage_status", "included"
                        )
                        row["reason"] = remapped_previous.get(
                            "reason", row.get("reason")
                        )
            merged_domains.append(row)
            seen_domains.add(domain_id)
        for domain_id in sorted(set(previous_domains) - seen_domains):
            merged_domains.append(
                _remap_raw_activity_keys(dict(previous_domains[domain_id]), key_remap)
            )
        merged["domain_coverage_assessment"] = merged_domains

    return merged


def _raw_rows_by_id(value: Any, field_name: str) -> dict[str, JsonDict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        return {}
    return {
        str(item.get(field_name) or "").strip(): item
        for item in value
        if str(item.get(field_name) or "").strip()
    }


def _remap_raw_activity_keys(
    row: JsonDict,
    key_remap: dict[str, str],
) -> JsonDict:
    keys = row.get("activity_keys")
    if isinstance(keys, list):
        row["activity_keys"] = [key_remap.get(str(key), str(key)) for key in keys]
    return row


def _parse_contribution(
    data: JsonDict,
    *,
    member: TeamMember,
    service_names: list[str],
    assigned_need_ids: list[str],
    assigned_needs: dict,
    known_need_ids: set[str],
    allowed_protocol_ids: set[str],
    mandatory_domains: list[str],
    allowed_activity_types: set[str],
) -> SpecialistContribution:
    proposals = data.get("recommended_activities")
    if not isinstance(proposals, list) or not proposals:
        raise LLMResponseError(
            f"ClinicalAgent {member.agent_id} must return recommended_activities"
        )
    if any(not isinstance(item, dict) for item in proposals):
        raise LLMResponseError(
            f"ClinicalAgent {member.agent_id} activities must be JSON objects"
        )
    activity_keys = _normalised_activity_keys(proposals, member.agent_id)
    activity_id_by_key = {
        key: f"{member.agent_id}:activity:{index}"
        for index, key in enumerate(activity_keys, start=1)
    }
    activities = []
    for position, (proposal, key) in enumerate(
        zip(proposals, activity_keys, strict=True),
        start=1,
    ):
        proposal = normalise_activity_sequence(proposal, position)
        proposal = _normalise_activity_type_for_need(
            proposal,
            assigned_needs=assigned_needs,
            allowed_activity_types=allowed_activity_types,
        )
        activity = activity_from_agent_output(
            proposal,
            activity_id=activity_id_by_key[key],
            expected_agent_id=member.agent_id,
            allowed_services=set(service_names),
            assigned_needs=assigned_needs,
            allowed_protocol_ids=allowed_protocol_ids,
        )
        if (
            allowed_activity_types
            and activity.activity_type.value not in allowed_activity_types
        ):
            raise LLMResponseError(
                f"ClinicalAgent {member.agent_id} returned activity type "
                f"{activity.activity_type.value} outside its specialty profile; "
                f"allowed={sorted(allowed_activity_types)}"
            )
        activities.append(activity)
    normalise_activity_dependencies(
        activities,
        known_need_ids=known_need_ids,
    )
    validate_accountable_need_contracts(
        member,
        activities,
        assigned_needs=assigned_needs,
    )
    coverage = _parse_coverage(
        data.get("coverage_assessment"),
        assigned_need_ids=set(assigned_need_ids),
        activity_id_by_key=activity_id_by_key,
        activities=activities,
    )
    contribution = SpecialistContribution(
        agent_id=member.agent_id,
        team_role=member.team_role.value,
        service_names=service_names,
        specialist_summary=_required_text(data, "specialist_summary"),
        clinical_reasoning=_required_text(data, "clinical_reasoning"),
        recommended_activities=activities,
        coverage_assessment=coverage,
        domain_coverage_assessment=_parse_domain_coverage(
            data.get("domain_coverage_assessment"),
            mandatory_domains=set(mandatory_domains),
            activity_id_by_key=activity_id_by_key,
            activities=activities,
        ),
        risks_or_safety_points=_strings(
            data.get("risks_or_safety_points"), "risks_or_safety_points"
        ),
        coordination_needs=_strings(
            data.get("coordination_needs"), "coordination_needs"
        ),
        validation_status=_required_text(data, "validation_status"),
    )
    contribution.validate()
    return contribution


def _parse_coverage(
    value: Any,
    *,
    assigned_need_ids: set[str],
    activity_id_by_key: dict[str, str],
    activities: list,
) -> list[CareNeedCoverage]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            "ClinicalAgent coverage_assessment must be an object array"
        )
    result: list[CareNeedCoverage] = []
    for item in value:
        need_id = _required_text(item, "care_need_id")
        try:
            status = CareNeedCoverageStatus(_required_text(item, "coverage_status"))
        except ValueError as exc:
            raise LLMResponseError("ClinicalAgent has invalid coverage_status") from exc
        keys = _strings(item.get("activity_keys"), "activity_keys")
        # activity_keys are an optional model-facing self-check. care_need_id is
        # authoritative, so stale or omitted local keys must not invalidate an
        # otherwise well-scoped clinical contribution.
        activity_ids = [
            activity_id_by_key[key] for key in keys if key in activity_id_by_key
        ]
        if status in {
            CareNeedCoverageStatus.INCLUDED,
            CareNeedCoverageStatus.CONDITIONAL,
        }:
            # The parsed activity's care_need_id is authoritative. Rebuild this
            # self-check linkage from all activities for the need so an LLM key
            # copied into the wrong coverage row cannot corrupt audit provenance.
            # This adds or changes no clinical activity.
            activity_ids = [
                activity.activity_id
                for activity in activities
                if activity.care_need_id == need_id
            ]
            if not activity_ids:
                status = CareNeedCoverageStatus.INFORMATION_MISSING
                item["reason"] = (
                    _required_text(item, "reason")
                    + " Parser found no valid linked activity and therefore did not "
                    "preserve an unsupported included/conditional claim."
                )
        else:
            activity_ids = []
        result.append(
            CareNeedCoverage(
                care_need_id=need_id,
                coverage_status=status,
                activity_ids=activity_ids,
                reason=_required_text(item, "reason"),
                other_owner_agent_id=str(
                    item.get("other_owner_agent_id") or ""
                ).strip(),
                other_owner_service=str(item.get("other_owner_service") or "").strip(),
            )
        )
    returned_need_ids = {item.care_need_id for item in result}
    extra_need_ids = returned_need_ids - assigned_need_ids
    if extra_need_ids:
        raise LLMResponseError(
            "ClinicalAgent coverage references unassigned care needs: "
            f"{sorted(extra_need_ids)}"
        )
    for need_id in sorted(assigned_need_ids - returned_need_ids):
        linked_ids = [
            activity.activity_id
            for activity in activities
            if activity.care_need_id == need_id
        ]
        if linked_ids:
            linked = [
                activity for activity in activities if activity.care_need_id == need_id
            ]
            status = (
                CareNeedCoverageStatus.CONDITIONAL
                if any(
                    activity.activation_status.value == "conditional"
                    for activity in linked
                )
                else CareNeedCoverageStatus.INCLUDED
            )
            reason = (
                "Parser rebuilt the omitted self-check row from authoritative "
                "activity care_need_id links; global audit must confirm adequacy."
            )
        else:
            status = CareNeedCoverageStatus.INFORMATION_MISSING
            reason = (
                "ClinicalAgent omitted this assigned-need coverage row and supplied "
                "no linked activity; preserved as information_missing for global audit."
            )
        result.append(
            CareNeedCoverage(
                care_need_id=need_id,
                coverage_status=status,
                activity_ids=linked_ids,
                reason=reason,
            )
        )
    return result


def _normalise_activity_type_for_need(
    proposal: JsonDict,
    *,
    assigned_needs: dict,
    allowed_activity_types: set[str],
) -> JsonDict:
    """Repair an out-of-profile type only when the care-need contract is unambiguous."""

    raw_type = str(proposal.get("activity_type") or "").strip().lower()
    if not allowed_activity_types or raw_type in allowed_activity_types:
        return proposal
    need_id = str(proposal.get("care_need_id") or "").strip()
    need = assigned_needs.get(need_id)
    if need is None:
        return proposal
    valid_expected_types = [
        activity_type
        for activity_type in need.expected_activity_types
        if activity_type in allowed_activity_types
    ]
    if len(valid_expected_types) != 1:
        return proposal
    normalised = dict(proposal)
    normalised["activity_type"] = valid_expected_types[0]
    review_items = _strings(
        normalised.get("clinician_review_items"),
        "clinician_review_items",
    )
    review_items.append(
        "Parser aligned the model's out-of-profile activity type "
        f"{raw_type or '<missing>'} to the care-need contract "
        f"{valid_expected_types[0]}; clinician review is required."
    )
    normalised["clinician_review_items"] = review_items
    return normalised


def _parse_domain_coverage(
    value: Any,
    *,
    mandatory_domains: set[str],
    activity_id_by_key: dict[str, str],
    activities: list,
) -> list[SpecialtyDomainCoverage]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise LLMResponseError(
            "ClinicalAgent domain_coverage_assessment must be an object array"
        )
    result: list[SpecialtyDomainCoverage] = []
    for item in value:
        keys = _strings(item.get("activity_keys"), "activity_keys")
        domain_id = _required_text(item, "domain_id")
        coverage_status = _required_text(item, "coverage_status").lower()
        reason = _required_text(item, "reason")
        activity_ids = [
            activity_id_by_key[key] for key in keys if key in activity_id_by_key
        ]
        if coverage_status not in {"included", "conditional"}:
            activity_ids = []
        if coverage_status in {"included", "conditional"} and not activity_ids:
            domain_roots = _domain_roots(domain_id)
            scored = []
            for activity in activities:
                searchable = " ".join(
                    [
                        *activity.domain_ids,
                        activity.activity_name,
                        activity.activity_type.value,
                        activity.semantic_scope_key,
                        activity.clinical_purpose,
                    ]
                )
                score = len(domain_roots.intersection(_domain_roots(searchable)))
                if score:
                    scored.append((score, activity.activity_id))
            if scored:
                best_score = max(score for score, _ in scored)
                activity_ids = [
                    activity_id for score, activity_id in scored if score == best_score
                ]
            elif len(activities) == 1:
                activity_ids = [activities[0].activity_id]
        if coverage_status in {"included", "conditional"} and not activity_ids:
            coverage_status = "information_missing"
            reason += (
                " Parser found no valid activity linked to this specialty domain "
                "and therefore did not preserve an unsupported coverage claim."
            )
        coverage = SpecialtyDomainCoverage(
            domain_id=domain_id,
            coverage_status=coverage_status,
            activity_ids=activity_ids,
            reason=reason,
        )
        coverage.validate()
        result.append(coverage)
    returned = [item.domain_id for item in result]
    if set(returned) != mandatory_domains or len(returned) != len(set(returned)):
        raise LLMResponseError(
            "ClinicalAgent domain coverage must represent every specialty mandatory domain: "
            f"missing={sorted(mandatory_domains - set(returned))}, "
            f"extra={sorted(set(returned) - mandatory_domains)}"
        )
    known_ids = {activity.activity_id for activity in activities}
    if any(set(item.activity_ids) - known_ids for item in result):
        raise LLMResponseError(
            "ClinicalAgent domain coverage references unknown activity"
        )
    return result


def _domain_roots(value: str) -> set[str]:
    words = "".join(
        character.lower() if character.isalnum() else " " for character in str(value)
    ).split()
    ignored = {"and", "care", "clinical", "the"}
    return {word[:5] for word in words if len(word) >= 4 and word not in ignored}


def _normalised_activity_keys(
    proposals: list[JsonDict],
    agent_id: str,
) -> list[str]:
    """Return unique local keys, generating only missing technical identifiers."""

    explicit = [
        str(item.get("activity_key") or "").strip()
        for item in proposals
        if str(item.get("activity_key") or "").strip()
    ]
    if len(explicit) != len(set(explicit)):
        raise LLMResponseError(f"ClinicalAgent {agent_id} has duplicate activity keys")
    reserved = set(explicit)
    used: set[str] = set()
    result: list[str] = []
    for index, item in enumerate(proposals, start=1):
        key = str(item.get("activity_key") or "").strip()
        if not key:
            base = f"generated_activity_{index}"
            key = base
            suffix = 2
            while key in reserved or key in used:
                key = f"{base}_{suffix}"
                suffix += 1
        used.add(key)
        result.append(key)
    return result


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(f"ClinicalAgent missing required field: {field}")
    return value


def _strings(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if not isinstance(value, list):
        raise LLMResponseError(f"ClinicalAgent {field} must be an array")
    return [str(item).strip() for item in value if str(item).strip()]


def _dedupe(values) -> list[str]:
    return list(
        dict.fromkeys(str(item).strip() for item in values if str(item).strip())
    )
