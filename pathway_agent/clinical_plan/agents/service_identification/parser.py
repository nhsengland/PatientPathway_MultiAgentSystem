"""Parse and normalise ServiceIdentification responses."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from pathway_agent.clinical_plan.domain.pathway.policy import (
    eligible_service_candidates,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeedRequiredness,
    ClinicalPathwayFrame,
)
from pathway_agent.clinical_plan.domain.services.schemas import (
    AgentAssignment,
    SelectedService,
    ServiceInvolvementStatus,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def _merge_non_regressive_service_correction(
    previous: JsonDict,
    corrected: JsonDict,
    *,
    active_need_ids: set[str],
    catalog_by_id: dict[str, JsonDict],
) -> JsonDict:
    """Retain valid prior services and ownership omitted by a correction rewrite.

    A correction response can repair one missing care-need owner while dropping a
    different ownership or an entire service row that was present in the first
    response. For an active need with no valid owner at all in the correction,
    preserve only prior registry-valid contributors. Reuse an exact or canonical-
    equivalent corrected service when possible; otherwise retain the prior service
    with only the regressed needs. The regular parser still validates all fields and
    deterministically enforces one accountable owner afterwards.
    """

    previous_services = previous.get("selected_services")
    corrected_services = corrected.get("selected_services")
    if not _raw_service_rows(previous_services) or not _raw_service_rows(
        corrected_services
    ):
        return corrected

    previous_contributors = _raw_need_contributors(previous_services)
    corrected_contributors = _raw_need_contributors(corrected_services)
    regressed_need_ids = {
        need_id
        for need_id in active_need_ids
        if previous_contributors.get(need_id)
        and not corrected_contributors.get(need_id)
    }
    if not regressed_need_ids:
        return corrected

    merged = deepcopy(corrected)
    merged_services = merged["selected_services"]
    restored: list[str] = []
    for need_id in sorted(regressed_need_ids):
        for candidate_id, agent_id, prior_assignment in previous_contributors[need_id]:
            prior_catalog_item = catalog_by_id.get(candidate_id)
            if prior_catalog_item is None or agent_id not in {
                str(item) for item in prior_catalog_item.get("mapped_agent_ids", [])
            }:
                continue
            prior_service = next(
                (
                    item
                    for item in previous_services
                    if str(item.get("candidate_id") or "").strip() == candidate_id
                ),
                None,
            )
            if prior_service is None:
                continue

            service = _raw_equivalent_service(
                merged_services,
                candidate_id=candidate_id,
                catalog_by_id=catalog_by_id,
            )
            if service is None:
                retained_need_ids = regressed_need_ids.intersection(
                    _raw_string_list(prior_service.get("covers_need_ids"))
                )
                retained_service = _raw_service_for_needs(
                    prior_service,
                    retained_need_ids=retained_need_ids,
                    mapped_agent_ids={
                        str(item)
                        for item in prior_catalog_item.get("mapped_agent_ids", [])
                    },
                )
                if retained_service is None:
                    continue
                merged_services.append(retained_service)
                service = retained_service

            covers_need_ids = service.get("covers_need_ids")
            if not isinstance(covers_need_ids, list):
                continue
            if need_id not in _raw_string_list(covers_need_ids):
                covers_need_ids.append(need_id)
            assignments = service.get("agent_assignments")
            if not isinstance(assignments, list) or any(
                not isinstance(item, dict) for item in assignments
            ):
                continue
            target_candidate_id = str(service.get("candidate_id") or "").strip()
            target_catalog_item = catalog_by_id.get(target_candidate_id, {})
            target_mapped_agents = {
                str(item) for item in target_catalog_item.get("mapped_agent_ids", [])
            }
            assignment = next(
                (
                    item
                    for item in assignments
                    if str(item.get("agent_id") or "").strip() == agent_id
                    and agent_id in target_mapped_agents
                ),
                None,
            )
            if assignment is None:
                assignment = next(
                    (
                        item
                        for item in assignments
                        if str(item.get("agent_id") or "").strip()
                        in target_mapped_agents
                    ),
                    None,
                )
            if assignment is None and target_candidate_id == candidate_id:
                assignment = deepcopy(prior_assignment)
                assignment["owned_need_ids"] = []
                assignment["accountable_need_ids"] = []
                assignments.append(assignment)
            if assignment is None:
                continue
            owned_need_ids = assignment.get("owned_need_ids")
            if not isinstance(owned_need_ids, list):
                continue
            if need_id not in _raw_string_list(owned_need_ids):
                owned_need_ids.append(need_id)
            prior_accountable = _raw_string_list(
                prior_assignment.get("accountable_need_ids")
            )
            accountable_need_ids = assignment.get("accountable_need_ids")
            if need_id in prior_accountable and (
                accountable_need_ids is None or isinstance(accountable_need_ids, list)
            ):
                if accountable_need_ids is None:
                    accountable_need_ids = []
                    assignment["accountable_need_ids"] = accountable_need_ids
                if need_id not in _raw_string_list(accountable_need_ids):
                    accountable_need_ids.append(need_id)
            restored.append(
                f"{need_id}->{str(service.get('candidate_id') or '').strip()}"
                f"/{str(assignment.get('agent_id') or '').strip()}"
            )

    if not restored:
        return corrected
    review_items = merged.get("clinician_review_items")
    if review_items is None:
        review_items = []
        merged["clinician_review_items"] = review_items
    if isinstance(review_items, list):
        review_items.append(
            "Parser preserved non-regressive care-need ownership and service "
            "coverage from the initial response after the complete correction "
            "omitted it: " + ", ".join(dict.fromkeys(restored))
        )
    return merged


def _raw_equivalent_service(
    services: list[JsonDict],
    *,
    candidate_id: str,
    catalog_by_id: dict[str, JsonDict],
) -> JsonDict | None:
    exact = next(
        (
            item
            for item in services
            if str(item.get("candidate_id") or "").strip() == candidate_id
        ),
        None,
    )
    if exact is not None:
        return exact
    catalog_item = catalog_by_id.get(candidate_id)
    if catalog_item is None:
        return None
    capability_key = str(catalog_item.get("canonical_capability_key") or candidate_id)
    return next(
        (
            item
            for item in services
            if str(
                catalog_by_id.get(str(item.get("candidate_id") or "").strip(), {}).get(
                    "canonical_capability_key"
                )
                or ""
            )
            == capability_key
        ),
        None,
    )


def _raw_service_for_needs(
    service: JsonDict,
    *,
    retained_need_ids: set[str],
    mapped_agent_ids: set[str],
) -> JsonDict | None:
    retained = deepcopy(service)
    retained["covers_need_ids"] = [
        need_id
        for need_id in _raw_string_list(service.get("covers_need_ids"))
        if need_id in retained_need_ids
    ]
    assignments = service.get("agent_assignments")
    if not retained["covers_need_ids"] or not isinstance(assignments, list):
        return None
    retained_assignments: list[JsonDict] = []
    for assignment in assignments:
        if not isinstance(assignment, dict):
            continue
        agent_id = str(assignment.get("agent_id") or "").strip()
        owned_need_ids = [
            need_id
            for need_id in _raw_string_list(assignment.get("owned_need_ids"))
            if need_id in retained_need_ids
        ]
        if agent_id not in mapped_agent_ids or not owned_need_ids:
            continue
        retained_assignment = deepcopy(assignment)
        retained_assignment["owned_need_ids"] = owned_need_ids
        retained_assignment["accountable_need_ids"] = [
            need_id
            for need_id in _raw_string_list(assignment.get("accountable_need_ids"))
            if need_id in owned_need_ids
        ]
        retained_assignments.append(retained_assignment)
    if not retained_assignments:
        return None
    retained["agent_assignments"] = retained_assignments
    return retained


def _raw_service_rows(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, dict) for item in value)
    )


def _raw_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _raw_need_contributors(
    services: Any,
) -> dict[str, list[tuple[str, str, JsonDict]]]:
    result: dict[str, list[tuple[str, str, JsonDict]]] = {}
    if not _raw_service_rows(services):
        return result
    for service in services:
        candidate_id = str(service.get("candidate_id") or "").strip()
        covered_need_ids = set(_raw_string_list(service.get("covers_need_ids")))
        assignments = service.get("agent_assignments")
        if not candidate_id or not isinstance(assignments, list):
            continue
        for assignment in assignments:
            if not isinstance(assignment, dict):
                continue
            agent_id = str(assignment.get("agent_id") or "").strip()
            if not agent_id:
                continue
            for need_id in _raw_string_list(assignment.get("owned_need_ids")):
                if need_id not in covered_need_ids:
                    continue
                result.setdefault(need_id, []).append(
                    (candidate_id, agent_id, assignment)
                )
    return result


def _normalise_accountable_assignments(
    services: list[SelectedService],
    pathway_frame: ClinicalPathwayFrame,
    registry: ClinicalRegistry,
    catalog_by_id: dict[str, JsonDict],
    clinician_review_items: list[str],
) -> None:
    """Ensure one accountable owner while retaining legitimate contributors.

    Service models commonly assign a shared postoperative or transition need to
    both the medical/surgical and nursing services.  Both agents still receive
    the need and may contribute profession-specific activities.  Accountability
    is canonicalised separately using an explicit model choice when valid, then
    the Architect owner type and registry role metadata as the deterministic
    fallback.
    """

    need_by_id = pathway_frame.care_need_by_id()
    normalised: list[str] = []
    for need_id in {
        covered_need_id
        for service in services
        for covered_need_id in service.covers_need_ids
    }:
        need = need_by_id[need_id]
        candidates: list[tuple[SelectedService, AgentAssignment]] = [
            (service, assignment)
            for service in services
            for assignment in service.agent_assignments
            if need_id in assignment.owned_need_ids
        ]
        if not candidates:
            continue
        for _, assignment in candidates:
            unknown = set(assignment.accountable_need_ids) - set(
                assignment.owned_need_ids
            )
            if unknown:
                raise LLMResponseError(
                    f"Agent {assignment.agent_id} has accountable needs outside "
                    f"owned_need_ids: {sorted(unknown)}"
                )
        declared = [
            pair for pair in candidates if need_id in pair[1].accountable_need_ids
        ]
        eligible_candidate_ids: set[str] = set()
        if need.requires_distinct_service:
            eligible, _ = eligible_service_candidates(
                catalog_by_id.values(),
                need.accountable_owner_type,
            )
            eligible_candidate_ids = {str(item["candidate_id"]) for item in eligible}
        eligible_candidates = [
            pair
            for pair in candidates
            if not eligible_candidate_ids
            or pair[0].candidate_id in eligible_candidate_ids
        ]
        declared_is_eligible = len(declared) == 1 and declared[0] in eligible_candidates
        if declared_is_eligible:
            chosen = declared[0]
        else:
            owner_roots = _word_roots(need.accountable_owner_type)
            role_rank = {"lead": 0, "core": 1, "supporting": 2}

            def rank(
                pair: tuple[SelectedService, AgentAssignment],
                *,
                owner_roots: set[str] = owner_roots,
                role_rank: dict[str, int] = role_rank,
            ) -> tuple[int, int, str]:
                service, assignment = pair
                definition = registry.require_agent(assignment.agent_id)
                agent_text = " ".join(
                    [
                        definition.display_name,
                        definition.clinical_role,
                        definition.specialty,
                        *definition.capabilities,
                        service.service_name,
                    ]
                )
                owner_score = len(owner_roots.intersection(_word_roots(agent_text)))
                return (
                    -owner_score,
                    role_rank[assignment.team_role],
                    assignment.agent_id,
                )

            chosen = min(eligible_candidates or candidates, key=rank)
            normalised.append(f"{need_id}->{chosen[1].agent_id}")
        for _, assignment in candidates:
            assignment.accountable_need_ids = [
                item for item in assignment.accountable_need_ids if item != need_id
            ]
        if need_id not in chosen[1].accountable_need_ids:
            chosen[1].accountable_need_ids.append(need_id)
    if normalised:
        clinician_review_items.append(
            "Parser resolved single accountable agents from Architect owner types and "
            "registry roles while retaining other professional contributors: "
            + ", ".join(sorted(normalised))
        )


def _normalise_case_lead_assignment(
    services: list[SelectedService],
    pathway_frame: ClinicalPathwayFrame,
    clinician_review_items: list[str],
) -> None:
    """Canonicalise team routing to one lead without changing service coverage."""

    assignments = [
        (service, assignment)
        for service in services
        for assignment in service.agent_assignments
    ]
    lead_agent_ids = {
        assignment.agent_id
        for _, assignment in assignments
        if assignment.team_role == "lead"
    }
    if len(lead_agent_ids) == 1:
        return

    primary_domains = {
        "undifferentiated_emergency": [
            "immediate_threats",
            "time_critical_treatment",
            "disposition_decision",
        ],
        "emergency_surgical": ["treatment_options", "procedure_delivery"],
        "acute_medical": ["acute_treatment_delivery"],
        "critical_care": ["organ_support"],
        "diagnostic_observation": ["result_interpretation", "decision_thresholds"],
        "ambulatory_treatment": ["treatment_delivery"],
        "rehabilitation": ["therapy_delivery"],
        "discharge_transition": ["readiness"],
        "palliative_supportive": ["goals_preferences", "symptom_control"],
    }.get(pathway_frame.primary_archetype, [])
    need_by_id = pathway_frame.care_need_by_id()
    priority_rank = {"critical": 0, "urgent": 1, "routine": 2}

    def rank(
        pair: tuple[SelectedService, AgentAssignment],
    ) -> tuple[int, int, int, str]:
        service, assignment = pair
        accountable_needs = [
            need_by_id[need_id]
            for need_id in assignment.accountable_need_ids
            if need_id in need_by_id
        ]
        primary_count = sum(
            bool(set(need.domain_ids).intersection(primary_domains))
            for need in accountable_needs
        )
        required_count = sum(
            need.requiredness == CareNeedRequiredness.REQUIRED
            for need in accountable_needs
        )
        return (
            -primary_count,
            -required_count,
            priority_rank[service.priority],
            assignment.agent_id,
        )

    chosen_service, chosen_assignment = min(assignments, key=rank)
    for _, assignment in assignments:
        if assignment.team_role == "lead":
            assignment.team_role = "core"
    chosen_assignment.team_role = "lead"
    clinician_review_items.append(
        "Parser canonicalised the single case lead from the primary pathway domain, "
        "accountable required needs and service priority: "
        f"{chosen_assignment.agent_id} via {chosen_service.candidate_id}."
    )


def _derived_service_involvement(
    covers_need_ids: list[str],
    pathway_frame: ClinicalPathwayFrame,
) -> tuple[ServiceInvolvementStatus, str]:
    """Derive service activation from the care needs instead of trusting LLM wording."""

    need_by_id = pathway_frame.care_need_by_id()
    covered_needs = [
        need_by_id[need_id] for need_id in covers_need_ids if need_id in need_by_id
    ]
    if any(
        need.requiredness == CareNeedRequiredness.REQUIRED for need in covered_needs
    ):
        return ServiceInvolvementStatus.REQUIRED, ""

    conditions = {
        need.activation_condition
        for need in covered_needs
        if need.requiredness == CareNeedRequiredness.CONDITIONAL
    }
    if conditions:
        return (
            ServiceInvolvementStatus.CONDITIONAL,
            _service_activation_condition(conditions),
        )

    # Unknown or inactive need IDs are rejected by the subsequent coverage filter.
    # A valid enum is still required to construct the intermediate service object.
    return ServiceInvolvementStatus.REQUIRED, ""


def _required_text(data: JsonDict, field: str) -> str:
    value = str(data.get(field) or "").strip()
    if not value:
        raise LLMResponseError(
            f"ServiceIdentificationAgent missing required field: {field}"
        )
    return value


def _priority(data: JsonDict, field: str) -> str:
    """Canonicalise an explicit leading priority label from an LLM field."""

    raw = _required_text(data, field).lower()
    value = raw.split(maxsplit=1)[0].rstrip(":,.;-—")
    if value not in {"critical", "urgent", "routine"}:
        raise LLMResponseError(
            f"ServiceIdentificationAgent {field} must start with critical, urgent, or routine"
        )
    return value


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise LLMResponseError(f"ServiceIdentificationAgent {field} must be an array")
    return _dedupe(str(item).strip() for item in value if str(item).strip())


def _optional_strings(value: Any, field: str) -> list[str]:
    """Normalise optional prose metadata without relaxing clinical structures."""

    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    return _strings(value, field)


def _required_strings(value: Any, field: str) -> list[str]:
    result = _strings(value, field)
    if not result:
        raise LLMResponseError(f"ServiceIdentificationAgent {field} must not be empty")
    return result


def _merge_exact_candidate_entries(value: list[Any]) -> list[Any]:
    """Canonicalise repeated rows for one exact code without changing code choice."""

    merged: list[Any] = []
    by_candidate: dict[str, JsonDict] = {}
    for item in value:
        if not isinstance(item, dict):
            merged.append(item)
            continue
        candidate_id = str(item.get("candidate_id") or "").strip()
        previous = by_candidate.get(candidate_id)
        if previous is None or not candidate_id:
            copied = dict(item)
            by_candidate[candidate_id] = copied
            merged.append(copied)
            continue
        statuses = {
            str(previous.get("involvement_status") or "").strip().lower(),
            str(item.get("involvement_status") or "").strip().lower(),
        }
        if not statuses <= {"required", "conditional"}:
            raise LLMResponseError(
                f"Repeated service {candidate_id} has invalid involvement_status"
            )
        if "required" in statuses:
            # One service may own a required need and a conditional need. Its
            # overall involvement is required; the conditional trigger remains
            # authoritative on the care need and downstream activity.
            previous["involvement_status"] = "required"
            previous["activation_condition"] = ""
        else:
            previous_condition = str(previous.get("activation_condition") or "").strip()
            item_condition = str(item.get("activation_condition") or "").strip()
            if previous_condition != item_condition:
                previous["activation_condition"] = _service_activation_condition(
                    [previous_condition, item_condition]
                )
        priority_rank = {"routine": 1, "urgent": 2, "critical": 3}
        priorities = [
            str(previous.get("priority") or "").strip().lower(),
            str(item.get("priority") or "").strip().lower(),
        ]
        if any(priority not in priority_rank for priority in priorities):
            raise LLMResponseError(
                f"Repeated service {candidate_id} has invalid priority"
            )
        previous["priority"] = max(
            priorities,
            key=lambda priority: priority_rank[priority],
        )
        for field in ("covers_need_ids", "care_phases"):
            earlier = previous.get(field)
            later = item.get(field)
            if not isinstance(earlier, list) or not isinstance(later, list):
                raise LLMResponseError(
                    f"Repeated service {candidate_id} requires array field {field}"
                )
            previous[field] = list(
                dict.fromkeys(
                    str(entry).strip()
                    for entry in [*earlier, *later]
                    if str(entry).strip()
                )
            )
        earlier_assignments = previous.get("agent_assignments")
        later_assignments = item.get("agent_assignments")
        if not isinstance(earlier_assignments, list) or not isinstance(
            later_assignments, list
        ):
            raise LLMResponseError(
                f"Repeated service {candidate_id} requires agent_assignments arrays"
            )
        combined_assignments: dict[str, JsonDict] = {}
        role_rank = {"lead": 0, "core": 1, "supporting": 2}
        for assignment in [*earlier_assignments, *later_assignments]:
            if not isinstance(assignment, dict):
                raise LLMResponseError(
                    f"Repeated service {candidate_id} has invalid agent assignment"
                )
            agent_id = str(assignment.get("agent_id") or "").strip()
            existing = combined_assignments.get(agent_id)
            if existing is None:
                combined_assignments[agent_id] = dict(assignment)
                continue
            existing["owned_need_ids"] = list(
                dict.fromkeys(
                    [
                        *existing.get("owned_need_ids", []),
                        *assignment.get("owned_need_ids", []),
                    ]
                )
            )
            existing["accountable_need_ids"] = list(
                dict.fromkeys(
                    [
                        *existing.get("accountable_need_ids", []),
                        *assignment.get("accountable_need_ids", []),
                    ]
                )
            )
            roles = [
                str(existing.get("team_role") or "").lower(),
                str(assignment.get("team_role") or "").lower(),
            ]
            if any(role not in role_rank for role in roles):
                raise LLMResponseError(
                    f"Repeated service {candidate_id} has invalid team role"
                )
            existing["team_role"] = min(roles, key=lambda role: role_rank[role])
            existing["responsibility"] = " | ".join(
                dict.fromkeys(
                    text
                    for text in [
                        str(existing.get("responsibility") or "").strip(),
                        str(assignment.get("responsibility") or "").strip(),
                    ]
                    if text
                )
            )
        previous["agent_assignments"] = list(combined_assignments.values())
        for field in (
            "pathway_role",
            "planned_responsibility",
            "trigger_evidence",
            "clinical_reason",
            "severity",
        ):
            texts = [
                str(previous.get(field) or "").strip(),
                str(item.get(field) or "").strip(),
            ]
            previous[field] = " | ".join(dict.fromkeys(text for text in texts if text))
    return merged


def _filter_services_for_active_needs(
    services: list[SelectedService],
    *,
    known_need_ids: set[str],
    active_need_ids: set[str],
) -> tuple[list[SelectedService], list[str]]:
    """Reject unknown need references and remove inactive-only service rows."""

    kept: list[SelectedService] = []
    discarded: list[str] = []
    for service in services:
        unknown = set(service.covers_need_ids) - known_need_ids
        if unknown:
            raise LLMResponseError(
                "ServiceIdentificationAgent references unknown care need(s): "
                f"{sorted(unknown)}"
            )
        if active_need_ids.intersection(service.covers_need_ids):
            kept.append(service)
        else:
            discarded.append(service.candidate_id)
    return kept, discarded


def _normalise_service_involvement(
    services: list[SelectedService],
    pathway_frame: ClinicalPathwayFrame,
) -> None:
    need_by_id = pathway_frame.care_need_by_id()
    for service in services:
        covered_needs = [need_by_id[need_id] for need_id in service.covers_need_ids]
        if any(
            need.requiredness == CareNeedRequiredness.REQUIRED for need in covered_needs
        ):
            service.involvement_status = ServiceInvolvementStatus.REQUIRED
            service.activation_condition = ""
            continue
        conditions = {
            need.activation_condition
            for need in covered_needs
            if need.requiredness == CareNeedRequiredness.CONDITIONAL
        }
        if conditions:
            service.involvement_status = ServiceInvolvementStatus.CONDITIONAL
            service.activation_condition = _service_activation_condition(conditions)


def _service_activation_condition(conditions) -> str:
    """Represent service-level OR while preserving care-need-specific triggers."""

    unique = sorted(
        {str(condition).strip() for condition in conditions if str(condition).strip()}
    )
    if len(unique) == 1:
        return unique[0]
    if not unique:
        return ""
    return "Activate when any covered care-need trigger is met: " + " OR ".join(
        f"({condition})" for condition in unique
    )


def _word_roots(value: str) -> set[str]:
    words = "".join(
        character.lower() if character.isalnum() else " " for character in value
    ).split()
    ignored = {"and", "care", "clinical", "medicine", "professional", "service", "the"}
    return {word[:4] for word in words if len(word) >= 4 and word not in ignored}


def _dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result
