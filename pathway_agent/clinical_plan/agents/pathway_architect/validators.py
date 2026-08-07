"""Validate and normalise ClinicalPathwayArchitect structure."""

from __future__ import annotations

from itertools import pairwise

from pathway_agent.clinical_plan.agents.pathway_architect.needs import (
    _required_strings,
    _required_text,
)
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    PATHWAY_DOMAIN_PACKS,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeed,
    CareNeedRequiredness,
    ClinicalPathwayFrame,
    PathwayDisposition,
    PathwayDomainAssessment,
    PathwayDomainStatus,
    PathwayPhase,
    PathwayRoute,
    PathwayRouteStatus,
    PathwayRouteType,
    TreatmentOption,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def _materialise_referenced_phases(
    phases: list[PathwayPhase],
    needs: list[CareNeed],
) -> list[str]:
    """Preserve exact need-to-phase references when the phase row was omitted."""

    known_phase_ids = {phase.phase_id for phase in phases}
    missing_phase_ids = list(
        dict.fromkeys(
            need.phase_id for need in needs if need.phase_id not in known_phase_ids
        )
    )
    fallback_sequence = max((phase.sequence for phase in phases), default=0) + 1
    for offset, phase_id in enumerate(missing_phase_ids):
        parts = phase_id.split("_")
        sequence_hint = (
            int(parts[1])
            if len(parts) > 1 and parts[0].casefold() == "phase" and parts[1].isdigit()
            else fallback_sequence + offset
        )
        phases.append(
            PathwayPhase(
                phase_id=phase_id,
                phase_name=phase_id.replace("_", " ").strip().title(),
                sequence=max(1, sequence_hint),
                entry_criteria=[],
                exit_criteria=[],
                timing="Timing requires clinician confirmation",
            )
        )
    return missing_phase_ids


def _normalise_need_dependencies(frame: ClinicalPathwayFrame) -> None:
    """Keep exact need-ID links and deterministically break model-created cycles."""

    known_need_ids = {need.need_id for need in frame.care_needs}
    unresolved: list[str] = []
    for need in frame.care_needs:
        retained: list[str] = []
        for dependency in need.dependencies:
            if dependency not in known_need_ids:
                unresolved.append(f"{need.need_id}->{dependency}")
            elif dependency not in retained:
                retained.append(dependency)
        need.dependencies = retained
    if unresolved:
        frame.clinician_review_items.append(
            "Parser removed unresolved care-need dependency labels; phase ordering "
            "remains authoritative: " + ", ".join(unresolved)
        )

    need_by_id = frame.care_need_by_id()
    phase_sequence = {phase.phase_id: phase.sequence for phase in frame.phases}
    need_order = {need.need_id: index for index, need in enumerate(frame.care_needs)}
    removed_cycles: list[str] = []
    while cycle := _need_dependency_cycle(frame):
        cycle_edges = list(pairwise(cycle))

        def order_delta(edge: tuple[str, str]) -> tuple[int, int, str, str]:
            source_id, dependency_id = edge
            source = need_by_id[source_id]
            dependency = need_by_id[dependency_id]
            return (
                phase_sequence.get(dependency.phase_id, 0)
                - phase_sequence.get(source.phase_id, 0),
                need_order[dependency_id] - need_order[source_id],
                source_id,
                dependency_id,
            )

        # Every directed cycle contains an edge pointing forward in a stable total
        # order. Prefer removing the strongest phase/order violation so genuine
        # prerequisite edges that point backwards are retained.
        source_id, dependency_id = max(cycle_edges, key=order_delta)
        need_by_id[source_id].dependencies.remove(dependency_id)
        removed_cycles.append(f"{source_id}->{dependency_id}")
    if removed_cycles:
        frame.clinician_review_items.append(
            "Parser removed cyclic care-need dependency edges; canonical phase and "
            "response ordering remain authoritative: " + ", ".join(removed_cycles)
        )


def _need_dependency_cycle(frame: ClinicalPathwayFrame) -> list[str]:
    graph = {need.need_id: need.dependencies for need in frame.care_needs}
    visited: set[str] = set()
    active: set[str] = set()
    trail: list[str] = []

    def visit(need_id: str) -> list[str]:
        if need_id in active:
            return [*trail[trail.index(need_id) :], need_id]
        if need_id in visited:
            return []
        active.add(need_id)
        trail.append(need_id)
        for dependency_id in graph.get(need_id, []):
            cycle = visit(dependency_id)
            if cycle:
                return cycle
        trail.pop()
        active.remove(need_id)
        visited.add(need_id)
        return []

    for need_id in graph:
        cycle = visit(need_id)
        if cycle:
            return cycle
    return []


def _normalise_required_need_activation(frame: ClinicalPathwayFrame) -> None:
    """Canonicalise the unambiguous required/active state combination."""

    normalised: list[str] = []
    for need in frame.care_needs:
        if (
            need.requiredness == CareNeedRequiredness.REQUIRED
            and need.activation_condition
        ):
            normalised.append(f"{need.need_id}: {need.activation_condition}")
            need.activation_condition = ""
    if normalised:
        frame.clinician_review_items.append(
            "Parser cleared activation_condition from required care needs because "
            "required denotes an active need; original text retained here: "
            + "; ".join(normalised)
        )


def _normalise_treatment_option_activation(frame: ClinicalPathwayFrame) -> None:
    """Keep option-specific work conditional until that option is selected."""

    active_statuses = {"active", "confirmed", "recommended", "selected"}
    option_by_id = {option.option_id: option for option in frame.treatment_options}
    normalised: list[str] = []
    for need in frame.care_needs:
        option = option_by_id.get(need.treatment_option_id)
        if (
            option is None
            or option.decision_status.strip().casefold() in active_statuses
            or need.requiredness != CareNeedRequiredness.REQUIRED
        ):
            continue
        need.requiredness = CareNeedRequiredness.CONDITIONAL
        need.activation_condition = option.indication_or_condition
        normalised.append(need.need_id)
    if normalised:
        frame.clinician_review_items.append(
            "Parser kept work for unselected treatment options conditional: "
            + ", ".join(normalised)
        )


def _normalise_domain_need_links(frame: ClinicalPathwayFrame) -> None:
    """Rebuild the reverse domain links from authoritative care-need domain IDs."""

    needs_by_domain: dict[str, list[str]] = {
        assessment.domain_id: [] for assessment in frame.pathway_domain_assessment
    }
    for need in frame.care_needs:
        for domain_id in need.domain_ids:
            if domain_id in needs_by_domain:
                needs_by_domain[domain_id].append(need.need_id)
    for assessment in frame.pathway_domain_assessment:
        assessment.care_need_ids = list(
            dict.fromkeys(needs_by_domain[assessment.domain_id])
        )


def _normalise_domain_statuses(frame: ClinicalPathwayFrame) -> None:
    """Synchronise domain status metadata with its authoritative linked needs."""

    need_by_id = frame.care_need_by_id()
    for assessment in frame.pathway_domain_assessment:
        linked_needs = [
            need_by_id[need_id]
            for need_id in assessment.care_need_ids
            if need_id in need_by_id
        ]
        if any(
            need.requiredness == CareNeedRequiredness.REQUIRED for need in linked_needs
        ):
            assessment.status = PathwayDomainStatus.INCLUDED
            assessment.activation_condition = ""
            continue
        conditional_needs = [
            need
            for need in linked_needs
            if need.requiredness == CareNeedRequiredness.CONDITIONAL
        ]
        if conditional_needs:
            assessment.status = PathwayDomainStatus.CONDITIONAL
            conditions = list(
                dict.fromkeys(
                    need.activation_condition
                    for need in conditional_needs
                    if need.activation_condition
                )
            )
            assessment.activation_condition = " OR ".join(conditions)
            continue
        if (
            assessment.status == PathwayDomainStatus.CONDITIONAL
            and not assessment.activation_condition
        ):
            assessment.status = PathwayDomainStatus.INFORMATION_MISSING
            assessment.evidence_or_reason += (
                " No linked conditional care need supplied an activation condition."
            )


def _materialise_referenced_pack_domains(frame: ClinicalPathwayFrame) -> None:
    """Repair a missing assessment when an explicit care need cites the domain.

    The model occasionally emits the clinically meaningful care need but omits the
    reverse domain-assessment row.  Rebuilding that row is a structural repair based
    on explicit model evidence; it does not infer a new need. Pathway packs define
    mandatory domains but are intentionally extensible, so a patient-supported
    rehabilitation or other additional domain is legal when an atomic care need
    explicitly references it. Pack domains with no care-need or assessment evidence
    still reach the correction flow.
    """

    assessed = {item.domain_id for item in frame.pathway_domain_assessment}
    needs_by_domain: dict[str, list[CareNeed]] = {}
    for need in frame.care_needs:
        for domain_id in need.domain_ids:
            if domain_id not in assessed:
                needs_by_domain.setdefault(domain_id, []).append(need)

    status_priority = {
        CareNeedRequiredness.REQUIRED: 0,
        CareNeedRequiredness.CONDITIONAL: 1,
        CareNeedRequiredness.COMPLETED: 2,
        CareNeedRequiredness.INFORMATION_MISSING: 3,
        CareNeedRequiredness.NOT_APPLICABLE: 4,
    }
    status_mapping = {
        CareNeedRequiredness.REQUIRED: PathwayDomainStatus.INCLUDED,
        CareNeedRequiredness.CONDITIONAL: PathwayDomainStatus.CONDITIONAL,
        CareNeedRequiredness.COMPLETED: PathwayDomainStatus.COMPLETED,
        CareNeedRequiredness.INFORMATION_MISSING: PathwayDomainStatus.INFORMATION_MISSING,
        CareNeedRequiredness.NOT_APPLICABLE: PathwayDomainStatus.NOT_APPLICABLE,
    }
    for domain_id, linked_needs in needs_by_domain.items():
        representative = min(
            linked_needs, key=lambda item: status_priority[item.requiredness]
        )
        status = status_mapping[representative.requiredness]
        frame.pathway_domain_assessment.append(
            PathwayDomainAssessment(
                domain_id=domain_id,
                status=status,
                evidence_or_reason=(
                    "Structurally materialised from explicit care need(s): "
                    + ", ".join(need.need_id for need in linked_needs)
                ),
                care_need_ids=[need.need_id for need in linked_needs],
                activation_condition=(
                    representative.activation_condition
                    if status == PathwayDomainStatus.CONDITIONAL
                    else ""
                ),
            )
        )

    represented = {
        assessment.domain_id for assessment in frame.pathway_domain_assessment
    }
    required_pack_domains: set[str] = set()
    for pack_id in [frame.primary_archetype, *frame.secondary_modules]:
        required_pack_domains.update(PATHWAY_DOMAIN_PACKS.get(pack_id, []))
    omitted_pack_domains = sorted(required_pack_domains - represented)
    for domain_id in omitted_pack_domains:
        frame.pathway_domain_assessment.append(
            PathwayDomainAssessment(
                domain_id=domain_id,
                status=PathwayDomainStatus.INFORMATION_MISSING,
                evidence_or_reason=(
                    "The activated pathway pack requires this domain, but the model "
                    "omitted its assessment; clinician confirmation is required."
                ),
                care_need_ids=[],
                activation_condition="",
            )
        )
    if omitted_pack_domains:
        frame.clinician_review_items.append(
            "Parser represented omitted mandatory pathway-pack domains as "
            "information_missing without inventing care needs: "
            + ", ".join(omitted_pack_domains)
        )


def _normalise_inactive_unlinked_options(frame: ClinicalPathwayFrame) -> None:
    """Remove non-executable option labels that have no option-specific care need.

    Active, recommended, confirmed or conditional options remain strict schema
    errors when their branch is missing. Only clearly non-selected/considered
    alternatives are moved to the clinician-review record, avoiding fabricated
    services or activities for an empty branch.
    """

    represented = {
        need.treatment_option_id
        for need in frame.care_needs
        if need.treatment_option_id != "option_common"
    }
    inactive_statuses = {
        "alternative",
        "considered",
        "deferred",
        "rejected",
        "not selected",
        "not_selected",
        "not recommended",
        "not_recommended",
        "not applicable",
        "not_applicable",
    }
    retained: list[TreatmentOption] = []
    moved: list[str] = []
    for option in frame.treatment_options:
        status = option.decision_status.strip().lower()
        if option.option_id == "option_common":
            moved.append(
                f"option_common ({option.option_name}; reserved shared-work scope, not a treatment option)"
            )
            continue
        if option.option_id not in represented and status in inactive_statuses:
            moved.append(
                f"{option.option_id} ({option.option_name}; {option.decision_status}; "
                f"{option.indication_or_condition})"
            )
            continue
        retained.append(option)
    frame.treatment_options = retained
    if moved:
        frame.clinician_review_items.append(
            "Parser kept unlinked, explicitly inactive treatment alternatives out "
            "of executable pathway branches: " + "; ".join(moved)
        )


def _parse_route(data: JsonDict) -> PathwayRoute:
    try:
        route_type = PathwayRouteType(_required_text(data, "route_type"))
        route_status = PathwayRouteStatus(_required_text(data, "route_status"))
        disposition = PathwayDisposition(_required_text(data, "disposition"))
    except ValueError as exc:
        raise LLMResponseError(
            "PathwayRoute contains an invalid controlled value"
        ) from exc
    activation_condition = str(data.get("activation_condition") or "").strip()
    if route_status == PathwayRouteStatus.ACTIVE:
        activation_condition = ""
    return PathwayRoute(
        route_id=_required_text(data, "route_id"),
        route_name=_required_text(data, "route_name"),
        route_type=route_type,
        route_status=route_status,
        activation_condition=activation_condition,
        disposition=disposition,
        treatment_option_id=_required_text(data, "treatment_option_id"),
        phase_ids=_required_strings(data.get("phase_ids"), "phase_ids"),
        care_need_ids=_required_strings(data.get("care_need_ids"), "care_need_ids"),
    )


def _derive_pathway_routes(
    *,
    options: list[TreatmentOption],
    phases: list[PathwayPhase],
    needs: list[CareNeed],
    care_context: str,
    primary_archetype: str,
) -> list[PathwayRoute]:
    executable_needs = [
        need
        for need in needs
        if need.requiredness
        in {CareNeedRequiredness.REQUIRED, CareNeedRequiredness.CONDITIONAL}
    ]
    if not options:
        route_type = _infer_route_type(
            f"{primary_archetype} {care_context}",
            primary_archetype=primary_archetype,
        )
        required_needs = [
            need
            for need in executable_needs
            if need.requiredness == CareNeedRequiredness.REQUIRED
        ]
        routes = []
        if required_needs:
            routes.append(
                PathwayRoute(
                    route_id="route_primary",
                    route_name=primary_archetype.replace("_", " ").title(),
                    route_type=route_type,
                    route_status=PathwayRouteStatus.ACTIVE,
                    activation_condition="",
                    disposition=_infer_disposition(route_type, care_context),
                    treatment_option_id="option_common",
                    phase_ids=[
                        phase.phase_id
                        for phase in phases
                        if any(
                            need.phase_id == phase.phase_id for need in required_needs
                        )
                    ],
                    care_need_ids=[need.need_id for need in required_needs],
                )
            )
        routes.extend(
            _derive_conditional_routes(
                needs=executable_needs,
                phases=phases,
                care_context=care_context,
                primary_archetype=primary_archetype,
                already_routed=set(),
            )
        )
        return routes

    routes: list[PathwayRoute] = []
    for index, option in enumerate(options, start=1):
        status_text = option.decision_status.strip().lower()
        if status_text in {"not applicable", "not_applicable"}:
            continue
        route_status = (
            PathwayRouteStatus.ACTIVE
            if status_text in {"active", "confirmed", "recommended", "selected"}
            else PathwayRouteStatus.CONDITIONAL
        )
        route_type = _infer_route_type(
            f"{option.option_name} {option.indication_or_condition}",
            primary_archetype=primary_archetype,
        )
        route_needs = [
            need
            for need in executable_needs
            if (
                need.treatment_option_id == "option_common"
                and need.requiredness == CareNeedRequiredness.REQUIRED
            )
            or (
                need.treatment_option_id == option.option_id
                and (
                    route_status == PathwayRouteStatus.CONDITIONAL
                    or need.requiredness == CareNeedRequiredness.REQUIRED
                )
            )
        ]
        routes.append(
            PathwayRoute(
                route_id=f"route_{option.option_id or index}",
                route_name=option.option_name,
                route_type=route_type,
                route_status=route_status,
                activation_condition=(
                    ""
                    if route_status == PathwayRouteStatus.ACTIVE
                    else option.indication_or_condition
                ),
                disposition=_infer_disposition(route_type, care_context),
                treatment_option_id=option.option_id,
                phase_ids=[
                    phase.phase_id
                    for phase in phases
                    if any(need.phase_id == phase.phase_id for need in route_needs)
                ],
                care_need_ids=[need.need_id for need in route_needs],
            )
        )
    routes.extend(
        _derive_conditional_routes(
            needs=executable_needs,
            phases=phases,
            care_context=care_context,
            primary_archetype=primary_archetype,
            already_routed={
                need_id for route in routes for need_id in route.care_need_ids
            },
        )
    )
    return routes


def _derive_conditional_routes(
    *,
    needs: list[CareNeed],
    phases: list[PathwayPhase],
    care_context: str,
    primary_archetype: str,
    already_routed: set[str],
) -> list[PathwayRoute]:
    groups: dict[tuple[str, str], list[CareNeed]] = {}
    for need in needs:
        if (
            need.requiredness != CareNeedRequiredness.CONDITIONAL
            or need.need_id in already_routed
        ):
            continue
        key = (need.treatment_option_id, need.activation_condition)
        groups.setdefault(key, []).append(need)
    result: list[PathwayRoute] = []
    for index, ((option_id, condition), grouped_needs) in enumerate(
        groups.items(), start=1
    ):
        route_text = " ".join(
            f"{need.capability_type} {need.clinical_intent}" for need in grouped_needs
        )
        route_type = _infer_route_type(
            route_text,
            primary_archetype=primary_archetype,
        )
        result.append(
            PathwayRoute(
                route_id=f"route_conditional_{index}",
                route_name=f"Conditional {grouped_needs[0].capability_type}",
                route_type=route_type,
                route_status=PathwayRouteStatus.CONDITIONAL,
                activation_condition=condition,
                disposition=_infer_disposition(route_type, care_context),
                treatment_option_id=option_id,
                phase_ids=[
                    phase.phase_id
                    for phase in phases
                    if any(need.phase_id == phase.phase_id for need in grouped_needs)
                ],
                care_need_ids=[need.need_id for need in grouped_needs],
            )
        )
    return result


def _infer_route_type(text: str, *, primary_archetype: str) -> PathwayRouteType:
    lowered = text.lower()
    rules = (
        (
            ("conservative", "non-operative", "nonoperative"),
            PathwayRouteType.NON_OPERATIVE_TREATMENT,
        ),
        (("surg", "operat"), PathwayRouteType.OPERATIVE),
        (("critical", "intensive care"), PathwayRouteType.CRITICAL_CARE),
        (("rehab", "therapy"), PathwayRouteType.REHABILITATION),
        (("palliative", "supportive"), PathwayRouteType.SUPPORTIVE_CARE),
        (
            ("follow-up", "follow up", "review clinic"),
            PathwayRouteType.SCHEDULED_FOLLOW_UP,
        ),
        (("discharge", "home"), PathwayRouteType.DISCHARGE_HOME),
        (("observ", "diagnostic", "imaging"), PathwayRouteType.DIAGNOSTIC_OBSERVATION),
        (("admit", "inpatient", "ward"), PathwayRouteType.INPATIENT_CARE),
    )
    for terms, route_type in rules:
        if any(term in lowered for term in terms):
            return route_type
    archetype_default = {
        "critical_care": PathwayRouteType.CRITICAL_CARE,
        "diagnostic_observation": PathwayRouteType.DIAGNOSTIC_OBSERVATION,
        "rehabilitation": PathwayRouteType.REHABILITATION,
        "discharge_transition": PathwayRouteType.DISCHARGE_HOME,
        "palliative_supportive": PathwayRouteType.SUPPORTIVE_CARE,
    }
    return archetype_default.get(primary_archetype, PathwayRouteType.OTHER)


def _infer_disposition(
    route_type: PathwayRouteType,
    care_context: str,
) -> PathwayDisposition:
    mapping = {
        PathwayRouteType.OPERATIVE: PathwayDisposition.ADMIT_INPATIENT,
        PathwayRouteType.INPATIENT_CARE: PathwayDisposition.ADMIT_INPATIENT,
        PathwayRouteType.DIAGNOSTIC_OBSERVATION: PathwayDisposition.OBSERVE,
        PathwayRouteType.SCHEDULED_FOLLOW_UP: PathwayDisposition.OUTPATIENT_FOLLOW_UP,
        PathwayRouteType.DISCHARGE_HOME: PathwayDisposition.DISCHARGE_HOME,
        PathwayRouteType.CRITICAL_CARE: PathwayDisposition.CRITICAL_CARE,
    }
    if route_type in mapping:
        return mapping[route_type]
    lowered = care_context.lower()
    if "inpatient" in lowered or "emergency" in lowered:
        return PathwayDisposition.ADMIT_INPATIENT
    if "ambulatory" in lowered or "outpatient" in lowered:
        return PathwayDisposition.OUTPATIENT_FOLLOW_UP
    return PathwayDisposition.NOT_APPLICABLE


def _synchronise_pathway_routes(frame: ClinicalPathwayFrame) -> None:
    """Keep route references consistent after structural normalisation."""

    allowed_options = {option.option_id for option in frame.treatment_options}
    frame.pathway_routes = [
        route
        for route in frame.pathway_routes
        if route.treatment_option_id == "option_common"
        or route.treatment_option_id in allowed_options
    ]
    executable = {need.need_id: need for need in frame.active_service_needs()}
    phases_by_sequence = {phase.phase_id: phase.sequence for phase in frame.phases}

    def synchronise_memberships() -> None:
        """Make route membership an exact projection of its branch contract."""

        retained: list[PathwayRoute] = []
        for route in frame.pathway_routes:
            route.care_need_ids = [
                need.need_id
                for need in executable.values()
                if (
                    route.route_status == PathwayRouteStatus.ACTIVE
                    and need.requiredness == CareNeedRequiredness.REQUIRED
                    and need.treatment_option_id
                    in {"option_common", route.treatment_option_id}
                )
                or (
                    route.route_status == PathwayRouteStatus.CONDITIONAL
                    and need.requiredness == CareNeedRequiredness.CONDITIONAL
                    and need.activation_condition == route.activation_condition
                    and need.treatment_option_id
                    in {"option_common", route.treatment_option_id}
                )
            ]
            if not route.care_need_ids:
                continue
            route.phase_ids = sorted(
                {executable[need_id].phase_id for need_id in route.care_need_ids},
                key=lambda phase_id: phases_by_sequence.get(
                    phase_id, len(phases_by_sequence) + 1
                ),
            )
            retained.append(route)
        frame.pathway_routes = retained

    synchronise_memberships()
    routed_options = {
        route.treatment_option_id
        for route in frame.pathway_routes
        if route.treatment_option_id != "option_common"
    }
    missing_options = [
        option
        for option in frame.treatment_options
        if option.option_id not in routed_options
    ]
    if missing_options:
        frame.pathway_routes.extend(
            _derive_pathway_routes(
                options=missing_options,
                phases=frame.phases,
                needs=frame.care_needs,
                care_context=frame.care_context,
                primary_archetype=frame.primary_archetype,
            )
        )
        synchronise_memberships()
    if not frame.pathway_routes:
        frame.pathway_routes = _derive_pathway_routes(
            options=[],
            phases=frame.phases,
            needs=frame.care_needs,
            care_context=frame.care_context,
            primary_archetype=frame.primary_archetype,
        )
        synchronise_memberships()

    for route in frame.pathway_routes:
        phase_ids = {executable[need_id].phase_id for need_id in route.care_need_ids}
        route.phase_ids = sorted(
            phase_ids,
            key=lambda phase_id: phases_by_sequence.get(
                phase_id, len(phases_by_sequence) + 1
            ),
        )
    routed_need_ids = {
        need_id for route in frame.pathway_routes for need_id in route.care_need_ids
    }
    missing_conditional_routes = _derive_conditional_routes(
        needs=list(executable.values()),
        phases=frame.phases,
        care_context=frame.care_context,
        primary_archetype=frame.primary_archetype,
        already_routed=routed_need_ids,
    )
    frame.pathway_routes.extend(missing_conditional_routes)
    routed_need_ids.update(
        need_id
        for route in missing_conditional_routes
        for need_id in route.care_need_ids
    )
    unrouted_required = [
        need
        for need in executable.values()
        if need.requiredness == CareNeedRequiredness.REQUIRED
        and need.need_id not in routed_need_ids
    ]
    for need in unrouted_required:
        candidates = [
            route
            for route in frame.pathway_routes
            if route.route_status == PathwayRouteStatus.ACTIVE
            and route.treatment_option_id in {"option_common", need.treatment_option_id}
        ]
        if not candidates:
            candidates = [
                route
                for route in frame.pathway_routes
                if route.route_status == PathwayRouteStatus.ACTIVE
            ]
        if candidates:
            candidates[0].care_need_ids.append(need.need_id)
            continue
        route_type = _infer_route_type(
            f"{frame.primary_archetype} {need.capability_type}",
            primary_archetype=frame.primary_archetype,
        )
        frame.pathway_routes.append(
            PathwayRoute(
                route_id="route_active_shared",
                route_name="Active shared care",
                route_type=route_type,
                route_status=PathwayRouteStatus.ACTIVE,
                activation_condition="",
                disposition=_infer_disposition(route_type, frame.care_context),
                treatment_option_id="option_common",
                phase_ids=[need.phase_id],
                care_need_ids=[need.need_id],
            )
        )
    for route in frame.pathway_routes:
        route.care_need_ids = list(dict.fromkeys(route.care_need_ids))
        route.phase_ids = sorted(
            {
                executable[need_id].phase_id
                for need_id in route.care_need_ids
                if need_id in executable
            },
            key=lambda phase_id: phases_by_sequence.get(
                phase_id, len(phases_by_sequence) + 1
            ),
        )


def _normalise_duplicate_pathway_route_ids(frame: ClinicalPathwayFrame) -> None:
    """Canonicalise duplicate technical IDs without changing route semantics.

    Routes are parsed before any downstream object can reference their IDs.  A
    model correction can therefore safely retain every distinct route while the
    parser assigns a unique suffix to copied IDs.  Membership, option, condition,
    disposition and clinical content remain unchanged.
    """

    used_ids: set[str] = set()
    renamed: list[str] = []
    for route in frame.pathway_routes:
        original_id = route.route_id
        if original_id not in used_ids:
            used_ids.add(original_id)
            continue
        suffix = 2
        candidate_id = f"{original_id}_{suffix}"
        while candidate_id in used_ids:
            suffix += 1
            candidate_id = f"{original_id}_{suffix}"
        route.route_id = candidate_id
        used_ids.add(candidate_id)
        renamed.append(f"{original_id} -> {candidate_id}")
    if renamed:
        frame.clinician_review_items.append(
            "Parser assigned unique technical IDs to duplicated pathway routes; "
            "route clinical semantics and membership were preserved: "
            + "; ".join(renamed)
        )
