"""Parse a ClinicalPathwayArchitect response into a pathway frame."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents.pathway_architect.needs import (
    _object_list,
    _parse_domain_assessment,
    _parse_need,
    _positive_int,
    _required_text,
    _strings,
    _validate_activity_lifecycle_stages,
    _validate_catalog_owner_activity_contracts,
    _validate_domain_pack_coverage,
)
from pathway_agent.clinical_plan.agents.pathway_architect.prompt import (
    PATHWAY_DOMAIN_PACKS,
    PATHWAY_PACK_VERSION,
)
from pathway_agent.clinical_plan.agents.pathway_architect.validators import (
    _derive_pathway_routes,
    _materialise_referenced_pack_domains,
    _materialise_referenced_phases,
    _normalise_domain_need_links,
    _normalise_domain_statuses,
    _normalise_duplicate_pathway_route_ids,
    _normalise_inactive_unlinked_options,
    _normalise_need_dependencies,
    _normalise_required_need_activation,
    _normalise_treatment_option_activation,
    _parse_route,
    _synchronise_pathway_routes,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    require_semantic_validation,
    validate_pathway_frame_semantics,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    ClinicalPathwayFrame,
    PathwayPhase,
    TreatmentOption,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def _parse_frame(
    case_id: str,
    data: JsonDict,
    protocol_context: list[JsonDict],
    *,
    service_activity_contracts: dict[str, set[str]],
) -> ClinicalPathwayFrame:
    primary_archetype = _required_text(data, "primary_archetype")
    secondary_modules = _strings(data.get("secondary_modules"), "secondary_modules")
    unknown_packs = {
        primary_archetype,
        *secondary_modules,
    } - set(PATHWAY_DOMAIN_PACKS)
    if unknown_packs:
        raise LLMResponseError(
            f"ClinicalPathwayArchitectAgent returned unknown pathway packs: {sorted(unknown_packs)}"
        )
    options = _object_list(data.get("treatment_options"), "treatment_options")
    phases = _object_list(data.get("phases"), "phases")
    needs = _object_list(data.get("care_needs"), "care_needs")
    parsed_phases = [
        PathwayPhase(
            phase_id=_required_text(item, "phase_id"),
            phase_name=_required_text(item, "phase_name"),
            sequence=_positive_int(item, "sequence"),
            entry_criteria=_strings(item.get("entry_criteria"), "entry_criteria"),
            exit_criteria=_strings(item.get("exit_criteria"), "exit_criteria"),
            timing=_required_text(item, "timing"),
        )
        for item in phases
    ]
    parsed_options = [
        TreatmentOption(
            option_id=_required_text(item, "option_id"),
            option_name=_required_text(item, "option_name"),
            decision_status=_required_text(item, "decision_status"),
            indication_or_condition=_required_text(item, "indication_or_condition"),
        )
        for item in options
    ]
    parsed_needs = [_parse_need(item) for item in needs]
    materialised_phase_ids = _materialise_referenced_phases(
        parsed_phases,
        parsed_needs,
    )
    # Phase sequence is presentation/order metadata. Models sometimes return a
    # clinically ordered list with gaps (for example 1, 2, 4) or repeated
    # numbers. Preserve every phase and its stable ID, sort by the supplied
    # order (with response order as the tie-breaker), then canonicalise to 1..N.
    # References and clinical content use phase_id and therefore remain intact.
    parsed_phases = sorted(
        enumerate(parsed_phases), key=lambda pair: (pair[1].sequence, pair[0])
    )
    canonical_phases = [
        PathwayPhase(
            phase_id=phase.phase_id,
            phase_name=phase.phase_name,
            sequence=index,
            entry_criteria=phase.entry_criteria,
            exit_criteria=phase.exit_criteria,
            timing=phase.timing,
        )
        for index, (_, phase) in enumerate(parsed_phases, start=1)
    ]
    care_context = _required_text(data, "care_context")
    route_data = data.get("pathway_routes")
    parsed_routes = (
        [_parse_route(item) for item in _object_list(route_data, "pathway_routes")]
        if route_data is not None
        else _derive_pathway_routes(
            options=parsed_options,
            phases=canonical_phases,
            needs=parsed_needs,
            care_context=care_context,
            primary_archetype=primary_archetype,
        )
    )
    frame = ClinicalPathwayFrame(
        case_id=case_id,
        care_context=care_context,
        primary_archetype=primary_archetype,
        secondary_modules=secondary_modules,
        treatment_options=parsed_options,
        phases=canonical_phases,
        care_needs=parsed_needs,
        pathway_routes=parsed_routes,
        pathway_domain_assessment=[
            _parse_domain_assessment(item)
            for item in _object_list(
                data.get("pathway_domain_assessment"),
                "pathway_domain_assessment",
            )
        ],
        missing_information=_strings(
            data.get("missing_information"), "missing_information"
        ),
        clinician_review_items=_strings(
            data.get("clinician_review_items"), "clinician_review_items"
        ),
        prompt_pack_versions=[PATHWAY_PACK_VERSION],
        protocol_references=[dict(item) for item in protocol_context],
    )
    if materialised_phase_ids:
        frame.clinician_review_items.append(
            "Parser materialised phase placeholders referenced by care needs but "
            "omitted from the phase array; timing requires clinician confirmation: "
            + ", ".join(materialised_phase_ids)
        )
    _normalise_need_dependencies(frame)
    _normalise_required_need_activation(frame)
    _normalise_treatment_option_activation(frame)
    _materialise_referenced_pack_domains(frame)
    _normalise_inactive_unlinked_options(frame)
    _synchronise_pathway_routes(frame)
    _normalise_duplicate_pathway_route_ids(frame)
    _normalise_domain_need_links(frame)
    _normalise_domain_statuses(frame)
    _validate_catalog_owner_activity_contracts(frame, service_activity_contracts)
    _validate_activity_lifecycle_stages(frame)
    frame.validate()
    _validate_domain_pack_coverage(frame)
    require_semantic_validation(validate_pathway_frame_semantics(frame))
    return frame
