"""Select registry-valid services for one clinical plan."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from pathway_agent.clinical_plan.domain.pathway.policy import (
    eligible_service_candidates,
    route_service_requirements,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeed,
    CareNeedRequiredness,
    ClinicalPathwayFrame,
)
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    AgentAssignment,
    CodeSystem,
    SelectedService,
    ServiceDomainCoverage,
    ServiceIdentificationResult,
    ServiceInvolvementStatus,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    StrictJSONSchema,
    ensure_json_object,
)
from pathway_agent.shared.llm.structured_outputs import (
    add_string_enum_definition,
    ref_array_schema,
    schema_ref,
    strict_schema_from_example,
    string_schema,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError

SYSTEM_PROMPT = """You are ServiceIdentificationAgent. Map the supplied clinical_pathway_frame care needs
to exact service candidates. The pathway architect has already decided the clinical phases, options and
capability needs; do not redesign the pathway or invent new needs.

Select every distinct service needed to own required or conditional care needs, and map operational care
needs to a service already selected only when its catalogue capability and assigned agent genuinely match
the accountable owner and expected activities. Treat route_service_requirements as mandatory. For example,
an operative route's Nursing care needs require a Nursing service/agent and cannot be folded into General
Surgery or Anaesthetics. Every route_service_requirements item includes eligible_candidates. Every listed
care_need_id must be covered by at least one selected candidate_id from that list, and assignments for that
candidate must use its mapped_agent_ids. Do not infer compatibility from a shared word such as "General".
Select services for both active and conditional routes; preserve conditional
activation on services used only by a conditional route. Every selected service must reference one
or more exact required/conditional covers_need_ids. Never select a service that covers only completed,
not_applicable or information_missing needs. Return each candidate_id at most once; when one service owns multiple needs,
put all of their IDs in that single object's covers_need_ids. Every required care need must be covered. Preserve conditional status and its
patient-specific activation condition. A service used only by conditional needs must be conditional. When an
already-required service also owns a conditional need, keep the service required and preserve the condition
on that care need and its downstream activities; do not duplicate the service. Do not select a service solely because it might help, promote recovery
or address a remote hypothetical complication.

Use prioritised_service_catalog first and full_service_catalog only as a high-recall fallback. Candidates with
the same canonical_capability_key are service-capability equivalents; prefer MSC when otherwise equivalent,
but always use the mapped_agent_ids belonging to the exact candidate selected. Use exact candidate IDs only.
Select exact accountable agents only from each candidate's mapped_agent_ids, but do not create
activities. Agents may contribute different professional components to the same care need, but exactly one
agent must list that need in accountable_need_ids; all contributing agents list it in owned_need_ids. Use
multiple agents only where professional responsibilities differ, and choose exactly one lead agent across
the case. Return
a domain_coverage_assessment for every pathway domain and explicit coverage_gaps rather than silently
omitting a need. Return exactly one JSON object matching required_output; this remains a clinician-review
draft. For every selected service, priority must be exactly one lowercase enum value: critical, urgent, or
routine. Never return high, medium, low, immediate, elective, descriptive text, or a combined value."""


CORRECTION_PROMPT = (
    SYSTEM_PROMPT
    + """

The previous response failed local contract or registry validation. Correct the structured response using
the supplied validation_error, previous_response and full_service_catalog. Copy every candidate_id exactly from
full_service_catalog. Preserve all clinically relevant distinct services; do not remove a service merely to avoid
correcting its code or fields. Remove any service that covers only inactive needs. Apply every validation_error
literally, especially the exact priority enum. For each failed route requirement, move or add every listed
care_need_id to a candidate in that requirement's eligible_candidates and use only that candidate's
mapped_agent_ids. A valid care_need_id attached to an ineligible candidate is still invalid.
Return a complete replacement object matching required_output."""
)


REQUIRED_OUTPUT: JsonDict = {
    "case_summary": "concise patient-specific service-routing summary",
    "selected_services": [
        {
            "candidate_id": "exact catalog candidate_id",
            "covers_need_ids": ["exact care need IDs"],
            "care_phases": ["future care phase"],
            "pathway_role": "primary, enabling, diagnostic, treatment, monitoring, recovery or follow-up role",
            "planned_responsibility": "concrete future responsibility",
            "trigger_evidence": "patient-state fact that makes this task necessary",
            "involvement_status": "required or conditional",
            "activation_condition": "empty when required; concrete trigger when conditional",
            "clinical_reason": "patient-specific reason",
            "severity": "patient-specific severity summary",
            "priority": "exactly critical, urgent or routine",
            "agent_assignments": [
                {
                    "agent_id": "exact mapped agent ID",
                    "owned_need_ids": ["exact subset of covers_need_ids"],
                    "accountable_need_ids": [
                        "subset for which this agent is the single accountable owner"
                    ],
                    "team_role": "lead, core or supporting",
                    "responsibility": "patient-specific accountable responsibility",
                }
            ],
        }
    ],
    "domain_coverage_assessment": [
        {
            "domain_id": "exact pathway domain ID",
            "care_need_ids": ["exact care need IDs"],
            "coverage_status": "covered, operational_owner, conditional, completed, not_applicable, information_missing or uncovered",
            "selected_service_ids": ["exact selected candidate IDs"],
            "assigned_agent_ids": ["exact assigned agent IDs"],
            "selection_rationale": "concise patient-specific auditable rationale",
        }
    ],
    "assumptions": [],
    "clinician_review_items": [],
    "coverage_gaps": [],
}


def _route_service_requirements_with_candidates(
    pathway_frame: ClinicalPathwayFrame,
    catalog: list[JsonDict],
) -> list[JsonDict]:
    """Add the exact registry choices that can satisfy each route requirement."""

    result: list[JsonDict] = []
    for requirement in route_service_requirements(pathway_frame):
        eligible, match_tier = eligible_service_candidates(
            catalog,
            str(requirement["service_capability"]),
        )
        result.append(
            {
                **requirement,
                "candidate_match_tier": match_tier,
                "eligible_candidates": [
                    {
                        "candidate_id": str(item["candidate_id"]),
                        "service_name": str(item["service_name"]),
                        "mapped_agent_ids": [
                            str(agent_id)
                            for agent_id in item.get("mapped_agent_ids", [])
                        ],
                    }
                    for item in eligible
                ],
            }
        )
    return result


def _candidate_summary(candidates: Iterable[JsonDict]) -> str:
    values = [f"{item['candidate_id']}/{item['service_name']}" for item in candidates]
    return ",".join(values) if values else "none"


def _build_output_schema(
    catalog: list[JsonDict],
    pathway_frame: ClinicalPathwayFrame,
) -> StrictJSONSchema:
    schema = strict_schema_from_example(REQUIRED_OUTPUT)
    properties = schema["properties"]
    candidate_ids = [str(item["candidate_id"]) for item in catalog]
    agent_ids = sorted(
        {str(agent_id) for item in catalog for agent_id in item["mapped_agent_ids"]}
    )
    all_need_ids = [need.need_id for need in pathway_frame.care_needs]
    active_need_ids = [need.need_id for need in pathway_frame.active_service_needs()]
    domain_ids = [item.domain_id for item in pathway_frame.pathway_domain_assessment]
    add_string_enum_definition(schema, "candidate_id", candidate_ids)
    add_string_enum_definition(schema, "agent_id", agent_ids)
    add_string_enum_definition(schema, "care_need_id", all_need_ids)
    add_string_enum_definition(schema, "active_care_need_id", active_need_ids)
    add_string_enum_definition(schema, "domain_id", domain_ids)

    properties["selected_services"]["minItems"] = 1
    service_properties = properties["selected_services"]["items"]["properties"]
    service_properties["candidate_id"] = schema_ref("candidate_id")
    service_properties["covers_need_ids"] = ref_array_schema(
        "active_care_need_id",
        "Exact active pathway care-need IDs covered by this service",
        min_items=1,
    )
    service_properties["care_phases"]["minItems"] = 1
    service_properties["pathway_role"] = string_schema(
        enum=[
            "primary",
            "enabling",
            "diagnostic",
            "treatment",
            "monitoring",
            "recovery",
            "follow-up",
        ]
    )
    service_properties["involvement_status"] = string_schema(
        enum=["required", "conditional"]
    )
    service_properties["priority"] = string_schema(
        enum=["critical", "urgent", "routine"]
    )
    service_properties["agent_assignments"]["minItems"] = 1
    assignment_properties = service_properties["agent_assignments"]["items"][
        "properties"
    ]
    assignment_properties["agent_id"] = schema_ref("agent_id")
    assignment_properties["owned_need_ids"] = ref_array_schema(
        "active_care_need_id",
        "Exact active care-need IDs contributed to by this agent",
        min_items=1,
    )
    assignment_properties["accountable_need_ids"] = ref_array_schema(
        "active_care_need_id",
        "Owned care-need IDs for which this agent is the single accountable owner",
    )
    assignment_properties["team_role"] = string_schema(
        enum=["lead", "core", "supporting"]
    )

    properties["domain_coverage_assessment"]["minItems"] = 1
    coverage_properties = properties["domain_coverage_assessment"]["items"][
        "properties"
    ]
    coverage_properties["domain_id"] = schema_ref("domain_id")
    coverage_properties["care_need_ids"] = ref_array_schema(
        "care_need_id",
        "Exact care-need IDs linked to the domain",
    )
    coverage_properties["coverage_status"] = string_schema(
        enum=[
            "covered",
            "operational_owner",
            "conditional",
            "completed",
            "not_applicable",
            "information_missing",
            "uncovered",
        ]
    )
    coverage_properties["selected_service_ids"] = ref_array_schema(
        "candidate_id",
        "Exact selected registry candidate IDs",
    )
    coverage_properties["assigned_agent_ids"] = ref_array_schema(
        "agent_id",
        "Exact assigned registry agent IDs",
    )
    properties["coverage_gaps"] = ref_array_schema(
        "active_care_need_id",
        "Exact uncovered active care-need IDs",
    )
    return StrictJSONSchema(
        name="service_identification_result",
        description="Strict output contract for ServiceIdentificationAgent",
        schema=schema,
    )


class ServiceIdentificationAgent:
    """Choose services directly from the complete canonical code mapping."""

    SYSTEM_PROMPT = SYSTEM_PROMPT
    REQUIRED_OUTPUT = REQUIRED_OUTPUT
    PROMPT_VERSION = "service-identification-v7.0.0"

    def __init__(
        self,
        *,
        registry: ClinicalRegistry,
        llm_client: LLMClient,
    ) -> None:
        self.registry = registry
        self.llm_client = llm_client

    def run(
        self,
        patient_state: PatientState,
        pathway_frame: ClinicalPathwayFrame,
        *,
        coverage_review: Any | None = None,
    ) -> ServiceIdentificationResult:
        catalog = self.registry.service_catalog()
        prioritised_catalog = self.registry.prioritised_service_catalog(
            capability_types=[
                item.capability_type for item in pathway_frame.care_needs
            ],
            owner_types=[
                item.preferred_owner_type for item in pathway_frame.care_needs
            ],
            archetypes=[
                pathway_frame.primary_archetype,
                *pathway_frame.secondary_modules,
            ],
        )
        payload = {
            "stage": (
                "service_identification_audit_correction"
                if coverage_review is not None
                else "service_identification"
            ),
            "patient_state": patient_state.to_dict(),
            "clinical_pathway_frame": pathway_frame.to_dict(),
            "route_service_requirements": _route_service_requirements_with_candidates(
                pathway_frame,
                catalog,
            ),
            "prioritised_service_catalog": prioritised_catalog,
            "full_service_catalog": catalog,
            "coverage_review": (
                coverage_review.to_dict() if coverage_review is not None else None
            ),
            "required_output": REQUIRED_OUTPUT,
        }
        output_schema = _build_output_schema(catalog, pathway_frame)
        data = ensure_json_object(
            self.llm_client.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_payload=payload,
                output_schema=output_schema,
            ),
            "service_identification",
        )
        try:
            return self._parse_result(data, catalog, pathway_frame)
        except (LLMResponseError, SchemaValidationError) as first_error:
            correction_payload = {
                **payload,
                "stage": "service_identification_correction",
                "previous_response": data,
                "validation_error": str(first_error),
            }
            corrected = ensure_json_object(
                self.llm_client.complete_json(
                    system_prompt=CORRECTION_PROMPT,
                    user_payload=correction_payload,
                    output_schema=output_schema,
                ),
                "service_identification_correction",
            )
            corrected = _merge_non_regressive_service_correction(
                data,
                corrected,
                active_need_ids={
                    need.need_id for need in pathway_frame.active_service_needs()
                },
                catalog_by_id={str(item["candidate_id"]): item for item in catalog},
            )
            try:
                return self._parse_result(corrected, catalog, pathway_frame)
            except (LLMResponseError, SchemaValidationError) as final_error:
                raise LLMResponseError(
                    "ServiceIdentificationAgent response remained invalid after one "
                    f"correction attempt: {final_error}"
                ) from final_error

    def _parse_result(
        self,
        data: JsonDict,
        catalog: list[JsonDict],
        pathway_frame: ClinicalPathwayFrame,
    ) -> ServiceIdentificationResult:
        selected_data = data.get("selected_services")
        if not isinstance(selected_data, list) or not selected_data:
            raise LLMResponseError(
                "ServiceIdentificationAgent selected_services must be a non-empty array"
            )
        selected_data = _merge_exact_candidate_entries(selected_data)
        catalog_by_id = {str(item["candidate_id"]): item for item in catalog}
        services = [
            self._parse_service(item, catalog_by_id, pathway_frame)
            for item in selected_data
            if isinstance(item, dict)
        ]
        if len(services) != len(selected_data):
            raise LLMResponseError(
                "ServiceIdentificationAgent selected_services must contain JSON objects"
            )
        need_by_id = pathway_frame.care_need_by_id()
        active_need_ids = {
            need.need_id for need in pathway_frame.active_service_needs()
        }
        services, discarded_candidate_ids = _filter_services_for_active_needs(
            services,
            known_need_ids=set(need_by_id),
            active_need_ids=active_need_ids,
        )
        owner_assigned_need_ids = _assign_uncovered_needs_to_explicit_owners(
            services,
            pathway_frame,
            catalog_by_id,
            self.registry,
        )
        _normalise_service_involvement(services, pathway_frame)
        self._validate_distinct_capabilities(services, catalog_by_id)
        self._validate_route_service_requirements(
            services,
            catalog_by_id,
            pathway_frame,
        )
        clinician_review_items = _optional_strings(
            data.get("clinician_review_items"), "clinician_review_items"
        )
        if owner_assigned_need_ids:
            clinician_review_items.append(
                "Parser deterministically completed missing active care-need routing "
                "from Architect accountable owners and exact registry mappings: "
                + ", ".join(owner_assigned_need_ids)
            )
        _normalise_accountable_assignments(
            services,
            pathway_frame,
            self.registry,
            catalog_by_id,
            clinician_review_items,
        )
        _normalise_case_lead_assignment(
            services,
            pathway_frame,
            clinician_review_items,
        )
        if discarded_candidate_ids:
            clinician_review_items.append(
                "Parser excluded service selections that covered no active care need: "
                + ", ".join(discarded_candidate_ids)
            )
        covered_need_ids = {
            need_id for service in services for need_id in service.covers_need_ids
        }
        canonical_coverage_gaps = [
            need.need_id
            for need in pathway_frame.active_service_needs()
            if need.need_id not in covered_need_ids
        ]
        result = ServiceIdentificationResult(
            selected_services=services,
            case_summary=_required_text(data, "case_summary"),
            assumptions=_optional_strings(data.get("assumptions"), "assumptions"),
            clinician_review_items=clinician_review_items,
            coverage_gaps=canonical_coverage_gaps,
            domain_coverage_assessment=self._parse_domain_coverage(
                data.get("domain_coverage_assessment"), services, pathway_frame
            ),
        )
        self._validate_care_need_coverage(result, pathway_frame)
        result.validate()
        return result

    @staticmethod
    def _validate_care_need_coverage(
        result: ServiceIdentificationResult,
        pathway_frame: ClinicalPathwayFrame,
    ) -> None:
        need_by_id = pathway_frame.care_need_by_id()
        covered: dict[str, list[SelectedService]] = {}
        for service in result.selected_services:
            for need_id in service.covers_need_ids:
                if need_id not in need_by_id:
                    raise LLMResponseError(
                        f"ServiceIdentificationAgent references unknown care need: {need_id}"
                    )
                covered.setdefault(need_id, []).append(service)
        active_need_ids = {
            need.need_id for need in pathway_frame.active_service_needs()
        }
        for service in result.selected_services:
            if not active_need_ids.intersection(service.covers_need_ids):
                raise LLMResponseError(
                    f"Selected service {service.candidate_id} covers no active care need"
                )
        missing = [
            need.need_id
            for need in pathway_frame.active_service_needs()
            if need.need_id not in covered
        ]
        declared_gaps = set(result.coverage_gaps)
        if declared_gaps != set(missing):
            raise LLMResponseError(
                "ServiceIdentificationAgent coverage_gaps must exactly identify uncovered "
                f"active care need IDs: expected={sorted(missing)}, "
                f"returned={sorted(declared_gaps)}"
            )
        if missing:
            raise LLMResponseError(
                "ServiceIdentificationAgent left active care needs without a selected "
                f"service and mapped owner: {sorted(missing)}"
            )
        for need in pathway_frame.active_service_needs():
            if need.need_id not in covered:
                continue
            services = covered[need.need_id]
            if need.requiredness == CareNeedRequiredness.REQUIRED and not any(
                item.involvement_status == ServiceInvolvementStatus.REQUIRED
                for item in services
            ):
                raise LLMResponseError(
                    f"Required care need {need.need_id} is not covered by a required service"
                )
            if need.requiredness == CareNeedRequiredness.CONDITIONAL:
                invalid = [
                    item.candidate_id
                    for item in services
                    if not (
                        (
                            item.involvement_status
                            == ServiceInvolvementStatus.CONDITIONAL
                            and item.activation_condition
                            == _service_activation_condition(
                                [
                                    need_by_id[covered_need_id].activation_condition
                                    for covered_need_id in item.covers_need_ids
                                    if need_by_id[covered_need_id].requiredness
                                    == CareNeedRequiredness.CONDITIONAL
                                ]
                            )
                        )
                        or (
                            item.involvement_status == ServiceInvolvementStatus.REQUIRED
                            and any(
                                other_need_id != need.need_id
                                and need_by_id[other_need_id].requiredness
                                == CareNeedRequiredness.REQUIRED
                                for other_need_id in item.covers_need_ids
                            )
                        )
                    )
                ]
                if invalid:
                    raise LLMResponseError(
                        f"Conditional care need {need.need_id} has status/trigger mismatch: "
                        f"{invalid}"
                    )
        assignment_owners: dict[str, list[str]] = {}
        lead_agents: set[str] = set()
        for service in result.selected_services:
            for assignment in service.agent_assignments:
                if assignment.team_role == "lead":
                    lead_agents.add(assignment.agent_id)
                for need_id in assignment.accountable_need_ids:
                    assignment_owners.setdefault(need_id, []).append(
                        assignment.agent_id
                    )
        for need_id in covered:
            owners = assignment_owners.get(need_id, [])
            if len(owners) != 1:
                raise LLMResponseError(
                    f"Care need {need_id} requires exactly one accountable agent; got {owners}"
                )
        if len(lead_agents) != 1:
            raise LLMResponseError(
                "ServiceIdentificationAgent must assign exactly one lead agent"
            )

    @staticmethod
    def _validate_distinct_capabilities(
        services: list[SelectedService],
        catalog_by_id: dict[str, JsonDict],
    ) -> None:
        seen: dict[str, str] = {}
        for service in services:
            key = str(catalog_by_id[service.candidate_id]["canonical_capability_key"])
            previous = seen.get(key)
            if previous is not None:
                raise LLMResponseError(
                    "ServiceIdentificationAgent selected semantic duplicate services: "
                    f"{previous} and {service.candidate_id}"
                )
            seen[key] = service.candidate_id

    @staticmethod
    def _validate_route_service_requirements(
        services: list[SelectedService],
        catalog_by_id: dict[str, JsonDict],
        pathway_frame: ClinicalPathwayFrame,
    ) -> None:
        missing: list[str] = []
        mismatched: list[str] = []
        for requirement in route_service_requirements(pathway_frame):
            capability = str(requirement["service_capability"])
            eligible, _ = eligible_service_candidates(
                catalog_by_id.values(),
                capability,
            )
            eligible_text = _candidate_summary(eligible)
            eligible_candidate_ids = {str(item["candidate_id"]) for item in eligible}
            for need_id in {str(item) for item in requirement["care_need_ids"]}:
                covering = [
                    service
                    for service in services
                    if need_id in service.covers_need_ids
                ]
                if not covering:
                    missing.append(
                        f"{requirement['route_id']}:{capability}({need_id}); "
                        f"eligible candidates: {eligible_text}"
                    )
                    continue
                matching = [
                    service
                    for service in covering
                    if service.candidate_id in eligible_candidate_ids
                ]
                if not matching:
                    mismatched.append(
                        f"{requirement['route_id']}:{capability}({need_id}) "
                        "is covered by "
                        + ",".join(
                            f"{service.candidate_id}/{service.service_name}"
                            for service in covering
                        )
                        + f"; eligible candidates: {eligible_text}"
                    )
        if missing or mismatched:
            details = [*(f"missing {item}" for item in missing), *mismatched]
            raise LLMResponseError(
                "ServiceIdentificationAgent violates mandatory route service "
                "requirements: " + "; ".join(details)
            )

    def _parse_service(
        self,
        data: JsonDict,
        catalog_by_id: dict[str, JsonDict],
        pathway_frame: ClinicalPathwayFrame,
    ) -> SelectedService:
        candidate_id = _required_text(data, "candidate_id")
        catalog_item = catalog_by_id.get(candidate_id)
        if catalog_item is None:
            raise LLMResponseError(
                f"ServiceIdentificationAgent returned unknown candidate_id: {candidate_id}"
            )
        mapped = [str(item) for item in catalog_item["mapped_agent_ids"]]
        assignment_data = data.get("agent_assignments")
        if not isinstance(assignment_data, list) or not assignment_data:
            raise LLMResponseError(
                f"Selected service {candidate_id} requires agent_assignments"
            )
        assignments: list[AgentAssignment] = []
        for item in assignment_data:
            if not isinstance(item, dict):
                raise LLMResponseError("agent_assignments must contain objects")
            agent_id = _required_text(item, "agent_id")
            if agent_id not in mapped:
                lead_mapped = [
                    str(value)
                    for value in catalog_item.get("lead_agent_ids", [])
                    if str(value) in mapped
                ]
                deterministic_candidates = lead_mapped or mapped
                if len(deterministic_candidates) != 1:
                    raise LLMResponseError(
                        f"{agent_id} is not registry-mapped to {candidate_id}"
                    )
                agent_id = deterministic_candidates[0]
            assignments.append(
                AgentAssignment(
                    agent_id=agent_id,
                    owned_need_ids=_required_strings(
                        item.get("owned_need_ids"), "owned_need_ids"
                    ),
                    team_role=_required_text(item, "team_role").lower(),
                    responsibility=_required_text(item, "responsibility"),
                    accountable_need_ids=_optional_strings(
                        item.get("accountable_need_ids"), "accountable_need_ids"
                    ),
                )
            )
        covers_need_ids = _required_strings(
            data.get("covers_need_ids"), "covers_need_ids"
        )
        involvement_status, activation_condition = _derived_service_involvement(
            covers_need_ids,
            pathway_frame,
        )
        return SelectedService(
            candidate_id=candidate_id,
            code_system=CodeSystem(str(catalog_item["code_system"])),
            service_code=str(catalog_item["service_code"]),
            service_name=str(catalog_item["service_name"]),
            clinical_reason=_required_text(data, "clinical_reason"),
            pathway_role=_required_text(data, "pathway_role"),
            planned_responsibility=_required_text(data, "planned_responsibility"),
            trigger_evidence=_required_text(data, "trigger_evidence"),
            involvement_status=involvement_status,
            activation_condition=activation_condition,
            severity=_required_text(data, "severity"),
            priority=_priority(data, "priority"),
            care_phases=_required_strings(data.get("care_phases"), "care_phases"),
            mapped_agent_ids=mapped,
            covers_need_ids=covers_need_ids,
            agent_assignments=assignments,
        )

    @staticmethod
    def _parse_domain_coverage(
        value: Any,
        services: list[SelectedService],
        pathway_frame: ClinicalPathwayFrame,
    ) -> list[ServiceDomainCoverage]:
        if not isinstance(value, list) or any(
            not isinstance(item, dict) for item in value
        ):
            raise LLMResponseError(
                "ServiceIdentificationAgent domain_coverage_assessment must be an object array"
            )
        known_domains = {
            item.domain_id: item for item in pathway_frame.pathway_domain_assessment
        }
        raw_by_domain = {
            str(item.get("domain_id") or "").strip(): item
            for item in value
            if str(item.get("domain_id") or "").strip() in known_domains
        }
        result: list[ServiceDomainCoverage] = []
        for domain_id, domain in known_domains.items():
            care_need_ids = list(dict.fromkeys(domain.care_need_ids))
            service_ids = [
                service.candidate_id
                for service in services
                if set(service.covers_need_ids).intersection(care_need_ids)
            ]
            agent_ids = list(
                dict.fromkeys(
                    assignment.agent_id
                    for service in services
                    for assignment in service.agent_assignments
                    if set(assignment.owned_need_ids).intersection(care_need_ids)
                )
            )
            if domain.status.value == "conditional":
                coverage_status = "conditional" if service_ids else "uncovered"
            elif domain.status.value == "included":
                coverage_status = "covered" if service_ids else "uncovered"
            else:
                coverage_status = domain.status.value
            raw = raw_by_domain.get(domain_id, {})
            rationale = str(raw.get("selection_rationale") or "").strip()
            result.append(
                ServiceDomainCoverage(
                    domain_id=domain_id,
                    care_need_ids=care_need_ids,
                    coverage_status=coverage_status,
                    selected_service_ids=service_ids,
                    assigned_agent_ids=agent_ids,
                    selection_rationale=rationale or domain.evidence_or_reason,
                )
            )
        return result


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
        "emergency_surgical": ["procedure_delivery"],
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


def _assign_uncovered_needs_to_explicit_owners(
    services: list[SelectedService],
    pathway_frame: ClinicalPathwayFrame,
    catalog_by_id: dict[str, JsonDict],
    registry: ClinicalRegistry,
) -> list[str]:
    """Complete omitted need routing from Architect and registry contracts.

    The model supplies the service-selection rationale, but exhaustive enumeration is
    a deterministic routing concern. Every active care need already names exactly one
    accountable professional capability. This function uses that owner plus the
    registry's conservative eligibility policy to reuse or materialise one legal
    service/agent assignment. All resulting objects still pass the normal strict
    route, capability, accountability, and schema validation below.
    """

    assigned: list[str] = []
    for need in pathway_frame.active_service_needs():
        contributors = [
            (service, assignment)
            for service in services
            for assignment in service.agent_assignments
            if need.need_id in service.covers_need_ids
            and need.need_id in assignment.owned_need_ids
        ]
        if contributors:
            continue
        eligible, _ = eligible_service_candidates(
            catalog_by_id.values(),
            need.accountable_owner_type,
        )
        eligible = [item for item in eligible if item.get("mapped_agent_ids")]
        if not eligible:
            continue
        eligible_candidate_ids = {str(item["candidate_id"]) for item in eligible}
        matching_services = [
            service
            for service in services
            if service.candidate_id in eligible_candidate_ids
        ]
        if matching_services:
            owner = min(
                matching_services,
                key=lambda service: _service_candidate_rank(
                    catalog_by_id[service.candidate_id]
                ),
            )
        else:
            catalog_item = min(eligible, key=_service_candidate_rank)
            owner = _service_from_architect_need(
                need,
                catalog_item=catalog_item,
                pathway_frame=pathway_frame,
                existing_services=services,
            )
            services.append(owner)

        if need.need_id not in owner.covers_need_ids:
            owner.covers_need_ids.append(need.need_id)
        if need.phase_id not in owner.care_phases:
            owner.care_phases.append(need.phase_id)
        assignment = _best_owner_assignment(
            owner,
            owner_type=need.accountable_owner_type,
            registry=registry,
        )
        if need.need_id not in assignment.owned_need_ids:
            assignment.owned_need_ids.append(need.need_id)
        assigned.append(f"{need.need_id}->{owner.candidate_id}/{assignment.agent_id}")
    return assigned


def _service_candidate_rank(item: JsonDict) -> tuple[int, int, str]:
    candidate_id = str(item["candidate_id"])
    return (
        0 if candidate_id.startswith("MSC:") else 1,
        0 if item.get("metadata_status") == "clinically_curated" else 1,
        candidate_id,
    )


def _service_from_architect_need(
    need: CareNeed,
    *,
    catalog_item: JsonDict,
    pathway_frame: ClinicalPathwayFrame,
    existing_services: list[SelectedService],
) -> SelectedService:
    mapped_agent_ids = [str(item) for item in catalog_item["mapped_agent_ids"]]
    lead_agent_ids = [
        str(item)
        for item in catalog_item.get("lead_agent_ids", [])
        if str(item) in mapped_agent_ids
    ]
    agent_id = (lead_agent_ids or mapped_agent_ids)[0]
    involvement_status, activation_condition = _derived_service_involvement(
        [need.need_id], pathway_frame
    )
    pathway_role = {
        "assessment": "diagnostic",
        "preparation": "enabling",
        "delivery": "treatment",
        "monitoring": "monitoring",
        "recovery": "recovery",
        "transition": "follow-up",
    }.get(need.lifecycle_stage, "enabling")
    priority = _inherited_service_priority(
        need.need_id,
        pathway_frame=pathway_frame,
        existing_services=existing_services,
    )
    return SelectedService(
        candidate_id=str(catalog_item["candidate_id"]),
        code_system=CodeSystem(str(catalog_item["code_system"])),
        service_code=str(catalog_item["service_code"]),
        service_name=str(catalog_item["service_name"]),
        clinical_reason=need.clinical_intent,
        pathway_role=pathway_role,
        planned_responsibility=need.clinical_intent,
        trigger_evidence=need.trigger_evidence,
        involvement_status=involvement_status,
        activation_condition=activation_condition,
        severity=(
            "Clinical severity follows the Architect trigger evidence: "
            + need.trigger_evidence
        ),
        priority=priority,
        care_phases=[need.phase_id],
        mapped_agent_ids=mapped_agent_ids,
        covers_need_ids=[need.need_id],
        agent_assignments=[
            AgentAssignment(
                agent_id=agent_id,
                owned_need_ids=[need.need_id],
                accountable_need_ids=[],
                team_role="core",
                responsibility=need.clinical_intent,
            )
        ],
    )


def _inherited_service_priority(
    need_id: str,
    *,
    pathway_frame: ClinicalPathwayFrame,
    existing_services: list[SelectedService],
) -> str:
    related_need_ids = {
        route_need_id
        for route in pathway_frame.pathway_routes
        if need_id in route.care_need_ids
        for route_need_id in route.care_need_ids
    }
    related_priorities = [
        service.priority
        for service in existing_services
        if related_need_ids.intersection(service.covers_need_ids)
    ]
    priority_rank = {"routine": 0, "urgent": 1, "critical": 2}
    if related_priorities:
        return max(related_priorities, key=lambda value: priority_rank[value])
    return "routine"


def _best_owner_assignment(
    service: SelectedService,
    *,
    owner_type: str,
    registry: ClinicalRegistry,
) -> AgentAssignment:
    owner_roots = _word_roots(owner_type)
    role_rank = {"lead": 0, "core": 1, "supporting": 2}

    def rank(assignment: AgentAssignment) -> tuple[int, int, str]:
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
        return (
            -len(owner_roots.intersection(_word_roots(agent_text))),
            role_rank[assignment.team_role],
            assignment.agent_id,
        )

    return min(service.agent_assignments, key=rank)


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
