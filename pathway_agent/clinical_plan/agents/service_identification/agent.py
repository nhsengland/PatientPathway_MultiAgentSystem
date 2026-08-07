"""Executable registry-backed ServiceIdentification Agent."""

from __future__ import annotations

from typing import Any

from pathway_agent.clinical_plan.agents.service_identification.output_schema import (
    REQUIRED_OUTPUT,
    _build_output_schema,
    _route_service_requirements_with_candidates,
)
from pathway_agent.clinical_plan.agents.service_identification.parser import (
    _derived_service_involvement,
    _filter_services_for_active_needs,
    _merge_exact_candidate_entries,
    _merge_non_regressive_service_correction,
    _normalise_accountable_assignments,
    _normalise_case_lead_assignment,
    _normalise_service_involvement,
    _optional_strings,
    _priority,
    _required_strings,
    _required_text,
)
from pathway_agent.clinical_plan.agents.service_identification.prompt import (
    CORRECTION_PROMPT,
    SYSTEM_PROMPT,
)
from pathway_agent.clinical_plan.agents.service_identification.validators import (
    validate_care_need_coverage,
    validate_distinct_capabilities,
    validate_route_service_requirements,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    ClinicalPathwayFrame,
)
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    AgentAssignment,
    CodeSystem,
    SelectedService,
    ServiceDomainCoverage,
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    ensure_json_object,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError, SchemaValidationError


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
        _normalise_service_involvement(services, pathway_frame)
        validate_distinct_capabilities(services, catalog_by_id)
        validate_route_service_requirements(
            services,
            catalog_by_id,
            pathway_frame,
        )
        clinician_review_items = _optional_strings(
            data.get("clinician_review_items"), "clinician_review_items"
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
        validate_care_need_coverage(result, pathway_frame)
        result.validate()
        return result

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
                raise LLMResponseError(
                    f"{agent_id} is not registry-mapped to {candidate_id}"
                )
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


__all__ = ["SYSTEM_PROMPT", "ServiceIdentificationAgent"]
