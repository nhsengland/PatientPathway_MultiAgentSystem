"""Executable two-stage, route-level ServiceIdentificationAgent."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents.service_identification.eligibility import (
    eligible_services,
)
from pathway_agent.clinical_plan.agents.service_identification.output_schema import (
    GROUP_REQUIRED_OUTPUT,
    SERVICE_REQUIRED_OUTPUT,
    build_group_output_schema,
    build_service_output_schema,
)
from pathway_agent.clinical_plan.agents.service_identification.parser import (
    build_route_service_assignments,
    combine_route_services,
    validate_group_selection,
)
from pathway_agent.clinical_plan.agents.service_identification.prompt import (
    GROUP_SELECTION_PROMPT,
    SERVICE_SELECTION_PROMPT,
)
from pathway_agent.clinical_plan.domain.audit import PathwayCoverageAuditResult
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    ClinicalPathwayFrame,
    PathwayRoute,
)
from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.domain.services.schemas import (
    SelectedService,
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
    ServiceDefinition,
)
from pathway_agent.shared.llm.client import (
    LLMClient,
    complete_json_for_agent,
    ensure_json_object,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


class ServiceIdentificationAgent:
    """Select groups, services, and deterministic code-mapped agents per route."""

    AGENT_ID = "service_identification_agent"
    SYSTEM_PROMPT = SERVICE_SELECTION_PROMPT
    REQUIRED_OUTPUT = SERVICE_REQUIRED_OUTPUT
    PROMPT_VERSION = "two-stage-route-service-identification-v12.0.0"

    def __init__(self, *, registry: ClinicalRegistry, llm_client: LLMClient) -> None:
        self.registry = registry
        self.llm_client = llm_client

    def run(
        self,
        patient_state: PatientState,
        pathway_frame: ClinicalPathwayFrame,
        *,
        audit_review: PathwayCoverageAuditResult | None = None,
    ) -> ServiceIdentificationResult:
        eligible = eligible_services(patient_state, self.registry.services())
        eligible_codes = {service.code for service in eligible}
        group_catalog = self.registry.group_catalog(eligible_codes)
        if not group_catalog:
            raise LLMResponseError(
                "Age eligibility left no service groups available for routing"
            )

        patient_context = _patient_context(patient_state)
        review_data = audit_review.to_dict() if audit_review is not None else None
        route_services: list[list[SelectedService]] = []
        route_group_selections: dict[str, list[JsonDict]] = {}

        for route in pathway_frame.routes:
            audit_findings = _route_audit_findings(route, review_data)
            selected_groups = self._select_groups(
                patient_context=patient_context,
                route=route,
                group_catalog=group_catalog,
                audit_findings=audit_findings,
            )
            selected_group_ids = {str(item["group_id"]) for item in selected_groups}
            candidate_services = self.registry.services_for_groups(
                selected_group_ids,
                eligible_codes=eligible_codes,
            )
            if not candidate_services:
                raise LLMResponseError(
                    f"Selected groups for route {route.route_id} contain no eligible services"
                )
            catalog = [
                _service_candidate_payload(service) for service in candidate_services
            ]
            route_services.append(
                self._select_services(
                    patient_context=patient_context,
                    route=route,
                    selected_groups=selected_groups,
                    catalog=catalog,
                    audit_findings=audit_findings,
                )
            )
            route_group_selections[route.route_id] = selected_groups

        result = ServiceIdentificationResult(
            selected_services=combine_route_services(route_services),
            route_group_selections=route_group_selections,
        )
        result.validate()
        return result

    def _select_groups(
        self,
        *,
        patient_context: JsonDict,
        route: PathwayRoute,
        group_catalog: list[JsonDict],
        audit_findings: list[JsonDict],
    ) -> list[JsonDict]:
        payload: JsonDict = {
            "stage": (
                "route_service_group_selection_audit_correction"
                if audit_findings
                else "route_service_group_selection"
            ),
            "patient_context": patient_context,
            "route": route.to_dict(),
            "group_catalog": group_catalog,
            "required_output": GROUP_REQUIRED_OUTPUT,
        }
        if audit_findings:
            payload["audit_findings"] = audit_findings
        schema = build_group_output_schema(group_catalog, route)
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=GROUP_SELECTION_PROMPT,
                user_payload=payload,
                output_schema=schema,
            ),
            f"route_service_group_selection:{route.route_id}",
        )
        return validate_group_selection(data, catalog=group_catalog, route=route)

    def _select_services(
        self,
        *,
        patient_context: JsonDict,
        route: PathwayRoute,
        selected_groups: list[JsonDict],
        catalog: list[JsonDict],
        audit_findings: list[JsonDict],
    ) -> list[SelectedService]:
        payload: JsonDict = {
            "stage": (
                "route_service_selection_audit_correction"
                if audit_findings
                else "route_service_selection"
            ),
            "patient_context": patient_context,
            "route": route.to_dict(),
            "selected_groups": selected_groups,
            "candidate_services": catalog,
            "required_output": SERVICE_REQUIRED_OUTPUT,
        }
        if audit_findings:
            payload["audit_findings"] = audit_findings
        schema = build_service_output_schema(catalog, route)
        selected_group_ids = {str(item["group_id"]) for item in selected_groups}
        parse_kwargs = {
            "catalog": catalog,
            "route": route,
            "registry": self.registry,
            "selected_group_ids": selected_group_ids,
        }
        data = ensure_json_object(
            complete_json_for_agent(
                self.llm_client,
                agent_id=self.AGENT_ID,
                system_prompt=SERVICE_SELECTION_PROMPT,
                user_payload=payload,
                output_schema=schema,
            ),
            f"route_service_selection:{route.route_id}",
        )
        return build_route_service_assignments(data, **parse_kwargs)


def _patient_context(patient_state: PatientState) -> JsonDict:
    investigation_context = patient_state.examination_information.get(
        "auxiliary_investigations", {}
    )
    return {
        "case_id": patient_state.case_id,
        "patient_information": dict(patient_state.patient_information),
        "chief_complaint": patient_state.chief_complaint,
        "preliminary_diagnosis": list(patient_state.preliminary_diagnosis),
        "investigation_context": (
            dict(investigation_context)
            if isinstance(investigation_context, dict)
            else {}
        ),
    }


def _service_candidate_payload(service: ServiceDefinition) -> JsonDict:
    """Expose only model-facing service fields after deterministic eligibility."""

    return {
        "code": service.code,
        "title": service.title,
        "group_id": service.group_id,
        "service_comments": service.service_comments,
    }


def _route_audit_findings(
    route: PathwayRoute,
    review_data: JsonDict | None,
) -> list[JsonDict]:
    if not review_data:
        return []
    route_need_ids = set(route.care_need_ids)
    result: list[JsonDict] = []
    for raw in review_data.get("findings", []):
        if not isinstance(raw, dict):
            continue
        if str(raw.get("target_stage") or "") != "service_identification":
            continue
        finding_need_ids = {
            str(need_id) for need_id in raw.get("care_need_ids", []) if str(need_id)
        }
        if not finding_need_ids or finding_need_ids.intersection(route_need_ids):
            result.append(dict(raw))
    return result


SYSTEM_PROMPT = SERVICE_SELECTION_PROMPT

__all__ = ["SYSTEM_PROMPT", "ServiceIdentificationAgent"]
