"""Deterministic validation for service-identification results."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents.service_identification.output_schema import (
    _candidate_summary,
)
from pathway_agent.clinical_plan.agents.service_identification.parser import (
    _service_activation_condition,
)
from pathway_agent.clinical_plan.domain.pathway.policy import (
    eligible_service_candidates,
    route_service_requirements,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareNeedRequiredness,
    ClinicalPathwayFrame,
)
from pathway_agent.clinical_plan.domain.services.schemas import (
    SelectedService,
    ServiceIdentificationResult,
    ServiceInvolvementStatus,
)
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import LLMResponseError


def validate_care_need_coverage(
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
    active_need_ids = {need.need_id for need in pathway_frame.active_service_needs()}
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
                        item.involvement_status == ServiceInvolvementStatus.CONDITIONAL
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
                assignment_owners.setdefault(need_id, []).append(assignment.agent_id)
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


def validate_distinct_capabilities(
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


def validate_route_service_requirements(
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
                service for service in services if need_id in service.covers_need_ids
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
