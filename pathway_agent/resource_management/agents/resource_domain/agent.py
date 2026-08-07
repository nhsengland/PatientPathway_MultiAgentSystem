"""Executable MCP-grounded resource-domain Agents."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping
from typing import Any, ClassVar, cast

from pathway_agent.resource_management.agents._shared.contracts import (
    PromptAgentRun,
    ResourceDomainContribution,
)
from pathway_agent.resource_management.agents._shared.runtime import (
    MCPQuery,
    PromptRunner,
    canonical_hash,
    mapping,
    maybe_await,
)
from pathway_agent.resource_management.agents.resource_domain.output_schema import (
    REQUIRED_OUTPUT as DOMAIN_REQUIRED_OUTPUT,
)
from pathway_agent.resource_management.agents.resource_domain.parser import (
    parse_domain_request,
)
from pathway_agent.resource_management.agents.resource_domain.prompt import (
    SYSTEM_PROMPT_TEMPLATE,
)
from pathway_agent.resource_management.agents.resource_domain.validators import (
    candidate_resource_ids,
    mcp_evidence,
    validate_mcp_identity,
)


class DomainPromptRunner(PromptRunner):
    """Safe two-phase MCP acquisition plus domain LLM ranking."""

    RESOURCE_KINDS: ClassVar[frozenset[str]]
    RESOURCE_DOMAIN: ClassVar[str]
    RESOURCE_DOMAIN_BY_KIND: ClassVar[Mapping[str, str]] = {}
    TOOL_WHITELIST: ClassVar[frozenset[str]] = frozenset(
        {
            "list_candidate_resources",
            "get_capacity_calendar",
            "get_existing_allocations",
            "get_wait_distribution",
        }
    )

    async def run(
        self,
        *,
        activity: Mapping[str, Any],
        requirement: Mapping[str, Any],
        mcp_query: MCPQuery,
        scenario_id: str,
        expected_snapshot_id: str,
        start_slot: int = 0,
        end_slot: int = 672,
        priority_class: str | None = None,
        professional_context: Mapping[str, Any] | None = None,
    ) -> PromptAgentRun[ResourceDomainContribution]:
        request = parse_domain_request(
            activity=activity,
            requirement=requirement,
            accepted_resource_kinds=self.RESOURCE_KINDS,
            default_resource_domain=self.RESOURCE_DOMAIN,
            resource_domain_by_kind=self.RESOURCE_DOMAIN_BY_KIND,
            agent_id=self.AGENT_ID,
            scenario_id=scenario_id,
            expected_snapshot_id=expected_snapshot_id,
            start_slot=start_slot,
            end_slot=end_slot,
        )
        activity_data = request.activity
        requirement_data = request.requirement
        activity_id = request.activity_id
        requirement_id = request.requirement_id
        resource_kind = request.resource_kind
        resource_domain = request.resource_domain
        resource_type = request.resource_type
        candidate_response = await self._invoke_mcp(
            mcp_query,
            "list_candidate_resources",
            request.discovery_arguments,
        )
        validate_mcp_identity(
            candidate_response,
            scenario_id=scenario_id,
            expected_snapshot_id=expected_snapshot_id,
        )
        candidate_ids = candidate_resource_ids(candidate_response)
        explicit_candidate_values = requirement_data.get("candidate_resource_ids", ())
        if explicit_candidate_values:
            if not isinstance(explicit_candidate_values, (list, tuple, set, frozenset)):
                raise ValueError("candidate_resource_ids must be an array")
            explicit_candidates = {str(value) for value in explicit_candidate_values}
            candidate_ids = tuple(
                value for value in candidate_ids if value in explicit_candidates
            )

        operational_responses: list[tuple[str, Mapping[str, Any]]] = []
        if candidate_ids:
            interval_arguments = {
                "resource_ids": list(candidate_ids),
                "start_slot": start_slot,
                "end_slot": end_slot,
                "scenario_id": scenario_id,
            }
            capacity_response, allocation_response = await asyncio.gather(
                self._invoke_mcp(
                    mcp_query,
                    "get_capacity_calendar",
                    interval_arguments,
                ),
                self._invoke_mcp(
                    mcp_query,
                    "get_existing_allocations",
                    interval_arguments,
                ),
            )
            operational_responses.extend(
                [
                    ("get_capacity_calendar", capacity_response),
                    ("get_existing_allocations", allocation_response),
                ]
            )
        wait_arguments = {
            "resource_domain": resource_domain,
            "resource_type": (
                str(resource_type).strip().lower()
                if resource_type is not None
                else None
            ),
            "priority_class": priority_class,
            "scenario_id": scenario_id,
        }
        wait_response = await self._invoke_mcp(
            mcp_query,
            "get_wait_distribution",
            wait_arguments,
        )
        operational_responses.append(("get_wait_distribution", wait_response))
        for _, response in operational_responses:
            validate_mcp_identity(
                response,
                scenario_id=scenario_id,
                expected_snapshot_id=expected_snapshot_id,
            )

        evidence_catalog = [
            mcp_evidence("list_candidate_resources", candidate_response)
        ] + [
            mcp_evidence(tool_name, response)
            for tool_name, response in operational_responses
        ]
        evidence_ids = {str(item["evidence_id"]) for item in evidence_catalog}
        contribution_id = (
            "contrib-"
            + canonical_hash(
                {
                    "agent_id": self.AGENT_ID,
                    "activity_id": activity_id,
                    "requirement_id": requirement_id,
                    "snapshot_id": expected_snapshot_id,
                }
            )[:24]
        )
        payload = {
            "activity": activity_data,
            "resource_requirement": requirement_data,
            "scenario_id": scenario_id,
            "expected_snapshot_id": expected_snapshot_id,
            "query_window": {
                "start_slot": start_slot,
                "end_slot": end_slot,
            },
            "expected_contribution_id": contribution_id,
            "candidate_resource_ids": list(candidate_ids),
            "mcp_evidence": evidence_catalog,
            "professional_context": mapping(
                professional_context or {}, "professional_context"
            ),
            "immutable_duration_notice": (
                "activity execution duration is supplied context and cannot be "
                "replaced by resource occupancy or wait evidence"
            ),
        }

        evidence_id_order = [str(item["evidence_id"]) for item in evidence_catalog]

        def normalise_locked_fields(raw: Mapping[str, Any]) -> Mapping[str, Any]:
            """Bind valid model-ranked candidates to acquired MCP provenance."""

            candidate = dict(raw)
            options = candidate.get("options")
            if not isinstance(options, (list, tuple)):
                return candidate
            normalised_options = []
            for rank, item in enumerate(options, start=1):
                if not isinstance(item, Mapping):
                    normalised_options.append(item)
                    continue
                option = dict(item)
                option["requirement_id"] = requirement_id
                option["rank"] = rank
                supplied_evidence = option.get("evidence_ids")
                valid_evidence = (
                    [
                        str(evidence_id)
                        for evidence_id in supplied_evidence
                        if str(evidence_id) in evidence_ids
                    ]
                    if isinstance(supplied_evidence, (list, tuple))
                    else []
                )
                option["evidence_ids"] = (
                    list(dict.fromkeys(valid_evidence))
                    if valid_evidence
                    else evidence_id_order
                )
                normalised_options.append(option)
            candidate["options"] = normalised_options
            return candidate

        def validate(output: ResourceDomainContribution) -> None:
            if output.contribution_id != contribution_id:
                raise ValueError("domain contribution ID is not the expected ID")
            if output.activity_id != activity_id:
                raise ValueError("domain contribution references another activity")
            if output.requirement_id != requirement_id:
                raise ValueError("domain contribution references another requirement")
            if output.agent_id != self.AGENT_ID:
                raise ValueError("domain contribution has an unexpected agent_id")
            if output.resource_kind != resource_kind:
                raise ValueError("domain contribution changed resource_kind")
            option_resources = {option.resource_id for option in output.options}
            if not option_resources.issubset(set(candidate_ids)):
                raise ValueError("domain contribution invented a resource")
            for option in output.options:
                if option.requirement_id != requirement_id:
                    raise ValueError("domain option changed requirement_id")
                if not set(option.evidence_ids).issubset(evidence_ids):
                    raise ValueError("domain option invented an evidence ID")
                if (
                    option.candidate_start_slot is not None
                    and not start_slot <= option.candidate_start_slot < end_slot
                ):
                    raise ValueError(
                        "candidate start lies outside the queried interval"
                    )
                if (
                    option.candidate_end_slot is not None
                    and not start_slot < option.candidate_end_slot <= end_slot
                ):
                    raise ValueError("candidate end lies outside the queried interval")

        return await self._execute(
            agent_id=self.AGENT_ID,
            stage=f"resource_domain_{resource_domain}",
            payload=payload,
            output_model=ResourceDomainContribution,
            validate_output=validate,
            normalise_locked_fields=normalise_locked_fields,
        )

    async def _invoke_mcp(
        self,
        callback: MCPQuery,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if tool_name not in self.TOOL_WHITELIST:
            raise ValueError(f"{self.AGENT_ID} cannot call MCP tool {tool_name}")
        if inspect.iscoroutinefunction(callback):
            response = await callback(tool_name, arguments)
        else:
            response = await asyncio.to_thread(callback, tool_name, dict(arguments))
            response = await maybe_await(response)
        if not isinstance(response, Mapping):
            raise ValueError(f"MCP tool {tool_name} must return one JSON object")
        return cast(Mapping[str, Any], response)


class BedAgent(DomainPromptRunner):
    AGENT_ID = "bed_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="BedAgent",
        domain_description="ward placement and bed capability",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-bed-v1.1"
    RESOURCE_KINDS = frozenset({"ward_bed", "other"})
    RESOURCE_DOMAIN = "bed"
    RESOURCE_DOMAIN_BY_KIND: ClassVar[Mapping[str, str]] = {
        "ward_bed": "bed",
        # ``care_location`` currently compiles to the generic ``other`` kind;
        # it is still professionally assessed by the bed/placement domain.
        "other": "bed",
    }


class CriticalCareAgent(DomainPromptRunner):
    AGENT_ID = "critical_care_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="CriticalCareAgent",
        domain_description="critical-care placement and acuity capability",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-critical-care-v1.1"
    RESOURCE_KINDS = frozenset({"critical_care_bed"})
    RESOURCE_DOMAIN = "critical_care"


class ProcedureRecoveryAgent(DomainPromptRunner):
    AGENT_ID = "procedure_recovery_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="ProcedureRecoveryAgent",
        domain_description="procedure space, theatre and recovery resources",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-procedure-recovery-v1.1"
    RESOURCE_KINDS = frozenset({"theatre", "pacu_bay"})
    RESOURCE_DOMAIN = "procedure"
    RESOURCE_DOMAIN_BY_KIND: ClassVar[Mapping[str, str]] = {
        "theatre": "procedure",
        "pacu_bay": "recovery",
    }


class ImagingAgent(DomainPromptRunner):
    AGENT_ID = "imaging_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="ImagingAgent",
        domain_description="diagnostic imaging modality and reporting pathway",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-imaging-v1.1"
    RESOURCE_KINDS = frozenset({"imaging"})
    RESOURCE_DOMAIN = "imaging"


class LaboratoryAgent(DomainPromptRunner):
    AGENT_ID = "laboratory_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="LaboratoryAgent",
        domain_description="laboratory processing resources",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-laboratory-v1.1"
    RESOURCE_KINDS = frozenset({"laboratory"})
    RESOURCE_DOMAIN = "laboratory"


class WorkforceMonitoringAgent(DomainPromptRunner):
    AGENT_ID = "workforce_monitoring_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="WorkforceMonitoringAgent",
        domain_description="workforce skill mix and monitoring equipment",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-workforce-monitoring-v1.1"
    RESOURCE_KINDS = frozenset({"workforce", "monitoring"})
    RESOURCE_DOMAIN = "workforce"
    RESOURCE_DOMAIN_BY_KIND: ClassVar[Mapping[str, str]] = {
        "workforce": "workforce",
        "monitoring": "monitoring",
    }


class PharmacyAgent(DomainPromptRunner):
    AGENT_ID = "pharmacy_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="PharmacyAgent",
        domain_description="pharmacy preparation and supply resources",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-pharmacy-v1.1"
    RESOURCE_KINDS = frozenset({"pharmacy"})
    RESOURCE_DOMAIN = "pharmacy"


class TransportAgent(DomainPromptRunner):
    AGENT_ID = "transport_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="TransportAgent",
        domain_description="patient and clinical transport resources",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-transport-v1.1"
    RESOURCE_KINDS = frozenset({"transport"})
    RESOURCE_DOMAIN = "transport"


class OutpatientAgent(DomainPromptRunner):
    AGENT_ID = "outpatient_agent"
    SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(
        agent_name="OutpatientAgent",
        domain_description="outpatient room and clinic resources",
    )
    REQUIRED_OUTPUT = DOMAIN_REQUIRED_OUTPUT
    PROMPT_VERSION = "resource-outpatient-v1.1"
    RESOURCE_KINDS = frozenset({"outpatient"})
    RESOURCE_DOMAIN = "outpatient"
