"""Derive the clinical team from validated service assignments."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    TeamMember,
    TeamRole,
)
from pathway_agent.clinical_plan.domain.pathway.schemas import RoutePlausibility
from pathway_agent.clinical_plan.domain.services.schemas import (
    ServiceIdentificationResult,
)
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ClinicalRegistry,
)


def derive_clinical_agent_team(
    case_id: str,
    service_result: ServiceIdentificationResult,
    registry: ClinicalRegistry,
) -> ClinicalAgentTeam:
    grouped: dict[str, dict[str, list[str]]] = {}
    priority_rank = {"critical": 0, "urgent": 1, "routine": 2}
    role_rank = {"lead": 0, "core": 1, "supporting": 2}
    for service in service_result.selected_services:
        item = grouped.setdefault(
            service.agent_code,
            {"roles": [], "priorities": [], "service_codes": []},
        )
        item["roles"].extend(
            "core"
            if assignment.team_role == "lead"
            and assignment.route_plausibility != RoutePlausibility.LEADING
            else assignment.team_role
            for assignment in service.route_assignments
        )
        item["priorities"].extend(
            assignment.priority for assignment in service.route_assignments
        )
        item["service_codes"].append(service.code)

    rows = []
    for agent_code, item in grouped.items():
        definition = registry.require_agent_for_code(agent_code)
        role_text = min(item["roles"], key=lambda value: role_rank[value])
        priority = min(item["priorities"], key=lambda value: priority_rank[value])
        rows.append(
            TeamMember(
                rank=0,
                agent_id=agent_code,
                agent_profile=definition.agent_profile(),
                team_role=TeamRole(role_text),
                clinical_priority=priority,
                service_codes=list(dict.fromkeys(item["service_codes"])),
            )
        )
    rows.sort(
        key=lambda member: (
            role_rank[member.team_role.value],
            priority_rank[member.clinical_priority],
            member.agent_id,
        )
    )
    for rank, member in enumerate(rows, start=1):
        member.rank = rank
    team = ClinicalAgentTeam(
        case_id=case_id,
        members=rows,
    )
    team.validate()
    return team
