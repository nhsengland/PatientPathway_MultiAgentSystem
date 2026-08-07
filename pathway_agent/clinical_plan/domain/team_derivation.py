"""Derive the clinical team from audited service assignments."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents._shared.models import (
    ClinicalAgentTeam,
    TeamMember,
    TeamRole,
)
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
    grouped: dict[str, dict] = {}
    priority_rank = {"critical": 0, "urgent": 1, "routine": 2}
    role_rank = {"lead": 0, "core": 1, "supporting": 2}
    for service in service_result.selected_services:
        for assignment in service.agent_assignments:
            item = grouped.setdefault(
                assignment.agent_id,
                {
                    "roles": [],
                    "priorities": [],
                    "responsibilities": [],
                    "service_ids": [],
                    "need_ids": [],
                    "accountable_need_ids": [],
                },
            )
            item["roles"].append(assignment.team_role)
            item["priorities"].append(service.priority)
            item["responsibilities"].append(assignment.responsibility)
            item["service_ids"].append(service.candidate_id)
            item["need_ids"].extend(assignment.owned_need_ids)
            item["accountable_need_ids"].extend(assignment.accountable_need_ids)

    rows = []
    for agent_id, item in grouped.items():
        definition = registry.require_agent(agent_id)
        role_text = min(item["roles"], key=lambda value: role_rank[value])
        priority = min(item["priorities"], key=lambda value: priority_rank[value])
        rows.append(
            TeamMember(
                rank=0,
                agent_id=agent_id,
                display_name=definition.display_name,
                specialty=definition.specialty,
                team_role=TeamRole(role_text),
                clinical_priority=priority,
                participation_reason=" | ".join(
                    dict.fromkeys(item["responsibilities"])
                ),
                service_candidate_ids=list(dict.fromkeys(item["service_ids"])),
                owned_need_ids=list(dict.fromkeys(item["need_ids"])),
                accountable_need_ids=list(dict.fromkeys(item["accountable_need_ids"])),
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
        team_summary=(
            "Team derived deterministically from registry-valid accountable service "
            "assignments selected by ServiceIdentificationAgent."
        ),
        assumptions=[],
    )
    team.validate()
    return team
