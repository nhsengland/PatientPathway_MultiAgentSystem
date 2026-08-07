"""Conditional routes for bounded clinical audit correction."""

from __future__ import annotations

from langgraph.types import Send

from pathway_agent.clinical_plan.graph.state import ClinicalGraphState


async def route_after_audit(state: ClinicalGraphState) -> str:
    audit = state["audits"][-1]
    if audit.audit_status == "passed":
        return "integrate_mdt_plan"
    if state["audit_round"] >= 3:
        return "clinical_failure"
    return "prepare_correction"


async def route_correction(state: ClinicalGraphState) -> str | list[Send]:
    stage = state["correction_stage"]
    if stage == "clinical_pathway_architect":
        return "correct_architect"
    if stage == "service_identification":
        return "correct_services"
    if stage == "clinical_agent":
        audit = state["audits"][-1]
        findings_by_agent: dict[str, list[dict]] = {}
        for finding in audit.blocking_findings:
            for agent_id in finding.target_agent_ids:
                findings_by_agent.setdefault(agent_id, []).append(finding.to_dict())
        if not findings_by_agent:
            return "clinical_failure"
        return [
            Send(
                "correct_specialist",
                {
                    "patient_state": state["patient_state"],
                    "pathway_frame": state["pathway_frame"],
                    "service_result": state["service_result"],
                    "team": state["team"],
                    "contributions": state["contributions"],
                    "protocol_context": state["protocol_context"],
                    "specialist_agent_id": agent_id,
                    "specialist_findings": findings,
                },
            )
            for agent_id, findings in sorted(findings_by_agent.items())
        ]
    return "clinical_failure"


async def dispatch_specialists(state: ClinicalGraphState) -> list[Send] | str:
    members = state["team"].members
    if not members:
        return "clinical_failure"
    return [
        Send(
            "run_specialist",
            {
                "patient_state": state["patient_state"],
                "pathway_frame": state["pathway_frame"],
                "service_result": state["service_result"],
                "team": state["team"],
                "protocol_context": state["protocol_context"],
                "specialist_member": member,
            },
        )
        for member in members
    ]
