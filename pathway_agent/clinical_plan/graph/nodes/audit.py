"""Coverage audit and bounded correction nodes."""

from __future__ import annotations

from langgraph.types import Overwrite

from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.pathway_coverage_audit.agent import (
    PathwayCoverageAuditAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.domain.audit import AuditCorrectionHistory
from pathway_agent.clinical_plan.graph.nodes.specialists import ordered_contributions
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState


def pathway_coverage_audit(state: ClinicalGraphState, llm_client, registry) -> dict:
    round_number = state.get("audit_round", 0) + 1
    audits = list(state.get("audits", []))
    history = list(state.get("correction_history", []))
    audit = PathwayCoverageAuditAgent(
        registry=registry,
        llm_client=llm_client,
    ).run(
        round_number=round_number,
        patient_state=state["patient_state"],
        pathway_frame=state["pathway_frame"],
        service_result=state["service_result"],
        team=state["team"],
        contributions=ordered_contributions(state),
        protocol_context=state["protocol_context"],
        previous_audits=audits,
        correction_history=[item.to_dict() for item in history],
    )
    if history:
        previous_ids = set(history[-1].finding_ids)
        history[-1].resolved_finding_ids = sorted(
            previous_ids.intersection(audit.resolved_finding_ids)
        )
    return {
        "audit_round": round_number,
        "audits": [*audits, audit],
        "correction_history": history,
    }


def prepare_correction(state: ClinicalGraphState) -> dict:
    audit = state["audits"][-1]
    target_stage = earliest_target_stage(audit)
    target_agents = sorted(
        {
            agent_id
            for finding in audit.blocking_findings
            for agent_id in finding.target_agent_ids
        }
    )
    history = [
        *state.get("correction_history", []),
        AuditCorrectionHistory(
            round=state["audit_round"],
            target_stage=target_stage,
            target_agent_ids=target_agents,
            finding_ids=[finding.finding_id for finding in audit.blocking_findings],
        ),
    ]
    return {
        "correction_stage": target_stage,
        "correction_agent_ids": target_agents,
        "correction_history": history,
    }


def correct_architect(state: ClinicalGraphState, llm_client, registry) -> dict:
    corrected = ClinicalPathwayArchitectAgent(
        llm_client=llm_client,
        registry=registry,
    ).correct(
        state["patient_state"],
        state["pathway_frame"],
        state["audits"][-1],
        protocol_context=state["protocol_context"],
    )
    return {"pathway_frame": corrected, "contributions": Overwrite({})}


def correct_services(state: ClinicalGraphState, llm_client, registry) -> dict:
    corrected = ServiceIdentificationAgent(
        registry=registry,
        llm_client=llm_client,
    ).run(
        state["patient_state"],
        state["pathway_frame"],
        coverage_review=state["audits"][-1],
    )
    return {"service_result": corrected, "contributions": Overwrite({})}


def clinical_failure(state: ClinicalGraphState) -> dict:
    audit = state.get("audits", [])[-1] if state.get("audits") else None
    if audit is None:
        message = "clinical graph could not dispatch a required specialist"
    elif audit.blocking_findings:
        details = "; ".join(
            finding.required_correction for finding in audit.blocking_findings
        )
        message = (
            f"clinical plan remains blocked after three audits: {details}"
            if state.get("audit_round", 0) >= 3
            else details
        )
    else:
        message = "clinical graph reached an unsupported correction target"
    return {
        "error": {
            "stage": "pathway_coverage_audit",
            "code": "clinical_plan_blocked",
            "message": message,
        }
    }


def earliest_target_stage(audit) -> str:
    precedence = {
        "clinical_pathway_architect": 0,
        "service_identification": 1,
        "clinical_agent": 2,
        "clinician_review": 3,
    }
    return min(
        (finding.target_stage for finding in audit.blocking_findings),
        key=lambda stage: precedence[stage],
    )
