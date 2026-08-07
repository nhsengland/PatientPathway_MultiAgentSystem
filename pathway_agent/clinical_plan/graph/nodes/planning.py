"""Patient, pathway, service and team planning nodes."""

from __future__ import annotations

from langgraph.types import Overwrite

from pathway_agent.clinical_plan.agents.pathway_architect.agent import (
    ClinicalPathwayArchitectAgent,
)
from pathway_agent.clinical_plan.agents.service_identification.agent import (
    ServiceIdentificationAgent,
)
from pathway_agent.clinical_plan.domain.patient.normalisation import (
    normalise_patient_input,
)
from pathway_agent.clinical_plan.domain.team_derivation import (
    derive_clinical_agent_team,
)
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState
from pathway_agent.shared.validation import LLMResponseError


def validate_protocol_context(value: list[dict]) -> list[dict]:
    result: list[dict] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            raise LLMResponseError("protocol_context must contain objects")
        protocol_id = str(item.get("protocol_id") or "").strip()
        version = str(item.get("version") or "").strip()
        source = str(item.get("source") or "").strip()
        if not protocol_id or not version or not source:
            raise LLMResponseError(
                "Each protocol_context item requires protocol_id, version and source"
            )
        if protocol_id in seen:
            raise LLMResponseError(f"Duplicate protocol_id: {protocol_id}")
        seen.add(protocol_id)
        result.append(dict(item))
    return result


def normalise_patient(state: ClinicalGraphState) -> dict:
    return {
        "patient_state": normalise_patient_input(state["patient_input"]),
        "protocol_context": validate_protocol_context(
            state.get("protocol_context", [])
        ),
        "contributions": Overwrite({}),
        "audits": [],
        "correction_history": [],
        "audit_round": 0,
        "error": None,
    }


def clinical_pathway_architect(state: ClinicalGraphState, llm_client, registry) -> dict:
    pathway_frame = ClinicalPathwayArchitectAgent(
        llm_client=llm_client,
        registry=registry,
    ).run(
        state["patient_state"],
        protocol_context=state["protocol_context"],
    )
    return {"pathway_frame": pathway_frame}


def identify_services(state: ClinicalGraphState, llm_client, registry) -> dict:
    result = ServiceIdentificationAgent(
        registry=registry,
        llm_client=llm_client,
    ).run(state["patient_state"], state["pathway_frame"])
    return {"service_result": result}


def derive_agent_team(state: ClinicalGraphState, registry) -> dict:
    team = derive_clinical_agent_team(
        state["patient_state"].case_id,
        state["service_result"],
        registry,
    )
    return {"team": team, "contributions": Overwrite({})}
