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


def normalise_patient(state: ClinicalGraphState) -> dict:
    return {
        "patient_state": normalise_patient_input(state["patient_input"]),
        "contributions": Overwrite({}),
        "mdt_review_snapshot": {},
        "mdt_peer_review_opinions": Overwrite({}),
        "mdt_peer_review_panels": {},
        "mdt_route_revisions": Overwrite({}),
        "revised_contributions": {},
        "route_integration_inputs": {},
        "route_integrations": Overwrite({}),
        "error": None,
    }


def clinical_pathway_architect(state: ClinicalGraphState, llm_client) -> dict:
    pathway_frame = ClinicalPathwayArchitectAgent(
        llm_client=llm_client,
    ).run(state["patient_state"])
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
