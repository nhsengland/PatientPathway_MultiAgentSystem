"""Typed state channels for the clinical planning graph."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from pathway_agent.clinical_plan.agents.schemas import SpecialistContribution
from pathway_agent.clinical_plan.result import IntegratedTreatmentPlanResult


def merge_contributions(
    left: dict[str, SpecialistContribution],
    right: dict[str, SpecialistContribution],
) -> dict[str, SpecialistContribution]:
    return {**left, **right}


class ClinicalGraphState(TypedDict, total=False):
    patient_input: dict[str, Any]
    protocol_context: list[dict[str, Any]]
    planning_anchor: Any
    patient_state: Any
    pathway_frame: Any
    service_result: Any
    team: Any
    contributions: Annotated[dict[str, SpecialistContribution], merge_contributions]
    audits: list[Any]
    correction_history: list[Any]
    audit_round: int
    correction_stage: str
    correction_agent_ids: list[str]
    final_plan: Any
    final_validation: Any
    semantic_validation: Any
    frozen_handoff: Any
    warnings: list[str]
    result: IntegratedTreatmentPlanResult
    error: dict[str, str] | None


class ClinicalGraphOutput(TypedDict, total=False):
    result: IntegratedTreatmentPlanResult
    error: dict[str, str] | None
