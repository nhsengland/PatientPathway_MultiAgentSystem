"""Clinical integration, deterministic validation and frozen handoff nodes."""

from __future__ import annotations

from pathway_agent.clinical_plan.agents.mdt_plan_integrator.agent import (
    MDTPlanIntegratorAgent,
)
from pathway_agent.clinical_plan.domain.clinical_handoff import (
    build_frozen_clinical_handoff,
)
from pathway_agent.clinical_plan.domain.clinical_semantics import (
    require_semantic_validation,
    validate_integrated_plan_semantics,
)
from pathway_agent.clinical_plan.domain.final_plan_validation import (
    validate_final_plan,
)
from pathway_agent.clinical_plan.graph.nodes.specialists import ordered_contributions
from pathway_agent.clinical_plan.graph.state import ClinicalGraphState
from pathway_agent.clinical_plan.result import IntegratedTreatmentPlanResult
from pathway_agent.shared.validation import LLMResponseError


def integrate_mdt_plan(state: ClinicalGraphState, llm_client) -> dict:
    plan = MDTPlanIntegratorAgent(llm_client=llm_client).run(
        state["patient_state"],
        state["service_result"],
        state["team"],
        ordered_contributions(state),
        state["pathway_frame"],
        state["audits"][-1],
    )
    return {"final_plan": plan}


def validate_integrated_plan(state: ClinicalGraphState) -> dict:
    contributions = ordered_contributions(state)
    validation = validate_final_plan(
        state["final_plan"],
        pathway_frame=state["pathway_frame"],
        contributions=contributions,
        final_audit=state["audits"][-1],
    )
    if not validation.valid:
        raise LLMResponseError(
            "FinalPlanValidator rejected the integrated plan: "
            + "; ".join(validation.errors)
        )
    return {"final_validation": validation}


def semantic_firewall(state: ClinicalGraphState) -> dict:
    candidate_activities = [
        activity
        for contribution in ordered_contributions(state)
        for activity in contribution.recommended_activities
    ]
    validation = require_semantic_validation(
        validate_integrated_plan_semantics(
            state["pathway_frame"],
            state["final_plan"],
            candidate_activities=candidate_activities,
        )
    )
    return {"semantic_validation": validation}


def build_frozen_handoff(state: ClinicalGraphState) -> dict:
    handoff = build_frozen_clinical_handoff(
        pathway_frame=state["pathway_frame"],
        service_result=state["service_result"],
        final_plan=state["final_plan"],
        planning_anchor=state.get("planning_anchor"),
        semantic_validation=state["semantic_validation"],
    )
    return {"frozen_handoff": handoff}


def build_clinical_result(state: ClinicalGraphState) -> dict:
    final_audit = state["audits"][-1]
    warnings = _dedupe(
        [
            *state["service_result"].clinician_review_items,
            *state["pathway_frame"].missing_information,
            *state["pathway_frame"].clinician_review_items,
            *[
                item
                for audit in state["audits"]
                for item in audit.clinician_review_items
            ],
            *[
                finding.required_correction
                for finding in final_audit.findings
                if finding.severity != "blocking"
            ],
        ]
    )
    result = IntegratedTreatmentPlanResult(
        patient_state=state["patient_state"],
        pathway_frame=state["pathway_frame"],
        service_identification=state["service_result"],
        team=state["team"],
        specialist_contributions=ordered_contributions(state),
        pathway_coverage_audit_history=state["audits"],
        audit_correction_history=state["correction_history"],
        final_plan=state["final_plan"],
        final_validation=state["final_validation"],
        semantic_validation=state["semantic_validation"],
        frozen_resource_handoff=state["frozen_handoff"],
        warnings=warnings,
    )
    return {"result": result, "warnings": warnings, "error": None}


def _dedupe(values) -> list[str]:
    return list(
        dict.fromkeys(str(item).strip() for item in values if str(item).strip())
    )
