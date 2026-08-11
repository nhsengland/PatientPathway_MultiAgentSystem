"""Build a committed pathway frame from strict Architect output."""

from __future__ import annotations

from typing import cast

from pathway_agent.clinical_plan.domain.pathway.schemas import (
    CareDeliveryMode,
    CareNeed,
    ClinicalPathwayFrame,
    ClinicalWorkType,
    LifecycleStage,
    PathwayRoute,
    PathwayStep,
    RoutePlausibility,
    TreatmentStrategy,
)
from pathway_agent.shared.serialization import JsonDict


def build_frame(case_id: str, data: JsonDict) -> ClinicalPathwayFrame:
    """Add deterministic identity and commit strict model output to the domain."""

    routes = [
        _build_route(item, route_index=route_index)
        for route_index, item in enumerate(
            cast(list[JsonDict], data["routes"]),
            start=1,
        )
    ]
    frame = ClinicalPathwayFrame(case_id=case_id, routes=routes)
    frame.validate()
    return frame


def _build_route(data: JsonDict, *, route_index: int) -> PathwayRoute:
    route_id = f"route_{route_index:03d}"
    route_condition = cast(str, data["activation_condition"]).strip()
    steps = [
        _build_step(
            item,
            route_id=route_id,
            step_index=step_index,
            route_condition=route_condition,
        )
        for step_index, item in enumerate(
            cast(list[JsonDict], data["steps"]),
            start=1,
        )
    ]
    return PathwayRoute(
        route_id=route_id,
        plausibility=RoutePlausibility(cast(str, data["plausibility"])),
        activation_condition=route_condition,
        primary_treatment_strategy=TreatmentStrategy(
            cast(str, data["primary_treatment_strategy"])
        ),
        route_narrative=cast(str, data["route_narrative"]).strip(),
        expected_endpoint=cast(str, data["expected_endpoint"]).strip(),
        steps=steps,
    )


def _build_step(
    data: JsonDict,
    *,
    route_id: str,
    step_index: int,
    route_condition: str,
) -> PathwayStep:
    step_id = f"{route_id}_step_{step_index:03d}"
    lifecycle_stage = LifecycleStage(cast(str, data["lifecycle_stage"]))
    care_needs = [
        _build_need(
            item,
            route_id=route_id,
            step_id=step_id,
            need_index=need_index,
            lifecycle_stage=lifecycle_stage,
            route_condition=route_condition,
        )
        for need_index, item in enumerate(
            cast(list[JsonDict], data["care_needs"]),
            start=1,
        )
    ]
    return PathwayStep(
        step_id=step_id,
        lifecycle_stage=lifecycle_stage,
        step_description=cast(str, data["step_description"]).strip(),
        care_delivery_mode=CareDeliveryMode(cast(str, data["care_delivery_mode"])),
        care_needs=care_needs,
    )


def _build_need(
    data: JsonDict,
    *,
    route_id: str,
    step_id: str,
    need_index: int,
    lifecycle_stage: LifecycleStage,
    route_condition: str,
) -> CareNeed:
    local_condition = cast(str, data["activation_condition"]).strip()
    evidence = list(
        dict.fromkeys(
            item.strip()
            for item in cast(list[str], data["supporting_patient_evidence"])
            if item.strip()
        )
    )
    return CareNeed(
        need_id=f"{step_id}_need_{need_index:03d}",
        clinical_purpose=cast(str, data["clinical_purpose"]).strip(),
        capability_description=cast(str, data["capability_description"]).strip(),
        work_type=ClinicalWorkType(cast(str, data["work_type"])).value,
        supporting_patient_evidence=evidence,
        activation_condition=_combined_condition(route_condition, local_condition),
        route_id=route_id,
        step_id=step_id,
        lifecycle_stage=lifecycle_stage,
    )


def _combined_condition(route_condition: str, local_condition: str) -> str:
    if not route_condition:
        return local_condition
    if not local_condition or route_condition.casefold() == local_condition.casefold():
        return route_condition
    return f"{route_condition}; within that route: {local_condition}"


__all__ = ["build_frame"]
