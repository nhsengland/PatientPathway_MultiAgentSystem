"""Deterministic population eligibility for service-identification candidates."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from enum import Enum
from typing import Any

from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.clinical_plan.infrastructure.clinical_registry import (
    ServiceDefinition,
)

_AGE_PATTERN = re.compile(
    r"(?P<years>\d+(?:\.\d+)?)\s*(?:years?|yrs?|y(?:/o)?|years?\s+old)?",
    re.IGNORECASE,
)


class PopulationClass(str, Enum):
    """The only population distinction used for service eligibility."""

    ADULT = "adult"
    PAEDIATRIC = "paediatric"
    UNKNOWN = "unknown"


def parse_age_years(value: Any) -> float | None:
    """Parse a numeric age or a simple years expression without inference."""

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        years = float(value)
    elif isinstance(value, str):
        match = _AGE_PATTERN.fullmatch(value.strip())
        if match is None:
            return None
        years = float(match.group("years"))
    else:
        return None
    if not math.isfinite(years) or years < 0:
        return None
    return years


def classify_population(patient_state: PatientState) -> PopulationClass:
    """Classify from ``patient_information.age`` only."""

    age_years = parse_age_years(patient_state.patient_information.get("age"))
    if age_years is None:
        return PopulationClass.UNKNOWN
    if age_years < 18:
        return PopulationClass.PAEDIATRIC
    return PopulationClass.ADULT


def eligible_services(
    patient_state: PatientState,
    services: Iterable[ServiceDefinition],
) -> list[ServiceDefinition]:
    """Exclude dedicated paediatric services only for a known adult."""

    rows = list(services)
    if classify_population(patient_state) != PopulationClass.ADULT:
        return rows
    return [service for service in rows if not service.paediatric]


def eligible_service_codes(
    patient_state: PatientState,
    services: Iterable[ServiceDefinition],
) -> set[str]:
    return {service.code for service in eligible_services(patient_state, services)}


__all__ = [
    "PopulationClass",
    "classify_population",
    "eligible_service_codes",
    "eligible_services",
    "parse_age_years",
]
