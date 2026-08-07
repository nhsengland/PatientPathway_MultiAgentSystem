"""Type-check canonical clinical data into a PatientState."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pathway_agent.clinical_plan.domain.patient.schemas import PatientState
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError


def normalise_patient_input(raw_patient_input: JsonDict) -> PatientState:
    """Perform field normalisation only; no diagnosis or risk inference."""

    clinical = _required_dict(
        raw_patient_input,
        "clinical_information_input",
        "patient input",
    )
    if "management_plan" in clinical:
        raise SchemaValidationError(
            "clinical_information_input.management_plan is not supported by "
            f"schema {SCHEMA_VERSION}"
        )
    state = PatientState(
        case_id=_required_text(raw_patient_input, "case_id", "patient input"),
        note_subject=str(raw_patient_input.get("note_subject") or "").strip(),
        note_type=str(raw_patient_input.get("note_type") or "").strip(),
        clerking_information=deepcopy(
            _required_dict(
                clinical, "clerking_information", "clinical_information_input"
            )
        ),
        patient_information=deepcopy(
            _required_dict(
                clinical, "patient_information", "clinical_information_input"
            )
        ),
        chief_complaint=str(clinical.get("chief_complaint") or "").strip(),
        history_information=deepcopy(
            _required_dict(
                clinical, "history_information", "clinical_information_input"
            )
        ),
        examination_information=deepcopy(
            _required_dict(
                clinical, "examination_information", "clinical_information_input"
            )
        ),
        preliminary_diagnosis=_required_string_list(
            clinical,
            "preliminary_diagnosis",
            "clinical_information_input",
        ),
    )
    state.validate()
    return state


def _required_dict(data: JsonDict, key: str, location: str) -> JsonDict:
    value = data.get(key)
    if not isinstance(value, dict):
        raise SchemaValidationError(f"{location}.{key} must be a JSON object")
    return value


def _required_text(data: JsonDict, key: str, location: str) -> str:
    value = str(data.get(key) or "").strip()
    if not value:
        raise SchemaValidationError(f"{location}.{key} is required")
    return value


def _required_string_list(data: JsonDict, key: str, location: str) -> list[str]:
    values = _string_list(data.get(key), f"{location}.{key}")
    if not values:
        raise SchemaValidationError(f"{location}.{key} must not be empty")
    return values


def _string_list(value: Any, location: str) -> list[str]:
    if not isinstance(value, list):
        raise SchemaValidationError(f"{location} must be a JSON array")
    result = [str(item).strip() for item in value]
    if any(not item for item in result):
        raise SchemaValidationError(f"{location} cannot contain empty items")
    return result
