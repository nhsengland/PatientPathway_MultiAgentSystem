"""Canonical structured input consumed by clinical-plan agents."""

from __future__ import annotations

from dataclasses import dataclass

from pathway_agent.shared.serialization import JsonDict, to_jsonable
from pathway_agent.shared.validation import SCHEMA_VERSION, SchemaValidationError


@dataclass(slots=True)
class PatientState:
    """A type-checked view of the canonical clinical case format."""

    case_id: str
    note_subject: str
    note_type: str
    clerking_information: JsonDict
    patient_information: JsonDict
    chief_complaint: str
    history_information: JsonDict
    examination_information: JsonDict
    preliminary_diagnosis: list[str]
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if not self.case_id:
            raise SchemaValidationError("PatientState.case_id is required")
        if not self.preliminary_diagnosis:
            raise SchemaValidationError(
                "PatientState.preliminary_diagnosis must contain at least one item"
            )
        if any(not item for item in self.preliminary_diagnosis):
            raise SchemaValidationError(
                "PatientState.preliminary_diagnosis cannot contain empty items"
            )

    def to_dict(self) -> JsonDict:
        self.validate()
        return to_jsonable(self)
