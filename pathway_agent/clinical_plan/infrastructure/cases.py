"""Clinical patient-case discovery and loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pathway_agent.shared.paths import DATA_ROOT, PROJECT_ROOT
from pathway_agent.shared.serialization import JsonDict, to_jsonable

CLINICAL_DATA_DIR = DATA_ROOT / "clinical_data"
DEFAULT_PATIENT_CASE = "clinical_data1.json"


@dataclass(frozen=True, slots=True)
class PatientCaseReference:
    """Index entry for a patient case JSON file."""

    case_id: str
    name: str
    path: str
    source: str
    note_subject: str = ""
    note_type: str = ""

    def to_dict(self) -> JsonDict:
        return to_jsonable(self)


def list_patient_cases() -> list[PatientCaseReference]:
    """List patient cases from ``data/clinical_data`` in numeric order."""

    references: list[PatientCaseReference] = []
    if not CLINICAL_DATA_DIR.exists():
        return references
    for path in sorted(CLINICAL_DATA_DIR.glob("*.json"), key=_case_sort_key):
        payload = _load_case_path(path)
        references.append(
            PatientCaseReference(
                case_id=str(payload.get("case_id") or path.stem),
                name=path.stem,
                path=str(path.relative_to(PROJECT_ROOT)),
                source="clinical_data",
                note_subject=str(payload.get("note_subject") or ""),
                note_type=str(payload.get("note_type") or ""),
            )
        )
    return references


def load_patient_case(
    case_id_or_name: str | Path = DEFAULT_PATIENT_CASE,
) -> JsonDict:
    """Load a patient case by case id, filename stem, filename, or relative path."""

    lookup = str(case_id_or_name).strip()
    if not lookup:
        raise ValueError("case_id_or_name must not be empty")

    direct_path = _resolve_direct_path(lookup)
    if direct_path is not None:
        return _load_case_path(direct_path)

    normalized_lookup = _normalise_lookup(lookup)
    for reference in list_patient_cases():
        candidates = {
            _normalise_lookup(reference.case_id),
            _normalise_lookup(reference.name),
            _normalise_lookup(Path(reference.path).name),
            _normalise_lookup(reference.path),
        }
        if normalized_lookup in candidates:
            return _load_case_path(PROJECT_ROOT / reference.path)

    raise FileNotFoundError(f"Patient case not found: {case_id_or_name}")


def _resolve_direct_path(lookup: str) -> Path | None:
    raw_path = Path(lookup).expanduser()
    candidates: list[Path] = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append(CLINICAL_DATA_DIR / raw_path)
        candidates.append(PROJECT_ROOT / raw_path)
    if raw_path.suffix.lower() != ".json":
        candidates.extend(path.with_suffix(".json") for path in list(candidates))

    clinical_root = CLINICAL_DATA_DIR.resolve()
    for candidate in candidates:
        resolved = candidate.resolve()
        if (
            resolved.is_relative_to(clinical_root)
            and resolved.exists()
            and resolved.is_file()
        ):
            return resolved
    return None


def _load_case_path(path: Path) -> JsonDict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Patient case file must contain a JSON object: {path}")
    if "clinical_information_input" not in payload:
        raise ValueError(
            f"Patient case file does not use the clinical case format: {path}"
        )
    return payload


def _normalise_lookup(value: str) -> str:
    return str(value).strip().lower().replace("\\", "/")


def _case_sort_key(path: Path) -> tuple[int, int | str]:
    suffix = path.stem.removeprefix("clinical_data")
    if path.stem.startswith("clinical_data") and suffix.isdigit():
        return (0, int(suffix))
    return (1, path.name.casefold())
