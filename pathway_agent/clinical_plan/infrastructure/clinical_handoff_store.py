"""Atomic JSON persistence for the resource-agnostic clinical handoff."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from pathway_agent.clinical_plan.domain.clinical_handoff import (
    FrozenIntegratedClinicalPlanHandoffV1,
)
from pathway_agent.shared.paths import ARTIFACTS_ROOT
from pathway_agent.shared.validation import SchemaValidationError

INTEGRATED_CLINICAL_HANDOFF_ROOT = ARTIFACTS_ROOT / "integrated_clinical_handoffs"


def integrated_clinical_handoff_path(
    handoff: FrozenIntegratedClinicalPlanHandoffV1,
) -> Path:
    handoff.validate()
    return INTEGRATED_CLINICAL_HANDOFF_ROOT / f"{handoff.handoff_id}.json"


def save_integrated_clinical_handoff_json(
    handoff: FrozenIntegratedClinicalPlanHandoffV1,
    path: str | Path | None = None,
) -> Path:
    """Atomically persist one validated handoff and verify the written artifact."""

    handoff.validate()
    target = (
        Path(path) if path is not None else integrated_clinical_handoff_path(handoff)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                handoff.to_dict(),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    load_integrated_clinical_handoff_json(target)
    return target


def load_integrated_clinical_handoff_json(
    path: str | Path,
) -> FrozenIntegratedClinicalPlanHandoffV1:
    target = Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaValidationError(
            f"Cannot read integrated clinical handoff {target}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(
            "Integrated clinical handoff JSON must contain one object"
        )
    return FrozenIntegratedClinicalPlanHandoffV1.from_dict(payload)


__all__ = [
    "INTEGRATED_CLINICAL_HANDOFF_ROOT",
    "integrated_clinical_handoff_path",
    "load_integrated_clinical_handoff_json",
    "save_integrated_clinical_handoff_json",
]
