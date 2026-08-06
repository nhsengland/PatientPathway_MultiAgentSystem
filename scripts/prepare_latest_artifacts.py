"""Copy the newest publishable run outputs into ``artifacts/latest``.

Checkpoint and runtime databases stay ignored. The two stable JSON filenames
created here are the only artifact outputs eligible for Git tracking.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
LATEST_ROOT = ARTIFACTS_ROOT / "latest"


def _newest_file(directory: Path, pattern: str) -> Path:
    candidates = [path for path in directory.glob(pattern) if path.is_file()]
    if not candidates:
        raise FileNotFoundError(
            f"No artifact matched {pattern!r} in {directory.relative_to(PROJECT_ROOT)}"
        )
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


def _copy_valid_json(source: Path, destination: Path) -> None:
    with source.open(encoding="utf-8") as artifact_file:
        json.load(artifact_file)
    shutil.copy2(source, destination)
    print(
        f"Prepared {destination.relative_to(PROJECT_ROOT)} "
        f"from {source.relative_to(PROJECT_ROOT)} "
        f"({destination.stat().st_size} bytes)"
    )


def main() -> None:
    latest_clinical = _newest_file(
        ARTIFACTS_ROOT / "clinical_handoffs", "handoff-*.json"
    )
    latest_resource = _newest_file(
        ARTIFACTS_ROOT / "resource_plans", "resource-run-*.json"
    )

    LATEST_ROOT.mkdir(parents=True, exist_ok=True)
    _copy_valid_json(latest_clinical, LATEST_ROOT / "clinical-handoff.json")
    _copy_valid_json(latest_resource, LATEST_ROOT / "resource-plan.json")


if __name__ == "__main__":
    main()
