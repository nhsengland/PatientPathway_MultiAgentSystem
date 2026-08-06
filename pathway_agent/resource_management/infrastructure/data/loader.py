"""Load immutable DGH_AUTONOMOUS_SIM_V1 resource scenarios."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from pathway_agent.shared.paths import DATA_ROOT

from .errors import (
    ResourceDataIntegrityError,
    ResourceDataMissingError,
    ResourceDataValidationError,
    ResourceStateCompatibilityError,
)
from .models import (
    AnonymousDemandBlock,
    CapacityCalendarSpan,
    ClinicalResourceMapping,
    ExistingResourceCommitment,
    PackageManifest,
    QueueDemandBlock,
    ResourceDurationStatistic,
    ResourceEventFixture,
    ResourceQualityReport,
    ResourceRecord,
    ResourceRequirementRule,
    ResourceSnapshotView,
    ScenarioData,
    ScenarioDescriptor,
    ScenarioManifest,
    SiteManagerAction,
    SiteTopologyEdge,
    WardCapability,
    WorkforceRosterSpan,
)
from .qa import validate_scenario_data

DEFAULT_PACKAGE_ROOT = DATA_ROOT / "resource_data" / "DGH_AUTONOMOUS_SIM_V1"

_ModelT = TypeVar("_ModelT", bound=BaseModel)

_REFERENCE_MODELS: tuple[tuple[str, type[BaseModel]], ...] = (
    ("resource_catalog.json", ResourceRecord),
    ("ward_capability_matrix.json", WardCapability),
    ("clinical_resource_mapping.json", ClinicalResourceMapping),
    ("resource_requirement_rules.json", ResourceRequirementRule),
    ("resource_duration_statistics.json", ResourceDurationStatistic),
    ("site_topology.json", SiteTopologyEdge),
    ("site_manager_action_catalog.json", SiteManagerAction),
)

_SCENARIO_MODELS: tuple[tuple[str, type[BaseModel]], ...] = (
    ("resource_capacity_calendar.json", CapacityCalendarSpan),
    ("workforce_roster_calendar.json", WorkforceRosterSpan),
    ("anonymous_capacity_blocks.json", AnonymousDemandBlock),
    ("existing_resource_commitments.json", ExistingResourceCommitment),
    ("queue_demand_blocks.json", QueueDemandBlock),
    ("resource_event_fixture.json", ResourceEventFixture),
)


class ResourceScenarioLoader:
    """Load one whitelisted scenario and verify its immutable content hash."""

    def __init__(self, package_root: str | Path = DEFAULT_PACKAGE_ROOT) -> None:
        root = Path(package_root).expanduser().resolve()
        self._root = root
        self._package_manifest = self._load_model(
            self._safe_path("package_manifest.json"),
            PackageManifest,
        )

    @property
    def package_root(self) -> Path:
        return self._root

    @property
    def package_manifest(self) -> PackageManifest:
        return self._package_manifest

    @property
    def available_scenarios(self) -> tuple[str, ...]:
        return tuple(row.scenario_id for row in self._package_manifest.scenarios)

    def resolve_scenario(self, scenario_id: str) -> ScenarioDescriptor:
        requested = (
            self._package_manifest.default_scenario_id
            if scenario_id == self._package_manifest.package_id
            else scenario_id
        )
        for descriptor in self._package_manifest.scenarios:
            if descriptor.scenario_id == requested:
                return descriptor
        raise ResourceStateCompatibilityError(
            f"unknown or non-whitelisted resource scenario: {scenario_id}",
            details=self.available_scenarios,
        )

    def load(
        self,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
        *,
        strict: bool = True,
        verify_hash: bool = True,
    ) -> tuple[ScenarioData, ResourceQualityReport]:
        descriptor = self.resolve_scenario(scenario_id)
        scenario_root = self._safe_path("scenarios", descriptor.folder)
        manifest = self._load_model(
            self._safe_path(
                "scenarios",
                descriptor.folder,
                "scenario_manifest.json",
            ),
            ScenarioManifest,
        )
        if manifest.scenario_id != descriptor.scenario_id:
            raise ResourceStateCompatibilityError(
                "scenario descriptor and scenario manifest disagree",
                details=(descriptor.scenario_id, manifest.scenario_id),
            )
        if manifest.fixture_kind != descriptor.fixture_kind:
            raise ResourceStateCompatibilityError(
                "scenario fixture kind differs from the package manifest",
                details=(
                    descriptor.fixture_kind.value,
                    manifest.fixture_kind.value,
                ),
            )
        if manifest.expected_quality_status != descriptor.expected_quality_status:
            raise ResourceStateCompatibilityError(
                "scenario expected quality differs from package manifest"
            )

        reference_rows: dict[str, tuple[BaseModel, ...]] = {}
        for filename, model in _REFERENCE_MODELS:
            reference_rows[filename] = self._load_rows(
                self._safe_path("reference", filename),
                model,
            )

        scenario_rows: dict[str, tuple[BaseModel, ...]] = {}
        for filename, model in _SCENARIO_MODELS:
            scenario_rows[filename] = self._load_rows(
                self._safe_path("scenarios", descriptor.folder, filename),
                model,
            )

        if verify_hash:
            actual_hash = self._scenario_content_hash(scenario_root)
            if actual_hash != manifest.content_hash:
                raise ResourceDataIntegrityError(
                    "resource scenario content hash does not match its manifest",
                    details=(manifest.content_hash, actual_hash),
                )

        data = ScenarioData(
            package_manifest=self._package_manifest,
            manifest=manifest,
            resources=reference_rows["resource_catalog.json"],
            ward_capabilities=reference_rows["ward_capability_matrix.json"],
            clinical_resource_mapping=reference_rows["clinical_resource_mapping.json"],
            requirement_rules=reference_rows["resource_requirement_rules.json"],
            duration_statistics=reference_rows["resource_duration_statistics.json"],
            site_topology=reference_rows["site_topology.json"],
            site_manager_actions=reference_rows["site_manager_action_catalog.json"],
            capacity_calendar=scenario_rows["resource_capacity_calendar.json"],
            workforce_roster_calendar=scenario_rows["workforce_roster_calendar.json"],
            anonymous_demand_blocks=scenario_rows["anonymous_capacity_blocks.json"],
            existing_resource_commitments=scenario_rows[
                "existing_resource_commitments.json"
            ],
            queue_demand_blocks=scenario_rows["queue_demand_blocks.json"],
            resource_events=scenario_rows["resource_event_fixture.json"],
        )
        # Quality is a deterministic property of the immutable snapshot.  Use
        # its as-of timestamp rather than wall-clock time so identical MCP
        # reads are byte-stable.
        quality = validate_scenario_data(data, checked_at=manifest.as_of)
        if quality.status != manifest.expected_quality_status:
            raise ResourceDataValidationError(
                "observed resource quality differs from the fixture contract",
                details=(
                    f"expected={manifest.expected_quality_status.value}",
                    f"observed={quality.status.value}",
                ),
            )
        if strict and not quality.is_usable:
            compatibility_codes = {
                "CROSS_MODEL_SCENARIO",
                "CROSS_SITE_SCENARIO",
                "CROSS_MODEL_RESOURCE",
                "CROSS_SITE_RESOURCE",
                "STALE_RESOURCE_SNAPSHOT",
                "FUTURE_RESOURCE_SNAPSHOT",
            }
            error_type = (
                ResourceStateCompatibilityError
                if any(
                    row.code in compatibility_codes
                    for row in quality.issues
                    if row.severity.value == "error"
                )
                else ResourceDataValidationError
            )
            raise error_type(
                f"resource scenario {manifest.scenario_id} is not usable",
                details=tuple(
                    f"{row.code}: {row.message}"
                    for row in quality.issues
                    if row.severity.value == "error"
                ),
            )
        return data, quality

    def snapshot(
        self,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
        *,
        expected_hospital_model_id: str | None = None,
        expected_snapshot_id: str | None = None,
    ) -> ResourceSnapshotView:
        data, quality = self.load(scenario_id, strict=True)
        manifest = data.manifest
        if (
            expected_hospital_model_id is not None
            and expected_hospital_model_id != manifest.hospital_model_id
        ):
            raise ResourceStateCompatibilityError(
                "requested hospital model does not match the resource snapshot",
                details=(
                    expected_hospital_model_id,
                    manifest.hospital_model_id,
                ),
            )
        if (
            expected_snapshot_id is not None
            and expected_snapshot_id != manifest.snapshot_id
        ):
            raise ResourceStateCompatibilityError(
                "requested snapshot version is stale or incompatible",
                details=(expected_snapshot_id, manifest.snapshot_id),
            )
        included = set(manifest.included_resource_ids)
        return ResourceSnapshotView(
            hospital_model_id=manifest.hospital_model_id,
            site_id=manifest.site_id,
            scenario_id=manifest.scenario_id,
            snapshot_id=manifest.snapshot_id,
            as_of=manifest.as_of,
            timezone=manifest.timezone,
            horizon_start_utc=manifest.horizon_start_utc,
            horizon_end_utc=manifest.horizon_end_utc,
            slot_minutes=manifest.slot_minutes,
            horizon_slots=manifest.horizon_slots,
            quality_status=quality.status,
            content_hash=manifest.content_hash,
            resources=tuple(
                row for row in data.resources if row.resource_id in included
            ),
            capacity_calendar=data.capacity_calendar,
            workforce_roster_calendar=data.workforce_roster_calendar,
            existing_allocations=data.existing_resource_commitments,
            anonymous_demand_blocks=data.anonymous_demand_blocks,
            queue_demand_blocks=data.queue_demand_blocks,
            site_manager_actions=tuple(
                row
                for row in data.site_manager_actions
                if set(row.target_resource_ids).issubset(included)
                and set(row.source_resource_ids).issubset(included)
            ),
        )

    def canonical_snapshot(
        self,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
        *,
        expected_hospital_model_id: str | None = None,
        expected_snapshot_id: str | None = None,
    ) -> object:
        """Return the canonical v7 snapshot used by Phase-2 domain agents."""

        from .adapters import to_canonical_snapshot

        data, quality = self.load(scenario_id, strict=True)
        if (
            expected_hospital_model_id is not None
            and expected_hospital_model_id != data.manifest.hospital_model_id
        ):
            raise ResourceStateCompatibilityError(
                "requested hospital model does not match the resource snapshot",
                details=(
                    expected_hospital_model_id,
                    data.manifest.hospital_model_id,
                ),
            )
        if (
            expected_snapshot_id is not None
            and expected_snapshot_id != data.manifest.snapshot_id
        ):
            raise ResourceStateCompatibilityError(
                "requested snapshot version is stale or incompatible",
                details=(expected_snapshot_id, data.manifest.snapshot_id),
            )
        return to_canonical_snapshot(data, quality_status=quality.status)

    def canonical_mapping_rules(
        self,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> tuple[object, ...]:
        """Return exact compiler rules derived from the v2 mapping tables."""

        from .adapters import to_canonical_mapping_rules

        data, _ = self.load(scenario_id, strict=True)
        return to_canonical_mapping_rules(data)

    def _safe_path(self, *parts: str) -> Path:
        path = self._root.joinpath(*parts).resolve()
        if path != self._root and self._root not in path.parents:
            raise ResourceStateCompatibilityError(
                "resource package path traversal is not permitted"
            )
        return path

    def _read_json(self, path: Path) -> Any:
        if not path.is_file():
            raise ResourceDataMissingError(
                f"required resource package file is missing: {path.name}",
                details=(str(path.relative_to(self._root)),),
            )
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ResourceDataValidationError(
                f"cannot read valid JSON from {path.name}",
                details=(str(exc),),
            ) from exc

    def _load_model(self, path: Path, model: type[_ModelT]) -> _ModelT:
        try:
            return model.model_validate(self._read_json(path))
        except ValidationError as exc:
            raise ResourceDataValidationError(
                f"{path.name} does not match the strict v2 schema",
                details=tuple(
                    f"{'.'.join(map(str, row['loc']))}: {row['msg']}"
                    for row in exc.errors()
                ),
            ) from exc

    def _load_rows(
        self,
        path: Path,
        model: type[_ModelT],
    ) -> tuple[_ModelT, ...]:
        payload = self._read_json(path)
        if not isinstance(payload, dict) or set(payload) != {
            "schema_version",
            "rows",
        }:
            raise ResourceDataValidationError(
                f"{path.name} must contain only schema_version and rows"
            )
        if payload["schema_version"] != "2.0.0":
            raise ResourceDataValidationError(
                f"{path.name} must use schema_version 2.0.0"
            )
        if not isinstance(payload["rows"], list):
            raise ResourceDataValidationError(f"{path.name} rows must be a JSON array")
        try:
            return tuple(model.model_validate(row) for row in payload["rows"])
        except ValidationError as exc:
            raise ResourceDataValidationError(
                f"{path.name} contains an invalid typed row",
                details=tuple(
                    f"{'.'.join(map(str, row['loc']))}: {row['msg']}"
                    for row in exc.errors()
                ),
            ) from exc

    def _scenario_content_hash(self, scenario_root: Path) -> str:
        digest = hashlib.sha256()
        paths = [
            self._safe_path("reference", filename)
            for filename in self._package_manifest.reference_files
        ]
        paths.extend(
            self._safe_path("scenarios", scenario_root.name, filename)
            for filename, _ in _SCENARIO_MODELS
        )
        for path in sorted(paths, key=lambda row: str(row.relative_to(self._root))):
            if not path.is_file():
                raise ResourceDataMissingError(
                    f"required resource package file is missing: {path.name}",
                    details=(str(path.relative_to(self._root)),),
                )
            relative = str(path.relative_to(self._root)).encode("utf-8")
            digest.update(len(relative).to_bytes(4, "big"))
            digest.update(relative)
            contents = path.read_bytes()
            digest.update(len(contents).to_bytes(8, "big"))
            digest.update(contents)
        return digest.hexdigest()
