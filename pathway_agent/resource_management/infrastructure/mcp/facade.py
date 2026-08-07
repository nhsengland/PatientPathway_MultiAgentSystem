"""Read-only resource-data queries exposed through MCP."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pathway_agent.resource_management.infrastructure.data.loader import (
    DEFAULT_PACKAGE_ROOT,
    ResourceScenarioLoader,
)
from pathway_agent.resource_management.infrastructure.data.models import (
    CandidateResource,
    CandidateResourceResponse,
    CapacityCalendarResponse,
    ExistingAllocationsResponse,
    MappingResolution,
    RequirementRuleResponse,
    ResourceQualityReport,
    ResourceSnapshotView,
    ResponseMetadata,
    WaitDistributionResponse,
)


class ReadOnlyResourceFacade:
    """Whitelisted resource queries with exact matching only.

    No method accepts a filesystem path, SQL statement, write intent, or
    arbitrary predicate.  A package path can only be supplied by trusted
    runtime composition when constructing the facade.
    """

    def __init__(
        self,
        package_root: str | Path = DEFAULT_PACKAGE_ROOT,
        *,
        loader: ResourceScenarioLoader | None = None,
    ) -> None:
        self._loader = loader or ResourceScenarioLoader(package_root)

    @property
    def available_scenarios(self) -> tuple[str, ...]:
        return self._loader.available_scenarios

    def get_resource_snapshot(
        self,
        *,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
        expected_hospital_model_id: str | None = None,
        expected_snapshot_id: str | None = None,
    ) -> ResourceSnapshotView:
        return self._loader.snapshot(
            scenario_id,
            expected_hospital_model_id=expected_hospital_model_id,
            expected_snapshot_id=expected_snapshot_id,
        )

    def resolve_operational_codes(
        self,
        *,
        source_code_system: str,
        source_code: str,
        activity_type: str | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> MappingResolution:
        data, quality = self._loader.load(scenario_id, strict=True)
        normalised_system = source_code_system.strip().upper()
        normalised_code = source_code.strip()
        normalised_activity = (
            activity_type.strip().lower() if activity_type is not None else None
        )
        matches = tuple(
            row
            for row in data.clinical_resource_mapping
            if row.source_code_system == normalised_system
            and row.source_code == normalised_code
            and (
                normalised_activity is None
                or row.activity_type is None
                or row.activity_type.lower() == normalised_activity
            )
            and row.mapping_status == "curated"
        )
        return MappingResolution(
            metadata=self._metadata(data.manifest, quality),
            source_code_system=normalised_system,
            source_code=normalised_code,
            activity_type=normalised_activity,
            status="mapped" if matches else "unmapped",
            matches=matches,
        )

    def lookup_requirement_rules(
        self,
        *,
        code_system: str,
        code: str,
        activity_type: str | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> RequirementRuleResponse:
        data, quality = self._loader.load(scenario_id, strict=True)
        normalised_system = code_system.strip().upper()
        normalised_code = code.strip()
        normalised_activity = (
            activity_type.strip().lower() if activity_type is not None else None
        )
        rules = tuple(
            row
            for row in data.requirement_rules
            if row.match_code_system == normalised_system
            and row.match_code == normalised_code
            and (
                normalised_activity is None
                or row.activity_type.lower() == normalised_activity
            )
        )
        return RequirementRuleResponse(
            metadata=self._metadata(data.manifest, quality),
            code_system=normalised_system,
            code=normalised_code,
            activity_type=normalised_activity,
            rules=rules,
        )

    def list_candidate_resources(
        self,
        *,
        required_capabilities: Iterable[str],
        resource_domain: str | None = None,
        resource_type: str | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> CandidateResourceResponse:
        data, quality = self._loader.load(scenario_id, strict=True)
        included = set(data.manifest.included_resource_ids)
        required = frozenset(
            value.strip().lower() for value in required_capabilities if value.strip()
        )
        normalised_domain = (
            resource_domain.strip().lower() if resource_domain is not None else None
        )
        normalised_type = (
            resource_type.strip().lower() if resource_type is not None else None
        )
        candidates: list[CandidateResource] = []
        for resource in sorted(data.resources, key=lambda row: row.resource_id):
            if resource.resource_id not in included or not resource.active:
                continue
            if (
                normalised_domain is not None
                and resource.resource_domain != normalised_domain
            ):
                continue
            if (
                normalised_type is not None
                and resource.resource_type != normalised_type
            ):
                continue
            if not required.issubset(resource.capabilities):
                continue
            maximum_available = max(
                (
                    row.available_capacity
                    for row in data.capacity_calendar
                    if row.resource_id == resource.resource_id
                ),
                default=0,
            )
            candidates.append(
                CandidateResource(
                    resource=resource,
                    maximum_available_capacity=maximum_available,
                )
            )
        return CandidateResourceResponse(
            metadata=self._metadata(data.manifest, quality),
            required_capabilities=required,
            candidates=tuple(candidates),
        )

    def get_capacity_calendar(
        self,
        *,
        resource_ids: Iterable[str],
        start_slot: int = 0,
        end_slot: int = 672,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> CapacityCalendarResponse:
        if start_slot < 0 or end_slot > 672 or end_slot <= start_slot:
            raise ValueError("capacity calendar interval must be within [0, 672)")
        data, quality = self._loader.load(scenario_id, strict=True)
        requested = tuple(sorted(set(resource_ids)))
        included = set(data.manifest.included_resource_ids)
        if not set(requested).issubset(included):
            unknown = sorted(set(requested) - included)
            raise ValueError(
                f"resource IDs are outside the selected scenario: {unknown}"
            )
        rows = tuple(
            row
            for row in data.capacity_calendar
            if row.resource_id in requested
            and row.start_slot < end_slot
            and start_slot < row.end_slot
        )
        return CapacityCalendarResponse(
            metadata=self._metadata(data.manifest, quality),
            resource_ids=requested,
            rows=rows,
        )

    def get_existing_allocations(
        self,
        *,
        resource_ids: Iterable[str],
        start_slot: int = 0,
        end_slot: int = 672,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> ExistingAllocationsResponse:
        if start_slot < 0 or end_slot > 672 or end_slot <= start_slot:
            raise ValueError("allocation interval must be within [0, 672)")
        data, quality = self._loader.load(scenario_id, strict=True)
        requested = tuple(sorted(set(resource_ids)))
        included = set(data.manifest.included_resource_ids)
        if not set(requested).issubset(included):
            unknown = sorted(set(requested) - included)
            raise ValueError(
                f"resource IDs are outside the selected scenario: {unknown}"
            )
        commitments = tuple(
            row
            for row in data.existing_resource_commitments
            if row.resource_id in requested
            and row.start_slot < end_slot
            and start_slot < row.end_slot
        )
        anonymous_blocks = tuple(
            row
            for row in data.anonymous_demand_blocks
            if row.resource_id in requested
            and row.start_slot < end_slot
            and start_slot < row.end_slot
        )
        return ExistingAllocationsResponse(
            metadata=self._metadata(data.manifest, quality),
            resource_ids=requested,
            commitments=commitments,
            anonymous_blocks=anonymous_blocks,
        )

    def get_wait_distribution(
        self,
        *,
        resource_domain: str | None = None,
        resource_type: str | None = None,
        priority_class: str | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> WaitDistributionResponse:
        data, quality = self._loader.load(scenario_id, strict=True)
        domain = resource_domain.strip().lower() if resource_domain else None
        kind = resource_type.strip().lower() if resource_type else None
        priority = priority_class.strip().lower() if priority_class else None
        statistics = tuple(
            row
            for row in data.duration_statistics
            if (domain is None or row.resource_domain == domain)
            and (kind is None or row.resource_type == kind)
            and (priority is None or row.priority_class == priority)
        )
        return WaitDistributionResponse(
            metadata=self._metadata(data.manifest, quality),
            resource_domain=domain,
            resource_type=kind,
            priority_class=priority,
            statistics=statistics,
        )

    def get_resource_quality(
        self,
        *,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
        allow_invalid_fixture: bool = False,
    ) -> ResourceQualityReport:
        _, quality = self._loader.load(
            scenario_id,
            strict=not allow_invalid_fixture,
        )
        return quality

    @staticmethod
    def _metadata(manifest: object, quality: ResourceQualityReport) -> ResponseMetadata:
        return ResponseMetadata(
            hospital_model_id=manifest.hospital_model_id,
            site_id=manifest.site_id,
            scenario_id=manifest.scenario_id,
            snapshot_id=manifest.snapshot_id,
            as_of=manifest.as_of,
            quality_status=quality.status,
        )
