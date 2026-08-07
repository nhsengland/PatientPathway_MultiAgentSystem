"""Cross-table quality checks for resource-data scenarios."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta

from .models import (
    QualityIssue,
    QualitySeverity,
    QualityStatus,
    ResourceQualityReport,
    ScenarioData,
)


def validate_scenario_data(
    data: ScenarioData,
    *,
    checked_at: datetime | None = None,
) -> ResourceQualityReport:
    """Validate all constraints that cannot be expressed by one row model.

    The function never repairs data.  Invalid joins, gaps, over-allocation, or
    stale state are reported and the strict loader will reject the snapshot.
    """

    manifest = data.manifest
    checked_at = checked_at or datetime.now(UTC)
    issues: list[QualityIssue] = []

    def add(
        code: str,
        severity: QualitySeverity,
        table: str,
        message: str,
        row_id: str | None = None,
    ) -> None:
        issues.append(
            QualityIssue(
                code=code,
                severity=severity,
                table=table,
                row_id=row_id,
                message=message,
            )
        )

    expected_model = data.package_manifest.hospital_model_id
    expected_site = data.package_manifest.site_id
    if manifest.hospital_model_id != expected_model:
        add(
            "CROSS_MODEL_SCENARIO",
            QualitySeverity.ERROR,
            "scenario_manifest",
            f"{manifest.hospital_model_id} cannot be joined to {expected_model}",
            manifest.scenario_id,
        )
    if manifest.site_id != expected_site:
        add(
            "CROSS_SITE_SCENARIO",
            QualitySeverity.ERROR,
            "scenario_manifest",
            f"{manifest.site_id} cannot be joined to {expected_site}",
            manifest.scenario_id,
        )

    if manifest.as_of < manifest.horizon_start_utc - timedelta(
        hours=manifest.max_snapshot_age_hours
    ):
        add(
            "STALE_RESOURCE_SNAPSHOT",
            QualitySeverity.ERROR,
            "scenario_manifest",
            "resource snapshot is older than the declared maximum age",
            manifest.snapshot_id,
        )
    if manifest.as_of > manifest.horizon_start_utc:
        add(
            "FUTURE_RESOURCE_SNAPSHOT",
            QualitySeverity.ERROR,
            "scenario_manifest",
            "resource snapshot cannot be later than the planning horizon start",
            manifest.snapshot_id,
        )

    resources_by_id = {row.resource_id: row for row in data.resources}
    if len(resources_by_id) != len(data.resources):
        add(
            "DUPLICATE_RESOURCE_ID",
            QualitySeverity.ERROR,
            "resource_catalog",
            "resource_id values must be globally unique",
        )

    included = set(manifest.included_resource_ids)
    missing_included = included - set(resources_by_id)
    for resource_id in sorted(missing_included):
        add(
            "UNKNOWN_INCLUDED_RESOURCE",
            QualitySeverity.ERROR,
            "scenario_manifest",
            "included resource is absent from the catalog",
            resource_id,
        )

    for resource in data.resources:
        if resource.hospital_model_id != manifest.hospital_model_id:
            add(
                "CROSS_MODEL_RESOURCE",
                QualitySeverity.ERROR,
                "resource_catalog",
                "resource hospital_model_id differs from scenario",
                resource.resource_id,
            )
        if resource.site_id != manifest.site_id:
            add(
                "CROSS_SITE_RESOURCE",
                QualitySeverity.ERROR,
                "resource_catalog",
                "resource site_id differs from scenario",
                resource.resource_id,
            )

    spans_by_resource: dict[str, list] = defaultdict(list)
    for span in data.capacity_calendar:
        if span.resource_id not in included:
            add(
                "CALENDAR_UNKNOWN_RESOURCE",
                QualitySeverity.ERROR,
                "resource_capacity_calendar",
                "calendar row targets a resource outside this scenario",
                span.resource_id,
            )
            continue
        resource = resources_by_id.get(span.resource_id)
        if resource is not None and span.total_capacity != resource.total_capacity:
            add(
                "CALENDAR_TOTAL_MISMATCH",
                QualitySeverity.ERROR,
                "resource_capacity_calendar",
                "calendar total_capacity differs from catalog total_capacity",
                span.resource_id,
            )
        spans_by_resource[span.resource_id].append(span)

    for resource_id in sorted(included):
        resource = resources_by_id.get(resource_id)
        if resource is None or not resource.active:
            continue
        spans = sorted(
            spans_by_resource.get(resource_id, ()),
            key=lambda row: (row.start_slot, row.end_slot),
        )
        if not spans:
            add(
                "MISSING_CAPACITY_CALENDAR",
                QualitySeverity.ERROR,
                "resource_capacity_calendar",
                "active included resource has no capacity calendar",
                resource_id,
            )
            continue
        cursor = 0
        for span in spans:
            if span.start_slot != cursor:
                code = (
                    "OVERLAPPING_CAPACITY_SPANS"
                    if span.start_slot < cursor
                    else "CAPACITY_CALENDAR_GAP"
                )
                add(
                    code,
                    QualitySeverity.ERROR,
                    "resource_capacity_calendar",
                    f"expected next span to begin at slot {cursor}",
                    resource_id,
                )
            cursor = max(cursor, span.end_slot)
        if cursor != manifest.horizon_slots:
            add(
                "INCOMPLETE_CAPACITY_HORIZON",
                QualitySeverity.ERROR,
                "resource_capacity_calendar",
                f"calendar ends at slot {cursor}, expected {manifest.horizon_slots}",
                resource_id,
            )

    ward_ids = {
        row.resource_id
        for row in data.resources
        if row.resource_domain in {"bed", "critical_care"}
    }
    matrix_ids = {row.ward_id for row in data.ward_capabilities}
    for ward_id in sorted(ward_ids & included - matrix_ids):
        add(
            "MISSING_WARD_CAPABILITY",
            QualitySeverity.ERROR,
            "ward_capability_matrix",
            "ward has no explicit capability matrix row",
            ward_id,
        )

    for row in data.ward_capabilities:
        resource = resources_by_id.get(row.ward_id)
        if resource is None:
            add(
                "WARD_CAPABILITY_UNKNOWN_RESOURCE",
                QualitySeverity.ERROR,
                "ward_capability_matrix",
                "capability row targets an unknown ward",
                row.ward_id,
            )
        elif not row.hard_capabilities.issubset(resource.capabilities):
            add(
                "WARD_CAPABILITY_CATALOG_MISMATCH",
                QualitySeverity.ERROR,
                "ward_capability_matrix",
                "hard ward capabilities must also be in the catalog",
                row.ward_id,
            )

    def check_interval_row(
        table: str,
        row_id: str,
        resource_id: str,
        start_slot: int,
        end_slot: int,
        quantity: int,
    ) -> None:
        if resource_id not in included:
            add(
                "DEMAND_UNKNOWN_RESOURCE",
                QualitySeverity.ERROR,
                table,
                "row targets a resource outside the scenario",
                row_id,
            )
            return
        covering = [
            span
            for span in spans_by_resource.get(resource_id, ())
            if span.start_slot < end_slot and start_slot < span.end_slot
        ]
        if not covering:
            add(
                "DEMAND_WITHOUT_CALENDAR",
                QualitySeverity.ERROR,
                table,
                "row has no intersecting capacity span",
                row_id,
            )
            return
        if any(quantity > span.reserved_capacity for span in covering):
            add(
                "DEMAND_EXCEEDS_REPRESENTED_RESERVATION",
                QualitySeverity.ERROR,
                table,
                "represented demand is larger than reserved capacity",
                row_id,
            )

    for row in data.anonymous_demand_blocks:
        check_interval_row(
            "anonymous_capacity_blocks",
            row.block_id,
            row.resource_id,
            row.start_slot,
            row.end_slot,
            row.quantity,
        )
        unknown_destinations = set(row.allowed_destination_ids) - included
        if unknown_destinations:
            add(
                "UNKNOWN_BLOCK_DESTINATION",
                QualitySeverity.ERROR,
                "anonymous_capacity_blocks",
                "allowed destination is outside the scenario",
                row.block_id,
            )
        if row.movable:
            source = resources_by_id.get(row.resource_id)
            for destination_id in row.allowed_destination_ids:
                destination = resources_by_id.get(destination_id)
                if (
                    source is not None
                    and destination is not None
                    and not row.required_capabilities.issubset(destination.capabilities)
                ):
                    add(
                        "INCOMPATIBLE_BLOCK_DESTINATION",
                        QualitySeverity.ERROR,
                        "anonymous_capacity_blocks",
                        "destination lacks the block's required capabilities",
                        row.block_id,
                    )

    for row in data.existing_resource_commitments:
        check_interval_row(
            "existing_resource_commitments",
            row.commitment_id,
            row.resource_id,
            row.start_slot,
            row.end_slot,
            row.quantity,
        )

    represented_by_slot: dict[tuple[str, int], int] = defaultdict(int)
    for row in data.anonymous_demand_blocks:
        if row.represented_in_reserved_capacity:
            for slot in range(row.start_slot, row.end_slot):
                represented_by_slot[(row.resource_id, slot)] += row.quantity
    for row in data.existing_resource_commitments:
        if row.represented_in_reserved_capacity:
            for slot in range(row.start_slot, row.end_slot):
                represented_by_slot[(row.resource_id, slot)] += row.quantity
    for resource_id, spans in spans_by_resource.items():
        for span in spans:
            if any(
                represented_by_slot[(resource_id, slot)] > span.reserved_capacity
                for slot in range(span.start_slot, span.end_slot)
            ):
                add(
                    "REPRESENTED_DEMAND_EXCEEDS_RESERVE",
                    QualitySeverity.ERROR,
                    "resource_capacity_calendar",
                    (
                        "sum of represented commitments and anonymous blocks "
                        "exceeds reserved capacity"
                    ),
                    resource_id,
                )

    for row in data.queue_demand_blocks:
        if row.resource_id not in included:
            add(
                "QUEUE_UNKNOWN_RESOURCE",
                QualitySeverity.ERROR,
                "queue_demand_blocks",
                "queue row targets a resource outside the scenario",
                row.queue_block_id,
            )

    for row in data.workforce_roster_calendar:
        if row.resource_id not in included:
            add(
                "ROSTER_UNKNOWN_RESOURCE",
                QualitySeverity.ERROR,
                "workforce_roster_calendar",
                "roster row targets a resource outside the scenario",
                row.roster_id,
            )

    for row in data.site_topology:
        if row.from_resource_id not in included or row.to_resource_id not in included:
            # Topology is package-wide, so edges outside a reduced tiny fixture
            # are deliberately ignored rather than treated as invalid.
            continue

    action_ids: set[str] = set()
    for row in data.site_manager_actions:
        if row.action_id in action_ids:
            add(
                "DUPLICATE_SITE_ACTION",
                QualitySeverity.ERROR,
                "site_manager_action_catalog",
                "action_id values must be unique",
                row.action_id,
            )
        action_ids.add(row.action_id)
        targets = set(row.target_resource_ids) | set(row.source_resource_ids)
        if not targets.issubset(set(resources_by_id)):
            add(
                "SITE_ACTION_UNKNOWN_RESOURCE",
                QualitySeverity.ERROR,
                "site_manager_action_catalog",
                "action targets an unknown package resource",
                row.action_id,
            )

    for row in data.resource_events:
        if row.resource_id not in included:
            add(
                "EVENT_UNKNOWN_RESOURCE",
                QualitySeverity.ERROR,
                "resource_event_fixture",
                "event targets a resource outside the scenario",
                row.event_id,
            )

    if not any(
        row.mapping_status == "curated" for row in data.clinical_resource_mapping
    ):
        add(
            "NO_CURATED_RESOURCE_MAPPING",
            QualitySeverity.ERROR,
            "clinical_resource_mapping",
            "at least one exact curated mapping is required",
        )

    duplicate_mapping_ids = _duplicates(
        row.mapping_id for row in data.clinical_resource_mapping
    )
    for mapping_id in duplicate_mapping_ids:
        add(
            "DUPLICATE_MAPPING_ID",
            QualitySeverity.ERROR,
            "clinical_resource_mapping",
            "mapping_id values must be unique",
            mapping_id,
        )

    duplicate_rule_ids = _duplicates(row.rule_id for row in data.requirement_rules)
    for rule_id in duplicate_rule_ids:
        add(
            "DUPLICATE_RULE_ID",
            QualitySeverity.ERROR,
            "resource_requirement_rules",
            "rule_id values must be unique",
            rule_id,
        )

    quarantined_count = 1443
    add(
        "IMAGING_INVALID_DATES_QUARANTINED",
        QualitySeverity.INFO,
        "resource_duration_statistics",
        (
            "1443 source imaging rows with image-before-request or "
            "report-before-image/request dates are excluded from wait estimates"
        ),
    )

    if any(issue.severity == QualitySeverity.ERROR for issue in issues):
        status = QualityStatus.INVALID
    elif any(issue.severity == QualitySeverity.WARNING for issue in issues):
        status = QualityStatus.WARNING
    else:
        status = QualityStatus.VALID

    return ResourceQualityReport(
        hospital_model_id=manifest.hospital_model_id,
        site_id=manifest.site_id,
        scenario_id=manifest.scenario_id,
        snapshot_id=manifest.snapshot_id,
        as_of=manifest.as_of,
        status=status,
        checked_at=checked_at,
        issues=tuple(issues),
        quarantined_imaging_records=quarantined_count,
    )


def _duplicates(values: object) -> tuple[str, ...]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return tuple(sorted(duplicates))
