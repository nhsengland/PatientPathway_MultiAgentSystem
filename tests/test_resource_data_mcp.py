from __future__ import annotations

import itertools
import json
import shutil
from pathlib import Path

import pytest

from pathway_agent.clinical_plan.domain.clinical_handoff import (
    compute_clinical_plan_hash_v7,
)
from pathway_agent.resource_management.domain.compiler import OperationalPathwayCompiler
from pathway_agent.resource_management.domain.handoff_validation import (
    HandoffValidationError,
)
from pathway_agent.resource_management.domain.models import content_hash
from pathway_agent.resource_management.infrastructure.data.errors import (
    ResourceDataIntegrityError,
    ResourceDataMissingError,
    ResourceStateCompatibilityError,
)
from pathway_agent.resource_management.infrastructure.data.loader import (
    DEFAULT_PACKAGE_ROOT,
    ResourceScenarioLoader,
)
from pathway_agent.resource_management.infrastructure.data.models import QualityStatus
from pathway_agent.resource_management.infrastructure.mcp.facade import (
    ReadOnlyResourceFacade,
)
from pathway_agent.resource_management.infrastructure.mcp.planning import (
    ALLOWED_PLANNING_TOOLS,
    DurationEvidenceRole,
    ReadOnlyPlanningMCPService,
    create_planning_mcp_server,
)
from pathway_agent.resource_management.infrastructure.mcp.server import (
    ALLOWED_RESOURCE_TOOLS,
    MCPDependencyUnavailable,
    ReadOnlyResourceMCPService,
    create_mcp_server,
)


def _planning_handoff() -> dict:
    activities = [
        {
            "activity_id": "activity:surgery",
            "source_activity_id": "source:surgery",
            "care_need_id": "need:surgery",
            "activity_name": "Emergency laparotomy",
            "activity_type": "surgery",
            "route_ids": ["route:operative"],
            "phase_id": "phase:acute",
            "treatment_option_id": "option:operative",
            "responsible_agent_id": "general_surgeon_agent",
            "responsible_service": "General surgery",
            "responsible_service_codes": ["MSC:100"],
            "semantic_scope_key": "surgery|acute",
            "clinical_priority": "urgent",
            "priority_provenance": ["MSC:100"],
            "decision_status": "recommended",
            "activation_status": "active",
            "condition_id": "",
            "timing_text": "Urgent",
            "clinical_window": {
                "status": "RELATIVE_DEADLINE",
                "source_text": "Urgent",
                "earliest_start_offset_minutes": 0,
                "latest_finish_offset_minutes": 240,
            },
            "clinical_setting_or_location_need": "Acute hospital",
            "resource_requirements": ["Operating theatre"],
            "monitoring_requirements": [],
            "prerequisite_text": [],
            "activity_duration": {
                "status": "estimated",
                "minutes_per_occurrence": 30,
                "occurrence_count": 1,
                "estimation_rationale": (
                    "Clinical execution time under ideal resource availability."
                ),
            },
        },
        {
            "activity_id": "activity:ct",
            "source_activity_id": "source:ct",
            "care_need_id": "need:ct",
            "activity_name": "CT abdomen and pelvis",
            "activity_type": "diagnostic_imaging",
            "route_ids": ["route:operative"],
            "phase_id": "phase:acute",
            "treatment_option_id": "option:operative",
            "responsible_agent_id": "radiology_agent",
            "responsible_service": "Radiology",
            "responsible_service_codes": ["MSC:810"],
            "semantic_scope_key": "diagnostic_imaging|acute",
            "clinical_priority": "urgent",
            "priority_provenance": ["MSC:810"],
            "decision_status": "recommended",
            "activation_status": "active",
            "condition_id": "",
            "timing_text": "Before surgery",
            "clinical_window": {
                "status": "RELATIVE_DEADLINE",
                "source_text": "Before surgery",
                "earliest_start_offset_minutes": 0,
                "latest_finish_offset_minutes": 120,
            },
            "clinical_setting_or_location_need": "Imaging department",
            "resource_requirements": ["CT scanner"],
            "monitoring_requirements": [],
            "prerequisite_text": [],
            "activity_duration": {
                "status": "estimated",
                "minutes_per_occurrence": 30,
                "occurrence_count": 1,
                "estimation_rationale": (
                    "Clinical scan acquisition time without queue or reporting."
                ),
            },
        },
    ]
    handoff = {
        "schema_version": "7.0.0",
        "handoff_id": "pending",
        "pseudonymous_case_id": "case:planning-mcp",
        "source_plan_hash": "0" * 64,
        "semantic_validation_digest": "b" * 64,
        "planning_anchor": "2026-07-28T00:00:00Z",
        "timezone": "Europe/London",
        "simulation_only": True,
        "freeze_mode": "simulation_auto_frozen",
        "conditions": [],
        "route_graph": [
            {
                "route_id": "route:operative",
                "route_name": "Operative route",
                "route_type": "primary",
                "route_status": "active",
                "condition_id": "",
                "disposition": "execute",
                "treatment_option_id": "option:operative",
                "phase_ids": ["phase:acute"],
                "care_need_ids": [activity["care_need_id"] for activity in activities],
                "activity_ids": [activity["activity_id"] for activity in activities],
            }
        ],
        "activities": activities,
        "temporal_edges": [],
        "placement_envelopes": [],
        "unresolved_fields": [],
        "provenance": {"source": "planning_mcp_test"},
    }
    handoff["source_plan_hash"] = compute_clinical_plan_hash_v7(handoff)
    handoff["handoff_id"] = f"handoff-{handoff['source_plan_hash'][:20]}"
    return handoff


def test_default_alias_loads_complete_baseline_snapshot() -> None:
    loader = ResourceScenarioLoader()
    data, quality = loader.load("DGH_AUTONOMOUS_SIM_V1")
    snapshot = loader.snapshot("DGH_AUTONOMOUS_SIM_V1")

    assert data.manifest.scenario_id == "baseline_dgh_7d"
    assert quality.status == QualityStatus.VALID
    assert snapshot.horizon_slots == 672
    assert snapshot.slot_minutes == 15
    assert len(snapshot.resources) == 56
    wards = [
        row
        for row in snapshot.resources
        if row.resource_domain in {"bed", "critical_care"}
    ]
    assert len(wards) == 30
    assert sum(row.total_capacity for row in wards) == 597
    assert len({row.resource_id for row in wards}) == 30
    expected_capacity = {
        "DGH_PACU_MAIN": 8,
        "DGH_ULTRASOUND_POOL": 3,
        "DGH_PLAIN_RADIOGRAPHY_POOL": 3,
        "DGH_TELEMETRY_POOL": 16,
        "DGH_TRANSPORT_MONITOR_POOL": 4,
        "DGH_PORTER_POOL": 6,
        "DGH_WARD_MEDICAL_ESCALATION_FLEX_WARD_01": 15,
    }
    by_id = {row.resource_id: row for row in snapshot.resources}
    assert {
        resource_id: by_id[resource_id].total_capacity
        for resource_id in expected_capacity
    } == expected_capacity
    flex_rows = [
        row
        for row in snapshot.capacity_calendar
        if row.resource_id == "DGH_WARD_MEDICAL_ESCALATION_FLEX_WARD_01"
    ]
    assert all(row.open_capacity == 0 for row in flex_rows)


def test_every_resource_calendar_is_gap_free_for_672_slots() -> None:
    data, _ = ResourceScenarioLoader().load("baseline_dgh_7d")
    by_resource: dict[str, list] = {}
    for row in data.capacity_calendar:
        by_resource.setdefault(row.resource_id, []).append(row)

    assert set(by_resource) == set(data.manifest.included_resource_ids)
    for rows in by_resource.values():
        rows.sort(key=lambda row: row.start_slot)
        assert rows[0].start_slot == 0
        assert rows[-1].end_slot == 672
        assert all(
            left.end_slot == right.start_slot
            for left, right in itertools.pairwise(rows)
        )


def test_pressure_and_unsatisfiable_scenarios_are_explicit() -> None:
    loader = ResourceScenarioLoader()
    baseline, _ = loader.load("baseline_dgh_7d")
    pressure, _ = loader.load("pressure_dgh_7d")
    unsat, _ = loader.load("unsat_dgh_7d")

    ward_id = "DGH_WARD_GENERAL_SURGERY_WARD_01"
    baseline_available = min(
        row.available_capacity
        for row in baseline.capacity_calendar
        if row.resource_id == ward_id
    )
    pressure_available = min(
        row.available_capacity
        for row in pressure.capacity_calendar
        if row.resource_id == ward_id
    )
    assert pressure_available <= baseline_available
    assert any(row.movable for row in pressure.anonymous_demand_blocks)
    resources = {row.resource_id: row for row in pressure.resources}
    adult_ward_blocks = [
        row
        for row in pressure.anonymous_demand_blocks
        if row.resource_id.startswith("DGH_WARD_")
        and "adult" in resources[row.resource_id].capabilities
    ]
    movable_ratio = sum(row.movable for row in adult_ward_blocks) / len(
        adult_ward_blocks
    )
    assert 0.49 <= movable_ratio <= 0.51

    constrained = {
        row.resource_id
        for row in unsat.capacity_calendar
        if (
            row.resource_id.startswith("DGH_THEATRE_")
            or row.resource_id == "DGH_PACU_MAIN"
        )
        and row.open_capacity == 0
        and row.start_slot == 0
        and row.end_slot == 672
    }
    assert "DGH_THEATRE_EMERGENCY_01" in constrained
    assert "DGH_PACU_MAIN" in constrained


def test_invalid_cross_model_stale_and_missing_fixtures_fail_closed() -> None:
    loader = ResourceScenarioLoader()
    with pytest.raises(ResourceStateCompatibilityError):
        loader.load("invalid_cross_model")
    with pytest.raises(ResourceStateCompatibilityError):
        loader.load("stale_snapshot")
    with pytest.raises(ResourceDataMissingError):
        loader.load("missing_calendar")
    with pytest.raises(ResourceStateCompatibilityError):
        loader.load("../baseline_dgh_7d")


def test_exact_mapping_does_not_fuzzy_match_or_assume_unknown_numeric_code() -> None:
    facade = ReadOnlyResourceFacade()
    mapped = facade.resolve_operational_codes(
        source_code_system="MSC",
        source_code="100",
        activity_type="surgery",
    )
    unmapped = facade.resolve_operational_codes(
        source_code_system="MSC",
        source_code="999",
        activity_type="admission",
        scenario_id="unmapped_code",
    )
    fuzzy = facade.resolve_operational_codes(
        source_code_system="MSC",
        source_code="General Surgery",
        activity_type="admission",
    )

    assert mapped.status == "mapped"
    assert mapped.matches[0].operational_code_system == "TFC"
    assert mapped.matches[0].operational_code == "100"
    assert unmapped.status == "unmapped"
    assert unmapped.matches == ()
    assert fuzzy.status == "unmapped"


def test_resource_rules_distinguish_placement_phase_and_alternatives() -> None:
    facade = ReadOnlyResourceFacade()
    assessment = facade.lookup_requirement_rules(
        code_system="TFC",
        code="100",
        activity_type="assessment",
    )
    admission = facade.lookup_requirement_rules(
        code_system="TFC",
        code="100",
        activity_type="admission",
    )
    critical = facade.lookup_requirement_rules(
        code_system="TFC",
        code="192",
        activity_type="admission",
    )

    assert assessment.rules[0].placement_phase == "initial_assessment"
    assert assessment.rules[0].required_capabilities == {
        "surgical_assessment",
        "general_surgery",
    }
    assert admission.rules[0].placement_phase == "definitive_inpatient"
    assert {row.alternative_group for row in critical.rules} == {"critical_care_level"}
    assert {row.required_capabilities for row in critical.rules} == {
        frozenset({"critical_care", "level_2"}),
        frozenset({"critical_care", "level_3"}),
    }


def test_dgh_v2_authoritative_duration_facts_keep_procedure_bed_and_ct_clocks_separate() -> (
    None
):
    data, _ = ResourceScenarioLoader().load("DGH_AUTONOMOUS_SIM_V1")
    statistics = {
        (row.resource_domain, row.resource_type, row.priority_class): row
        for row in data.duration_statistics
    }

    theatre = statistics[("procedure", "theatre", "urgent")]
    ward_bed = statistics[("bed", "ward_bed", "urgent")]
    ct = statistics[("imaging", "imaging_scanner", "urgent")]
    assert theatre.service_p50_minutes == 120
    assert ward_bed.service_p50_minutes == 7200
    assert (
        ct.service_p50_minutes,
        ct.wait_p50_minutes,
        ct.wait_p90_minutes,
        ct.result_turnaround_p50_minutes,
        ct.result_turnaround_p90_minutes,
    ) == (30, 30, 120, 60, 120)

    surgery_rules = {
        (row.resource_domain, row.resource_type): row
        for row in data.requirement_rules
        if (
            row.match_code_system == "MSC"
            and row.match_code == "100"
            and row.activity_type == "surgery"
        )
    }
    assert (
        surgery_rules[("procedure", "theatre")].duration_slots
        * data.manifest.slot_minutes
        == 120
    )
    bed_rule = surgery_rules[("bed", "ward_bed")]
    assert bed_rule.duration_slots * data.manifest.slot_minutes == 7200
    assert bed_rule.placement_phase == "downstream_inpatient"
    assert bed_rule.care_location_vs_bed == "bed"


def test_physical_ward_candidates_remain_separate_agents_resources() -> None:
    facade = ReadOnlyResourceFacade()
    response = facade.list_candidate_resources(
        resource_domain="bed",
        required_capabilities=["inpatient_bed", "general_medicine"],
    )
    ids = {row.resource.resource_id for row in response.candidates}

    assert "DGH_WARD_GENERAL_MEDICAL_01" in ids
    assert "DGH_WARD_GENERAL_MEDICAL_02" in ids
    assert response.metadata.hospital_model_id == "DGH_AUTONOMOUS_SIM_V1"


def test_canonical_adapter_subtracts_represented_demand_exactly_once() -> None:
    loader = ResourceScenarioLoader()
    view = loader.snapshot()
    canonical = loader.canonical_snapshot()
    canonical_available = canonical.capacity_index()
    expected_available = {
        (row.resource_id, slot): row.available_capacity
        for row in view.capacity_calendar
        for slot in range(row.start_slot, row.end_slot)
    }

    assert canonical_available == expected_available
    assert len(canonical.capacity_calendar) == 56 * 672
    assert canonical.action_catalog
    assert view.site_manager_actions
    actions = {row.action_id: row for row in canonical.action_catalog}
    assert not actions["action:open_flex_ward"].requires_source_decrement
    assert actions["action:redeploy_ward_staff"].requires_source_decrement
    assert actions["action:move_portable_telemetry"].requires_source_decrement
    assert not actions["action:activate_surge_roster"].requires_source_decrement


def test_canonical_mapping_adapter_uses_curated_service_bridge() -> None:
    rules = ResourceScenarioLoader().canonical_mapping_rules()
    general_surgery_rules = [
        row for row in rules if "general_surgeon_agent" in row.service_codes
    ]

    assert general_surgery_rules
    assert any("exact_bridge:" in row.provenance for row in general_surgery_rules)
    assert all(row.version == "2.0.0" for row in rules)


def test_real_phase_one_activity_vocabulary_compiles_without_mapping_gaps() -> None:
    activity_services = (
        ("100", "specialist_review"),
        ("100", "preoperative_assessment"),
        ("100", "pain_management"),
        ("100", "consent_and_capacity"),
        ("100", "medication_prescription"),
        ("100", "vte_prophylaxis"),
        ("100", "surgery"),
        ("190", "preoperative_assessment"),
        ("190", "anaesthesia"),
        ("190", "post_anaesthetic_recovery"),
        ("824", "laboratory_test"),
        ("824", "diagnostic_result_review"),
        ("950", "preoperative_preparation"),
        ("950", "fluid_nutrition_management"),
        ("950", "nursing_monitoring"),
        ("950", "discharge"),
        ("950", "medication_administration"),
        ("950", "patient_education"),
        ("950", "safety_netting"),
        ("810", "diagnostic_imaging"),
        ("810", "diagnostic_result_review"),
    )
    activities = [
        {
            "activity_id": f"activity:{index}",
            "source_activity_id": f"source:{index}",
            "care_need_id": f"need:{index}",
            "route_ids": ["route:operative"],
            "activity_type": activity_type,
            "activity_name": activity_type.replace("_", " "),
            "treatment_option_id": "option:operative",
            "responsible_agent_id": f"agent:{msc_code}",
            "responsible_service": f"MSC:{msc_code}",
            "semantic_scope_key": f"scope:{activity_type}",
            "clinical_priority": "urgent",
            "priority_provenance": [f"MSC:{msc_code}"],
            "responsible_service_codes": [f"MSC:{msc_code}"],
            "decision_status": "recommended",
            "activation_status": "active",
            "condition_id": "",
            "timing_text": "During the acute phase",
            "activity_duration": {
                "status": "estimated",
                "minutes_per_occurrence": 30,
                "occurrence_count": 1,
                "estimation_rationale": (
                    "Fixture clinical execution estimate under ideal "
                    "resource availability."
                ),
            },
            "clinical_window": {
                "status": "CLINICAL_WINDOW_UNSPECIFIED",
                "source_text": "During the acute phase",
                "earliest_start_offset_minutes": None,
                "latest_finish_offset_minutes": None,
            },
            "clinical_setting_or_location_need": "Inpatient setting",
            "resource_requirements": [],
            "monitoring_requirements": [],
            "prerequisite_text": [],
        }
        for index, (msc_code, activity_type) in enumerate(
            activity_services,
            start=1,
        )
    ]
    compiler = OperationalPathwayCompiler(
        ResourceScenarioLoader().canonical_mapping_rules()
    )
    handoff = {
        "schema_version": "7.0.0",
        "handoff_id": "pending",
        "pseudonymous_case_id": "case:synthetic",
        "source_plan_hash": "0" * 64,
        "semantic_validation_digest": "b" * 64,
        "planning_anchor": "2026-07-28T00:00:00Z",
        "timezone": "Europe/London",
        "simulation_only": True,
        "freeze_mode": "simulation_auto_frozen",
        "conditions": [],
        "route_graph": [
            {
                "route_id": "route:operative",
                "route_name": "Operative route",
                "route_type": "primary",
                "route_status": "active",
                "condition_id": "",
                "disposition": "execute",
                "treatment_option_id": "option:operative",
                "phase_ids": ["phase:acute"],
                "care_need_ids": [activity["care_need_id"] for activity in activities],
                "activity_ids": [activity["activity_id"] for activity in activities],
            }
        ],
        "activities": activities,
        "temporal_edges": [],
        "placement_envelopes": [],
        "unresolved_fields": [],
    }
    for activity in activities:
        activity.setdefault("phase_id", "phase:acute")
    handoff["source_plan_hash"] = compute_clinical_plan_hash_v7(handoff)
    handoff["handoff_id"] = f"handoff-{handoff['source_plan_hash'][:20]}"
    compiled = compiler.compile(handoff)

    assert all(row.mapping_status != "unmapped" for row in compiled.activities)
    surgery = next(row for row in compiled.activities if row.activity_type == "surgery")
    assert {row.resource_kind.value for row in surgery.requirements} == {
        "ward_bed",
        "theatre",
        "pacu_bay",
        "workforce",
    }
    assert len(surgery.requirements) == 5
    intervals = {
        (
            row.resource_kind.value,
            tuple(sorted(row.required_capabilities)),
        ): (row.start_offset_minutes, row.duration_minutes)
        for row in surgery.requirements
    }
    assert intervals[("theatre", ("main_theatre", "surgery"))] == (0, 120)
    assert intervals[("workforce", ("procedure", "theatre_team"))] == (0, 120)
    assert intervals[("workforce", ("anaesthesia", "anaesthetist"))] == (0, 120)
    assert intervals[("pacu_bay", ("pacu", "postoperative_recovery"))] == (120, 120)
    assert intervals[
        (
            "ward_bed",
            (
                "definitive_surgical_inpatient",
                "general_surgery",
                "inpatient_bed",
            ),
        )
    ] == (240, 7200)


def test_event_fixture_preserves_clinical_plan_and_is_phase_two_only() -> None:
    data, _ = ResourceScenarioLoader().load("event_replan_dgh_7d")

    assert {row.event_type for row in data.resource_events} == {
        "resource_outage",
        "capacity_reduction",
    }
    assert all(row.triggers_phase_two_only for row in data.resource_events)
    assert all(row.preserves_clinical_plan_hash for row in data.resource_events)


def test_quality_reports_imaging_quarantine_without_phi() -> None:
    quality = ReadOnlyResourceFacade().get_resource_quality()
    snapshot = ReadOnlyResourceFacade().get_resource_snapshot()
    serialised = snapshot.model_dump_json()

    assert quality.quarantined_imaging_records == 1443
    assert any(
        row.code == "IMAGING_INVALID_DATES_QUARANTINED" for row in quality.issues
    )
    assert "PatientNHSNumber" not in serialised
    assert "LocalPatientID" not in serialised


def test_mcp_surface_is_read_only_and_rejects_extra_path_or_sql_arguments() -> None:
    service = ReadOnlyResourceMCPService()

    assert set(service.tool_names) == ALLOWED_RESOURCE_TOOLS
    assert all(row["readOnlyHint"] for row in service.tool_definitions())
    assert not any(
        token in name
        for name in service.tool_names
        for token in ("write", "book", "reserve", "delete", "update")
    )
    with pytest.raises(ValueError):
        service.invoke("execute_sql", {"sql": "select 1"})
    with pytest.raises(ValueError):
        service.invoke(
            "get_resource_snapshot",
            {"path": "/tmp/other-data", "scenario_id": "baseline_dgh_7d"},
        )
    result = service.invoke(
        "resolve_operational_codes",
        {
            "source_code_system": "MSC",
            "source_code": "100",
            "activity_type": "surgery",
        },
    )
    assert result["status"] == "mapped"


def test_optional_mcp_sdk_does_not_break_local_facade() -> None:
    try:
        import mcp  # noqa: F401
    except ImportError:
        with pytest.raises(MCPDependencyUnavailable):
            create_mcp_server(ReadOnlyResourceFacade())
    else:
        assert create_mcp_server(ReadOnlyResourceFacade()) is not None


def test_content_hash_detects_modified_scenario_data(tmp_path: Path) -> None:
    copied = tmp_path / "DGH_AUTONOMOUS_SIM_V1"
    shutil.copytree(DEFAULT_PACKAGE_ROOT, copied)
    target = copied / "scenarios" / "baseline_dgh_7d" / "queue_demand_blocks.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["rows"][0]["quantity"] += 1
    target.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ResourceDataIntegrityError):
        ResourceScenarioLoader(copied).load("baseline_dgh_7d")


def test_planning_mcp_is_bound_to_handoff_and_hides_operational_state_from_duration_context() -> (
    None
):
    handoff = _planning_handoff()
    service = ReadOnlyPlanningMCPService(handoff)

    assert set(service.tool_names) == ALLOWED_PLANNING_TOOLS
    assert all(row["readOnlyHint"] for row in service.tool_definitions())
    response = service.get_clinical_activity_context(activity_ids=["activity:surgery"])

    assert response["metadata"]["source_plan_hash"] == handoff["source_plan_hash"]
    activity = response["activities"][0]
    assert activity["activity_duration"] == {
        "status": "estimated",
        "minutes_per_occurrence": 30,
        "occurrence_count": 1,
        "estimation_rationale": (
            "Clinical execution time under ideal resource availability."
        ),
    }
    serialised = json.dumps(response)
    assert "capacity_calendar" not in serialised
    assert "available_capacity" not in serialised
    assert "wait_p50_minutes" not in serialised


def test_planning_mcp_duration_evidence_keeps_execution_hold_dwell_and_wait_disjoint() -> (
    None
):
    service = ReadOnlyPlanningMCPService(_planning_handoff())
    clinical = service.get_clinical_activity_context(activity_ids=["activity:surgery"])
    response = service.get_activity_duration_evidence(
        activity_ids=["activity:surgery"],
        scenario_id=service.scenario_id,
        expected_snapshot_id=service.snapshot_id,
    )

    clinical_duration = clinical["activities"][0]["activity_duration"]
    assert clinical_duration["minutes_per_occurrence"] == 30
    assert clinical_duration["occurrence_count"] == 1
    row = response["activities"][0]
    assert row["mapping_status"] == "mapped"
    assert "duration_slots" not in json.dumps(row)
    evidence = row["duration_evidence"]
    theatre_holds = [
        item
        for item in evidence
        if (
            item["role"] == DurationEvidenceRole.RESOURCE_HOLD.value
            and item["minutes"] == 120
            and item["resource_type"] == "theatre"
            and item["measure"] == "exact_resource_requirement"
        )
    ]
    assert len(theatre_holds) == 1
    assert any(
        item["role"] == DurationEvidenceRole.RECOVERY.value
        and item["minutes"] == 120
        and item["measure"] == "exact_resource_requirement"
        for item in evidence
    )
    bed_dwells = [
        item
        for item in evidence
        if (
            item["role"] == DurationEvidenceRole.PLACEMENT_DWELL.value
            and item["minutes"] == 7200
            and item["measure"] == "exact_resource_requirement"
        )
    ]
    assert len(bed_dwells) == 1
    assert any(
        item["role"] == DurationEvidenceRole.QUEUE_WAIT.value for item in evidence
    )
    # Clinical execution, theatre occupancy and inpatient dwell remain three
    # independent facts with different identities and eligibility semantics.
    assert {
        clinical_duration["minutes_per_occurrence"],
        theatre_holds[0]["minutes"],
        bed_dwells[0]["minutes"],
    } == {30, 120, 7200}
    assert theatre_holds[0]["evidence_id"] != bed_dwells[0]["evidence_id"]
    assert not any(item["eligible_for_unconstrained_duration"] for item in evidence)


def test_planning_mcp_marks_imaging_service_only_as_intrinsic_and_separates_turnaround() -> (
    None
):
    service = ReadOnlyPlanningMCPService(_planning_handoff())
    clinical = service.get_clinical_activity_context(activity_ids=["activity:ct"])
    response = service.get_activity_duration_evidence(
        activity_ids=["activity:ct"],
        scenario_id=service.scenario_id,
        expected_snapshot_id=service.snapshot_id,
    )

    assert (
        clinical["activities"][0]["activity_duration"]["minutes_per_occurrence"] == 30
    )
    evidence = response["activities"][0]["duration_evidence"]
    intrinsic = [
        item
        for item in evidence
        if item["role"] == DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE.value
        and item["resource_type"] == "imaging_scanner"
    ]
    assert len(intrinsic) == 1
    assert intrinsic[0]["measure"] == "service_p50"
    assert intrinsic[0]["minutes"] == 30
    assert all(item["eligible_for_unconstrained_duration"] for item in intrinsic)
    request_to_scan = [
        item
        for item in evidence
        if (
            item["role"] == DurationEvidenceRole.QUEUE_WAIT.value
            and item["resource_type"] == "imaging_scanner"
        )
    ]
    assert {item["measure"]: item["minutes"] for item in request_to_scan} == {
        "wait_p50": 30,
        "wait_p90": 120,
    }
    report_turnaround = [
        item
        for item in evidence
        if (
            item["role"] == DurationEvidenceRole.RESULT_TURNAROUND.value
            and item["resource_type"] == "imaging_scanner"
        )
    ]
    assert {item["measure"]: item["minutes"] for item in report_turnaround} == {
        "result_turnaround_p50": 60,
        "result_turnaround_p90": 120,
    }
    distinct_evidence_ids = {
        intrinsic[0]["evidence_id"],
        *(item["evidence_id"] for item in request_to_scan),
        *(item["evidence_id"] for item in report_turnaround),
    }
    assert len(distinct_evidence_ids) == 5
    assert all(
        item["role"] == DurationEvidenceRole.INTRINSIC_SERVICE_REFERENCE.value
        for item in evidence
        if item["eligible_for_unconstrained_duration"]
    )


def test_planning_mcp_rejects_unknown_activity_extra_fields_and_cross_snapshot_or_scenario() -> (
    None
):
    service = ReadOnlyPlanningMCPService(_planning_handoff())

    with pytest.raises(ValueError, match="outside the bound clinical handoff"):
        service.get_clinical_activity_context(activity_ids=["activity:unknown"])
    with pytest.raises(ValueError, match="extra_forbidden"):
        service.invoke(
            "get_clinical_activity_context",
            {
                "activity_ids": ["activity:surgery"],
                "path": "/tmp/untrusted",
            },
        )
    with pytest.raises(ValueError, match="scenario_id differs"):
        service.get_activity_duration_evidence(
            activity_ids=["activity:surgery"],
            scenario_id="pressure_dgh_7d",
            expected_snapshot_id=service.snapshot_id,
        )
    with pytest.raises(ValueError, match="expected_snapshot_id differs"):
        service.get_activity_duration_evidence(
            activity_ids=["activity:surgery"],
            scenario_id=service.scenario_id,
            expected_snapshot_id="snapshot:other",
        )
    with pytest.raises(ValueError, match="scenario_id differs"):
        service.invoke(
            "get_wait_distribution",
            {"scenario_id": "pressure_dgh_7d"},
        )
    with pytest.raises(ValueError, match="not allowed"):
        service.invoke("execute_sql", {"sql": "select 1"})


def test_planning_mcp_records_canonical_request_and_response_hashes() -> None:
    handoff = _planning_handoff()
    service = ReadOnlyPlanningMCPService(handoff)
    first = service.get_clinical_activity_context(activity_ids=["activity:surgery"])
    second = service.get_clinical_activity_context(activity_ids=["activity:surgery"])
    service.invoke("get_resource_quality")

    assert first == second
    assert len(service.calls) == 3
    assert service.calls[0].request_hash == service.calls[1].request_hash
    assert service.calls[0].response_hash == service.calls[1].response_hash
    assert service.calls[0].call_id != service.calls[1].call_id
    assert all(len(row.request_hash) == 64 for row in service.calls)
    assert all(len(row.response_hash) == 64 for row in service.calls)
    assert all(
        row.source_plan_hash == handoff["source_plan_hash"] for row in service.calls
    )
    assert all(row.snapshot_id == service.snapshot_id for row in service.calls)


def test_planning_mcp_rejects_unvalidated_v7_duration_or_hash_mismatch() -> None:
    missing_rationale = _planning_handoff()
    del missing_rationale["activities"][0]["activity_duration"]["estimation_rationale"]
    with pytest.raises(ValueError):
        ReadOnlyPlanningMCPService(missing_rationale)

    with pytest.raises(ValueError, match="does not match"):
        ReadOnlyPlanningMCPService(
            _planning_handoff(),
            source_plan_hash="b" * 64,
        )


def test_planning_mcp_direct_constructor_validates_canonical_handoff_before_resource_read() -> (
    None
):
    class _ResourceReadProbe:
        def __init__(self) -> None:
            self.read_count = 0

        def get_resource_snapshot(self, **_: object) -> object:
            self.read_count += 1
            raise AssertionError("resource read occurred before handoff validation")

    tampered = _planning_handoff()
    tampered["activities"][0]["activity_name"] = "Tampered after freeze"
    probe = _ResourceReadProbe()

    with pytest.raises(
        HandoffValidationError,
        match="source_plan_hash does not match canonical",
    ):
        ReadOnlyPlanningMCPService(tampered, facade=probe)

    assert probe.read_count == 0


def test_planning_mcp_binding_failure_carries_auditable_identity_trace() -> None:
    handoff = _planning_handoff()
    with pytest.raises(ResourceStateCompatibilityError) as captured:
        ReadOnlyPlanningMCPService(
            handoff,
            scenario_id="invalid_cross_model",
        )

    trace = captured.value.mcp_trace
    assert trace.tool_name == "bind_resource_snapshot"
    assert trace.status == "error"
    assert trace.source_plan_hash == handoff["source_plan_hash"]
    assert trace.hospital_model_id == "DGH_AUTONOMOUS_SIM_V1"
    assert trace.site_id is None
    assert trace.resource_content_hash is None
    assert len(trace.request_hash) == len(trace.response_hash) == 64


def test_planning_mcp_fork_serves_transformed_snapshot_through_read_only_tools() -> (
    None
):
    service = ReadOnlyPlanningMCPService(_planning_handoff())
    snapshot = ResourceScenarioLoader().canonical_snapshot()
    flex_id = "DGH_WARD_MEDICAL_ESCALATION_FLEX_WARD_01"
    transformed_rows = tuple(
        (
            row.model_copy(
                update={
                    "open_capacity": 1,
                    "staffed_capacity": 1,
                }
            )
            if row.resource_id == flex_id and row.slot_index == 0
            else row
        )
        for row in snapshot.capacity_calendar
    )
    transformed_candidate = snapshot.model_copy(
        update={
            "snapshot_id": snapshot.snapshot_id + ":fork-test",
            "content_hash": "pending",
            "capacity_calendar": transformed_rows,
        }
    )
    transformed = transformed_candidate.model_copy(
        update={
            "content_hash": content_hash(
                transformed_candidate.model_dump(
                    mode="json",
                    exclude={"content_hash", "snapshot_id"},
                )
            )
        }
    )

    fork = service.fork_for_snapshot(transformed)
    capacity = fork.invoke(
        "get_capacity_calendar",
        {
            "resource_ids": [flex_id],
            "start_slot": 0,
            "end_slot": 1,
            "scenario_id": fork.canonical_scenario_id,
        },
    )
    wait = fork.invoke(
        "get_wait_distribution",
        {
            "resource_domain": "bed",
            "resource_type": "ward_bed",
            "priority_class": "urgent",
            "scenario_id": fork.canonical_scenario_id,
        },
    )
    clinical = fork.get_clinical_activity_context(activity_ids=["activity:surgery"])

    assert capacity["metadata"]["snapshot_id"] == transformed.snapshot_id
    assert capacity["metadata"]["content_hash"] == transformed.content_hash
    assert capacity["rows"][0]["staffed_capacity"] == 1
    assert wait["metadata"]["snapshot_id"] == transformed.snapshot_id
    assert clinical["metadata"]["source_plan_hash"] == service.source_plan_hash
    assert clinical["metadata"]["snapshot_id"] == transformed.snapshot_id
    assert service.calls == ()
    assert len(fork.calls) == 3
    assert all(
        trace.resource_content_hash == transformed.content_hash for trace in fork.calls
    )
    assert all(trace.site_id == transformed.site_id for trace in fork.calls)

    with pytest.raises(ValueError, match="hospital_model_id"):
        service.fork_for_snapshot(
            transformed.model_copy(update={"hospital_model_id": "OTHER_MODEL"})
        )
    with pytest.raises(ValueError, match="content_hash does not match"):
        service.fork_for_snapshot(
            transformed.model_copy(update={"content_hash": "c" * 64})
        )


def test_planning_fastmcp_registration_is_run_bound_and_adds_both_context_tools() -> (
    None
):
    handoff = _planning_handoff()
    try:
        import mcp  # noqa: F401
    except ImportError:
        with pytest.raises(MCPDependencyUnavailable):
            create_planning_mcp_server(handoff)
    else:
        server = create_planning_mcp_server(handoff)
        assert server.planning_service.source_plan_hash == handoff["source_plan_hash"]
        registered = set(server._tool_manager._tools)
        assert {
            "get_clinical_activity_context",
            "get_activity_duration_evidence",
        }.issubset(registered)
        assert not any(
            token in name
            for name in registered
            for token in ("write", "delete", "reserve", "execute_sql")
        )
