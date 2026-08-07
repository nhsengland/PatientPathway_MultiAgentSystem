"""Structured test double matching the layered production agent stages."""

from __future__ import annotations

from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.serialization import JsonDict
from pathway_agent.shared.validation import DRAFT_REQUIRES_CLINICIAN_VALIDATION


class StructuredLLMStub:
    def __init__(
        self,
        *,
        hallucinate_service: bool = False,
        invalid_candidate_once: bool = False,
        duplicate_semantic_service: bool = False,
        omit_selected_service_from_mdt: bool = False,
        multiple_treatment_paths: bool = False,
        coverage_correction_once: bool = False,
        coverage_unsafe_after_correction: bool = False,
        invalid_clinical_activity_once: bool = False,
        invalid_activity_duration_once: bool = False,
        missing_activity_key_once: bool = False,
        combined_involvement_status_once: bool = False,
        architect_reference_gaps_once: bool = False,
        architect_schema_correction_duplicate_routes_once: bool = False,
        architect_schema_correction_dependency_cycle_once: bool = False,
        service_schema_correction_regresses_owner_once: bool = False,
        service_schema_correction_regresses_row_once: bool = False,
        omit_multiple_service_rows_once: bool = False,
        cross_specialty_activity_type_once: bool = False,
        combined_anaesthesia_need_once: bool = False,
        omit_covered_need_once: bool = False,
        audit_correction_regresses_need_once: bool = False,
        schema_correction_regresses_need_once: bool = False,
        hard_block_first_activity: bool = False,
    ) -> None:
        self.hallucinate_service = hallucinate_service
        self.invalid_candidate_once = invalid_candidate_once
        self.duplicate_semantic_service = duplicate_semantic_service
        self.omit_selected_service_from_mdt = omit_selected_service_from_mdt
        self.multiple_treatment_paths = multiple_treatment_paths
        self.coverage_correction_once = coverage_correction_once
        self.coverage_unsafe_after_correction = coverage_unsafe_after_correction
        self.invalid_clinical_activity_once = invalid_clinical_activity_once
        self.invalid_activity_duration_once = invalid_activity_duration_once
        self.missing_activity_key_once = missing_activity_key_once
        self.combined_involvement_status_once = combined_involvement_status_once
        self.architect_reference_gaps_once = architect_reference_gaps_once
        self.architect_schema_correction_duplicate_routes_once = (
            architect_schema_correction_duplicate_routes_once
        )
        self.architect_schema_correction_dependency_cycle_once = (
            architect_schema_correction_dependency_cycle_once
        )
        self.service_schema_correction_regresses_owner_once = (
            service_schema_correction_regresses_owner_once
        )
        self.service_schema_correction_regresses_row_once = (
            service_schema_correction_regresses_row_once
        )
        self.omit_multiple_service_rows_once = omit_multiple_service_rows_once
        self.cross_specialty_activity_type_once = cross_specialty_activity_type_once
        self.combined_anaesthesia_need_once = combined_anaesthesia_need_once
        self.omit_covered_need_once = omit_covered_need_once
        self.audit_correction_regresses_need_once = audit_correction_regresses_need_once
        self.schema_correction_regresses_need_once = (
            schema_correction_regresses_need_once
        )
        self.hard_block_first_activity = hard_block_first_activity
        self.calls: list[JsonDict] = []

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_payload: JsonDict,
        output_schema: StrictJSONSchema | None = None,
    ) -> JsonDict:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_payload": user_payload,
                "output_schema": output_schema,
            }
        )
        stage = user_payload["stage"]
        if stage in {
            "clinical_pathway_architecture",
            "clinical_pathway_architecture_correction",
            "clinical_pathway_architecture_schema_correction",
        }:
            frame = self._pathway_architecture(user_payload)
            if (
                self.architect_reference_gaps_once
                and stage == "clinical_pathway_architecture"
            ):
                frame["care_needs"][0]["phase_id"] = "phase_99_model_omitted"
                frame["pathway_domain_assessment"][0]["status"] = "conditional"
                frame["pathway_domain_assessment"][0]["activation_condition"] = ""
                for need in frame["care_needs"]:
                    if "nursing_preparation" in need["domain_ids"]:
                        need["lifecycle_stage"] = "delivery"
                        break
                frame["pathway_domain_assessment"] = frame["pathway_domain_assessment"][
                    :-1
                ]
                self.architect_reference_gaps_once = False
            if (
                self.combined_anaesthesia_need_once
                and stage == "clinical_pathway_architecture"
            ):
                domains = {
                    "anaesthesia_assessment",
                    "anaesthesia_delivery",
                    "post_anaesthetic_recovery",
                }
                anaesthesia_needs = [
                    need
                    for need in frame["care_needs"]
                    if domains.intersection(need["domain_ids"])
                ]
                retained = anaesthesia_needs[0]
                retained["domain_ids"] = sorted(domains)
                retained["expected_activity_types"] = [
                    "preoperative_assessment",
                    "anaesthesia",
                    "post_anaesthetic_recovery",
                ]
                frame["care_needs"] = [
                    need
                    for need in frame["care_needs"]
                    if need is retained or need not in anaesthesia_needs
                ]
                self.combined_anaesthesia_need_once = False
            if self.architect_schema_correction_duplicate_routes_once:
                if stage == "clinical_pathway_architecture":
                    nursing_need = next(
                        need
                        for need in frame["care_needs"]
                        if "nursing_monitoring" in need["expected_activity_types"]
                    )
                    nursing_need["capability_type"] = (
                        "postoperative monitoring and care"
                    )
                    nursing_need["preferred_owner_type"] = "General Surgery"
                    nursing_need["accountable_owner_type"] = "General Surgery"
                elif stage == "clinical_pathway_architecture_schema_correction":
                    required_needs = [
                        need
                        for need in frame["care_needs"]
                        if need["requiredness"] == "required"
                    ]
                    conditional_needs = [
                        need
                        for need in frame["care_needs"]
                        if need["requiredness"] == "conditional"
                    ]
                    frame["pathway_routes"] = [
                        {
                            "route_id": "route_model_copied",
                            "route_name": "Active operative route",
                            "route_type": "operative",
                            "route_status": "active",
                            "activation_condition": "",
                            "disposition": "admit_inpatient",
                            "treatment_option_id": "option_common",
                            "phase_ids": list(
                                dict.fromkeys(
                                    need["phase_id"] for need in required_needs
                                )
                            ),
                            "care_need_ids": [
                                need["need_id"] for need in required_needs
                            ],
                        },
                        {
                            "route_id": "route_model_copied",
                            "route_name": "Conditional diagnostic route",
                            "route_type": "diagnostic_observation",
                            "route_status": "conditional",
                            "activation_condition": conditional_needs[0][
                                "activation_condition"
                            ],
                            "disposition": "observe",
                            "treatment_option_id": "option_common",
                            "phase_ids": list(
                                dict.fromkeys(
                                    need["phase_id"] for need in conditional_needs
                                )
                            ),
                            "care_need_ids": [
                                need["need_id"] for need in conditional_needs
                            ],
                        },
                    ]
                    self.architect_schema_correction_duplicate_routes_once = False
            if self.architect_schema_correction_dependency_cycle_once:
                if stage == "clinical_pathway_architecture":
                    nursing_need = next(
                        need
                        for need in frame["care_needs"]
                        if "nursing_monitoring" in need["expected_activity_types"]
                    )
                    nursing_need["capability_type"] = (
                        "postoperative monitoring and care"
                    )
                    nursing_need["preferred_owner_type"] = "General Surgery"
                    nursing_need["accountable_owner_type"] = "General Surgery"
                elif stage == "clinical_pathway_architecture_schema_correction":
                    cycle_needs = frame["care_needs"][:3]
                    for index, need in enumerate(cycle_needs):
                        need["dependencies"] = [
                            cycle_needs[(index + 1) % len(cycle_needs)]["need_id"]
                        ]
                    self.architect_schema_correction_dependency_cycle_once = False
            return frame
        if stage in {
            "service_identification",
            "service_identification_audit_correction",
            "service_identification_correction",
        }:
            result = self._service_identification(user_payload)
            if self.service_schema_correction_regresses_owner_once:
                active_need_ids = [
                    item["need_id"]
                    for item in user_payload["clinical_pathway_frame"]["care_needs"]
                    if item["requiredness"] in {"required", "conditional"}
                ]
                if stage == "service_identification":
                    result["selected_services"][0]["priority"] = "high"
                elif stage == "service_identification_correction":
                    omitted_need_id = active_need_ids[-1]
                    for service in result["selected_services"]:
                        for assignment in service.get("agent_assignments", []):
                            assignment["owned_need_ids"] = [
                                need_id
                                for need_id in assignment["owned_need_ids"]
                                if need_id != omitted_need_id
                            ]
                            assignment["accountable_need_ids"] = [
                                need_id
                                for need_id in assignment.get(
                                    "accountable_need_ids", []
                                )
                                if need_id != omitted_need_id
                            ]
                    self.service_schema_correction_regresses_owner_once = False
            if self.service_schema_correction_regresses_row_once:
                if stage == "service_identification":
                    result["selected_services"][-1]["priority"] = "high"
                elif stage == "service_identification_correction":
                    result["selected_services"].pop(0)
                    self.service_schema_correction_regresses_row_once = False
            if (
                self.omit_multiple_service_rows_once
                and stage == "service_identification"
            ):
                result["selected_services"] = result["selected_services"][2:]
                self.omit_multiple_service_rows_once = False
            return result
        if stage in {
            "specialist_contribution",
            "specialist_contribution_correction",
            "specialist_contribution_audit_correction",
        }:
            contribution = self._specialist_contribution(user_payload)
            if (
                self.cross_specialty_activity_type_once
                and user_payload["selected_agent"]["agent_id"] == "nurse_agent"
                and stage == "specialist_contribution"
            ):
                contribution["recommended_activities"][0]["activity_type"] = (
                    "post_anaesthetic_recovery"
                )
                self.cross_specialty_activity_type_once = False
            if (
                self.invalid_clinical_activity_once
                and stage == "specialist_contribution"
            ):
                contribution["recommended_activities"][0].pop("completion_criteria")
                self.invalid_clinical_activity_once = False
            if (
                self.invalid_activity_duration_once
                and stage == "specialist_contribution"
            ):
                contribution["recommended_activities"][0]["activity_duration"][
                    "minutes_per_occurrence"
                ] = "30"
                self.invalid_activity_duration_once = False
            if self.missing_activity_key_once and stage == "specialist_contribution":
                contribution["recommended_activities"][0].pop("activity_key")
                self.missing_activity_key_once = False
            if (
                self.audit_correction_regresses_need_once
                and stage == "specialist_contribution_audit_correction"
            ):
                accountable_need_ids = user_payload["selected_agent"][
                    "accountable_need_ids"
                ]
                if len(accountable_need_ids) > 1:
                    regressed_need_id = accountable_need_ids[-1]
                    contribution["recommended_activities"] = [
                        activity
                        for activity in contribution["recommended_activities"]
                        if activity["care_need_id"] != regressed_need_id
                    ]
                    for coverage in contribution["coverage_assessment"]:
                        if coverage["care_need_id"] == regressed_need_id:
                            coverage["coverage_status"] = "information_missing"
                            coverage["activity_keys"] = []
                            coverage["reason"] = (
                                "The replacement accidentally omitted this unrelated "
                                "accountable care need."
                            )
                    self.audit_correction_regresses_need_once = False
            if (
                self.schema_correction_regresses_need_once
                and user_payload["selected_agent"]["agent_id"] == "nurse_agent"
            ):
                accountable_need_ids = user_payload["selected_agent"][
                    "accountable_need_ids"
                ]
                if len(accountable_need_ids) >= 3:
                    omitted_need_ids = (
                        set(accountable_need_ids[:2])
                        if stage == "specialist_contribution"
                        else {accountable_need_ids[-1]}
                        if stage == "specialist_contribution_correction"
                        else set()
                    )
                    if omitted_need_ids:
                        contribution["recommended_activities"] = [
                            activity
                            for activity in contribution["recommended_activities"]
                            if activity["care_need_id"] not in omitted_need_ids
                        ]
                        for coverage in contribution["coverage_assessment"]:
                            if coverage["care_need_id"] in omitted_need_ids:
                                coverage["coverage_status"] = "information_missing"
                                coverage["activity_keys"] = []
                                coverage["reason"] = (
                                    "The complete response accidentally omitted this "
                                    "accountable care need."
                                )
                    if stage == "specialist_contribution_correction":
                        self.schema_correction_regresses_need_once = False
            return contribution
        if stage in {
            "pathway_coverage_audit",
            "pathway_coverage_audit_schema_correction",
        }:
            return self._pathway_coverage_audit(user_payload)
        if stage == "mdt_plan_integration":
            return self._integration(user_payload)
        if stage.startswith("unconstrained_duration"):
            return self._resource_duration(user_payload)
        if stage.startswith("resource_domain_"):
            return self._resource_domain(user_payload)
        if stage.startswith("resource_plan_coordination"):
            return self._resource_coordination(user_payload)
        if stage.startswith("site_manager_capacity_resolution"):
            return self._site_manager(user_payload)
        if stage.startswith("resource_plan_explanation"):
            return self._resource_explanation(user_payload)
        raise AssertionError(f"Unexpected stage: {stage}")

    @staticmethod
    def _resource_duration(payload: JsonDict) -> JsonDict:
        context = payload["activity_context"]
        clinical = context["activity_duration"]
        evidence = payload["duration_evidence"]
        intrinsic = [
            item for item in evidence if item["role"] == "intrinsic_service_reference"
        ]
        excluded = [
            item["evidence_id"]
            for item in evidence
            if item["role"] != "intrinsic_service_reference"
        ]
        minutes = clinical["minutes_per_occurrence"]
        used: list[str] = []
        if minutes is not None:
            basis = "clinical"
        elif intrinsic and clinical["status"] != "not_applicable":
            minutes = intrinsic[0]["minutes"]
            used = [intrinsic[0]["evidence_id"]]
            basis = "resource_reference"
        else:
            basis = "clinical"
        return {
            "activity_id": context["activity_id"],
            "agent_id": payload["agent_id"],
            "unconstrained_minutes_per_occurrence": minutes,
            "occurrence_count": clinical["occurrence_count"],
            "basis": basis,
            "rationale": (
                "Preserved the resource-independent clinical estimate; "
                "non-intrinsic resource durations were excluded."
            ),
            "evidence_ids": used,
            "excluded_evidence_ids": excluded,
            "disagreement": False,
        }

    @staticmethod
    def _resource_domain(payload: JsonDict) -> JsonDict:
        requirement = payload["resource_requirement"]
        evidence_id = payload["mcp_evidence"][0]["evidence_id"]
        options = [
            {
                "option_id": (f"option:{requirement['requirement_id']}:{index}"),
                "requirement_id": requirement["requirement_id"],
                "resource_id": resource_id,
                "rank": index + 1,
                "candidate_start_slot": None,
                "candidate_end_slot": None,
                "rationale": (
                    "Candidate is returned by the bound MCP capability query."
                ),
                "evidence_ids": [evidence_id],
            }
            for index, resource_id in enumerate(payload["candidate_resource_ids"])
        ]
        return {
            "contribution_id": payload["expected_contribution_id"],
            "activity_id": payload["activity"]["activity_id"],
            "requirement_id": requirement["requirement_id"],
            "agent_id": payload["agent_id"],
            "resource_kind": requirement["resource_kind"],
            "options": options,
            "hard_failures": (
                [] if options else ["MCP returned no eligible candidate."]
            ),
            "professional_rationale": (
                "Ranked only capability-grounded resources from the bound snapshot."
            ),
        }

    @staticmethod
    def _resource_coordination(payload: JsonDict) -> JsonDict:
        choices = []
        for contribution in payload["domain_contributions"]:
            option_ids = [item["option_id"] for item in contribution["options"]]
            choices.append(
                {
                    "requirement_id": contribution["requirement_id"],
                    "contribution_id": contribution["contribution_id"],
                    "selected_option_id": (option_ids[0] if option_ids else None),
                    "alternate_option_ids": option_ids[1:],
                    "rationale": (
                        "Preserved the domain ranking for solver evaluation."
                    ),
                }
            )
        return {
            "choices": choices,
            "coordination_rationale": (
                "Composed grounded options without changing clinical facts."
            ),
        }

    @staticmethod
    def _site_manager(payload: JsonDict) -> JsonDict:
        actions = payload["authorized_actions"]
        return {
            "decision": ("apply_authorized_action" if actions else "no_safe_action"),
            "authorized_action_id": (actions[0]["action_id"] if actions else None),
            "rationale": (
                "Selected one policy-authorized action."
                if actions
                else "No authorized capacity action was available."
            ),
            "evidence_ids": payload["known_evidence_ids"],
        }

    @staticmethod
    def _resource_explanation(payload: JsonDict) -> JsonDict:
        return {
            "activity_rationales": [
                {
                    "activity_id": entry["activity_id"],
                    "duration_decision_id": entry["duration_decision_id"],
                    "scheduling_rationale": (
                        payload["required_solver_fact_tokens"][entry["activity_id"]]
                        + " "
                        + "The locked solver outcome preserves the "
                        "unconstrained execution duration and keeps resource "
                        "occupancy and waiting separate."
                    ),
                    "evidence_ids": [],
                }
                for entry in payload["locked_schedule_entries"]
            ],
            "summary": (
                "All activity rationales describe the immutable solver result."
            ),
        }

    def _pathway_architecture(self, payload: JsonDict) -> JsonDict:
        patient_text = str(payload["patient_state"]).lower()
        if "appendic" in patient_text:
            return _upgrade_frame(
                _surgical_pathway_frame(self.multiple_treatment_paths), payload
            )
        if "sepsis with shock" in patient_text:
            return _upgrade_frame(
                _simple_pathway_frame(
                    archetype="critical_care",
                    needs=[
                        (
                            "need_acute_treatment",
                            "acute treatment",
                            "Acute Internal Medicine",
                            True,
                        ),
                        (
                            "need_organ_support",
                            "organ support",
                            "Intensive Care Medicine",
                            True,
                        ),
                        (
                            "need_critical_nursing",
                            "critical nursing monitoring",
                            "Nursing",
                            True,
                        ),
                        (
                            "need_representation",
                            "patient representative communication",
                            "Nursing",
                            False,
                        ),
                    ],
                ),
                payload,
            )
        if "diagnostic uncertainty" in patient_text:
            return _upgrade_frame(
                _simple_pathway_frame(
                    archetype="diagnostic_observation",
                    needs=[
                        (
                            "need_acute_review",
                            "acute medical review",
                            "Acute Internal Medicine",
                            True,
                        ),
                        (
                            "need_microbiology",
                            "laboratory specimen analysis",
                            "Medical Microbiology",
                            True,
                        ),
                        ("need_imaging", "diagnostic imaging", "Radiology", True),
                        ("need_observation", "nursing monitoring", "Nursing", True),
                    ],
                ),
                payload,
            )
        if "approaching discharge" in patient_text:
            return _upgrade_frame(
                _simple_pathway_frame(
                    archetype="discharge_transition",
                    needs=[
                        (
                            "need_respiratory_review",
                            "respiratory specialist review",
                            "Respiratory Medicine",
                            True,
                        ),
                        ("need_discharge", "discharge readiness", "Nursing", True),
                        ("need_education", "patient education", "Nursing", False),
                        (
                            "need_self_management",
                            "supported self management",
                            "Nursing",
                            False,
                        ),
                    ],
                ),
                payload,
            )
        return _upgrade_frame(
            _simple_pathway_frame(
                archetype="ambulatory_treatment",
                needs=[
                    (
                        "need_medication",
                        "medication treatment",
                        "Acute Internal Medicine",
                        True,
                    ),
                    ("need_education", "patient education", "Nursing", True),
                    (
                        "need_self_management",
                        "supported self management",
                        "Nursing",
                        True,
                    ),
                    (
                        "need_follow_up",
                        "clinical follow up",
                        "Acute Internal Medicine",
                        False,
                    ),
                ],
            ),
            payload,
        )

    def _service_identification(self, payload: JsonDict) -> JsonDict:
        active_needs = [
            item
            for item in payload["clinical_pathway_frame"]["care_needs"]
            if item["requiredness"] in {"required", "conditional"}
        ]
        if self.hallucinate_service or (
            self.invalid_candidate_once and payload["stage"] == "service_identification"
        ):
            invalid_candidate_id = (
                "TFC:950" if self.invalid_candidate_once else "TFC:999"
            )
            return {
                "case_summary": "Invalid test response.",
                "selected_services": [
                    {
                        "candidate_id": invalid_candidate_id,
                        "covers_need_ids": [active_needs[0]["need_id"]],
                        "care_phases": ["inpatient_treatment"],
                        "pathway_role": "Invalid role.",
                        "planned_responsibility": "Invalid task.",
                        "trigger_evidence": "Invalid evidence.",
                        "involvement_status": "required",
                        "activation_condition": "",
                        "clinical_reason": "Invalid test response.",
                        "severity": "urgent",
                        "priority": "urgent",
                    }
                ],
                "assumptions": [],
                "clinician_review_items": [],
            }
        grouped: dict[str, list[JsonDict]] = {}
        for need in active_needs:
            grouped.setdefault(need["preferred_owner_type"], []).append(need)
        names = list(grouped)
        patient_text = str(payload["patient_state"]).lower()
        catalog = payload["full_service_catalog"]
        by_name = {item["service_name"]: item for item in catalog}
        selected = []
        for service_index, name in enumerate(names):
            item = by_name[name]
            needs = grouped[name]
            conditional = all(need["requiredness"] == "conditional" for need in needs)
            condition = needs[0]["activation_condition"] if conditional else ""
            selected.append(
                {
                    "candidate_id": item["candidate_id"],
                    "covers_need_ids": [need["need_id"] for need in needs],
                    "care_phases": list(
                        dict.fromkeys(need["phase_id"] for need in needs)
                    ),
                    "pathway_role": f"Provide the {name} capability in the future pathway.",
                    "planned_responsibility": f"Own the {name} part of the future care pathway.",
                    "trigger_evidence": "The supplied clinical state requires this service's work.",
                    "involvement_status": (
                        "conditional" if conditional else "required"
                    ),
                    "activation_condition": condition,
                    "clinical_reason": f"{name} is relevant to the supplied clinical state.",
                    "severity": (
                        "critical"
                        if "sepsis with shock" in patient_text
                        else "urgent"
                        if "appendic" in patient_text
                        else "routine"
                    ),
                    "priority": (
                        "critical"
                        if "sepsis with shock" in patient_text
                        else "urgent"
                        if "appendic" in patient_text
                        else "routine"
                    ),
                    "agent_assignments": [
                        {
                            "agent_id": item["mapped_agent_ids"][0],
                            "owned_need_ids": [need["need_id"] for need in needs],
                            "team_role": (
                                "lead"
                                if service_index == 0
                                else "supporting"
                                if conditional
                                else "core"
                            ),
                            "responsibility": f"Own the {name} care needs for this case.",
                        }
                    ],
                }
            )
        if self.duplicate_semantic_service and "General Surgery" in names:
            duplicate = by_name["General Surgery Service"]
            selected.append(
                {
                    "candidate_id": duplicate["candidate_id"],
                    "covers_need_ids": [grouped["General Surgery"][0]["need_id"]],
                    "care_phases": [grouped["General Surgery"][0]["phase_id"]],
                    "pathway_role": "Duplicate surgical capability.",
                    "planned_responsibility": "Duplicate surgical responsibility.",
                    "trigger_evidence": "The same evidence as General Surgery.",
                    "involvement_status": "required",
                    "activation_condition": "",
                    "clinical_reason": "Invalid semantic duplicate test response.",
                    "severity": "urgent",
                    "priority": "urgent",
                }
            )
        service_by_need = {
            need_id: service
            for service in selected
            for need_id in service["covers_need_ids"]
        }
        if self.combined_involvement_status_once and selected:
            selected[0]["involvement_status"] = "required and conditional"
            selected[0]["activation_condition"] = "model-supplied mixed status"
            self.combined_involvement_status_once = False
        if self.omit_covered_need_once:
            service = next(
                item for item in selected if len(item["covers_need_ids"]) > 1
            )
            omitted_need_id = service["covers_need_ids"].pop()
            for assignment in service["agent_assignments"]:
                assignment["owned_need_ids"] = [
                    need_id
                    for need_id in assignment["owned_need_ids"]
                    if need_id != omitted_need_id
                ]
            self.omit_covered_need_once = False
        domain_coverage = []
        for domain in payload["clinical_pathway_frame"]["pathway_domain_assessment"]:
            covered_services = list(
                dict.fromkeys(
                    service_by_need[need_id]["candidate_id"]
                    for need_id in domain["care_need_ids"]
                    if need_id in service_by_need
                )
            )
            agents = list(
                dict.fromkeys(
                    assignment["agent_id"]
                    for need_id in domain["care_need_ids"]
                    if need_id in service_by_need
                    for assignment in service_by_need[need_id]["agent_assignments"]
                )
            )
            status = (
                "conditional"
                if domain["status"] == "conditional"
                else "covered"
                if covered_services
                else domain["status"]
            )
            domain_coverage.append(
                {
                    "domain_id": domain["domain_id"],
                    "care_need_ids": domain["care_need_ids"],
                    "coverage_status": status,
                    "selected_service_ids": covered_services,
                    "assigned_agent_ids": agents,
                    "selection_rationale": domain["evidence_or_reason"],
                }
            )
        return {
            "case_summary": "Registry services selected for the current treatment plan.",
            "selected_services": selected,
            "assumptions": [],
            "clinician_review_items": [],
            "coverage_gaps": [],
            "domain_coverage_assessment": domain_coverage,
        }

    def _specialist_contribution(self, payload: JsonDict) -> JsonDict:
        selected = payload["selected_agent"]
        agent_id = selected["agent_id"]
        assigned_services = payload["assigned_services"]
        services = [item["service_name"] for item in assigned_services]
        assigned_needs = payload["assigned_care_needs"]
        service_by_need = {
            need_id: service["service_name"]
            for service in assigned_services
            for need_id in service["covers_need_ids"]
        }
        activities: list[JsonDict] = []
        coverage = []
        for need in assigned_needs:
            service = service_by_need[need["need_id"]]
            need_activities = _activities_for_need(agent_id, service, need)
            activities.extend(need_activities)
            coverage.append(
                {
                    "care_need_id": need["need_id"],
                    "coverage_status": (
                        "conditional"
                        if need["requiredness"] == "conditional"
                        else "included"
                    ),
                    "activity_keys": [item["activity_key"] for item in need_activities],
                    "reason": need["clinical_intent"],
                    "other_owner_agent_id": "",
                    "other_owner_service": "",
                }
            )
        return {
            "specialist_summary": f"{' / '.join(services)} contribution to the treatment plan.",
            "clinical_reasoning": "The proposed activities address the supplied clinical state within registry scope.",
            "recommended_activities": activities,
            "coverage_assessment": coverage,
            "domain_coverage_assessment": [
                {
                    "domain_id": domain,
                    "coverage_status": "included",
                    "activity_keys": [item["activity_key"] for item in activities],
                    "reason": "The service contribution addresses this mandatory domain for the test case.",
                }
                for domain in payload["specialty_profile"]["mandatory_coverage_domains"]
            ],
            "risks_or_safety_points": ["Requires qualified clinician validation."],
            "coordination_needs": [],
            "validation_status": DRAFT_REQUIRES_CLINICIAN_VALIDATION,
        }

    def _integration(self, payload: JsonDict) -> JsonDict:
        activities = payload["candidate_activities"]
        activity_ids = [item["activity_id"] for item in activities]
        active = [item for item in activities if item["activation_status"] == "active"]
        conditional = [
            item for item in activities if item["activation_status"] == "conditional"
        ]
        if self.multiple_treatment_paths and len(activity_ids) >= 2:
            shared_ids = [
                item["activity_id"]
                for item in active
                if item["treatment_option_id"] == "option_common"
            ]
            laparoscopic_ids = [
                item["activity_id"]
                for item in active
                if item["treatment_option_id"] == "option_laparoscopic"
            ]
            open_ids = [
                item["activity_id"]
                for item in active
                if item["treatment_option_id"] == "option_open"
            ]
            treatment_paths = [
                {
                    "path_id": "option_laparoscopic",
                    "path_name": "Laparoscopic operative pathway",
                    "when_to_use": "When laparoscopic treatment is clinically selected.",
                    "path_status": "active",
                    "activation_condition": "",
                    "activity_ids": [*shared_ids, *laparoscopic_ids],
                    "advantages": ["Supported minimally invasive option."],
                    "tradeoffs_or_limitations": ["Requires clinician selection."],
                    "clinician_review_items": [],
                },
                {
                    "path_id": "option_open",
                    "path_name": "Open operative pathway",
                    "when_to_use": "When open treatment or conversion is clinically required.",
                    "path_status": "active",
                    "activation_condition": "",
                    "activity_ids": [*shared_ids, *open_ids],
                    "advantages": [
                        "Preserves the supported alternative operative method."
                    ],
                    "tradeoffs_or_limitations": [
                        "Requires clinician confirmation of indication."
                    ],
                    "clinician_review_items": [],
                },
            ]
        else:
            treatment_paths = [
                {
                    "path_id": "option_default",
                    "path_name": "Structured default treatment path",
                    "when_to_use": "When this clinically supported default pathway is selected.",
                    "path_status": "active",
                    "activation_condition": "",
                    "activity_ids": [item["activity_id"] for item in active],
                    "advantages": [],
                    "tradeoffs_or_limitations": [],
                    "clinician_review_items": [],
                }
            ]
        by_condition: dict[str, list[str]] = {}
        for activity in conditional:
            by_condition.setdefault(activity["activation_condition"], []).append(
                activity["activity_id"]
            )
        for index, (condition, conditional_ids) in enumerate(
            by_condition.items(), start=1
        ):
            treatment_paths.append(
                {
                    "path_id": f"conditional_{index}",
                    "path_name": "Conditional pathway capability",
                    "when_to_use": condition,
                    "path_status": "conditional",
                    "activation_condition": condition,
                    "activity_ids": conditional_ids,
                    "advantages": [],
                    "tradeoffs_or_limitations": [],
                    "clinician_review_items": [],
                }
            )
        return {
            "patient_summary": "Patient requires the selected registry-routed clinical management.",
            "mdt_summary": "Selected specialists contributed activities that were integrated into one draft plan.",
            "included_activity_ids": activity_ids,
            "treatment_paths": treatment_paths,
            "duplicate_activities": [],
            "primary_treatment_plan": [
                {
                    "text": item["activity_name"],
                    "source_activity_ids": [item["activity_id"]],
                }
                for item in activities
            ],
            "monitoring_and_escalation": [
                {
                    "text": "Monitor response and escalate deterioration.",
                    "source_activity_ids": [activities[0]["activity_id"]],
                }
            ],
            "post_treatment_or_follow_up_plan": [
                {
                    "text": "Review treatment response and arrange indicated follow-up.",
                    "source_activity_ids": [activities[-1]["activity_id"]],
                }
            ],
            "clinician_review_items": [
                "Confirm indications, contraindications, timing and consent."
            ],
            "conflict_summaries": (
                [
                    {
                        "agents_involved": [activities[0]["responsible_agent_id"]],
                        "clinical_issue": "Direct test safety contraindication.",
                        "recommended_resolution": (
                            "Exclude the affected activity from executable planning."
                        ),
                        "hard_safety_block": True,
                        "affected_activity_ids": [activities[0]["activity_id"]],
                    }
                ]
                if self.hard_block_first_activity
                else []
            ),
        }

    def _pathway_coverage_audit(self, payload: JsonDict) -> JsonDict:
        frame = payload["clinical_pathway_frame"]
        services = payload["selected_services"]["selected_services"]
        team = payload["selected_team"]["members"]
        round_number = int(payload["round"])
        force_finding = self.coverage_correction_once and (
            round_number == 1 or self.coverage_unsafe_after_correction
        )
        findings = []
        if force_finding:
            member = team[0]
            findings.append(
                {
                    "finding_id": "audit_test_activity_gap",
                    "category": (
                        "safety_issue"
                        if self.coverage_unsafe_after_correction
                        else "activity_gap"
                    ),
                    "severity": "blocking",
                    "target_stage": "clinical_agent",
                    "target_agent_ids": [member["agent_id"]],
                    "affected_service_ids": member["service_candidate_ids"],
                    "care_need_ids": [member["owned_need_ids"][0]],
                    "patient_evidence": "The selected agent owns an active care need.",
                    "review_rule": "test_specialty_contract_v1",
                    "required_correction": "Regenerate the targeted contribution once.",
                }
            )
        service_by_id = {item["candidate_id"]: item for item in services}
        service_assessments = []
        for domain in frame["pathway_domain_assessment"]:
            domain_services = list(
                dict.fromkeys(
                    service["candidate_id"]
                    for service in services
                    if set(service["covers_need_ids"]).intersection(
                        domain["care_need_ids"]
                    )
                )
            )
            domain_agents = list(
                dict.fromkeys(
                    assignment["agent_id"]
                    for service_id in domain_services
                    for assignment in service_by_id[service_id]["agent_assignments"]
                )
            )
            service_assessments.append(
                {
                    "domain_id": domain["domain_id"],
                    "assessment_status": (
                        "complete"
                        if domain_services
                        else "not_applicable"
                        if domain["status"] == "not_applicable"
                        else "conditional"
                    ),
                    "service_ids": domain_services,
                    "agent_ids": domain_agents,
                    "reason": domain["evidence_or_reason"],
                }
            )
        return {
            "review_summary": "Global pathway, service, contribution and safety audit completed.",
            "audit_status": "correction_required" if findings else "passed",
            "service_selection_assessment": service_assessments,
            "agent_contribution_assessments": [
                {
                    "agent_id": member["agent_id"],
                    "service_ids": member["service_candidate_ids"],
                    "assessment_status": (
                        "unsafe"
                        if (
                            findings
                            and self.coverage_unsafe_after_correction
                            and member["agent_id"] == team[0]["agent_id"]
                        )
                        else "incomplete"
                        if findings and member["agent_id"] == team[0]["agent_id"]
                        else "complete"
                    ),
                    "covered_domain_ids": list(
                        dict.fromkeys(
                            domain_id
                            for contribution in payload["specialist_contributions"]
                            if contribution["agent_id"] == member["agent_id"]
                            for activity in contribution["recommended_activities"]
                            for domain_id in activity["domain_ids"]
                        )
                    ),
                    "missing_domain_ids": [],
                    "reason": "Contribution matches assigned service scope in the structured test.",
                }
                for member in team
            ],
            "findings": findings,
            "clinician_review_items": [
                "A qualified clinician must validate this AI-generated draft."
            ],
        }


def _surgical_pathway_frame(multiple_options: bool) -> JsonDict:
    options = (
        [
            {
                "option_id": "option_laparoscopic",
                "option_name": "Laparoscopic appendicectomy",
                "decision_status": "pending_responsible_clinician_confirmation",
                "indication_or_condition": "Preferred operative approach when suitable.",
            },
            {
                "option_id": "option_open",
                "option_name": "Open appendicectomy",
                "decision_status": "pending_responsible_clinician_confirmation",
                "indication_or_condition": "Use when open surgery or conversion is clinically required.",
            },
        ]
        if multiple_options
        else []
    )
    surgery_needs = (
        [
            _need(
                "need_laparoscopic_surgery",
                "phase_procedure",
                "laparoscopic surgery",
                "General Surgery",
                True,
                option_id="option_laparoscopic",
            ),
            _need(
                "need_open_surgery",
                "phase_procedure",
                "open surgery",
                "General Surgery",
                True,
                option_id="option_open",
            ),
        ]
        if multiple_options
        else [
            _need(
                "need_surgery",
                "phase_procedure",
                "surgical procedure",
                "General Surgery",
                True,
            )
        ]
    )
    condition = "Activate if diagnostic uncertainty, atypical progression or clinical deterioration occurs."
    needs = [
        _need(
            "need_surgical_decision",
            "phase_assessment",
            "surgical decision",
            "General Surgery",
            True,
        ),
        _need(
            "need_consent",
            "phase_preoperative",
            "shared decision and consent",
            "General Surgery",
            False,
        ),
        _need(
            "need_preoperative_nursing",
            "phase_preoperative",
            "preoperative nursing preparation",
            "Nursing",
            False,
        ),
        _need(
            "need_antimicrobial",
            "phase_preoperative",
            "perioperative antimicrobial decision",
            "General Surgery",
            False,
        ),
        _need(
            "need_fluid_symptom",
            "phase_preoperative",
            "fluid balance and symptom control",
            "Nursing",
            False,
        ),
        _need(
            "need_vte",
            "phase_preoperative",
            "VTE risk assessment and prophylaxis decision",
            "General Surgery",
            False,
        ),
        _need(
            "need_anaesthetic_assessment",
            "phase_preoperative",
            "preoperative anaesthetic assessment",
            "Anaesthetics",
            True,
        ),
        _need(
            "need_anaesthesia",
            "phase_procedure",
            "anaesthesia delivery",
            "Anaesthetics",
            True,
        ),
        *surgery_needs,
        _need(
            "need_specimen",
            "phase_recovery",
            "histopathology specimen analysis",
            "Histopathology",
            True,
        ),
        _need(
            "need_post_anaesthetic",
            "phase_recovery",
            "post anaesthetic recovery",
            "Anaesthetics",
            False,
        ),
        _need(
            "need_postoperative_monitoring",
            "phase_recovery",
            "postoperative nursing monitoring",
            "Nursing",
            False,
        ),
        _need(
            "need_discharge",
            "phase_transition",
            "discharge readiness and education",
            "Nursing",
            False,
        ),
        _need(
            "need_imaging",
            "phase_assessment",
            "diagnostic imaging",
            "Radiology",
            True,
            requiredness="conditional",
            activation_condition=condition,
        ),
    ]
    return {
        "care_context": "emergency_inpatient",
        "primary_archetype": "emergency_surgical",
        "secondary_modules": ["diagnostic_observation", "discharge_transition"],
        "treatment_options": options,
        "phases": [
            _phase("phase_assessment", "Assessment and decision", 1),
            _phase("phase_preoperative", "Preoperative preparation", 2),
            _phase("phase_procedure", "Procedure", 3),
            _phase("phase_recovery", "Recovery", 4),
            _phase("phase_transition", "Discharge and follow-up", 5),
        ],
        "care_needs": needs,
        "missing_information": [],
        "clinician_review_items": [],
    }


def _simple_pathway_frame(
    *,
    archetype: str,
    needs: list[tuple[str, str, str, bool]],
) -> JsonDict:
    return {
        "care_context": "emergency_inpatient",
        "primary_archetype": archetype,
        "secondary_modules": [],
        "treatment_options": [],
        "phases": [_phase("phase_care", "Current care episode", 1)],
        "care_needs": [
            _need(need_id, "phase_care", capability, owner, distinct)
            for need_id, capability, owner, distinct in needs
        ],
        "missing_information": [],
        "clinician_review_items": [],
    }


def _phase(phase_id: str, name: str, sequence: int) -> JsonDict:
    return {
        "phase_id": phase_id,
        "phase_name": name,
        "sequence": sequence,
        "entry_criteria": [],
        "exit_criteria": [f"Complete {name.lower()}."],
        "timing": "As clinically indicated.",
    }


def _upgrade_frame(frame: JsonDict, payload: JsonDict) -> JsonDict:
    domains = list(payload["pathway_domain_packs"].get(frame["primary_archetype"], []))
    for module in frame.get("secondary_modules", []):
        domains.extend(payload["pathway_domain_packs"].get(module, []))
    domains = list(dict.fromkeys(domains))
    links: dict[str, list[str]] = {domain: [] for domain in domains}
    for index, need in enumerate(frame["care_needs"]):
        domain = _domain_for_capability(need["capability_type"], domains, index)
        expected = _expected_activity_types(need["capability_type"])
        need["domain_ids"] = [domain]
        need["lifecycle_stage"] = _lifecycle_stage(expected)
        need["expected_activity_types"] = expected
        need["accountable_owner_type"] = need["preferred_owner_type"]
        links[domain].append(need["need_id"])
    frame["pathway_domain_assessment"] = []
    need_by_id = {item["need_id"]: item for item in frame["care_needs"]}
    for domain in domains:
        need_ids = links[domain]
        conditional = bool(need_ids) and all(
            need_by_id[need_id]["requiredness"] == "conditional" for need_id in need_ids
        )
        frame["pathway_domain_assessment"].append(
            {
                "domain_id": domain,
                "status": "conditional"
                if conditional
                else "included"
                if need_ids
                else "not_applicable",
                "evidence_or_reason": (
                    "The supplied patient state supports the linked care needs."
                    if need_ids
                    else "No patient-specific need is supported for this domain."
                ),
                "care_need_ids": need_ids,
                "activation_condition": (
                    need_by_id[need_ids[0]]["activation_condition"]
                    if conditional
                    else ""
                ),
            }
        )
    return frame


def _domain_for_capability(capability: str, domains: list[str], index: int) -> str:
    text = capability.lower()
    rules = [
        (("imaging", "diagnostic"), "diagnostic_certainty"),
        (("surgical decision",), "treatment_options"),
        (("consent", "shared decision"), "treatment_options"),
        (("preoperative nursing",), "preoperative_readiness"),
        (("anaesthetic assessment",), "anaesthesia_assessment"),
        (("anaesthesia delivery",), "anaesthesia_delivery"),
        (("post anaesthetic",), "post_anaesthetic_recovery"),
        (("antimicrobial", "fluid", "symptom"), "perioperative_support"),
        (("vte",), "vte_assessment"),
        (("surgery", "surgical procedure"), "procedure_delivery"),
        (("histopath", "specimen"), "specimen_handling"),
        (("postoperative",), "postoperative_recovery"),
        (("discharge",), "discharge_transition"),
    ]
    for terms, domain in rules:
        if any(term in text for term in terms) and domain in domains:
            return domain
    return domains[index % len(domains)]


def _expected_activity_types(capability: str) -> list[str]:
    return _activity_types_for_capability(capability)


def _lifecycle_stage(activity_types: list[str]) -> str:
    if any(
        item
        in {
            "surgery",
            "procedure",
            "anaesthesia",
            "fluid_nutrition_management",
            "medication",
            "medication_reconciliation",
            "medication_review",
            "medication_prescription",
            "medication_administration",
            "non_pharmacological_treatment",
            "pain_management",
            "vte_prophylaxis",
        }
        for item in activity_types
    ):
        return "delivery"
    if any(
        item
        in {"post_anaesthetic_recovery", "postoperative_monitoring", "rehabilitation"}
        for item in activity_types
    ):
        return "recovery"
    if any(
        item
        in {"discharge", "follow_up", "patient_education", "supported_self_management"}
        for item in activity_types
    ):
        return "transition"
    if any(
        item in {"nursing_monitoring", "clinical_monitoring"} for item in activity_types
    ):
        return "monitoring"
    if any(
        item in {"preoperative_assessment", "preoperative_preparation"}
        for item in activity_types
    ):
        return "preparation"
    return "assessment"


def _need(
    need_id: str,
    phase_id: str,
    capability: str,
    owner: str,
    distinct: bool,
    *,
    requiredness: str = "required",
    activation_condition: str = "",
    option_id: str = "option_common",
) -> JsonDict:
    return {
        "need_id": need_id,
        "phase_id": phase_id,
        "capability_type": capability,
        "clinical_intent": f"Provide {capability} for the supplied clinical state.",
        "requiredness": requiredness,
        "activation_condition": activation_condition,
        "trigger_evidence": "The supplied patient state supports this care need.",
        "preferred_owner_type": owner,
        "requires_distinct_service": distinct,
        "treatment_option_id": option_id,
        "dependencies": [],
        "completion_expectation": f"Document completion of {capability} and required next action.",
    }


def _activities_for_need(agent_id: str, service: str, need: JsonDict) -> list[JsonDict]:
    # Production agents are contractually required to cover the architect's
    # controlled expected types. Keep the test double aligned with that contract
    # instead of guessing activities again from free-text capability labels.
    activity_types = list(
        need.get("expected_activity_types") or []
    ) or _activity_types_for_capability(need["capability_type"])
    return [
        _activity(agent_id, service, need, activity_type, index)
        for index, activity_type in enumerate(activity_types, start=1)
    ]


def _activity_types_for_capability(value: str) -> list[str]:
    capability = value.lower()
    activity_types = ["specialist_review"]
    if "consent" in capability or "shared decision" in capability:
        activity_types = ["consent_and_capacity"]
    elif "preoperative nursing" in capability:
        activity_types = ["preoperative_preparation"]
    elif (
        "antimicrobial" in capability
        or "medication treatment" in capability
        or "acute treatment" in capability
    ):
        activity_types = ["medication_prescription"]
    elif "fluid" in capability:
        activity_types = ["fluid_nutrition_management"]
    elif "vte" in capability:
        activity_types = ["vte_prophylaxis"]
    elif "anaesthetic assessment" in capability:
        activity_types = ["preoperative_assessment"]
    elif "anaesthesia delivery" in capability:
        activity_types = ["anaesthesia"]
    elif "post anaesthetic" in capability:
        activity_types = ["post_anaesthetic_recovery"]
    elif "surgery" in capability or "surgical procedure" in capability:
        activity_types = ["surgery"]
    elif (
        "histopathology" in capability
        or "specimen analysis" in capability
        or "microbiology" in capability
    ):
        activity_types = ["laboratory_test", "diagnostic_result_review"]
    elif "imaging" in capability:
        activity_types = ["diagnostic_imaging", "diagnostic_result_review"]
    elif "critical nursing" in capability:
        activity_types = ["nursing_monitoring", "medication_administration"]
    elif "nursing monitoring" in capability or "postoperative" in capability:
        activity_types = ["nursing_monitoring"]
    elif "organ support" in capability:
        activity_types = ["non_pharmacological_treatment", "clinical_monitoring"]
    elif "representative" in capability:
        activity_types = ["shared_decision_making"]
    elif "discharge" in capability:
        activity_types = ["discharge"]
    elif "patient education" in capability:
        activity_types = ["patient_education"]
    elif "self management" in capability:
        activity_types = ["supported_self_management"]
    elif "follow up" in capability:
        activity_types = ["follow_up"]
    return activity_types


def _activity(
    agent_id: str,
    service: str,
    need: JsonDict,
    activity_type: str,
    index: int,
) -> JsonDict:
    name = f"{need['capability_type'].capitalize()} — {activity_type.replace('_', ' ')}"
    patient_facing = activity_type in {
        "shared_decision_making",
        "consent_and_capacity",
        "patient_education",
        "supported_self_management",
    }
    consent_activity = activity_type == "consent_and_capacity"
    conditional = need["requiredness"] == "conditional"
    return {
        "activity_key": f"{need['need_id']}:{index}",
        "care_need_id": need["need_id"],
        "phase_id": need["phase_id"],
        "activity_name": name,
        "activity_type": activity_type,
        "treatment_option_id": need["treatment_option_id"],
        "responsible_agent_id": agent_id,
        "responsible_service": service,
        "domain_ids": list(need["domain_ids"]),
        "semantic_scope_key": f"{need['need_id']}:{activity_type}",
        "accountability_role": (
            "execution"
            if activity_type not in {"diagnostic_result_review", "specialist_review"}
            else "interpretation"
        ),
        "source_specificity": "patient_evidence",
        "clinical_purpose": f"Deliver {name.lower()} for the supplied case.",
        "clinical_rationale": "Supported by the supplied clinical state.",
        "decision_status": (
            "pending_patient_decision_or_consent"
            if patient_facing
            else "pending_responsible_clinician_confirmation"
        ),
        "activation_status": "conditional" if conditional else "active",
        "activation_condition": need["activation_condition"],
        "sequence": index,
        "timing": need["activation_condition"]
        if conditional
        else "as clinically indicated",
        "activity_duration": {
            "status": "estimated",
            "minutes_per_occurrence": 30,
            "occurrence_count": 1,
            "estimation_rationale": (
                "Structured clinical stub estimate under ideal immediate "
                "resource availability."
            ),
        },
        "clinical_setting_or_location_need": "appropriate clinical setting",
        "patient_participation": (
            ["Participate in the decision or care activity as able."]
            if patient_facing
            else []
        ),
        "communication_or_consent_requirements": (
            [
                "Explain benefits, risks and alternatives accessibly; confirm capacity and document consent or lawful decision authority."
            ]
            if consent_activity
            else ["Use accessible, patient-centred communication."]
            if patient_facing
            else []
        ),
        "prerequisites": ["Qualified clinician confirmation"],
        "dependencies": list(need["dependencies"]),
        "completion_criteria": [need["completion_expectation"]],
        "monitoring": ["Monitor response, adverse effects and deterioration."],
        "escalation_criteria": ["Escalate clinical deterioration."],
        "evidence_references": [
            "PatientState preliminary diagnosis and current findings"
        ],
        "resource_needs_for_next_layer": ["appropriate clinical capability"],
        "clinician_review_items": [
            "Confirm indication, timing, contraindications and consent."
        ],
        "activity_detail": _activity_detail(activity_type, need),
    }


def _activity_detail(activity_type: str, need: JsonDict) -> JsonDict:
    if activity_type in {
        "diagnostic_imaging",
        "diagnostic_result_review",
        "laboratory_test",
        "diagnostic_test",
    }:
        return {
            "detail_type": "investigation",
            "test_or_specimen": need["capability_type"],
            "urgency": "as clinically indicated",
            "ordering_responsibility": "responsible clinical service",
            "performance_responsibility": "assigned diagnostic service",
            "interpretation_responsibility": "assigned diagnostic specialist",
            "action_responsibility": "responsible clinical service",
        }
    if activity_type in {
        "medication_prescription",
        "medication_administration",
        "medication_review",
        "medication_reconciliation",
        "medication",
        "pain_management",
        "vte_prophylaxis",
    }:
        return {
            "detail_type": "medication",
            "therapeutic_intent": need["clinical_intent"],
            "medicine_or_class": "Protocol-constrained medicine or class pending clinician confirmation",
            "prescribing_responsibility": "responsible prescriber",
            "administration_responsibility": "qualified administering professional",
            "timing_window": "as clinically indicated",
            "adjustment_or_stop_rules": [
                "Review response, contraindications and adverse effects."
            ],
            "order_specificity": "therapeutic_intent_or_class",
            "protocol_reference_ids": [],
        }
    if activity_type in {
        "nursing_monitoring",
        "clinical_monitoring",
        "postoperative_monitoring",
        "post_anaesthetic_recovery",
    }:
        return {
            "detail_type": "monitoring",
            "parameters": [need["capability_type"]],
            "frequency": "risk-adjusted frequency",
            "duration": "until completion criteria are met",
            "targets": ["Stable or improving clinical state"],
        }
    if activity_type in {"surgery", "procedure", "anaesthesia"}:
        return {
            "detail_type": "procedure",
            "indication": need["clinical_intent"],
            "approach": need["capability_type"],
            "contingency_plan": ["Escalate or change approach if clinically required."],
            "intraoperative_or_procedural_decisions": [
                "Document findings and decisions."
            ],
            "specimen_disposition": [
                "Send any indicated specimen to the assigned diagnostic service."
            ],
        }
    if activity_type in {"nursing_care", "preoperative_preparation"}:
        return {
            "detail_type": "nursing_care",
            "care_components": [need["capability_type"]],
            "frequency": "as clinically indicated",
            "documentation_requirements": ["Record care delivery and response."],
            "handover_requirements": [
                "Handover outstanding needs and escalation criteria."
            ],
        }
    if (
        "fluid" in need["capability_type"].lower()
        or "nutrition" in need["capability_type"].lower()
    ):
        return {
            "detail_type": "fluid_nutrition",
            "indication": need["clinical_intent"],
            "strategy": "Protocol-constrained strategy pending clinician confirmation",
            "balance_or_nutrition_targets": ["Maintain clinically appropriate balance"],
            "review_conditions": [
                "Review observations, intake/output and relevant investigations."
            ],
            "order_specificity": "therapeutic_intent_or_class",
            "protocol_reference_ids": [],
        }
    if activity_type in {"shared_decision_making", "consent_and_capacity"}:
        return {
            "detail_type": "generic",
            "description": need["clinical_intent"],
            "delivery_requirements": [
                "Use accessible communication and document the accountable decision process."
            ],
        }
    if activity_type in {
        "discharge",
        "follow_up",
        "safety_netting",
        "patient_education",
        "supported_self_management",
    }:
        return {
            "detail_type": "discharge_follow_up",
            "readiness_criteria": [need["completion_expectation"]],
            "education_items": [need["clinical_intent"]],
            "follow_up_actions": ["Arrange indicated review."],
            "safety_netting": ["Explain deterioration signs and contact route."],
        }
    return {
        "detail_type": "generic",
        "description": need["clinical_intent"],
        "delivery_requirements": ["Qualified clinician review"],
    }
