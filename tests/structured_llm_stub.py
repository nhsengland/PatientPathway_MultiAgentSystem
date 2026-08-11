"""Structured test double matching the layered production agent stages."""

from __future__ import annotations

from pathway_agent.shared.llm.client import StrictJSONSchema
from pathway_agent.shared.serialization import JsonDict


class StructuredLLMStub:
    def __init__(
        self,
        *,
        hallucinate_service: bool = False,
        invalid_candidate_once: bool = False,
        multiple_treatment_paths: bool = False,
        architect_schema_correction_duplicate_routes_once: bool = False,
        invalid_clinical_activity_once: bool = False,
        invalid_clinical_timing_once: bool = False,
    ) -> None:
        self.hallucinate_service = hallucinate_service
        self.invalid_candidate_once = invalid_candidate_once
        self.multiple_treatment_paths = multiple_treatment_paths
        self.architect_schema_correction_duplicate_routes_once = (
            architect_schema_correction_duplicate_routes_once
        )
        self.invalid_clinical_activity_once = invalid_clinical_activity_once
        self.invalid_clinical_timing_once = invalid_clinical_timing_once
        self.calls: list[JsonDict] = []

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_payload: JsonDict,
        output_schema: StrictJSONSchema | None = None,
        validation_retries: int | None = None,
    ) -> JsonDict:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_payload": user_payload,
                "output_schema": output_schema,
                "validation_retries": validation_retries,
            }
        )
        stage = user_payload["stage"]
        if stage in {
            "clinical_pathway_architecture",
            "clinical_pathway_architecture_schema_correction",
        }:
            return self._route_first_pathway_architecture(user_payload)
        if stage in {
            "route_service_group_selection",
            "route_service_group_selection_audit_correction",
        }:
            return self._route_service_group_selection(user_payload)
        if stage in {
            "route_service_selection",
            "route_service_selection_audit_correction",
        }:
            return self._route_service_identification(user_payload)
        if stage in {
            "clinical_activity_generation",
            "clinical_activity_audit_regeneration",
        }:
            contribution = self._specialist_contribution(user_payload)
            if (
                self.invalid_clinical_activity_once
                and stage == "clinical_activity_generation"
            ):
                contribution["activities"][0]["completion_and_safety"].pop(
                    "completion_criteria"
                )
                self.invalid_clinical_activity_once = False
            if (
                self.invalid_clinical_timing_once
                and stage == "clinical_activity_generation"
            ):
                contribution["activities"][0]["clinical_timing"]["urgency"] = "invalid"
                self.invalid_clinical_timing_once = False
            return contribution
        if stage in {
            "route_pathway_coverage_audit",
            "route_pathway_coverage_audit_schema_correction",
        }:
            return self._route_pathway_coverage_audit(user_payload)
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

    def _route_first_pathway_architecture(self, payload: JsonDict) -> JsonDict:
        patient_text = str(payload["patient_state"]).lower()
        patient_evidence = str(
            (
                payload["patient_state"].get("preliminary_diagnosis")
                or [payload["patient_state"].get("chief_complaint") or ""]
            )[0]
        )
        if "appendic" in patient_text:
            specialty = "acute appendicitis surgical treatment"
            route_specs = [
                (
                    "route_operative",
                    "Operative treatment",
                    "leading",
                    "operative",
                    "inpatient",
                    [
                        ("specialty_decision", specialty),
                        ("anaesthesia", "anaesthetic assessment and delivery"),
                        ("surgery", specialty),
                        ("monitoring", "postoperative nursing monitoring"),
                        ("transition_follow_up", "postoperative discharge follow-up"),
                    ],
                )
            ]
            if self.multiple_treatment_paths:
                route_specs.append(
                    (
                        "route_nonoperative",
                        "Non-operative treatment",
                        "plausible_alternative",
                        "medical_conservative",
                        "inpatient",
                        [
                            (
                                "specialty_decision",
                                "acute appendicitis non-operative decision",
                            ),
                            (
                                "medicines_treatment",
                                "acute appendicitis medicines treatment",
                            ),
                            ("monitoring", "inpatient nursing monitoring"),
                        ],
                    )
                )
        elif any(
            term in patient_text for term in ("fracture", "orthopaedic", "orthopedic")
        ):
            route_specs = [
                (
                    "route_fracture_fixation",
                    "Operative fracture management",
                    "leading",
                    "operative",
                    "inpatient",
                    [
                        (
                            "specialty_decision",
                            "fracture treatment decision capability",
                        ),
                        ("anaesthesia", "anaesthetic assessment and delivery"),
                        ("surgery", "operative fracture fixation capability"),
                        ("rehabilitation", "post-fracture functional rehabilitation"),
                    ],
                ),
                (
                    "route_fracture_conservative",
                    "Conservative fracture management",
                    "plausible_alternative",
                    "medical_conservative",
                    "ambulatory_specialty",
                    [
                        (
                            "specialty_decision",
                            "fracture conservative treatment capability",
                        ),
                        ("procedure", "fracture immobilisation capability"),
                        ("transition_follow_up", "fracture specialty follow-up"),
                    ],
                ),
            ]
        elif "sepsis with shock" in patient_text:
            route_specs = [
                (
                    "route_critical_medical",
                    "Critical medical treatment",
                    "leading",
                    "medical_conservative",
                    "critical_care",
                    [
                        ("medicines_treatment", "time-critical sepsis treatment"),
                        ("procedure", "critical organ support capability"),
                        ("monitoring", "critical care nursing monitoring"),
                    ],
                )
            ]
        elif "diagnostic uncertainty" in patient_text:
            route_specs = [
                (
                    "route_observation",
                    "Short-stay diagnostic treatment pathway",
                    "leading",
                    "medical_conservative",
                    "short_stay_observation",
                    [
                        ("clinical_assessment", "acute medical reassessment"),
                        ("diagnostics", "diagnostic imaging and result interpretation"),
                        ("monitoring", "short-stay nursing monitoring"),
                    ],
                )
            ]
        else:
            route_specs = [
                (
                    "route_ambulatory",
                    "Ambulatory medical treatment",
                    "leading",
                    "medical_conservative",
                    "ambulatory_specialty",
                    [
                        (
                            "clinical_assessment",
                            "condition-specific medical assessment",
                        ),
                        (
                            "medicines_treatment",
                            "condition-specific medicines treatment",
                        ),
                        (
                            "transition_follow_up",
                            "ambulatory follow-up and safety-netting",
                        ),
                    ],
                )
            ]

        routes = []
        for spec in route_specs:
            _, route_name, plausibility, strategy, delivery_mode, needs = spec
            condition = (
                "Use when patient factors or treatment suitability favour this alternative."
                if plausibility != "leading"
                else ""
            )
            care_needs = []
            for work_type, capability in needs:
                care_needs.append(
                    {
                        "clinical_purpose": f"Provide {capability} for this route.",
                        "capability_description": capability,
                        "work_type": work_type,
                        "supporting_patient_evidence": [patient_evidence],
                        "activation_condition": "",
                    }
                )
            routes.append(
                {
                    "plausibility": plausibility,
                    "activation_condition": condition,
                    "primary_treatment_strategy": strategy,
                    "route_narrative": (
                        f"{route_name} is supported by the supplied diagnosis and current state."
                    ),
                    "expected_endpoint": "Treatment response reviewed and next care arranged.",
                    "steps": [
                        {
                            "lifecycle_stage": "delivery",
                            "step_description": "Deliver the route-specific treatment course.",
                            "care_delivery_mode": delivery_mode,
                            "care_needs": care_needs,
                        }
                    ],
                }
            )
        if self.architect_schema_correction_duplicate_routes_once:
            if payload["stage"] == "clinical_pathway_architecture":
                return {"routes": [routes[0], dict(routes[0])]}
            if payload["stage"] == "clinical_pathway_architecture_schema_correction":
                self.architect_schema_correction_duplicate_routes_once = False
        return {"routes": routes}

    @staticmethod
    def _route_service_group_selection(payload: JsonDict) -> JsonDict:
        route = payload["route"]
        patient_text = str(payload["patient_context"]).lower()
        titles = {
            _service_title_for_need(need, patient_text)
            for step in route["steps"]
            for need in step["care_needs"]
        }
        selected_groups = [
            {
                "group_id": group["group_id"],
                "selection_reason": (
                    "This group contains a service matching a concrete route "
                    "capability in the structured test case."
                ),
            }
            for group in payload["group_catalog"]
            if titles.intersection(group["service_titles"])
        ]
        if not selected_groups:
            selected_groups = [
                {
                    "group_id": payload["group_catalog"][0]["group_id"],
                    "selection_reason": "Fallback group for the structured test case.",
                }
            ]
        return {
            "route_id": route["route_id"],
            "selected_groups": selected_groups,
        }

    def _route_service_identification(self, payload: JsonDict) -> JsonDict:
        route = payload["route"]
        needs = [need for step in route["steps"] for need in step["care_needs"]]
        if self.hallucinate_service or (
            self.invalid_candidate_once
            and payload["stage"] == "route_service_selection"
        ):
            if self.invalid_candidate_once:
                self.invalid_candidate_once = False
            first_need = needs[0]
            return {
                "route_id": route["route_id"],
                "selected_services": [
                    {
                        "code": "999",
                        "title": "Invalid Service",
                        "team_role": "lead",
                        "priority": "urgent",
                        "involvement_status": "required",
                        "activation_condition": "",
                        "supports_need_ids": [first_need["need_id"]],
                        "responsibility": "Invalid task.",
                        "selection_reason": "Invalid candidate.",
                    },
                ],
            }

        catalog = payload["candidate_services"]
        patient_text = str(payload["patient_context"]).lower()

        def candidate_for(need: JsonDict) -> JsonDict:
            title = _service_title_for_need(need, patient_text)
            return next(item for item in catalog if item["title"] == title)

        grouped: dict[str, tuple[JsonDict, list[JsonDict]]] = {}
        for need in needs:
            candidate = candidate_for(need)
            grouped.setdefault(candidate["code"], (candidate, []))[1].append(need)

        primary_work_types = {
            "operative": {"surgery", "specialty_decision"},
            "interventional_procedural": {"procedure", "specialty_decision"},
            "medical_conservative": {"medicines_treatment", "specialty_decision"},
            "rehabilitative": {"rehabilitation", "specialty_decision"},
            "supportive_palliative": {"supportive_care", "specialty_decision"},
            "other": set(),
        }[route["primary_treatment_strategy"]]
        route_defining_need = next(
            (need for need in needs if need["work_type"] in primary_work_types),
            needs[0],
        )
        lead_candidate = candidate_for(route_defining_need)

        selected_services = []
        for candidate, candidate_needs in grouped.values():
            is_lead = candidate["code"] == lead_candidate["code"]
            need_ids = [item["need_id"] for item in candidate_needs]
            selected_services.append(
                {
                    "code": candidate["code"],
                    "title": candidate["title"],
                    "team_role": "lead" if is_lead else "core",
                    "priority": "urgent" if "appendic" in patient_text else "routine",
                    "involvement_status": "required",
                    "activation_condition": "",
                    "supports_need_ids": need_ids,
                    "responsibility": "Support the assigned route capabilities.",
                    "selection_reason": (
                        f"{candidate['title']} matches the complete route and "
                        "assigned capabilities."
                    ),
                }
            )
        return {
            "route_id": route["route_id"],
            "selected_services": selected_services,
        }

    def _specialist_contribution(self, payload: JsonDict) -> JsonDict:
        assignment = payload["assignments"][0]
        route = payload["coordination_context"]["route"]
        allowed_types = set(payload["agent_profile"]["allowed_activity_types"])
        personnel_name = str(payload["agent_profile"]["agent_name"]).removesuffix(
            " Agent"
        )
        activities: list[JsonDict] = []
        for route_assignment in assignment["route_assignments"]:
            assert route_assignment["route_id"] == route["route_id"]
            needs = [
                {**need, "step_id": step["step_id"]}
                for step in route["steps"]
                for need in step["care_needs"]
                if need["need_id"] in route_assignment["supports_need_ids"]
            ]
            if not needs:
                first_step = route["steps"][0]
                needs = [
                    {
                        "need_id": "",
                        "step_id": first_step["step_id"],
                        "work_type": "other",
                        "clinical_purpose": route_assignment["responsibility"],
                    }
                ]
            for need in needs:
                activities.append(
                    _lean_activity_for_need(
                        route_id=route["route_id"],
                        need=need,
                        allowed_activity_types=allowed_types,
                        personnel_name=personnel_name,
                    )
                )
        return {"activities": activities}

    def _integration(self, payload: JsonDict) -> JsonDict:
        activities = payload["candidate_activities"]
        activity_ids = [item["activity_id"] for item in activities]
        routes = payload["clinical_pathway_frame"]["routes"]
        treatment_paths = []
        for route in routes:
            path_name = (
                f"{route['plausibility'].replace('_', ' ').title()} "
                f"{route['primary_treatment_strategy'].replace('_', ' ')} route"
            )
            advantages = (
                [route["activation_condition"]] if route["activation_condition"] else []
            )
            route_activities = [
                item
                for item in activities
                if item["treatment_option_id"] == route["route_id"]
            ]
            active = [
                item
                for item in route_activities
                if item["activation_status"] == "active"
            ]
            if active:
                treatment_paths.append(
                    {
                        "path_id": route["route_id"],
                        "path_name": path_name,
                        "when_to_use": route["route_narrative"],
                        "path_status": "active",
                        "activation_condition": "",
                        "activity_ids": [item["activity_id"] for item in active],
                        "advantages": advantages,
                        "tradeoffs_or_limitations": [],
                        "clinician_review_items": [],
                    }
                )
            conditional_by_trigger: dict[str, list[str]] = {}
            for item in route_activities:
                if item["activation_status"] == "conditional":
                    conditional_by_trigger.setdefault(
                        item["activation_condition"], []
                    ).append(item["activity_id"])
            for index, (condition, conditional_ids) in enumerate(
                conditional_by_trigger.items(), start=1
            ):
                path_id = (
                    route["route_id"]
                    if not active and len(conditional_by_trigger) == 1
                    else f"{route['route_id']}__conditional_{index}"
                )
                treatment_paths.append(
                    {
                        "path_id": path_id,
                        "path_name": path_name,
                        "when_to_use": condition,
                        "path_status": "conditional",
                        "activation_condition": condition,
                        "activity_ids": conditional_ids,
                        "advantages": advantages,
                        "tradeoffs_or_limitations": [],
                        "clinician_review_items": [],
                    }
                )
        return {
            "patient_summary": "Patient requires the selected registry-routed clinical management.",
            "mdt_summary": "Selected specialists contributed route-scoped activities to one draft plan.",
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
            "clinician_review_items": [],
            "conflict_summaries": [],
        }

    def _route_pathway_coverage_audit(self, payload: JsonDict) -> JsonDict:
        frame = payload["clinical_pathway_frame"]
        route_selections = payload["route_service_selections"]["route_selections"]
        team = payload["selected_team"]["members"]
        need_route = {
            need["need_id"]: route["route_id"]
            for route in frame["routes"]
            for step in route["steps"]
            for need in step["care_needs"]
        }
        route_assessments = []
        for route in frame["routes"]:
            selection = next(
                item
                for item in route_selections
                if item["route_id"] == route["route_id"]
            )
            selected_services = selection["selected_services"]
            route_assessments.append(
                {
                    "route_id": route["route_id"],
                    "assessment_status": (
                        "complete"
                        if route["plausibility"] == "leading"
                        else "conditional"
                    ),
                    "service_ids": [item["code"] for item in selected_services],
                    "agent_ids": list(
                        dict.fromkeys(
                            assignment["agent_id"]
                            for service in selected_services
                            for assignment in service["selected_agents"]
                        )
                    ),
                    "reason": "All route care needs have route-scoped service ownership.",
                }
            )
        return {
            "review_summary": "Route, service, contribution and safety audit completed.",
            "audit_status": "passed",
            "route_service_assessments": route_assessments,
            "agent_contribution_assessments": [
                {
                    "agent_id": member["agent_id"],
                    "service_ids": member["service_candidate_ids"],
                    "assessment_status": "complete",
                    "covered_route_ids": list(
                        dict.fromkeys(
                            need_route[need_id] for need_id in member["owned_need_ids"]
                        )
                    ),
                    "missing_route_ids": [],
                    "reason": "Contribution covers its assigned route care needs.",
                }
                for member in team
            ],
            "findings": [],
            "clinician_review_items": [],
        }


def _service_title_for_need(need: JsonDict, patient_text: str) -> str:
    capability_text = " ".join(
        [
            str(need["capability_description"]).lower(),
            str(need["work_type"]).lower(),
        ]
    )
    if "anaesth" in capability_text:
        return "Anaesthetics"
    if "rehabilitation" in capability_text:
        return "Physiotherapy"
    if "nursing" in capability_text or "monitoring" in capability_text:
        return "Nursing"
    if "imaging" in capability_text:
        return "Diagnostic Imaging"
    if any(term in patient_text for term in ("fracture", "orthopaedic", "orthopedic")):
        return "Trauma and Orthopaedics"
    if "appendic" in patient_text:
        return "General Surgery"
    if "critical" in capability_text or "organ support" in capability_text:
        return "Intensive Care Medicine"
    return "Acute Internal Medicine"


def _lean_activity_for_need(
    *,
    route_id: str,
    need: JsonDict,
    allowed_activity_types: set[str],
    personnel_name: str,
) -> JsonDict:
    preferred = {
        "clinical_assessment": "clinical_assessment",
        "diagnostics": "diagnostic_test",
        "specialty_decision": "specialist_review",
        "medicines_treatment": "medication_review",
        "procedure": "procedure",
        "surgery": "surgery",
        "anaesthesia": "anaesthesia",
        "monitoring": "clinical_monitoring",
        "bedside_care": "nursing_care",
        "rehabilitation": "rehabilitation",
        "supportive_care": "palliative_or_supportive_care",
        "transition_follow_up": "follow_up",
        "patient_decision_capacity": "shared_decision_making",
        "other": "other",
    }.get(str(need["work_type"]), "other")
    activity_type = (
        preferred
        if preferred in allowed_activity_types
        else next(iter(sorted(allowed_activity_types)))
    )
    purpose = str(need.get("clinical_purpose") or "Complete the assigned service work")
    return {
        "pathway_mapping": {
            "route_id": route_id,
            "step_id": need["step_id"],
            "care_need_ids": [need["need_id"]] if need.get("need_id") else [],
        },
        "activity_name": f"Deliver {activity_type.replace('_', ' ')}",
        "activity_type": activity_type,
        "clinical_rationale": purpose,
        "responsibilities": [
            {
                "responsibility_name": f"Complete and document: {purpose}",
                "responsible_personnel": [personnel_name],
            }
        ],
        "clinical_timing": {
            "urgency": "unspecified",
            "clinical_window": "",
            "timing_rationale": "",
        },
        "delivery_requirements": {
            "clinical_setting": "unspecified_clinical_setting",
            "required_capabilities": [],
        },
        "completion_and_safety": {
            "completion_criteria": [f"Complete and document: {purpose}"],
            "monitoring": ["Monitor response and deterioration when relevant."],
            "escalation_criteria": ["Escalate clinically significant deterioration."],
        },
        "detail": _lean_activity_detail(activity_type, purpose),
    }


def _lean_activity_detail(activity_type: str, purpose: str) -> JsonDict:
    if activity_type in {
        "diagnostic_imaging",
        "diagnostic_result_review",
        "laboratory_test",
        "diagnostic_test",
    }:
        return {
            "test_or_specimen": purpose,
            "urgency": "as clinically indicated",
            "result_action": "Review the result and act on clinically significant findings.",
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
            "therapeutic_intent": purpose,
            "medicine_or_class": "Clinically appropriate medicine or class",
            "timing_window": "as clinically indicated",
            "adjustment_or_stop_rules": ["Review response and adverse effects."],
        }
    if activity_type in {
        "nursing_monitoring",
        "clinical_monitoring",
        "postoperative_monitoring",
        "post_anaesthetic_recovery",
    }:
        return {
            "parameters": [purpose],
            "frequency": "risk-adjusted frequency",
            "duration": "until completion criteria are met",
            "targets": ["Stable or improving clinical state"],
        }
    if activity_type in {"surgery", "procedure", "anaesthesia"}:
        return {
            "indication": purpose,
            "approach": "Clinically appropriate approach",
            "contingencies": ["Escalate or change approach if clinically required."],
        }
    if activity_type in {"nursing_care", "preoperative_preparation"}:
        return {
            "care_components": [purpose],
            "frequency": "as clinically indicated",
            "handover_requirements": [
                "Handover outstanding needs and escalation criteria."
            ],
        }
    if activity_type == "fluid_nutrition_management":
        return {
            "indication": purpose,
            "strategy": "Clinically appropriate fluid or nutrition strategy",
            "targets": ["Maintain clinically appropriate balance"],
            "review_conditions": ["Review response and relevant observations."],
        }
    if activity_type in {
        "discharge",
        "follow_up",
        "safety_netting",
        "patient_education",
        "supported_self_management",
    }:
        return {
            "readiness_criteria": [purpose],
            "education_items": [purpose],
            "follow_up_actions": ["Arrange indicated review."],
            "safety_netting": ["Explain deterioration signs and contact route."],
        }
    return {"description": purpose}
