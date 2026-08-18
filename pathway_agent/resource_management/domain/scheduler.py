"""Global resource scheduling with optional OR-Tools CP-SAT."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import combinations, product

from pathway_agent.resource_management.domain.models import (
    ActivityDisposition,
    CompiledPathway,
    ConditionState,
    ConflictCertificate,
    ConflictItem,
    OperationalActivity,
    ProposalOption,
    ResourceAllocation,
    ResourceProposal,
    ResourceRequirement,
    ResourceSnapshot,
    ScheduleAttempt,
    ScheduleBackend,
    ScheduleEntry,
    TemporalRelation,
)


@dataclass(frozen=True, slots=True)
class _BundleOption:
    activity_id: str
    start_slot: int
    end_slot: int
    allocations: tuple[ResourceAllocation, ...]
    wait_p50_minutes: int
    wait_p90_minutes: int
    deadline_breach_minutes: int


class GlobalScheduleSolver:
    """Schedule all resource-bound activities against one immutable snapshot."""

    component_id = "global_schedule_solver"

    def __init__(
        self,
        *,
        random_seed: int = 42,
        timeout_seconds: float = 10.0,
        prefer_cp_sat: bool = True,
    ) -> None:
        self.random_seed = random_seed
        self.timeout_seconds = timeout_seconds
        self.prefer_cp_sat = prefer_cp_sat

    def schedule(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
        proposals: Sequence[ResourceProposal],
        *,
        previous_entries: Sequence[ScheduleEntry] = (),
    ) -> ScheduleAttempt:
        started = time.monotonic()
        proposal_index = _proposal_index(proposals, snapshot.snapshot_id)
        if self.prefer_cp_sat:
            try:
                attempt = self._schedule_cp_sat(
                    pathway,
                    snapshot,
                    proposal_index,
                    previous_entries=previous_entries,
                )
                return attempt.model_copy(
                    update={"solve_time_ms": int((time.monotonic() - started) * 1000)}
                )
            except ModuleNotFoundError:
                pass
        attempt = self._schedule_fallback(
            pathway,
            snapshot,
            proposal_index,
            previous_entries=previous_entries,
        )
        return attempt.model_copy(
            update={"solve_time_ms": int((time.monotonic() - started) * 1000)}
        )

    def _schedule_fallback(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
        proposal_index: Mapping[str, tuple[ProposalOption, ...]],
        *,
        previous_entries: Sequence[ScheduleEntry],
    ) -> ScheduleAttempt:
        available = snapshot.capacity_index()
        entries: dict[str, ScheduleEntry] = {}
        conflicts: list[ConflictItem] = []
        patient_intervals: list[tuple[int, int, str]] = []
        activity_by_id = {
            activity.activity_id: activity for activity in pathway.activities
        }
        condition_states = {
            condition.condition_id: condition.state for condition in pathway.conditions
        }
        edges_to = _predecessor_edges(pathway)
        previous_by_activity = {entry.activity_id: entry for entry in previous_entries}
        churn = 0

        for activity in _topological_order(pathway):
            static = _static_entry(activity, condition_states=condition_states)
            if static:
                entries[activity.activity_id] = static
                if static.disposition in {
                    ActivityDisposition.UNMAPPED,
                    ActivityDisposition.CONFIGURATION_BLOCKED,
                }:
                    conflicts.append(
                        ConflictItem(
                            conflict_type="mapping_incomplete",
                            activity_id=activity.activity_id,
                            explanation=static.reason
                            or "no explicit operational mapping",
                        )
                    )
                continue

            dependency_start, dependency_failure = _dependency_ready_slot(
                activity,
                edges_to.get(activity.activity_id, ()),
                entries,
                snapshot,
            )
            if dependency_failure:
                entry = _deferred_entry(activity, dependency_failure)
                entries[activity.activity_id] = entry
                conflicts.append(
                    ConflictItem(
                        conflict_type="dependency_unavailable",
                        activity_id=activity.activity_id,
                        explanation=dependency_failure,
                    )
                )
                continue

            earliest = max(
                _ceil_slot(activity.earliest_start, snapshot), dependency_start
            )
            duration_slots = _clinical_activity_duration_slots(activity, snapshot)
            bundle_span_slots = _bundle_span_slots(activity, snapshot)
            latest_start = _latest_start_slot(activity, bundle_span_slots, snapshot)
            choices = _requirement_choices(activity, proposal_index, snapshot)
            if choices is None:
                reason = "no eligible candidate for one or more hard requirements"
                entries[activity.activity_id] = _deferred_entry(activity, reason)
                conflicts.extend(
                    _candidate_conflicts(activity, proposal_index, explanation=reason)
                )
                continue

            selected: _BundleOption | None = None
            for start in range(earliest, latest_start + 1):
                end = start + duration_slots
                if _overlaps_disallowed_activity(
                    activity,
                    start,
                    end,
                    patient_intervals,
                    activity_by_id,
                ):
                    continue
                allocations = _select_available_allocations(
                    activity,
                    choices,
                    start=start,
                    available=available,
                    resources_by_id={
                        item.resource_id: item for item in snapshot.resources
                    },
                    snapshot=snapshot,
                )
                if allocations is None:
                    continue
                selected = _bundle_option(
                    activity,
                    start,
                    end,
                    allocations,
                    proposal_index,
                    snapshot,
                )
                break

            if selected is None:
                reason = "no globally feasible interval within the horizon"
                entries[activity.activity_id] = _deferred_entry(activity, reason)
                conflicts.extend(
                    _capacity_conflicts(
                        activity,
                        choices,
                        earliest,
                        latest_start + bundle_span_slots,
                        reason,
                    )
                )
                continue

            for allocation in selected.allocations:
                for slot in range(allocation.start_slot, allocation.end_slot):
                    key = (allocation.resource_id, slot)
                    available[key] = available.get(key, 0) - allocation.quantity
            patient_intervals.append(
                (
                    selected.start_slot,
                    selected.end_slot,
                    activity.activity_id,
                )
            )
            entry = _scheduled_entry(activity, selected, snapshot)
            entries[activity.activity_id] = entry
            previous = previous_by_activity.get(activity.activity_id)
            if previous and (
                previous.start_slot != entry.start_slot
                or previous.allocations != entry.allocations
            ):
                churn += 1

        ordered_entries = tuple(
            entries[activity.activity_id] for activity in pathway.activities
        )
        certificate = _certificate(pathway, snapshot, conflicts)
        objective = _objective_vector(ordered_entries, certificate, churn=churn)
        return ScheduleAttempt(
            backend=ScheduleBackend.DETERMINISTIC_FALLBACK,
            entries=ordered_entries,
            conflict_certificate=certificate,
            objective_vector=objective,
            solver_status="feasible" if not conflicts else "partial",
        )

    def _schedule_cp_sat(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
        proposal_index: Mapping[str, tuple[ProposalOption, ...]],
        *,
        previous_entries: Sequence[ScheduleEntry],
    ) -> ScheduleAttempt:
        # Import locally so the deterministic fallback remains dependency-light.
        from ortools.sat.python import cp_model

        static_entries: dict[str, ScheduleEntry] = {}
        condition_states = {
            condition.condition_id: condition.state for condition in pathway.conditions
        }
        schedulable: list[OperationalActivity] = []
        all_options: dict[str, tuple[_BundleOption, ...]] = {}
        empty_reasons: dict[str, str] = {}
        base_capacity = snapshot.capacity_index()
        for activity in pathway.activities:
            static = _static_entry(activity, condition_states=condition_states)
            if static:
                static_entries[activity.activity_id] = static
                continue
            choices = _requirement_choices(activity, proposal_index, snapshot)
            if choices is None:
                empty_reasons[activity.activity_id] = (
                    "no eligible candidate for one or more hard requirements"
                )
                continue
            options = _enumerate_bundle_options(
                activity,
                choices,
                proposal_index,
                snapshot,
                base_capacity,
            )
            if not options:
                empty_reasons[activity.activity_id] = (
                    "no capacity-feasible bundle in the planning horizon"
                )
                continue
            schedulable.append(activity)
            all_options[activity.activity_id] = options

        model = cp_model.CpModel()
        option_vars: dict[tuple[str, int], object] = {}
        scheduled_vars: dict[str, object] = {}
        start_vars: dict[str, object] = {}
        end_vars: dict[str, object] = {}
        for activity in schedulable:
            activity_options = all_options[activity.activity_id]
            variables = []
            for index, _option in enumerate(activity_options):
                variable = model.NewBoolVar(f"x_{activity.activity_id}_{index}")
                option_vars[(activity.activity_id, index)] = variable
                variables.append(variable)
            scheduled = model.NewBoolVar(f"scheduled_{activity.activity_id}")
            scheduled_vars[activity.activity_id] = scheduled
            model.Add(sum(variables) == scheduled)
            start = model.NewIntVar(
                0, snapshot.horizon_slots, f"start_{activity.activity_id}"
            )
            end = model.NewIntVar(
                0, snapshot.horizon_slots, f"end_{activity.activity_id}"
            )
            start_vars[activity.activity_id] = start
            end_vars[activity.activity_id] = end
            model.Add(
                start
                == sum(
                    option.start_slot * option_vars[(activity.activity_id, index)]
                    for index, option in enumerate(activity_options)
                )
            )
            model.Add(
                end
                == sum(
                    option.end_slot * option_vars[(activity.activity_id, index)]
                    for index, option in enumerate(activity_options)
                )
            )

        # Resource cumulative capacities at each slot.
        resource_usage: dict[tuple[str, int], list[object]] = defaultdict(list)
        for activity in schedulable:
            for index, option in enumerate(all_options[activity.activity_id]):
                variable = option_vars[(activity.activity_id, index)]
                for allocation in option.allocations:
                    for slot in range(allocation.start_slot, allocation.end_slot):
                        resource_usage[(allocation.resource_id, slot)].append(
                            allocation.quantity * variable
                        )
        for key, terms in resource_usage.items():
            model.Add(sum(terms) <= max(0, base_capacity.get(key, 0)))

        # Overlap is authorised per activity pair, never as a global flag.
        for first, second in combinations(schedulable, 2):
            if _activities_can_overlap(first, second):
                continue
            for slot in range(snapshot.horizon_slots):
                terms = [
                    option_vars[(activity.activity_id, index)]
                    for activity in (first, second)
                    for index, option in enumerate(all_options[activity.activity_id])
                    if option.start_slot <= slot < option.end_slot
                ]
                if terms:
                    model.Add(sum(terms) <= 1)

        for edge in pathway.temporal_edges:
            predecessor = edge.predecessor_activity_id
            successor = edge.successor_activity_id
            if predecessor not in scheduled_vars or successor not in scheduled_vars:
                continue
            model.Add(scheduled_vars[successor] <= scheduled_vars[predecessor])
            lag = math.ceil(edge.minimum_lag_minutes / snapshot.slot_minutes)
            if edge.relation == TemporalRelation.START_TO_START:
                constraint = start_vars[successor] >= start_vars[predecessor] + lag
            else:
                constraint = end_vars[predecessor] + lag <= start_vars[successor]
            model.Add(constraint).OnlyEnforceIf(
                [scheduled_vars[predecessor], scheduled_vars[successor]]
            )

        # Weighted lexicographic approximation with non-overlapping scales.
        objective_terms = []
        for activity in schedulable:
            unscheduled_cost = (6 - activity.priority) * 1_000_000_000
            objective_terms.append(
                unscheduled_cost * (1 - scheduled_vars[activity.activity_id])
            )
            for index, option in enumerate(all_options[activity.activity_id]):
                cost = (
                    option.deadline_breach_minutes * 1_000_000
                    + option.wait_p90_minutes * 1_000
                    + option.end_slot
                )
                objective_terms.append(
                    cost * option_vars[(activity.activity_id, index)]
                )
        model.Minimize(sum(objective_terms))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.timeout_seconds
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = self.random_seed
        status = solver.Solve(model)
        if status == cp_model.UNKNOWN:
            return ScheduleAttempt(
                backend=ScheduleBackend.CP_SAT,
                entries=tuple(
                    static_entries.get(activity.activity_id)
                    or _deferred_entry(activity, "solver timeout")
                    for activity in pathway.activities
                ),
                conflict_certificate=_certificate(
                    pathway,
                    snapshot,
                    [
                        ConflictItem(
                            conflict_type="solver_timeout",
                            explanation="CP-SAT reached the configured time limit",
                        )
                    ],
                ),
                objective_vector=(1, 0, 0, 0, 0),
                solver_status="timeout",
            )

        entries = dict(static_entries)
        conflicts: list[ConflictItem] = []
        previous_by_activity = {entry.activity_id: entry for entry in previous_entries}
        churn = 0
        for activity in pathway.activities:
            if activity.activity_id in entries:
                if entries[activity.activity_id].disposition in {
                    ActivityDisposition.UNMAPPED,
                    ActivityDisposition.CONFIGURATION_BLOCKED,
                }:
                    conflicts.append(
                        ConflictItem(
                            conflict_type="mapping_incomplete",
                            activity_id=activity.activity_id,
                            explanation=entries[activity.activity_id].reason
                            or "mapping incomplete",
                        )
                    )
                continue
            if activity.activity_id in empty_reasons:
                reason = empty_reasons[activity.activity_id]
                entries[activity.activity_id] = _deferred_entry(activity, reason)
                conflicts.append(
                    ConflictItem(
                        conflict_type="capacity_shortfall",
                        activity_id=activity.activity_id,
                        resource_ids=tuple(
                            sorted(
                                {
                                    option.resource_id
                                    for requirement in activity.requirements
                                    for option in proposal_index.get(
                                        requirement.requirement_id, ()
                                    )
                                }
                            )
                        ),
                        shortfall=1,
                        explanation=reason,
                    )
                )
                continue
            selected: _BundleOption | None = None
            for index, option in enumerate(all_options[activity.activity_id]):
                if solver.BooleanValue(option_vars[(activity.activity_id, index)]):
                    selected = option
                    break
            if selected is None:
                reason = "global constraints prevented a safe allocation"
                entries[activity.activity_id] = _deferred_entry(activity, reason)
                conflicts.append(
                    ConflictItem(
                        conflict_type="global_infeasibility",
                        activity_id=activity.activity_id,
                        shortfall=1,
                        explanation=reason,
                    )
                )
                continue
            entry = _scheduled_entry(activity, selected, snapshot)
            entries[activity.activity_id] = entry
            previous = previous_by_activity.get(activity.activity_id)
            if previous and (
                previous.start_slot != entry.start_slot
                or previous.allocations != entry.allocations
            ):
                churn += 1
        ordered = tuple(entries[item.activity_id] for item in pathway.activities)
        certificate = _certificate(pathway, snapshot, conflicts)
        return ScheduleAttempt(
            backend=ScheduleBackend.CP_SAT,
            entries=ordered,
            conflict_certificate=certificate,
            objective_vector=_objective_vector(ordered, certificate, churn=churn),
            solver_status=("optimal" if status == cp_model.OPTIMAL else "feasible"),
        )


def _static_entry(
    activity: OperationalActivity,
    *,
    condition_states: Mapping[str, ConditionState],
) -> ScheduleEntry | None:
    if activity.activation_status == "conditional":
        state = condition_states.get(activity.condition_id or "")
        if state != ConditionState.ACTIVATED:
            return ScheduleEntry(
                activity_id=activity.activity_id,
                source_activity_id=activity.source_activity_id,
                disposition=ActivityDisposition.INACTIVE_CONDITIONAL,
                reason=(
                    f"condition {activity.condition_id} is "
                    f"{state.value if state else 'unknown'}"
                ),
                scheduling_rationale=(
                    "No calendar interval was created because the frozen "
                    "clinical condition is not active."
                ),
                duration_decision_id=activity.duration_decision_id,
                **_result_turnaround_fields(activity),
            )
    if activity.duration_status == "NOT_APPLICABLE":
        return ScheduleEntry(
            activity_id=activity.activity_id,
            source_activity_id=activity.source_activity_id,
            disposition=ActivityDisposition.NOT_APPLICABLE,
            reason=activity.configuration_blocked_reason
            or "clinical duration is explicitly not applicable",
            scheduling_rationale=(
                "No calendar interval was created because this activity is "
                "not applicable in the frozen clinical plan."
            ),
            duration_decision_id=activity.duration_decision_id,
            **_result_turnaround_fields(activity),
        )
    if activity.duration_minutes is None:
        return ScheduleEntry(
            activity_id=activity.activity_id,
            source_activity_id=activity.source_activity_id,
            disposition=ActivityDisposition.UNRESOLVED,
            reason=activity.configuration_blocked_reason
            or "unconstrained execution duration is unresolved",
            scheduling_rationale=(
                "No calendar interval was created because execution duration "
                "is unresolved; no fallback duration was manufactured."
            ),
            duration_decision_id=activity.duration_decision_id,
            **_result_turnaround_fields(activity),
        )
    if activity.configuration_blocked_reason:
        return ScheduleEntry(
            activity_id=activity.activity_id,
            source_activity_id=activity.source_activity_id,
            disposition=ActivityDisposition.CONFIGURATION_BLOCKED,
            reason=activity.configuration_blocked_reason,
            scheduling_rationale=(
                "No calendar interval was created because the activity cannot "
                "be safely expanded into repeated solver intervals."
            ),
            duration_decision_id=activity.duration_decision_id,
            **_result_turnaround_fields(activity),
        )
    if activity.informational or activity.mapping_status == "not_required":
        return ScheduleEntry(
            activity_id=activity.activity_id,
            source_activity_id=activity.source_activity_id,
            disposition=ActivityDisposition.INFORMATIONAL,
            reason="clinical information only; no operational reservation",
            scheduling_rationale=(
                "The activity is retained in the journey but needs no "
                "separate resource reservation."
            ),
            duration_decision_id=activity.duration_decision_id,
            **_result_turnaround_fields(activity),
        )
    if activity.mapping_status == "unmapped":
        return ScheduleEntry(
            activity_id=activity.activity_id,
            source_activity_id=activity.source_activity_id,
            disposition=ActivityDisposition.UNMAPPED,
            reason="no explicit versioned clinical-to-resource mapping",
            scheduling_rationale=(
                "No calendar interval was created because no validated "
                "clinical-to-resource mapping exists."
            ),
            duration_decision_id=activity.duration_decision_id,
            **_result_turnaround_fields(activity),
        )
    return None


def _deferred_entry(activity: OperationalActivity, reason: str) -> ScheduleEntry:
    return ScheduleEntry(
        activity_id=activity.activity_id,
        source_activity_id=activity.source_activity_id,
        disposition=ActivityDisposition.DEFERRED,
        reason=reason,
        scheduling_rationale=(
            "The deterministic solver left this activity unscheduled: " + reason
        ),
        duration_decision_id=activity.duration_decision_id,
        **_result_turnaround_fields(activity),
    )


def _scheduled_entry(
    activity: OperationalActivity,
    option: _BundleOption,
    snapshot: ResourceSnapshot,
) -> ScheduleEntry:
    earliest_slot = _ceil_slot(activity.earliest_start, snapshot)
    return ScheduleEntry(
        activity_id=activity.activity_id,
        source_activity_id=activity.source_activity_id,
        disposition=ActivityDisposition.CONFIRMED,
        start_slot=option.start_slot,
        end_slot=option.end_slot,
        planned_start=snapshot.slot_datetime(option.start_slot),
        planned_end=snapshot.slot_datetime(option.start_slot)
        + timedelta(minutes=activity.duration_minutes or 0),
        allocations=option.allocations,
        clinical_readiness_wait_minutes=max(
            0,
            int(
                (activity.earliest_start - snapshot.horizon_start_utc).total_seconds()
                // 60
            ),
        ),
        resource_queue_wait_minutes=max(0, option.start_slot - earliest_slot)
        * snapshot.slot_minutes,
        service_duration_minutes=activity.duration_minutes or 0,
        wait_p50_minutes=option.wait_p50_minutes,
        wait_p90_minutes=option.wait_p90_minutes,
        deadline_breach_minutes=option.deadline_breach_minutes,
        scheduling_rationale=(
            "GlobalScheduleSolver selected a capacity-feasible interval from "
            "the grounded resource candidates."
        ),
        duration_decision_id=activity.duration_decision_id,
        **_result_turnaround_fields(activity),
    )


def _result_turnaround_fields(
    activity: OperationalActivity,
) -> dict[str, object]:
    """Project grounded result latency without changing solver intervals."""

    return {
        "result_turnaround_minutes": activity.result_turnaround_minutes,
        "result_turnaround_evidence_id": (activity.result_turnaround_evidence_id),
        "result_turnaround_measure": activity.result_turnaround_measure,
        "result_turnaround_provenance": (activity.result_turnaround_provenance),
        "result_turnaround_rationale": (activity.result_turnaround_rationale),
    }


def _bundle_option(
    activity: OperationalActivity,
    start: int,
    end: int,
    allocations: tuple[ResourceAllocation, ...],
    proposal_index: Mapping[str, tuple[ProposalOption, ...]],
    snapshot: ResourceSnapshot,
) -> _BundleOption:
    selected_options = [
        option
        for allocation in allocations
        for option in proposal_index.get(allocation.requirement_id, ())
        if option.resource_id == allocation.resource_id
    ]
    p50 = max([option.wait_p50_minutes for option in selected_options] or [0])
    p90 = max([option.wait_p90_minutes for option in selected_options] or [0])
    breach = 0
    if activity.latest_finish is not None:
        breach = max(
            0,
            int(
                (snapshot.slot_datetime(end) - activity.latest_finish).total_seconds()
                // 60
            ),
        )
    return _BundleOption(
        activity_id=activity.activity_id,
        start_slot=start,
        end_slot=end,
        allocations=allocations,
        wait_p50_minutes=max(
            p50,
            max(0, start - _ceil_slot(activity.earliest_start, snapshot))
            * snapshot.slot_minutes,
        ),
        wait_p90_minutes=max(
            p90,
            max(0, start - _ceil_slot(activity.earliest_start, snapshot))
            * snapshot.slot_minutes,
        ),
        deadline_breach_minutes=breach,
    )


def _requirement_choices(
    activity: OperationalActivity,
    proposal_index: Mapping[str, tuple[ProposalOption, ...]],
    snapshot: ResourceSnapshot,
) -> tuple[tuple[ResourceRequirement, tuple[str, ...]], ...] | None:
    grouped: dict[str, list[ResourceRequirement]] = defaultdict(list)
    ungrouped: list[ResourceRequirement] = []
    for requirement in activity.requirements:
        if requirement.alternative_group:
            grouped[requirement.alternative_group].append(requirement)
        else:
            ungrouped.append(requirement)
    choice_groups: list[tuple[ResourceRequirement, tuple[str, ...]]] = []
    for requirement in sorted(ungrouped, key=lambda item: item.requirement_id):
        candidates = _candidate_ids(requirement, proposal_index)
        if not candidates and requirement.hard:
            return None
        if candidates:
            choice_groups.append((requirement, candidates))
    for group_id in sorted(grouped):
        alternatives: list[tuple[ResourceRequirement, tuple[str, ...]]] = []
        for requirement in sorted(
            grouped[group_id], key=lambda item: item.requirement_id
        ):
            candidates = _candidate_ids(requirement, proposal_index)
            if candidates:
                alternatives.append((requirement, candidates))
        if not alternatives:
            if any(requirement.hard for requirement in grouped[group_id]):
                return None
            continue
        # Preserve all alternatives in one flattened pseudo-choice.  Candidate
        # selection below will choose one requirement/resource pair.
        flattened_candidates = tuple(
            f"{requirement.requirement_id}\0{requirement.quantity}\0{resource_id}"
            for requirement, resource_ids in alternatives
            for resource_id in resource_ids
        )
        first = alternatives[0][0]
        choice_groups.append((first, flattened_candidates))
    return tuple(choice_groups)


def _candidate_ids(
    requirement: ResourceRequirement,
    proposal_index: Mapping[str, tuple[ProposalOption, ...]],
) -> tuple[str, ...]:
    proposal_ids = tuple(
        option.resource_id
        for option in proposal_index.get(requirement.requirement_id, ())
    )
    if requirement.candidate_resource_ids and proposal_ids:
        result = set(requirement.candidate_resource_ids) & set(proposal_ids)
    else:
        result = set(requirement.candidate_resource_ids or proposal_ids)
    return tuple(sorted(result))


def _select_available_allocations(
    activity: OperationalActivity,
    choices: tuple[tuple[ResourceRequirement, tuple[str, ...]], ...],
    *,
    start: int,
    available: Mapping[tuple[str, int], int],
    resources_by_id: Mapping[str, object],
    snapshot: ResourceSnapshot,
) -> tuple[ResourceAllocation, ...] | None:
    allocations: list[ResourceAllocation] = []
    temporary_usage: dict[tuple[str, int], int] = defaultdict(int)
    requirements_by_id = {
        requirement.requirement_id: requirement for requirement in activity.requirements
    }
    for requirement, candidates in choices:
        selected: tuple[str, int, str, int, int] | None = None
        ranked = sorted(
            candidates,
            key=lambda item: _candidate_sort_key(item, requirement, resources_by_id),
        )
        for encoded in ranked:
            if "\0" in encoded:
                parts = encoded.split("\0", 2)
                requirement_id = parts[0]
                quantity = int(parts[1])
                resource_id = parts[2]
            else:
                requirement_id, quantity, resource_id = (
                    requirement.requirement_id,
                    requirement.quantity,
                    encoded,
                )
            selected_requirement = requirements_by_id.get(requirement_id)
            if selected_requirement is None:
                return None
            allocation_start = start + _requirement_offset_slots(
                selected_requirement, activity, snapshot
            )
            allocation_end = allocation_start + _requirement_duration_slots(
                selected_requirement, snapshot
            )
            if allocation_end > snapshot.horizon_slots:
                continue
            if all(
                available.get((resource_id, slot), 0)
                - temporary_usage[(resource_id, slot)]
                >= quantity
                for slot in range(allocation_start, allocation_end)
            ):
                selected = (
                    requirement_id,
                    quantity,
                    resource_id,
                    allocation_start,
                    allocation_end,
                )
                break
        if selected is None:
            return None
        (
            requirement_id,
            quantity,
            resource_id,
            allocation_start,
            allocation_end,
        ) = selected
        allocation = ResourceAllocation(
            requirement_id=requirement_id,
            resource_id=resource_id,
            quantity=quantity,
            start_slot=allocation_start,
            end_slot=allocation_end,
        )
        allocations.append(allocation)
        for slot in range(allocation_start, allocation_end):
            temporary_usage[(resource_id, slot)] += quantity
    return tuple(allocations)


def _candidate_sort_key(
    encoded: str,
    requirement: ResourceRequirement,
    resources_by_id: Mapping[str, object],
) -> tuple[int, str]:
    resource_id = encoded.split("\0")[-1]
    resource = resources_by_id.get(resource_id)
    capabilities = getattr(resource, "capabilities", frozenset())
    preferred_score = len(requirement.preferred_capabilities & capabilities)
    return (-preferred_score, resource_id)


def _enumerate_bundle_options(
    activity: OperationalActivity,
    choices: tuple[tuple[ResourceRequirement, tuple[str, ...]], ...],
    proposal_index: Mapping[str, tuple[ProposalOption, ...]],
    snapshot: ResourceSnapshot,
    base_capacity: Mapping[tuple[str, int], int],
) -> tuple[_BundleOption, ...]:
    earliest = _ceil_slot(activity.earliest_start, snapshot)
    duration = _clinical_activity_duration_slots(activity, snapshot)
    latest = _latest_start_slot(
        activity, _bundle_span_slots(activity, snapshot), snapshot
    )
    resources = {item.resource_id: item for item in snapshot.resources}
    options: list[_BundleOption] = []
    # Limit each abstract requirement to its first eight stable candidates.
    trimmed = tuple(
        (requirement, candidates[:8]) for requirement, candidates in choices
    )
    combinations = tuple(
        combination
        for combination_index, combination in enumerate(
            product(*(candidates for _, candidates in trimmed))
        )
        if combination_index < 128
    )
    maximum_options = 2048
    for start in range(earliest, latest + 1):
        for combination in combinations:
            end = start + duration
            concrete = tuple(
                (requirement, (resource_id,))
                for (requirement, _), resource_id in zip(
                    trimmed, combination, strict=True
                )
            )
            allocations = _select_available_allocations(
                activity,
                concrete,
                start=start,
                available=base_capacity,
                resources_by_id=resources,
                snapshot=snapshot,
            )
            if allocations is None:
                continue
            options.append(
                _bundle_option(
                    activity,
                    start,
                    end,
                    allocations,
                    proposal_index,
                    snapshot,
                )
            )
            if len(options) >= maximum_options:
                break
        if len(options) >= maximum_options:
            break
    return tuple(
        sorted(
            options,
            key=lambda option: (
                option.deadline_breach_minutes,
                option.wait_p90_minutes,
                option.start_slot,
                tuple(allocation.resource_id for allocation in option.allocations),
            ),
        )
    )


def _proposal_index(
    proposals: Sequence[ResourceProposal],
    snapshot_id: str,
) -> dict[str, tuple[ProposalOption, ...]]:
    indexed: dict[str, list[ProposalOption]] = defaultdict(list)
    for proposal in proposals:
        for option in proposal.options:
            if option.valid_until_snapshot_id != snapshot_id:
                continue
            indexed[option.requirement_id].append(option)
    return {
        requirement_id: tuple(
            sorted(
                {option.resource_id: option for option in options}.values(),
                key=lambda item: (
                    item.earliest_available_slot,
                    item.resource_id,
                ),
            )
        )
        for requirement_id, options in indexed.items()
    }


def _ceil_slot(value: datetime, snapshot: ResourceSnapshot) -> int:
    seconds = (value - snapshot.horizon_start_utc).total_seconds()
    return max(0, math.ceil(seconds / (snapshot.slot_minutes * 60)))


def _floor_slot(value: datetime, snapshot: ResourceSnapshot) -> int:
    seconds = (value - snapshot.horizon_start_utc).total_seconds()
    return min(
        snapshot.horizon_slots,
        math.floor(seconds / (snapshot.slot_minutes * 60)),
    )


def _clinical_activity_duration_slots(
    activity: OperationalActivity, snapshot: ResourceSnapshot
) -> int:
    if activity.duration_minutes is None:
        raise ValueError(f"activity {activity.activity_id} has no operational duration")
    return max(1, math.ceil(activity.duration_minutes / snapshot.slot_minutes))


def _requirement_duration_slots(
    requirement: ResourceRequirement, snapshot: ResourceSnapshot
) -> int:
    return max(1, math.ceil(requirement.duration_minutes / snapshot.slot_minutes))


def _requirement_offset_slots(
    requirement: ResourceRequirement,
    activity: OperationalActivity,
    snapshot: ResourceSnapshot,
) -> int:
    if requirement.start_offset_minutes is not None:
        return math.ceil(requirement.start_offset_minutes / snapshot.slot_minutes)
    primary = _clinical_activity_duration_slots(activity, snapshot)
    if requirement.placement_phase == "immediate_recovery":
        return primary
    if requirement.placement_phase == "downstream_inpatient":
        recovery = max(
            (
                _requirement_duration_slots(item, snapshot)
                for item in activity.requirements
                if item.placement_phase == "immediate_recovery"
                or item.resource_kind.value == "pacu_bay"
            ),
            default=0,
        )
        return primary + recovery
    return 0


def _bundle_span_slots(
    activity: OperationalActivity, snapshot: ResourceSnapshot
) -> int:
    return max(
        [_clinical_activity_duration_slots(activity, snapshot)]
        + [
            _requirement_offset_slots(requirement, activity, snapshot)
            + _requirement_duration_slots(requirement, snapshot)
            for requirement in activity.requirements
        ]
    )


def _latest_start_slot(
    activity: OperationalActivity,
    duration_slots: int,
    snapshot: ResourceSnapshot,
) -> int:
    horizon_latest = snapshot.horizon_slots - duration_slots
    if activity.latest_finish is None:
        return horizon_latest
    # A clinical latest finish is treated as a high-cost soft bound.  Keeping
    # horizon_latest here permits a safe late schedule with an explicit breach.
    return horizon_latest


def _predecessor_edges(
    pathway: CompiledPathway,
) -> dict[str, tuple[object, ...]]:
    result: dict[str, list[object]] = defaultdict(list)
    for edge in pathway.temporal_edges:
        result[edge.successor_activity_id].append(edge)
    return {
        key: tuple(
            sorted(
                values,
                key=lambda edge: (
                    edge.predecessor_activity_id,
                    edge.relation.value,
                ),
            )
        )
        for key, values in result.items()
    }


def _dependency_ready_slot(
    activity: OperationalActivity,
    edges: Sequence[object],
    entries: Mapping[str, ScheduleEntry],
    snapshot: ResourceSnapshot,
) -> tuple[int, str | None]:
    ready = 0
    for edge in edges:
        predecessor = entries.get(edge.predecessor_activity_id)
        if predecessor is None or predecessor.start_slot is None:
            return (
                ready,
                f"predecessor {edge.predecessor_activity_id} is not scheduled",
            )
        lag = math.ceil(edge.minimum_lag_minutes / snapshot.slot_minutes)
        if edge.relation == TemporalRelation.START_TO_START:
            ready = max(ready, predecessor.start_slot + lag)
        else:
            ready = max(ready, (predecessor.end_slot or 0) + lag)
    return ready, None


def _topological_order(
    pathway: CompiledPathway,
) -> tuple[OperationalActivity, ...]:
    activities = {activity.activity_id: activity for activity in pathway.activities}
    indegree = dict.fromkeys(activities, 0)
    successors: dict[str, list[str]] = defaultdict(list)
    for edge in pathway.temporal_edges:
        indegree[edge.successor_activity_id] += 1
        successors[edge.predecessor_activity_id].append(edge.successor_activity_id)
    ready = sorted(
        (
            activities[activity_id]
            for activity_id, degree in indegree.items()
            if degree == 0
        ),
        key=lambda item: (item.priority, item.activity_id),
    )
    ordered: list[OperationalActivity] = []
    while ready:
        activity = ready.pop(0)
        ordered.append(activity)
        for successor in sorted(successors[activity.activity_id]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(activities[successor])
                ready.sort(key=lambda item: (item.priority, item.activity_id))
    return tuple(ordered)


def _activities_can_overlap(
    first: OperationalActivity,
    second: OperationalActivity,
) -> bool:
    return (
        second.activity_id in first.parallel_activity_ids
        and first.activity_id in second.parallel_activity_ids
    )


def _overlaps_disallowed_activity(
    activity: OperationalActivity,
    start: int,
    end: int,
    intervals: Iterable[tuple[int, int, str]],
    activity_by_id: Mapping[str, OperationalActivity],
) -> bool:
    return any(
        start < other_end
        and other_start < end
        and not _activities_can_overlap(activity, activity_by_id[other_activity_id])
        for other_start, other_end, other_activity_id in intervals
    )


def _candidate_conflicts(
    activity: OperationalActivity,
    proposal_index: Mapping[str, tuple[ProposalOption, ...]],
    *,
    explanation: str,
) -> list[ConflictItem]:
    result = []
    for requirement in activity.requirements:
        if proposal_index.get(requirement.requirement_id):
            continue
        result.append(
            ConflictItem(
                conflict_type="candidate_unavailable",
                activity_id=activity.activity_id,
                requirement_id=requirement.requirement_id,
                shortfall=requirement.quantity,
                explanation=explanation,
            )
        )
    return result or [
        ConflictItem(
            conflict_type="candidate_unavailable",
            activity_id=activity.activity_id,
            shortfall=1,
            explanation=explanation,
        )
    ]


def _capacity_conflicts(
    activity: OperationalActivity,
    choices: Sequence[tuple[ResourceRequirement, tuple[str, ...]]],
    start: int,
    end: int,
    explanation: str,
) -> list[ConflictItem]:
    return [
        ConflictItem(
            conflict_type="capacity_shortfall",
            activity_id=activity.activity_id,
            requirement_id=requirement.requirement_id,
            resource_ids=tuple(
                sorted(candidate.split("\0")[-1] for candidate in candidates)
            ),
            start_slot=start,
            end_slot=end,
            shortfall=requirement.quantity,
            explanation=explanation,
        )
        for requirement, candidates in choices
    ]


def _certificate(
    pathway: CompiledPathway,
    snapshot: ResourceSnapshot,
    conflicts: Sequence[ConflictItem],
) -> ConflictCertificate | None:
    if not conflicts:
        return None
    payload = "|".join(
        [
            pathway.clinical_plan_hash,
            snapshot.snapshot_id,
            *(
                f"{item.conflict_type}:{item.activity_id}:"
                f"{item.requirement_id}:{','.join(item.resource_ids)}"
                for item in conflicts
            ),
        ]
    )
    return ConflictCertificate(
        certificate_id="conflict:" + sha256(payload.encode("utf-8")).hexdigest()[:20],
        clinical_plan_hash=pathway.clinical_plan_hash,
        snapshot_id=snapshot.snapshot_id,
        conflicts=tuple(conflicts),
    )


def _objective_vector(
    entries: Sequence[ScheduleEntry],
    certificate: ConflictCertificate | None,
    *,
    churn: int,
) -> tuple[int, int, int, int, int]:
    hard_conflicts = len(certificate.conflicts) if certificate else 0
    shortfall = certificate.capacity_shortfall if certificate else 0
    lateness = sum(entry.deadline_breach_minutes for entry in entries)
    p90 = sum(entry.wait_p90_minutes for entry in entries)
    return hard_conflicts, shortfall, lateness, p90, churn
