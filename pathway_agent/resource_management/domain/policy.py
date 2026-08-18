"""Resource-plan policy actions and deterministic safety validation."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from collections.abc import Mapping
from hashlib import sha256

from pathway_agent.resource_management.domain.evaluators import (
    executable_placement_envelopes,
)
from pathway_agent.resource_management.domain.models import (
    ActivityDisposition,
    CapacitySlot,
    CapacityTransformationAction,
    CompiledPathway,
    ConflictCertificate,
    ResourceSnapshot,
    ScheduleAttempt,
    ScheduleValidationResult,
    SiteManagerActionDefinition,
    SiteManagerActionType,
    content_hash,
)
from pathway_agent.resource_management.domain.scheduler import (
    _requirement_duration_slots,
    _requirement_offset_slots,
)


class PolicyViolation(ValueError):
    pass


class PolicyGuard:
    """Validate that operational changes stay inside the frozen plan boundary."""

    component_id = "policy_guard"

    def validate_action(
        self,
        action: CapacityTransformationAction,
        *,
        definition: SiteManagerActionDefinition,
        before: ResourceSnapshot,
        after: ResourceSnapshot,
        used_count: int,
    ) -> ScheduleValidationResult:
        violations: list[str] = []
        if not definition.authorised:
            violations.append("action definition is not authorised")
        if action.definition_id != definition.action_id:
            violations.append("action definition ID mismatch")
        if action.action_type != definition.action_type:
            violations.append("action type mismatch")
        if action.quantity > definition.maximum_quantity:
            violations.append("action exceeds authorised quantity")
        if used_count > definition.maximum_uses:
            violations.append("action exceeds maximum uses")
        if action.start_slot < definition.start_slot:
            violations.append("action starts before authorised interval")
        authorised_end = definition.end_slot or before.horizon_slots
        if action.end_slot > authorised_end:
            violations.append("action ends after authorised interval")
        if (
            definition.target_resource_ids
            and action.target_resource_id not in definition.target_resource_ids
        ):
            violations.append("target resource is outside the action catalogue")
        if definition.requires_source_decrement and not action.source_resource_id:
            violations.append("resource-conserving action has no source")
        if (
            action.source_resource_id
            and definition.source_resource_ids
            and action.source_resource_id not in definition.source_resource_ids
        ):
            violations.append("source resource is outside the action catalogue")
        if action.clinical_plan_hash_before != action.clinical_plan_hash_after:
            violations.append("action changed the frozen clinical plan hash")
        if before.hospital_model_id != after.hospital_model_id:
            violations.append("action changed hospital model")
        if before.scenario_id != after.scenario_id:
            violations.append("action changed scenario")
        if before.horizon_start_utc != after.horizon_start_utc:
            violations.append("action changed planning horizon")
        if definition.requires_source_decrement:
            before_sum = _staffed_sum(
                before,
                action.source_resource_id,
                action.start_slot,
                action.end_slot,
            ) + _staffed_sum(
                before,
                action.target_resource_id,
                action.start_slot,
                action.end_slot,
            )
            after_sum = _staffed_sum(
                after,
                action.source_resource_id,
                action.start_slot,
                action.end_slot,
            ) + _staffed_sum(
                after,
                action.target_resource_id,
                action.start_slot,
                action.end_slot,
            )
            if before_sum != after_sum:
                violations.append("source/target capacity is not conserved")
        return ScheduleValidationResult(
            valid=not violations, violations=tuple(violations)
        )


class AuthorizedCapacityActionExecutor:
    """Apply at most one useful, catalogued action per rebalance round."""

    component_id = "authorized_capacity_action_executor"
    max_rounds = 3

    def propose_and_apply(
        self,
        certificate: ConflictCertificate,
        snapshot: ResourceSnapshot,
        *,
        round_index: int,
        clinical_plan_hash: str,
        action_use_counts: Mapping[str, int] | None = None,
        selected_definition_id: str | None = None,
    ) -> (
        tuple[
            CapacityTransformationAction,
            ResourceSnapshot,
            SiteManagerActionDefinition,
        ]
        | None
    ):
        if not 1 <= round_index <= self.max_rounds:
            return None
        if certificate.clinical_plan_hash != clinical_plan_hash:
            return None
        use_counts = action_use_counts or {}
        conflicted_resources = {
            resource_id
            for conflict in certificate.conflicts
            for resource_id in conflict.resource_ids
        }
        conflict_start = min(
            (
                conflict.start_slot
                for conflict in certificate.conflicts
                if conflict.start_slot is not None
            ),
            default=0,
        )
        conflict_end = max(
            (
                conflict.end_slot
                for conflict in certificate.conflicts
                if conflict.end_slot is not None
            ),
            default=snapshot.horizon_slots,
        )
        definitions = sorted(
            (
                definition
                for definition in snapshot.action_catalog
                if definition.authorised
                and use_counts.get(definition.action_id, 0) < definition.maximum_uses
                and (
                    selected_definition_id is None
                    or definition.action_id == selected_definition_id
                )
            ),
            key=lambda item: (item.priority, item.action_id),
        )
        for definition in definitions:
            result = self._try_definition(
                definition,
                snapshot,
                conflicted_resources=conflicted_resources,
                conflict_start=conflict_start,
                conflict_end=conflict_end,
                round_index=round_index,
                clinical_plan_hash=clinical_plan_hash,
            )
            if result:
                action, transformed = result
                return action, transformed, definition
        return None

    def _try_definition(
        self,
        definition: SiteManagerActionDefinition,
        snapshot: ResourceSnapshot,
        *,
        conflicted_resources: set[str],
        conflict_start: int,
        conflict_end: int,
        round_index: int,
        clinical_plan_hash: str,
    ) -> tuple[CapacityTransformationAction, ResourceSnapshot] | None:
        start = max(definition.start_slot, conflict_start)
        end = min(
            definition.end_slot or snapshot.horizon_slots,
            max(start + 1, conflict_end),
        )
        if end <= start:
            return None
        if definition.action_type == SiteManagerActionType.MOVE_ANONYMOUS_CAPACITY:
            return self._move_anonymous_block(
                definition,
                snapshot,
                conflicted_resources=conflicted_resources,
                round_index=round_index,
                clinical_plan_hash=clinical_plan_hash,
            )
        if (
            definition.action_type
            == SiteManagerActionType.RESEQUENCE_PROVISIONAL_DEMAND
        ):
            return self._resequence_anonymous_block(
                definition,
                snapshot,
                conflicted_resources=conflicted_resources,
                round_index=round_index,
                clinical_plan_hash=clinical_plan_hash,
            )
        targets = sorted(set(definition.target_resource_ids) & conflicted_resources)
        if not targets:
            return None
        target = targets[0]
        quantity = definition.maximum_quantity
        source: str | None = None
        if definition.requires_source_decrement:
            sources = sorted(
                resource_id
                for resource_id in definition.source_resource_ids
                if resource_id != target
            )
            if not sources:
                return None
            source = sources[0]
        action = CapacityTransformationAction(
            action_instance_id=_action_id(
                definition.action_id,
                snapshot.snapshot_id,
                str(round_index),
                target,
            ),
            definition_id=definition.action_id,
            action_type=definition.action_type,
            source_resource_id=source,
            target_resource_id=target,
            start_slot=start,
            end_slot=end,
            quantity=quantity,
            round_index=round_index,
            reason=(
                f"resolve conflict {certificate_hint(conflicted_resources)} "
                f"using authorised action {definition.action_id}"
            ),
            clinical_plan_hash_before=clinical_plan_hash,
            clinical_plan_hash_after=clinical_plan_hash,
        )
        transformed = _apply_capacity_action(snapshot, action)
        if transformed is None:
            return None
        return action, transformed

    def _move_anonymous_block(
        self,
        definition: SiteManagerActionDefinition,
        snapshot: ResourceSnapshot,
        *,
        conflicted_resources: set[str],
        round_index: int,
        clinical_plan_hash: str,
    ) -> tuple[CapacityTransformationAction, ResourceSnapshot] | None:
        resources = {resource.resource_id: resource for resource in snapshot.resources}
        for block in sorted(
            snapshot.anonymous_demand_blocks, key=lambda item: item.block_id
        ):
            if not block.movable or block.resource_id not in conflicted_resources:
                continue
            if (
                definition.source_resource_ids
                and block.resource_id not in definition.source_resource_ids
            ):
                continue
            destinations = sorted(
                set(block.allowed_destination_ids) & set(definition.target_resource_ids)
            )
            for destination in destinations:
                target = resources.get(destination)
                if not target:
                    continue
                if not block.required_capabilities.issubset(target.capabilities):
                    continue
                quantity = min(block.quantity, definition.maximum_quantity)
                action = CapacityTransformationAction(
                    action_instance_id=_action_id(
                        definition.action_id,
                        snapshot.snapshot_id,
                        str(round_index),
                        block.block_id,
                    ),
                    definition_id=definition.action_id,
                    action_type=definition.action_type,
                    source_resource_id=block.resource_id,
                    target_resource_id=destination,
                    start_slot=block.start_slot,
                    end_slot=block.end_slot,
                    quantity=quantity,
                    anonymous_block_id=block.block_id,
                    round_index=round_index,
                    reason="move a capability-compatible anonymous capacity block",
                    clinical_plan_hash_before=clinical_plan_hash,
                    clinical_plan_hash_after=clinical_plan_hash,
                )
                updated_blocks = tuple(
                    (
                        item.model_copy(update={"resource_id": destination})
                        if item.block_id == block.block_id
                        else item
                    )
                    for item in snapshot.anonymous_demand_blocks
                )
                return action, _versioned_snapshot(
                    snapshot, anonymous_demand_blocks=updated_blocks
                )
        return None

    def _resequence_anonymous_block(
        self,
        definition: SiteManagerActionDefinition,
        snapshot: ResourceSnapshot,
        *,
        conflicted_resources: set[str],
        round_index: int,
        clinical_plan_hash: str,
    ) -> tuple[CapacityTransformationAction, ResourceSnapshot] | None:
        for block in sorted(
            snapshot.anonymous_demand_blocks,
            key=lambda item: (-item.priority_class, item.block_id),
        ):
            if (
                not block.movable
                or block.resource_id not in conflicted_resources
                or block.priority_class < 3
            ):
                continue
            duration = block.end_slot - block.start_slot
            new_end = snapshot.horizon_slots
            new_start = new_end - duration
            if new_start <= block.start_slot:
                continue
            action = CapacityTransformationAction(
                action_instance_id=_action_id(
                    definition.action_id,
                    snapshot.snapshot_id,
                    str(round_index),
                    block.block_id,
                ),
                definition_id=definition.action_id,
                action_type=definition.action_type,
                source_resource_id=block.resource_id,
                target_resource_id=block.resource_id,
                start_slot=block.start_slot,
                end_slot=block.end_slot,
                quantity=min(block.quantity, definition.maximum_quantity),
                anonymous_block_id=block.block_id,
                round_index=round_index,
                reason="resequence lower-priority provisional anonymous demand",
                clinical_plan_hash_before=clinical_plan_hash,
                clinical_plan_hash_after=clinical_plan_hash,
            )
            updated = tuple(
                (
                    item.model_copy(
                        update={"start_slot": new_start, "end_slot": new_end}
                    )
                    if item.block_id == block.block_id
                    else item
                )
                for item in snapshot.anonymous_demand_blocks
            )
            return action, _versioned_snapshot(
                snapshot, anonymous_demand_blocks=updated
            )
        return None


class ScheduleValidator:
    """Prove accounting, capacity, patient-unary and precedence invariants."""

    def validate(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
        attempt: ScheduleAttempt,
    ) -> ScheduleValidationResult:
        violations: list[str] = []
        expected_ids = [activity.activity_id for activity in pathway.activities]
        actual_ids = [entry.activity_id for entry in attempt.entries]
        counts = Counter(actual_ids)
        for activity_id in expected_ids:
            if counts[activity_id] != 1:
                violations.append(
                    f"activity {activity_id} has {counts[activity_id]} dispositions"
                )
        unexpected = set(actual_ids) - set(expected_ids)
        if unexpected:
            violations.append(
                "unexpected activity dispositions: " + ", ".join(sorted(unexpected))
            )
        entries = {entry.activity_id: entry for entry in attempt.entries}
        activities = {activity.activity_id: activity for activity in pathway.activities}
        resources_by_id = {
            resource.resource_id: resource for resource in snapshot.resources
        }
        for activity_id, activity in activities.items():
            entry = entries.get(activity_id)
            if not entry:
                continue
            if (
                entry.disposition == ActivityDisposition.INACTIVE_CONDITIONAL
                and entry.allocations
            ):
                violations.append(
                    f"inactive condition {activity_id} consumes resources"
                )
            if activity.mapping_status == "unmapped" and entry.disposition not in {
                ActivityDisposition.INACTIVE_CONDITIONAL,
                ActivityDisposition.UNMAPPED,
                ActivityDisposition.CONFIGURATION_BLOCKED,
            }:
                violations.append(f"unmapped activity {activity_id} was scheduled")
            if entry.start_slot is not None:
                allocated_requirements = [
                    allocation.requirement_id for allocation in entry.allocations
                ]
                known_requirements = {
                    requirement.requirement_id: requirement
                    for requirement in activity.requirements
                }
                unknown_requirements = set(allocated_requirements) - set(
                    known_requirements
                )
                if unknown_requirements:
                    violations.append(
                        f"{activity_id} has allocations for unknown requirements: "
                        + ", ".join(sorted(unknown_requirements))
                    )
                ungrouped_hard = {
                    requirement.requirement_id
                    for requirement in activity.requirements
                    if requirement.hard and not requirement.alternative_group
                }
                missing = ungrouped_hard - set(allocated_requirements)
                if missing:
                    violations.append(
                        f"{activity_id} is missing atomic hard resources: "
                        + ", ".join(sorted(missing))
                    )
                alternative_groups: dict[str, set[str]] = defaultdict(set)
                for requirement in activity.requirements:
                    if requirement.hard and requirement.alternative_group:
                        alternative_groups[requirement.alternative_group].add(
                            requirement.requirement_id
                        )
                for group_id, requirement_ids in alternative_groups.items():
                    if not requirement_ids.intersection(allocated_requirements):
                        violations.append(
                            f"{activity_id} has no allocation for alternative "
                            f"group {group_id}"
                        )
                for allocation in entry.allocations:
                    requirement = known_requirements.get(allocation.requirement_id)
                    resource = resources_by_id.get(allocation.resource_id)
                    if requirement is None or resource is None:
                        continue
                    if resource.resource_kind != requirement.resource_kind:
                        violations.append(
                            f"{activity_id} resource {resource.resource_id} "
                            "has the wrong resource kind"
                        )
                    if allocation.quantity != requirement.quantity:
                        violations.append(
                            f"{activity_id} allocation quantity for "
                            f"{requirement.requirement_id} differs from the "
                            "mapped requirement"
                        )
                    expected_start = entry.start_slot + _requirement_offset_slots(
                        requirement, activity, snapshot
                    )
                    expected_end = expected_start + _requirement_duration_slots(
                        requirement, snapshot
                    )
                    if (
                        allocation.start_slot != expected_start
                        or allocation.end_slot != expected_end
                    ):
                        violations.append(
                            f"{activity_id} allocation interval for "
                            f"{requirement.requirement_id} differs from its "
                            "atomic bundle contract"
                        )
                    if not requirement.required_capabilities.issubset(
                        resource.capabilities
                    ):
                        violations.append(
                            f"{activity_id} resource {resource.resource_id} "
                            "does not satisfy hard capabilities"
                        )
                    if requirement.forbidden_capabilities.intersection(
                        resource.capabilities
                    ):
                        violations.append(
                            f"{activity_id} resource {resource.resource_id} "
                            "has a forbidden capability"
                        )

        available = snapshot.capacity_index()
        usage: dict[tuple[str, int], int] = defaultdict(int)
        resources = set(resources_by_id)
        for entry in attempt.entries:
            if entry.end_slot is not None and entry.end_slot > snapshot.horizon_slots:
                violations.append(f"{entry.activity_id} exceeds horizon")
            for allocation in entry.allocations:
                if allocation.resource_id not in resources:
                    violations.append(
                        f"{entry.activity_id} uses unknown resource "
                        f"{allocation.resource_id}"
                    )
                    continue
                if allocation.end_slot > snapshot.horizon_slots:
                    violations.append(
                        f"{entry.activity_id} allocation for "
                        f"{allocation.resource_id} exceeds horizon"
                    )
                for slot in range(allocation.start_slot, allocation.end_slot):
                    usage[(allocation.resource_id, slot)] += allocation.quantity
        for key, quantity in usage.items():
            if quantity > available.get(key, 0):
                violations.append(
                    f"resource {key[0]} over-allocated at slot {key[1]}: "
                    f"{quantity}>{available.get(key, 0)}"
                )

        patient_intervals = sorted(
            (
                entry.start_slot,
                entry.end_slot,
                entry.activity_id,
            )
            for entry in attempt.entries
            if entry.start_slot is not None
            and entry.end_slot is not None
        )
        for previous, current in itertools.combinations(patient_intervals, 2):
            previous_activity = activities[previous[2]]
            current_activity = activities[current[2]]
            overlap_authorised = (
                current[2] in previous_activity.parallel_activity_ids
                and previous[2] in current_activity.parallel_activity_ids
            )
            if current[0] < previous[1] and not overlap_authorised:
                violations.append(
                    f"patient overlap between {previous[2]} and {current[2]}"
                )

        for edge in pathway.temporal_edges:
            predecessor = entries.get(edge.predecessor_activity_id)
            successor = entries.get(edge.successor_activity_id)
            if (
                predecessor is None
                or successor is None
                or predecessor.start_slot is None
                or successor.start_slot is None
            ):
                continue
            lag_slots = (
                edge.minimum_lag_minutes + snapshot.slot_minutes - 1
            ) // snapshot.slot_minutes
            required = (
                predecessor.start_slot + lag_slots
                if edge.relation.value == "start_to_start"
                else (predecessor.end_slot or 0) + lag_slots
            )
            if successor.start_slot < required:
                violations.append(
                    f"precedence violation {edge.predecessor_activity_id} -> "
                    f"{edge.successor_activity_id}"
                )
        ward_sequence = [
            (
                entry.start_slot,
                next(
                    (
                        allocation.resource_id
                        for allocation in entry.allocations
                        if resources_by_id.get(allocation.resource_id)
                        and resources_by_id[allocation.resource_id].resource_kind.value
                        in {"ward_bed", "critical_care_bed"}
                    ),
                    None,
                ),
            )
            for entry in attempt.entries
            if entry.start_slot is not None
        ]
        ward_ids = [
            ward_id for _, ward_id in sorted(ward_sequence) if ward_id is not None
        ]
        transfers = sum(
            previous != current for previous, current in itertools.pairwise(ward_ids)
        )
        executable_envelopes = executable_placement_envelopes(pathway)
        if executable_envelopes:
            allowed_transfers = min(
                envelope.maximum_transfers for envelope in executable_envelopes
            )
            moves_allowed = all(
                envelope.move_allowed for envelope in executable_envelopes
            )
            if transfers > allowed_transfers:
                violations.append(
                    f"ward transfers {transfers} exceed clinical maximum "
                    f"{allowed_transfers}"
                )
            if transfers and not moves_allowed:
                violations.append("ward transfer occurred when moves are forbidden")
        return ScheduleValidationResult(
            valid=not violations, violations=tuple(violations)
        )


def _apply_capacity_action(
    snapshot: ResourceSnapshot,
    action: CapacityTransformationAction,
) -> ResourceSnapshot | None:
    resources = {resource.resource_id: resource for resource in snapshot.resources}
    target = resources.get(action.target_resource_id)
    if target is None:
        return None
    rows = {
        (row.resource_id, row.slot_index): row for row in snapshot.capacity_calendar
    }
    for slot in range(action.start_slot, action.end_slot):
        target_key = (action.target_resource_id, slot)
        target_row = rows.get(target_key) or CapacitySlot(
            resource_id=action.target_resource_id,
            slot_index=slot,
            open_capacity=target.total_capacity,
            staffed_capacity=target.total_capacity,
        )
        if action.action_type == SiteManagerActionType.OPEN_FLEX_CAPACITY:
            new_open = min(
                target.total_capacity,
                target_row.open_capacity + action.quantity,
            )
            new_staffed = min(new_open, target_row.staffed_capacity + action.quantity)
            if (
                new_open == target_row.open_capacity
                and new_staffed == target_row.staffed_capacity
            ):
                return None
            rows[target_key] = target_row.model_copy(
                update={
                    "open_capacity": new_open,
                    "staffed_capacity": new_staffed,
                }
            )
        elif action.action_type == SiteManagerActionType.ACTIVATE_SURGE_ROSTER:
            new_staffed = min(
                target_row.open_capacity,
                target_row.staffed_capacity + action.quantity,
            )
            if new_staffed == target_row.staffed_capacity:
                return None
            rows[target_key] = target_row.model_copy(
                update={"staffed_capacity": new_staffed}
            )
        else:
            source = resources.get(action.source_resource_id or "")
            if source is None:
                return None
            source_key = (source.resource_id, slot)
            source_row = rows.get(source_key) or CapacitySlot(
                resource_id=source.resource_id,
                slot_index=slot,
                open_capacity=source.total_capacity,
                staffed_capacity=source.total_capacity,
            )
            minimum_source = source_row.occupied_capacity + source_row.reserved_capacity
            if source_row.staffed_capacity - action.quantity < minimum_source:
                return None
            if target_row.staffed_capacity + action.quantity > target_row.open_capacity:
                return None
            rows[source_key] = source_row.model_copy(
                update={
                    "staffed_capacity": (source_row.staffed_capacity - action.quantity)
                }
            )
            rows[target_key] = target_row.model_copy(
                update={
                    "staffed_capacity": (target_row.staffed_capacity + action.quantity)
                }
            )
    return _versioned_snapshot(
        snapshot,
        capacity_calendar=tuple(
            sorted(rows.values(), key=lambda row: (row.resource_id, row.slot_index))
        ),
    )


def _versioned_snapshot(
    snapshot: ResourceSnapshot,
    **updates: object,
) -> ResourceSnapshot:
    raw = snapshot.model_dump(mode="python")
    raw.update(updates)
    raw["snapshot_id"] = snapshot.snapshot_id + ":rebalance"
    raw["content_hash"] = "pending"
    candidate = ResourceSnapshot.model_validate(raw)
    digest = content_hash(
        candidate.model_dump(mode="json", exclude={"content_hash", "snapshot_id"})
    )
    return candidate.model_copy(
        update={
            "snapshot_id": snapshot.snapshot_id + ":" + digest[:12],
            "content_hash": digest,
        }
    )


def _staffed_sum(
    snapshot: ResourceSnapshot,
    resource_id: str | None,
    start_slot: int,
    end_slot: int,
) -> int:
    if resource_id is None:
        return 0
    explicit = {
        (row.resource_id, row.slot_index): row.staffed_capacity
        for row in snapshot.capacity_calendar
    }
    default = next(
        (
            resource.total_capacity
            for resource in snapshot.resources
            if resource.resource_id == resource_id
        ),
        0,
    )
    return sum(
        explicit.get((resource_id, slot), default)
        for slot in range(start_slot, end_slot)
    )


def _action_id(*parts: str) -> str:
    return "site-action:" + sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


def certificate_hint(resources: set[str]) -> str:
    return ",".join(sorted(resources)) or "without-resolved-resource-id"
