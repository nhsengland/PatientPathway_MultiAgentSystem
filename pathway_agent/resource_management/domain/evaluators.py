"""Deterministic evaluators used by resource baselines and solvers.

Evaluators emit typed, snapshot-bound proposals. They do not reserve capacity;
only the global scheduler may compose proposals into a schedule.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256

from pathway_agent.resource_management.domain.models import (
    ClinicalPlacementEnvelope,
    CompiledPathway,
    ConditionState,
    OperationalActivity,
    ProposalOption,
    ResourceDefinition,
    ResourceKind,
    ResourceProposal,
    ResourceRequirement,
    ResourceSnapshot,
    WardBid,
)


def _slots_for(minutes: int, slot_minutes: int) -> int:
    return max(1, (minutes + slot_minutes - 1) // slot_minutes)


def _earliest_contiguous_slot(
    *,
    resource_id: str,
    quantity: int,
    duration_slots: int,
    capacity: Mapping[tuple[str, int], int],
    horizon_slots: int,
    not_before: int = 0,
) -> int | None:
    latest_start = horizon_slots - duration_slots
    for start in range(max(0, not_before), latest_start + 1):
        if all(
            capacity.get((resource_id, slot), 0) >= quantity
            for slot in range(start, start + duration_slots)
        ):
            return start
    return None


class BaseResourceEvaluator:
    """Common deterministic implementation for resource-domain evaluation."""

    component_id = "resource_evaluator"
    supported_kinds: frozenset[ResourceKind] = frozenset()

    def propose(
        self,
        activity: OperationalActivity,
        requirement: ResourceRequirement,
        snapshot: ResourceSnapshot,
        *,
        required_capabilities: frozenset[str] | None = None,
    ) -> ResourceProposal:
        if requirement.resource_kind not in self.supported_kinds:
            return self._failed(
                activity,
                f"{self.component_id} does not manage {requirement.resource_kind.value}",
            )
        required = required_capabilities or requirement.required_capabilities
        capacity = snapshot.capacity_index()
        duration_slots = _slots_for(requirement.duration_minutes, snapshot.slot_minutes)
        anchor_slot = max(
            0,
            int(
                (activity.earliest_start - snapshot.horizon_start_utc).total_seconds()
                // (snapshot.slot_minutes * 60)
            ),
        )
        options: list[ProposalOption] = []
        rejected: list[str] = []
        explicit_candidates = set(requirement.candidate_resource_ids)
        for resource in sorted(snapshot.resources, key=lambda item: item.resource_id):
            if resource.resource_kind != requirement.resource_kind:
                continue
            if explicit_candidates and resource.resource_id not in explicit_candidates:
                continue
            reason = self._eligibility_failure(resource, requirement, required)
            if reason:
                rejected.append(f"{resource.resource_id}: {reason}")
                continue
            earliest = _earliest_contiguous_slot(
                resource_id=resource.resource_id,
                quantity=requirement.quantity,
                duration_slots=duration_slots,
                capacity=capacity,
                horizon_slots=snapshot.horizon_slots,
                not_before=anchor_slot,
            )
            if earliest is None:
                wait = snapshot.horizon_slots * snapshot.slot_minutes
                options.append(
                    ProposalOption(
                        requirement_id=requirement.requirement_id,
                        resource_id=resource.resource_id,
                        earliest_available_slot=snapshot.horizon_slots,
                        wait_p50_minutes=wait,
                        wait_p90_minutes=wait,
                        capacity_proof=(
                            "resource is capability-eligible but has no "
                            "continuous capacity in this snapshot"
                        ),
                        valid_until_snapshot_id=snapshot.snapshot_id,
                    )
                )
                continue
            wait = max(0, earliest - anchor_slot) * snapshot.slot_minutes
            options.append(
                ProposalOption(
                    requirement_id=requirement.requirement_id,
                    resource_id=resource.resource_id,
                    earliest_available_slot=earliest,
                    wait_p50_minutes=wait,
                    wait_p90_minutes=wait + snapshot.slot_minutes * 2,
                    capacity_proof=(
                        f"capacity>={requirement.quantity} for "
                        f"slots[{earliest},{earliest + duration_slots})"
                    ),
                    valid_until_snapshot_id=snapshot.snapshot_id,
                )
            )
        return ResourceProposal(
            proposal_id=_proposal_id(
                self.component_id, activity.activity_id, requirement.requirement_id
            ),
            activity_id=activity.activity_id,
            agent_id=self.component_id,
            options=tuple(
                sorted(
                    options,
                    key=lambda option: (
                        option.earliest_available_slot,
                        option.resource_id,
                    ),
                )
            ),
            hard_failures=(
                ()
                if options
                else tuple(rejected)
                or (f"no configured {requirement.resource_kind.value} resource",)
            ),
        )

    def _eligibility_failure(
        self,
        resource: ResourceDefinition,
        requirement: ResourceRequirement,
        required_capabilities: frozenset[str],
    ) -> str | None:
        if not resource.active:
            return "resource is inactive"
        missing = required_capabilities - resource.capabilities
        if missing:
            return "missing capabilities " + ", ".join(sorted(missing))
        forbidden = requirement.forbidden_capabilities & resource.capabilities
        if forbidden:
            return "forbidden capabilities " + ", ".join(sorted(forbidden))
        if resource.total_capacity < requirement.quantity:
            return "nominal capacity is below requested quantity"
        return None

    def _failed(self, activity: OperationalActivity, reason: str) -> ResourceProposal:
        return ResourceProposal(
            proposal_id=_proposal_id(self.component_id, activity.activity_id, reason),
            activity_id=activity.activity_id,
            agent_id=self.component_id,
            options=(),
            hard_failures=(reason,),
        )


class WardPoolEvaluator(BaseResourceEvaluator):
    """One parameterised evaluator instance per physical ward pool."""

    supported_kinds = frozenset({ResourceKind.WARD_BED})

    def __init__(self, ward_id: str) -> None:
        self.ward_id = ward_id
        self.component_id = f"ward_pool_evaluator:{ward_id}"

    def bid(
        self,
        activity: OperationalActivity,
        requirement: ResourceRequirement,
        snapshot: ResourceSnapshot,
        envelope: ClinicalPlacementEnvelope | None = None,
    ) -> WardBid:
        resource = next(
            (item for item in snapshot.resources if item.resource_id == self.ward_id),
            None,
        )
        if resource is None:
            return WardBid(
                ward_id=self.ward_id,
                snapshot_id=snapshot.snapshot_id,
                eligible=False,
                hard_failures=("ward is absent from snapshot",),
                capacity_proof="no resource definition",
                valid_until_snapshot_id=snapshot.snapshot_id,
            )
        required = frozenset(requirement.required_capabilities)
        if envelope:
            required |= envelope.hard_capabilities
            if envelope.isolation_required:
                required |= {"isolation"}
            required |= envelope.monitoring_requirements
        eligibility_failure = self._eligibility_failure(resource, requirement, required)
        if (
            not eligibility_failure
            and envelope
            and not _care_level_satisfies(
                resource.care_level, envelope.minimum_care_level
            )
        ):
            eligibility_failure = (
                f"care level {resource.care_level or 'unknown'} is below "
                f"{envelope.minimum_care_level}"
            )
        capacity = snapshot.capacity_index()
        duration_slots = _slots_for(requirement.duration_minutes, snapshot.slot_minutes)
        anchor_slot = max(
            0,
            int(
                (activity.earliest_start - snapshot.horizon_start_utc).total_seconds()
                // (snapshot.slot_minutes * 60)
            ),
        )
        earliest = (
            None
            if eligibility_failure
            else _earliest_contiguous_slot(
                resource_id=self.ward_id,
                quantity=requirement.quantity,
                duration_slots=duration_slots,
                capacity=capacity,
                horizon_slots=snapshot.horizon_slots,
                not_before=anchor_slot,
            )
        )
        wait = (
            0
            if earliest is None
            else max(0, earliest - anchor_slot) * snapshot.slot_minutes
        )
        return WardBid(
            ward_id=self.ward_id,
            snapshot_id=snapshot.snapshot_id,
            eligible=eligibility_failure is None,
            hard_failures=((eligibility_failure,) if eligibility_failure else ()),
            interval_options=(
                ((earliest, earliest + duration_slots),) if earliest is not None else ()
            ),
            capacity_proof=(
                "hard capabilities satisfied; continuous capacity available"
                if earliest is not None
                else "hard capabilities satisfied; no continuous capacity"
                if eligibility_failure is None
                else eligibility_failure
            ),
            wait_p50_minutes=wait,
            wait_p90_minutes=wait + snapshot.slot_minutes * 2,
            valid_until_snapshot_id=snapshot.snapshot_id,
        )

    def propose(
        self,
        activity: OperationalActivity,
        requirement: ResourceRequirement,
        snapshot: ResourceSnapshot,
        *,
        required_capabilities: frozenset[str] | None = None,
    ) -> ResourceProposal:
        requirement = requirement.model_copy(
            update={"candidate_resource_ids": (self.ward_id,)}
        )
        return super().propose(
            activity,
            requirement,
            snapshot,
            required_capabilities=required_capabilities,
        )


class CriticalCareEvaluator(BaseResourceEvaluator):
    component_id = "critical_care_evaluator"
    supported_kinds = frozenset({ResourceKind.CRITICAL_CARE_BED})


class ProcedureRecoveryEvaluator(BaseResourceEvaluator):
    component_id = "procedure_recovery_evaluator"
    supported_kinds = frozenset(
        {
            ResourceKind.THEATRE,
            ResourceKind.PACU_BAY,
            ResourceKind.WORKFORCE,
        }
    )


class ImagingEvaluator(BaseResourceEvaluator):
    component_id = "imaging_evaluator"
    supported_kinds = frozenset({ResourceKind.IMAGING})


class LaboratoryEvaluator(BaseResourceEvaluator):
    component_id = "laboratory_evaluator"
    supported_kinds = frozenset({ResourceKind.LABORATORY})


class WorkforceMonitoringEvaluator(BaseResourceEvaluator):
    component_id = "workforce_monitoring_evaluator"
    supported_kinds = frozenset({ResourceKind.WORKFORCE, ResourceKind.MONITORING})


class PharmacyEvaluator(BaseResourceEvaluator):
    component_id = "pharmacy_evaluator"
    supported_kinds = frozenset({ResourceKind.PHARMACY})


class TransportEvaluator(BaseResourceEvaluator):
    component_id = "transport_evaluator"
    supported_kinds = frozenset({ResourceKind.TRANSPORT})


class OutpatientEvaluator(BaseResourceEvaluator):
    component_id = "outpatient_evaluator"
    supported_kinds = frozenset({ResourceKind.OUTPATIENT})


class OtherResourceEvaluator(BaseResourceEvaluator):
    component_id = "other_resource_evaluator"
    supported_kinds = frozenset({ResourceKind.OTHER})


@dataclass(frozen=True, slots=True)
class BedFlowCoordination:
    proposals: tuple[ResourceProposal, ...]
    ward_bids: tuple[WardBid, ...]


class HospitalBedFlowCoordinator:
    """Compose domain bids while preserving separate physical ward pools."""

    component_id = "hospital_bed_flow_coordinator"

    def __init__(
        self,
        additional_evaluators: Sequence[BaseResourceEvaluator] = (),
    ) -> None:
        self._domain_evaluators: tuple[BaseResourceEvaluator, ...] = (
            CriticalCareEvaluator(),
            ProcedureRecoveryEvaluator(),
            ImagingEvaluator(),
            LaboratoryEvaluator(),
            WorkforceMonitoringEvaluator(),
            PharmacyEvaluator(),
            TransportEvaluator(),
            OutpatientEvaluator(),
            OtherResourceEvaluator(),
            *additional_evaluators,
        )

    def coordinate(
        self,
        pathway: CompiledPathway,
        snapshot: ResourceSnapshot,
    ) -> BedFlowCoordination:
        ward_resources = tuple(
            resource
            for resource in snapshot.resources
            if resource.resource_kind == ResourceKind.WARD_BED
        )
        ward_evaluators = tuple(
            WardPoolEvaluator(resource.resource_id) for resource in ward_resources
        )
        # For a single target patient the safe placement contract is the union
        # of hard requirements across coexisting diagnoses.
        envelope = _combined_envelope(executable_placement_envelopes(pathway))
        proposals: list[ResourceProposal] = []
        bids: list[WardBid] = []
        for activity in pathway.activities:
            if activity.mapping_status != "mapped":
                continue
            for requirement in activity.requirements:
                if requirement.resource_kind == ResourceKind.WARD_BED:
                    per_ward: list[ResourceProposal] = []
                    for ward_evaluator in ward_evaluators:
                        bid = ward_evaluator.bid(
                            activity, requirement, snapshot, envelope
                        )
                        bids.append(bid)
                        if bid.eligible:
                            per_ward.append(
                                ward_evaluator.propose(
                                    activity,
                                    requirement,
                                    snapshot,
                                    required_capabilities=(
                                        requirement.required_capabilities
                                        | (
                                            envelope.hard_capabilities
                                            if envelope
                                            else frozenset()
                                        )
                                    ),
                                )
                            )
                    proposals.append(
                        _merge_proposals(
                            activity.activity_id,
                            "ward_pool_collective",
                            per_ward,
                            failure=(
                                "no physical ward satisfies the frozen "
                                "placement envelope"
                            ),
                        )
                    )
                    continue
                evaluator = self._evaluator_for(requirement.resource_kind)
                proposals.append(evaluator.propose(activity, requirement, snapshot))
        return BedFlowCoordination(
            proposals=tuple(proposals),
            ward_bids=tuple(
                sorted(bids, key=lambda bid: (bid.ward_id, not bid.eligible))
            ),
        )

    def _evaluator_for(self, kind: ResourceKind) -> BaseResourceEvaluator:
        for evaluator in self._domain_evaluators:
            if kind in evaluator.supported_kinds:
                return evaluator
        return OtherResourceEvaluator()


def _combined_envelope(
    envelopes: Sequence[ClinicalPlacementEnvelope],
) -> ClinicalPlacementEnvelope | None:
    if not envelopes:
        return None
    ordered = sorted(envelopes, key=lambda item: item.placement_episode_id)
    first = ordered[0]
    hard = frozenset().union(*(item.hard_capabilities for item in ordered))
    preferred = frozenset().union(*(item.preferred_capabilities for item in ordered))
    forbidden = frozenset().union(*(item.forbidden_capabilities for item in ordered))
    monitoring = frozenset().union(*(item.monitoring_requirements for item in ordered))
    specialist = frozenset().union(
        *(item.specialist_response_requirements for item in ordered)
    )
    return first.model_copy(
        update={
            "placement_episode_id": "combined:" + first.placement_episode_id,
            "source_route_ids": tuple(
                sorted(
                    {route_id for item in ordered for route_id in item.source_route_ids}
                )
            ),
            "secondary_service_ids": tuple(
                sorted(
                    {
                        service
                        for item in ordered
                        for service in (
                            item.lead_service_id,
                            *item.secondary_service_ids,
                        )
                        if service != first.lead_service_id
                    }
                )
            ),
            "episode_priority": min(item.episode_priority for item in ordered),
            "minimum_care_level": max(
                (item.minimum_care_level for item in ordered),
                key=_care_level_rank,
            ),
            "hard_capabilities": hard,
            "preferred_capabilities": preferred,
            "forbidden_capabilities": forbidden,
            "isolation_required": any(item.isolation_required for item in ordered),
            "monitoring_requirements": monitoring,
            "specialist_response_requirements": specialist,
            "move_allowed": all(item.move_allowed for item in ordered),
            "minimum_dwell_minutes": max(
                item.minimum_dwell_minutes for item in ordered
            ),
            "maximum_transfers": min(item.maximum_transfers for item in ordered),
        }
    )


def executable_placement_envelopes(
    pathway: CompiledPathway,
) -> tuple[ClinicalPlacementEnvelope, ...]:
    conditional_route_state = {
        route_id: condition.state
        for condition in pathway.conditions
        for route_id in (
            condition.source_route_ids
            or ((condition.source_route_id,) if condition.source_route_id else ())
        )
    }
    result: list[ClinicalPlacementEnvelope] = []
    for envelope in pathway.placement_envelopes:
        if any(
            route_id not in conditional_route_state
            or conditional_route_state[route_id] == ConditionState.ACTIVATED
            for route_id in envelope.source_route_ids
        ):
            result.append(envelope)
    return tuple(result)


def _merge_proposals(
    activity_id: str,
    agent_id: str,
    proposals: Iterable[ResourceProposal],
    *,
    failure: str,
) -> ResourceProposal:
    materialised = tuple(proposals)
    options = tuple(
        sorted(
            (option for proposal in materialised for option in proposal.options),
            key=lambda option: (
                option.requirement_id,
                option.earliest_available_slot,
                option.resource_id,
            ),
        )
    )
    failures = tuple(
        failure_item
        for proposal in materialised
        for failure_item in proposal.hard_failures
    )
    return ResourceProposal(
        proposal_id=_proposal_id(agent_id, activity_id, "collective"),
        activity_id=activity_id,
        agent_id=agent_id,
        options=options,
        hard_failures=() if options else failures or (failure,),
    )


def _proposal_id(*parts: str) -> str:
    return "proposal:" + sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


def _care_level_rank(value: str | None) -> int:
    normalised = value.lower() if isinstance(value, str) else value
    return {
        None: 0,
        "ambulatory": 0,
        "observation": 1,
        "ward": 1,
        "inpatient_ward": 1,
        "enhanced": 2,
        "enhanced_care": 2,
        "level_2": 3,
        "hdu": 3,
        "level_3": 4,
        "icu": 4,
        "critical_care": 4,
    }.get(normalised, 1)


def _care_level_satisfies(actual: str | None, required: str) -> bool:
    return _care_level_rank(actual) >= _care_level_rank(required)
