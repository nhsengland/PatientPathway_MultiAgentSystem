"""Validate and deterministically order a simple route activity graph."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import combinations

from pathway_agent.clinical_plan.domain.mdt_integration.schemas import (
    RouteActivityFlow,
)
from pathway_agent.clinical_plan.domain.treatment.schemas import ClinicalActivity
from pathway_agent.shared.validation import SchemaValidationError


def order_route_activities(
    *,
    route_id: str,
    activities: Sequence[ClinicalActivity],
    activity_flow: RouteActivityFlow,
    activity_order: Mapping[str, int] | None = None,
    route_activation_condition: str = "",
) -> tuple[RouteActivityFlow, tuple[str, ...]]:
    """Validate a typed-edge DAG and derive its stable ordering metadata.

    All final activities are graph nodes even when no edge mentions them. Both
    required and conditional edges express possible ordering paths for graph and
    display purposes. Only ``required_before`` edges are projected as hard
    downstream temporal dependencies.
    """

    del route_activation_condition  # Activation remains activity-owned metadata.
    if not route_id or not activities:
        raise SchemaValidationError("Activity ordering requires a route and activities")
    activity_by_id = {item.activity_id: item for item in activities}
    if len(activity_by_id) != len(activities):
        raise SchemaValidationError("Activity ordering requires unique activity IDs")
    known_ids = set(activity_by_id)

    preferred = dict(activity_order or {})
    fallback = {
        item.activity_id: (item.sequence, position, item.activity_id)
        for position, item in enumerate(activities)
    }

    def sort_key(activity_id: str) -> tuple[int, int, int, str]:
        sequence, position, stable_id = fallback[activity_id]
        return (
            preferred.get(activity_id, len(preferred)),
            sequence,
            position,
            stable_id,
        )

    successors = {activity_id: set() for activity_id in known_ids}
    predecessors = {activity_id: set() for activity_id in known_ids}
    edge_pairs: set[tuple[str, str]] = set()
    for edge in activity_flow.edges:
        edge.validate()
        if {edge.from_activity_id, edge.to_activity_id} - known_ids:
            raise SchemaValidationError(
                "Activity flow edge references unknown activities"
            )
        pair = (edge.from_activity_id, edge.to_activity_id)
        if pair in edge_pairs:
            raise SchemaValidationError(
                f"Activity flow repeats directed edge {pair[0]}->{pair[1]}"
            )
        edge_pairs.add(pair)
        successors[pair[0]].add(pair[1])
        predecessors[pair[1]].add(pair[0])

    ordered_ids, layers = _topological_layers(
        successors,
        predecessors,
        sort_key=sort_key,
    )
    entries = tuple(
        sorted(
            (
                activity_id
                for activity_id, incoming in predecessors.items()
                if not incoming
            ),
            key=sort_key,
        )
    )
    terminals = tuple(
        sorted(
            (
                activity_id
                for activity_id, outgoing in successors.items()
                if not outgoing
            ),
            key=sort_key,
        )
    )

    reachability = {
        activity_id: _reachable_from(activity_id, successors)
        for activity_id in known_ids
    }
    for group in activity_flow.parallel_groups:
        group.validate()
        if set(group.activity_ids) - known_ids:
            raise SchemaValidationError(
                f"Parallel group {group.group_id} references unknown activities"
            )
        for first, second in combinations(group.activity_ids, 2):
            if second in reachability[first] or first in reachability[second]:
                raise SchemaValidationError(
                    f"Parallel group {group.group_id} conflicts with an activity-flow "
                    f"path between {first} and {second}"
                )

    normalized = replace(
        activity_flow,
        activity_ids=ordered_ids,
        entry_activity_ids=entries,
        terminal_activity_ids=terminals,
        ordering_layers=layers,
    )
    normalized.validate(expected_activity_ids=known_ids)
    return normalized, ordered_ids


def _topological_layers(
    successors: Mapping[str, set[str]],
    predecessors: Mapping[str, set[str]],
    *,
    sort_key,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    remaining_predecessors = {
        activity_id: set(incoming) for activity_id, incoming in predecessors.items()
    }
    ready = sorted(
        (
            activity_id
            for activity_id, incoming in remaining_predecessors.items()
            if not incoming
        ),
        key=sort_key,
    )
    layers: list[tuple[str, ...]] = []
    ordered: list[str] = []
    while ready:
        layer = tuple(ready)
        layers.append(layer)
        ordered.extend(layer)
        next_ready: set[str] = set()
        for activity_id in layer:
            for successor in successors[activity_id]:
                incoming = remaining_predecessors[successor]
                incoming.discard(activity_id)
                if not incoming:
                    next_ready.add(successor)
        ready = sorted(
            (activity_id for activity_id in next_ready if activity_id not in ordered),
            key=sort_key,
        )
    if len(ordered) != len(successors):
        cyclic_ids = sorted(set(successors) - set(ordered), key=sort_key)
        raise SchemaValidationError(
            f"Activity flow contains a cycle involving {cyclic_ids}"
        )
    return tuple(ordered), tuple(layers)


def _reachable_from(
    start: str,
    successors: Mapping[str, set[str]],
) -> set[str]:
    reached: set[str] = set()
    pending = list(successors[start])
    while pending:
        activity_id = pending.pop()
        if activity_id in reached:
            continue
        reached.add(activity_id)
        pending.extend(successors[activity_id] - reached)
    return reached


__all__ = ["order_route_activities"]
