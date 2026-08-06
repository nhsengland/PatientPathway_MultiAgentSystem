"""Acquire one coherent run-bound resource snapshot through MCP."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Protocol

from pydantic import BaseModel

from pathway_agent.resource_management.domain.models import (
    RequirementTemplate,
    ResourceKind,
    ResourceMappingRule,
    ResourceSnapshot,
)
from pathway_agent.resource_management.infrastructure.adapters import (
    ResourceSnapshotAdapter,
)


class ReadOnlyResourceToolClient(Protocol):
    """Narrow client contract implemented by the local MCP dispatcher."""

    def invoke(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class ResourceMCPCallRecord:
    tool_name: str
    request_hash: str
    response_hash: str
    hospital_model_id: str
    site_id: str
    scenario_id: str
    snapshot_id: str
    resource_content_hash: str | None = None

    def to_dict(self) -> dict[str, str]:
        return {
            "tool_name": self.tool_name,
            "request_hash": self.request_hash,
            "response_hash": self.response_hash,
            "hospital_model_id": self.hospital_model_id,
            "site_id": self.site_id,
            "scenario_id": self.scenario_id,
            "snapshot_id": self.snapshot_id,
            "resource_content_hash": self.resource_content_hash or "",
        }


@dataclass(frozen=True, slots=True)
class ResourceSnapshotAcquisition:
    snapshot: ResourceSnapshot
    mapping_rules: tuple[ResourceMappingRule, ...]
    mcp_calls: tuple[ResourceMCPCallRecord, ...]


class MCPContextAcquirer:
    """Acquire snapshot and exact rules exclusively through read-only tools."""

    component_id = "mcp_context_acquirer"

    def __init__(self, tool_client: ReadOnlyResourceToolClient) -> None:
        self._tool_client = tool_client
        self._calls: list[ResourceMCPCallRecord] = []
        self._expected_identity: dict[str, str] | None = None

    def acquire(
        self,
        handoff: Any,
        *,
        scenario_id: str,
    ) -> ResourceSnapshotAcquisition:
        self._calls = []
        self._expected_identity = None
        snapshot_payload = self._invoke(
            "get_resource_snapshot",
            {"scenario_id": scenario_id},
        )
        self._expected_identity = {
            field_name: str(snapshot_payload.get(field_name) or "")
            for field_name in (
                "hospital_model_id",
                "site_id",
                "scenario_id",
                "snapshot_id",
                "content_hash",
            )
        }
        quality_payload = self._invoke(
            "get_resource_quality",
            {"scenario_id": scenario_id},
        )
        _require_same_snapshot(snapshot_payload, quality_payload)
        snapshot = ResourceSnapshotAdapter.adapt(snapshot_payload)
        if str(quality_payload.get("status") or "").lower() not in {
            "valid",
            "warning",
        }:
            raise ValueError(
                "resource MCP quality response is not usable: "
                f"{quality_payload.get('status')}"
            )
        rules = self._resolve_rules(handoff, scenario_id=scenario_id)
        return ResourceSnapshotAcquisition(
            snapshot=snapshot,
            mapping_rules=rules,
            mcp_calls=tuple(self._calls),
        )

    def _resolve_rules(
        self,
        handoff: Any,
        *,
        scenario_id: str,
    ) -> tuple[ResourceMappingRule, ...]:
        raw = _mapping(handoff)
        queries: set[tuple[str, str, str]] = set()
        bridge_provenance: dict[tuple[str, str, str], set[str]] = {}
        for activity_value in _items(raw.get("activities")):
            activity = _mapping(activity_value)
            activity_type = str(activity.get("activity_type") or "").strip().lower()
            if not activity_type:
                continue
            queries.add(("ACTIVITY_TYPE", activity_type, activity_type))
            codes = {
                code
                for field in (
                    "responsible_service_codes",
                    "operational_service_codes",
                    "procedure_codes",
                    "operational_codes",
                )
                for code in _qualified_codes(activity.get(field))
            }
            for code_system, code in sorted(codes):
                queries.add((code_system, code, activity_type))
                resolution = self._invoke(
                    "resolve_operational_codes",
                    {
                        "source_code_system": code_system,
                        "source_code": code,
                        "activity_type": activity_type,
                        "scenario_id": scenario_id,
                    },
                )
                for match in resolution.get("matches") or ():
                    operational_system = (
                        str(match.get("operational_code_system") or "").strip().upper()
                    )
                    operational_code = str(match.get("operational_code") or "").strip()
                    if operational_system and operational_code:
                        query = (
                            operational_system,
                            operational_code,
                            activity_type,
                        )
                        queries.add(query)
                        bridge_provenance.setdefault(query, set()).add(
                            str(match.get("mapping_id") or "unknown")
                        )

        rows_by_query: dict[tuple[str, str, str], dict[str, Mapping[str, Any]]] = {}
        for code_system, code, activity_type in sorted(queries):
            response = self._invoke(
                "lookup_requirement_rules",
                {
                    "code_system": code_system,
                    "code": code,
                    "activity_type": activity_type,
                    "scenario_id": scenario_id,
                },
            )
            rows = {str(row["rule_id"]): row for row in response.get("rules") or ()}
            if rows:
                rows_by_query[(code_system, code, activity_type)] = rows

        result: list[ResourceMappingRule] = []
        seen_rule_ids: set[str] = set()
        for query, indexed_rows in sorted(rows_by_query.items()):
            code_system, code, activity_type = query
            rows = [
                row
                for rule_id, row in sorted(indexed_rows.items())
                if rule_id not in seen_rule_ids
            ]
            if not rows:
                continue
            seen_rule_ids.update(str(row["rule_id"]) for row in rows)
            is_service = code_system in {"MSC", "TFC", "SERVICE_ID"}
            is_procedure = code_system in {"OPCS4", "NICIP", "LAB_GROUP"}
            qualified_code = f"{code_system}:{code}"
            provenance_parts = {
                str(row.get("provenance") or "resource MCP rule") for row in rows
            }
            provenance_parts.update(
                f"exact_bridge:{mapping_id}"
                for mapping_id in bridge_provenance.get(query, set())
            )
            provenance_parts.add(
                f"mcp:lookup_requirement_rules:{qualified_code}:{activity_type}"
            )
            result.append(
                ResourceMappingRule(
                    mapping_id=(f"mcp:{code_system}:{code}:{activity_type}"),
                    activity_types=frozenset({activity_type}),
                    service_codes=(
                        frozenset({qualified_code}) if is_service else frozenset()
                    ),
                    procedure_codes=(
                        frozenset({qualified_code}) if is_procedure else frozenset()
                    ),
                    requirements=tuple(
                        _template(row, snapshot_slot_minutes=15) for row in rows
                    ),
                    provenance="; ".join(sorted(provenance_parts)),
                    version="2.0.0",
                )
            )
        return tuple(sorted(result, key=lambda item: item.mapping_id))

    def _invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        response = self._tool_client.invoke(tool_name, arguments)
        metadata = response.get("metadata") or response
        if self._expected_identity is not None:
            for field_name in (
                "hospital_model_id",
                "site_id",
                "scenario_id",
                "snapshot_id",
            ):
                if (
                    str(metadata.get(field_name) or "")
                    != self._expected_identity[field_name]
                ):
                    raise ValueError(
                        f"resource MCP response crossed {field_name} identity"
                    )
            response_content_hash = metadata.get("content_hash")
            if (
                response_content_hash is not None
                and str(response_content_hash)
                != self._expected_identity["content_hash"]
            ):
                raise ValueError("resource MCP response crossed content_hash identity")
        self._calls.append(
            ResourceMCPCallRecord(
                tool_name=tool_name,
                request_hash=_hash(arguments),
                response_hash=_hash(response),
                hospital_model_id=str(metadata.get("hospital_model_id") or "unknown"),
                site_id=str(metadata.get("site_id") or "unknown"),
                scenario_id=str(
                    metadata.get("scenario_id")
                    or arguments.get("scenario_id")
                    or "unknown"
                ),
                snapshot_id=str(metadata.get("snapshot_id") or "unknown"),
                resource_content_hash=(
                    str(
                        metadata.get("content_hash")
                        or (
                            self._expected_identity["content_hash"]
                            if self._expected_identity
                            else ""
                        )
                    )
                    or None
                ),
            )
        )
        return response


_DOMAIN_KIND = {
    "bed": ResourceKind.WARD_BED,
    "critical_care": ResourceKind.CRITICAL_CARE_BED,
    "procedure": ResourceKind.THEATRE,
    "recovery": ResourceKind.PACU_BAY,
    "imaging": ResourceKind.IMAGING,
    "laboratory": ResourceKind.LABORATORY,
    "workforce": ResourceKind.WORKFORCE,
    "monitoring": ResourceKind.MONITORING,
    "pharmacy": ResourceKind.PHARMACY,
    "transport": ResourceKind.TRANSPORT,
    "care_location": ResourceKind.OTHER,
}


def _template(
    raw: Mapping[str, Any],
    *,
    snapshot_slot_minutes: int,
) -> RequirementTemplate:
    domain = str(raw.get("resource_domain") or "").strip().lower()
    if domain not in _DOMAIN_KIND:
        raise ValueError(f"unsupported MCP resource domain {domain}")
    return RequirementTemplate(
        resource_kind=_DOMAIN_KIND[domain],
        quantity=int(raw.get("quantity") or 1),
        duration_minutes=int(raw["duration_slots"]) * snapshot_slot_minutes,
        start_offset_minutes=(
            int(raw.get("start_offset_slots") or 0) * snapshot_slot_minutes
        ),
        hard=bool(raw.get("hard_after_activation", True)),
        required_capabilities=frozenset(
            str(value) for value in raw.get("required_capabilities") or ()
        ),
        alternative_group=(
            str(raw["alternative_group"]) if raw.get("alternative_group") else None
        ),
        placement_phase=(
            str(raw["placement_phase"]) if raw.get("placement_phase") else None
        ),
    )


def _require_same_snapshot(
    snapshot: Mapping[str, Any],
    quality: Mapping[str, Any],
) -> None:
    metadata = quality.get("metadata") or quality
    for field in (
        "hospital_model_id",
        "site_id",
        "scenario_id",
        "snapshot_id",
    ):
        if str(snapshot.get(field)) != str(metadata.get(field)):
            raise ValueError(f"resource MCP responses disagree on {field}")


def _qualified_codes(value: Any) -> tuple[tuple[str, str], ...]:
    supported = {
        "MSC",
        "TFC",
        "OPCS4",
        "NICIP",
        "LAB_GROUP",
        "SERVICE_ID",
    }
    result: set[tuple[str, str]] = set()
    for item in _items(value):
        text = str(item).strip()
        if ":" not in text:
            continue
        code_system, code = text.split(":", 1)
        code_system = code_system.strip().upper()
        code = code.strip()
        if code_system in supported and code:
            result.add((code_system, code))
    return tuple(sorted(result))


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, Mapping):
            return result
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(value)
    raise TypeError(f"unsupported handoff value {type(value).__name__}")


def _items(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, Mapping):
        return tuple(value.values())
    if isinstance(value, (str, bytes)):
        return (value,)
    return tuple(value)


def _hash(value: Any) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()
