"""Optional MCP stdio binding around the resource-data facade.

The dispatcher is dependency-free and is the contract tested in CI.  When the
`mcp` SDK is installed, :func:`create_mcp_server` exposes the same eight
methods over stdio.  No mutating tool is registered.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pathway_agent.resource_management.infrastructure.data.loader import (
    DEFAULT_PACKAGE_ROOT,
)

from .facade import ReadOnlyResourceFacade

ALLOWED_RESOURCE_TOOLS = frozenset(
    {
        "get_resource_snapshot",
        "resolve_operational_codes",
        "lookup_requirement_rules",
        "list_candidate_resources",
        "get_capacity_calendar",
        "get_existing_allocations",
        "get_wait_distribution",
        "get_resource_quality",
    }
)


class MCPDependencyUnavailable(RuntimeError):
    """Raised only when starting the optional network/stdio MCP adapter."""


class _StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _SnapshotRequest(_StrictRequest):
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1"
    expected_hospital_model_id: str | None = None
    expected_snapshot_id: str | None = None


class _MappingRequest(_StrictRequest):
    source_code_system: str
    source_code: str
    activity_type: str | None = None
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1"


class _RuleRequest(_StrictRequest):
    code_system: str
    code: str
    activity_type: str | None = None
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1"


class _CandidateRequest(_StrictRequest):
    required_capabilities: tuple[str, ...] = ()
    resource_domain: str | None = None
    resource_type: str | None = None
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1"


class _IntervalRequest(_StrictRequest):
    resource_ids: tuple[str, ...]
    start_slot: int = Field(default=0, ge=0, le=671)
    end_slot: int = Field(default=672, ge=1, le=672)
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1"


class _WaitRequest(_StrictRequest):
    resource_domain: str | None = None
    resource_type: str | None = None
    priority_class: Literal["critical", "urgent", "routine"] | None = None
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1"


class _QualityRequest(_StrictRequest):
    scenario_id: str = "DGH_AUTONOMOUS_SIM_V1"
    allow_invalid_fixture: bool = False


_REQUEST_MODELS: dict[str, type[_StrictRequest]] = {
    "get_resource_snapshot": _SnapshotRequest,
    "resolve_operational_codes": _MappingRequest,
    "lookup_requirement_rules": _RuleRequest,
    "list_candidate_resources": _CandidateRequest,
    "get_capacity_calendar": _IntervalRequest,
    "get_existing_allocations": _IntervalRequest,
    "get_wait_distribution": _WaitRequest,
    "get_resource_quality": _QualityRequest,
}


class ReadOnlyResourceMCPService:
    """Dependency-free typed dispatcher used by MCP and local callers."""

    def __init__(self, facade: ReadOnlyResourceFacade | None = None) -> None:
        self.facade = facade or ReadOnlyResourceFacade()

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(ALLOWED_RESOURCE_TOOLS))

    def tool_definitions(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "name": name,
                "description": _TOOL_DESCRIPTIONS[name],
                "inputSchema": _REQUEST_MODELS[name].model_json_schema(),
                "readOnlyHint": True,
            }
            for name in self.tool_names
        )

    def invoke(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict:
        request = validate_resource_tool_arguments(tool_name, arguments)
        method: Callable[..., Any] = getattr(self.facade, tool_name)
        result = method(**request)
        return result.model_dump(mode="json")


def validate_resource_tool_arguments(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate one base-tool call without executing a resource read."""

    if tool_name not in ALLOWED_RESOURCE_TOOLS:
        raise ValueError(f"resource MCP tool is not allowed: {tool_name}")
    request_model = _REQUEST_MODELS[tool_name]
    try:
        request = request_model.model_validate(arguments or {})
    except ValidationError as exc:
        raise ValueError(f"invalid arguments for {tool_name}: {exc}") from exc
    return request.model_dump()


_TOOL_DESCRIPTIONS = {
    "get_resource_snapshot": (
        "Read one immutable hospital/scenario/snapshot resource view."
    ),
    "resolve_operational_codes": (
        "Resolve exact curated clinical-to-operational codes; never fuzzy match."
    ),
    "lookup_requirement_rules": (
        "Read typed resource requirement candidates for one exact code."
    ),
    "list_candidate_resources": (
        "List resources whose explicit capabilities satisfy all requirements."
    ),
    "get_capacity_calendar": (
        "Read capacity spans for whitelisted resource IDs and slots."
    ),
    "get_existing_allocations": (
        "Read PHI-free commitments and anonymous background demand blocks."
    ),
    "get_wait_distribution": (
        "Read quarantined, synthetic wait and turnaround distributions."
    ),
    "get_resource_quality": (
        "Read cross-table quality, compatibility, and quarantine results."
    ),
}


def create_mcp_server(
    facade: ReadOnlyResourceFacade | None = None,
    *,
    service: Any | None = None,
) -> Any:
    """Create a FastMCP server when the optional SDK is installed."""

    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - SDK intentionally optional
        raise MCPDependencyUnavailable(
            "Install the optional `mcp` package to run the stdio server; "
            "the typed local facade remains fully available."
        ) from exc

    if facade is not None and service is not None:
        raise ValueError("supply either facade or service, not both")
    service = service or ReadOnlyResourceMCPService(facade)
    server = FastMCP(
        "pathway-agent-resource-data",
        instructions=(
            "Read-only access to immutable, synthetic hospital resource "
            "snapshots. No mutation, arbitrary path, or SQL tools exist."
        ),
    )

    @server.tool(description=_TOOL_DESCRIPTIONS["get_resource_snapshot"])
    def get_resource_snapshot(
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
        expected_hospital_model_id: str | None = None,
        expected_snapshot_id: str | None = None,
    ) -> dict:
        return service.invoke(
            "get_resource_snapshot",
            {
                "scenario_id": scenario_id,
                "expected_hospital_model_id": expected_hospital_model_id,
                "expected_snapshot_id": expected_snapshot_id,
            },
        )

    @server.tool(description=_TOOL_DESCRIPTIONS["resolve_operational_codes"])
    def resolve_operational_codes(
        source_code_system: str,
        source_code: str,
        activity_type: str | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> dict:
        return service.invoke(
            "resolve_operational_codes",
            {
                "source_code_system": source_code_system,
                "source_code": source_code,
                "activity_type": activity_type,
                "scenario_id": scenario_id,
            },
        )

    @server.tool(description=_TOOL_DESCRIPTIONS["lookup_requirement_rules"])
    def lookup_requirement_rules(
        code_system: str,
        code: str,
        activity_type: str | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> dict:
        return service.invoke(
            "lookup_requirement_rules",
            {
                "code_system": code_system,
                "code": code,
                "activity_type": activity_type,
                "scenario_id": scenario_id,
            },
        )

    @server.tool(description=_TOOL_DESCRIPTIONS["list_candidate_resources"])
    def list_candidate_resources(
        required_capabilities: list[str],
        resource_domain: str | None = None,
        resource_type: str | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> dict:
        return service.invoke(
            "list_candidate_resources",
            {
                "required_capabilities": required_capabilities,
                "resource_domain": resource_domain,
                "resource_type": resource_type,
                "scenario_id": scenario_id,
            },
        )

    @server.tool(description=_TOOL_DESCRIPTIONS["get_capacity_calendar"])
    def get_capacity_calendar(
        resource_ids: list[str],
        start_slot: int = 0,
        end_slot: int = 672,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> dict:
        return service.invoke(
            "get_capacity_calendar",
            {
                "resource_ids": resource_ids,
                "start_slot": start_slot,
                "end_slot": end_slot,
                "scenario_id": scenario_id,
            },
        )

    @server.tool(description=_TOOL_DESCRIPTIONS["get_existing_allocations"])
    def get_existing_allocations(
        resource_ids: list[str],
        start_slot: int = 0,
        end_slot: int = 672,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> dict:
        return service.invoke(
            "get_existing_allocations",
            {
                "resource_ids": resource_ids,
                "start_slot": start_slot,
                "end_slot": end_slot,
                "scenario_id": scenario_id,
            },
        )

    @server.tool(description=_TOOL_DESCRIPTIONS["get_wait_distribution"])
    def get_wait_distribution(
        resource_domain: str | None = None,
        resource_type: str | None = None,
        priority_class: Literal["critical", "urgent", "routine"] | None = None,
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
    ) -> dict:
        return service.invoke(
            "get_wait_distribution",
            {
                "resource_domain": resource_domain,
                "resource_type": resource_type,
                "priority_class": priority_class,
                "scenario_id": scenario_id,
            },
        )

    @server.tool(description=_TOOL_DESCRIPTIONS["get_resource_quality"])
    def get_resource_quality(
        scenario_id: str = "DGH_AUTONOMOUS_SIM_V1",
        allow_invalid_fixture: bool = False,
    ) -> dict:
        return service.invoke(
            "get_resource_quality",
            {
                "scenario_id": scenario_id,
                "allow_invalid_fixture": allow_invalid_fixture,
            },
        )

    return server


def run_stdio_server(
    package_root: str | Path = DEFAULT_PACKAGE_ROOT,
) -> None:
    """Run the optional MCP server using stdio transport."""

    facade = ReadOnlyResourceFacade(package_root)
    server = create_mcp_server(facade)
    server.run(transport="stdio")
