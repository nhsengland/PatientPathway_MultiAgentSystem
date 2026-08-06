"""Errors raised while loading resource-data scenarios.

Expected data/configuration failures use stable error codes so the phase-two
graph can fail closed without parsing exception text.
"""

from __future__ import annotations

from collections.abc import Iterable


class ResourceDataError(RuntimeError):
    """Base class for resource package failures."""

    code = "RESOURCE_CONFIGURATION_INCOMPLETE"

    def __init__(self, message: str, *, details: Iterable[str] = ()) -> None:
        super().__init__(message)
        self.details = tuple(details)


class ResourceDataMissingError(ResourceDataError):
    """A required immutable package file is absent."""

    code = "RESOURCE_CONFIGURATION_INCOMPLETE"


class ResourceDataIntegrityError(ResourceDataError):
    """A package file no longer matches its recorded content hash."""

    code = "RESOURCE_STATE_INCOMPATIBLE"


class ResourceDataValidationError(ResourceDataError):
    """Typed data loaded, but its cross-table invariants are invalid."""

    code = "RESOURCE_CONFIGURATION_INCOMPLETE"


class ResourceStateCompatibilityError(ResourceDataError):
    """The requested hospital/scenario/snapshot cannot be joined safely."""

    code = "RESOURCE_STATE_INCOMPATIBLE"
