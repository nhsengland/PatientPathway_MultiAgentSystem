"""Typed resource-data loading and quality-assurance surface."""

from .adapters import to_canonical_mapping_rules, to_canonical_snapshot
from .errors import (
    ResourceDataError,
    ResourceDataIntegrityError,
    ResourceDataMissingError,
    ResourceDataValidationError,
    ResourceStateCompatibilityError,
)
from .loader import DEFAULT_PACKAGE_ROOT, ResourceScenarioLoader
from .models import ResourceSnapshotView

__all__ = [
    "DEFAULT_PACKAGE_ROOT",
    "ResourceDataError",
    "ResourceDataIntegrityError",
    "ResourceDataMissingError",
    "ResourceDataValidationError",
    "ResourceScenarioLoader",
    "ResourceSnapshotView",
    "ResourceStateCompatibilityError",
    "to_canonical_mapping_rules",
    "to_canonical_snapshot",
]
