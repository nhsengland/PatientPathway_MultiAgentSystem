"""Exceptions and validation constants shared by both planning stages."""

from __future__ import annotations

DRAFT_REQUIRES_CLINICIAN_VALIDATION = "draft_requires_clinician_validation"
SCHEMA_VERSION = "7.0.0"


class PathwayAgentError(RuntimeError):
    """Base error for treatment planning failures."""


class ConfigurationError(PathwayAgentError):
    """Raised when required runtime configuration is missing."""


class LLMResponseError(PathwayAgentError):
    """Raised when an LLM response is missing or does not match the contract."""


class SchemaValidationError(PathwayAgentError):
    """Raised when a domain object violates its schema contract."""


class ClinicalSemanticValidationError(SchemaValidationError):
    """Raised when the deterministic clinical semantic firewall rejects a plan."""

    status = "SEMANTIC_VALIDATION_FAILED"


class RoutingError(PathwayAgentError):
    """Raised when registry routing cannot build the required clinical team."""
