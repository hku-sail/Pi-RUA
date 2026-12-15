"""Minimal lifecycle contracts for one integration run (re-exported from core)."""

from __future__ import annotations

from pi_rua.core.integration_contracts import (
    NON_ACCEPTED_FAILURE_CATEGORIES,
    EpisodeOutcome,
    IntegrationContext,
    IntegrationOptions,
    IntegrationSession,
    IntegrationSpec,
    _add_no_cli_args,
    _validate_no_cli_args,
)

__all__ = [
    "EpisodeOutcome",
    "IntegrationContext",
    "IntegrationOptions",
    "IntegrationSession",
    "IntegrationSpec",
    "NON_ACCEPTED_FAILURE_CATEGORIES",
    "_add_no_cli_args",
    "_validate_no_cli_args",
]
