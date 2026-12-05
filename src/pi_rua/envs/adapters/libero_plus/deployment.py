"""LIBERO-Plus deployment adapter built from the shared LIBERO-family factory."""

from __future__ import annotations

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters._shared.libero import (
    BUDGETS,
    LiberoFamilyOptions,
    add_libero_family_cli_args,
    make_libero_family_deployment,
    validate_libero_family_cli,
)

from .server import REVISION

globals().update(
    make_libero_family_deployment(
        integration="libero_plus",
        package=__package__ or "pi_rua.envs.adapters.libero_plus",
        recipe_resource="recipes/libero_plus.toml",
        server_module="pi_rua.envs.adapters.libero_plus.server",
        revision=REVISION,
        suites=tuple(BUDGETS),
        default_port=default_port_for("libero_plus"),
        default_suite="libero_spatial",
        default_task="0",
    )
)

__all__ = [
    "LiberoFamilyOptions",
    "add_libero_family_cli_args",
    "make_libero_family_deployment",
    "validate_libero_family_cli",
]
