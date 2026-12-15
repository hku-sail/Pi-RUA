"""Thin LIBERO-PRO deployment reusing the shared LIBERO-family factory."""

from __future__ import annotations

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters._shared.libero import make_libero_family_deployment

from .server import REVISION, SUITES

globals().update(
    make_libero_family_deployment(
        integration="libero_pro",
        package=__package__ or "pi_rua.envs.adapters.libero_pro",
        recipe_resource="recipes/libero_pro.toml",
        server_module="pi_rua.envs.adapters.libero_pro.server",
        revision=REVISION,
        suites=SUITES,
        default_port=default_port_for("libero_pro"),
        default_suite="libero_spatial_env",
        default_task="0",
        required_suites=("libero_spatial_env", "libero_object_env", "libero_goal_env", "libero_10_env"),
    )
)
