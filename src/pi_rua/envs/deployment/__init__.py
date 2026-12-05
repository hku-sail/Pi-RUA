"""Explicit setup, registry, doctor, and unified Local/Docker deployment, independent of planner SDKs."""
from .config import DeploymentConfig, LaunchPlan, Recipe, Runtime, SetupConfig
from .doctor import run_doctor, validate_capture_frame_and_calibration
from .launchers import DockerContainerLauncher, Launcher, LocalProcessLauncher
from .registry import EnvRecipeSpec, discover_recipes, list_env_specs, list_env_statuses, resolve_env_spec
from .runtime import clean_unused_runtimes, list_runtimes
from .setup import install_env, rewrite_asset_url

__all__ = [
    'DeploymentConfig',
    'DockerContainerLauncher',
    'EnvRecipeSpec',
    'LaunchPlan',
    'Launcher',
    'LocalProcessLauncher',
    'Recipe',
    'Runtime',
    'SetupConfig',
    'clean_unused_runtimes',
    'discover_recipes',
    'install_env',
    'list_env_specs',
    'list_env_statuses',
    'list_runtimes',
    'resolve_env_spec',
    'rewrite_asset_url',
    'run_doctor',
    'validate_capture_frame_and_calibration',
]
