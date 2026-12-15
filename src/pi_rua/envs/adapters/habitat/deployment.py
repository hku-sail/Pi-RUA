"""Prepare an isolated Habitat runtime and launch one R2R-CE episode."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from pi_rua.envs.adapters._shared.deployment_helpers import (
    configure_nvidia_icd_env,
    connect_host,
    default_port_for,
)
from pi_rua.envs.adapters.base import IntegrationOptions
from pi_rua.envs.deployment.config import LaunchPlan, Recipe
from pi_rua.envs.deployment.runtime import check_python


_SUPPORTED_SPLITS = ("rand100", "val_unseen", "val_seen", "train")


class R2ROptions(IntegrationOptions):
    run_id: str | None = None
    split: Literal["rand100", "val_unseen", "val_seen", "train"] | None = None
    max_steps: int = Field(default=500, ge=1, le=500)


def add_cli_args(parser: Any) -> None:
    parser.add_argument("--task", help="Official R2R-CE episode ID")
    parser.add_argument("--split", choices=_SUPPORTED_SPLITS)
    parser.add_argument("--max-steps", type=int, default=500)


def recipe(args: Any) -> Recipe:
    if not __package__:
        raise RuntimeError("habitat.deployment must be imported as a package module")
    return Recipe.load(__package__, "deployment.toml")


def prepare(context: Any) -> None:
    context.step("habitat-packages", lambda: context.pip(*context.recipe.settings["packages"]))


def external_data(args: Any) -> dict[str, Any]:
    return {"base_venv_only": getattr(args, "command", None) == "setup"}


def _environment(runtime: Any) -> dict[str, str]:
    return configure_nvidia_icd_env(
        runtime.environment,
        bundle_env_var="HABITAT_EGL_DIR",
        icd_env_vars=("__EGL_VENDOR_LIBRARY_FILENAMES",),
        bundle_label="Habitat NVIDIA EGL",
    )


def verify(runtime: Any) -> dict[str, Any]:
    return check_python(
        runtime.python,
        recipe(None).settings["imports"],
        environment=_environment(runtime),
        require_harness=not runtime.data.get("base_venv_only", False),
    )


def validate(args: Any) -> None:
    if getattr(args, "command", None) == "setup":
        return
    task = str(getattr(args, "task", "") or "")
    if not task.isascii() or not task.isdecimal():
        raise ValueError("R2R-CE requires a numeric episode ID as the task")
    R2ROptions(split=getattr(args, "split", None), max_steps=getattr(args, "max_steps", 500))


def _scene_root(runtime: Any, assets_dir: Any = None) -> Path:
    value = assets_dir or os.environ.get("EMBODIEDSCORE_SCENE_ROOT") or runtime.environment.get("EMBODIEDSCORE_SCENE_ROOT")
    if not value:
        raise FileNotFoundError("Set EMBODIEDSCORE_SCENE_ROOT to the directory containing the licensed mp3d/ scenes")
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Habitat scene root does not exist: {root}")
    return root


def verify_assets(runtime: Any) -> dict[str, str]:
    return {"scene_root": str(_scene_root(runtime, runtime.data.get("assets_dir")))}


def doctor_task(runtime: Any) -> dict[str, Any]:
    return {"task": "7", "max_steps": 2}


def plan(args: Any, runtime: Any, output: Path, run_id: str) -> LaunchPlan:
    host = getattr(args, "host", None) or "127.0.0.1"
    port = getattr(args, "port", None) or default_port_for("habitat")
    raw_split = getattr(args, "split", None) or runtime.environment.get("R2R_CE_SPLIT") or os.environ.get("R2R_CE_SPLIT", "rand100")
    split_val: Literal["rand100", "val_unseen", "val_seen", "train"]
    if raw_split == "rand100":
        split_val = "rand100"
    elif raw_split == "val_unseen":
        split_val = "val_unseen"
    elif raw_split == "val_seen":
        split_val = "val_seen"
    elif raw_split == "train":
        split_val = "train"
    else:
        raise ValueError(f"Unsupported R2R-CE split {raw_split!r}; expected one of {_SUPPORTED_SPLITS}")
    options = R2ROptions(split=split_val, max_steps=getattr(args, "max_steps", 500))
    split = split_val
    seed = getattr(args, "seed", 0) or 0
    scene_root = _scene_root(runtime, getattr(args, "assets_dir", None))
    command = (
        runtime.python, "-m", "pi_rua.envs.adapters.habitat.server",
        "--task", str(args.task), "--split", str(split), "--max-steps", str(options.max_steps),
        "--seed", str(seed), "--scene-root", str(scene_root), "--run-id", run_id,
        "--output-dir", str(output / "environment"), "--host", host, "--port", str(port),
    )
    expected = {
        "integration": "habitat",
        "episode_id": run_id,
        "metadata.task_id": str(args.task),
        "metadata.suite": split,
        "metadata.seed": seed,
    }
    return LaunchPlan(command, f"http://{connect_host(host)}:{port}", expected, _environment(runtime), output)
