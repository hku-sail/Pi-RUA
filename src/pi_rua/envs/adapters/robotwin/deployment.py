"""Adopt a prepared RoboTwin runtime and launch a native evaluation episode."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Literal

from pi_rua.envs.adapters._shared.deployment_helpers import (
    configure_nvidia_icd_env,
    connect_host,
    default_port_for,
)
from pi_rua.envs.adapters.gripper import GripperOptions
from pi_rua.envs.adapters.robotwin.server import REVISION
from pi_rua.envs.adapters.simulation import source_root
from pi_rua.envs.deployment.config import LaunchPlan, Recipe
from pi_rua.envs.deployment.runtime import check_python


class RoboTwinOptions(GripperOptions):
    task_config: Literal["demo_clean", "demo_randomized"] = "demo_clean"
    instruction_type: Literal["seen", "unseen"] | None = None
    max_steps: int | None = None
    strict_seed: bool = False
    eval_mode: bool = True


def add_cli_args(parser: Any) -> None:
    actions = getattr(parser, "_option_string_actions", {})
    if "--task-config" not in actions:
        parser.add_argument("--task-config", choices=("demo_clean", "demo_randomized"), default="demo_clean")
    if "--instruction-type" not in actions:
        parser.add_argument("--instruction-type", choices=("seen", "unseen"))
    if "--max-steps" not in actions:
        parser.add_argument("--max-steps", type=int)
    if "--strict-seed" not in actions:
        parser.add_argument("--strict-seed", action=argparse.BooleanOptionalAction, default=False)
    if "--eval-mode" not in actions:
        parser.add_argument("--eval-mode", action=argparse.BooleanOptionalAction, default=True)


def recipe(args: Any) -> Recipe:
    if not __package__:
        raise RuntimeError("robotwin.deployment must be imported as a package module")
    return Recipe.load(__package__, "deployment.toml")


def validate(args: Any) -> None:
    if getattr(args, "command", None) == "setup":
        return
    if not re.fullmatch(r"[a-z][a-z0-9_]*", getattr(args, "task", None) or ""):
        raise ValueError("RoboTwin requires an upstream task name")
    if (getattr(args, "seed", None) or 0) < 0:
        raise ValueError("RoboTwin seed must be nonnegative")
    max_steps = getattr(args, "max_steps", None)
    if max_steps is not None and max_steps < 1:
        raise ValueError("RoboTwin --max-steps must be positive")


def external_data(args: Any) -> dict[str, Any]:
    root = getattr(args, "native_root", None)
    if not root:
        raise ValueError("RoboTwin requires --native-root with an explicit --runtime-python")
    return {
        "native_root": str(Path(root).expanduser().resolve()),
        "base_venv_only": getattr(args, "command", None) == "setup",
    }


def prepare(context: Any) -> None:
    raise ValueError(
        "Prepare the native RoboTwin dependencies and assets, then use setup env with "
        "--integration robotwin --runtime-python and --native-root"
    )


def _environment(runtime: Any) -> dict[str, str]:
    env = configure_nvidia_icd_env(
        runtime.environment,
        bundle_env_var="ROBOTWIN_VULKAN_DIR",
        icd_env_vars=("VK_ICD_FILENAMES", "VK_DRIVER_FILES"),
        bundle_label="RoboTwin Vulkan",
        create_xdg_runtime_dir=True,
    )
    env.setdefault("PYTHONHASHSEED", "0")
    return env


def verify(runtime: Any) -> dict[str, Any]:
    root = Path(runtime.data["native_root"])
    source_root(root, REVISION, add_to_import_path=False)
    for relative in (
        "embodiments/aloha-agilex/config.yml",
        "embodiments/aloha-agilex/curobo_left.yml",
        "embodiments/aloha-agilex/curobo_right.yml",
        "objects/objaverse/list.json",
        "objects/same.json",
    ):
        path = root / "assets" / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing RoboTwin asset: {path}")
    return {
        **check_python(
            runtime.python,
            recipe(None).settings["imports"],
            environment=_environment(runtime),
            require_harness=not runtime.data.get("base_venv_only", False),
        ),
        "native_root": str(root),
        "revision": REVISION,
        "assets_ok": True,
    }


def doctor_task(runtime: Any) -> dict[str, Any]:
    return {"task": "stack_blocks_two", "seed": 0}


def plan(args: Any, runtime: Any, output: Path, run_id: str) -> LaunchPlan:
    root = Path(runtime.data["native_root"])
    if not (root / "envs" / f"{args.task}.py").is_file():
        raise ValueError(f"Unknown RoboTwin task {args.task!r} in {root}")
    host = getattr(args, "host", None) or "127.0.0.1"
    port = getattr(args, "port", None) or default_port_for("robotwin")
    seed = getattr(args, "seed", None) or 0
    task_config = getattr(args, "task_config", None) or "demo_clean"
    strict_seed = bool(getattr(args, "strict_seed", False))
    eval_mode = bool(getattr(args, "eval_mode", True))
    command = [
        runtime.python,
        "-m",
        "pi_rua.envs.adapters.robotwin.server",
        "--native-root",
        str(root),
        "--task",
        args.task,
        "--seed",
        str(seed),
        "--run-id",
        run_id,
        "--output-dir",
        str(output / "environment"),
        "--host",
        host,
        "--port",
        str(port),
        "--task-config",
        task_config,
        "--depth" if getattr(args, "depth", False) else "--no-depth",
        "--strict-seed" if strict_seed else "--no-strict-seed",
        "--eval-mode" if eval_mode else "--no-eval-mode",
    ]
    for field in ("instruction_type", "max_steps"):
        value = getattr(args, field, None)
        if value is not None:
            command.extend(("--" + field.replace("_", "-"), str(value)))
    expected = {
        "integration": "robotwin",
        "episode_id": run_id,
        "metadata.task_id": args.task,
        "metadata.seed": seed,
        "metadata.task_config": task_config,
    }
    if strict_seed:
        expected["metadata.resolved_seed"] = seed
    return LaunchPlan(tuple(command), f"http://{connect_host(host)}:{port}", expected, _environment(runtime), output)
