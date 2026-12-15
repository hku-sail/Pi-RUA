"""Adopt an external RoboLab 0.3.1 / IsaacLab runtime and launch one DROID episode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pi_rua.envs.adapters._shared.deployment_helpers import (
    connect_host,
    default_port_for,
    validate_nonneg_int,
)
from pi_rua.envs.deployment.config import LaunchPlan, Recipe
from pi_rua.envs.deployment.runtime import check_python


def add_cli_args(parser: Any) -> None:
    actions = getattr(parser, "_option_string_actions", {})
    if "--seed" not in actions:
        parser.add_argument("--seed", type=int, default=0)
    if "--instruction-type" not in actions:
        parser.add_argument("--instruction-type", default="default")
    if "--gripper-torque-limit-nm" not in actions:
        parser.add_argument("--gripper-torque-limit-nm", type=float, default=None)
    if "--compact-gpu-buffers" not in actions:
        parser.add_argument("--compact-gpu-buffers", action="store_true", default=False)
    if "--record-video" not in actions:
        parser.add_argument("--record-video", action="store_true", default=False)


def recipe(args: Any) -> Recipe:
    if not __package__:
        raise RuntimeError("robolab.deployment must be imported as a package module")
    return Recipe.load(__package__, "deployment.toml")


def validate(args: Any) -> None:
    if getattr(args, "runtime_profile", None):
        raise ValueError("RoboLab does not use --runtime-profile")
    seed = getattr(args, "seed", None)
    if seed is not None:
        validate_nonneg_int(seed, "--seed")
    if getattr(args, "command", None) == "setup":
        return
    if not getattr(args, "task", None):
        raise ValueError("RoboLab deployment requires --task with the native task class name")


def external_data(args: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"base_venv_only": getattr(args, "command", None) == "setup"}
    raw_native = getattr(args, "native_root", None)
    if raw_native:
        data["native_root"] = str(Path(raw_native).expanduser().resolve())
    return data


def prepare(context: Any) -> None:
    raise ValueError(
        "Prepare the native RoboLab 0.3.1 / IsaacLab runtime externally, then adopt it with "
        "'setup env --integration robolab --runtime-python <python>'"
    )


def verify(runtime: Any) -> dict[str, Any]:
    return check_python(
        runtime.python,
        recipe(None).settings["imports"],
        environment=runtime.environment,
        require_harness=not bool(runtime.data.get("base_venv_only", False)),
    )


def doctor_task(runtime: Any) -> dict[str, Any] | None:
    configured = runtime.data.get("doctor_task")
    if isinstance(configured, str) and configured.strip():
        return {"task": configured.strip(), "seed": 0, "instruction_type": "default"}
    return None


def plan(args: Any, runtime: Any, output: Path, run_id: str) -> LaunchPlan:
    host = getattr(args, "host", None) or "127.0.0.1"
    port = getattr(args, "port", None) or default_port_for("robolab")
    seed = int(getattr(args, "seed", 0) or 0)
    instruction_type = str(getattr(args, "instruction_type", None) or "default")
    command = [
        runtime.python,
        "-m",
        "pi_rua.envs.adapters.robolab.environment.server",
        "--task",
        str(args.task),
        "--seed",
        str(seed),
        "--instruction-type",
        instruction_type,
        "--output-dir",
        str(output / "environment"),
        "--run-id",
        run_id,
        "--host",
        host,
        "--port",
        str(port),
    ]
    torque_limit = getattr(args, "gripper_torque_limit_nm", None)
    if torque_limit is not None:
        command.extend(["--gripper-torque-limit-nm", str(torque_limit)])
    if getattr(args, "compact_gpu_buffers", False):
        command.append("--compact-gpu-buffers")
    if getattr(args, "record_video", False):
        command.append("--record-video")
    expected = {
        "integration": "robolab",
        "episode_id": run_id,
        "metadata.task": str(args.task),
        "metadata.seed": seed,
        "metadata.instruction_type": instruction_type,
    }
    return LaunchPlan(
        tuple(command),
        f"http://{connect_host(host)}:{port}",
        expected,
        runtime.environment,
        output,
    )
