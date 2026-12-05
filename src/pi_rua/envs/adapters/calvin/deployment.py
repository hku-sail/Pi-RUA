"""Local and Docker deployment adapter for CALVIN LH-MTLC."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from pi_rua.envs.adapters._shared.deployment_helpers import (
    connect_host,
    default_port_for,
    extract_sensor_flags,
    validate_nonneg_int,
    validate_positive_int,
)
from pi_rua.envs.adapters.gripper import GripperOptions
from pi_rua.envs.deployment.config import LaunchPlan, Recipe
from pi_rua.envs.deployment.runtime import check_python, read_runtime

CAMERAS = ("rgb_static", "rgb_gripper")
VALID_ADVANCE_MODES = ("agent_finish", "step_oracle")


class CalvinOptions(GripperOptions):
    chain_file: Path | None = None
    chain_index: int = 0
    advance_mode: str = "agent_finish"
    subtask_max_steps: int = 360
    native_camera_sizes: bool = False


def add_calvin_cli_args(parser: argparse.ArgumentParser) -> None:
    actions = getattr(parser, "_option_string_actions", {})
    if "--chain-file" not in actions:
        parser.add_argument("--chain-file", type=Path, help="CALVIN LH-MTLC chain definition JSON/YAML")
    if "--chain-index" not in actions:
        parser.add_argument("--chain-index", type=int, default=0)
    if "--advance-mode" not in actions:
        parser.add_argument("--advance-mode", choices=VALID_ADVANCE_MODES, default="agent_finish")
    if "--subtask-max-steps" not in actions:
        parser.add_argument("--subtask-max-steps", type=int, default=360)
    if "--native-camera-sizes" not in actions:
        parser.add_argument("--native-camera-sizes", action="store_true", default=False)


def validate_calvin_cli(args: Any) -> None:
    mode = getattr(args, "advance_mode", "agent_finish")
    if mode not in VALID_ADVANCE_MODES:
        raise ValueError(f"--advance-mode must be one of {VALID_ADVANCE_MODES}, got {mode!r}")
    cidx = getattr(args, "chain_index", 0)
    if cidx is not None:
        validate_nonneg_int(cidx, "--chain-index")
    smax = getattr(args, "subtask_max_steps", 360)
    if smax is not None:
        validate_positive_int(smax, "--subtask-max-steps")


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    add_calvin_cli_args(parser)


def recipe(args: Any) -> Recipe:
    if not __package__:
        raise RuntimeError("calvin.deployment must be imported as a package module")
    return Recipe.load(__package__, "recipes/calvin.toml")


def validate(args) -> None:
    if getattr(args, "layout", None):
        raise ValueError("CALVIN initial states belong to --chain-file, not --layout")
    if getattr(args, "runtime_profile", None):
        raise ValueError("CALVIN does not use --runtime-profile")
    if getattr(args, "camera_calibration", None) is False or getattr(args, "camera_extrinsics", None) is False:
        raise ValueError("CALVIN always provides PyBullet->OpenCV calibration")
    cameras = getattr(args, "cameras", None)
    if cameras is not None:
        cam_list = list(cameras)
        if not cam_list or len(cam_list) != len(set(cam_list)) or set(cam_list) - set(CAMERAS):
            raise ValueError(f"CALVIN --cameras must be a unique non-empty subset of {CAMERAS}")
    validate_calvin_cli(args)
    if getattr(args, "command", None) == "setup":
        return
    if not getattr(args, "task", None):
        raise ValueError("CALVIN deployment requires --task")
    if not getattr(args, "chain_file", None):
        raise ValueError("CALVIN deployment requires --chain-file")


def external_data(args) -> dict[str, Any]:
    raw_native = getattr(args, "native_root", None)
    raw_assets = getattr(args, "assets_dir", None)
    data: dict[str, Any] = {}
    if raw_native:
        data["native_root"] = str(Path(raw_native).expanduser().resolve())
    if raw_assets:
        data["assets_dir"] = str(Path(raw_assets).expanduser().resolve())
    if "native_root" not in data:
        try:
            prepared = read_runtime(args, recipe(args))
            if prepared.data.get("native_root"):
                data["native_root"] = str(Path(prepared.data["native_root"]).expanduser().resolve())
            if "assets_dir" not in data and prepared.data.get("assets_dir"):
                data["assets_dir"] = str(Path(prepared.data["assets_dir"]).expanduser().resolve())
        except ValueError:
            pass
    if "native_root" not in data:
        raise ValueError("External CALVIN runtime requires --native-root (or run './exp env install calvin')")
    return data


def prepare(context) -> None:
    settings = context.recipe.settings
    source = Path(
        context.step(
            "source",
            lambda: context.git(settings["repository"], settings["revision"], context.root / "source"),
        )
    )
    if settings.get("packages"):
        context.step("dependencies", lambda: context.pip(*settings["packages"]))
    context.step("calvin-install", lambda: context.pip("--no-deps", "-e", source))
    assets_dir = (
        Path(context.args.assets_dir).expanduser().resolve()
        if getattr(context.args, "assets_dir", None)
        else (context.root / "assets")
    )
    assets_dir.mkdir(parents=True, exist_ok=True)
    context.data.update(native_root=str(source), assets_dir=str(assets_dir), revision=settings["revision"])
    context.environment.update(
        PYOPENGL_PLATFORM="egl",
        PYTHONDONTWRITEBYTECODE="1",
    )


def verify_assets(runtime) -> dict[str, Any]:
    raw_native = runtime.data.get("native_root")
    if not raw_native:
        raise ValueError("CALVIN runtime is missing native_root; run './exp env install calvin' or pass --native-root")
    native_root = Path(raw_native).expanduser().resolve()
    if not native_root.is_dir():
        raise FileNotFoundError(f"CALVIN native_root does not exist: {native_root}")
    raw_assets = runtime.data.get("assets_dir")
    assets_dir = Path(raw_assets).expanduser().resolve() if raw_assets else (native_root / "dataset" / "validation")
    if not assets_dir.is_dir() or not any(assets_dir.iterdir()):
        raise FileNotFoundError(
            f"CALVIN assets directory is missing or empty: {assets_dir}; "
            "populate CALVIN dataset/validation files or pass --assets-dir"
        )
    return {"native_root": str(native_root), "assets_dir": str(assets_dir), "assets_ok": True}


def verify(runtime) -> dict[str, Any]:
    require_harness = not bool(runtime.data.get("base_venv_only", False))
    settings = recipe(None).settings
    info = check_python(
        runtime.python,
        settings.get("imports", ["pybullet", "calvin_env"]),
        environment=runtime.environment,
        require_harness=require_harness,
    )
    info.update(verify_assets(runtime))
    return info


def doctor_task(runtime: Any) -> dict[str, Any]:
    from importlib import resources

    if not __package__:
        raise RuntimeError("calvin.deployment must be imported as a package module")
    smoke_target = Path(runtime.root) / "chains" / "doctor_smoke_chain.json"
    smoke_target.parent.mkdir(parents=True, exist_ok=True)
    if not smoke_target.is_file():
        payload = resources.files(__package__).joinpath("recipes/smoke_chain.json").read_bytes()
        smoke_target.write_bytes(payload)
    return {
        "task": "calvin_smoke_chain_0",
        "chain_file": smoke_target,
        "chain_index": 0,
        "advance_mode": "agent_finish",
        "subtask_max_steps": 360,
    }


def plan(args: Any, runtime: Any, output: Path, run_id: str) -> LaunchPlan:
    native_root = Path(runtime.data["native_root"]).expanduser().resolve()
    chain_file = Path(args.chain_file).expanduser().resolve()
    port = getattr(args, "port", None) or default_port_for("calvin")
    host = getattr(args, "host", "127.0.0.1") or "127.0.0.1"
    depth = bool(getattr(args, "depth", False))
    seed = int(args.seed) if getattr(args, "seed", None) is not None else 0
    advance_mode = str(getattr(args, "advance_mode", "agent_finish") or "agent_finish")
    chain_index = int(getattr(args, "chain_index", 0) or 0)
    subtask_max_steps = int(getattr(args, "subtask_max_steps", 360) or 360)

    command = [
        runtime.python,
        "-m",
        "pi_rua.envs.adapters.calvin.server",
        "--native-root",
        str(native_root),
        "--chain-file",
        str(chain_file),
        "--chain-index",
        str(chain_index),
        "--advance-mode",
        advance_mode,
        "--subtask-max-steps",
        str(subtask_max_steps),
        "--task",
        str(args.task),
        "--run-id",
        run_id,
        "--output-dir",
        str(output / "environment"),
        "--seed",
        str(seed),
        "--host",
        host,
        "--port",
        str(port),
        "--depth" if depth else "--no-depth",
    ]
    if runtime.data.get("assets_dir"):
        command.extend(["--assets-dir", str(runtime.data["assets_dir"])])
    cameras = getattr(args, "cameras", None)
    if cameras:
        command.extend(["--cameras", *[str(c) for c in cameras]])

    sensor_flags = extract_sensor_flags(args)
    if getattr(args, "native_camera_sizes", False):
        command.append("--native-camera-sizes")
    elif sensor_flags.image_size is not None:
        command.extend(["--image-size", str(sensor_flags.image_size)])
    if sensor_flags.strict_image_size_check:
        command.append("--strict-image-size-check")

    return LaunchPlan(
        tuple(command),
        f"http://{connect_host(host)}:{port}",
        {
            "integration": "calvin",
            "episode_id": run_id,
            "metadata.task_id": str(args.task),
            "metadata.advance_mode": advance_mode,
        },
        runtime.environment,
        output,
    )
