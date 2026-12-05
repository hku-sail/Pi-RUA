"""Native LIBERO deployment adapter (zero robouse, zero planner-side scipy/mujoco)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from pi_rua.envs.adapters._shared.deployment_helpers import (
    connect_host,
    extract_sensor_flags,
    validate_calibration_depth_coupling,
)
from pi_rua.envs.adapters.gripper import GripperOptions
from pi_rua.envs.adapters.libero.server import (
    CAMERAS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PORT,
    DEFAULT_SETTLE_STEPS,
    SUITE_MAX_STEPS,
    SUITES,
    is_shorthand_task_id,
    parse_libero_task_id,
    parse_pinned_task_dir,
)
from pi_rua.envs.deployment.config import LaunchPlan, Recipe
from pi_rua.envs.deployment.runtime import check_python, query_python

SERVER_MODULE = "pi_rua.envs.adapters.libero.server"


class LiberoOptions(GripperOptions):
    """Typed integration options for native LIBERO episodes."""

    task_id: str | None = None
    suite: str | None = None
    task_index: int | None = None
    init_state_index: int | None = None
    max_steps: int | None = None
    settle_steps: int | None = None
    cameras: list[str] | None = None
    depth: bool | None = None
    calibration: bool | None = None
    extrinsics: bool | None = None
    camera_width: int | None = None
    camera_height: int | None = None
    convention: str | None = None
    seed: int | None = None


def default_options() -> LiberoOptions:
    """Return default native LIBERO episode options preserving LeRobot defaults."""
    return LiberoOptions(
        settle_steps=DEFAULT_SETTLE_STEPS,
        cameras=list(CAMERAS),
        depth=False,
        calibration=True,
        extrinsics=True,
        camera_width=DEFAULT_IMAGE_SIZE,
        camera_height=DEFAULT_IMAGE_SIZE,
        convention="auto",
        seed=0,
    )


def env_vars(runtime: Any | None = None) -> dict[str, str]:
    """Return environment variables required for headless MuJoCo EGL LIBERO execution."""
    env: dict[str, str] = {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }
    if runtime is not None:
        rt_env = getattr(runtime, "environment", None) or {}
        env.update({str(k): str(v) for k, v in rt_env.items()})
        rt_root = getattr(runtime, "root", None)
        if "LIBERO_CONFIG_PATH" not in env and rt_root is not None:
            env["LIBERO_CONFIG_PATH"] = str(Path(rt_root) / "libero-config")
    return env


def recipe(args: Any = None) -> Recipe:
    return Recipe.load(__package__ or "pi_rua.envs.adapters.libero", "recipes/libero.toml")


def add_libero_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register native LIBERO CLI arguments without colliding on shared parsers."""
    actions = getattr(parser, "_option_string_actions", {})
    if "--suite" not in actions:
        parser.add_argument("--suite", choices=SUITES, help="LIBERO benchmark suite name")
    if "--task-index" not in actions:
        parser.add_argument("--task-index", type=int, default=None, help="Numeric task index within --suite")
    if "--init-state-index" not in actions:
        parser.add_argument("--init-state-index", type=int, default=None)
    if "--settle-steps" not in actions:
        parser.add_argument("--settle-steps", type=int, default=None)
    if "--max-steps" not in actions:
        parser.add_argument("--max-steps", type=int, default=None)
    if "--camera-width" not in actions:
        parser.add_argument("--camera-width", type=int, default=None)
    if "--camera-height" not in actions:
        parser.add_argument("--camera-height", type=int, default=None)
    if "--convention" not in actions:
        parser.add_argument("--convention", choices=("auto", "opengl", "opencv"), default=None)


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    add_libero_cli_args(parser)


def _validate_common_options(args: Any) -> None:
    suite = getattr(args, "suite", None)
    if suite is not None and suite not in SUITE_MAX_STEPS:
        raise ValueError(f"Unsupported libero suite {suite!r}; expected one of {SUITES}")

    task_index = getattr(args, "task_index", None)
    if task_index is not None and (isinstance(task_index, bool) or int(task_index) < 0):
        raise ValueError("--task-index must be a nonnegative integer")

    init_idx = getattr(args, "init_state_index", None)
    if init_idx is not None and (isinstance(init_idx, bool) or int(init_idx) < 0):
        raise ValueError("--init-state-index must be a nonnegative integer")

    settle = getattr(args, "settle_steps", None)
    if settle is not None and (isinstance(settle, bool) or int(settle) < 1):
        raise ValueError("--settle-steps must be a positive integer")

    max_steps = getattr(args, "max_steps", None)
    if max_steps is not None and (isinstance(max_steps, bool) or int(max_steps) < 1):
        raise ValueError("--max-steps must be a positive integer")

    seed = getattr(args, "seed", None)
    if seed is not None and (isinstance(seed, bool) or int(seed) < 0):
        raise ValueError("--seed must be a nonnegative integer")

    for name in ("camera_width", "camera_height", "image_size"):
        val = getattr(args, name, None)
        if val is not None and (isinstance(val, bool) or int(val) < 1):
            raise ValueError(f"--{name.replace('_', '-')} must be a positive integer")

    convention = getattr(args, "convention", None)
    if convention is not None and convention not in {"auto", "opengl", "opencv"}:
        raise ValueError(f"Unsupported convention {convention!r}; expected 'auto', 'opengl', or 'opencv'")

    cal_disabled = getattr(args, "camera_calibration", None) is False or getattr(args, "calibration", None) is False
    ext_disabled = getattr(args, "camera_extrinsics", None) is False or getattr(args, "extrinsics", None) is False
    validate_calibration_depth_coupling(
        depth=bool(getattr(args, "depth", False)),
        camera_calibration=not cal_disabled,
        camera_extrinsics=not ext_disabled,
    )

    cameras = getattr(args, "cameras", None)
    if cameras is not None:
        cam_list = list(cameras)
        if not cam_list or len(cam_list) != len(set(cam_list)) or set(cam_list) - set(CAMERAS):
            raise ValueError(f"libero --cameras must be a unique non-empty subset of {CAMERAS}")


def validate_libero_cli(args: Any) -> None:
    """Validate LIBERO options on both local deployment and external --env-url sessions."""
    _validate_common_options(args)
    raw_task = getattr(args, "task", None) or getattr(args, "task_id", None)
    suite = getattr(args, "suite", None)
    if raw_task and isinstance(raw_task, str) and raw_task.startswith("libero-"):
        parsed_suite, _, _ = parse_libero_task_id(raw_task)
        if suite is not None and suite != parsed_suite:
            raise ValueError(f"--suite {suite!r} conflicts with task {raw_task!r} ({parsed_suite!r})")


def validate(args: Any) -> None:
    if getattr(args, "assets_dir", None):
        raise ValueError("libero does not accept --assets-dir; assets are configured via LIBERO_CONFIG_PATH")
    if getattr(args, "layout", None):
        raise ValueError("libero initial states are selected via --init-state-index, --seed, or --task-dir, not --layout")
    rt_profile = getattr(args, "runtime_profile", None)
    if rt_profile not in (None, "libero"):
        raise ValueError(f"Unsupported libero --runtime-profile {rt_profile!r}; omit it or use 'libero'")

    _validate_common_options(args)

    if getattr(args, "command", None) == "setup":
        return

    task_dir = getattr(args, "task_dir", None)
    raw_task = getattr(args, "task", None)
    if raw_task is None:
        raw_task = getattr(args, "task_id", None)
    suite = getattr(args, "suite", None)
    task_index = getattr(args, "task_index", None)

    if task_dir is not None:
        return

    if raw_task is None and task_index is None:
        raise ValueError("libero local deployment requires --task-dir, --task (e.g. libero-spatial-0), or --suite with --task/--task-index")

    if suite is None:
        if raw_task is None or not isinstance(raw_task, str):
            raise ValueError("libero requires --suite when using a numeric --task-index")
        parse_libero_task_id(raw_task)
    elif raw_task is not None and isinstance(raw_task, str) and raw_task.startswith("libero-"):
        parsed_suite, parsed_idx, _ = parse_libero_task_id(raw_task)
        if suite != parsed_suite:
            raise ValueError(f"--suite {suite!r} conflicts with task {raw_task!r} ({parsed_suite!r})")
        if task_index is not None and int(task_index) != parsed_idx:
            raise ValueError(f"--task-index {task_index!r} conflicts with task {raw_task!r} ({parsed_idx})")


def unit_cli_args(
    unit: dict[str, Any] | None = None,
    *,
    task_dir: Path | str | None = None,
    task_id: str | None = None,
    task: str | None = None,
    suite: str | None = None,
    task_index: int | None = None,
    init_state_index: int | None = None,
    max_steps: int | None = None,
    settle_steps: int | None = None,
    seed: int | None = None,
) -> list[str]:
    """Translate a unit dict or explicit addressing kwargs into CLI arguments for ``libero/server.py``."""
    if unit is not None:
        if not isinstance(unit, dict):
            raise TypeError(f"unit must be a mapping, got {type(unit).__name__}")
        task_dir = task_dir if task_dir is not None else unit.get("task_dir")
        task_id = task_id if task_id is not None else (unit.get("task_id") or unit.get("id"))
        task = task if task is not None else unit.get("task")
        suite = suite if suite is not None else unit.get("suite")
        task_index = task_index if task_index is not None else unit.get("task_index")
        init_state_index = init_state_index if init_state_index is not None else unit.get("init_state_index")
        max_steps = max_steps if max_steps is not None else unit.get("max_steps")
        settle_steps = settle_steps if settle_steps is not None else unit.get("settle_steps")
        seed = seed if seed is not None else unit.get("seed")

    if suite == "default":
        suite = None

    cli: list[str] = []
    chosen_task = task if task is not None else task_id

    if task_dir is not None:
        cli.extend(["--task-dir", str(Path(task_dir).expanduser().resolve())])
        if chosen_task is not None and str(chosen_task).strip():
            cli.extend(["--task", str(chosen_task).strip()])
    elif suite is not None and (
        task_index is not None
        or (chosen_task is not None and not is_shorthand_task_id(str(chosen_task)))
    ):
        cli.extend(["--suite", str(suite)])
        if task_index is not None:
            cli.extend(["--task-index", str(int(task_index))])
            if chosen_task is not None and str(chosen_task).strip():
                cli.extend(["--task", str(chosen_task).strip()])
        else:
            cli.extend(["--task", str(chosen_task).strip()])
    elif chosen_task is not None and str(chosen_task).strip():
        task_str = str(chosen_task).strip()
        parsed_suite, _, _ = parse_libero_task_id(task_str)
        if suite is not None and suite != parsed_suite:
            raise ValueError(f"suite {suite!r} conflicts with task_id {task_str!r} ({parsed_suite!r})")
        cli.extend(["--task", task_str])
    else:
        raise ValueError("LIBERO unit requires task_dir, task_id/task, or (suite, task_index)")

    if init_state_index is not None:
        cli.extend(["--init-state-index", str(int(init_state_index))])
    if settle_steps is not None:
        cli.extend(["--settle-steps", str(int(settle_steps))])
    if max_steps is not None:
        cli.extend(["--max-steps", str(int(max_steps))])
    if seed is not None:
        cli.extend(["--seed", str(int(seed))])
    return cli


def server_args(
    args: Any,
    *,
    output: Path | str,
    run_id: str,
    host: str | None = None,
    port: int | None = None,
) -> list[str]:
    """Assemble full CLI arguments for ``python -m pi_rua.envs.adapters.libero.server``."""
    resolved_host = host or getattr(args, "host", None) or "127.0.0.1"
    resolved_port = port or getattr(args, "port", None) or DEFAULT_PORT
    seed = int(args.seed) if getattr(args, "seed", None) is not None else 0
    depth = bool(getattr(args, "depth", False))

    cli = unit_cli_args(
        task_dir=getattr(args, "task_dir", None),
        task_id=getattr(args, "task_id", None),
        task=getattr(args, "task", None),
        suite=getattr(args, "suite", None),
        task_index=getattr(args, "task_index", None),
        init_state_index=getattr(args, "init_state_index", None),
        max_steps=getattr(args, "max_steps", None),
        settle_steps=getattr(args, "settle_steps", None),
        seed=seed,
    )
    cli.extend([
        "--run-id",
        str(run_id),
        "--output-dir",
        str(Path(output) / "environment"),
        "--host",
        str(resolved_host),
        "--port",
        str(int(resolved_port)),
        "--depth" if depth else "--no-depth",
    ])

    cal_off = getattr(args, "camera_calibration", None) is False or getattr(args, "calibration", None) is False
    ext_off = getattr(args, "camera_extrinsics", None) is False or getattr(args, "extrinsics", None) is False
    if cal_off:
        cli.append("--no-camera-calibration")
    if ext_off:
        cli.append("--no-camera-extrinsics")

    cameras = getattr(args, "cameras", None)
    if cameras:
        cli.extend(["--cameras", *[str(c) for c in cameras]])

    sensors = extract_sensor_flags(args)
    image_size = sensors.image_size
    cam_width = getattr(args, "camera_width", None)
    cam_height = getattr(args, "camera_height", None)
    strict_check = sensors.strict_image_size_check
    if strict_check and image_size is not None:
        if (cam_width is not None and int(cam_width) != int(image_size)) or (
            cam_height is not None and int(cam_height) != int(image_size)
        ):
            eff_w = int(cam_width) if cam_width is not None else int(image_size)
            eff_h = int(cam_height) if cam_height is not None else int(image_size)
            raise ValueError(
                f"camera_width/camera_height ({eff_w}x{eff_h}) conflict with "
                f"image_size {int(image_size)} under strict_image_size_check"
            )
    if image_size is not None:
        cli.extend(["--image-size", str(int(image_size))])
    if cam_width is not None:
        cli.extend(["--camera-width", str(int(cam_width))])
    if cam_height is not None:
        cli.extend(["--camera-height", str(int(cam_height))])
    if strict_check:
        cli.append("--strict-image-size-check")

    convention = getattr(args, "convention", None)
    if convention is not None:
        cli.extend(["--convention", str(convention)])

    return cli


def external_data(args: Any) -> dict[str, Any]:
    return {"suites": list(SUITES)}


def prepare_libero_assets(context: Any) -> None:
    """Fetch pinned LIBERO MuJoCo XML/mesh assets and write isolated LIBERO_CONFIG_PATH/config.yaml."""
    settings = context.recipe.settings
    assets = context.step(
        "libero-assets",
        lambda: context.snapshot(
            settings["asset_repository"],
            settings["asset_revision"],
            context.root / "libero-assets",
        ),
    )
    script = """import importlib.metadata, os, sys
from pathlib import Path
import yaml
root = Path(importlib.metadata.distribution('hf-libero').locate_file('libero/libero'))
assets = Path(sys.argv[1])
link = root / 'assets'
if not link.exists():
    link.symlink_to(assets, target_is_directory=True)
config = Path(os.environ['LIBERO_CONFIG_PATH'])
config.mkdir(parents=True, exist_ok=True)
(config / 'config.yaml').write_text(yaml.safe_dump(dict(
    benchmark_root=str(root),
    bddl_files=str(root / 'bddl_files'),
    init_states=str(root / 'init_files'),
    datasets=str(root / '../datasets'),
    assets=str(link),
)))
"""
    context.step("libero-config", lambda: context.command([str(context.python), "-c", script, assets]))


def prepare(context: Any) -> None:
    settings = context.recipe.settings
    if settings.get("torch"):
        context.step(
            "torch",
            lambda: context.pip(
                *settings["torch"],
                options=["--index-url", settings["torch_index"]] if settings.get("torch_index") else (),
            ),
        )
    if settings.get("packages"):
        context.step("dependencies", lambda: context.pip(*settings["packages"]))
    context.data.update(suites=list(SUITES))
    context.environment.update(
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        LIBERO_CONFIG_PATH=str(context.root / "libero-config"),
    )
    prepare_libero_assets(context)


def verify_assets(runtime: Any) -> dict[str, Any]:
    """Verify LIBERO_CONFIG_PATH/config.yaml exists for the prepared or external runtime."""
    rt_env = getattr(runtime, "environment", None) or {}
    rt_data = getattr(runtime, "data", None) or {}
    cfg_dir = rt_env.get("LIBERO_CONFIG_PATH") or os.environ.get("LIBERO_CONFIG_PATH")
    if not cfg_dir:
        rt_root = getattr(runtime, "root", None)
        if rt_root is not None:
            rt_root_p = Path(rt_root)
            managed = (rt_root_p / "runtime.json").is_file() or bool(rt_data.get("suites"))
            if managed or (rt_root_p / "libero-config").exists():
                cfg_dir = str(rt_root_p / "libero-config")
    if not cfg_dir:
        return {
            "recipe_name": "libero-native",
            "assets_ok": True,
            "checks": [],
            "note": "auto_config_on_launch",
        }
    cfg_file = Path(cfg_dir).expanduser().resolve() / "config.yaml"
    if not cfg_file.is_file():
        raise FileNotFoundError(
            f"Missing LIBERO config.yaml at {cfg_file}; run './exp env install libero' or configure LIBERO_CONFIG_PATH"
        )
    return {
        "recipe_name": "libero-native",
        "libero_config": str(cfg_file),
        "assets_ok": True,
        "checks": [{"libero_config": str(cfg_file), "ok": True}],
    }


def verify(runtime: Any) -> dict[str, Any]:
    require_harness = not bool(runtime.data.get("base_venv_only", False))
    settings = recipe(None).settings
    info = check_python(
        runtime.python,
        settings.get("imports", ["mujoco", "robosuite", "libero", "bddl", "yaml", "scipy"]),
        environment=runtime.environment,
        require_harness=require_harness,
    )
    probe = query_python(
        runtime.python,
        "import json; from importlib.metadata import version; print(json.dumps({'robosuite': version('robosuite')}))",
        environment=runtime.environment,
    )
    if probe.get("robosuite") != "1.4.0":
        raise ValueError(
            f"libero requires robosuite==1.4.0 in its isolated base venv; found {probe.get('robosuite')!r}"
        )
    info["robosuite_version"] = probe["robosuite"]
    info.update(verify_assets(runtime))
    return info


def doctor_task(runtime: Any) -> dict[str, Any]:
    return {"task": "libero-goal-7"}


def plan(args: Any, runtime: Any, output: Path, run_id: str) -> LaunchPlan:
    port = getattr(args, "port", None) or DEFAULT_PORT
    host = getattr(args, "host", None) or "127.0.0.1"
    resolved_connect_host = connect_host(host)

    cli = server_args(args, output=output, run_id=run_id, host=host, port=port)
    command = (runtime.python, "-m", SERVER_MODULE, *cli)

    expected: dict[str, Any] = {
        "integration": "libero",
        "episode_id": run_id,
    }
    task_dir = getattr(args, "task_dir", None)
    raw_task = getattr(args, "task", None) or getattr(args, "task_id", None)
    explicit_suite = getattr(args, "suite", None)

    if task_dir is not None:
        pinned = parse_pinned_task_dir(task_dir)
        expected["metadata.task_id"] = str(raw_task) if raw_task is not None else pinned["task_id"]
        expected["metadata.suite"] = pinned["suite"]
        expected["metadata.task_sha256"] = pinned["task_sha256"]
    elif raw_task is not None and isinstance(raw_task, str) and is_shorthand_task_id(raw_task):
        parsed_suite, _, _ = parse_libero_task_id(raw_task)
        expected["metadata.task_id"] = raw_task
        expected["metadata.suite"] = parsed_suite
    else:
        if raw_task is not None:
            expected["metadata.task_id"] = str(raw_task)
        elif getattr(args, "task_index", None) is not None:
            expected["metadata.task_id"] = str(int(args.task_index))
        if explicit_suite is not None:
            expected["metadata.suite"] = str(explicit_suite)

    return LaunchPlan(
        command,
        f"http://{resolved_connect_host}:{port}",
        expected,
        env_vars(runtime),
        output,
    )
