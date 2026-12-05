"""Local deployment adapter for native single-process RoboCasa kitchen manipulation.

Planner-side safe: never imports robouse, scipy, mujoco, robosuite, or robocasa.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

from pi_rua.envs.adapters._shared.deployment_helpers import (
    connect_host,
    default_port_for,
    extract_sensor_flags,
    validate_calibration_depth_coupling,
)
from pi_rua.envs.adapters.gripper import GripperOptions
from pi_rua.envs.deployment.config import LaunchPlan, Recipe
from pi_rua.envs.deployment.runtime import check_python, query_python

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
VALID_CONTROL_MODES = ("full_6dof", "translation_only")
DEFAULT_PORT = default_port_for("robocasa")
DEFAULT_IMAGE_SIZE = 320
DEFAULT_SETTLE_STEPS = 60
FINISH_SETTLE_STEPS = 10


class RoboCasaOptions(GripperOptions):
    task_id: str | None = None
    env_name: str | None = None
    layout_id: int | None = None
    style_id: int | None = None
    seed: int | None = None
    control_mode: Literal["full_6dof", "translation_only"] = "full_6dof"
    max_steps: int | None = None
    settle_steps: int = DEFAULT_SETTLE_STEPS
    finish_settle_steps: int = FINISH_SETTLE_STEPS
    cameras: list[str] | None = None
    depth: bool = False
    calibration: bool = True
    extrinsics: bool = True
    camera_width: int = DEFAULT_IMAGE_SIZE
    camera_height: int = DEFAULT_IMAGE_SIZE
    convention: str = "opencv"


def add_robocasa_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register RoboCasa-specific CLI arguments without colliding on existing parsers."""
    actions = getattr(parser, "_option_string_actions", {})
    if "--env-name" not in actions:
        parser.add_argument("--env-name", default=None, help="Explicit RoboCasa environment class name")
    if "--layout-id" not in actions:
        parser.add_argument("--layout-id", type=int, default=None, help="RoboCasa kitchen layout ID")
    if "--style-id" not in actions:
        parser.add_argument("--style-id", type=int, default=None, help="RoboCasa kitchen style ID")
    if "--control-mode" not in actions:
        parser.add_argument("--control-mode", choices=VALID_CONTROL_MODES, default="full_6dof")
    if "--max-steps" not in actions:
        parser.add_argument("--max-steps", type=int, default=None)
    if "--settle-steps" not in actions:
        parser.add_argument("--settle-steps", type=int, default=DEFAULT_SETTLE_STEPS)
    if "--finish-settle-steps" not in actions:
        parser.add_argument("--finish-settle-steps", type=int, default=FINISH_SETTLE_STEPS)


def validate_robocasa_cli(args: Any) -> None:
    """Validate RoboCasa CLI options on both local deployment and external --env-url sessions."""
    mode = getattr(args, "control_mode", "full_6dof") or "full_6dof"
    if mode not in VALID_CONTROL_MODES:
        raise ValueError(f"--control-mode must be one of {VALID_CONTROL_MODES}, got {mode!r}")
    for field_name in ("layout_id", "style_id", "seed"):
        val = getattr(args, field_name, None)
        if val is not None and (isinstance(val, bool) or int(val) < 0):
            raise ValueError(f"--{field_name.replace('_', '-')} must be a nonnegative integer")
    max_steps = getattr(args, "max_steps", None)
    if max_steps is not None and (isinstance(max_steps, bool) or int(max_steps) < 1):
        raise ValueError("--max-steps must be a positive integer")
    settle = getattr(args, "settle_steps", DEFAULT_SETTLE_STEPS)
    if settle is not None and (isinstance(settle, bool) or int(settle) < 0):
        raise ValueError("--settle-steps must be a nonnegative integer")
    finish_settle = getattr(args, "finish_settle_steps", FINISH_SETTLE_STEPS)
    if finish_settle is not None and (isinstance(finish_settle, bool) or int(finish_settle) < 0):
        raise ValueError("--finish-settle-steps must be a nonnegative integer")
    cam_w = getattr(args, "camera_width", None)
    cam_h = getattr(args, "camera_height", None)
    if cam_w is not None and (isinstance(cam_w, bool) or int(cam_w) < 1):
        raise ValueError("camera_width must be a positive integer")
    if cam_h is not None and (isinstance(cam_h, bool) or int(cam_h) < 1):
        raise ValueError("camera_height must be a positive integer")
    if cam_w is not None and cam_h is not None and int(cam_w) != int(cam_h):
        raise ValueError(f"RoboCasa requires square camera resolution; got {cam_w}x{cam_h}")


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    add_robocasa_cli_args(parser)


def recipe(args=None) -> Recipe:
    return Recipe.load(__package__ or "pi_rua.envs.adapters.robocasa", "recipes/robocasa.toml")


def validate(args: Any) -> None:
    if getattr(args, "assets_dir", None):
        raise ValueError("RoboCasa does not accept --assets-dir; assets live in the prepared RoboCasa runtime")
    if getattr(args, "layout", None):
        raise ValueError("RoboCasa initial states use pinned --task or --layout-id, not --layout")
    if getattr(args, "runtime_profile", None):
        raise ValueError("Native RoboCasa does not use --runtime-profile")
    cal_disabled = (
        getattr(args, "camera_calibration", None) is False
        or getattr(args, "camera_extrinsics", None) is False
        or getattr(args, "calibration", None) is False
        or getattr(args, "extrinsics", None) is False
    )
    validate_calibration_depth_coupling(
        depth=bool(getattr(args, "depth", False)),
        camera_calibration=not cal_disabled,
        camera_extrinsics=not cal_disabled,
    )

    cameras = getattr(args, "cameras", None)
    if cameras is not None:
        cam_list = list(cameras)
        if not cam_list or len(cam_list) != len(set(cam_list)):
            raise ValueError(f"RoboCasa --cameras must be a unique non-empty list, got {cam_list!r}")

    validate_robocasa_cli(args)

    if getattr(args, "command", None) == "setup":
        return

    task = getattr(args, "task", None) or getattr(args, "task_id", None)
    env_name = getattr(args, "env_name", None)
    if not task and not env_name:
        raise ValueError("RoboCasa local deployment requires --task or --env-name")


def external_data(args: Any) -> dict[str, Any]:
    return {"external_runtime": True}


def env_vars(runtime: Any = None) -> dict[str, str]:
    """Return deterministic headless EGL + hash-seed environment variables for RoboCasa."""
    merged = {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }
    if runtime is not None and getattr(runtime, "environment", None):
        merged.update(runtime.environment)
        merged.setdefault("PYTHONHASHSEED", "0")
    return merged


def unit_cli_args(unit: dict[str, Any]) -> list[str]:
    """Build CLI flags for a taskset unit dictionary."""
    cli: list[str] = []
    if unit.get("env_name") is not None:
        cli.extend(["--env-name", str(unit["env_name"])])
    if unit.get("layout_id") is not None:
        cli.extend(["--layout-id", str(int(unit["layout_id"]))])
    if unit.get("style_id") is not None:
        cli.extend(["--style-id", str(int(unit["style_id"]))])
    if unit.get("control_mode") is not None:
        cli.extend(["--control-mode", str(unit["control_mode"])])
    if unit.get("max_steps") is not None:
        cli.extend(["--max-steps", str(int(unit["max_steps"]))])
    if unit.get("settle_steps") is not None:
        cli.extend(["--settle-steps", str(int(unit["settle_steps"]))])
    if unit.get("finish_settle_steps") is not None:
        cli.extend(["--finish-settle-steps", str(int(unit["finish_settle_steps"]))])
    return cli


def server_args(args: Any, *, output: Path, run_id: str) -> list[str]:
    """Build the CLI argument list passed to ``pi_rua.envs.adapters.robocasa.server``."""
    task = getattr(args, "task", None) or getattr(args, "task_id", None)
    env_name = getattr(args, "env_name", None)
    if not task and not env_name:
        raise ValueError("RoboCasa server requires --task or --env-name")

    control_mode = str(getattr(args, "control_mode", "full_6dof") or "full_6dof")
    port = getattr(args, "port", None) or DEFAULT_PORT
    host = getattr(args, "host", "127.0.0.1") or "127.0.0.1"
    depth = bool(getattr(args, "depth", False))
    cameras = list(getattr(args, "cameras", None) or CAMERAS)

    cli: list[str] = []
    if task:
        cli.extend(["--task", str(task)])
    if env_name:
        cli.extend(["--env-name", str(env_name)])
    if getattr(args, "layout_id", None) is not None:
        cli.extend(["--layout-id", str(int(args.layout_id))])
    if getattr(args, "style_id", None) is not None:
        cli.extend(["--style-id", str(int(args.style_id))])
    if getattr(args, "seed", None) is not None:
        cli.extend(["--seed", str(int(args.seed))])

    cli.extend(
        [
            "--control-mode",
            control_mode,
            "--run-id",
            run_id,
            "--output-dir",
            str(output / "environment"),
            "--host",
            host,
            "--port",
            str(port),
            "--cameras",
            *cameras,
            "--depth" if depth else "--no-depth",
        ]
    )

    if getattr(args, "max_steps", None) is not None:
        cli.extend(["--max-steps", str(int(args.max_steps))])
    settle_steps = getattr(args, "settle_steps", None)
    if settle_steps is not None:
        cli.extend(["--settle-steps", str(int(settle_steps))])
    finish_settle = getattr(args, "finish_settle_steps", None)
    if finish_settle is not None:
        cli.extend(["--finish-settle-steps", str(int(finish_settle))])

    cal = getattr(args, "camera_calibration", None)
    if cal is None:
        cal = getattr(args, "calibration", None)
    if cal is False:
        cli.append("--no-camera-calibration")

    ext = getattr(args, "camera_extrinsics", None)
    if ext is None:
        ext = getattr(args, "extrinsics", None)
    if ext is False:
        cli.append("--no-camera-extrinsics")

    sensors = extract_sensor_flags(args)
    image_size = sensors.image_size
    strict_check = sensors.strict_image_size_check
    if image_size is None:
        cam_w = getattr(args, "camera_width", None)
        cam_h = getattr(args, "camera_height", None)
        if cam_w is not None and cam_h is not None and int(cam_w) != int(cam_h):
            raise ValueError(f"RoboCasa requires square camera resolution; got {cam_w}x{cam_h}")
        image_size = int(cam_w if cam_w is not None else (cam_h if cam_h is not None else DEFAULT_IMAGE_SIZE))

    cli.extend(["--image-size", str(int(image_size))])
    if strict_check:
        cli.append("--strict-image-size-check")
    convention = getattr(args, "convention", None)
    if convention is not None:
        cli.extend(["--convention", str(convention)])
    return cli


def prepare(context) -> None:
    settings = context.recipe.settings
    if settings.get("packages"):
        context.step("dependencies", lambda: context.pip(*settings["packages"]))
    source = Path(
        context.step(
            "casa-source",
            lambda: context.git(settings["repository"], settings["revision"], context.root / "robocasa"),
        )
    )
    suite = context.step(
        "suite-source",
        lambda: context.git(settings["suite_repository"], settings["suite_revision"], context.root / "robosuite"),
    )
    context.step("casa-install", lambda: context.pip("-e", suite, "-e", source))
    for asset in settings.get("assets", []):
        context.step(
            "asset-" + asset["name"],
            lambda a=asset: context.download_zip(
                a["url"],
                a["sha256"],
                source / "robocasa/models/assets" / a.get("destination", ""),
                asset_name=a["name"],
            ),
        )
    context.data.update(
        revision=settings["revision"],
        suite_revision=settings["suite_revision"],
    )
    context.environment.update(env_vars())


def verify_assets(runtime) -> dict[str, Any]:
    """Verify RoboCasa 3-pack assets (textures, fixtures, objects) and SHA256 digests."""
    from pi_rua.envs.deployment.setup import file_hash

    recipe_obj = recipe(None)
    settings = recipe_obj.settings
    detail: dict[str, Any] = {"recipe_name": recipe_obj.name, "checks": []}

    casa_root = runtime.root / "robocasa"
    casa_assets_root = casa_root / "robocasa" / "models" / "assets"
    expected_extracted_subdirs = {
        "textures": casa_assets_root / "textures" / "wood",
        "fixtures": casa_assets_root / "fixtures" / "stoves",
        "objects": casa_assets_root / "objects" / "lightwheel",
    }
    is_external = bool((getattr(runtime, "data", None) or {}).get("external_runtime"))
    managed_layout = (runtime.root / "runtime.json").is_file() or (runtime.root / "steps").is_dir()
    if is_external or not casa_root.is_dir():
        if (is_external or not managed_layout) and getattr(runtime, "python", None):
            probe_err: Exception | None = None
            try:
                probe = query_python(
                    runtime.python,
                    (
                        "import json, pathlib, robocasa.models as m; "
                        "root = getattr(m, 'assets_root', None); "
                        "print(json.dumps({'assets_root': str(root) if isinstance(root, (str, pathlib.Path)) else None}))"
                    ),
                    environment=env_vars(runtime),
                )
            except Exception as exc:
                probe = None
                probe_err = exc
            raw_ext_root = probe.get("assets_root") if isinstance(probe, dict) else None
            if isinstance(raw_ext_root, str) and raw_ext_root.strip():
                ext_assets_root = Path(raw_ext_root).expanduser().resolve()
                ext_expected = {
                    "textures": ext_assets_root / "textures" / "wood",
                    "fixtures": ext_assets_root / "fixtures" / "stoves",
                    "objects": ext_assets_root / "objects" / "lightwheel",
                }
                for asset in settings.get("assets", []):
                    name = str(asset.get("name") or "asset")
                    asset_dir = ext_expected.get(name)
                    if asset_dir is None:
                        asset_dir = ext_assets_root / str(asset.get("destination") or name)
                    if not asset_dir.is_dir() or not any(asset_dir.iterdir()):
                        raise FileNotFoundError(
                            f"External RoboCasa asset {name!r} missing or empty at {asset_dir}; "
                            "ensure textures/fixtures/objects assets are downloaded in the external runtime"
                        )
                    detail["checks"].append(
                        {
                            "asset": name,
                            "sha256": asset.get("sha256"),
                            "step_marker_exists": False,
                            "download_exists": False,
                            "extracted_ok": True,
                            "external_assets_dir": str(asset_dir),
                        }
                    )
                detail["external_assets_root"] = str(ext_assets_root)
                return detail
            if is_external:
                reason = f": {probe_err}" if probe_err is not None else " (robocasa.models.assets_root is missing or empty)"
                raise FileNotFoundError(
                    f"External RoboCasa runtime {runtime.python} failed asset verification{reason}"
                )
        raise FileNotFoundError(
            f"Missing RoboCasa source checkout under {casa_root}; "
            "run './exp env install robocasa --force'"
        )
    for asset in settings.get("assets", []):
        name = asset.get("name", "asset")
        digest = asset.get("sha256")
        step_marker = runtime.root / "steps" / f"asset-{name}.json"
        dl_zip = runtime.root / "downloads" / f"{digest}.zip" if digest else None
        marker_ok = step_marker.is_file()
        dl_ok = bool(dl_zip and dl_zip.is_file())
        if dl_ok and digest and dl_zip is not None:
            actual = file_hash(dl_zip)
            if actual != digest:
                raise ValueError(f"Downloaded asset {name!r} SHA256 mismatch at {dl_zip}")
        if not marker_ok:
            raise FileNotFoundError(
                f"Required asset {name!r} for {recipe_obj.name} has not finished extraction under {runtime.root}; "
                "run './exp env install robocasa --force'"
            )
        asset_dir = expected_extracted_subdirs.get(name, casa_assets_root / (asset.get("destination") or name))
        if not asset_dir.is_dir() or not any(asset_dir.iterdir()):
            raise FileNotFoundError(
                f"Extracted RoboCasa asset {name!r} missing or empty at {asset_dir}; "
                "run './exp env install robocasa --force'"
            )
        detail["checks"].append(
            {
                "asset": name,
                "sha256": digest,
                "step_marker_exists": marker_ok,
                "download_exists": dl_ok,
                "extracted_ok": True,
            }
        )
    return detail


def verify(runtime) -> dict[str, Any]:
    require_harness = not bool(runtime.data.get("base_venv_only", False))
    settings = recipe(None).settings
    info = check_python(
        runtime.python,
        settings.get("imports", ["mujoco", "robocasa", "robosuite", "scipy"]),
        environment=env_vars(runtime),
        require_harness=require_harness,
    )
    info.update(verify_assets(runtime))
    return info


def doctor_task(runtime=None) -> dict[str, Any]:
    return {"task": "robocasa-close-drawer-kitchen2"}


def plan(args, runtime, output: Path, run_id: str) -> LaunchPlan:
    port = getattr(args, "port", None) or DEFAULT_PORT
    host = getattr(args, "host", "127.0.0.1") or "127.0.0.1"
    resolved_connect_host = connect_host(host)
    control_mode = str(getattr(args, "control_mode", "full_6dof") or "full_6dof")
    cli = server_args(args, output=output, run_id=run_id)
    command = (
        runtime.python,
        "-m",
        "pi_rua.envs.adapters.robocasa.server",
        *cli,
    )
    task = getattr(args, "task", None) or getattr(args, "task_id", None)
    expected: dict[str, Any] = {
        "integration": "robocasa",
        "episode_id": run_id,
        "metadata.control_mode": control_mode,
    }
    if task:
        expected["metadata.task_id"] = str(task)
    return LaunchPlan(
        command,
        f"http://{resolved_connect_host}:{port}",
        expected,
        env_vars(runtime),
        output,
    )
