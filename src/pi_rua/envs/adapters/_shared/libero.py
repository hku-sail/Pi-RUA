"""Shared LIBERO-family adapter, server preparation, and deployment factory.

Provides the single authoritative implementation used by ``libero``, ``libero_plus``,
and ``libero_pro`` with zero cross-adapter imports.
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from pi_rua.core.contracts import (
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from pi_rua.embodied.perception.calibration import PIXEL_COORDINATES_INTEGER_CENTERS
from pi_rua.envs.adapters._shared.camera import apply_calibration_policy
from pi_rua.envs.adapters._shared.deployment_helpers import (
    connect_host,
    default_port_for,
    extract_sensor_flags,
    validate_calibration_depth_coupling,
    validate_nonneg_int,
    validate_positive_int,
)
from pi_rua.envs.adapters.gripper import GripperOptions
from pi_rua.envs.adapters.simulation import server_parser, source_root
from pi_rua.envs.deployment.config import LaunchPlan, Recipe
from pi_rua.envs.deployment.runtime import check_python, query_python, read_runtime
from pi_rua.envs.services.environment.snapshots import CameraFrame, CapturedObservation

CAMERAS: tuple[str, ...] = ("agentview", "robot0_eye_in_hand")
LIBERO_PLUS_REVISION = "4976dc30028e805ff8094b55501d532c48fec182"
BUDGETS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def _create_osc_binding(native: Any, kind: str) -> Any:
    from pi_rua.envs.adapters._shared.robosuite_osc import OSC

    return OSC(native, kind)


def observation_frames(
    obs: Any,
    sim: Any,
    names: Any,
    *,
    depth_enabled: bool,
    convention: str,
    distorted_agentview: bool = False,
) -> dict[str, CameraFrame]:
    """Keep upstream corruptions; emit integer_pixel_centers K (-0.5 px offset) and T."""
    from robosuite.utils.camera_utils import (  # type: ignore[import-not-found]
        get_camera_extrinsic_matrix,
        get_camera_intrinsic_matrix,
        get_real_depth_map,
    )

    frames: dict[str, CameraFrame] = {}
    for name in names:
        # robosuite's OpenGL images are bottom-up; OpenCV images are already upright.
        stride = -1 if convention == "opengl" else 1
        rgb = np.asarray(obs[name + "_image"])[::stride].copy()
        height, width = rgb.shape[:2]
        distorted = name == "agentview" and distorted_agentview
        if distorted:
            intrinsic: np.ndarray | None = None
            transform: np.ndarray | None = None
            cal_meta: dict[str, Any] = {"status": "unavailable", "reason": "distorted_camera"}
        else:
            intrinsic = np.asarray(get_camera_intrinsic_matrix(sim, name, height, width), dtype=np.float64).copy()
            # robosuite 1.4.0 returns cx=W/2, cy=H/2; shift by -0.5 to integer_pixel_centers.
            intrinsic[0, 2] -= 0.5
            intrinsic[1, 2] -= 0.5
            transform = np.asarray(get_camera_extrinsic_matrix(sim, name), dtype=np.float64)
            cal_meta = {
                "status": "calibrated",
                "pixel_coordinates": PIXEL_COORDINATES_INTEGER_CENTERS,
                "source": "robosuite_camera_utils",
            }
        depth = None
        if depth_enabled and not distorted:
            depth = get_real_depth_map(
                sim,
                np.asarray(obs[name + "_depth"]).reshape(height, width),
            )[::stride].copy()
        frames[name] = CameraFrame(rgb, depth, intrinsic, transform, cal_meta)
    return frames


class LiberoAdapter:
    """Shared native EnvironmentBackend for LIBERO, LIBERO-Plus, and LIBERO-PRO."""

    def __init__(
        self,
        env: Any,
        obs: Any,
        *,
        episode_id: str,
        instruction: str,
        metadata: dict[str, Any],
        max_steps: int,
        depth_enabled: bool,
        convention: str,
        cameras: Any = None,
        calibration_enabled: bool = True,
        extrinsics_enabled: bool = True,
    ) -> None:
        validate_calibration_depth_coupling(
            depth=bool(depth_enabled),
            camera_calibration=bool(calibration_enabled),
            camera_extrinsics=bool(extrinsics_enabled),
        )
        self.calibration_enabled = bool(calibration_enabled)
        self.extrinsics_enabled = bool(calibration_enabled and extrinsics_enabled)
        self.env, self.obs = env, obs
        self.episode_id, self.instruction, self.metadata = episode_id, instruction, metadata
        self.max_steps, self.depth_enabled, self.convention = max_steps, depth_enabled, convention
        selected = CAMERAS if cameras is None else tuple(cameras)
        if not selected or len(selected) != len(set(selected)) or set(selected) - set(CAMERAS):
            raise ValueError(f"Select unique LIBERO cameras from {CAMERAS}, got {selected!r}")
        self.cameras = selected
        noise = getattr(env, "noise", 0)
        # Zoom/glass corruptions move pixels without changing the native camera.
        self.distorted_agentview = 20 < noise <= 30 or noise > 40
        native = SimpleNamespace(
            env=env,
            action_spec=SimpleNamespace(dim=7),
            mj_model_data=lambda: (env.sim.model._model, env.sim.data._data),
        )
        self.binding = _create_osc_binding(native, "libero")
        self.commands = {"arm": 1.0}
        self.steps, self.success, self.ended, self.closed = 0, False, False, False
        self.outcome: dict[str, Any] | None = None
        cam_descs = [
            CameraDescription(
                name=name,
                role="wrist" if name == "robot0_eye_in_hand" else "scene",
                has_depth=depth_enabled and not (name == "agentview" and self.distorted_agentview),
                has_calibration=self.extrinsics_enabled and not (name == "agentview" and self.distorted_agentview),
            )
            for name in self.cameras
        ]
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name="arm",
                    control_frame="panda_fingerpad_midpoint",
                    rotation_radius_m=0.15,
                    grasp_site_description="Midpoint of the Panda finger pads; opening is normalized 0 closed, 1 open.",
                    control=ArmControlCapabilities(commands=["pose"], rotation="full", rotation_reference="measured"),
                )
            ],
            cameras=cam_descs,
            control_frequency_hz=20.0,
            max_episode_steps=max_steps,
            metadata={
                "control_constraints": self.binding.constraint,
                "observation_source": "native_libero_wrapper",
                "yaw_enabled": True,
                "distorted_agentview": self.distorted_agentview,
                "depth_enabled": bool(depth_enabled),
                "camera_calibration_enabled": any(c.has_calibration for c in cam_descs),
                "camera_intrinsics_enabled": self.calibration_enabled,
                "camera_extrinsics_enabled": self.extrinsics_enabled,
                **(
                    {"hand_geometry": self.binding.hand_geometry}
                    if getattr(self.binding, "hand_geometry", None)
                    else {}
                ),
            },
        )

    def sample_physics(self) -> dict[str, float] | None:
        """Return MuJoCo simulation clock when available; telemetry falls back safely otherwise."""
        try:
            sim_time = float(self.env.sim.data.time)
        except Exception:
            return None
        return {"t": sim_time}

    def episode_identity(self) -> tuple[str, dict[str, Any]]:
        return self.instruction, self.metadata

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(
            arms=self.binding.read(self.commands),
            state_version=self.steps,
            native_steps=self.steps,
            ended=self.ended,
        )

    def validate_commands(self, commands: Any, mode: str) -> None:
        if mode != "pose":
            raise RequestRejected("Only native-solver pose control is available")
        for command in commands:
            if (
                not isinstance(command, PoseCommand)
                or command.solver != "native"
                or set(command.arms) != {"arm"}
                or not isinstance(command.arms["arm"], ArmCommand)
            ):
                raise RequestRejected("Supply one native-solver pose and opening for arm")
            try:
                self.binding.encode(command.arms)
            except (ValueError, TypeError) as exc:
                raise RequestRejected(str(exc)) from exc

    def step_pose(self, command: Any) -> StepReceipt:
        self.validate_commands([command], "pose")
        if self.ended or self.closed:
            raise RequestRejected("Episode has ended")
        self.obs, _, done, _ = self.env.step(self.binding.encode(command.arms))
        self.steps += 1
        self.commands = {"arm": float(command.arms["arm"].gripper)}
        self.success = bool(self.env.check_success())
        self.ended = bool(done or self.success or self.steps >= self.max_steps)
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    def step_joints(self, command: Any) -> StepReceipt:
        raise RequestRejected("Joint control is unavailable")

    def step_native(self, command: Any) -> StepReceipt:
        raise RequestRejected("Raw action control is unavailable")

    def preview_joints(self, commands: Any) -> Any:
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras: Any = None, *, high_resolution: bool = False) -> CapturedObservation:
        names = list(self.cameras) if cameras is None else cameras
        if not names or len(names) != len(set(names)) or set(names) - set(self.cameras):
            raise RequestRejected("Select unique configured cameras")
        raw_frames = observation_frames(
            self.obs,
            self.env.sim,
            names,
            depth_enabled=self.depth_enabled,
            convention=self.convention,
            distorted_agentview=self.distorted_agentview,
        )
        frames = apply_calibration_policy(
            raw_frames,
            calibration_enabled=self.calibration_enabled,
            extrinsics_enabled=self.extrinsics_enabled,
        )
        state = self.read_state()
        return CapturedObservation(
            self.episode_id,
            self.steps,
            time.time(),
            state.model_dump(mode="json"),
            frames,
            terminated=self.ended,
        )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        if self.outcome is None:
            self.ended = True
            outcome: dict[str, Any] = {
                "task_success": bool(self.success),
                "native_steps": self.steps,
                "reason": reason,
                "benchmark": self.metadata["benchmark"],
                "init_state_index": self.metadata["init_state_index"],
            }
            if not self.success and self.steps >= self.max_steps:
                outcome["native_outcome"] = "budget_exhausted"
            self.outcome = outcome
        return dict(self.outcome)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.env.close()


class LiberoFamilyOptions(GripperOptions):
    suite: str | None = None
    init_state_index: int = 0
    settle_steps: int = 10
    max_steps: int | None = None


@dataclass(frozen=True, slots=True)
class LiberoFamilyConfig:
    """Declarative specification for a LIBERO-family deployment adapter."""

    integration: str
    package: str
    recipe_resource: str
    server_module: str
    revision: str
    suites: tuple[str, ...]
    default_port: int
    default_suite: str = "libero_spatial"
    default_task: str = "0"
    required_suites: tuple[str, ...] = ()


def add_libero_family_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register LIBERO-family suite and episode-budget arguments without colliding on existing parsers."""
    actions = getattr(parser, "_option_string_actions", {})
    if "--suite" not in actions:
        parser.add_argument("--suite", help="LIBERO-family benchmark suite name")
    if "--init-state-index" not in actions:
        parser.add_argument("--init-state-index", type=int, default=0)
    if "--settle-steps" not in actions:
        parser.add_argument("--settle-steps", type=int, default=10)
    if "--max-steps" not in actions:
        parser.add_argument("--max-steps", type=int, default=None)


def validate_libero_family_cli(args: Any, *, integration: str, suites: tuple[str, ...]) -> None:
    """Validate LIBERO-family CLI args on both --deploy local and external --env-url sessions."""
    suite = getattr(args, "suite", None)
    if suite is not None and suite not in suites:
        raise ValueError(f"Unsupported {integration} suite {suite!r}; expected one of {suites}")
    validate_nonneg_int(getattr(args, "init_state_index", 0), "--init-state-index")
    validate_positive_int(getattr(args, "settle_steps", 10), "--settle-steps")
    validate_positive_int(getattr(args, "max_steps", None), "--max-steps")


def _validate_family_args(cfg: LiberoFamilyConfig, args: Any) -> None:
    if getattr(args, "assets_dir", None):
        raise ValueError(f"{cfg.integration} does not accept --assets-dir; assets live in the pinned checkout")
    if getattr(args, "layout", None):
        raise ValueError(
            f"{cfg.integration} initial states are selected via --suite and --init-state-index, not --layout"
        )
    if getattr(args, "runtime_profile", None):
        raise ValueError(f"{cfg.integration} does not use --runtime-profile")
    if getattr(args, "camera_calibration", None) is False or getattr(args, "camera_extrinsics", None) is False:
        raise ValueError(f"{cfg.integration} does not support disabling camera calibration/extrinsics")

    cameras = getattr(args, "cameras", None)
    if cameras is not None:
        cam_list = list(cameras)
        if not cam_list or len(cam_list) != len(set(cam_list)) or set(cam_list) - set(CAMERAS):
            raise ValueError(f"{cfg.integration} --cameras must be a unique non-empty subset of {CAMERAS}")

    if getattr(args, "command", None) == "setup":
        return

    task = getattr(args, "task", None)
    if not task and task != 0:
        raise ValueError(f"{cfg.integration} local deployment requires --task")
    suite = getattr(args, "suite", None)
    if not suite:
        raise ValueError(
            f"{cfg.integration} local deployment requires --suite (choices: {', '.join(cfg.suites)})"
        )
    validate_libero_family_cli(args, integration=cfg.integration, suites=cfg.suites)
    validate_nonneg_int(getattr(args, "seed", None), "--seed")


def _resolve_family_external_data(cfg: LiberoFamilyConfig, args: Any, recipe_fn: Any) -> dict[str, Any]:
    raw_root = getattr(args, "native_root", None)
    if raw_root:
        return {"native_root": str(Path(raw_root).expanduser().resolve())}
    try:
        prepared = read_runtime(args, recipe_fn(args))
        if prepared.data.get("native_root"):
            return {"native_root": str(Path(prepared.data["native_root"]).expanduser().resolve())}
    except ValueError:
        pass
    raise ValueError(
        f"External {cfg.integration} runtime requires --native-root "
        f"(or prepare once via './exp env install {cfg.integration}')"
    )


def _prepare_family_runtime(cfg: LiberoFamilyConfig, context: Any) -> None:
    settings = context.recipe.settings
    source = Path(
        context.step(
            "source",
            lambda: context.git(settings["repository"], settings["revision"], context.root / "source"),
        )
    )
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
    context.data.update(native_root=str(source), revision=cfg.revision, suites=list(cfg.suites))
    context.environment.update(
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
    )


def _verify_family_assets(cfg: LiberoFamilyConfig, runtime: Any) -> dict[str, Any]:
    raw_native = runtime.data.get("native_root")
    if not raw_native:
        raise ValueError(
            f"{cfg.integration} runtime is missing native_root; run './exp env install {cfg.integration}' "
            "or pass --native-root"
        )
    native_root = Path(raw_native).expanduser().resolve()
    if not native_root.is_dir():
        raise FileNotFoundError(f"{cfg.integration} native_root does not exist: {native_root}")
    libero_root = native_root / "libero" / "libero"
    for sub in ("bddl_files", "init_files", "assets"):
        if not (libero_root / sub).is_dir():
            raise FileNotFoundError(f"Missing {cfg.integration} directory: {libero_root / sub}")
    if not (native_root / ".git").exists():
        raise ValueError(
            f"{cfg.integration} native_root must be a git checkout pinned to {cfg.revision}: {native_root}"
        )
    head = subprocess.check_output(["git", "-C", str(native_root), "rev-parse", "HEAD"], text=True).strip()
    if head != cfg.revision:
        raise ValueError(f"{cfg.integration} checkout must be at {cfg.revision}; found {head}")
    dirty = subprocess.check_output(
        ["git", "-C", str(native_root), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    )
    if dirty:
        raise ValueError(f"{cfg.integration} checkout has tracked modifications")
    for suite_name in cfg.required_suites:
        bddl_dir = libero_root / "bddl_files" / suite_name
        init_dir = libero_root / "init_files" / suite_name
        if not bddl_dir.is_dir():
            raise FileNotFoundError(
                f"Missing {cfg.integration} required suite BDDL directory: {bddl_dir}. "
                f"Generate the perturbed suite assets in {native_root} before running {cfg.integration}."
            )
        if not init_dir.is_dir():
            raise FileNotFoundError(
                f"Missing {cfg.integration} required suite init_files directory: {init_dir}. "
                f"Generate the perturbed suite assets in {native_root} before running {cfg.integration}."
            )
    return {"native_root": str(native_root), "revision": cfg.revision, "assets_ok": True}


def _verify_family_runtime(cfg: LiberoFamilyConfig, runtime: Any, recipe_fn: Any) -> dict[str, Any]:
    require_harness = not bool(runtime.data.get("base_venv_only", False))
    settings = recipe_fn(None).settings
    info = check_python(
        runtime.python,
        settings.get("imports", ["mujoco", "robosuite", "bddl", "yaml", "h5py"]),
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
            f"{cfg.integration} requires robosuite==1.4.0 in its isolated base venv; found {probe.get('robosuite')!r}"
        )
    info["robosuite_version"] = probe["robosuite"]
    info.update(_verify_family_assets(cfg, runtime))
    return info


def _plan_family_launch(
    cfg: LiberoFamilyConfig,
    args: Any,
    runtime: Any,
    output: Path,
    run_id: str,
) -> LaunchPlan:
    native_root = Path(runtime.data["native_root"]).expanduser().resolve()
    suite = getattr(args, "suite", None)
    if not suite or suite not in cfg.suites:
        raise ValueError(f"Unsupported {cfg.integration} suite {suite!r}; expected one of {cfg.suites}")
    init_raw = getattr(args, "init_state_index", None)
    init_idx = 0 if init_raw is None else int(init_raw)
    settle_raw = getattr(args, "settle_steps", None)
    settle_steps = 10 if settle_raw is None else int(settle_raw)
    max_steps = getattr(args, "max_steps", None)
    seed = int(args.seed) if getattr(args, "seed", None) is not None else 0
    port = getattr(args, "port", None) or cfg.default_port
    host = getattr(args, "host", "127.0.0.1") or "127.0.0.1"
    sensors = extract_sensor_flags(args)

    command = [
        runtime.python,
        "-m",
        cfg.server_module,
        "--native-root",
        str(native_root),
        "--suite",
        str(suite),
        "--task",
        str(args.task),
        "--run-id",
        run_id,
        "--output-dir",
        str(output / "environment"),
        "--init-state-index",
        str(init_idx),
        "--settle-steps",
        str(settle_steps),
        "--seed",
        str(seed),
        "--host",
        host,
        "--port",
        str(port),
        "--depth" if sensors.depth else "--no-depth",
    ]
    if max_steps is not None:
        command.extend(["--max-steps", str(int(max_steps))])
    cameras = getattr(args, "cameras", None)
    if cameras:
        command.extend(["--cameras", *[str(c) for c in cameras]])
    if sensors.image_size is not None:
        command.extend(["--image-size", str(sensors.image_size)])
    if sensors.strict_image_size_check:
        command.append("--strict-image-size-check")

    launch_env = dict(runtime.environment)
    launch_env.setdefault("PYTHONHASHSEED", "0")
    return LaunchPlan(
        tuple(command),
        f"http://{connect_host(host)}:{port}",
        {
            "integration": cfg.integration,
            "episode_id": run_id,
            "metadata.task_id": str(args.task),
            "metadata.suite": str(suite),
            "metadata.native_revision": cfg.revision,
        },
        launch_env,
        output,
    )


def make_libero_family_deployment(
    *,
    integration: str,
    package: str,
    recipe_resource: str,
    server_module: str,
    revision: str,
    suites: tuple[str, ...],
    default_port: int,
    default_suite: str = "libero_spatial",
    default_task: str = "0",
    required_suites: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build the complete deployment adapter namespace shared by LIBERO-Plus and LIBERO-PRO."""
    cfg = LiberoFamilyConfig(
        integration=integration,
        package=package,
        recipe_resource=recipe_resource,
        server_module=server_module,
        revision=revision,
        suites=tuple(suites),
        default_port=default_port,
        default_suite=default_suite,
        default_task=default_task,
        required_suites=tuple(required_suites),
    )

    def recipe(_args: Any = None) -> Recipe:
        return Recipe.load(cfg.package, cfg.recipe_resource)

    def add_cli_args(parser: argparse.ArgumentParser) -> None:
        add_libero_family_cli_args(parser)

    def validate(args: Any) -> None:
        _validate_family_args(cfg, args)

    def external_data(args: Any) -> dict[str, Any]:
        return _resolve_family_external_data(cfg, args, recipe)

    def prepare(context: Any) -> None:
        _prepare_family_runtime(cfg, context)

    def verify_assets(runtime: Any) -> dict[str, Any]:
        return _verify_family_assets(cfg, runtime)

    def verify(runtime: Any) -> dict[str, Any]:
        return _verify_family_runtime(cfg, runtime, recipe)

    def doctor_task(_runtime: Any) -> dict[str, Any]:
        return {
            "task": cfg.default_task,
            "suite": cfg.default_suite,
            "init_state_index": 0,
            "settle_steps": 10,
        }

    def plan(args: Any, runtime: Any, output: Path, run_id: str) -> LaunchPlan:
        return _plan_family_launch(cfg, args, runtime, output, run_id)

    return {
        "recipe": recipe,
        "add_cli_args": add_cli_args,
        "validate": validate,
        "external_data": external_data,
        "prepare": prepare,
        "verify_assets": verify_assets,
        "verify": verify,
        "doctor_task": doctor_task,
        "plan": plan,
    }


def family_parser(
    *,
    suites: tuple[str, ...] = tuple(BUDGETS),
    description: str | None = None,
    port: int | None = None,
) -> argparse.ArgumentParser:
    resolved_port = default_port_for("libero_plus") if port is None else port
    p = server_parser(description or "LIBERO-family server", resolved_port)
    p.add_argument("--suite", choices=suites, required=True)
    p.add_argument("--init-state-index", type=int, default=0)
    p.add_argument("--settle-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int)
    return p


def prepare_libero_family(
    args: Any,
    *,
    benchmark_name: str = "libero_plus",
    revision: str = LIBERO_PLUS_REVISION,
) -> LiberoAdapter:
    """Prepare one LIBERO-Plus or LIBERO-PRO episode with isolated config and pinned source."""
    import yaml

    if (
        args.seed < 0
        or args.init_state_index < 0
        or args.settle_steps < 1
        or (args.max_steps is not None and args.max_steps < 1)
    ):
        raise ValueError("Seed/index must be nonnegative; step budgets must be positive")
    image_size = getattr(args, "image_size", 256)
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
        raise ValueError("--image-size must be a positive integer")
    root = source_root(args.native_root, revision)
    config = args.output_dir.expanduser().resolve() / "libero-config"
    config.mkdir(parents=True, exist_ok=True)
    native = root / "libero/libero"
    (config / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "benchmark_root": str(native),
                "bddl_files": str(native / "bddl_files"),
                "init_states": str(native / "init_files"),
                "assets": str(native / "assets"),
                "datasets": str(root / "datasets"),
            }
        )
    )
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    from importlib.metadata import version

    from libero.libero import benchmark  # type: ignore[import-not-found]
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
    from robosuite import macros  # type: ignore[import-not-found]

    selected_cameras = tuple(args.cameras) if getattr(args, "cameras", None) else CAMERAS
    if (
        not selected_cameras
        or len(selected_cameras) != len(set(selected_cameras))
        or set(selected_cameras) - set(CAMERAS)
    ):
        raise ValueError(f"--cameras must be a unique non-empty subset of {CAMERAS}")
    bench_file = getattr(benchmark, "__file__", None)
    if not bench_file or not Path(bench_file).resolve().is_relative_to(root):
        raise ValueError("A different LIBERO package is already imported; use a fresh service process")
    if version("robosuite") != "1.4.0":
        raise ValueError("Use robosuite==1.4.0 in the native service environment")
    if macros.IMAGE_CONVENTION not in {"opengl", "opencv"}:
        raise ValueError("Unsupported robosuite image convention")
    suite = benchmark.get_benchmark_dict()[args.suite](task_order_index=0)
    names = suite.get_task_names()
    index = int(args.task) if args.task.isdecimal() else names.index(args.task)
    if not 0 <= index < len(names):
        raise ValueError("Task index is outside the selected suite")
    task = suite.get_task(index)
    states = suite.get_task_init_states(index)
    if args.init_state_index >= len(states):
        raise ValueError("Initial-state index is outside the official task's states; no modulo wrapping")
    base_suite = next((name for name in BUDGETS if args.suite == name or args.suite.startswith(name + "_")), None)
    if base_suite is None and args.max_steps is None:
        raise ValueError("Supply --max-steps for a suite without a declared default")
    max_steps = args.max_steps or (BUDGETS[base_suite] if base_suite is not None else 0)
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(index),
        camera_names=list(selected_cameras),
        camera_heights=image_size,
        camera_widths=image_size,
        camera_depths=args.depth,
        horizon=max_steps + args.settle_steps,
        ignore_done=True,
    )
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        env.seed(args.seed)
        obs = env.reset()
        env.set_init_state(states[args.init_state_index])
        for _ in range(args.settle_steps):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if env.check_success():
            raise ValueError("Task is already successful after settling; reject this initial state")
        instruction = str(getattr(env, "language_instruction", "") or "").strip() or task.language
        metadata: dict[str, Any] = {
            "benchmark": benchmark_name,
            "native_revision": revision,
            "suite": args.suite,
            "task_id": str(args.task),
            "task_name": task.name,
            "task_index": index,
            "init_state_index": args.init_state_index,
            "seed": args.seed,
            "settle_steps": args.settle_steps,
            "max_steps": max_steps,
            "image_size": image_size,
            "strict_image_size_check": bool(getattr(args, "strict_image_size_check", False)),
            "cameras": list(selected_cameras),
            "evaluation_profile": "direct-rgbd" if args.depth else "direct-rgb",
        }
        if instruction != task.language:
            metadata["task_filename_language"] = task.language
        return LiberoAdapter(
            env,
            obs,
            episode_id=args.run_id,
            instruction=instruction,
            metadata=metadata,
            max_steps=max_steps,
            depth_enabled=args.depth,
            convention=macros.IMAGE_CONVENTION,
            cameras=selected_cameras,
        )
    except BaseException:
        env.close()
        raise


__all__ = [
    "BUDGETS",
    "CAMERAS",
    "LIBERO_PLUS_REVISION",
    "LiberoAdapter",
    "LiberoFamilyConfig",
    "LiberoFamilyOptions",
    "_create_osc_binding",
    "add_libero_family_cli_args",
    "family_parser",
    "make_libero_family_deployment",
    "observation_frames",
    "prepare_libero_family",
    "validate_libero_family_cli",
]
