"""Serve one native single-process RoboCasa kitchen episode over EnvironmentService."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters.robocasa.adapter import (
    CAMERAS,
    CONTROL_MODES,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SETTLE_STEPS,
    FINISH_SETTLE_STEPS,
    RoboCasaAdapter,
)
from pi_rua.envs.adapters.robocasa.tasks import (
    RoboCasaTaskSpec,
    resolve_ep_meta_paths,
    resolve_task,
)
from pi_rua.envs.adapters.simulation import serve_episode

DEFAULT_PORT = default_port_for("robocasa")
_LIGHTWHEEL_SWAPS = {"mug": "glass_cup", "pan": "saucepan"}
_VALID_CONVENTIONS = ("auto", "opengl", "opencv")


def parser(*, description: str = __doc__ or "", port: int = DEFAULT_PORT) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--task", default=None, help="Pinned RoboCasa task ID or RoboCasa env name")
    p.add_argument("--env-name", default=None, help="Explicit RoboCasa environment class name (e.g. CloseDrawer)")
    p.add_argument("--layout-id", type=int, default=None, help="Kitchen layout ID (for unpinned environments)")
    p.add_argument("--style-id", type=int, default=None, help="Kitchen style ID (for unpinned environments)")
    p.add_argument("--seed", type=int, default=None, help="Random seed")
    p.add_argument("--control-mode", choices=CONTROL_MODES, default="full_6dof")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--settle-steps", type=int, default=DEFAULT_SETTLE_STEPS)
    p.add_argument("--finish-settle-steps", type=int, default=FINISH_SETTLE_STEPS)
    p.add_argument("--convention", choices=_VALID_CONVENTIONS, default="auto")
    p.add_argument("--run-id", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cameras", nargs="+", default=None)
    p.add_argument("--depth", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--camera-calibration", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--camera-extrinsics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument("--strict-image-size-check", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=port)
    return p


def _make_lightwheel_env_class(env_name: str):
    """Wrap a RoboCasa env class so lightwheel-only assets and pinned fixture placements replay cleanly."""
    from robosuite.environments.base import REGISTERED_ENVS  # type: ignore[import-not-found]

    if env_name not in REGISTERED_ENVS:
        raise ValueError(f"Unknown RoboCasa environment {env_name!r}")
    patched = f"NativeLW{env_name}"
    if patched in REGISTERED_ENVS:
        return patched

    base = REGISTERED_ENVS[env_name]

    def _get_obj_cfgs(env_self):
        cfgs = base._get_obj_cfgs(env_self)
        for cfg in cfgs:
            group = cfg.get("obj_groups")
            if isinstance(group, str) and group in _LIGHTWHEEL_SWAPS:
                cfg["obj_groups"] = _LIGHTWHEEL_SWAPS[group]
            # Containers to nest objects in come from objaverse only; place directly instead.
            placement = cfg.get("placement")
            if isinstance(placement, dict):
                placement.pop("try_to_place_in", None)
        return cfgs

    def _load_model(env_self, attempt_num=1):
        base._load_model(env_self, attempt_num)
        ep_meta = getattr(env_self, "_ep_meta", None) or {}
        fixed = ep_meta.get("fixture_placements") or ep_meta.get("robouse_fixture_placements") or {}
        if fixed:
            import numpy as np
            import robosuite.utils.transform_utils as T  # type: ignore[import-not-found]

            for name, (pos, quat) in fixed.items():
                obj = env_self.fixtures[name]
                obj.set_pos(pos)
                obj.set_euler(T.mat2euler(T.quat2mat(T.convert_quat(np.asarray(quat), "xyzw"))))
                env_self.fxtr_placements[name] = (pos, quat, obj)

    type(patched, (base,), {"_get_obj_cfgs": _get_obj_cfgs, "_load_model": _load_model})
    return patched


def make_robocasa_env(task_spec: RoboCasaTaskSpec, *, convention: str = "auto"):
    """Instantiate and reset a native RoboCasa PandaOmron environment directly in this process."""
    import random

    import numpy as np
    import robocasa  # noqa: F401  # type: ignore[import-not-found]
    import robosuite  # type: ignore[import-not-found]
    from robosuite import macros  # type: ignore[import-not-found]
    from robosuite.controllers import load_composite_controller_config  # type: ignore[import-not-found]

    if convention not in _VALID_CONVENTIONS:
        raise ValueError(f"Unsupported convention {convention!r}; expected one of {_VALID_CONVENTIONS}")
    if convention != "auto" and str(macros.IMAGE_CONVENTION) != convention:
        macros.IMAGE_CONVENTION = convention

    random.seed(int(task_spec.seed))
    np.random.seed(int(task_spec.seed))
    patched_name = _make_lightwheel_env_class(task_spec.env_name)
    env = robosuite.make(
        patched_name,
        robots="PandaOmron",
        controller_configs=load_composite_controller_config(controller=None, robot="PandaOmron"),
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        ignore_done=True,
        layout_ids=[int(task_spec.layout_id)],
        style_ids=[int(task_spec.style_id)],
        obj_registries=("lightwheel",),
        seed=int(task_spec.seed),
        translucent_robot=False,
    )
    try:
        if task_spec.ep_meta is not None:
            env.set_ep_meta(resolve_ep_meta_paths(task_spec.ep_meta))
        obs = env.reset()
    except BaseException:
        env.close()
        raise
    return env, obs


def prepare(args) -> RoboCasaAdapter:
    os.environ.setdefault("PYTHONHASHSEED", "0")
    if args.settle_steps < 0 or args.finish_settle_steps < 0:
        raise ValueError("--settle-steps and --finish-settle-steps must be nonnegative integers")
    if isinstance(args.image_size, bool) or int(args.image_size) < 1:
        raise ValueError("--image-size must be a positive integer")
    if args.control_mode not in CONTROL_MODES:
        raise ValueError(f"--control-mode must be one of {CONTROL_MODES}, got {args.control_mode!r}")
    convention = str(getattr(args, "convention", "auto") or "auto")
    if convention not in _VALID_CONVENTIONS:
        raise ValueError(f"--convention must be one of {_VALID_CONVENTIONS}, got {convention!r}")

    task_spec = resolve_task(
        args.task,
        env_name=args.env_name,
        layout_id=args.layout_id,
        style_id=args.style_id,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    selected_cameras = tuple(args.cameras) if getattr(args, "cameras", None) else CAMERAS
    if not selected_cameras or len(selected_cameras) != len(set(selected_cameras)):
        raise ValueError(f"--cameras must be a unique non-empty list, got {selected_cameras!r}")

    env, obs = make_robocasa_env(task_spec, convention=convention)
    try:
        metadata = {
            "benchmark": "robocasa",
            "task_id": task_spec.task_id,
            "env_name": task_spec.env_name,
            "layout_id": task_spec.layout_id,
            "style_id": task_spec.style_id,
            "seed": task_spec.seed,
            "pinned": task_spec.pinned,
            "control_mode": args.control_mode,
            "settle_steps": int(args.settle_steps),
            "finish_settle_steps": int(args.finish_settle_steps),
            "max_steps": task_spec.max_steps,
            "image_size": int(args.image_size),
            "strict_image_size_check": bool(getattr(args, "strict_image_size_check", False)),
            "cameras": list(selected_cameras),
            "evaluation_profile": "direct-rgbd" if args.depth else "direct-rgb",
        }
        return RoboCasaAdapter(
            env,
            obs,
            episode_id=args.run_id,
            metadata=metadata,
            max_steps=task_spec.max_steps,
            control_mode=args.control_mode,
            cameras=selected_cameras,
            depth_enabled=bool(args.depth),
            calibration_enabled=bool(args.camera_calibration),
            extrinsics_enabled=bool(args.camera_extrinsics),
            image_size=int(args.image_size),
            strict_image_size_check=bool(getattr(args, "strict_image_size_check", False)),
            settle_steps=int(args.settle_steps),
            finish_settle_steps=int(args.finish_settle_steps),
        )
    except BaseException:
        env.close()
        raise


def main() -> None:
    os.environ.setdefault("PYTHONHASHSEED", "0")
    args = parser().parse_args()
    serve_episode(lambda: prepare(args), args, "robocasa")


if __name__ == "__main__":
    main()
