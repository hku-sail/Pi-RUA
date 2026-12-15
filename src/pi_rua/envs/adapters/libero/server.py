"""Serve one native standard LIBERO episode without any robouse dependency."""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import re
from pathlib import Path
from typing import Any

from pi_rua.envs.adapters._shared.deployment_helpers import (
    default_port_for,
    validate_calibration_depth_coupling,
)
from pi_rua.envs.adapters._shared.libero import CAMERAS

# Standard LeRobot LIBERO evaluation budgets.
SUITE_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
BUDGETS = SUITE_MAX_STEPS
SUITES: tuple[str, ...] = tuple(SUITE_MAX_STEPS)

DEFAULT_SETTLE_STEPS = 50
DEFAULT_IMAGE_SIZE = 320
DEFAULT_PORT = default_port_for("libero")

_SHORT_SUITE_MAP: dict[str, str] = {
    "spatial": "libero_spatial",
    "object": "libero_object",
    "goal": "libero_goal",
    "10": "libero_10",
    "90": "libero_90",
}

_TASK_ID_RE = re.compile(r"^libero-(spatial|object|goal|10|90)-(\d+)(?:-state(\d+))?$")


def parse_libero_task_id(task_id: str) -> tuple[str, int, int | None]:
    """Parse shorthand ``libero-<suite>-<task_index>[-state<NN>]`` into ``(suite, task_index, state_index)``."""
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"Invalid LIBERO task_id {task_id!r}")
    match = _TASK_ID_RE.match(task_id.strip())
    if not match:
        raise ValueError(
            f"Invalid LIBERO shorthand task_id {task_id!r}; expected "
            "'libero-<spatial|object|goal|10|90>-<task_index>[-state<NN>]'"
        )
    suite = _SHORT_SUITE_MAP[match.group(1)]
    task_index = int(match.group(2))
    state_index = int(match.group(3)) if match.group(3) is not None else None
    return suite, task_index, state_index


def is_shorthand_task_id(value: str | None) -> bool:
    return isinstance(value, str) and bool(_TASK_ID_RE.match(value.strip()))


def parse_pinned_task_dir(task_dir: Path | str) -> dict[str, Any]:
    """Parse ONLY YAML frontmatter from a pinned LIBERO task directory (zero robouse import)."""
    import yaml

    path = Path(task_dir).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"LIBERO task directory does not exist: {path}")

    task_file: Path | None = None
    for candidate in ("task.md", "TASK.md"):
        p = path / candidate
        if p.is_file():
            task_file = p
            break
    if task_file is None:
        raise FileNotFoundError(f"LIBERO task directory is missing task.md or TASK.md: {path}")

    raw_bytes = task_file.read_bytes()
    text = raw_bytes.decode("utf-8")
    if not text.startswith("---"):
        raise ValueError(f"Pinned LIBERO task file is missing YAML frontmatter: {task_file}")
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Pinned LIBERO task file has unterminated YAML frontmatter: {task_file}")

    frontmatter = yaml.safe_load(parts[1])
    if not isinstance(frontmatter, dict):
        raise ValueError(f"Pinned LIBERO task frontmatter must be a YAML mapping: {task_file}")

    spec = frontmatter.get("robouse")
    if not isinstance(spec, dict):
        raise ValueError(f"Pinned LIBERO task frontmatter is missing 'robouse' mapping: {task_file}")

    backend = spec.get("backend")
    if backend is not None and backend != "libero":
        raise ValueError(f"Pinned task backend must be 'libero', got {backend!r} in {task_file}")

    suite = spec.get("suite")
    if not isinstance(suite, str) or suite not in SUITE_MAX_STEPS:
        raise ValueError(f"Unsupported or missing LIBERO suite {suite!r} in {task_file}")

    task_index = spec.get("task_index")
    task_env = spec.get("env")
    if task_index is None and task_env is None:
        raise ValueError(f"Pinned LIBERO task must declare 'task_index' or 'env' in {task_file}")
    if task_index is not None:
        if isinstance(task_index, bool) or not isinstance(task_index, int) or task_index < 0:
            raise ValueError(f"Invalid task_index {task_index!r} in {task_file}")

    init_state = spec.get("init_state")
    if init_state is not None:
        if (
            not isinstance(init_state, list)
            or not init_state
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in init_state)
        ):
            raise ValueError(f"Invalid literal init_state vector in {task_file}")
        init_state = [float(v) for v in init_state]

    raw_meta = frontmatter.get("metadata")
    meta_block: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    init_state_index = spec.get("init_state_index")
    if init_state_index is None:
        init_state_index = meta_block.get("initial_state_index")
    if init_state_index is not None:
        if isinstance(init_state_index, bool) or not isinstance(init_state_index, int) or init_state_index < 0:
            raise ValueError(f"Invalid init_state_index {init_state_index!r} in {task_file}")

    max_steps = spec.get("max_steps")
    if max_steps is not None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"Invalid max_steps {max_steps!r} in {task_file}")

    settle_steps = spec.get("settle_steps")
    if settle_steps is not None:
        if isinstance(settle_steps, bool) or not isinstance(settle_steps, int) or settle_steps < 1:
            raise ValueError(f"Invalid settle_steps {settle_steps!r} in {task_file}")

    return {
        "task_id": str(spec.get("id") or path.name),
        "suite": suite,
        "task_index": task_index,
        "task_name": str(task_env) if task_env is not None else None,
        "init_state": init_state,
        "init_state_index": init_state_index,
        "max_steps": max_steps,
        "settle_steps": settle_steps,
        "seed": spec.get("seed"),
        "task_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "task_file": str(task_file),
    }


def resolve_task_addressing(args: Any) -> dict[str, Any]:
    """Resolve all 3 LIBERO task addressing modes (task-dir, shorthand task-id, explicit suite+task)."""
    task_dir = getattr(args, "task_dir", None)
    raw_task = getattr(args, "task", None)
    if raw_task is None:
        raw_task = getattr(args, "task_id", None)
    explicit_suite = getattr(args, "suite", None)
    explicit_task_index = getattr(args, "task_index", None)
    explicit_init_idx = getattr(args, "init_state_index", None)
    explicit_max_steps = getattr(args, "max_steps", None)
    explicit_settle_steps = getattr(args, "settle_steps", None)
    seed = int(getattr(args, "seed", 0) or 0)

    if seed < 0:
        raise ValueError("--seed must be a nonnegative integer")
    if explicit_init_idx is not None and (isinstance(explicit_init_idx, bool) or int(explicit_init_idx) < 0):
        raise ValueError("--init-state-index must be a nonnegative integer")
    if explicit_settle_steps is not None and (isinstance(explicit_settle_steps, bool) or int(explicit_settle_steps) < 1):
        raise ValueError("--settle-steps must be a positive integer")
    if explicit_max_steps is not None and (isinstance(explicit_max_steps, bool) or int(explicit_max_steps) < 1):
        raise ValueError("--max-steps must be a positive integer")
    if explicit_suite is not None and explicit_suite not in SUITE_MAX_STEPS:
        raise ValueError(f"Unsupported LIBERO suite {explicit_suite!r}; expected one of {SUITES}")

    pinned: dict[str, Any] | None = None
    if task_dir is not None:
        pinned = parse_pinned_task_dir(task_dir)
        suite_name = pinned["suite"]
        if explicit_suite is not None and explicit_suite != suite_name:
            raise ValueError(f"--suite {explicit_suite!r} conflicts with pinned task_dir suite {suite_name!r}")
        if raw_task is not None and str(raw_task) != pinned["task_id"]:
            raise ValueError(f"--task {raw_task!r} does not match pinned task_dir id {pinned['task_id']!r}")
        task_ref: int | str = (
            pinned["task_index"] if pinned["task_index"] is not None else str(pinned["task_name"])
        )
        reported_task_id = str(raw_task) if raw_task is not None else pinned["task_id"]
        init_state_vec = pinned["init_state"]
        if init_state_vec is not None and explicit_init_idx is not None:
            pinned_idx = pinned["init_state_index"]
            if pinned_idx is None or int(explicit_init_idx) != int(pinned_idx):
                raise ValueError(
                    f"--init-state-index {explicit_init_idx} conflicts with pinned literal init_state "
                    f"in {pinned['task_file']}"
                )
        init_state_index = (
            int(explicit_init_idx)
            if explicit_init_idx is not None
            else (int(pinned["init_state_index"]) if pinned["init_state_index"] is not None else seed)
        )
        settle_steps = (
            int(explicit_settle_steps)
            if explicit_settle_steps is not None
            else (int(pinned["settle_steps"]) if pinned["settle_steps"] is not None else DEFAULT_SETTLE_STEPS)
        )
        max_steps = (
            int(explicit_max_steps)
            if explicit_max_steps is not None
            else (int(pinned["max_steps"]) if pinned["max_steps"] is not None else SUITE_MAX_STEPS[suite_name])
        )
        return {
            "suite": suite_name,
            "task_ref": task_ref,
            "reported_task_id": reported_task_id,
            "init_state": init_state_vec,
            "init_state_index": init_state_index,
            "settle_steps": settle_steps,
            "max_steps": max_steps,
            "seed": seed,
            "task_sha256": pinned["task_sha256"],
        }

    # Mode 2 or Mode 1 (shorthand task-id or explicit --suite + --task/--task-index)
    task_str = str(raw_task).strip() if raw_task is not None else None
    if task_str and task_str.startswith("libero-"):
        parsed_suite, parsed_task_idx, parsed_state_idx = parse_libero_task_id(task_str)
        if explicit_suite is not None and explicit_suite != parsed_suite:
            raise ValueError(f"--suite {explicit_suite!r} conflicts with task_id {task_str!r} ({parsed_suite!r})")
        if explicit_task_index is not None and int(explicit_task_index) != parsed_task_idx:
            raise ValueError(
                f"--task-index {explicit_task_index!r} conflicts with task_id {task_str!r} ({parsed_task_idx})"
            )
        if explicit_init_idx is not None and parsed_state_idx is not None and int(explicit_init_idx) != parsed_state_idx:
            raise ValueError(
                f"--init-state-index {explicit_init_idx} conflicts with task_id {task_str!r} (state {parsed_state_idx})"
            )
        suite_name = parsed_suite
        task_ref = parsed_task_idx
        reported_task_id = task_str
        init_state_index = (
            int(explicit_init_idx)
            if explicit_init_idx is not None
            else (parsed_state_idx if parsed_state_idx is not None else seed)
        )
    elif explicit_suite is not None:
        suite_name = explicit_suite
        if explicit_task_index is not None:
            if isinstance(explicit_task_index, bool) or int(explicit_task_index) < 0:
                raise ValueError("--task-index must be a nonnegative integer")
            task_ref = int(explicit_task_index)
            reported_task_id = task_str if task_str is not None else str(task_ref)
        elif task_str:
            task_ref = int(task_str) if task_str.isdecimal() else task_str
            reported_task_id = task_str
        else:
            raise ValueError("Supply --task (index or task name) or --task-index together with --suite")
        init_state_index = int(explicit_init_idx) if explicit_init_idx is not None else seed
    else:
        if task_str:
            # Fail loudly with clear shorthand format error.
            parse_libero_task_id(task_str)
        raise ValueError(
            "LIBERO server requires --task-dir, shorthand --task (e.g. libero-spatial-0), "
            "or --suite with --task / --task-index"
        )

    settle_steps = int(explicit_settle_steps) if explicit_settle_steps is not None else DEFAULT_SETTLE_STEPS
    max_steps = int(explicit_max_steps) if explicit_max_steps is not None else SUITE_MAX_STEPS[suite_name]
    return {
        "suite": suite_name,
        "task_ref": task_ref,
        "reported_task_id": reported_task_id,
        "init_state": None,
        "init_state_index": init_state_index,
        "settle_steps": settle_steps,
        "max_steps": max_steps,
        "seed": seed,
        "task_sha256": None,
    }


def _resolve_camera_resolution(args: Any) -> tuple[int, int]:
    image_size = getattr(args, "image_size", None)
    width = getattr(args, "camera_width", None)
    height = getattr(args, "camera_height", None)
    for name, val in (("--image-size", image_size), ("--camera-width", width), ("--camera-height", height)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
            raise ValueError(f"{name} must be a positive integer")
    default_dim = int(image_size) if image_size is not None else DEFAULT_IMAGE_SIZE
    cam_w = int(width) if width is not None else default_dim
    cam_h = int(height) if height is not None else default_dim
    if bool(getattr(args, "strict_image_size_check", False)) and image_size is not None:
        if cam_w != int(image_size) or cam_h != int(image_size):
            raise ValueError(
                f"--camera-width/--camera-height ({cam_w}x{cam_h}) conflict with "
                f"--image-size {int(image_size)} under --strict-image-size-check"
            )
    return cam_w, cam_h


def _ensure_libero_config(output_dir: Path) -> None:
    """Ensure LIBERO_CONFIG_PATH/config.yaml exists with valid paths, creating a private fallback when needed."""
    import importlib.metadata
    import importlib.util

    import yaml

    cfg_dir_raw = os.environ.get("LIBERO_CONFIG_PATH")
    if cfg_dir_raw:
        cfg_file = Path(cfg_dir_raw) / "config.yaml"
        if cfg_file.is_file():
            try:
                loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                loaded = None
            if isinstance(loaded, dict):
                path_keys = ("benchmark_root", "bddl_files", "init_states", "assets")
                declared = [loaded[k] for k in path_keys if isinstance(loaded.get(k), str) and loaded[k]]
                if declared and all(Path(p).expanduser().exists() for p in declared):
                    return

    dist_root: Path | None = None
    try:
        dist_root = Path(str(importlib.metadata.distribution("hf-libero").locate_file("libero/libero")))
    except importlib.metadata.PackageNotFoundError:
        spec = importlib.util.find_spec("libero.libero")
        if spec is not None and spec.origin:
            dist_root = Path(spec.origin).resolve().parent
        elif spec is not None and spec.submodule_search_locations:
            dist_root = Path(next(iter(spec.submodule_search_locations))).resolve()
    if dist_root is None:
        return
    cfg_dir = output_dir.expanduser().resolve() / "libero-config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.yaml").write_text(
        yaml.safe_dump({
            "benchmark_root": str(dist_root),
            "bddl_files": str(dist_root / "bddl_files"),
            "init_states": str(dist_root / "init_files"),
            "assets": str(dist_root / "assets"),
            "datasets": str(dist_root.parent / "datasets"),
        })
    )
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)


def parser(*, description: str = __doc__ or "Native LIBERO server", port: int = DEFAULT_PORT) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--task-dir", type=Path, default=None, help="Pinned LIBERO task directory containing task.md")
    p.add_argument("--task", "--task-id", dest="task", default=None, help="Task ID (e.g. libero-spatial-0) or suite task index/name")
    p.add_argument("--suite", choices=SUITES, default=None, help="LIBERO suite name")
    p.add_argument("--task-index", type=int, default=None, help="Explicit numeric task index within --suite")
    p.add_argument("--init-state-index", type=int, default=None, help="Initial state index (modulo-wrapped)")
    p.add_argument("--settle-steps", type=int, default=None, help=f"Zero-action post-reset settle steps (default: {DEFAULT_SETTLE_STEPS})")
    p.add_argument("--max-steps", type=int, default=None, help="Override LeRobot per-suite max episode steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-id", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cameras", nargs="+", default=None)
    p.add_argument("--depth", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--camera-calibration", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--camera-extrinsics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--camera-width", type=int, default=None)
    p.add_argument("--camera-height", type=int, default=None)
    p.add_argument("--strict-image-size-check", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--convention", choices=("auto", "opengl", "opencv"), default="auto")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=port)
    return p


def prepare(args: Any):
    """Instantiate a native LIBERO OffScreenRenderEnv wrapped in LiberoAdapter (zero robouse)."""
    calibration_enabled = bool(getattr(args, "camera_calibration", True))
    extrinsics_enabled = bool(getattr(args, "camera_extrinsics", True))
    depth_enabled = bool(getattr(args, "depth", False))
    validate_calibration_depth_coupling(
        depth=depth_enabled,
        camera_calibration=calibration_enabled,
        camera_extrinsics=extrinsics_enabled,
    )

    selected_cameras = tuple(args.cameras) if getattr(args, "cameras", None) else CAMERAS
    if not selected_cameras or len(selected_cameras) != len(set(selected_cameras)) or set(selected_cameras) - set(CAMERAS):
        raise ValueError(f"--cameras must be a unique non-empty subset of {CAMERAS}")

    cam_width, cam_height = _resolve_camera_resolution(args)
    resolved = resolve_task_addressing(args)
    _ensure_libero_config(Path(args.output_dir))

    from importlib.metadata import version

    import numpy as np
    from libero.libero import benchmark  # type: ignore[import-not-found]
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
    from robosuite import macros  # type: ignore[import-not-found]

    from pi_rua.envs.adapters._shared.libero import LiberoAdapter

    if version("robosuite") != "1.4.0":
        raise ValueError("Use robosuite==1.4.0 in the native LIBERO service environment")

    req_conv = str(getattr(args, "convention", "auto") or "auto")
    if req_conv == "auto":
        convention = str(macros.IMAGE_CONVENTION)
    else:
        convention = req_conv
    if convention not in {"opengl", "opencv"}:
        raise ValueError(f"Unsupported robosuite image convention: {convention!r}")
    if req_conv != "auto" and str(macros.IMAGE_CONVENTION) != convention:
        macros.IMAGE_CONVENTION = convention

    suite_name = resolved["suite"]
    suite_obj = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
    names = suite_obj.get_task_names()
    task_ref = resolved["task_ref"]
    if isinstance(task_ref, int):
        task_index = task_ref
    else:
        task_index = names.index(task_ref)
    if not 0 <= task_index < len(names):
        raise ValueError(f"Task index {task_index} is outside suite {suite_name!r} (0..{len(names) - 1})")

    task = suite_obj.get_task(task_index)
    max_steps = resolved["max_steps"]
    settle_steps = resolved["settle_steps"]
    init_state_index = resolved["init_state_index"]
    pinned_init_state = resolved["init_state"]

    env = OffScreenRenderEnv(
        bddl_file_name=suite_obj.get_task_bddl_file_path(task_index),
        camera_names=list(selected_cameras),
        camera_heights=cam_height,
        camera_widths=cam_width,
        camera_depths=depth_enabled,
        horizon=max_steps + settle_steps,
        ignore_done=True,
    )
    try:
        random.seed(resolved["seed"])
        np.random.seed(resolved["seed"])
        env.seed(resolved["seed"])
        env.reset()
        if pinned_init_state is not None:
            obs = env.set_init_state(np.asarray(pinned_init_state, dtype=np.float64))
            effective_init_index = init_state_index
        else:
            states = suite_obj.get_task_init_states(task_index)
            if len(states) == 0:
                raise ValueError(f"LIBERO task {suite_name}:{task_index} has no official initial states")
            effective_init_index = init_state_index % len(states)
            obs = env.set_init_state(states[effective_init_index])

        for _ in range(settle_steps):
            obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

        if env.check_success():
            raise ValueError("Task is already successful after settling; reject this initial state")

        instruction = str(getattr(env, "language_instruction", "") or "").strip() or str(task.language).strip()
        metadata: dict[str, Any] = {
            "benchmark": "libero",
            "suite": suite_name,
            "task_id": resolved["reported_task_id"],
            "task_name": task.name,
            "task_index": task_index,
            "init_state_index": effective_init_index,
            "init_state_source": "pinned_task_dir" if pinned_init_state is not None else "official_init_states",
            "seed": resolved["seed"],
            "settle_steps": settle_steps,
            "max_steps": max_steps,
            "camera_width": cam_width,
            "camera_height": cam_height,
            "image_size": cam_width if cam_width == cam_height else None,
            "image_convention": convention,
            "strict_image_size_check": bool(getattr(args, "strict_image_size_check", False)),
            "cameras": list(selected_cameras),
            "depth_enabled": depth_enabled,
            "camera_calibration_enabled": bool(calibration_enabled and extrinsics_enabled),
            "camera_intrinsics_enabled": calibration_enabled,
            "camera_extrinsics_enabled": bool(calibration_enabled and extrinsics_enabled),
            "evaluation_profile": "direct-rgbd" if depth_enabled else "direct-rgb",
        }
        if resolved["task_sha256"] is not None:
            metadata["task_sha256"] = resolved["task_sha256"]

        return LiberoAdapter(
            env,
            obs,
            episode_id=args.run_id,
            instruction=instruction,
            metadata=metadata,
            max_steps=max_steps,
            depth_enabled=depth_enabled,
            convention=convention,
            cameras=selected_cameras,
            calibration_enabled=calibration_enabled,
            extrinsics_enabled=extrinsics_enabled,
        )
    except BaseException:
        env.close()
        raise


def main() -> None:
    from pi_rua.envs.adapters.simulation import serve_episode

    args = parser().parse_args()
    cam_w, cam_h = _resolve_camera_resolution(args)
    selected_cameras = tuple(args.cameras) if args.cameras else CAMERAS
    if args.image_size is None:
        if cam_w == cam_h:
            args.image_size = cam_w
            expected_camera_sizes = None
        else:
            expected_camera_sizes = {cam: (cam_h, cam_w) for cam in selected_cameras}
    elif cam_w == cam_h == int(args.image_size):
        expected_camera_sizes = None
    else:
        expected_camera_sizes = {cam: (cam_h, cam_w) for cam in selected_cameras}
    serve_episode(
        lambda: prepare(args),
        args,
        "libero",
        expected_camera_sizes=expected_camera_sizes,
    )


if __name__ == "__main__":
    main()
