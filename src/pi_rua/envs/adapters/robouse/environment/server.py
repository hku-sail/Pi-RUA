"""Prepare one pinned RoboUse task and serve the shared environment protocol."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from pi_rua.core.contracts import EpisodeInfo
from pi_rua.envs.adapters._shared.deployment_helpers import (
    default_port_for,
    validate_calibration_depth_coupling,
)
from pi_rua.envs.services.environment.owner import OwnedAdapter
from pi_rua.envs.services.environment.routes import build_router
from pi_rua.envs.services.environment.service import EnvironmentService
from pi_rua.envs.services.environment.validation import FrameContractValidator
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.transport.hosting import create_app, serve

from ..tasks import load
from ..worker_tasks import bridge_spec, family
from .adapter import RoboUseAdapter


def create_episode(spec: dict[str, Any], run_dir: Path, seed: int | None) -> Any:
    from robouse.core.session import Episode  # type: ignore[import-not-found]

    episode = Episode.__new__(Episode)
    try:
        Episode.__init__(episode, spec, run_dir, seed=seed)
    except BaseException:
        try:
            if getattr(episode, "backend", None) is not None:
                episode.backend.close()
        finally:
            if getattr(episode, "_trace", None) is not None:
                episode._trace.close()
            if getattr(episode, "video", None) is not None:
                episode.video.close(keep=False)
        raise
    return episode


def _resolve_bundled_task_dir(task_id: str) -> Path:
    from robouse.tasks import bundled_tasks_root, load_task  # type: ignore[import-not-found]

    for path in sorted(bundled_tasks_root().rglob("task.md")):
        try:
            task = load_task(path.parent)
        except Exception:
            continue
        if task.id == task_id:
            return path.parent
    raise ValueError(f"Unknown bundled RoboUse task {task_id!r}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    task_group = p.add_mutually_exclusive_group(required=True)
    task_group.add_argument("--task-dir", type=Path)
    task_group.add_argument("--task", help="Bundled RoboUse task ID resolved inside this runtime")
    p.add_argument("--backend", default=None)
    p.add_argument("--sim", choices=("maniskill", "genesis", "isaaclab"))
    p.add_argument("--worker-python", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--cameras", nargs="+", required=True)
    p.add_argument("--depth", action=argparse.BooleanOptionalAction, required=True)
    p.add_argument("--camera-calibration", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--camera-extrinsics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--image-size", type=int, default=320)
    p.add_argument("--strict-image-size-check", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--snapshot-interval", type=int, default=5)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=default_port_for("robouse"))
    p.add_argument("--check-only", action="store_true", help="Validate task/config without importing a simulator")
    return p


def main() -> None:
    args = parser().parse_args()
    validate_calibration_depth_coupling(
        depth=bool(args.depth),
        camera_calibration=bool(args.camera_calibration),
        camera_extrinsics=bool(args.camera_extrinsics),
    )
    task_dir = args.task_dir if args.task_dir is not None else _resolve_bundled_task_dir(args.task)
    task, instruction, digest = load(task_dir)
    if args.backend is None:
        args.backend = task.spec["backend"]
    elif task.spec["backend"] != args.backend:
        raise ValueError("Task backend does not match the environment launch script")
    if args.sim != task.spec.get("sim"):
        raise ValueError("GPU simulator family does not match the launch script")
    if not args.cameras or len(args.cameras) != len(set(args.cameras)):
        raise ValueError("Configure at least one camera, with no duplicate names")
    if args.snapshot_interval < 1:
        raise ValueError("Snapshot interval must be positive")
    if args.image_size < 1:
        raise ValueError("Image size must be positive")
    config = {
        "task_id": task.id,
        "task_sha256": digest,
        "robouse_version": "0.4.1",
        "backend": args.backend,
        "seed": args.seed if args.seed is not None else task.spec.get("seed", 0),
        "cameras": args.cameras,
        "depth_enabled": args.depth,
        "camera_calibration_enabled": args.camera_calibration,
        "camera_extrinsics_enabled": args.camera_calibration and args.camera_extrinsics,
        "image_size": args.image_size,
        "strict_image_size_check": args.strict_image_size_check,
        "evaluation_profile": "pi-rua-rgb-proprio",
        "worker_family": family(task.spec),
        "task_budget_s": task.agent_timeout_s,
    }
    if args.check_only:
        print(json.dumps(config, indent=2))
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    native_spec = task.spec
    if family(native_spec):
        native_spec = bridge_spec(
            native_spec,
            args.worker_python,
            args.cameras,
            args.output_dir,
            image_size=args.image_size,
        )
        from robouse.backends import backend_class  # type: ignore[import-not-found]

        backend_class("pi_rua_worker")

    def prepare() -> RoboUseAdapter:
        expected = "1.4.0" if args.backend == "libero" else "1.5.2"
        if args.backend in {"libero", "robosuite"} and version("robosuite") != expected:
            raise ValueError(f"This backend requires robosuite=={expected} in a separate environment")
        episode = create_episode(native_spec, args.output_dir / "native", args.seed)
        try:
            return RoboUseAdapter(
                episode,
                episode_id=args.run_id,
                cameras=args.cameras,
                depth_enabled=args.depth,
                snapshot_interval=args.snapshot_interval,
                calibration_enabled=args.camera_calibration,
                extrinsics_enabled=args.camera_extrinsics,
                image_size=args.image_size,
                strict_image_size_check=args.strict_image_size_check,
            )
        except BaseException:
            episode.close()
            raise

    adapter = OwnedAdapter(prepare)
    artifacts = ArtifactStore(args.output_dir / "artifacts")
    validator = FrameContractValidator(
        expected_size=args.image_size,
        strict_image_size_check=bool(args.strict_image_size_check),
        require_extrinsics=bool(args.camera_calibration and args.camera_extrinsics),
    )
    service: EnvironmentService | None = None
    try:
        info = EpisodeInfo(
            episode_id=args.run_id,
            task=instruction,
            integration="robouse",
            environment=adapter.description,
            metadata=config,
            capabilities=["pose", "published_observations"],
        )
        service = EnvironmentService(adapter, info, artifacts, validator=validator)
        service.initialize()
        serve(create_app(build_router(service)), host=args.host, port=args.port)
    finally:
        if service:
            service.close()
        else:
            adapter.close()
            artifacts.close()


if __name__ == "__main__":
    main()
