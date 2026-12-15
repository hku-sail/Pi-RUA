"""Single-episode Isaac service. All simulator calls run on its main thread."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters._shared.isaac_executor import (
    MainThreadBackendProxy,
    MainThreadExecutor,
    serve_on_main_thread,
)
from pi_rua.envs.adapters.robodojo.environment import native_compat

_OwnerThreadBackend = MainThreadBackendProxy


def _serve(adapter: Any, args: Any, app: Any, *, integration: str = "robodojo") -> None:
    from pi_rua.core.contracts import EpisodeInfo
    from pi_rua.envs.services.environment.service import EnvironmentService
    from pi_rua.runtime.artifacts.store import ArtifactStore

    adapter.start()
    executor = MainThreadExecutor(require_main_thread=False)
    owner = MainThreadBackendProxy(adapter, executor)
    info = EpisodeInfo(
        episode_id=args.run_id,
        task=args.task,
        environment=owner.description,
        integration=integration,
        capabilities=["motion", "capture", "joint_prefix", "preview"],
        metadata={
            "task_id": args.task,
            "seed": 0,
            "layout": str(args.layout),
            "layout_sha256": args.layout_sha256,
            "instruction": adapter.read_state().metadata["instruction"],
            "skill_namespace": "robodojo",
        },
    )
    service = EnvironmentService(owner, info, ArtifactStore(args.output_dir))
    try:
        service.initialize()
    except BaseException:
        service.close(reason="initialization_failed")
        executor.close()
        raise
    try:
        serve_on_main_thread(
            service,
            executor,
            host=args.host,
            port=args.port,
            is_app_running=app.is_running,
            service_name="RoboDojo",
            close_in_worker_thread=True,
            pump_timeout=0.1,
        )
    finally:
        executor.close()


def main(argv: Any = None, *, integration: str = "robodojo", runtime: Any = native_compat) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-root", type=Path, help="Native RoboDojo checkout; official runs require the pinned clean source")
    parser.add_argument("--task", required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--layout-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=default_port_for("robodojo"))
    parser.add_argument("--ik-joint-delta-guard", action=argparse.BooleanOptionalAction, default=True,
                        help="reject native IK joint deltas above 1 rad before execution (default: on)")
    parser.add_argument("--no-depth", action="store_true",
                        help="Capture calibrated RGB only; never acquire depth images")
    parser.add_argument("--no-camera-calibration", action="store_true",
                        help="With --no-depth, capture RGB without camera intrinsics or extrinsics")
    args = parser.parse_args(argv)
    if args.no_camera_calibration and not args.no_depth:
        parser.error("--no-camera-calibration requires --no-depth")
    try:
        native_root = runtime.resolve_native_root(args.native_root)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.layout = args.layout.expanduser().resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ROBODOJO_RUN_ID"] = args.run_id
    os.environ["ROBODOJO_ARTIFACT_ROOT"] = str(args.output_dir / "native")
    # Both upstream trees define utils; RoboDojo must precede its embedded XPolicyLab.
    sys.path[:0] = [str(native_root), str(native_root / "XPolicyLab")]
    os.chdir(args.output_dir)
    from isaaclab.app import AppLauncher  # type: ignore[import-not-found]

    kit = args.output_dir / "kit"
    kit.mkdir(exist_ok=True)
    settings = {
        "/app/tokens/omni_cache": "cache",
        "/app/tokens/omni_global_cache": "global_cache",
        "/app/tokens/cache": "cache",
        "/app/tokens/appcache": "cache",
        "/UJITSO/datastore/localCachePath": "derived_data",
        "/app/userConfigPath": "user.config.json",
        "/log/file": "kit.log",
    }
    kit_args = " ".join(f"--{key}={kit / value}" for key, value in settings.items())
    # SimulationApp supplies 32-thread CLI defaults, overriding .kit settings.
    # Append explicit limits for CPU-constrained multi-environment deployments.
    if thread_limit := os.environ.get("ROBODOJO_CPU_THREADS"):
        threads = int(thread_limit)
        if threads < 1:
            raise ValueError("ROBODOJO_CPU_THREADS must be a positive integer")
        kit_args += f" --/plugins/carb.tasking.plugin/threadCount={threads}"
        kit_args += f" --/plugins/omni.tbb.globalcontrol/maxThreadCount={threads}"
    app = None
    adapter = None
    try:
        app = AppLauncher(headless=True, enable_cameras=True, kit_args=kit_args).app
        from src.eval_client.physx_warning_monitor import get_monitor  # type: ignore[import-not-found]

        get_monitor().start(enabled=True)
        native = runtime.create_native(args.task, app, args.output_dir, root=native_root)
        adapter = runtime.create_adapter(
            native,
            args.output_dir,
            args.layout,
            args.layout_sha256,
            episode_id=args.run_id,
            ik_joint_delta_guard=args.ik_joint_delta_guard,
            depth_enabled=not args.no_depth,
            calibration_enabled=not args.no_camera_calibration,
        )
        _serve(adapter, args, app, integration=integration)
    except BaseException:
        (args.output_dir / "server_error.txt").write_text(traceback.format_exc())
        raise
    finally:
        if adapter is not None:
            adapter.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
