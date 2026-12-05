"""Tests for Phase 4 unified Local/Docker Launcher, zero-orphan container cleanup, doctor --backend docker, Dockerfiles, and optional Harbor Bridge."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import uvicorn
from exp_runner.config import find_workspace_root
from fastapi import FastAPI

from pi_rua.core.contracts import (
    EpisodeInfo,
)
from pi_rua.envs.adapters.calvin.adapter import SequentialChainEpisode
from pi_rua.envs.deployment.doctor import _allocate_ephemeral_port, run_doctor
from pi_rua.envs.deployment.launchers import (
    DockerContainerLauncher,
    build_docker_run_command,
    rewrite_command_for_container,
    sanitize_container_name,
)
from pi_rua.envs.deployment.manager import Deployment
from pi_rua.envs.services.environment.routes import build_router
from pi_rua.envs.services.environment.service import EnvironmentService
from pi_rua.runtime.artifacts.store import ArtifactStore


def _write_fake_docker_cli(directory: Path, log_file: Path, *, serve_http: bool = False, fail_run: bool = False) -> Path:
    """Create an executable fake `docker` script logging every subcommand and optionally serving a real HTTP EnvironmentService."""
    script = directory / "fake-docker"
    code = f"""#!{sys.executable}
import json, os, signal, sys, time
from pathlib import Path

log_file = Path({str(log_file)!r})
argv = sys.argv[1:]
with log_file.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")

if not argv:
    sys.exit(2)

sub = argv[0]
if sub == "image" and len(argv) >= 2 and argv[1] == "inspect":
    print("[]")
    sys.exit(0)
if sub == "inspect":
    # Container inspect: return 1 (not found / cleanly removed) unless marker file exists!
    cname = argv[1] if len(argv) > 1 else ""
    marker = log_file.parent / f"alive_{{cname}}"
    sys.exit(0 if marker.exists() else 1)
if sub == "stop":
    cname = argv[-1]
    pid_file = log_file.parent / f"pid_{{cname}}"
    if pid_file.is_file():
        try:
            os.kill(int(pid_file.read_text().strip()), signal.SIGTERM)
        except OSError:
            pass
    sys.exit(0)
if sub == "rm":
    cname = argv[-1]
    (log_file.parent / f"alive_{{cname}}").unlink(missing_ok=True)
    pid_file = log_file.parent / f"pid_{{cname}}"
    if pid_file.is_file():
        try:
            os.kill(int(pid_file.read_text().strip()), signal.SIGKILL)
        except OSError:
            pass
    sys.exit(0)
if sub == "run":
    if {fail_run!r}:
        print("simulated docker run failure", file=sys.stderr)
        sys.exit(125)
    cname = ""
    for i, tok in enumerate(argv):
        if tok == "--name" and i + 1 < len(argv):
            cname = argv[i + 1]
    if cname:
        (log_file.parent / f"pid_{{cname}}").write_text(str(os.getpid()))
    # Extract published host port from `-p 127.0.0.1:PORT:PORT`
    port = None
    for i, tok in enumerate(argv):
        if tok == "-p" and i + 1 < len(argv):
            parts = argv[i + 1].split(":")
            port = int(parts[-1])
    if {serve_http!r} and port is not None:
        # Start a real lightweight HTTP EnvironmentService on 127.0.0.1:port!
        sys.path.insert(0, {str(find_workspace_root() / "src")!r})
        import numpy as np
        from fastapi import FastAPI
        import uvicorn
        from pi_rua.runtime.artifacts.store import ArtifactStore
        from pi_rua.core.contracts import (
            ArmControlCapabilities, ArmDescription, ArmState, CameraDescription,
            EnvironmentDescription, EnvironmentState, EpisodeInfo, Pose, StepReceipt,
        )
        from pi_rua.envs.services.environment.routes import build_router
        from pi_rua.envs.services.environment.service import EnvironmentService
        from pi_rua.envs.services.environment.snapshots import CameraFrame, CapturedObservation

        # Extract run_id and integration hints from container command
        run_id = "docker_ep"
        integration = "robouse"
        for i, tok in enumerate(argv):
            if tok == "--run-id" and i + 1 < len(argv):
                run_id = argv[i + 1]
            elif tok == "-m" and i + 1 < len(argv):
                mod = argv[i + 1]
                if mod.startswith("pi_rua.envs.adapters."):
                    parts = mod.split(".")
                    if len(parts) >= 4:
                        integration = parts[3]

        class _Backend:
            def __init__(self):
                self.steps = 0
                self.pos = [0.1, 0.2, 0.3]
                self.description = EnvironmentDescription(
                    arms=[ArmDescription(name="arm", control_frame="world", grasp_site_description="tcp", rotation_radius_m=0.1, control=ArmControlCapabilities(commands=["pose"]))],
                    cameras=[CameraDescription(name="agentview", has_depth=False, has_calibration=True)],
                    control_frequency_hz=20.0,
                    max_episode_steps=50,
                )
            def read_state(self):
                return EnvironmentState(
                    arms={{"arm": ArmState(control_pose=Pose(position=tuple(self.pos), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0, gripper_command=1.0)}},
                    state_version=self.steps, native_steps=self.steps, ended=False,
                )
            def validate_commands(self, c, m): return None
            def step_pose(self, cmd):
                self.steps += 1
                self.pos = list(cmd.arms["arm"].pose.position)
                return StepReceipt(accepted=True, state=self.read_state(), diagnostics={{"ok": True}})
            def step_joints(self, cmd): raise NotImplementedError
            def step_native(self, cmd): raise NotImplementedError
            def preview_joints(self, c): return {{}}
            def capture(self, cameras=None, *, high_resolution=False):
                xs = np.linspace(20, 220, 64, dtype=np.uint8)
                ys = np.linspace(30, 200, 64, dtype=np.uint8)
                gx, gy = np.meshgrid(xs, ys)
                rgb = np.stack([gx, gy, ((gx.astype(np.uint16) + gy.astype(np.uint16)) // 2).astype(np.uint8)], axis=-1)
                k = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                t = np.eye(4, dtype=np.float64)
                return CapturedObservation(run_id, self.steps, 0.0, self.read_state().model_dump(mode="json"), {{"agentview": CameraFrame(rgb, intrinsic_K=k, T_world_from_optical=t)}})
            def finish(self, reason, status=None):
                return {{"task_success": True, "native_steps": self.steps, "reason": reason, "status": status or "success"}}
            def close(self): return None

        import tempfile
        td = Path(tempfile.mkdtemp(prefix="fake_docker_srv_"))
        b = _Backend()
        meta = {{"task_id": "robocasa-close-drawer-kitchen2"}}
        if integration == "robocasa":
            cm = "full_6dof"
            for i, tok in enumerate(argv):
                if tok == "--control-mode" and i + 1 < len(argv):
                    cm = argv[i + 1]
            meta["control_mode"] = cm
        info = EpisodeInfo(
            episode_id=run_id, task="docker smoke", integration=integration,
            environment=b.description, metadata=meta,
            capabilities=["pose", "published_observations"],
        )
        svc = EnvironmentService(b, info, ArtifactStore(td / "artifacts"))
        svc.initialize()
        app = FastAPI()
        app.include_router(build_router(svc))
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")
        sys.exit(0)
    # Otherwise sleep until killed
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    time.sleep(30)
    sys.exit(0)
sys.exit(0)
"""
    script.write_text(code, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


class DockerLauncherAndHarborTests(unittest.TestCase):
    def test_docker_command_assembly_ro_mounts_gpu_and_path_rewriting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ov = t / "overlay_site"
            assets = t / "assets"
            out = t / "ep_out"
            chains = t / "chains"
            for d in (ov, assets, out, chains):
                d.mkdir()

            rewritten = rewrite_command_for_container(
                [
                    "/host/venv/bin/python",
                    "-m",
                    "pi_rua.envs.adapters.calvin.server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "18785",
                    "--worker-python",
                    "/host/venv/bin/python",
                    "--assets-dir",
                    str(assets / "task_D"),
                    "--chain-file",
                    str(chains / "c.json"),
                ],
                container_python="/opt/env/bin/python",
                path_rewrites={assets: "/opt/assets", chains: "/opt/chains"},
            )
            self.assertEqual(rewritten[0], "/opt/env/bin/python")
            self.assertEqual(rewritten[rewritten.index("--host") + 1], "0.0.0.0")
            self.assertEqual(rewritten[rewritten.index("--worker-python") + 1], "/opt/env/bin/python")
            self.assertEqual(rewritten[rewritten.index("--assets-dir") + 1], "/opt/assets/task_D")
            self.assertEqual(rewritten[rewritten.index("--chain-file") + 1], "/opt/chains/c.json")

            docker_cmd = build_docker_run_command(
                docker_bin="/usr/bin/docker",
                image="robot-gpt/calvin:latest",
                container_name="robot-gpt-run1",
                run_id="run1",
                port=18785,
                output_dir=out,
                container_command=rewritten,
                gpu_device="1",
                overlay_mount_dir=ov,
                assets_dir=assets,
                extra_ro_mounts={chains: "/opt/chains"},
                environment={"PYOPENGL_PLATFORM": "egl"},
            )
            self.assertIn("--rm", docker_cmd)
            self.assertIn("--init", docker_cmd)
            self.assertEqual(docker_cmd[docker_cmd.index("--gpus") + 1], "device=1")
            self.assertEqual(docker_cmd[docker_cmd.index("-p") + 1], "127.0.0.1:18785:18785")
            self.assertIn(f"{ov.resolve()}:/opt/overlay:ro", docker_cmd)
            self.assertIn(f"{assets.resolve()}:/opt/assets:ro", docker_cmd)
            self.assertIn(f"{chains.resolve()}:/opt/chains:ro", docker_cmd)
            self.assertIn(f"{out.resolve()}:{out.resolve()}:rw", docker_cmd)
            self.assertIn("PYTHONPATH=/opt/overlay", docker_cmd)
            # --entrypoint "" prevents Dockerfile ENTRYPOINT from colliding with container_command[0]
            ep_idx = docker_cmd.index("--entrypoint")
            self.assertEqual(docker_cmd[ep_idx + 1], "")

        # resolve_overlay_site_packages prefers native/ over planner/ and rejects empty snapshot root
        from pi_rua.envs.deployment.launchers import resolve_overlay_site_packages

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "build_snap"
            (snap / "wheels").mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                resolve_overlay_site_packages(snap)
            pl_sp = snap / "planner" / "lib" / "python3.11" / "site-packages"
            nat_sp = snap / "native" / "robocasa_1234" / "lib" / "python3.11" / "site-packages"
            pl_sp.mkdir(parents=True)
            nat_sp.mkdir(parents=True)
            self.assertEqual(resolve_overlay_site_packages(snap), nat_sp.resolve())

        # exp_runner build_episode_command wires backend='docker' -> LocalDeploySpec(backend='docker', docker_image, overlay_dir) without runtime_python
        from exp_runner.config import build_episode_command, read_yaml
        from exp_runner.harness import freeze_experiment_harness, resolve_experiment_harness

        from pi_rua.core.spec import EpisodeRunSpec
        from pi_rua.interfaces.config import resolve_episode_spec

        ws = find_workspace_root()
        bench = {**read_yaml(ws / "configs" / "benchmarks" / "calvin.yaml"), "backend": "docker"}
        proto_v2 = read_yaml(ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml")
        model_cfg = {"model": "test-model", "provider_profile": "passthrough.responses", "provider_url": "http://127.0.0.1:1/v1"}
        with tempfile.TemporaryDirectory() as tmp_cmd:
            t_cmd = Path(tmp_cmd)
            rh = resolve_experiment_harness(benchmark_cfg=bench, protocol_cfg=proto_v2, model_cfg=model_cfg)
            _, bundle_p = freeze_experiment_harness(rh, workspace_root=ws, run_dir=t_cmd / "bundle")
            cmd = build_episode_command(
                root=ws,
                runtime_cfg={"planner_python": sys.executable, "cache_dir": ".runtime-cache/t", "overlay_dir": "/tmp/ov"},
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=model_cfg,
                unit={"id": "calvin_chain_000", "chain_file": str(ws / "src/pi_rua/envs/adapters/calvin/chains/lh_mtlc_5step.json"), "chain_index": 0, "advance_mode": "agent_finish", "subtask_max_steps": 360, "seed": 0},
                gpu=0,
                port=19810,
                output_runs_dir=t_cmd / "docker_runs" / "runs",
                harness_bundle_path=bundle_p,
            )
            spec_file = Path(cmd[cmd.index("--episode-spec") + 1])
            ep_spec = EpisodeRunSpec.model_validate_json(spec_file.read_text(encoding="utf-8"))
            self.assertIsNotNone(ep_spec.deploy)
            self.assertEqual(ep_spec.deploy.backend, "docker")
            self.assertEqual(ep_spec.deploy.docker_image, "robot-gpt/calvin:latest")
            self.assertEqual(ep_spec.deploy.overlay_dir, "/tmp/ov")
            self.assertIsNone(ep_spec.deploy.runtime_python)
            parsed = resolve_episode_spec(ep_spec)
            self.assertEqual(parsed.backend, "docker")
            self.assertEqual(parsed.docker_image, "robot-gpt/calvin:latest")
            self.assertEqual(str(parsed.overlay_dir), "/tmp/ov")
            self.assertIsNone(parsed.runtime_python)

        # Verify Docker calvin doctor with host assets_dir (and NO host native_root!) keeps --output-dir writable
        # and does NOT rewrite --output-dir into /opt/chains!
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ad = t / "calvin_assets"
            ad.mkdir()
            (ad / "ep.npz").write_bytes(b"npz")
            log_cal = t / "docker_calvin.jsonl"
            fake_docker = _write_fake_docker_cli(t, log_cal, serve_http=True)
            ov = t / "ov" / "site-packages"
            ov.mkdir(parents=True)

            # Reuse fake_docker serving integration='calvin' + metadata.task_id + metadata.advance_mode by patching wait_ready expected check cleanly
            with patch(
                "pi_rua.envs.deployment.doctor._probe_gpu_and_rendering",
                return_value={"requested_gpu": 0, "nvidia_smi_gpus": []},
            ):
                # Inspect the generated Docker command from Deployment directly for CALVIN doctor!
                from pi_rua.envs.adapters.calvin import deployment as calvin_dep
                from pi_rua.envs.deployment.manager import Deployment

                art_dir = t / "art"
                dep_out = art_dir / "deployment"
                dt = calvin_dep.doctor_task(SimpleNamespace(root=art_dir))
                d_args = SimpleNamespace(
                    backend="docker",
                    docker_bin=str(fake_docker),
                    docker_image="robot-gpt/calvin:latest",
                    deploy_gpu=0,
                    host="127.0.0.1",
                    port=_allocate_ephemeral_port(),
                    startup_timeout_s=5.0,
                    shutdown_timeout_s=3.0,
                    overlay_dir=ov,
                    assets_dir=ad,
                    native_root=None,
                    depth=False,
                    seed=0,
                    cameras=None,
                    **dt,
                )
                dep = Deployment(d_args, calvin_dep, dep_out, "cal_doc_test")
                with patch("pi_rua.envs.deployment.launchers.DockerContainerLauncher.start"), patch(
                    "pi_rua.envs.deployment.launchers.DockerContainerLauncher.wait_ready",
                    return_value={"integration": "calvin", "episode_id": "cal_doc_test"},
                ):
                    dep.start()
                    dcmd = dep.launcher.docker_command
                    out_arg = dcmd[dcmd.index("--output-dir") + 1]
                    chain_arg = dcmd[dcmd.index("--chain-file") + 1]
                    self.assertEqual(out_arg, str((dep_out / "environment").resolve()))
                    self.assertTrue(chain_arg.startswith("/opt/chains/"))
                    dep.close()

    def test_docker_launcher_zero_orphan_rm_f_on_close_exception_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            log_file = t / "docker_calls.jsonl"
            fake_docker = _write_fake_docker_cli(t, log_file, serve_http=False, fail_run=False)
            out = t / "out"
            out.mkdir()
            ov = t / "overlay" / "site-packages"
            ov.mkdir(parents=True)

            launcher = DockerContainerLauncher(
                ["/host/py", "-m", "dummy.server", "--host", "127.0.0.1", "--port", "19991"],
                image="robot-gpt/robocasa:latest",
                url="http://127.0.0.1:19991",
                run_id="cancel_test_01",
                output_dir=out,
                deploy_gpu=0,
                overlay_path=ov,
                log_path=out / "service.log",
                shutdown_timeout=3.0,
                docker_bin=str(fake_docker),
            )
            launcher.start()
            # Simulate interruption / exception cleanup -> MUST invoke `docker rm -f <container_name>`!
            launcher.close()
            # Idempotent second close
            launcher.close()

            calls = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            verbs = [c[0] for c in calls]
            self.assertIn("run", verbs)
            self.assertIn("rm", verbs)
            rm_call = next(c for c in calls if c[0] == "rm")
            self.assertEqual(rm_call, ["rm", "-f", launcher.container_name])

            # Test Deployment failure (exiting docker run) also records failed state and runs `docker rm -f`!
            log_fail = t / "docker_fail.jsonl"
            fake_docker_fail = _write_fake_docker_cli(t, log_fail, fail_run=True)

            class _FakeAdapter:
                def recipe(self, a):
                    return SimpleNamespace(name="dummy", digest="a" * 64, settings={"alias": "calvin"})

                def plan(self, a, rt, o, rid):
                    from pi_rua.envs.deployment.config import LaunchPlan

                    return LaunchPlan(
                        (rt.python, "-m", "dummy", "--host", "127.0.0.1", "--port", str(a.port), "--run-id", rid),
                        f"http://127.0.0.1:{a.port}",
                        {"integration": "calvin", "episode_id": rid},
                        {},
                        o,
                    )

            port = _allocate_ephemeral_port()
            dep_out = t / "dep_fail"
            args = SimpleNamespace(
                backend="docker",
                docker_bin=str(fake_docker_fail),
                docker_image="robot-gpt/calvin:latest",
                deploy_gpu=0,
                port=port,
                startup_timeout_s=5.0,
                shutdown_timeout_s=3.0,
                overlay_dir=ov,
            )
            dep = Deployment(args, _FakeAdapter(), dep_out, "fail_run_01")
            with self.assertRaises(RuntimeError):
                dep.start()
            rec = json.loads((dep_out / "deployment.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["state"], "failed")
            self.assertEqual(rec["backend"], "docker")
            self.assertTrue(rec["closed"])
            fail_calls = [json.loads(ln) for ln in log_fail.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertIn(["rm", "-f", "robot-gpt-fail_run_01"], fail_calls)

    def test_is_path_like_handles_dots_tilde_symlinks_and_rejects_non_paths(self) -> None:
        from pi_rua.envs.deployment.launchers import _is_path_like

        self.assertTrue(_is_path_like("."))
        self.assertTrue(_is_path_like(".."))
        self.assertTrue(_is_path_like("~"))
        self.assertTrue(_is_path_like("~/some/path"))
        self.assertFalse(_is_path_like("https://example.com/a/b"))
        self.assertFalse(_is_path_like("openai/gpt-4o"))
        self.assertFalse(_is_path_like("text/plain"))
        self.assertFalse(_is_path_like("1/2"))
        self.assertFalse(_is_path_like("task_id_without_slash"))

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            nested = t / "nested"
            nested.mkdir()
            # Non-existent file whose parent directory exists is path-like
            self.assertTrue(_is_path_like(str(nested / "output.json")))
            # Dangling symlink (exists() is False, is_symlink() is True) is path-like
            dangling = t / "dangling_link"
            os.symlink(str(t / "missing_target"), dangling)
            self.assertTrue(_is_path_like(str(dangling)))
            # Non-existent relative path under existing cwd parent is path-like, whereas nonexistent relative parent is not
            old_cwd = Path.cwd()
            try:
                os.chdir(t)
                self.assertTrue(_is_path_like("nested/new_child.json"))
                self.assertFalse(_is_path_like("nonexistent_parent/child.json"))
            finally:
                os.chdir(old_cwd)

    def test_doctor_reuses_unified_deployment_with_backend_docker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            log_file = t / "doctor_docker.jsonl"
            fake_docker = _write_fake_docker_cli(t, log_file, serve_http=True)
            ov = t / "ov" / "site-packages"
            ov.mkdir(parents=True)

            # Uses the REAL robouse.deployment.plan() (NO mock!) under backend='docker' —
            # proves host query_python() is bypassed and --task is forwarded cleanly into the container!
            with patch(
                "pi_rua.envs.deployment.doctor._probe_gpu_and_rendering",
                return_value={"requested_gpu": 0, "nvidia_smi_gpus": []},
            ):
                rep = run_doctor(
                    "robocasa",
                    backend="docker",
                    gpu=0,
                    image_size=64,
                    docker_bin=str(fake_docker),
                    docker_image="robot-gpt/robocasa:latest",
                    overlay_dir=ov,
                    report_path=t / "doctor_docker_report.json",
                )
            self.assertTrue(rep["passed"], json.dumps(rep, indent=2))
            self.assertEqual(rep["backend"], "docker")
            by_name = {s["name"]: s for s in rep["steps"]}
            self.assertEqual(by_name["service_launch"]["detail"]["backend"], "docker")
            self.assertTrue(by_name["service_launch"]["detail"]["container_name"].startswith("robot-gpt-doctor_robocasa_"))
            self.assertTrue(by_name["cleanup_and_port_release"]["detail"]["port_released"])
            self.assertTrue(by_name["cleanup_and_port_release"]["detail"]["container_removed"])
            self.assertFalse(by_name["cleanup_and_port_release"]["detail"]["forced_cleanup"])

            calls = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(any(c[:2] == ["image", "inspect"] for c in calls))
            run_call = next(c for c in calls if c[0] == "run")
            self.assertIn("--task", run_call)
            self.assertIn("--entrypoint", run_call)
            self.assertTrue(any(c[:2] == ["rm", "-f"] for c in calls))
            self.assertTrue(any(c[0] == "inspect" for c in calls))

    def test_dockerfiles_and_optional_harbor_bridge_over_real_environment_service(self) -> None:
        ws = find_workspace_root()
        # 1. Verify Dockerfiles exist, mount /opt/overlay & /opt/assets, and never bake src/
        for fname, expected_pkg in (("robocasa.Dockerfile", "robosuite"), ("calvin.Dockerfile", "pybullet")):
            df = ws / "docker" / fname
            self.assertTrue(df.is_file(), f"Missing {df}")
            text = df.read_text(encoding="utf-8")
            self.assertIn("/opt/overlay", text)
            self.assertIn("/opt/assets", text)
            self.assertIn(expected_pkg, text)
            self.assertNotIn("COPY src/", text, "Workspace code must be mounted read-only via Thin Overlay, never baked!")
            self.assertNotIn('ENTRYPOINT ["/opt/env/bin/python"]', text, "Use CMD instead of ENTRYPOINT to avoid double-python collision!")
        self.assertTrue((ws / "docker" / "README.md").is_file())

        # 2. Verify optional Harbor Bridge is thin (~100 lines) and has ZERO reverse imports in src/
        bridge_path = ws / "docker" / "harbor_bridge" / "adapter.py"
        self.assertTrue(bridge_path.is_file())
        self.assertLessEqual(len(bridge_path.read_text(encoding="utf-8").splitlines()), 130)

        spec = importlib.util.spec_from_file_location("harbor_bridge_adapter", bridge_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        HarborEnvironmentBridge = mod.HarborEnvironmentBridge

        # 3. Exercise HarborEnvironmentBridge against a REAL localhost HTTP EnvironmentService (CALVIN chain)!
        try:
            from .test_calvin_chain import _FIVE_SUBTASKS, _CountingCalvinOracle, _FakeCalvinEnv
        except ImportError:
            from test_calvin_chain import _FIVE_SUBTASKS, _CountingCalvinOracle, _FakeCalvinEnv

        env = _FakeCalvinEnv()
        oracle = _CountingCalvinOracle({"open_drawer"})
        ep = SequentialChainEpisode(env, oracle, _FIVE_SUBTASKS[:2], episode_id="ep_harbor", advance_mode="agent_finish")
        with tempfile.TemporaryDirectory() as tmp:
            info = EpisodeInfo(
                episode_id="ep_harbor",
                task=_FIVE_SUBTASKS[0]["instruction"],
                integration="calvin",
                environment=ep.description,
                metadata=ep.metadata,
                capabilities=["pose", "published_observations", "sequential_chain"],
            )
            svc = EnvironmentService(ep, info, ArtifactStore(Path(tmp) / "artifacts"))
            svc.initialize()
            port = _allocate_ephemeral_port()
            app = FastAPI()
            app.include_router(build_router(svc))
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
            th = threading.Thread(target=server.run, daemon=True)
            th.start()
            deadline = time.monotonic() + 10.0
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.02)
            try:
                bridge = HarborEnvironmentBridge(f"http://127.0.0.1:{port}")
                b_info = bridge.connect()
                self.assertEqual(b_info["episode_id"], "ep_harbor")
                obs = bridge.observe()
                self.assertIn("rgb_static", obs["cameras"])
                env.world_flags["open_drawer"] = True
                step_r = bridge.step(
                    {
                        "kind": "pose",
                        "solver": "native",
                        "arms": {"arm": {"pose": {"position": [0.06, -0.1, 0.55], "quaternion": [1.0, 0.0, 0.0, 0.0]}, "gripper": 1.0}},
                    },
                    expected_state_version=0,
                )
                self.assertEqual(step_r["state_after"]["native_steps"], 1)
                sub_r = bridge.submit_subtask("drawer opened")
                self.assertTrue(sub_r["receipt"]["subtask_passed"])
                self.assertEqual(sub_r["receipt"]["chain_completed_len"], 1)
                bridge.finish(reason="harbor_done", status="success")
                grade = bridge.grade()
                self.assertEqual(grade["chain_completed_len"], 1)
                self.assertAlmostEqual(grade["reward"], 0.5)
                self.assertFalse(grade["oracle_assisted"])
            finally:
                server.should_exit = True
                th.join(timeout=5.0)
                svc.close()

    def test_rewrite_command_for_container_preserves_flags_and_scalars_when_cwd_in_rewrite_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp).resolve()
            assets = t / "assets"
            out = assets / "nested_output"
            chains = t / "chains"
            for d in (assets, out, chains):
                d.mkdir(parents=True)
            # Even if files/dirs matching scalar token names exist in CWD, scalars must NOT be rewritten!
            (assets / "libero_spatial").mkdir()
            (assets / "0").write_text("decoy", encoding="utf-8")
            (assets / "sub").mkdir()
            (assets / "sub" / "ep.npz").write_bytes(b"npz")

            orig_cwd = Path.cwd()
            try:
                os.chdir(assets)
                rewritten = rewrite_command_for_container(
                    [
                        "/host/venv/bin/python",
                        "-m",
                        "pi_rua.envs.adapters.libero.server",
                        "--suite",
                        "libero_spatial",
                        "--suite=libero_spatial",
                        "--task",
                        "0",
                        "--max-steps",
                        "200",
                        "--seed=0",
                        "--empty",
                        "",
                        "--url",
                        "http://127.0.0.1:18785/health",
                        "--repo",
                        "org/nonexistent_dataset",
                        "--host=127.0.0.1",
                        "--worker-python=/host/venv/bin/python",
                        "--assets-dir",
                        str(assets / "task_D"),
                        f"--native-root={assets / 'native'}",
                        "--output-dir",
                        str(out),
                        f"--output-dir={out / 'sub'}",
                        "--rel-dot",
                        "./task_D",
                        "--rel-parent",
                        "../chains/c.json",
                        "--flag-rel=./task_E",
                        "--existing-rel",
                        "sub/ep.npz",
                    ],
                    container_python="/opt/env/bin/python",
                    path_rewrites={
                        assets: "/opt/assets",
                        chains: "/opt/chains",
                        out: str(out),
                    },
                )
            finally:
                os.chdir(orig_cwd)

            self.assertEqual(rewritten[0], "/opt/env/bin/python")
            self.assertEqual(rewritten[rewritten.index("--suite") + 1], "libero_spatial")
            self.assertIn("--suite=libero_spatial", rewritten)
            self.assertEqual(rewritten[rewritten.index("--task") + 1], "0")
            self.assertEqual(rewritten[rewritten.index("--max-steps") + 1], "200")
            self.assertIn("--seed=0", rewritten)
            self.assertEqual(rewritten[rewritten.index("--empty") + 1], "")
            self.assertEqual(rewritten[rewritten.index("--url") + 1], "http://127.0.0.1:18785/health")
            self.assertEqual(rewritten[rewritten.index("--repo") + 1], "org/nonexistent_dataset")
            self.assertIn("--host=0.0.0.0", rewritten)
            self.assertIn("--worker-python=/opt/env/bin/python", rewritten)
            self.assertEqual(rewritten[rewritten.index("--assets-dir") + 1], "/opt/assets/task_D")
            self.assertIn("--native-root=/opt/assets/native", rewritten)
            # output_dir self-mapping wins via longest-prefix over assets
            self.assertEqual(rewritten[rewritten.index("--output-dir") + 1], str(out))
            self.assertIn(f"--output-dir={out / 'sub'}", rewritten)
            self.assertEqual(rewritten[rewritten.index("--rel-dot") + 1], "/opt/assets/task_D")
            self.assertEqual(rewritten[rewritten.index("--rel-parent") + 1], "/opt/chains/c.json")
            self.assertIn("--flag-rel=/opt/assets/task_E", rewritten)
            self.assertEqual(rewritten[rewritten.index("--existing-rel") + 1], "/opt/assets/sub/ep.npz")

            # Also verify when CWD is inside output_dir
            try:
                os.chdir(out)
                rewritten_out = rewrite_command_for_container(
                    ["/host/py", "-m", "dummy", "--suite", "libero_spatial", "--task", "0", "--output-dir", str(out)],
                    path_rewrites={out: str(out)},
                )
            finally:
                os.chdir(orig_cwd)
            self.assertEqual(rewritten_out[rewritten_out.index("--suite") + 1], "libero_spatial")
            self.assertEqual(rewritten_out[rewritten_out.index("--task") + 1], "0")
            self.assertEqual(rewritten_out[rewritten_out.index("--output-dir") + 1], str(out))

    def test_sanitize_container_name_collision_resistance_and_no_empty_pythonpath(self) -> None:
        self.assertEqual(sanitize_container_name("short_run_1"), "robot-gpt-short_run_1")
        long_a = "experiment_libero_spatial_very_long_prefix_shared_48chars_variant_alpha"
        long_b = "experiment_libero_spatial_very_long_prefix_shared_48chars_variant_beta"
        name_a = sanitize_container_name(long_a)
        name_b = sanitize_container_name(long_b)
        self.assertNotEqual(name_a, name_b)
        self.assertEqual(name_a, sanitize_container_name(long_a))
        self.assertLessEqual(len(name_a), len("robot-gpt-") + 48)
        self.assertLessEqual(len(name_b), len("robot-gpt-") + 48)

        with tempfile.TemporaryDirectory() as tmp:
            cmd = build_docker_run_command(
                docker_bin="/usr/bin/docker",
                image="robot-gpt/calvin:latest",
                container_name="robot-gpt-no-overlay",
                run_id="no-overlay",
                port=18785,
                output_dir=Path(tmp),
                container_command=["/opt/env/bin/python", "-m", "dummy"],
                overlay_mount_dir=None,
            )
            self.assertFalse(any(tok.startswith("PYTHONPATH=") for tok in cmd))


if __name__ == "__main__":
    unittest.main()
