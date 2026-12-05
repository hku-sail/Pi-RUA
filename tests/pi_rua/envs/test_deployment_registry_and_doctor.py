"""Tests for Phase 1 deployment registry, decoupled v2 runtimes, uv/cache setup, sunken validation, and 6-step doctor."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import uvicorn
from fastapi import FastAPI

from pi_rua.core.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    Pose,
    StepReceipt,
)
from pi_rua.envs.deployment.config import Recipe, Runtime, validate_deployment
from pi_rua.envs.deployment.doctor import (
    run_doctor,
    validate_capture_frame_and_calibration,
)
from pi_rua.envs.deployment.registry import (
    discover_recipes,
    list_env_specs,
    list_env_statuses,
    resolve_env_spec,
)
from pi_rua.envs.deployment.runtime import (
    RUNTIME_DIR_PREFIX,
    check_python,
    clean_unused_runtimes,
    list_runtimes,
    publish_runtime,
    read_runtime,
    runtime_root,
)
from pi_rua.envs.deployment.setup import Preparation, prepare, rewrite_asset_url
from pi_rua.envs.services.environment.routes import build_router
from pi_rua.envs.services.environment.service import EnvironmentService
from pi_rua.envs.services.environment.snapshots import CameraFrame, CapturedObservation
from pi_rua.runtime.artifacts.store import ArtifactStore


class _SyntheticDoctorBackend:
    """Minimal real EnvironmentBackend supporting fault injection for doctor tests."""

    def __init__(self, *, mode: str = "healthy", size: tuple[int, int] = (64, 64)) -> None:
        self.mode = mode
        self.size = size
        self.state_version = 0
        self.native_steps = 0
        self.pos = [0.2, 0.0, 0.3]
        self.episode_id = "doctor_test_ep"
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name="right",
                    control_frame="panda_hand",
                    grasp_site_description="grasp site",
                    rotation_radius_m=0.05,
                    control=ArmControlCapabilities(commands=["pose"]),
                )
            ],
            cameras=[CameraDescription(name="agentview", role="scene", has_depth=False, has_calibration=True)],
            control_frequency_hz=20.0,
            max_episode_steps=100,
        )

    def build_info(self) -> EpisodeInfo:
        return EpisodeInfo(
            episode_id=self.episode_id,
            task="doctor-smoke-task",
            integration="robouse",
            capabilities=["capture", "pose_step"],
            environment=self.description,
            metadata={"task_id": "doctor-smoke-task"},
        )

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(
            arms={
                "right": ArmState(
                    control_pose=Pose(position=tuple(self.pos), quaternion=(1.0, 0.0, 0.0, 0.0)),
                    gripper=0.0,
                    gripper_command=0.0,
                )
            },
            state_version=self.state_version,
            native_steps=self.native_steps,
            ended=False,
        )

    def validate_commands(self, commands, mode: str) -> None:
        return None

    def capture(self, cameras=None, *, high_resolution: bool = True) -> CapturedObservation:
        h, w = self.size
        if self.mode == "all_black":
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            xs = np.linspace(20, 220, w, dtype=np.uint8)
            ys = np.linspace(30, 200, h, dtype=np.uint8)
            grid_x, grid_y = np.meshgrid(xs, ys)
            rgb = np.stack([grid_x, grid_y, ((grid_x.astype(np.uint16) + grid_y.astype(np.uint16)) // 2).astype(np.uint8)], axis=-1)

        if self.mode == "singular_K":
            k_mat = np.array([[200.0, 200.0, w / 2.0], [200.0, 200.0, w / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            k_mat = np.array([[200.0, 0.0, w / 2.0], [0.0, 200.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        t_mat = np.eye(4, dtype=np.float64)
        t_mat[:3, 3] = [0.5, 0.0, 0.8]
        return CapturedObservation(
            episode_id=self.episode_id,
            state_version=self.state_version,
            captured_at=0.0,
            state=self.read_state().model_dump(mode="json"),
            cameras={"agentview": CameraFrame(rgb=rgb, intrinsic_K=k_mat, T_world_from_optical=t_mat)},
        )

    def step_pose(self, command) -> StepReceipt:
        self.state_version += 1
        self.native_steps += 1
        arm_cmd = next(iter(command.arms.values()))
        self.pos = list(arm_cmd.pose.position)
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"ok": True})

    def step_joints(self, command) -> StepReceipt:
        raise NotImplementedError

    def step_native(self, command) -> StepReceipt:
        raise NotImplementedError

    def preview_joints(self, commands):
        return {}

    def finish(self, reason: str, status: str | None = None) -> dict:
        return {"accepted": True, "task_success": True, "reason": reason, "status": status or "success"}

    def close(self) -> None:
        return None


class _InProcessHttpDeployment:
    """Runs a real EnvironmentService over TCP localhost so doctor tests exercise the full HTTP client & port release."""

    def __init__(self, args, adapter, output, run_id, *, mode: str = "healthy", size: tuple[int, int] = (64, 64)) -> None:
        self.args = args
        self.output = Path(output)
        self.run_id = run_id
        self.mode = mode
        self.size = size
        self.url = f"http://127.0.0.1:{args.port}"
        self.record: dict = {"run_id": run_id, "owned": True, "state": "preparing"}
        self.info: dict | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._closed = False

    def start(self):
        self.output.mkdir(parents=True, exist_ok=True)
        store = ArtifactStore(self.output / "artifacts")
        backend = _SyntheticDoctorBackend(mode=self.mode, size=self.size)
        svc = EnvironmentService(backend, backend.build_info(), store)
        svc.initialize()
        app = FastAPI()
        app.include_router(build_router(svc))
        config = uvicorn.Config(app, host="127.0.0.1", port=int(self.args.port), log_level="error")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        import time

        deadline = time.monotonic() + 10.0
        while not self._server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self._server.started:
            raise RuntimeError("Synthetic HTTP service failed to start")
        self.info = {"integration": "robouse", "episode_id": "doctor_test_ep"}
        self.record.update(state="ready", url=self.url)
        return self

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.record.update(closed=True, forced_cleanup=False)


class DeploymentRegistryAndDoctorTests(unittest.TestCase):
    def test_registry_discovers_all_recipes_and_resolves_short_aliases(self) -> None:
        discovered = discover_recipes()
        for expected in ("libero", "robocasa", "maniskill_gpu", "mujoco", "robodojo"):
            self.assertIn(expected, discovered, f"Missing auto-discovered alias {expected!r}")
        # Shared base fragment without 'name' must not be registered
        self.assertNotIn("base", discovered)

        libero_spec = resolve_env_spec("libero")
        self.assertEqual(libero_spec.integration, "libero")
        self.assertIsNone(libero_spec.runtime_profile)
        self.assertEqual(resolve_env_spec("libero-native"), libero_spec)

        for retired in ("robouse_libero", "robouse-libero", "robouse:libero", "robouse_robocasa", "robouse-robocasa", "robouse:robocasa"):
            with self.assertRaises(KeyError):
                resolve_env_spec(retired)

        mujoco_spec = resolve_env_spec("mujoco")
        self.assertEqual(mujoco_spec.integration, "robouse")
        self.assertEqual(mujoco_spec.runtime_profile, "mujoco")
        self.assertEqual(resolve_env_spec("robouse-mujoco"), mujoco_spec)
        self.assertEqual(resolve_env_spec("robouse:mujoco"), mujoco_spec)

        robolab_spec = resolve_env_spec("robolab")
        self.assertEqual(robolab_spec.integration, "robolab")
        self.assertIsNone(robolab_spec.runtime_profile)

        with self.assertRaises(KeyError):
            resolve_env_spec("nonexistent_benchmark_xyz")

        with tempfile.TemporaryDirectory() as tmp:
            statuses = list_env_statuses(Path(tmp))
            self.assertEqual(len(statuses), len(list_env_specs()))
            self.assertTrue(all(not r["installed"] for r in statuses))

    def test_runtime_root_decoupled_from_harness_version_and_clean_unused_runtimes(self) -> None:
        spec = resolve_env_spec("libero")
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "cache"
            args = SimpleNamespace(cache_dir=cdir)
            rroot = runtime_root(args, spec.recipe)
            self.assertEqual(rroot.name, f"{RUNTIME_DIR_PREFIX}-{spec.recipe.digest[:16]}")

            # Publish a v2 decoupled base-venv runtime
            rt = Runtime(
                name=spec.recipe.name,
                python=sys.executable,
                recipe_digest=spec.recipe.digest,
                package_version="base-venv",
                root=rroot,
                data={"profile": "libero", "base_venv_only": True},
                environment={"MUJOCO_GL": "egl"},
            )
            publish_runtime(rt, {"ok": True, "base_venv_only": True})

            # Bumping pi_rua.__version__ must NOT change runtime_root or invalidate read_runtime()!
            with patch("pi_rua.envs.deployment.runtime.__version__", "9.9.9+bumped"):
                self.assertEqual(runtime_root(args, spec.recipe), rroot)
                loaded = read_runtime(args, spec.recipe)
                self.assertEqual(loaded.python, sys.executable)
                self.assertTrue(loaded.data["base_venv_only"])

            # list_runtimes & list_env_statuses see the installed runtime
            rts = list_runtimes(cdir)
            self.assertEqual(len(rts), 1)
            self.assertTrue(rts[0]["base_venv_only"])
            statuses = {r["alias"]: r for r in list_env_statuses(cdir)}
            self.assertTrue(statuses["libero"]["installed"])

            # Create a stale runtime directory with an old digest; clean_unused_runtimes removes ONLY the stale one
            stale_dir = cdir / spec.recipe.name / "v2-0000000000000000"
            stale_dir.mkdir(parents=True)
            (stale_dir / "runtime.json").write_text(
                json.dumps({"schema_version": 2, "name": spec.recipe.name, "recipe_digest": "0" * 64, "root": str(stale_dir), "python": sys.executable})
            )
            dry = clean_unused_runtimes(cdir, dry_run=True)
            self.assertEqual(dry["deleted"], [str(stale_dir)])
            self.assertTrue(stale_dir.is_dir())
            real = clean_unused_runtimes(cdir, dry_run=False)
            self.assertEqual(real["deleted"], [str(stale_dir)])
            self.assertFalse(stale_dir.exists())
            self.assertTrue(rroot.is_dir())

    def test_setup_asset_mirror_rewrite_local_cache_sha256_tamper_and_clean_base_venv(self) -> None:
        # 1. URL mirror longest-prefix rewriting + env var merge
        old_map = os.environ.get("ROBOT_GPT_ASSET_MIRROR_MAP")
        try:
            os.environ["ROBOT_GPT_ASSET_MIRROR_MAP"] = json.dumps({"https://github.com/": "https://mirror.local/gh/"})
            self.assertEqual(
                rewrite_asset_url("https://github.com/robocasa/robocasa.git"),
                "https://mirror.local/gh/robocasa/robocasa.git",
            )
            self.assertEqual(
                rewrite_asset_url(
                    "https://utexas.box.com/shared/static/abc.zip",
                    {"https://utexas.box.com/shared/static/": "https://internal.mirror/box/"},
                ),
                "https://internal.mirror/box/abc.zip",
            )
        finally:
            if old_map is None:
                os.environ.pop("ROBOT_GPT_ASSET_MIRROR_MAP", None)
            else:
                os.environ["ROBOT_GPT_ASSET_MIRROR_MAP"] = old_map

        # 2. local_asset_cache hit + SHA256 tamper rejection (zero network!)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cache_assets = t / "asset_cache"
            cache_assets.mkdir()
            valid_zip = cache_assets / "textures.zip"
            with zipfile.ZipFile(valid_zip, "w") as zf:
                zf.writestr("wood/albedo.txt", "ok")
            good_sha = hashlib.sha256(valid_zip.read_bytes()).hexdigest()

            recipe = Recipe("dummy-env", __name__, "dummy.toml", {"name": "dummy-env"}, "a" * 64)
            args = SimpleNamespace(
                runtime_env=[],
                setup_timeout_s=60,
                local_asset_cache=cache_assets,
                asset_mirrors={},
                wheel=None,
                python=None,
            )
            prep = Preparation(args, recipe, t / "rt_root", report=None)
            extract_dir = t / "extracted"
            # Should extract directly from local_asset_cache without calling urlopen!
            with patch("urllib.request.urlopen", side_effect=AssertionError("Must not hit network on cache hit")):
                prep.download_zip("https://utexas.box.com/shared/static/nope.zip", good_sha, extract_dir, asset_name="textures")
            self.assertEqual((extract_dir / "wood" / "albedo.txt").read_text(), "ok")

            # Tamper with local cached zip -> MUST raise ValueError (checksum mismatch), NEVER silently accept!
            valid_zip.write_bytes(b"corrupted zip bytes")
            with self.assertRaises(ValueError) as ctx:
                prep.download_zip("https://utexas.box.com/shared/static/nope.zip", good_sha, t / "extracted2", asset_name="textures")
            self.assertIn("checksum mismatch", str(ctx.exception).lower())

        # 3. Default prepare() builds a clean base venv WITHOUT installing pi-rua into it
        real_py = os.path.realpath(sys.executable)

        class _DummyAdapter:
            def recipe(self, a):
                return Recipe("dummy-base-only", __name__, "dummy.toml", {"name": "dummy-base-only", "python": real_py, "skip_runtime_deps": True}, "b" * 64)

            def prepare(self, ctx):
                ctx.data["marker"] = "prepared"

            def verify(self, rt):
                return check_python(rt.python, ["json"], require_harness=not rt.data.get("base_venv_only", False))

        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "cache"
            args = SimpleNamespace(
                command="setup",
                cache_dir=cdir,
                runtime_python=None,
                native_root=None,
                assets_dir=None,
                checkpoint=None,
                checkpoint_sha256=None,
                worker_python=None,
                python=real_py,
                wheel=None,
                runtime_env=[],
                setup_timeout_s=120,
                force=False,
                install_harness=False,
            )
            rt = prepare(args, _DummyAdapter(), report=None)
            self.assertTrue(rt.data["base_venv_only"])
            self.assertEqual(rt.package_version, "base-venv")
            # Confirm pi_rua is NOT installed in the base venv!
            res = subprocess.run(
                [rt.python, "-c", "import pi_rua"],
                env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0, "Base venv must not contain self-developed pi_rua")

    def test_validate_deployment_delegates_integration_specific_checks_to_adapter(self) -> None:
        # RoboUse rejects --assets-dir via robouse.deployment.validate (not hardcoded in deployment/config.py)
        with self.assertRaises(ValueError) as ctx1:
            validate_deployment(
                SimpleNamespace(
                    command="deploy",
                    service="env",
                    integration="robouse",
                    runtime_profile="libero",
                    assets_dir=Path("/tmp/some_assets"),
                    task="libero-goal-7",
                    deploy_gpu=0,
                    port=18780,
                )
            )
        self.assertIn("--assets-dir", str(ctx1.exception))

        # RoboDojo rejects --camera-extrinsics via robodojo.deployment.validate
        with self.assertRaises(ValueError) as ctx2:
            validate_deployment(
                SimpleNamespace(
                    command="deploy",
                    service="env",
                    integration="robodojo",
                    task="demo",
                    camera_extrinsics=False,
                    deploy_gpu=0,
                    port=18760,
                )
            )
        self.assertIn("--camera-extrinsics", str(ctx2.exception))

        # Custom future integration can accept --camera-calibration / --assets-dir without editing deployment/config.py!
        called: list[str] = []

        class _CustomAdapter:
            @staticmethod
            def validate(a):
                called.append(f"{a.integration}:{a.assets_dir}:{a.camera_calibration}")

        with patch("pi_rua.envs.deployment.config.adapter_for", return_value=_CustomAdapter):
            validate_deployment(
                SimpleNamespace(
                    command="deploy",
                    service="env",
                    integration="future_sim",
                    assets_dir=Path("/tmp/future_assets"),
                    camera_calibration=True,
                    camera_extrinsics=True,
                    deploy_gpu=0,
                    port=18888,
                )
            )
        self.assertEqual(called, ["future_sim:/tmp/future_assets:True"])

    def test_doctor_validation_catches_size_mismatch_black_frame_singular_K_and_bad_R(self) -> None:
        good_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        good_rgb[:, :, 0] = np.arange(64, dtype=np.uint8)[None, :]
        good_rgb[:, :, 1] = np.arange(64, dtype=np.uint8)[:, None]
        good_k = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        good_t = np.eye(4, dtype=np.float64)

        m = validate_capture_frame_and_calibration(
            good_rgb, camera_name="cam0", expected_size=64, intrinsic_K=good_k, extrinsics_T=good_t, has_calibration=True
        )
        self.assertEqual(m["shape"], [64, 64, 3])
        self.assertAlmostEqual(m["det_R"], 1.0)

        # Wrong size
        with self.assertRaises(ValueError):
            validate_capture_frame_and_calibration(good_rgb, expected_size=320, intrinsic_K=good_k, extrinsics_T=good_t)
        # All black
        with self.assertRaises(ValueError):
            validate_capture_frame_and_calibration(np.zeros((64, 64, 3), dtype=np.uint8), expected_size=64, intrinsic_K=good_k)
        # All white
        with self.assertRaises(ValueError):
            validate_capture_frame_and_calibration(np.full((64, 64, 3), 255, dtype=np.uint8), expected_size=64, intrinsic_K=good_k)
        # Singular K
        bad_k = np.array([[100.0, 0.0, 32.0], [100.0, 0.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            validate_capture_frame_and_calibration(good_rgb, expected_size=64, intrinsic_K=bad_k, extrinsics_T=good_t)
        # Improper reflection det(R) == -1
        bad_t = np.eye(4, dtype=np.float64)
        bad_t[0, 0] = -1.0
        with self.assertRaises(ValueError):
            validate_capture_frame_and_calibration(good_rgb, expected_size=64, intrinsic_K=good_k, extrinsics_T=bad_t)

    def test_run_doctor_six_steps_end_to_end_pass_and_fault_interception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            report_ok = t / "doctor_ok.json"

            # Patch check_python & _probe_gpu_and_rendering so this test runs purely offline on any host,
            # while Steps 4, 5, 6 execute real Deployment + HTTP EnvironmentClient + port release!
            with (
                patch("pi_rua.envs.deployment.doctor.check_python", return_value={"python": "3.11", "package_version": "test"}),
                patch("pi_rua.envs.deployment.doctor._probe_gpu_and_rendering", return_value={"requested_gpu": 0, "nvidia_smi_gpus": []}),
            ):
                # 1. Healthy 6-step pass
                rep = run_doctor(
                    "libero",
                    runtime_python=sys.executable,
                    task="libero-goal-7",
                    image_size=64,
                    report_path=report_ok,
                    deployment_factory=lambda a, ad, out, rid: _InProcessHttpDeployment(a, ad, out, rid, mode="healthy", size=(64, 64)),
                )
                self.assertTrue(rep["passed"], json.dumps(rep, indent=2))
                self.assertEqual([s["name"] for s in rep["steps"]], [
                    "interpreter_and_imports",
                    "gpu_and_rendering",
                    "assets_integrity",
                    "service_launch",
                    "episode_contract_smoke",
                    "cleanup_and_port_release",
                ])
                self.assertTrue(report_ok.is_file())

                # 2. Size mismatch intercepted at step 5 while step 6 STILL releases port cleanly
                rep_sz = run_doctor(
                    "libero",
                    runtime_python=sys.executable,
                    task="libero-goal-7",
                    image_size=320,
                    deployment_factory=lambda a, ad, out, rid: _InProcessHttpDeployment(a, ad, out, rid, mode="healthy", size=(64, 64)),
                )
                self.assertFalse(rep_sz["passed"])
                by_name = {s["name"]: s for s in rep_sz["steps"]}
                self.assertEqual(by_name["episode_contract_smoke"]["status"], "failed")
                self.assertIn("image size mismatch", by_name["episode_contract_smoke"]["error"])
                self.assertEqual(by_name["cleanup_and_port_release"]["status"], "passed")

                # 3. All-black frame intercepted
                rep_blk = run_doctor(
                    "libero",
                    runtime_python=sys.executable,
                    task="libero-goal-7",
                    image_size=64,
                    deployment_factory=lambda a, ad, out, rid: _InProcessHttpDeployment(a, ad, out, rid, mode="all_black", size=(64, 64)),
                )
                self.assertFalse(rep_blk["passed"])
                self.assertIn("all-black", {s["name"]: s for s in rep_blk["steps"]}["episode_contract_smoke"]["error"])

                # 4. Singular K intercepted
                rep_k = run_doctor(
                    "libero",
                    runtime_python=sys.executable,
                    task="libero-goal-7",
                    image_size=64,
                    deployment_factory=lambda a, ad, out, rid: _InProcessHttpDeployment(a, ad, out, rid, mode="singular_K", size=(64, 64)),
                )
                self.assertFalse(rep_k["passed"])
                self.assertIn("singular", {s["name"]: s for s in rep_k["steps"]}["episode_contract_smoke"]["error"])

    def test_round1_regressions_service_runtimes_uv_check_docker_worker_bind_and_assets(self) -> None:
        from pi_rua.envs.deployment.doctor import _check_assets, _probe_gpu_and_rendering
        from pi_rua.envs.deployment.registry import discover_service_recipe_digests
        from pi_rua.envs.deployment.setup import _matches_dependency_exception, _parse_uv_check_lines

        # 1. clean_unused_runtimes preserves sam3 service runtimes AND protected_roots (overlay base venvs)
        svc_digests = discover_service_recipe_digests()
        self.assertGreaterEqual(len(svc_digests), 1)
        svc_digest = next(iter(svc_digests))
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "cache"
            svc_rt = cdir / "sam3" / f"{RUNTIME_DIR_PREFIX}-{svc_digest[:16]}"
            svc_rt.mkdir(parents=True)
            (svc_rt / "runtime.json").write_text(
                json.dumps({"schema_version": 2, "name": "sam3", "recipe_digest": svc_digest, "root": str(svc_rt), "python": sys.executable})
            )
            prot_rt = cdir / "robouse-libero" / f"{RUNTIME_DIR_PREFIX}-1111111111111111"
            (prot_rt / "venv").mkdir(parents=True)
            (prot_rt / "runtime.json").write_text(
                json.dumps({"schema_version": 2, "name": "robouse-libero", "recipe_digest": "1" * 64, "root": str(prot_rt), "python": sys.executable})
            )
            # Malformed runtime.json must not crash list_runtimes()
            bad_rt = cdir / "broken" / "v2-deadbeef"
            bad_rt.mkdir(parents=True)
            (bad_rt / "runtime.json").write_text("[]")
            self.assertGreaterEqual(len(list_runtimes(cdir)), 2)

            cleaned = clean_unused_runtimes(cdir, protected_roots={prot_rt / "venv"}, dry_run=False)
            self.assertTrue(svc_rt.is_dir(), "Active service runtime must not be deleted!")
            self.assertTrue(prot_rt.is_dir(), "Overlay-referenced base venv must not be deleted!")
            self.assertIn(str(bad_rt), cleaned["deleted"])

        # 2. uv pip check output normalization matches pip-style dependency_exceptions
        uv_out = (
            "Using Python 3.11.2 environment at: /tmp/venv\n"
            "Checked 42 packages in 15ms\n"
            "Found 1 incompatibility\n"
            "The package `rerun-sdk` requires `numpy>=2`, but `1.26.4` is installed.\n"
        )
        parsed = _parse_uv_check_lines(uv_out)
        self.assertEqual(len(parsed), 1)
        self.assertTrue(
            _matches_dependency_exception(
                parsed[0],
                ["rerun-sdk 0.26.2 has requirement numpy>=2, but you have numpy 1.26.4."],
            )
        )

        # 3. HF_ENDPOINT handles trailing slash in asset_mirrors AND snapshot local cache filters by patterns
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            lcache = t / "lcache"
            hf_dir = lcache / "hf" / "org__ds@rev123"
            (hf_dir / "Assets" / "Robots").mkdir(parents=True)
            (hf_dir / "Assets" / "Robots" / "a.urdf").write_text("urdf")
            (hf_dir / "Other" / "skip.txt").mkdir(parents=True)
            (hf_dir / "Other" / "skip.txt" / "x").write_text("no")
            rec = Recipe("dummy", __name__, "d.toml", {"name": "dummy"}, "c" * 64)
            prep = Preparation(
                SimpleNamespace(
                    runtime_env=[],
                    setup_timeout_s=30,
                    local_asset_cache=lcache,
                    asset_mirrors={"https://huggingface.co/": "https://hf-mirror.example/"},
                    wheel=None,
                    python=None,
                ),
                rec,
                t / "root",
                report=None,
            )
            self.assertEqual(prep.environment["HF_ENDPOINT"], "https://hf-mirror.example")
            out_snap = t / "snap"
            prep.snapshot("org/ds", "rev123", out_snap, patterns=["Assets/**"])
            self.assertTrue((out_snap / "Assets" / "Robots" / "a.urdf").is_file())
            self.assertFalse((out_snap / "Other").exists())

        # 4. doctor with --backend docker fails cleanly at Step 1 when docker binary is absent
        with patch("shutil.which", return_value=None):
            rep_docker = run_doctor("libero", backend="docker")
            self.assertFalse(rep_docker["passed"])
            self.assertEqual(rep_docker["steps"][0]["name"], "interpreter_and_imports")
            self.assertIn("Docker CLI", rep_docker["steps"][0]["error"])

        # 5. doctor Step 3 raises on missing robocasa assets & Step 5 rejects missing extrinsics when require_extrinsics=True
        casa_spec = resolve_env_spec("robocasa")
        with tempfile.TemporaryDirectory() as tmp:
            empty_rt = SimpleNamespace(root=Path(tmp), environment={}, data={"profile": "robocasa"})
            with self.assertRaises(FileNotFoundError):
                _check_assets(casa_spec, empty_rt, SimpleNamespace())

        good_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        good_rgb[:, :, 0] = np.arange(32, dtype=np.uint8)[None, :]
        good_k = np.array([[50.0, 0.0, 16.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]])
        with self.assertRaises(ValueError):
            validate_capture_frame_and_calibration(
                good_rgb, intrinsic_K=good_k, extrinsics_T=None, has_calibration=True, require_extrinsics=True
            )

        # 6. doctor GPU probe checks CUDA_VISIBLE_DEVICES bounds and splits VK_ICD_FILENAMES by os.pathsep
        old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            with self.assertRaises(ValueError):
                _probe_gpu_and_rendering(1, {})
            with tempfile.TemporaryDirectory() as tmp:
                icd1 = Path(tmp) / "a.json"
                icd2 = Path(tmp) / "b.json"
                icd1.write_text("{}")
                icd2.write_text("{}")
                res_gpu = _probe_gpu_and_rendering(0, {"VK_ICD_FILENAMES": f"{icd1}{os.pathsep}{icd2}"})
                self.assertEqual(res_gpu["selected_cuda_device"], "0")
        finally:
            if old_cuda is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda

        # 7. doctor binds BOTH runtime_python and worker_python on clean base_venv_only runtimes and writes doctor_report.json
        maniskill_spec = resolve_env_spec("maniskill_cpu")
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cdir = t / "cache"
            rroot = runtime_root(SimpleNamespace(cache_dir=cdir), maniskill_spec.recipe)
            rt = Runtime(
                name=maniskill_spec.recipe.name,
                python=sys.executable,
                recipe_digest=maniskill_spec.recipe.digest,
                package_version="base-venv",
                root=rroot,
                data={"profile": "maniskill_cpu", "base_venv_only": True, "worker_python": sys.executable},
                environment={"MUJOCO_GL": "egl"},
            )
            publish_runtime(rt, {"ok": True})

            # Without overlay_binder -> fails fast at Step 1 instructing './exp rebuild'
            rep_no_ov = run_doctor("maniskill_cpu", cache_dir=cdir)
            self.assertFalse(rep_no_ov["passed"])
            self.assertIn("./exp rebuild", rep_no_ov["steps"][0]["error"])
            self.assertTrue(Path(rep_no_ov["report_path"]).is_file())

            # With overlay_binder -> binds both runtime_python and worker_python to DISTINCT bound path!
            bound_py = t / "overlay_bound_python"
            os.symlink(sys.executable, bound_py)
            bound_calls: list[tuple[Path, str]] = []
            seen_runtime: list[Path | None] = []
            seen_worker: list[Path | None] = []

            def _fake_binder(py: Path, lbl: str) -> Path:
                bound_calls.append((py, lbl))
                return bound_py

            def _capture_dep(a, ad, out, rid):
                seen_runtime.append(a.runtime_python)
                seen_worker.append(a.worker_python)
                return _InProcessHttpDeployment(a, ad, out, rid, mode="healthy", size=(64, 64))

            with (
                patch("pi_rua.envs.deployment.doctor.check_python", return_value={"python": "3.11", "package_version": "test"}),
                patch("pi_rua.envs.deployment.doctor._probe_gpu_and_rendering", return_value={"requested_gpu": 0, "nvidia_smi_gpus": []}),
            ):
                rep_bound = run_doctor(
                    "maniskill_cpu",
                    cache_dir=cdir,
                    image_size=64,
                    task="maniskill-pick-cube",
                    overlay_binder=_fake_binder,
                    deployment_factory=_capture_dep,
                )
            self.assertTrue(rep_bound["passed"], json.dumps(rep_bound, indent=2))
            self.assertEqual(len(bound_calls), 1)
            self.assertEqual(seen_runtime, [bound_py])
            self.assertEqual(seen_worker, [bound_py])
            self.assertNotEqual(bound_py, Path(sys.executable))
            self.assertTrue(Path(rep_bound["report_path"]).is_file())

        # 8. perception & robodojo verify() honor base_venv_only=True (pass require_harness=False)
        from pi_rua.envs.services.perception import deployment as perc_dep

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "sam3.pt"
            ckpt.write_bytes(b"weights")
            rt_p = Runtime("sam3", sys.executable, "d" * 64, "base-venv", Path(tmp), {"checkpoint": str(ckpt), "base_venv_only": True})
            with patch("pi_rua.envs.services.perception.deployment.check_python", return_value={"python": "3.11"}) as mock_cp:
                perc_dep.verify(rt_p)
            self.assertFalse(mock_cp.call_args.kwargs["require_harness"])

        # 9. robouse.catalog() on base_venv_only=True runs tasks.load() inside runtime.python (not host!)
        #    so admitted maniskill tasks are retained and unadmitted tasks are rejected even when host lacks robouse.
        from pi_rua.envs.adapters.robouse import deployment as robouse_dep

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
            fake_base = t / "robouse_base"
            real_py = os.path.realpath(sys.executable)
            subprocess.run([uv_bin, "venv", "--python", real_py, str(fake_base)], capture_output=True, check=True)
            base_py = fake_base / "bin" / "python"
            sp = next((fake_base / "lib").glob("python*/site-packages"))
            # Install fake robouse==0.4.1 with bundled tasks (1 admitted maniskill + 1 unadmitted maniskill)
            (sp / "robouse-0.4.1.dist-info").mkdir()
            (sp / "robouse-0.4.1.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: robouse\nVersion: 0.4.1\n")
            (sp / "robouse" / "backends" / "maniskill").mkdir(parents=True)
            (sp / "robouse" / "core").mkdir(parents=True)
            (sp / "robouse" / "__init__.py").write_text("")
            (sp / "robouse" / "backends" / "__init__.py").write_text("")
            (sp / "robouse" / "backends" / "maniskill" / "__init__.py").write_text("")
            (sp / "robouse" / "backends" / "maniskill" / "backend.py").write_text("TASKS = {'PickCube-v1': {}}\n")
            (sp / "robouse" / "core" / "__init__.py").write_text("")
            (sp / "robouse" / "core" / "prompts.py").write_text("ROBO_USAGE = ''\nEMBODIED_USAGE = ''\n")
            tasks_root = t / "bundled_tasks"
            (tasks_root / "good_ms").mkdir(parents=True)
            (tasks_root / "good_ms" / "task.md").write_text("good\n")
            (tasks_root / "bad_ms").mkdir(parents=True)
            (tasks_root / "bad_ms" / "task.md").write_text("bad\n")
            (sp / "robouse" / "tasks.py").write_text(
                "from pathlib import Path\n"
                "from types import SimpleNamespace\n"
                f"def bundled_tasks_root(): return Path({str(tasks_root)!r})\n"
                "def load_task(p):\n"
                "    p = Path(p)\n"
                "    if p.name == 'good_ms':\n"
                "        return SimpleNamespace(id='maniskill-pick-cube', instruction='do it', spec={'backend': 'maniskill', 'env': 'PickCube-v1'})\n"
                "    return SimpleNamespace(id='maniskill-unadmitted', instruction='nope', spec={'backend': 'maniskill', 'env': 'UnknownTask'})\n"
            )
            rt_ms = Runtime(
                "robouse-maniskill_cpu",
                str(base_py),
                "e" * 64,
                "base-venv",
                t,
                {"profile": "maniskill_cpu", "base_venv_only": True},
            )
            found_tasks = robouse_dep.catalog(rt_ms)
            self.assertIn("maniskill-pick-cube", found_tasks)
            self.assertNotIn("maniskill-unadmitted", found_tasks)

    def test_run_doctor_respects_adapter_seed_and_depth_overrides(self) -> None:
        captured_args: list[SimpleNamespace] = []

        def _capture_deployment(a, ad, out, rid):
            captured_args.append(a)
            return _InProcessHttpDeployment(a, ad, out, rid, mode="healthy", size=(64, 64))

        class _OverrideDoctorAdapter:
            @staticmethod
            def verify_assets(rt):
                return {"ok": True}

            @staticmethod
            def doctor_task(rt):
                return {"task": "custom-smoke", "seed": 42, "depth": True}

            @staticmethod
            def validate(a):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "doctor_override.json"
            with (
                patch("pi_rua.envs.deployment.doctor.check_python", return_value={"python": "3.11", "package_version": "test"}),
                patch("pi_rua.envs.deployment.doctor._probe_gpu_and_rendering", return_value={"requested_gpu": 0, "nvidia_smi_gpus": []}),
                patch("pi_rua.envs.deployment.doctor.adapter_for", return_value=_OverrideDoctorAdapter),
                patch("pi_rua.envs.deployment.config.adapter_for", return_value=_OverrideDoctorAdapter),
            ):
                rep = run_doctor(
                    "libero",
                    runtime_python=sys.executable,
                    image_size=64,
                    report_path=report_path,
                    deployment_factory=_capture_deployment,
                )
            self.assertTrue(rep["passed"], json.dumps(rep, indent=2))
            self.assertEqual(len(captured_args), 1)
            self.assertEqual(captured_args[0].task, "custom-smoke")
            self.assertEqual(captured_args[0].seed, 42)
            self.assertTrue(captured_args[0].depth)

    def test_run_doctor_preserves_explicit_task_and_extra_doctor_args_defaults(self) -> None:
        captured_args: list[SimpleNamespace] = []

        def _capture_deployment(a, ad, out, rid):
            captured_args.append(a)
            return _InProcessHttpDeployment(a, ad, out, rid, mode="healthy", size=(64, 64))

        class _ExtraDefaultsAdapter:
            @staticmethod
            def verify_assets(rt):
                return {"ok": True}

            @staticmethod
            def doctor_task(rt):
                return {
                    "task": "adapter-default-task",
                    "task_dir": "/adapter/default/tasks",
                    "native_root": "/adapter/default/native",
                    "assets_dir": "/adapter/default/assets",
                    "image_size": 64,
                }

            @staticmethod
            def validate(a):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            with (
                patch("pi_rua.envs.deployment.doctor.check_python", return_value={"python": "3.11", "package_version": "test"}),
                patch("pi_rua.envs.deployment.doctor._probe_gpu_and_rendering", return_value={"requested_gpu": 0, "nvidia_smi_gpus": []}),
                patch("pi_rua.envs.deployment.doctor.adapter_for", return_value=_ExtraDefaultsAdapter),
                patch("pi_rua.envs.deployment.config.adapter_for", return_value=_ExtraDefaultsAdapter),
            ):
                # 1. Explicit task is NOT overwritten by adapter default, while unset native_root/assets_dir/image_size inherit adapter defaults
                rep1 = run_doctor(
                    "libero",
                    runtime_python=sys.executable,
                    task="explicit-task-name",
                    report_path=t / "doctor_1.json",
                    deployment_factory=_capture_deployment,
                )
                self.assertTrue(rep1["passed"], json.dumps(rep1, indent=2))
                self.assertEqual(captured_args[-1].task, "explicit-task-name")
                self.assertEqual(captured_args[-1].task_dir, Path("/adapter/default/tasks"))
                self.assertEqual(captured_args[-1].native_root, "/adapter/default/native")
                self.assertEqual(captured_args[-1].assets_dir, "/adapter/default/assets")
                self.assertEqual(captured_args[-1].image_size, 64)

                # 2. Explicit native_root / assets_dir / task_dir override adapter defaults
                explicit_native = t / "my_native"
                explicit_assets = t / "my_assets"
                explicit_tasks = t / "my_tasks"
                explicit_native.mkdir()
                explicit_assets.mkdir()
                explicit_tasks.mkdir()
                rep2 = run_doctor(
                    "libero",
                    runtime_python=sys.executable,
                    task_dir=explicit_tasks,
                    native_root=explicit_native,
                    assets_dir=explicit_assets,
                    image_size=64,
                    report_path=t / "doctor_2.json",
                    deployment_factory=_capture_deployment,
                )
                self.assertTrue(rep2["passed"], json.dumps(rep2, indent=2))
                self.assertEqual(captured_args[-1].task, "adapter-default-task")
                self.assertEqual(captured_args[-1].task_dir, explicit_tasks)
                self.assertEqual(captured_args[-1].native_root, explicit_native.resolve())
                self.assertEqual(captured_args[-1].assets_dir, explicit_assets.resolve())


if __name__ == "__main__":
    unittest.main()
