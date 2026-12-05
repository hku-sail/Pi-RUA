"""Tests for Phase 3 RoboCasa multi-view kitchen integration, 3-pack asset SHA256 verification, fixed-orientation MotionExecutor, and dual-robosuite isolation."""

from __future__ import annotations

import hashlib
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from exp_runner.config import (
    build_episode_command,
    expand_units,
    find_workspace_root,
    read_yaml,
    resolve_benchmark_env,
)
from exp_runner.harness import freeze_experiment_harness, resolve_experiment_harness

from pi_rua.core.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    Pose,
    RequestRejected,
    StepReceipt,
)
from pi_rua.embodied.manipulation.contracts import GripperRequest, HoldRequest, MoveRequest
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.embodied.manipulation.pose import quaternion_distance, quaternion_to_rpy, rpy_to_quaternion
from pi_rua.envs.adapters.robocasa import deployment as robocasa_dep
from pi_rua.envs.adapters.robouse import deployment as robouse_dep
from pi_rua.envs.deployment.config import Runtime
from pi_rua.envs.deployment.doctor import _build_safe_smoke_step, run_doctor
from pi_rua.envs.deployment.registry import resolve_env_spec
from pi_rua.envs.deployment.runtime import publish_runtime, runtime_root
from pi_rua.envs.deployment.setup import (
    Preparation,
    rewrite_asset_url,
    runtime_third_party_dependencies,
)


class _StrictRoboCasaMotionBackend:
    """Simulated RoboCasa fixed-rotation backend enforcing the real 0.03 rad target_quaternion guard."""

    def __init__(self) -> None:
        self.target_q = (0.0, 1.0, 0.0, 0.0)
        # Simulate 0.08 rad (> 0.03 rad tolerance!) measured orientation drift on the PandaOmron arm.
        self.measured_q = tuple(rpy_to_quaternion([math.pi, 0.08, 0.0]).tolist())
        assert quaternion_distance(self.measured_q, self.target_q) > 0.05
        self.pos = np.array([0.20, 0.10, 0.90], dtype=float)
        self.gripper_cmd = 1.0
        self.steps = 0
        self.seen_commands = []
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name="arm",
                    control_frame="robocasa_tcp",
                    grasp_site_description="tcp",
                    rotation_radius_m=0.15,
                    control=ArmControlCapabilities(
                        commands=["pose"], rotation="fixed", rotation_reference="target"
                    ),
                )
            ],
            cameras=[
                CameraDescription(name="robot0_agentview_left", role="scene", has_depth=False, has_calibration=True),
                CameraDescription(name="robot0_agentview_right", role="scene", has_depth=False, has_calibration=True),
                CameraDescription(name="robot0_eye_in_hand", role="wrist", has_depth=False, has_calibration=True),
            ],
            control_frequency_hz=20.0,
            max_episode_steps=400,
        )

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(
            arms={
                "arm": ArmState(
                    control_pose=Pose(position=tuple(self.pos.tolist()), quaternion=self.measured_q),
                    gripper=0.92,  # deliberately distinct from gripper_command
                    gripper_command=self.gripper_cmd,
                    metadata={"target_quaternion": list(self.target_q)},
                )
            },
            state_version=self.steps,
            native_steps=self.steps,
            ended=False,
        )

    def step_pose(self, command) -> StepReceipt:
        arm_cmd = command.arms["arm"]
        if quaternion_distance(arm_cmd.pose.quaternion, self.target_q) > 0.03:
            raise RequestRejected("fixed_rotation violation: quaternion diverged from target_quaternion")
        self.seen_commands.append(arm_cmd)
        target_p = np.asarray(arm_cmd.pose.position, dtype=float)
        delta = np.clip(target_p - self.pos, -0.02, 0.02)
        self.pos = self.pos + delta
        self.gripper_cmd = float(arm_cmd.gripper)
        self.steps += 1
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})


class RoboCasaIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ws = find_workspace_root()

    def test_robocasa_multiview_cameras_doctor_task_and_fixed_rotation_motion_executor(self) -> None:
        default_cams = list(robocasa_dep.CAMERAS)
        self.assertEqual(
            default_cams,
            ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"],
        )

        bench = read_yaml(self.ws / "configs" / "benchmarks" / "robocasa.yaml")
        self.assertEqual(bench["name"], "robocasa")
        self.assertEqual(bench["integration"], "robocasa")
        self.assertNotIn("runtime_profile", bench)
        self.assertEqual(bench["env_ref"], "robocasa")
        self.assertEqual(bench["cameras"], default_cams)

        # Native robocasa doctor_task returns a canonical RoboCasa task; legacy robouse:robocasa is retired
        self.assertEqual(
            robocasa_dep.doctor_task(),
            {"task": "robocasa-close-drawer-kitchen2"},
        )
        with self.assertRaisesRegex(ValueError, "retired"):
            robouse_dep.doctor_task(SimpleNamespace(data={"profile": "robocasa", "tasks": {}}))

        # 1. _build_safe_smoke_step uses target_quaternion AND gripper_command (not drifted measured gripper/quat)
        backend = _StrictRoboCasaMotionBackend()
        info = EpisodeInfo(
            episode_id="ep_rc",
            task="close drawer",
            integration="robouse",
            environment=backend.description,
        )
        snap = {"state_version": 0, "state": backend.read_state().model_dump(mode="json")}
        step_req = _build_safe_smoke_step(info, snap)
        self.assertEqual(step_req.command.arms["arm"].pose.quaternion, backend.target_q)
        self.assertEqual(step_req.command.arms["arm"].gripper, 1.0)
        # Passes real 0.03 rad fixed_rotation guard!
        receipt = backend.step_pose(step_req.command)
        self.assertTrue(receipt.accepted)

        # 2. MotionExecutor move/grasp/release/hold all succeed under 0.08 rad measured orientation drift!
        executor = MotionExecutor(backend)
        measured_rpy = quaternion_to_rpy(backend.measured_q).tolist()
        fb_move = executor.move(
            MoveRequest(
                profile="precision",
                targets=[{"arm": "arm", "pose": [0.24, 0.12, 0.90, *measured_rpy]}],
                max_steps=12,
            )
        )
        self.assertTrue(fb_move["pose_reached"], fb_move)
        self.assertEqual(fb_move["stop_reason"], "pose_reached")

        fb_grasp = executor.gripper(GripperRequest(arms=["arm"], action="grasp", steps=2))
        self.assertEqual(fb_grasp["steps_executed"], 2)
        fb_rel = executor.gripper(GripperRequest(arms=["arm"], action="release", steps=2))
        self.assertEqual(fb_rel["steps_executed"], 2)
        fb_hold = executor.hold(HoldRequest(steps=2))
        self.assertEqual(fb_hold["steps_executed"], 2)

        # 3. Intentional large 90-degree rotation on fixed-orientation arm is rejected loudly
        with self.assertRaises(RequestRejected):
            executor.move(
                MoveRequest(
                    profile="standard",
                    targets=[{"arm": "arm", "pose": [0.24, 0.12, 0.90, 0.0, 0.0, 1.57]}],
                    max_steps=5,
                )
            )

    def test_three_robocasa_assets_sha256_verification_real_layout_and_tamper_interception(self) -> None:
        spec = resolve_env_spec("robocasa")
        assets = spec.recipe.settings.get("assets", [])
        self.assertEqual([a["name"] for a in assets], ["textures", "fixtures", "objects"])
        for asset in assets:
            self.assertEqual(len(asset["sha256"]), 64)
            self.assertTrue(asset["url"].startswith("https://"))

        # Runtime third-party dependencies for clean base_venv_only include fastapi/uvicorn/pydantic without self!
        rt_deps = runtime_third_party_dependencies()
        dep_names = {d.split(">")[0].split("<")[0].split("=")[0].strip().lower() for d in rt_deps}
        self.assertTrue({"fastapi", "uvicorn", "pydantic", "httpx", "jsonschema", "rich", "huggingface-hub"}.issubset(dep_names))
        self.assertFalse(any(n.startswith("pi-rua") for n in dep_names))

        # 1. URL mirror rewriting works for all 3 Box.com assets
        mirrors = {"https://utexas.box.com/shared/static/": "https://mirror.internal/robocasa/"}
        for asset in assets:
            self.assertTrue(rewrite_asset_url(asset["url"], mirrors).startswith("https://mirror.internal/robocasa/"))

        # 2. local_asset_cache SHA256 verification with real RoboCasa zip layouts (textures/wood, fixtures/stoves, objects/lightwheel)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cache_dir = t / "local_assets"
            cache_dir.mkdir()
            rt_root = t / "rt_root"

            zip_members = {
                "textures": "textures/wood/oak.png",
                "fixtures": "fixtures/stoves/stove_0/model.xml",
                "objects": "lightwheel/apple/model.xml",
            }
            synthetic_assets = []
            for asset in assets:
                zpath = cache_dir / f"{asset['name']}.zip"
                with zipfile.ZipFile(zpath, "w") as zf:
                    zf.writestr(zip_members[asset["name"]], "<mujoco/>")
                digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
                synthetic_assets.append({**asset, "sha256": digest, "_zip": zpath})

            prep = Preparation(
                SimpleNamespace(
                    runtime_env=[],
                    setup_timeout_s=60,
                    local_asset_cache=cache_dir,
                    asset_mirrors={},
                    wheel=None,
                    python=None,
                ),
                spec.recipe,
                rt_root,
                report=None,
            )
            extract_root = rt_root / "robocasa" / "robocasa" / "models" / "assets"
            with patch("urllib.request.urlopen", side_effect=AssertionError("Must use local_asset_cache")):
                for item in synthetic_assets:
                    prep.download_zip(
                        item["url"],
                        item["sha256"],
                        extract_root / item.get("destination", ""),
                        asset_name=item["name"],
                    )
            self.assertTrue((extract_root / "textures" / "wood" / "oak.png").is_file())
            self.assertTrue((extract_root / "fixtures" / "stoves" / "stove_0" / "model.xml").is_file())
            self.assertTrue((extract_root / "objects" / "lightwheel" / "apple" / "model.xml").is_file())

            # Tamper with fixtures.zip -> MUST fail loudly on SHA256 mismatch
            synthetic_assets[1]["_zip"].write_bytes(b"tampered payload")
            with self.assertRaises(ValueError) as ctx:
                prep.download_zip(
                    synthetic_assets[1]["url"],
                    synthetic_assets[1]["sha256"],
                    t / "bad_out",
                    asset_name="fixtures",
                )
            self.assertIn("checksum mismatch", str(ctx.exception).lower())

        # 3. verify_assets() strictly rejects missing checkout, unextracted downloads, bare git dirs, and tampered zips
        with tempfile.TemporaryDirectory() as tmp:
            rroot = Path(tmp) / "robocasa_rt"
            rt = Runtime("robocasa-native", sys.executable, spec.recipe.digest, "base-venv", rroot, {})

            # Legacy robouse:robocasa verify_assets is explicitly retired
            with self.assertRaisesRegex(ValueError, "retired"):
                robouse_dep.verify_assets(
                    Runtime("robouse-robocasa", sys.executable, spec.recipe.digest, "base-venv", rroot, {"profile": "robocasa"})
                )

            # (a) Missing robocasa checkout even with step markers -> FileNotFoundError
            for asset in assets:
                marker = rroot / "steps" / f"asset-{asset['name']}.json"
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text('{"result": null}')
            with self.assertRaises(FileNotFoundError):
                robocasa_dep.verify_assets(rt)

            # (b) Bare git checkout (fixture_registry present, but extracted stoves/lightwheel/wood absent) -> FileNotFoundError
            casa_assets = rroot / "robocasa" / "robocasa" / "models" / "assets"
            (casa_assets / "fixtures" / "fixture_registry").mkdir(parents=True)
            (casa_assets / "fixtures" / "fixture_registry" / "reg.yaml").write_text("a: 1\n")
            with self.assertRaises(FileNotFoundError):
                robocasa_dep.verify_assets(rt)

            # (c) Populate extracted textures/wood, fixtures/stoves, objects/lightwheel -> passes!
            for sub in ("textures/wood/a.png", "fixtures/stoves/s.xml", "objects/lightwheel/apple.xml"):
                p = casa_assets / sub
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("ok")
            res = robocasa_dep.verify_assets(rt)
            self.assertEqual(len(res["checks"]), 3)
            self.assertTrue(all(c["extracted_ok"] for c in res["checks"]))

            # (d) Removing step marker while leaving download zip (interrupted --force) -> FileNotFoundError!
            (rroot / "steps" / "asset-textures.json").unlink()
            with self.assertRaises(FileNotFoundError):
                robocasa_dep.verify_assets(rt)
            (rroot / "steps" / "asset-textures.json").write_text('{"result": null}')

            # (e) Corrupt downloaded archive matching asset sha256 -> ValueError!
            dl_dir = rroot / "downloads"
            dl_dir.mkdir(parents=True, exist_ok=True)
            (dl_dir / f"{assets[0]['sha256']}.zip").write_bytes(b"corrupted zip")
            with self.assertRaises(ValueError) as ctx_tamper:
                robocasa_dep.verify_assets(rt)
            self.assertIn("SHA256 mismatch", str(ctx_tamper.exception))

    def test_robocasa_isolated_from_libero_dual_robosuite_versions_and_doctor_runtime_python(self) -> None:
        libero_spec = resolve_env_spec("libero")
        lp_spec = resolve_env_spec("libero_plus")
        casa_spec = resolve_env_spec("robocasa")

        self.assertIn("robosuite==1.4.0", libero_spec.recipe.settings["packages"])
        self.assertIn("robosuite==1.4.0", lp_spec.recipe.settings["packages"])
        self.assertNotIn("robosuite==1.4.0", casa_spec.recipe.settings["packages"])
        self.assertEqual(
            casa_spec.recipe.settings["suite_revision"],
            "5ce6643f3092639d08f7b0f90ed1c6a84f50552c",
        )

        try:
            from .test_deployment_registry_and_doctor import _InProcessHttpDeployment
        except ImportError:
            from test_deployment_registry_and_doctor import _InProcessHttpDeployment

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cdir = t / "envs"
            args = SimpleNamespace(cache_dir=cdir)
            r_lib = runtime_root(args, libero_spec.recipe)
            r_lp = runtime_root(args, lp_spec.recipe)
            r_casa = runtime_root(args, casa_spec.recipe)
            self.assertEqual(len({r_lib, r_lp, r_casa}), 3)

            lib_py = t / "py_libero"
            casa_py = t / "py_robocasa"
            overlay_casa_py = t / "overlay_robocasa_py"
            lib_py.symlink_to(sys.executable)
            casa_py.symlink_to(sys.executable)
            overlay_casa_py.symlink_to(sys.executable)

            publish_runtime(
                Runtime(libero_spec.recipe.name, str(lib_py), libero_spec.recipe.digest, "base-venv", r_lib, {"profile": "libero", "base_venv_only": True}, {"MUJOCO_GL": "egl"}),
                {"ok": True},
            )
            # Populate valid RoboCasa assets under r_casa
            casa_assets = r_casa / "robocasa" / "robocasa" / "models" / "assets"
            for asset in casa_spec.recipe.settings["assets"]:
                m = r_casa / "steps" / f"asset-{asset['name']}.json"
                m.parent.mkdir(parents=True, exist_ok=True)
                m.write_text('{"result": null}')
            for sub in ("textures/wood/a.png", "fixtures/stoves/s.xml", "objects/lightwheel/a.xml"):
                p = casa_assets / sub
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("ok")
            publish_runtime(
                Runtime(casa_spec.recipe.name, str(casa_py), casa_spec.recipe.digest, "base-venv", r_casa, {"profile": "robocasa", "base_venv_only": True, "worker_python": str(casa_py)}, {"MUJOCO_GL": "egl", "ROBOUSE_CACHE_DIR": str(r_casa / "assets")}),
                {"ok": True},
            )
            rt_cfg = {"planner_python": sys.executable, "cache_dir": str(cdir)}
            res_lib = resolve_benchmark_env(self.ws, rt_cfg, {"name": "libero", "env_ref": "libero"}, offline=False)
            res_casa = resolve_benchmark_env(self.ws, rt_cfg, read_yaml(self.ws / "configs" / "benchmarks" / "robocasa.yaml"), offline=False)
            self.assertEqual(res_lib["native_python"], str(lib_py))
            self.assertEqual(res_casa["native_python"], str(casa_py))
            self.assertEqual(res_casa["worker_python"], str(casa_py))
            self.assertNotEqual(res_lib["native_python"], res_casa["native_python"])

            # run_doctor("robocasa", runtime_python=overlay_casa_py, cache_dir=cdir) preserves prepared.root for Step 3
            # AND routes worker_python to overlay_casa_py (never back to clean base casa_py)!
            captured_workers: list[Path | None] = []

            def _cap_dep(a, ad, out, rid):
                captured_workers.append(a.worker_python)
                return _InProcessHttpDeployment(a, ad, out, rid, mode="healthy", size=(64, 64))

            with (
                patch("pi_rua.envs.deployment.doctor.check_python", return_value={"python": "3.11", "package_version": "test"}),
                patch("pi_rua.envs.deployment.doctor._probe_gpu_and_rendering", return_value={"requested_gpu": 0, "nvidia_smi_gpus": []}),
            ):
                rep = run_doctor(
                    "robocasa",
                    cache_dir=cdir,
                    runtime_python=overlay_casa_py,
                    image_size=64,
                    deployment_factory=_cap_dep,
                )
            self.assertTrue(rep["passed"], rep)
            self.assertEqual(captured_workers, [overlay_casa_py])

    def test_robocasa_taskset_expansion_harness_v2_resolution_and_cli_parsing(self) -> None:
        bench = read_yaml(self.ws / "configs" / "benchmarks" / "robocasa.yaml")
        proto_v2 = read_yaml(self.ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml")
        model_cfg = {
            "model": "test-model",
            "provider_profile": "passthrough.responses",
            "provider_url": "http://127.0.0.1:1/v1",
        }

        smoke_units = expand_units(self.ws, read_yaml(self.ws / "configs" / "tasksets" / "robocasa" / "smoke_2.yaml"), repeats=1)
        core_units = expand_units(self.ws, read_yaml(self.ws / "configs" / "tasksets" / "robocasa" / "atomic_core.yaml"), repeats=1)
        self.assertEqual(len(smoke_units), 2)
        self.assertEqual(len(core_units), 8)
        self.assertEqual(smoke_units[0]["id"], "robocasa-close-drawer-kitchen2")
        self.assertEqual(smoke_units[1]["seed"], 1)  # canonical RoboCasa seed

        # Offline env_ref resolution for native single-venv robocasa has no worker_python
        off = resolve_benchmark_env(self.ws, {"planner_python": sys.executable, "cache_dir": ".runtime-cache/empty_off"}, bench, offline=True)
        self.assertNotIn("worker_python", off)

        # Harness v2 resolves multi-view cameras -> auto locate selects 'triangulate'!
        rh = resolve_experiment_harness(benchmark_cfg=bench, protocol_cfg=proto_v2, model_cfg=model_cfg)
        self.assertEqual(rh.sensors.cameras, ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"))
        self.assertEqual(rh.mcp_tools.locate.methods, ("triangulate",))

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cdir = t / "envs"
            casa_spec = resolve_env_spec("robocasa")
            r_casa = runtime_root(SimpleNamespace(cache_dir=cdir), casa_spec.recipe)
            casa_py = t / "casa_py"
            casa_py.symlink_to(sys.executable)
            publish_runtime(
                Runtime(
                    casa_spec.recipe.name,
                    str(casa_py),
                    casa_spec.recipe.digest,
                    "base-venv",
                    r_casa,
                    {"base_venv_only": True},
                    {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONHASHSEED": "0"},
                ),
                {"ok": True},
            )
            _, bundle_p = freeze_experiment_harness(rh, workspace_root=self.ws, run_dir=t / "run")
            cmd = build_episode_command(
                root=self.ws,
                runtime_cfg={"planner_python": sys.executable, "cache_dir": str(cdir)},
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=model_cfg,
                unit=smoke_units[0],
                gpu=0,
                port=19620,
                output_runs_dir=t / "runs",
                harness_bundle_path=bundle_p,
            )
            # Validate the generated episode_spec.json through EpisodeRunSpec + resolve_episode_spec!
            from pi_rua.core.spec import EpisodeRunSpec
            from pi_rua.interfaces.config import resolve_episode_spec

            spec_file = Path(cmd[cmd.index("--episode-spec") + 1])
            ep_spec = EpisodeRunSpec.model_validate_json(spec_file.read_text(encoding="utf-8"))
            parsed = resolve_episode_spec(ep_spec)
            self.assertEqual(parsed.integration, "robocasa")
            self.assertEqual(parsed.task, "robocasa-close-drawer-kitchen2")

            # Legacy robouse_robocasa is retired; verify native robocasa.deployment.plan() forwards 3 kitchen cameras + image_size=320 + strict check
            with self.assertRaises(KeyError):
                resolve_env_spec("robouse_robocasa")
            native_casa_spec = resolve_env_spec("robocasa")
            lp = robocasa_dep.plan(
                SimpleNamespace(
                    task="robocasa-close-drawer-kitchen2",
                    cameras=None,
                    depth=False,
                    camera_calibration=True,
                    camera_extrinsics=True,
                    seed=0,
                    host="127.0.0.1",
                    port=None,
                    _harness_bundle_dict={"resolved": {"sensors": {"image_size": 320, "strict_image_size_check": True}}},
                ),
                Runtime(native_casa_spec.recipe.name, str(casa_py), native_casa_spec.recipe.digest, "base-venv", r_casa, {}, {}),
                t / "dep_out",
                "run_rc_1",
            )
            p_cmd = list(lp.command)
            cam_idx = p_cmd.index("--cameras")
            self.assertEqual(
                p_cmd[cam_idx + 1 : cam_idx + 4],
                ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"],
            )
            self.assertEqual(p_cmd[p_cmd.index("--image-size") + 1], "320")
            self.assertIn("--strict-image-size-check", p_cmd)
            self.assertEqual(lp.url, f"http://127.0.0.1:{robocasa_dep.DEFAULT_PORT}")


if __name__ == "__main__":
    unittest.main()
