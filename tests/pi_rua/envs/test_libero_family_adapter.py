"""Tests for Phase 2 LIBERO-Plus / LIBERO-PRO adapters, dynamic image_size, shared deployment factory, and libero_suite expansion."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from exp_runner.config import build_episode_command, expand_units, find_workspace_root, read_yaml
from exp_runner.harness import freeze_experiment_harness, resolve_experiment_harness

from pi_rua.envs.adapters import load_integration
from pi_rua.envs.adapters.libero_plus import deployment as libero_plus_dep
from pi_rua.envs.adapters.libero_plus.adapter import CAMERAS, LiberoAdapter, observation_frames
from pi_rua.envs.adapters.libero_plus.server import REVISION as LP_REVISION
from pi_rua.envs.adapters.libero_plus.server import parser as lp_parser
from pi_rua.envs.adapters.libero_plus.server import prepare as lp_prepare
from pi_rua.envs.adapters.libero_pro import deployment as libero_pro_dep
from pi_rua.envs.adapters.libero_pro.server import REVISION as LPRO_REVISION
from pi_rua.envs.adapters.libero_pro.server import SUITES as LPRO_SUITES
from pi_rua.envs.adapters.libero_pro.server import parser as lpro_parser
from pi_rua.envs.deployment.config import Runtime, validate_deployment
from pi_rua.envs.deployment.registry import discover_recipes, resolve_env_spec
from pi_rua.envs.services.environment.validation import FrameContractValidator


def _pinhole_intrinsic(sim, cam_name: str, height: int, width: int) -> np.ndarray:
    """Exact robosuite.utils.camera_utils.get_camera_intrinsic_matrix formula."""
    fovy = 45.0 if cam_name == "agentview" else 60.0
    f = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _fake_extrinsic(sim, cam_name: str) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    if cam_name == "agentview":
        t[:3, :3] = np.array([[0.0, -0.70710678, 0.70710678], [1.0, 0.0, 0.0], [0.0, 0.70710678, 0.70710678]])
        t[:3, 3] = [0.6, 0.0, 0.85]
    else:
        t[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        t[:3, 3] = [0.0, 0.0, 0.45]
    return t


def _install_fake_robosuite_camera_utils():
    rs = ModuleType("robosuite")
    rs_utils = ModuleType("robosuite.utils")
    rs_cam = ModuleType("robosuite.utils.camera_utils")
    rs_cam.get_camera_intrinsic_matrix = _pinhole_intrinsic
    rs_cam.get_camera_extrinsic_matrix = _fake_extrinsic
    rs_cam.get_real_depth_map = lambda sim, depth: depth.astype(np.float32) * 2.0
    rs.macros = SimpleNamespace(IMAGE_CONVENTION="opengl")
    return {
        "robosuite": rs,
        "robosuite.utils": rs_utils,
        "robosuite.utils.camera_utils": rs_cam,
    }


def _make_fake_osc_binding():
    from pi_rua.core.contracts import ArmState, Pose

    class _FakeOSC:
        constraint = "Full world-frame pose control"

        def __init__(self, native, kind):
            self.kind = kind

        def read(self, commands):
            return {
                "arm": ArmState(
                    control_pose=Pose(position=(0.1, 0.0, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0)),
                    gripper=1.0,
                    gripper_command=float(commands["arm"]),
                )
            }

        def encode(self, targets):
            return [0.0] * 7

    return _FakeOSC


class LiberoFamilyAdapterTests(unittest.TestCase):
    def test_intrinsic_scaling_256_vs_320_reprojection_error_under_1e_6(self) -> None:
        obs_256 = {
            "agentview_image": np.full((256, 256, 3), 120, dtype=np.uint8),
            "robot0_eye_in_hand_image": np.full((256, 256, 3), 90, dtype=np.uint8),
        }
        obs_320 = {
            "agentview_image": np.full((320, 320, 3), 120, dtype=np.uint8),
            "robot0_eye_in_hand_image": np.full((320, 320, 3), 90, dtype=np.uint8),
        }
        with patch.dict(sys.modules, _install_fake_robosuite_camera_utils()):
            frames_256 = observation_frames(obs_256, sim=None, names=CAMERAS, depth_enabled=False, convention="opengl")
            frames_320 = observation_frames(obs_320, sim=None, names=CAMERAS, depth_enabled=False, convention="opengl")

        # Project 3D points in camera optical frame at 256x256 vs 320x320 -> exact linear scaling < 1e-6!
        world_points = np.array([
            [0.0, 0.0, 0.5],
            [0.12, -0.08, 0.9],
            [-0.25, 0.15, 1.3],
            [0.05, 0.22, 0.75],
        ], dtype=np.float64)
        scale = 320.0 / 256.0

        for cam in CAMERAS:
            f256, f320 = frames_256[cam], frames_320[cam]
            self.assertEqual(f256.rgb.shape, (256, 256, 3))
            self.assertEqual(f320.rgb.shape, (320, 320, 3))
            t_opt_from_world = np.linalg.inv(f256.T_world_from_optical)
            np.testing.assert_allclose(f256.T_world_from_optical, f320.T_world_from_optical, atol=1e-12)

            for pt_w in world_points:
                pt_opt = (t_opt_from_world @ np.r_[pt_w, 1.0])[:3]
                if pt_opt[2] <= 1e-3:
                    pt_opt = np.array([0.1, -0.05, 0.8])
                uv_256 = (f256.intrinsic_K @ pt_opt)[:2] / pt_opt[2]
                uv_320 = (f320.intrinsic_K @ pt_opt)[:2] / pt_opt[2]
                # Integer-pixel-center normalized coordinate invariance and scaled pixel reprojection error < 1e-6
                norm_err = float(np.max(np.abs((uv_256 + 0.5) / 256.0 - (uv_320 + 0.5) / 320.0)))
                px_err = float(np.max(np.abs(((uv_256 + 0.5) * scale - 0.5) - uv_320)))
                self.assertLess(norm_err, 1e-6, f"Normalized projection drift for {cam}: {norm_err}")
                self.assertLess(px_err, 1e-6, f"Scaled pixel reprojection error for {cam}: {px_err}")

    def test_distorted_agentview_nulls_calibration_and_yaw_enabled_true(self) -> None:
        obs = {
            "agentview_image": np.full((320, 320, 3), 100, dtype=np.uint8),
            "robot0_eye_in_hand_image": np.full((320, 320, 3), 80, dtype=np.uint8),
            "agentview_depth": np.full((320, 320), 0.5, dtype=np.float32),
            "robot0_eye_in_hand_depth": np.full((320, 320), 0.4, dtype=np.float32),
        }

        def _make_env(noise: int):
            sim = SimpleNamespace(model=SimpleNamespace(_model=None), data=SimpleNamespace(_data=None, time=0.25))
            return SimpleNamespace(noise=noise, sim=sim, check_success=lambda: False, close=lambda: None)

        with (
            patch.dict(sys.modules, _install_fake_robosuite_camera_utils()),
            patch("pi_rua.envs.adapters._shared.libero._create_osc_binding", side_effect=lambda n, k: _make_fake_osc_binding()(n, k)),
        ):
            # Clean (noise=0): both cameras calibrated, yaw_enabled=True
            clean = LiberoAdapter(
                _make_env(0), obs, episode_id="ep_clean", instruction="pick bowl",
                metadata={"benchmark": "libero_plus", "init_state_index": 0},
                max_steps=220, depth_enabled=True, convention="opengl",
            )
            self.assertTrue(clean.description.metadata["yaw_enabled"])
            self.assertFalse(clean.distorted_agentview)
            self.assertTrue(all(c.has_calibration for c in clean.description.cameras))
            cap_clean = clean.capture()
            self.assertIsNotNone(cap_clean.cameras["agentview"].intrinsic_K)
            self.assertIsNotNone(cap_clean.cameras["agentview"].T_world_from_optical)

            # Zoom (noise=25) and Glass (noise=45): agentview MUST have K=None, T=None, depth=None; wrist stays calibrated!
            validator = FrameContractValidator(expected_size=320, strict_image_size_check=True)
            for noisy_val in (25, 45):
                distorted = LiberoAdapter(
                    _make_env(noisy_val), obs, episode_id=f"ep_n{noisy_val}", instruction="pick bowl",
                    metadata={"benchmark": "libero_plus", "init_state_index": 0},
                    max_steps=220, depth_enabled=True, convention="opengl",
                )
                self.assertTrue(distorted.distorted_agentview)
                self.assertTrue(distorted.description.metadata["yaw_enabled"])
                cam_map = {c.name: c for c in distorted.description.cameras}
                self.assertFalse(cam_map["agentview"].has_calibration)
                self.assertFalse(cam_map["agentview"].has_depth)
                self.assertTrue(cam_map["robot0_eye_in_hand"].has_calibration)
                self.assertTrue(cam_map["robot0_eye_in_hand"].has_depth)

                cap_dist = distorted.capture()
                self.assertIsNone(cap_dist.cameras["agentview"].intrinsic_K)
                self.assertIsNone(cap_dist.cameras["agentview"].T_world_from_optical)
                self.assertIsNone(cap_dist.cameras["agentview"].depth_m)
                self.assertIsNotNone(cap_dist.cameras["robot0_eye_in_hand"].intrinsic_K)
                self.assertIsNotNone(cap_dist.cameras["robot0_eye_in_hand"].T_world_from_optical)
                # Validator honors per-camera has_calibration=False on distorted agentview!
                validator.validate(cap_dist, cameras=distorted.description.cameras)

            # Strict size validator catches wrong resolution (e.g., 256 vs required 320)
            v_strict = FrameContractValidator(expected_size=256, strict_image_size_check=True)
            with self.assertRaises(ValueError):
                v_strict.validate(cap_clean, cameras=clean.description.cameras)

    def test_prepare_passes_dynamic_image_size_instead_of_hardcoded_256(self) -> None:
        lp_args = lp_parser().parse_args([
            "--native-root", "/tmp",
            "--suite", "libero_spatial",
            "--task", "0",
            "--run-id", "ep_320",
            "--output-dir", "/tmp/out",
            "--image-size", "320",
            "--strict-image-size-check",
            "--cameras", "agentview", "robot0_eye_in_hand",
        ])
        self.assertEqual(lp_args.image_size, 320)
        self.assertTrue(lp_args.strict_image_size_check)

        # LIBERO-PRO inherits the exact same parser flags seamlessly
        lpro_args = lpro_parser().parse_args([
            "--native-root", "/tmp",
            "--suite", "libero_spatial_env",
            "--task", "0",
            "--run-id", "ep_pro",
            "--output-dir", "/tmp/out",
            "--image-size", "320",
            "--strict-image-size-check",
        ])
        self.assertEqual(lpro_args.image_size, 320)
        self.assertTrue(lpro_args.strict_image_size_check)

        # Exercise prepare() with mocked OffScreenRenderEnv to confirm camera_heights=320, camera_widths=320
        captured_env_kwargs: dict = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fake_lp"
            (root / "libero" / "libero").mkdir(parents=True)
            fake_bench_file = root / "libero" / "libero" / "benchmark.py"
            fake_bench_file.write_text("# stub\n")

            class _FakeOffScreenEnv:
                def __init__(self, **kwargs):
                    captured_env_kwargs.update(kwargs)
                    self.noise = 0
                    self.sim = SimpleNamespace(model=SimpleNamespace(_model=None), data=SimpleNamespace(_data=None, time=0.0))

                def seed(self, s):
                    pass

                def reset(self):
                    pass

                def set_init_state(self, st):
                    pass

                def step(self, act):
                    h = captured_env_kwargs["camera_heights"]
                    w = captured_env_kwargs["camera_widths"]
                    return (
                        {
                            "agentview_image": np.full((h, w, 3), 100, dtype=np.uint8),
                            "robot0_eye_in_hand_image": np.full((h, w, 3), 100, dtype=np.uint8),
                        },
                        0.0,
                        False,
                        {},
                    )

                def check_success(self):
                    return False

                def close(self):
                    pass

            class _FakeSuite:
                def __init__(self, task_order_index=0):
                    pass

                def get_task_names(self):
                    return ["task_zero"]

                def get_task(self, idx):
                    return SimpleNamespace(name="task_zero", language="pick up the bowl")

                def get_task_init_states(self, idx):
                    return [np.zeros(10)]

                def get_task_bddl_file_path(self, idx):
                    return "/tmp/fake.bddl"

            libero_mod = ModuleType("libero")
            libero_sub = ModuleType("libero.libero")
            bench_mod = ModuleType("libero.libero.benchmark")
            bench_mod.__file__ = str(fake_bench_file)
            bench_mod.get_benchmark_dict = lambda: {"libero_spatial": _FakeSuite}
            libero_sub.benchmark = bench_mod
            envs_mod = ModuleType("libero.libero.envs")
            envs_mod.OffScreenRenderEnv = _FakeOffScreenEnv

            out_dir = Path(tmp) / "out_env"
            args = SimpleNamespace(
                native_root=root,
                suite="libero_spatial",
                task="0",
                run_id="ep_320",
                output_dir=out_dir,
                init_state_index=0,
                settle_steps=2,
                max_steps=200,
                seed=0,
                depth=False,
                image_size=320,
                strict_image_size_check=True,
                cameras=["agentview", "robot0_eye_in_hand"],
            )
            fake_mods = {
                **_install_fake_robosuite_camera_utils(),
                "libero": libero_mod,
                "libero.libero": libero_sub,
                "libero.libero.benchmark": bench_mod,
                "libero.libero.envs": envs_mod,
            }
            old_cfg = os.environ.get("LIBERO_CONFIG_PATH")
            try:
                with (
                    patch.dict(sys.modules, fake_mods),
                    patch("pi_rua.envs.adapters._shared.libero.source_root", return_value=root),
                    patch("importlib.metadata.version", return_value="1.4.0"),
                    patch("pi_rua.envs.adapters._shared.libero._create_osc_binding", side_effect=lambda n, k: _make_fake_osc_binding()(n, k)),
                ):
                    adapter = lp_prepare(args)
                    self.assertEqual(captured_env_kwargs["camera_heights"], 320)
                    self.assertEqual(captured_env_kwargs["camera_widths"], 320)
                    self.assertEqual(adapter.metadata["image_size"], 320)
                    self.assertTrue(adapter.description.metadata["yaw_enabled"])
            finally:
                if old_cfg is None:
                    os.environ.pop("LIBERO_CONFIG_PATH", None)
                else:
                    os.environ["LIBERO_CONFIG_PATH"] = old_cfg

    def test_prepare_prefers_env_language_instruction_and_falls_back_to_task_language(self) -> None:
        cases = (
            (
                "bddl_perturbed",
                "open the middle drawer of the cabinet",
                "pick up the bowl and place it on the plate",
                True,
                "pick up the bowl and place it on the plate",
                "open the middle drawer of the cabinet",
            ),
            (
                "empty_env_instruction",
                "open the middle drawer of the cabinet",
                "   ",
                True,
                "open the middle drawer of the cabinet",
                None,
            ),
            (
                "none_env_instruction",
                "open the middle drawer of the cabinet",
                None,
                True,
                "open the middle drawer of the cabinet",
                None,
            ),
            (
                "missing_env_instruction",
                "open the middle drawer of the cabinet",
                None,
                False,
                "open the middle drawer of the cabinet",
                None,
            ),
            (
                "matching_env_instruction",
                "open the middle drawer of the cabinet",
                "open the middle drawer of the cabinet",
                True,
                "open the middle drawer of the cabinet",
                None,
            ),
        )
        for case_name, task_lang, env_lang, has_attr, expected_instr, expected_filename_lang in cases:
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "fake_lp"
                (root / "libero" / "libero").mkdir(parents=True)
                fake_bench_file = root / "libero" / "libero" / "benchmark.py"
                fake_bench_file.write_text("# stub\n")

                class _FakeOffScreenEnv:
                    _has_attr = has_attr
                    _env_lang = env_lang

                    def __init__(self, **kwargs):
                        self.noise = 0
                        self.sim = SimpleNamespace(
                            model=SimpleNamespace(_model=None),
                            data=SimpleNamespace(_data=None, time=0.0),
                        )
                        if self._has_attr:
                            self.language_instruction = self._env_lang

                    def seed(self, s):
                        pass

                    def reset(self):
                        pass

                    def set_init_state(self, st):
                        pass

                    def step(self, act):
                        return (
                            {
                                "agentview_image": np.full((256, 256, 3), 100, dtype=np.uint8),
                                "robot0_eye_in_hand_image": np.full((256, 256, 3), 100, dtype=np.uint8),
                            },
                            0.0,
                            False,
                            {},
                        )

                    def check_success(self):
                        return False

                    def close(self):
                        pass

                class _FakeSuite:
                    _task_lang = task_lang

                    def __init__(self, task_order_index=0):
                        pass

                    def get_task_names(self):
                        return ["task_zero"]

                    def get_task(self, idx):
                        return SimpleNamespace(name="task_zero", language=self._task_lang)

                    def get_task_init_states(self, idx):
                        return [np.zeros(10)]

                    def get_task_bddl_file_path(self, idx):
                        return "/tmp/fake.bddl"

                libero_mod = ModuleType("libero")
                libero_sub = ModuleType("libero.libero")
                bench_mod = ModuleType("libero.libero.benchmark")
                bench_mod.__file__ = str(fake_bench_file)
                bench_mod.get_benchmark_dict = lambda: {"libero_spatial": _FakeSuite}
                libero_sub.benchmark = bench_mod
                envs_mod = ModuleType("libero.libero.envs")
                envs_mod.OffScreenRenderEnv = _FakeOffScreenEnv

                args = SimpleNamespace(
                    native_root=root,
                    suite="libero_spatial",
                    task="0",
                    run_id=f"ep_{case_name}",
                    output_dir=Path(tmp) / "out_env",
                    init_state_index=0,
                    settle_steps=1,
                    max_steps=200,
                    seed=0,
                    depth=False,
                    image_size=256,
                    strict_image_size_check=False,
                    cameras=["agentview", "robot0_eye_in_hand"],
                )
                fake_mods = {
                    **_install_fake_robosuite_camera_utils(),
                    "libero": libero_mod,
                    "libero.libero": libero_sub,
                    "libero.libero.benchmark": bench_mod,
                    "libero.libero.envs": envs_mod,
                }
                old_cfg = os.environ.get("LIBERO_CONFIG_PATH")
                try:
                    with (
                        patch.dict(sys.modules, fake_mods),
                        patch("pi_rua.envs.adapters._shared.libero.source_root", return_value=root),
                        patch("importlib.metadata.version", return_value="1.4.0"),
                        patch(
                            "pi_rua.envs.adapters._shared.libero._create_osc_binding",
                            side_effect=lambda n, k: _make_fake_osc_binding()(n, k),
                        ),
                    ):
                        adapter = lp_prepare(args)
                        self.assertEqual(adapter.instruction, expected_instr)
                        if expected_filename_lang is None:
                            self.assertNotIn("task_filename_language", adapter.metadata)
                        else:
                            self.assertEqual(adapter.metadata["task_filename_language"], expected_filename_lang)
                finally:
                    if old_cfg is None:
                        os.environ.pop("LIBERO_CONFIG_PATH", None)
                    else:
                        os.environ["LIBERO_CONFIG_PATH"] = old_cfg

    def test_shared_deployment_factory_registry_discovery_and_cli(self) -> None:
        # 1. Registry auto-discovers libero_plus and libero_pro with required LIBERO deps (including matplotlib, no dual opencv)
        discovered = discover_recipes()
        self.assertIn("libero_plus", discovered)
        self.assertIn("libero_pro", discovered)
        lp_settings = resolve_env_spec("libero_plus").recipe.settings
        lpro_settings = resolve_env_spec("libero_pro").recipe.settings
        self.assertEqual(lp_settings["revision"], LP_REVISION)
        self.assertEqual(lpro_settings["revision"], LPRO_REVISION)
        for st in (lp_settings, lpro_settings):
            self.assertIn("robosuite==1.4.0", st["packages"])
            self.assertTrue(any(p.startswith("matplotlib") for p in st["packages"]), "matplotlib is required by OffScreenRenderEnv")
            self.assertIn("matplotlib", st["imports"])
            self.assertTrue(any(p.startswith("torch") and "<2.6" in p for p in st["packages"]))
            self.assertFalse(any(p.startswith("opencv-python-headless") for p in st["packages"]))

        # 2. libero_pro/deployment.py is a thin wrapper reusing make_libero_family_deployment
        ws = find_workspace_root()
        lpro_dep_path = ws / "src" / "pi_rua" / "envs" / "adapters" / "libero_pro" / "deployment.py"
        lpro_lines = lpro_dep_path.read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(lpro_lines), 30)
        self.assertIn("make_libero_family_deployment", "\n".join(lpro_lines))

        # 3. Planner-side importability in a fresh subprocess with scipy blocked
        env_no_scipy = {**os.environ, "PYTHONPATH": str(ws / "src")}
        res_imp = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.modules['scipy'] = None; "
                "import pi_rua.envs.adapters.libero_plus, "
                "pi_rua.envs.adapters.libero_plus.deployment, "
                "pi_rua.envs.adapters.libero_pro, "
                "pi_rua.envs.adapters.libero_pro.deployment",
            ],
            env=env_no_scipy,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_imp.returncode, 0, res_imp.stderr)

        # 4. Integrations mount deployment_module & validate EpisodeRunSpec cleanly
        from pi_rua.core.resolver import resolve_harness
        from pi_rua.core.spec import EpisodeRunSpec, LocalDeploySpec, ModelEndpointSpec
        from pi_rua.interfaces.config import resolve_episode_spec
        from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME, freeze_assets

        with tempfile.TemporaryDirectory() as tmp_spec:
            ws = Path(__file__).resolve().parents[3]
            proto_v2 = read_yaml(ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml")
            rh = resolve_harness(
                proto_v2,
                benchmark={"cameras": ["agentview", "robot0_eye_in_hand"]},
                model={"provider_profile": "passthrough.responses"},
            )
            freeze_assets(rh, workspace_root=ws, run_dir=Path(tmp_spec) / "bundle")
            bundle_path = str((Path(tmp_spec) / "bundle" / RESOLVED_HARNESS_FILENAME).resolve())

            for name, sample_suite in (("libero_plus", "libero_spatial"), ("libero_pro", "libero_spatial_env")):
                spec = load_integration(name).get_integration_spec()
                self.assertEqual(spec.deployment_module, f"pi_rua.envs.adapters.{name}.deployment")
                ep_spec = EpisodeRunSpec(
                    harness_bundle_path=bundle_path,
                    integration=name,
                    task="0",
                    output_dir=str(Path(tmp_spec) / "out"),
                    deploy=LocalDeploySpec(runtime_python=sys.executable, env_port=18781),
                    model=ModelEndpointSpec(model="test-model", provider_url="http://127.0.0.1:1/v1"),
                    integration_options={
                        "suite": sample_suite,
                        "init_state_index": 2,
                        "settle_steps": 12,
                        "max_steps": 250,
                    },
                )
                parsed = resolve_episode_spec(ep_spec)
                self.assertEqual(parsed.suite, sample_suite)
                self.assertEqual(parsed.init_state_index, 2)
                self.assertEqual(parsed.settle_steps, 12)
                self.assertEqual(parsed.max_steps, 250)

                # validate_cli also rejects bad suite on external env_url sessions
                bad_spec = EpisodeRunSpec(
                    harness_bundle_path=bundle_path,
                    integration=name,
                    task="0",
                    output_dir=str(Path(tmp_spec) / "out"),
                    env_url="http://127.0.0.1:18781",
                    model=ModelEndpointSpec(model="test-model", provider_url="http://127.0.0.1:1/v1"),
                    integration_options={"suite": "invalid_suite_xyz"},
                )
                with self.assertRaises(ValueError):
                    resolve_episode_spec(bad_spec)

        # 4. Suite validation differs accurately between libero_plus and libero_pro via factory
        with self.assertRaises(ValueError):
            validate_deployment(SimpleNamespace(
                command="deploy", service="env", integration="libero_plus",
                task="0", suite="libero_spatial_env", deploy_gpu=0, port=18781,
            ))
        # Same _env suite is valid for libero_pro!
        validate_deployment(SimpleNamespace(
            command="deploy", service="env", integration="libero_pro",
            task="0", suite="libero_spatial_env", deploy_gpu=0, port=18782,
        ))
        self.assertIn("libero_spatial_env", LPRO_SUITES)

        # 5. plan() forwards image_size & strict_image_size_check from Harness v2 bundle
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            root.mkdir()
            rt = Runtime("libero-plus", sys.executable, "a" * 64, "base-venv", Path(tmp), {"native_root": str(root)})
            plan = libero_plus_dep.plan(
                SimpleNamespace(
                    task="3",
                    suite="libero_goal",
                    init_state_index=1,
                    settle_steps=15,
                    max_steps=300,
                    seed=4,
                    depth=False,
                    cameras=["agentview", "robot0_eye_in_hand"],
                    host="127.0.0.1",
                    port=18781,
                    _harness_bundle_dict={"resolved": {"sensors": {"image_size": 320, "strict_image_size_check": True}}},
                ),
                rt,
                Path(tmp) / "out",
                "run_lp_1",
            )
            cmd = list(plan.command)
            self.assertIn("pi_rua.envs.adapters.libero_plus.server", cmd)
            self.assertEqual(cmd[cmd.index("--suite") + 1], "libero_goal")
            self.assertEqual(cmd[cmd.index("--image-size") + 1], "320")
            self.assertIn("--strict-image-size-check", cmd)
            self.assertEqual(plan.expected["metadata.native_revision"], LP_REVISION)

            # And libero_pro plan points to libero_pro.server + LPRO_REVISION
            plan_pro = libero_pro_dep.plan(
                SimpleNamespace(
                    task="0", suite="libero_spatial_lan", init_state_index=0, settle_steps=10,
                    max_steps=None, seed=0, depth=False, cameras=None, host="127.0.0.1", port=18782,
                    image_size=320, strict_image_size_check=True,
                ),
                Runtime("libero-pro", sys.executable, "b" * 64, "base-venv", Path(tmp), {"native_root": str(root)}),
                Path(tmp) / "out_pro",
                "run_lpro_1",
            )
            self.assertIn("pi_rua.envs.adapters.libero_pro.server", plan_pro.command)
            self.assertEqual(plan_pro.expected["metadata.native_revision"], LPRO_REVISION)

    def test_libero_suite_expand_units_and_benchmark_yaml_cli_assembly(self) -> None:
        ws = find_workspace_root()
        # 1. Shipped tasksets expand cleanly
        for rel, expected_count in (
            ("configs/tasksets/libero_plus/smoke_2.yaml", 2),
            ("configs/tasksets/libero_plus/perturbations_core.yaml", 8),
            ("configs/tasksets/libero_pro/smoke_2.yaml", 2),
            ("configs/tasksets/libero_pro/perturbations_core.yaml", 10),
        ):
            ts = read_yaml(ws / rel)
            units = expand_units(ws, ts, repeats=1)
            self.assertEqual(len(units), expected_count, rel)
            for u in units:
                self.assertIn("suite", u)
                self.assertIn("init_state_index", u)
                self.assertIn("settle_steps", u)

        # 2. Multi init_state_indices x seeds expansion & duplicate unit_key rejection
        ts_grid = {
            "name": "test_grid",
            "mode": "libero_suite",
            "defaults": {"settle_steps": 10},
            "tasks": [
                {"suite": "libero_spatial", "task": 0, "init_state_indices": [0, 1], "seeds": [0, 2]},
            ],
        }
        expanded = expand_units(ws, ts_grid, repeats=1)
        self.assertEqual(len(expanded), 4)
        self.assertEqual(
            [u["unit_key"] for u in expanded],
            ["libero_spatial_t0_i00_s00", "libero_spatial_t0_i00_s02", "libero_spatial_t0_i01_s00", "libero_spatial_t0_i01_s02"],
        )
        self.assertTrue(all(u["id"] == "0" for u in expanded))

        with self.assertRaises(ValueError):
            expand_units(ws, {
                "name": "dup_test",
                "mode": "libero_suite",
                "tasks": [
                    {"id": "same_key", "suite": "libero_spatial", "task": 0},
                    {"id": "same_key", "suite": "libero_goal", "task": 1},
                ],
            }, repeats=1)

        # 3. End-to-end build_episode_command with shipped libero_{plus,pro}.yaml & direct_rgb_compact_v2.yaml
        rt_cfg = {"planner_python": sys.executable, "cache_dir": ".runtime-cache/test"}
        proto_v2 = read_yaml(ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml")
        model_cfg = {"model": "test-model", "provider_profile": "passthrough.responses", "provider_url": "http://127.0.0.1:1/v1"}
        for bname, ts_rel in (
            ("libero_plus", "configs/tasksets/libero_plus/smoke_2.yaml"),
            ("libero_pro", "configs/tasksets/libero_pro/smoke_2.yaml"),
        ):
            bench = read_yaml(ws / "configs" / "benchmarks" / f"{bname}.yaml")
            units = expand_units(ws, read_yaml(ws / ts_rel), repeats=1)
            with tempfile.TemporaryDirectory() as tmp:
                rh = resolve_experiment_harness(benchmark_cfg=bench, protocol_cfg=proto_v2, model_cfg=model_cfg)
                _, bundle_p = freeze_experiment_harness(rh, workspace_root=ws, run_dir=Path(tmp) / "run")
                cmd = build_episode_command(
                    root=ws,
                    runtime_cfg=rt_cfg,
                    benchmark_cfg=bench,
                    protocol_cfg=proto_v2,
                    model_cfg=model_cfg,
                    unit=units[0],
                    gpu=0,
                    port=19600,
                    output_runs_dir=Path(tmp) / "runs",
                    harness_bundle_path=bundle_p,
                )
                from pi_rua.core.spec import EpisodeRunSpec
                from pi_rua.interfaces.config import resolve_episode_spec

                spec_file = Path(cmd[cmd.index("--episode-spec") + 1])
                ep_spec = EpisodeRunSpec.model_validate_json(spec_file.read_text(encoding="utf-8"))
                parsed = resolve_episode_spec(ep_spec)
                self.assertEqual(parsed.integration, bname)
                self.assertEqual(parsed.task, units[0]["id"])
                self.assertEqual(parsed.suite, units[0]["suite"])
                self.assertEqual(parsed.init_state_index, units[0]["init_state_index"])
                self.assertEqual(parsed.settle_steps, units[0]["settle_steps"])
                self.assertEqual(parsed.max_steps, units[0]["max_steps"])

        # 4. Explicit empty defaults.seeds=[] fails loudly instead of silently falling back to [0]
        with self.assertRaises(ValueError):
            expand_units(ws, {
                "name": "empty_seeds",
                "mode": "libero_suite",
                "defaults": {"seeds": []},
                "tasks": [{"suite": "libero_spatial", "task": 0}],
            }, repeats=1)

    def test_prepared_episode_session_and_outcome_identity_match_for_numeric_and_named_tasks(self) -> None:
        import threading
        import time

        import uvicorn
        from exp_runner.outcome import RawAttemptObservation, _check_result_identity
        from fastapi import FastAPI

        from pi_rua.core.contracts import EpisodeInfo
        from pi_rua.envs.adapters.base import IntegrationContext
        from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession
        from pi_rua.envs.deployment.doctor import _allocate_ephemeral_port, run_doctor
        from pi_rua.envs.services.environment.routes import build_router
        from pi_rua.envs.services.environment.service import EnvironmentService
        from pi_rua.runtime.artifacts.run import build_run_result
        from pi_rua.runtime.artifacts.store import ArtifactStore

        # 1. Verify verify_assets rejects non-git directories and dirty checkouts
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            nongit = t / "nongit_lp"
            for sub in ("bddl_files", "init_files", "assets"):
                (nongit / "libero" / "libero" / sub).mkdir(parents=True)
            rt_ng = Runtime("libero-plus", sys.executable, "a" * 64, "base-venv", t, {"native_root": str(nongit)})
            with self.assertRaises(ValueError) as ctx_ng:
                libero_plus_dep.verify_assets(rt_ng)
            self.assertIn("git checkout", str(ctx_ng.exception))

            # Verify external_data rejects missing native_root cleanly
            with self.assertRaises(ValueError):
                libero_plus_dep.external_data(SimpleNamespace(native_root=None, cache_dir=t / "empty_cache"))

        # 2. Verify numeric `--task 0` AND official `--task task_zero` pass BOTH PreparedEpisodeSession.start()
        #    AND exp_runner/outcome.py:_check_result_identity() without crashing or NEEDS_REVIEW rejection!
        obs_320 = {
            "agentview_image": np.full((320, 320, 3), 120, dtype=np.uint8),
            "robot0_eye_in_hand_image": np.full((320, 320, 3), 90, dtype=np.uint8),
        }
        with (
            patch.dict(sys.modules, _install_fake_robosuite_camera_utils()),
            patch("pi_rua.envs.adapters._shared.libero._create_osc_binding", side_effect=lambda n, k: _make_fake_osc_binding()(n, k)),
        ):
            for req_task, unit_key in (("0", "lp_spatial_0"), ("task_zero", "lp_spatial_named")):
                with tempfile.TemporaryDirectory() as tmp:
                    t = Path(tmp)
                    sim = SimpleNamespace(model=SimpleNamespace(_model=None), data=SimpleNamespace(_data=None, time=0.0))
                    fake_env = SimpleNamespace(noise=0, sim=sim, check_success=lambda: True, close=lambda: None)
                    adapter = LiberoAdapter(
                        fake_env, obs_320, episode_id=f"ep_{req_task}", instruction="pick up the bowl",
                        metadata={
                            "benchmark": "libero_plus", "native_revision": LP_REVISION,
                            "suite": "libero_spatial", "task_id": req_task, "task_name": "task_zero",
                            "task_index": 0, "init_state_index": 0, "seed": 0, "settle_steps": 10, "max_steps": 220,
                        },
                        max_steps=220, depth_enabled=False, convention="opengl",
                    )
                    svc = EnvironmentService(
                        adapter,
                        EpisodeInfo(
                            episode_id=f"ep_{req_task}", task="pick up the bowl", integration="libero_plus",
                            environment=adapter.description, metadata=adapter.metadata,
                            capabilities=["pose", "published_observations"],
                        ),
                        ArtifactStore(t / "srv_artifacts"),
                    )
                    svc.initialize()
                    port = _allocate_ephemeral_port("127.0.0.1")
                    app = FastAPI()
                    app.include_router(build_router(svc))
                    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
                    th = threading.Thread(target=server.run, daemon=True)
                    th.start()
                    deadline = time.monotonic() + 10.0
                    while not server.started and time.monotonic() < deadline:
                        time.sleep(0.02)
                    try:
                        sess_args = SimpleNamespace(
                            env_url=f"http://127.0.0.1:{port}",
                            integration="libero_plus",
                            run_id=f"ep_{req_task}",
                            task=req_task,
                            suite="libero_spatial",
                            seed=0,
                            sam3_url=None,
                            no_sam3=True,
                            skill_writing=False,
                            crop_zoom=False,
                            model="test-model",
                            agent_backend="codex",
                            instruction=None,
                            max_turns=0,
                            episode_timeout_s=60,
                            reasoning_effort=None,
                        )
                        ctx = IntegrationContext(
                            args=sess_args,
                            session_dir=t / "session",
                            artifacts=ArtifactStore(t / "sess_artifacts"),
                            tracer=None,
                        )
                        (t / "session").mkdir(parents=True)
                        session = PreparedEpisodeSession(ctx, configure_tools=lambda s: ())
                        session.start()
                        session.close()

                        from pi_rua.envs.adapters.base import EpisodeOutcome

                        run_record = build_run_result(
                            sess_args,
                            agent_result=None,
                            error_msg=None,
                            elapsed_s=1.0,
                            outcome=EpisodeOutcome(success=True, accepted=True),
                        )
                        raw_obs = RawAttemptObservation(
                            expected_task=req_task,
                            expected_unit_key=unit_key,
                            expected_seed=0,
                            expected_integration="libero_plus",
                        )
                        self.assertIsNone(
                            _check_result_identity(run_record, raw_obs),
                            f"Identity mismatch for task={req_task!r}: {run_record}",
                        )
                    finally:
                        server.should_exit = True
                        th.join(timeout=5.0)
                        svc.close()

        # 3. Verify run_doctor('libero_plus', runtime_python=..., native_root=...) executes all 6 steps cleanly
        try:
            from .test_deployment_registry_and_doctor import _InProcessHttpDeployment
        except ImportError:
            from test_deployment_registry_and_doctor import _InProcessHttpDeployment

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fake_git = t / "lp_checkout"
            for sub in ("bddl_files", "init_files", "assets"):
                (fake_git / "libero" / "libero" / sub).mkdir(parents=True)
            (fake_git / ".git").mkdir()
            with (
                patch("pi_rua.envs.deployment.doctor.check_python", return_value={"python": "3.11", "package_version": "test"}),
                patch("pi_rua.envs.deployment.doctor._probe_gpu_and_rendering", return_value={"requested_gpu": 0, "nvidia_smi_gpus": []}),
                patch("pi_rua.envs.adapters._shared.libero.subprocess.check_output", side_effect=[LP_REVISION, ""]),
            ):
                rep = run_doctor(
                    "libero_plus",
                    runtime_python=sys.executable,
                    native_root=fake_git,
                    image_size=64,
                    deployment_factory=lambda a, ad, out, rid: _InProcessHttpDeployment(a, ad, out, rid, mode="healthy", size=(64, 64)),
                )
            self.assertTrue(rep["passed"], rep)


if __name__ == "__main__":
    unittest.main()
