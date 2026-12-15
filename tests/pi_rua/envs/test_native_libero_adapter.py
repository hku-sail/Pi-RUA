"""Unit tests for the native LIBERO adapter (zero robouse dependency)."""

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
from exp_runner.config import (
    build_episode_spec,
    expand_units,
    find_workspace_root,
    read_yaml,
    resolve_benchmark_env,
)
from exp_runner.harness import freeze_experiment_harness, resolve_experiment_harness

from pi_rua.envs.adapters import load_integration
from pi_rua.envs.adapters.libero import deployment as libero_dep
from pi_rua.envs.adapters.libero.server import (
    CAMERAS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SETTLE_STEPS,
    SUITE_MAX_STEPS,
    parse_libero_task_id,
    parse_pinned_task_dir,
    resolve_task_addressing,
)
from pi_rua.envs.adapters.libero.server import (
    parser as libero_parser,
)
from pi_rua.envs.adapters.libero.server import (
    prepare as libero_prepare,
)
from pi_rua.envs.deployment.config import Runtime, validate_deployment
from pi_rua.envs.deployment.registry import discover_recipes, resolve_env_spec
from pi_rua.interfaces.config import resolve_episode_spec


def _pinhole_intrinsic(sim, cam_name: str, height: int, width: int) -> np.ndarray:
    fovy = 45.0 if cam_name == "agentview" else 60.0
    f = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _fake_extrinsic(sim, cam_name: str) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = [0.6, 0.0, 0.85] if cam_name == "agentview" else [0.0, 0.0, 0.45]
    return t


def _install_fake_robosuite(convention: str = "opengl") -> dict[str, ModuleType]:
    rs = ModuleType("robosuite")
    rs_utils = ModuleType("robosuite.utils")
    rs_cam = ModuleType("robosuite.utils.camera_utils")
    rs_cam.get_camera_intrinsic_matrix = _pinhole_intrinsic
    rs_cam.get_camera_extrinsic_matrix = _fake_extrinsic
    rs_cam.get_real_depth_map = lambda sim, depth: depth.astype(np.float32) * 2.0
    rs.macros = SimpleNamespace(IMAGE_CONVENTION=convention)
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


def _install_fake_libero_stack(
    *,
    num_init_states: int = 10,
    language_instruction: str = "pick up the black bowl and place it on the plate",
    task_language: str = "fallback task language",
    convention: str = "opengl",
):
    recorded: dict = {
        "env_kwargs": {},
        "set_init_states": [],
        "steps": [],
        "seed": None,
        "reset_called": 0,
        "closed": 0,
    }

    class _FakeOffScreenEnv:
        def __init__(self, **kwargs):
            recorded["env_kwargs"].update(kwargs)
            self.noise = 0
            self.language_instruction = language_instruction
            self.sim = SimpleNamespace(
                model=SimpleNamespace(_model=None),
                data=SimpleNamespace(_data=None, time=0.0),
            )

        def seed(self, s):
            recorded["seed"] = s

        def reset(self):
            recorded["reset_called"] += 1

        def set_init_state(self, st):
            recorded["set_init_states"].append(np.asarray(st, dtype=np.float64).copy())
            return self._obs()

        def _obs(self):
            h = recorded["env_kwargs"]["camera_heights"]
            w = recorded["env_kwargs"]["camera_widths"]
            out = {}
            for cam in recorded["env_kwargs"]["camera_names"]:
                out[f"{cam}_image"] = np.full((h, w, 3), 110, dtype=np.uint8)
                if recorded["env_kwargs"].get("camera_depths"):
                    out[f"{cam}_depth"] = np.full((h, w), 0.5, dtype=np.float32)
            return out

        def step(self, act):
            recorded["steps"].append(list(act))
            return self._obs(), 0.0, False, {}

        def check_success(self):
            return False

        def close(self):
            recorded["closed"] += 1

    class _FakeSuite:
        def __init__(self, task_order_index=0):
            self.task_order_index = task_order_index

        def get_task_names(self):
            return [f"task_{i}" for i in range(15)]

        def get_task(self, idx):
            return SimpleNamespace(name=f"task_{idx}", language=task_language)

        def get_task_init_states(self, idx):
            return [np.full(12, float(i), dtype=np.float64) for i in range(num_init_states)]

        def get_task_bddl_file_path(self, idx):
            return f"/tmp/fake_task_{idx}.bddl"

    libero_mod = ModuleType("libero")
    libero_sub = ModuleType("libero.libero")
    bench_mod = ModuleType("libero.libero.benchmark")
    bench_mod.get_benchmark_dict = lambda: {s: _FakeSuite for s in SUITE_MAX_STEPS}
    libero_sub.benchmark = bench_mod
    envs_mod = ModuleType("libero.libero.envs")
    envs_mod.OffScreenRenderEnv = _FakeOffScreenEnv

    modules = {
        **_install_fake_robosuite(convention=convention),
        "libero": libero_mod,
        "libero.libero": libero_sub,
        "libero.libero.benchmark": bench_mod,
        "libero.libero.envs": envs_mod,
        "robouse": None,  # Guarantee zero robouse import inside server.prepare()!
    }
    return modules, recorded


class NativeLiberoAdapterTests(unittest.TestCase):
    def test_registry_resolution_native_libero_vs_legacy_robouse_libero(self) -> None:
        discovered = discover_recipes()
        self.assertIn("libero", discovered)
        self.assertNotIn("robouse_libero", discovered)

        native = resolve_env_spec("libero")
        self.assertEqual(native.alias, "libero")
        self.assertEqual(native.recipe_name, "libero-native")
        self.assertEqual(native.integration, "libero")
        self.assertIsNone(native.runtime_profile)
        self.assertFalse(any("robouse" in pkg for pkg in native.recipe.settings.get("packages", [])))
        self.assertNotIn("robouse", native.recipe.settings.get("imports", []))
        self.assertIn("hf-libero==0.1.4", native.recipe.settings.get("packages", []))
        self.assertIn("robosuite==1.4.0", native.recipe.settings.get("packages", []))

        for retired in ("robouse_libero", "robouse-libero", "robouse:libero"):
            with self.assertRaises(KeyError):
                resolve_env_spec(retired)

        int_spec = load_integration("libero").get_integration_spec()
        self.assertEqual(int_spec.deployment_module, "pi_rua.envs.adapters.libero.deployment")
        self.assertEqual(libero_dep.SERVER_MODULE, "pi_rua.envs.adapters.libero.server")

    def test_planner_side_import_without_scipy_mujoco_or_robouse(self) -> None:
        ws = find_workspace_root()
        env = {**os.environ, "PYTHONPATH": str(ws / "src")}
        script = "\n".join([
            "import sys",
            "for m in ('scipy', 'robouse', 'mujoco', 'robosuite', 'libero'):",
            "    sys.modules[m] = None",
            "import pi_rua.envs.adapters.libero as mod",
            "import pi_rua.envs.adapters.libero.deployment as dep",
            "import pi_rua.envs.adapters.libero.server as srv",
            "from pi_rua.envs.deployment.registry import resolve_env_spec",
            "assert mod.get_integration_spec().deployment_module == 'pi_rua.envs.adapters.libero.deployment'",
            "assert resolve_env_spec('libero').recipe_name == 'libero-native'",
            "assert dep.default_options().settle_steps == 50",
            "assert srv.SUITE_MAX_STEPS['libero_10'] == 520",
        ])
        res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_shorthand_task_id_parsing_and_rejection(self) -> None:
        self.assertEqual(parse_libero_task_id("libero-spatial-0"), ("libero_spatial", 0, None))
        self.assertEqual(parse_libero_task_id("libero-10-3"), ("libero_10", 3, None))
        self.assertEqual(parse_libero_task_id("libero-goal-2-state05"), ("libero_goal", 2, 5))
        self.assertEqual(parse_libero_task_id("libero-object-9-state00"), ("libero_object", 9, 0))
        self.assertEqual(parse_libero_task_id("libero-90-42"), ("libero_90", 42, None))

        # Resolved addressing defaults init_state_index to 0 when seed=0 and -stateNN is absent
        r1 = resolve_task_addressing(SimpleNamespace(task="libero-spatial-0", seed=0))
        self.assertEqual((r1["suite"], r1["task_ref"], r1["init_state_index"]), ("libero_spatial", 0, 0))
        r2 = resolve_task_addressing(SimpleNamespace(task="libero-10-3", seed=0))
        self.assertEqual((r2["suite"], r2["task_ref"], r2["init_state_index"]), ("libero_10", 3, 0))
        r3 = resolve_task_addressing(SimpleNamespace(task="libero-goal-2-state05", seed=0))
        self.assertEqual((r3["suite"], r3["task_ref"], r3["init_state_index"]), ("libero_goal", 2, 5))

        for bad in ("", "spatial-0", "libero-unknown-0", "libero-spatial", "libero-spatial-abc", "libero-spatial-0-st3"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                parse_libero_task_id(bad)

        # Conflicting --suite or --init-state-index rejected loudly
        with self.assertRaises(ValueError):
            resolve_task_addressing(SimpleNamespace(task="libero-spatial-0", suite="libero_goal", seed=0))
        with self.assertRaises(ValueError):
            resolve_task_addressing(SimpleNamespace(task="libero-goal-2-state05", init_state_index=1, seed=0))

    def test_pinned_task_dir_frontmatter_parsing_and_zero_robouse_instruction(self) -> None:
        ws = find_workspace_root()
        # 1. Verify real pinned task dirs parse cleanly with robouse blocked
        with patch.dict(sys.modules, {"robouse": None}):
            p_base = parse_pinned_task_dir(ws / "src/pi_rua/envs/adapters/libero/pinned_tasks/tasks/libero-spatial-0")
            self.assertEqual(p_base["task_id"], "libero-spatial-0")
            self.assertEqual(p_base["suite"], "libero_spatial")
            self.assertEqual(p_base["task_index"], 0)
            self.assertEqual(p_base["max_steps"], 280)
            self.assertEqual(p_base["settle_steps"], 50)
            self.assertIsInstance(p_base["init_state"], list)
            self.assertGreater(len(p_base["init_state"]), 10)

            p_var = parse_pinned_task_dir(
                ws / "src/pi_rua/envs/adapters/libero/pinned_tasks/tasks_variants/spatial0_states10/libero-spatial-0-state03"
            )
            self.assertEqual(p_var["task_id"], "libero-spatial-0-state03")
            self.assertEqual(p_var["init_state_index"], 3)
            self.assertIsInstance(p_var["init_state"], list)

        # 2. Synthetic TASK.md with literal init_state + robouse CLI prose body
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg_dir = t / "libero-cfg"
            cfg_dir.mkdir()
            (cfg_dir / "config.yaml").write_text("benchmark_root: /tmp\n", encoding="utf-8")

            tdir_vec = t / "pinned_vec"
            tdir_vec.mkdir()
            (tdir_vec / "TASK.md").write_text(
                "---\n"
                "robouse:\n"
                "  id: libero-goal-7\n"
                "  backend: libero\n"
                "  suite: libero_goal\n"
                "  task_index: 7\n"
                "  max_steps: 300\n"
                "  settle_steps: 50\n"
                "  init_state: [1.25, -2.5, 3.75, 4.0]\n"
                "---\n"
                "# Dead RoboUse CLI prose\n"
                "Use `robo act DX DY DZ` and `robo observe --image` at 256x256.\n",
                encoding="utf-8",
            )

            modules, recorded = _install_fake_libero_stack(language_instruction="turn on the stove")
            with (
                patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(cfg_dir)}),
                patch.dict(sys.modules, modules),
                patch("importlib.metadata.version", return_value="1.4.0"),
                patch(
                    "pi_rua.envs.adapters._shared.libero._create_osc_binding",
                    side_effect=lambda n, k: _make_fake_osc_binding()(n, k),
                ),
            ):
                args = libero_parser().parse_args([
                    "--task-dir",
                    str(tdir_vec),
                    "--run-id",
                    "ep_vec",
                    "--output-dir",
                    str(t / "out_vec"),
                ])
                adapter = libero_prepare(args)
                self.assertEqual(adapter.instruction, "turn on the stove")
                self.assertNotIn("robo act", adapter.instruction)
                self.assertNotIn("robo observe", adapter.instruction)
                self.assertEqual(adapter.metadata["init_state_source"], "pinned_task_dir")
                self.assertEqual(adapter.metadata["task_id"], "libero-goal-7")
                self.assertEqual(len(recorded["set_init_states"]), 1)
                np.testing.assert_allclose(recorded["set_init_states"][0], [1.25, -2.5, 3.75, 4.0])

            # 3. Synthetic task.md with init_state_index (no literal init_state) -> modulo wrapping!
            tdir_idx = t / "pinned_idx"
            tdir_idx.mkdir()
            (tdir_idx / "task.md").write_text(
                "---\n"
                "robouse:\n"
                "  id: libero-object-2\n"
                "  backend: libero\n"
                "  suite: libero_object\n"
                "  task_index: 2\n"
                "  init_state_index: 13\n"
                "---\n"
                "More ignored robouse prose.\n",
                encoding="utf-8",
            )
            modules2, recorded2 = _install_fake_libero_stack(num_init_states=10, language_instruction="pick up dressing")
            with (
                patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(cfg_dir)}),
                patch.dict(sys.modules, modules2),
                patch("importlib.metadata.version", return_value="1.4.0"),
                patch(
                    "pi_rua.envs.adapters._shared.libero._create_osc_binding",
                    side_effect=lambda n, k: _make_fake_osc_binding()(n, k),
                ),
            ):
                args2 = libero_parser().parse_args([
                    "--task-dir",
                    str(tdir_idx),
                    "--run-id",
                    "ep_idx",
                    "--output-dir",
                    str(t / "out_idx"),
                ])
                adapter2 = libero_prepare(args2)
                self.assertEqual(adapter2.instruction, "pick up dressing")
                self.assertEqual(adapter2.metadata["init_state_source"], "official_init_states")
                self.assertEqual(adapter2.metadata["init_state_index"], 3)  # 13 % 10 == 3
                np.testing.assert_allclose(recorded2["set_init_states"][0], np.full(12, 3.0))

    def test_lerobot_protocol_budgets_settle50_modulo_wrap_and_320_resolution(self) -> None:
        self.assertEqual(
            SUITE_MAX_STEPS,
            {
                "libero_spatial": 280,
                "libero_object": 280,
                "libero_goal": 300,
                "libero_10": 520,
                "libero_90": 400,
            },
        )
        self.assertEqual(DEFAULT_SETTLE_STEPS, 50)
        self.assertEqual(DEFAULT_IMAGE_SIZE, 320)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg_dir = t / "libero-cfg"
            cfg_dir.mkdir()
            (cfg_dir / "config.yaml").write_text("benchmark_root: /tmp\n", encoding="utf-8")

            for suite_name, expected_budget in SUITE_MAX_STEPS.items():
                modules, recorded = _install_fake_libero_stack(
                    num_init_states=7,
                    language_instruction="",
                    task_language=f"language for {suite_name}",
                )
                with (
                    patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(cfg_dir)}),
                    patch.dict(sys.modules, modules),
                    patch("importlib.metadata.version", return_value="1.4.0"),
                    patch(
                        "pi_rua.envs.adapters._shared.libero._create_osc_binding",
                        side_effect=lambda n, k: _make_fake_osc_binding()(n, k),
                    ),
                ):
                    args = libero_parser().parse_args([
                        "--suite",
                        suite_name,
                        "--task",
                        "1",
                        "--init-state-index",
                        "17",  # 17 % 7 == 3
                        "--run-id",
                        f"ep_{suite_name}",
                        "--output-dir",
                        str(t / f"out_{suite_name}"),
                    ])
                    adapter = libero_prepare(args)
                    self.assertEqual(adapter.max_steps, expected_budget)
                    self.assertEqual(adapter.description.max_episode_steps, expected_budget)
                    self.assertEqual(recorded["env_kwargs"]["horizon"], expected_budget + 50)
                    self.assertEqual(recorded["env_kwargs"]["camera_widths"], 320)
                    self.assertEqual(recorded["env_kwargs"]["camera_heights"], 320)
                    self.assertFalse(recorded["env_kwargs"]["camera_depths"])
                    self.assertEqual(len(recorded["steps"]), 50)
                    self.assertTrue(all(step == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0] for step in recorded["steps"]))
                    self.assertEqual(adapter.metadata["init_state_index"], 3)
                    np.testing.assert_allclose(recorded["set_init_states"][0], np.full(12, 3.0))
                    # Fallback to task.language when env.language_instruction is empty
                    self.assertEqual(adapter.instruction, f"language for {suite_name}")

    def test_calibration_extrinsics_and_depth_rejection_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg_dir = t / "libero-cfg"
            cfg_dir.mkdir()
            (cfg_dir / "config.yaml").write_text("benchmark_root: /tmp\n", encoding="utf-8")

            # 1. calibration_enabled=False -> strips K & T cleanly
            modules1, _ = _install_fake_libero_stack()
            with (
                patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(cfg_dir)}),
                patch.dict(sys.modules, modules1),
                patch("importlib.metadata.version", return_value="1.4.0"),
                patch(
                    "pi_rua.envs.adapters._shared.libero._create_osc_binding",
                    side_effect=lambda n, k: _make_fake_osc_binding()(n, k),
                ),
            ):
                args_nocal = libero_parser().parse_args([
                    "--task",
                    "libero-spatial-0",
                    "--no-camera-calibration",
                    "--run-id",
                    "ep_nocal",
                    "--output-dir",
                    str(t / "out_nocal"),
                ])
                ad_nocal = libero_prepare(args_nocal)
                self.assertFalse(ad_nocal.description.metadata["camera_intrinsics_enabled"])
                self.assertFalse(ad_nocal.description.metadata["camera_extrinsics_enabled"])
                self.assertTrue(all(not c.has_calibration for c in ad_nocal.description.cameras))
                cap_nocal = ad_nocal.capture()
                for cam in CAMERAS:
                    self.assertIsNone(cap_nocal.cameras[cam].intrinsic_K)
                    self.assertIsNone(cap_nocal.cameras[cam].T_world_from_optical)
                    self.assertEqual(cap_nocal.cameras[cam].calibration["status"], "unavailable")

            # 2. extrinsics_enabled=False -> keeps K, strips T
            modules2, _ = _install_fake_libero_stack()
            with (
                patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(cfg_dir)}),
                patch.dict(sys.modules, modules2),
                patch("importlib.metadata.version", return_value="1.4.0"),
                patch(
                    "pi_rua.envs.adapters._shared.libero._create_osc_binding",
                    side_effect=lambda n, k: _make_fake_osc_binding()(n, k),
                ),
            ):
                args_noext = libero_parser().parse_args([
                    "--task",
                    "libero-spatial-0",
                    "--no-camera-extrinsics",
                    "--run-id",
                    "ep_noext",
                    "--output-dir",
                    str(t / "out_noext"),
                ])
                ad_noext = libero_prepare(args_noext)
                self.assertTrue(ad_noext.description.metadata["camera_intrinsics_enabled"])
                self.assertFalse(ad_noext.description.metadata["camera_extrinsics_enabled"])
                cap_noext = ad_noext.capture()
                for cam in CAMERAS:
                    self.assertIsNotNone(cap_noext.cameras[cam].intrinsic_K)
                    self.assertIsNone(cap_noext.cameras[cam].T_world_from_optical)
                    self.assertEqual(cap_noext.cameras[cam].calibration["status"], "intrinsics_only")

            # 3. Disabling calibration or extrinsics with depth=True rejected in both server.prepare & deployment.validate
            for extra_flag in ("--no-camera-calibration", "--no-camera-extrinsics"):
                bad_args = libero_parser().parse_args([
                    "--task",
                    "libero-spatial-0",
                    extra_flag,
                    "--depth",
                    "--run-id",
                    "ep_bad",
                    "--output-dir",
                    str(t / "out_bad"),
                ])
                with self.assertRaises(ValueError):
                    libero_prepare(bad_args)

            with self.assertRaises(ValueError):
                validate_deployment(SimpleNamespace(
                    command="deploy", service="env", integration="libero",
                    task="libero-spatial-0", depth=True, camera_calibration=False, deploy_gpu=0, port=18783,
                ))
            with self.assertRaises(ValueError):
                validate_deployment(SimpleNamespace(
                    command="deploy", service="env", integration="libero",
                    task="libero-spatial-0", depth=True, camera_extrinsics=False, deploy_gpu=0, port=18783,
                ))

    def test_unit_cli_args_plan_and_shipped_benchmark_configs(self) -> None:
        ws = find_workspace_root()

        # 1. unit_cli_args for pinned_task_dirs
        pinned_dir = ws / "src/pi_rua/envs/adapters/libero/pinned_tasks/tasks/libero-spatial-0"
        cli_pinned = libero_dep.unit_cli_args(
            {"id": "libero-spatial-0", "task_dir": str(pinned_dir), "suite": "libero_spatial", "seed": 0, "max_steps": 280, "settle_steps": 50}
        )
        self.assertEqual(cli_pinned[cli_pinned.index("--task-dir") + 1], str(pinned_dir.resolve()))
        self.assertEqual(cli_pinned[cli_pinned.index("--task") + 1], "libero-spatial-0")
        self.assertEqual(cli_pinned[cli_pinned.index("--settle-steps") + 1], "50")
        self.assertEqual(cli_pinned[cli_pinned.index("--max-steps") + 1], "280")

        # 2. unit_cli_args for shorthand task_id
        cli_short = libero_dep.unit_cli_args(task_id="libero-10-3", seed=2)
        self.assertEqual(cli_short, ["--task", "libero-10-3", "--seed", "2"])

        # 3. unit_cli_args for explicit (suite, task_index, init_state_index)
        cli_explicit = libero_dep.unit_cli_args(
            suite="libero_goal", task_index=7, init_state_index=4, max_steps=300, settle_steps=50
        )
        self.assertEqual(
            cli_explicit,
            ["--suite", "libero_goal", "--task-index", "7", "--init-state-index", "4", "--settle-steps", "50", "--max-steps", "300"],
        )

        # 4. plan() works cleanly for pinned_task_dir AND shorthand task_id
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            rt = Runtime("libero-native", sys.executable, "a" * 64, "base-venv", t, {"suites": list(SUITE_MAX_STEPS)})
            plan_pinned = libero_dep.plan(
                SimpleNamespace(
                    task="libero-spatial-0",
                    task_dir=pinned_dir,
                    suite="libero_spatial",
                    seed=0,
                    depth=False,
                    cameras=["agentview", "robot0_eye_in_hand"],
                    host="127.0.0.1",
                    port=18783,
                    _harness_bundle_dict={"resolved": {"sensors": {"image_size": 320, "strict_image_size_check": True}}},
                ),
                rt,
                t / "out_pinned",
                "run_libero_1",
            )
            cmd = list(plan_pinned.command)
            self.assertIn("pi_rua.envs.adapters.libero.server", cmd)
            self.assertEqual(cmd[cmd.index("--task-dir") + 1], str(pinned_dir.resolve()))
            self.assertEqual(cmd[cmd.index("--image-size") + 1], "320")
            self.assertIn("--strict-image-size-check", cmd)
            self.assertEqual(plan_pinned.expected["integration"], "libero")
            self.assertEqual(plan_pinned.expected["metadata.task_id"], "libero-spatial-0")
            self.assertEqual(plan_pinned.expected["metadata.suite"], "libero_spatial")

        # 5. Shipped configs/benchmarks/libero.yaml & libero_managed.yaml resolve cleanly across all taskset modes
        rt_cfg = {"planner_python": sys.executable, "cache_dir": ".runtime-cache/test"}
        proto_v2 = read_yaml(ws / "configs/protocols/direct_rgb_compact_v2.yaml")
        model_cfg = {"model": "test-model", "provider_profile": "passthrough.responses", "provider_url": "http://127.0.0.1:1/v1"}

        for bench_file in ("configs/benchmarks/libero.yaml", "configs/benchmarks/libero_managed.yaml"):
            bench_raw = read_yaml(ws / bench_file)
            bench = resolve_benchmark_env(ws, rt_cfg, bench_raw, offline=True)
            self.assertEqual(bench["integration"], "libero")
            self.assertIsNone(bench.get("runtime_profile"))
            self.assertNotIn("ROBOUSE_CACHE_DIR", bench.get("native_env") or {})
            self.assertNotIn("LIBERO_CONFIG_PATH", bench.get("native_env") or {})

            for ts_file in (
                "configs/tasksets/libero/baseline_12.yaml",
                "configs/tasksets/libero/spatial0_states10.yaml",
                "configs/tasksets/libero/all_40.yaml",
            ):
                units = expand_units(ws, read_yaml(ws / ts_file), repeats=1)
                with tempfile.TemporaryDirectory() as tmp:
                    rh = resolve_experiment_harness(benchmark_cfg=bench, protocol_cfg=proto_v2, model_cfg=model_cfg)
                    _, bundle_p = freeze_experiment_harness(rh, workspace_root=ws, run_dir=Path(tmp) / "bundle")
                    ep_spec = build_episode_spec(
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
                    parsed = resolve_episode_spec(ep_spec)
                    self.assertEqual(parsed.integration, "libero")
                    self.assertEqual(parsed.task, units[0]["id"])
                    self.assertEqual(parsed.suite, units[0]["suite"])

    def test_verify_assets_checks_libero_config_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg_dir = t / "libero-config"
            cfg_dir.mkdir()
            rt_missing = Runtime(
                "libero-native", sys.executable, "a" * 64, "base-venv", t, {}, {"LIBERO_CONFIG_PATH": str(cfg_dir)}
            )
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LIBERO_CONFIG_PATH", None)
                with self.assertRaises(FileNotFoundError):
                    libero_dep.verify_assets(rt_missing)

            (cfg_dir / "config.yaml").write_text("benchmark_root: /tmp\n", encoding="utf-8")
            result = libero_dep.verify_assets(rt_missing)
            self.assertTrue(result["assets_ok"])
            self.assertEqual(result["libero_config"], str((cfg_dir / "config.yaml").resolve()))

    def test_post_merge_audit_convention_sync_strict_camera_dims_pinned_init_conflict_and_config_fallback(self) -> None:
        """Regressions for H2 (--convention opencv sync), M5 (strict camera_width), M6 (pinned init conflict), L2."""
        from pi_rua.envs.adapters.libero.server import (
            _ensure_libero_config,
            _resolve_camera_resolution,
            resolve_task_addressing,
        )

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg_dir = t / "libero-cfg"
            cfg_dir.mkdir()
            (cfg_dir / "config.yaml").write_text("benchmark_root: /tmp\n", encoding="utf-8")

            # H2: --convention opencv must update robosuite.macros.IMAGE_CONVENTION BEFORE OffScreenRenderEnv()
            modules, recorded = _install_fake_libero_stack(convention="opengl")
            seen_macro_at_env_init: list[str] = []
            orig_env_cls = modules["libero.libero.envs"].OffScreenRenderEnv

            class _SpyEnv(orig_env_cls):
                def __init__(self, **kwargs):
                    seen_macro_at_env_init.append(modules["robosuite"].macros.IMAGE_CONVENTION)
                    super().__init__(**kwargs)

            modules["libero.libero.envs"].OffScreenRenderEnv = _SpyEnv
            with (
                patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(cfg_dir)}),
                patch.dict(sys.modules, modules),
                patch("importlib.metadata.version", return_value="1.4.0"),
                patch(
                    "pi_rua.envs.adapters._shared.libero._create_osc_binding",
                    side_effect=lambda n, k: _make_fake_osc_binding()(n, k),
                ),
            ):
                args_cv = libero_parser().parse_args([
                    "--task", "libero-spatial-0",
                    "--convention", "opencv",
                    "--run-id", "ep_cv",
                    "--output-dir", str(t / "out_cv"),
                ])
                adapter_cv = libero_prepare(args_cv)
                self.assertEqual(seen_macro_at_env_init, ["opencv"])
                self.assertEqual(adapter_cv.convention, "opencv")
                self.assertEqual(adapter_cv.metadata["image_convention"], "opencv")

                # --convention auto preserves current macros.IMAGE_CONVENTION ("opencv")
                args_auto = libero_parser().parse_args([
                    "--task", "libero-spatial-0",
                    "--convention", "auto",
                    "--run-id", "ep_auto",
                    "--output-dir", str(t / "out_auto"),
                ])
                adapter_auto = libero_prepare(args_auto)
                self.assertEqual(seen_macro_at_env_init[-1], "opencv")
                self.assertEqual(adapter_auto.convention, "opencv")

                # --convention opengl flips macro back to "opengl"
                args_gl = libero_parser().parse_args([
                    "--task", "libero-spatial-0",
                    "--convention", "opengl",
                    "--run-id", "ep_gl",
                    "--output-dir", str(t / "out_gl"),
                ])
                adapter_gl = libero_prepare(args_gl)
                self.assertEqual(seen_macro_at_env_init[-1], "opengl")
                self.assertEqual(adapter_gl.convention, "opengl")

            # M5: conflicting --camera-width/--camera-height under --strict-image-size-check raises in server & deployment
            bad_args = libero_parser().parse_args([
                "--task", "libero-spatial-0",
                "--image-size", "320",
                "--camera-width", "256",
                "--strict-image-size-check",
                "--run-id", "ep_dim",
                "--output-dir", str(t / "out_dim"),
            ])
            with self.assertRaises(ValueError) as dim_ctx:
                _resolve_camera_resolution(bad_args)
            self.assertIn("strict-image-size-check", str(dim_ctx.exception))

            with self.assertRaises(ValueError) as dep_dim_ctx:
                libero_dep.server_args(
                    SimpleNamespace(
                        task="libero-spatial-0",
                        camera_width=None,
                        camera_height=256,
                        _harness_bundle_dict={
                            "resolved": {"sensors": {"image_size": 320, "strict_image_size_check": True}}
                        },
                    ),
                    output=t / "out_dep",
                    run_id="ep_dep",
                )
            self.assertIn("strict_image_size_check", str(dep_dim_ctx.exception))
            self.assertIn("(320x256)", str(dep_dim_ctx.exception))

            # Non-strict single-axis override in main() must preserve args.image_size for prepare()'s second resolution
            captured_main: dict[str, object] = {}

            def _fake_serve(prepare_fn, parsed_args, name, *, expected_camera_sizes=None):
                captured_main["second_res"] = _resolve_camera_resolution(parsed_args)
                captured_main["expected"] = expected_camera_sizes

            from pi_rua.envs.adapters.libero import server as libero_server_mod

            with (
                patch.object(sys, "argv", [
                    "libero-server",
                    "--task", "libero-spatial-0",
                    "--image-size", "256",
                    "--camera-width", "128",
                    "--run-id", "ep_rect",
                    "--output-dir", str(t / "out_rect"),
                ]),
                patch("pi_rua.envs.adapters.simulation.serve_episode", side_effect=_fake_serve),
            ):
                libero_server_mod.main()
            self.assertEqual(captured_main["second_res"], (128, 256))
            self.assertEqual(
                captured_main["expected"],
                {"agentview": (256, 128), "robot0_eye_in_hand": (256, 128)},
            )

            # M6: conflicting --init-state-index (including explicit 0!) with pinned literal init_state fails loudly
            tdir_vec = t / "pinned_vec"
            tdir_vec.mkdir()
            (tdir_vec / "task.md").write_text(
                "---\n"
                "robouse:\n"
                "  id: libero-goal-7\n"
                "  backend: libero\n"
                "  suite: libero_goal\n"
                "  task_index: 7\n"
                "  init_state: [1.0, 2.0, 3.0]\n"
                "---\n",
                encoding="utf-8",
            )
            for bad_idx in ("0", "3"):
                conflict_args = libero_parser().parse_args([
                    "--task-dir", str(tdir_vec),
                    "--init-state-index", bad_idx,
                    "--run-id", f"ep_conflict_{bad_idx}",
                    "--output-dir", str(t / f"out_conflict_{bad_idx}"),
                ])
                with self.assertRaises(ValueError) as init_ctx:
                    resolve_task_addressing(conflict_args)
                self.assertIn("conflicts with pinned literal init_state", str(init_ctx.exception))

            # L2: stale/malformed/non-dict config.yaml triggers private fallback via hf-libero OR find_spec('libero.libero')
            import importlib.metadata

            for tag, content in (
                ("stale", "benchmark_root: /nonexistent/old/robouse-libero\n"),
                ("malformed", "benchmark_root: [unclosed\n"),
                ("non_dict", "- a\n- b\n"),
            ):
                stale_cfg_dir = t / f"cfg-{tag}"
                stale_cfg_dir.mkdir()
                (stale_cfg_dir / "config.yaml").write_text(content, encoding="utf-8")
                fake_dist_root = t / f"fake_pkg_{tag}" / "libero" / "libero"
                fake_dist_root.mkdir(parents=True)
                fallback_out = t / f"fallback_out_{tag}"
                if tag == "stale":
                    fake_dist = SimpleNamespace(locate_file=lambda rel, r=fake_dist_root: r)
                    with (
                        patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(stale_cfg_dir)}),
                        patch("importlib.metadata.distribution", return_value=fake_dist),
                    ):
                        _ensure_libero_config(fallback_out)
                        self.assertEqual(os.environ["LIBERO_CONFIG_PATH"], str((fallback_out / "libero-config").resolve()))
                        self.assertTrue((fallback_out / "libero-config" / "config.yaml").is_file())
                else:
                    fake_spec = SimpleNamespace(origin=str(fake_dist_root / "__init__.py"), submodule_search_locations=None)
                    with (
                        patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(stale_cfg_dir)}),
                        patch("importlib.metadata.distribution", side_effect=importlib.metadata.PackageNotFoundError("hf-libero")),
                        patch("importlib.util.find_spec", return_value=fake_spec),
                    ):
                        _ensure_libero_config(fallback_out)
                        self.assertEqual(os.environ["LIBERO_CONFIG_PATH"], str((fallback_out / "libero-config").resolve()))
                        self.assertTrue((fallback_out / "libero-config" / "config.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
