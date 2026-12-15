"""Unit tests for native single-process RoboCasa adapter, task registry, deployment, and assets."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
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
    ArmCommand,
    ArmControlCapabilities,
    ArmState,
    Pose,
    PoseCommand,
    RequestRejected,
)
from pi_rua.core.spec import EpisodeRunSpec
from pi_rua.envs.adapters.robocasa import deployment as rc_dep
from pi_rua.envs.adapters.robocasa.adapter import CAMERAS, RoboCasaAdapter
from pi_rua.envs.adapters.robocasa.tasks import (
    PINNED_TASKS,
    list_pinned_tasks,
    load_bundled_ep_meta,
    resolve_ep_meta_paths,
    resolve_task,
)
from pi_rua.envs.deployment.config import Runtime
from pi_rua.envs.deployment.registry import resolve_env_spec
from pi_rua.envs.deployment.runtime import publish_runtime, runtime_root
from pi_rua.envs.services.environment.snapshots import CameraFrame
from pi_rua.interfaces.config import resolve_episode_spec


class _FakeEnv:
    def __init__(self, *, lang: str = "Turn on the rear left burner of the stove.", succeed_on_step: int | None = None):
        self._lang = lang
        self._succeed_on_step = succeed_on_step
        self.action_dim = 12
        self.step_actions: list[list[float]] = []
        self.closed = False
        self.robots = []
        self.sim = SimpleNamespace(
            model=SimpleNamespace(
                _model=SimpleNamespace(camera=lambda name: name),
            ),
            data=SimpleNamespace(_data=SimpleNamespace(), time=1.25),
            _render_context_offscreen=SimpleNamespace(vopt=SimpleNamespace(geomgroup=[0, 1, 1, 0, 0, 0])),
        )

    def get_ep_meta(self) -> dict:
        return {"lang": self._lang}

    def step(self, action):
        self.step_actions.append(list(action))
        return {}, 0.0, False, {}

    def _check_success(self) -> bool:
        if self._succeed_on_step is None:
            return False
        return len(self.step_actions) >= self._succeed_on_step

    def close(self) -> None:
        self.closed = True


class _FakeOSC:
    hz = 20.0
    control_point = "panda_fingerpad_midpoint"

    def __init__(self, native, *, fixed_orientation: bool = False):
        self.native = native
        self.fixed_orientation = fixed_orientation
        self.names = ("arm",)
        self._hybrid_mobile_base_indices = [11]
        self.entries = [(None, 0, [], slice(0, 6), 6, None, None)]
        self.model, self.data = native.mj_model_data()
        self.target_quat = [1.0, 0.0, 0.0, 0.0]
        self.hand_geometry = {
            "arm": {
                "closing_axis_local": [0.0, 1.0, 0.0],
                "approach_axis_local": [0.0, 0.0, 1.0],
                "max_opening_m": 0.08,
                "housing_closing_span_m": 0.12,
                "housing_perp_span_m": 0.06,
                "housing_back_m": 0.11,
                "fingertip_forward_m": 0.02,
            }
        }
        if fixed_orientation:
            self.actor_control = ArmControlCapabilities(
                commands=["pose"], rotation="fixed", rotation_reference="target"
            )
            self.constraint = "Translation only at the midpoint of the finger pads; preserve initial orientation."
        else:
            self.actor_control = ArmControlCapabilities(
                commands=["pose"], rotation="full", rotation_reference="measured"
            )
            self.constraint = "Full world-frame pose control at the midpoint of the finger pads."
        self.encoded_calls = []

    def read(self, commands):
        meta = {
            "gripper_opening_m": 0.08 * float(commands["arm"]),
            "closing_axis_world": [0.0, 1.0, 0.0],
            "approach_axis_world": [0.0, 0.0, -1.0],
            "joint_limit_margin_rad": 0.65,
        }
        if self.fixed_orientation:
            meta["target_quaternion"] = list(self.target_quat)
        return {
            "arm": ArmState(
                control_pose=Pose(position=(0.2, -0.1, 0.9), quaternion=(1.0, 0.0, 0.0, 0.0)),
                gripper=float(commands["arm"]),
                gripper_command=float(commands["arm"]),
                metadata=meta,
            )
        }

    def encode(self, targets):
        cmd = targets["arm"]
        if self.fixed_orientation and tuple(cmd.pose.quaternion) != tuple(self.target_quat):
            raise RequestRejected("This backend holds orientation fixed; preserve its initial quaternion")
        self.encoded_calls.append(cmd)
        action = [0.0] * self.native.action_spec.dim
        action[0] = 0.1
        action[6] = -1.0 if cmd.gripper >= 0.5 else 1.0
        action[-1] = -1.0
        return action


class _FakeCameraCapture:
    def __init__(self, model, data, cameras, *, depth_enabled: bool, size: int, scene_option=None):
        self.model = model
        self.data = data
        self.cameras = dict(cameras)
        self.depth_enabled = depth_enabled
        self.size = size
        self.scene_option = scene_option
        self.closed = False

    def capture(self, names):
        out = {}
        for name in names:
            rgb = np.full((self.size, self.size, 3), 120, dtype=np.uint8)
            depth = np.full((self.size, self.size), 1.5, dtype=np.float32) if self.depth_enabled else None
            k = np.array([[200.0, 0.0, self.size / 2], [0.0, 200.0, self.size / 2], [0.0, 0.0, 1.0]], dtype=float)
            t = np.eye(4, dtype=float)
            out[name] = CameraFrame(rgb, depth, k, t, {"status": "valid", "source": "mujoco_render_camera"})
        return out

    def close(self) -> None:
        self.closed = True


class NativeRoboCasaAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ws = find_workspace_root()

    def test_registry_resolves_native_robocasa_and_legacy_robouse_robocasa(self) -> None:
        native = resolve_env_spec("robocasa")
        self.assertEqual(native.alias, "robocasa")
        self.assertEqual(native.recipe_name, "robocasa-native")
        self.assertEqual(native.integration, "robocasa")
        self.assertIsNone(native.runtime_profile)
        self.assertEqual(resolve_env_spec("robocasa-native"), native)
        pkgs = native.recipe.settings.get("packages", [])
        self.assertFalse(any("robouse" in str(p).lower() for p in pkgs))
        self.assertEqual([a["name"] for a in native.recipe.settings["assets"]], ["textures", "fixtures", "objects"])

        for retired in ("robouse_robocasa", "robouse-robocasa", "robouse:robocasa"):
            with self.assertRaises(KeyError):
                resolve_env_spec(retired)

    def test_planner_side_import_succeeds_without_scipy_mujoco_or_robouse(self) -> None:
        script = (
            "import sys\n"
            "for blocked in ('scipy', 'robouse', 'mujoco', 'robosuite', 'robocasa'):\n"
            "    sys.modules[blocked] = None\n"
            "import pi_rua.envs.adapters.robocasa as rc\n"
            "import pi_rua.envs.adapters.robocasa.tasks as rc_tasks\n"
            "import pi_rua.envs.adapters.robocasa.deployment as rc_dep\n"
            "import pi_rua.envs.adapters.robocasa.adapter as rc_adapter\n"
            "import pi_rua.envs.adapters.robocasa.server as rc_server\n"
            "spec = rc.get_integration_spec()\n"
            "assert spec.name == 'robocasa'\n"
            "assert spec.deployment_module == 'pi_rua.envs.adapters.robocasa.deployment'\n"
            "assert len(rc_tasks.list_pinned_tasks()) == 24\n"
            "opts = rc_dep.RoboCasaOptions(task_id='robocasa-close-drawer-kitchen2')\n"
            "assert opts.control_mode == 'full_6dof'\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")

    def test_all_24_bundled_episodes_and_tasksets_resolve_cleanly(self) -> None:
        pinned = list_pinned_tasks()
        self.assertEqual(len(pinned), 24)
        self.assertEqual(set(pinned), set(PINNED_TASKS))

        for task_id in pinned:
            ep_meta = load_bundled_ep_meta(task_id)
            lang = str(ep_meta.get("lang", "")).strip()
            self.assertTrue(lang, f"{task_id} missing lang in bundled ep_meta")
            self.assertNotIn("robo observe", lang.lower())
            spec = resolve_task(task_id)
            self.assertTrue(spec.pinned)
            self.assertEqual(spec.task_id, task_id)
            self.assertIsNotNone(spec.ep_meta)
            self.assertEqual(spec.layout_id, ep_meta["layout_id"])
            self.assertEqual(spec.style_id, ep_meta["style_id"])
            self.assertGreater(spec.max_steps, 0)

        # Verify every RoboCasa taskset YAML resolves cleanly (pinned eval tasksets into
        # PINNED_TASKS, unpinned train tasksets via explicit env_name/layout_id/style_id).
        tasksets_dir = self.ws / "configs" / "tasksets" / "robocasa"
        yaml_files = sorted(tasksets_dir.glob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 1)
        atomic_ids: set[str] = set()
        for yfile in yaml_files:
            cfg = read_yaml(yfile)
            units = expand_units(self.ws, cfg, repeats=1)
            for unit in units:
                tid = unit["id"]
                if unit.get("env_name") is not None:
                    spec = resolve_task(
                        tid,
                        env_name=unit.get("env_name"),
                        layout_id=unit.get("layout_id"),
                        style_id=unit.get("style_id"),
                        seed=unit.get("seed"),
                        max_steps=unit.get("max_steps"),
                    )
                    self.assertFalse(spec.pinned)
                    self.assertEqual(spec.env_name, unit["env_name"])
                    self.assertEqual(spec.layout_id, unit["layout_id"])
                    self.assertEqual(spec.style_id, unit["style_id"])
                else:
                    self.assertIn(tid, PINNED_TASKS, f"{yfile.name} references unknown task {tid!r}")
                    spec = resolve_task(tid, max_steps=unit.get("max_steps"))
                self.assertEqual(spec.max_steps, unit["max_steps"])
                if yfile.name == "atomic_24.yaml":
                    atomic_ids.add(tid)
                    self.assertEqual(spec.seed, unit["seed"], f"Seed mismatch for {tid}")
        self.assertEqual(atomic_ids, set(PINNED_TASKS))

        # Verify free-form (env_name, layout_id, style_id, seed) resolution.
        free = resolve_task(env_name="CloseDrawer", layout_id=5, style_id=3, seed=42, max_steps=250)
        self.assertFalse(free.pinned)
        self.assertIsNone(free.ep_meta)
        self.assertEqual(free.env_name, "CloseDrawer")
        self.assertEqual(free.layout_id, 5)
        self.assertEqual(free.style_id, 3)
        self.assertEqual(free.seed, 42)
        self.assertEqual(free.max_steps, 250)

        # Verify resolve_ep_meta_paths resolves relative mjcf_path and fails loudly on missing models.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_xml = root / "objects" / "lightwheel" / "kettle" / "Kettle019" / "model.xml"
            model_xml.parent.mkdir(parents=True)
            model_xml.write_text("<mujoco/>")
            raw_meta = load_bundled_ep_meta("robocasa-turn-on-stove-kitchen7")
            resolved_meta = resolve_ep_meta_paths(raw_meta, assets_root=root)
            self.assertEqual(resolved_meta["object_cfgs"][0]["info"]["mjcf_path"], str(model_xml))
            # Original dict was not mutated.
            self.assertEqual(raw_meta["object_cfgs"][0]["info"]["mjcf_path"], "objects/lightwheel/kettle/Kettle019/model.xml")

            with self.assertRaises(FileNotFoundError):
                resolve_ep_meta_paths(raw_meta, assets_root=root / "missing")

    def test_adapter_full_6dof_and_translation_only_contracts_and_calibration(self) -> None:
        # 1. full_6dof mode
        env_6 = _FakeEnv(lang="Pick the peeler from the counter and place it in the sink.")
        with (
            patch("pi_rua.envs.adapters.robocasa.adapter._create_osc_binding", side_effect=lambda n, fixed_orientation=False: _FakeOSC(n, fixed_orientation=fixed_orientation)),
            patch("pi_rua.envs.adapters.robocasa.adapter._create_camera_capture", side_effect=_FakeCameraCapture),
        ):
            adapter_6 = RoboCasaAdapter(
                env_6,
                episode_id="ep_6dof",
                metadata={"benchmark": "robocasa", "task_id": "robocasa-pick-place-counter-to-sink-kitchen2"},
                max_steps=10,
                control_mode="full_6dof",
                settle_steps=3,
            )

        # Post-reset settle ran 3 zero-delta open-gripper arm-only steps without advancing episode steps.
        self.assertEqual(len(env_6.step_actions), 3)
        self.assertEqual(adapter_6.steps, 0)
        for act in env_6.step_actions:
            self.assertEqual(act[:6], [0.0] * 6)
            self.assertEqual(act[6], -1.0)
            self.assertEqual(act[-1], -1.0)

        instr, _ = adapter_6.episode_identity()
        self.assertEqual(instr, "Pick the peeler from the counter and place it in the sink.")

        arm = adapter_6.description.arms[0]
        self.assertEqual(arm.name, "arm")
        self.assertEqual(arm.control_frame, "panda_fingerpad_midpoint")
        self.assertEqual(arm.control.rotation, "full")
        self.assertEqual(arm.control.rotation_reference, "measured")

        cam_roles = {c.name: c.role for c in adapter_6.description.cameras}
        self.assertEqual(
            cam_roles,
            {
                "robot0_agentview_left": "scene",
                "robot0_agentview_right": "scene",
                "robot0_eye_in_hand": "wrist",
            },
        )
        self.assertTrue(all(c.has_calibration and not c.has_depth for c in adapter_6.description.cameras))

        meta = adapter_6.description.metadata
        self.assertTrue(meta["yaw_enabled"])
        self.assertEqual(meta["control_mode"], "full_6dof")
        self.assertEqual(meta["observation_source"], "native_robocasa_env")
        self.assertTrue(meta["camera_calibration_enabled"])
        self.assertTrue(meta["camera_intrinsics_enabled"])
        self.assertTrue(meta["camera_extrinsics_enabled"])
        self.assertIn("control_constraints", meta)
        self.assertIn("hand_geometry", meta)
        self.assertEqual(adapter_6.camera.scene_option.geomgroup, [0, 1, 1, 0, 0, 0])

        # Capture includes full K and T when calibration+extrinsics enabled.
        obs_full = adapter_6.capture()
        for cname in CAMERAS:
            self.assertIsNotNone(obs_full.cameras[cname].intrinsic_K)
            self.assertIsNotNone(obs_full.cameras[cname].T_world_from_optical)

        # Full 6-DoF rotation step succeeds.
        cmd_rot = PoseCommand(
            arms={"arm": ArmCommand(pose=Pose(position=(0.25, -0.1, 0.9), quaternion=(0.7071, 0.0, 0.0, 0.7071)), gripper=0.0)},
            solver="native",
        )
        receipt = adapter_6.step_pose(cmd_rot)
        self.assertTrue(receipt.accepted)
        self.assertEqual(adapter_6.steps, 1)
        adapter_6.close()
        self.assertTrue(env_6.closed)
        self.assertTrue(adapter_6.camera.closed)

        # 2. translation_only mode + calibration stripping + depth rejection
        env_4 = _FakeEnv(lang="Close the right drawer.")
        with (
            patch("pi_rua.envs.adapters.robocasa.adapter._create_osc_binding", side_effect=lambda n, fixed_orientation=False: _FakeOSC(n, fixed_orientation=fixed_orientation)),
            patch("pi_rua.envs.adapters.robocasa.adapter._create_camera_capture", side_effect=_FakeCameraCapture),
        ):
            with self.assertRaises(ValueError):
                RoboCasaAdapter(env_4, episode_id="bad_depth_cal", depth_enabled=True, calibration_enabled=False)
            with self.assertRaises(ValueError):
                RoboCasaAdapter(env_4, episode_id="bad_depth_ext", depth_enabled=True, extrinsics_enabled=False)

            adapter_4 = RoboCasaAdapter(
                env_4,
                episode_id="ep_trans",
                control_mode="translation_only",
                calibration_enabled=True,
                extrinsics_enabled=False,
            )
            adapter_nocal = RoboCasaAdapter(
                env_4,
                episode_id="ep_nocal",
                control_mode="translation_only",
                calibration_enabled=False,
            )

        self.assertEqual(adapter_4.description.arms[0].control.rotation, "fixed")
        self.assertEqual(adapter_4.description.arms[0].control.rotation_reference, "target")
        self.assertFalse(adapter_4.description.metadata["yaw_enabled"])
        self.assertEqual(adapter_4.description.metadata["control_mode"], "translation_only")
        self.assertTrue(adapter_4.description.metadata["camera_intrinsics_enabled"])
        self.assertFalse(adapter_4.description.metadata["camera_extrinsics_enabled"])
        self.assertFalse(adapter_4.description.metadata["camera_calibration_enabled"])
        self.assertTrue(all(not c.has_calibration for c in adapter_4.description.cameras))

        # Extrinsics disabled -> K kept, T stripped.
        obs_ext = adapter_4.capture()
        for cname in CAMERAS:
            self.assertIsNotNone(obs_ext.cameras[cname].intrinsic_K)
            self.assertIsNone(obs_ext.cameras[cname].T_world_from_optical)
            self.assertEqual(obs_ext.cameras[cname].calibration["status"], "intrinsics_only")

        # Calibration disabled -> both K and T stripped.
        obs_nocal = adapter_nocal.capture()
        for cname in CAMERAS:
            self.assertIsNone(obs_nocal.cameras[cname].intrinsic_K)
            self.assertIsNone(obs_nocal.cameras[cname].T_world_from_optical)
            self.assertEqual(obs_nocal.cameras[cname].calibration["status"], "unavailable")

        # Rotation command rejected in translation_only mode; preserved target orientation accepted.
        with self.assertRaises(RequestRejected):
            adapter_4.step_pose(cmd_rot)
        cmd_trans = PoseCommand(
            arms={"arm": ArmCommand(pose=Pose(position=(0.25, -0.1, 0.9), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)},
            solver="native",
        )
        self.assertTrue(adapter_4.step_pose(cmd_trans).accepted)

    def test_finish_settle_loop_detects_delayed_success(self) -> None:
        # Succeeds after 1 agent step + 4 settle hold steps = 5 total env steps.
        env = _FakeEnv(lang="Turn off the sink faucet.", succeed_on_step=5)
        with (
            patch("pi_rua.envs.adapters.robocasa.adapter._create_osc_binding", side_effect=lambda n, fixed_orientation=False: _FakeOSC(n, fixed_orientation=fixed_orientation)),
            patch("pi_rua.envs.adapters.robocasa.adapter._create_camera_capture", side_effect=_FakeCameraCapture),
        ):
            adapter = RoboCasaAdapter(
                env,
                episode_id="ep_delayed",
                metadata={"benchmark": "robocasa", "task_id": "robocasa-turn-off-faucet-kitchen2"},
                max_steps=50,
                settle_steps=0,
                finish_settle_steps=10,
            )

        cmd = PoseCommand(
            arms={"arm": ArmCommand(pose=Pose(position=(0.2, -0.1, 0.9), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=0.0)},
            solver="native",
        )
        adapter.step_pose(cmd)
        self.assertFalse(adapter.success)
        self.assertEqual(adapter.steps, 1)

        outcome = adapter.finish("agent_done", status="success")
        self.assertTrue(outcome["task_success"])
        self.assertEqual(outcome["native_steps"], 1)
        self.assertEqual(outcome["finish_settle_steps"], 4)
        self.assertEqual(len(env.step_actions), 5)
        # Hold steps preserve last gripper action (+1.0 from closing) and arm-only lock (-1.0).
        for hold_act in env.step_actions[1:]:
            self.assertEqual(hold_act[:6], [0.0] * 6)
            self.assertEqual(hold_act[6], 1.0)
            self.assertEqual(hold_act[-1], -1.0)
        # Second finish() call is idempotent and does not step physics again.
        outcome2 = adapter.finish("agent_done", status="success")
        self.assertEqual(outcome2, outcome)
        self.assertEqual(len(env.step_actions), 5)

    def test_deployment_unit_cli_args_plan_verify_assets_and_benchmark_yaml(self) -> None:
        # 1. unit_cli_args & env_vars & doctor_task
        cli = rc_dep.unit_cli_args(
            {
                "env_name": "CloseDrawer",
                "layout_id": 2,
                "style_id": 2,
                "control_mode": "translation_only",
                "max_steps": 400,
                "settle_steps": 30,
            }
        )
        self.assertEqual(
            cli,
            [
                "--env-name", "CloseDrawer",
                "--layout-id", "2",
                "--style-id", "2",
                "--control-mode", "translation_only",
                "--max-steps", "400",
                "--settle-steps", "30",
            ],
        )
        ev = rc_dep.env_vars()
        self.assertEqual(ev["PYTHONHASHSEED"], "0")
        self.assertEqual(ev["MUJOCO_GL"], "egl")
        self.assertEqual(rc_dep.doctor_task(), {"task": "robocasa-close-drawer-kitchen2"})

        # 2. plan() produces single-process server command with NO --worker-python and PYTHONHASHSEED=0
        spec = resolve_env_spec("robocasa")
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            rt = Runtime(spec.recipe.name, sys.executable, spec.recipe.digest, "base-venv", t, {}, {"MUJOCO_GL": "egl"})
            lp = rc_dep.plan(
                SimpleNamespace(
                    task="robocasa-turn-on-stove-kitchen7",
                    env_name=None,
                    layout_id=None,
                    style_id=None,
                    seed=1,
                    control_mode="translation_only",
                    max_steps=500,
                    settle_steps=60,
                    finish_settle_steps=10,
                    cameras=None,
                    depth=False,
                    camera_calibration=True,
                    camera_extrinsics=False,
                    host="127.0.0.1",
                    port=18782,
                    _harness_bundle_dict={"resolved": {"sensors": {"image_size": 320, "strict_image_size_check": True}}},
                ),
                rt,
                t / "out",
                "run_rc_native_1",
            )
            cmd = list(lp.command)
            self.assertIn("pi_rua.envs.adapters.robocasa.server", cmd)
            self.assertNotIn("--worker-python", cmd)
            self.assertEqual(cmd[cmd.index("--control-mode") + 1], "translation_only")
            self.assertEqual(cmd[cmd.index("--image-size") + 1], "320")
            self.assertIn("--no-camera-extrinsics", cmd)
            self.assertIn("--strict-image-size-check", cmd)
            self.assertEqual(lp.environment["PYTHONHASHSEED"], "0")
            self.assertEqual(lp.expected["integration"], "robocasa")
            self.assertEqual(lp.expected["metadata.control_mode"], "translation_only")

        # 3. verify_assets() checks 3-pack assets (textures/wood, fixtures/stoves, objects/lightwheel) + SHA256
        assets = spec.recipe.settings["assets"]
        with tempfile.TemporaryDirectory() as tmp:
            rroot = Path(tmp) / "rc_native_rt"
            rt = Runtime(spec.recipe.name, sys.executable, spec.recipe.digest, "base-venv", rroot, {})

            with self.assertRaises(FileNotFoundError):
                rc_dep.verify_assets(rt)

            casa_assets = rroot / "robocasa" / "robocasa" / "models" / "assets"
            (casa_assets / "fixtures" / "fixture_registry").mkdir(parents=True)
            for asset in assets:
                marker = rroot / "steps" / f"asset-{asset['name']}.json"
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text('{"result": null}')
            with self.assertRaises(FileNotFoundError):
                rc_dep.verify_assets(rt)

            for sub in ("textures/wood/a.png", "fixtures/stoves/s.xml", "objects/lightwheel/apple.xml"):
                p = casa_assets / sub
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("ok")
            res = rc_dep.verify_assets(rt)
            self.assertEqual(len(res["checks"]), 3)
            self.assertTrue(all(c["extracted_ok"] for c in res["checks"]))

            # Missing step marker fails loudly.
            (rroot / "steps" / "asset-fixtures.json").unlink()
            with self.assertRaises(FileNotFoundError):
                rc_dep.verify_assets(rt)
            (rroot / "steps" / "asset-fixtures.json").write_text('{"result": null}')

            # Tampered download archive fails with SHA256 mismatch.
            dl = rroot / "downloads" / f"{assets[0]['sha256']}.zip"
            dl.parent.mkdir(parents=True, exist_ok=True)
            dl.write_bytes(b"corrupt")
            with self.assertRaises(ValueError) as ctx:
                rc_dep.verify_assets(rt)
            self.assertIn("SHA256 mismatch", str(ctx.exception))

        # 4. configs/benchmarks/robocasa.yaml resolves to native robocasa with EpisodeRunSpec
        bench = read_yaml(self.ws / "configs" / "benchmarks" / "robocasa.yaml")
        self.assertEqual(bench["integration"], "robocasa")
        self.assertEqual(bench["env_ref"], "robocasa")
        self.assertNotIn("runtime_profile", bench)
        self.assertEqual(bench["native_env"]["PYTHONHASHSEED"], "0")

        proto_v2 = read_yaml(self.ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml")
        model_cfg = {
            "model": "test-model",
            "provider_profile": "passthrough.responses",
            "provider_url": "http://127.0.0.1:1/v1",
        }
        units = expand_units(self.ws, read_yaml(self.ws / "configs" / "tasksets" / "robocasa" / "smoke_2.yaml"), repeats=1)
        rh = resolve_experiment_harness(benchmark_cfg=bench, protocol_cfg=proto_v2, model_cfg=model_cfg)
        self.assertEqual(rh.sensors.cameras, CAMERAS)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cdir = t / "envs"
            r_casa = runtime_root(SimpleNamespace(cache_dir=cdir), spec.recipe)
            casa_py = t / "casa_py"
            casa_py.symlink_to(sys.executable)
            publish_runtime(
                Runtime(
                    spec.recipe.name,
                    str(casa_py),
                    spec.recipe.digest,
                    "base-venv",
                    r_casa,
                    {"base_venv_only": True},
                    rc_dep.env_vars(),
                ),
                {"ok": True},
            )
            res_env = resolve_benchmark_env(self.ws, {"planner_python": sys.executable, "cache_dir": str(cdir)}, bench, offline=False)
            self.assertEqual(res_env["native_python"], str(casa_py))
            self.assertNotIn("worker_python", res_env)

            _, bundle_p = freeze_experiment_harness(rh, workspace_root=self.ws, run_dir=t / "run")
            cmd = build_episode_command(
                root=self.ws,
                runtime_cfg={"planner_python": sys.executable, "cache_dir": str(cdir)},
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=model_cfg,
                unit=units[0],
                gpu=0,
                port=19621,
                output_runs_dir=t / "runs",
                harness_bundle_path=bundle_p,
            )
            spec_file = Path(cmd[cmd.index("--episode-spec") + 1])
            ep_spec = EpisodeRunSpec.model_validate_json(spec_file.read_text(encoding="utf-8"))
            parsed = resolve_episode_spec(ep_spec)
            self.assertEqual(parsed.integration, "robocasa")
            self.assertIsNone(parsed.runtime_profile)
            self.assertIsNone(parsed.worker_python)
            self.assertEqual(parsed.task, "robocasa-close-drawer-kitchen2")
            self.assertEqual(parsed.control_mode, "full_6dof")
            self.assertEqual(parsed.max_steps, 400)

        # L1: configs/benchmarks/robocasa.yaml must not hardcode extra_cli_args.control-mode
        self.assertNotIn("control-mode", bench.get("extra_cli_args") or {})

    def test_verify_assets_external_runtime_python_fallback(self) -> None:
        """Regression for H3: external --runtime-python probes robocasa.models.assets_root when unmanaged."""
        from unittest.mock import patch

        spec = resolve_env_spec("robocasa")
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            unmanaged_root = t / "unmanaged_cache_root"
            ext_assets = t / "ext_venv" / "robocasa" / "models" / "assets"
            for sub in ("textures/wood/a.png", "fixtures/stoves/s.xml", "objects/lightwheel/o.xml"):
                p = ext_assets / sub
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("ok", encoding="utf-8")

            rt = Runtime(spec.recipe.name, sys.executable, spec.recipe.digest, "external", unmanaged_root, {})
            with patch(
                "pi_rua.envs.adapters.robocasa.deployment.query_python",
                return_value={"assets_root": str(ext_assets)},
            ):
                res = rc_dep.verify_assets(rt)
                self.assertEqual(res["external_assets_root"], str(ext_assets.resolve()))
                self.assertEqual(len(res["checks"]), 3)
                self.assertTrue(all(c["extracted_ok"] for c in res["checks"]))

            # External --runtime-python marked via external_data() succeeds even if managed steps/ exists in runtime.root
            self.assertEqual(rc_dep.external_data(None), {"external_runtime": True})
            (unmanaged_root / "steps").mkdir(parents=True, exist_ok=True)
            rt_ext = Runtime(
                spec.recipe.name,
                sys.executable,
                spec.recipe.digest,
                "external",
                unmanaged_root,
                rc_dep.external_data(None),
            )
            with patch(
                "pi_rua.envs.adapters.robocasa.deployment.query_python",
                return_value={"assets_root": str(ext_assets)},
            ):
                res_ext = rc_dep.verify_assets(rt_ext)
                self.assertEqual(res_ext["external_assets_root"], str(ext_assets.resolve()))

            # External probe failure raises an external-runtime error (not misleading managed casa_root error)
            with (
                patch(
                    "pi_rua.envs.adapters.robocasa.deployment.query_python",
                    side_effect=RuntimeError("No module named robocasa"),
                ),
                self.assertRaises(FileNotFoundError) as err_ctx,
            ):
                rc_dep.verify_assets(rt_ext)
            self.assertIn("failed asset verification", str(err_ctx.exception))
            self.assertIn("No module named robocasa", str(err_ctx.exception))

            # Missing one extracted directory in external assets_root still fails loudly.
            (ext_assets / "objects" / "lightwheel" / "o.xml").unlink()
            with (
                patch(
                    "pi_rua.envs.adapters.robocasa.deployment.query_python",
                    return_value={"assets_root": str(ext_assets)},
                ),
                self.assertRaises(FileNotFoundError),
            ):
                rc_dep.verify_assets(rt_ext)


if __name__ == "__main__":
    unittest.main()
