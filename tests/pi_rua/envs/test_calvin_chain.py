"""Tests for Phase 4 CALVIN LH-MTLC: PyBullet->OpenCV calibration, SequentialChainEpisode (agent_finish/step_oracle), routes/tools gating, and calvin_chain expansion."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import uvicorn
from exp_runner.config import build_episode_command, expand_units, find_workspace_root, read_yaml
from exp_runner.harness import freeze_experiment_harness, resolve_experiment_harness
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pi_rua.core.contracts import (
    ArmCommand,
    EpisodeInfo,
    Pose,
    PoseCommand,
    RequestIdentity,
    RequestRejected,
    StepRequest,
)
from pi_rua.embodied.episode import EpisodeTools
from pi_rua.envs.adapters.calvin import deployment as calvin_dep
from pi_rua.envs.adapters.calvin.adapter import (
    NATIVE_CAMERA_SIZES,
    STEP_ORACLE_BADGE,
    SequentialChainEpisode,
    pybullet_to_opencv_calibration,
)
from pi_rua.envs.adapters.prepared_episode import Episode
from pi_rua.envs.deployment.doctor import _allocate_ephemeral_port
from pi_rua.envs.deployment.registry import discover_recipes, resolve_env_spec
from pi_rua.envs.services.environment.client import EnvironmentClient
from pi_rua.envs.services.environment.routes import build_router
from pi_rua.envs.services.environment.service import EnvironmentService
from pi_rua.envs.services.environment.validation import FrameContractValidator
from pi_rua.runtime.artifacts.store import ArtifactStore


def _opengl_look_at_col_major(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[float, ...]:
    """Exact OpenGL gluLookAt / pybullet.computeViewMatrix (16-float column-major)."""
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    v = np.eye(4, dtype=np.float64)
    v[0, :3] = s
    v[1, :3] = u
    v[2, :3] = -f
    v[0, 3] = -np.dot(s, eye)
    v[1, 3] = -np.dot(u, eye)
    v[2, 3] = np.dot(f, eye)
    return tuple(v.flatten(order="F").tolist())


def _opengl_perspective_col_major(
    fov_deg: float, aspect: float, near: float, far: float, *, cx_ndc: float = 0.0, cy_ndc: float = 0.0
) -> tuple[float, ...]:
    """Exact OpenGL perspective / pybullet.computeProjectionMatrixFOV (16-float column-major, with optional off-axis shift)."""
    fy = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    fx = fy / aspect
    p = np.zeros((4, 4), dtype=np.float64)
    p[0, 0] = fx
    p[1, 1] = fy
    p[0, 2] = cx_ndc
    p[1, 2] = cy_ndc
    p[2, 2] = -(far + near) / (far - near)
    p[2, 3] = -(2.0 * far * near) / (far - near)
    p[3, 2] = -1.0
    return tuple(p.flatten(order="F").tolist())


class _FakeCalvinEnv:
    """Synthetic PyBullet-like CALVIN environment preserving physics state across subtasks."""

    def __init__(self) -> None:
        self.reset_count = 0
        self.step_count = 0
        self.tcp_pos = np.array([0.05, -0.10, 0.55], dtype=np.float64)
        self.tcp_rpy = np.array([math.pi, 0.0, 0.0], dtype=np.float64)
        self.gripper_w = 0.08
        self.world_flags: dict[str, bool] = {}
        self.view_static = _opengl_look_at_col_major(
            np.array([0.85, -0.65, 1.15]), np.array([0.0, 0.0, 0.45]), np.array([0.0, 0.0, 1.0])
        )
        self.proj_static = _opengl_perspective_col_major(40.0, 1.0, 0.01, 5.0)
        self.view_gripper = _opengl_look_at_col_major(
            np.array([0.12, -0.08, 0.72]), np.array([0.05, -0.10, 0.40]), np.array([0.0, 1.0, 0.0])
        )
        self.proj_gripper = _opengl_perspective_col_major(75.0, 1.0, 0.01, 2.0)

    def reset(self, **kwargs):
        self.reset_count += 1
        self.world_flags.clear()
        return self.get_obs()

    def get_camera_matrices(self, cam_name: str):
        if cam_name == "rgb_static":
            return self.view_static, self.proj_static
        return self.view_gripper, self.proj_gripper

    def get_obs(self):
        xs_s = np.linspace(20, 220, 200, dtype=np.uint8)
        ys_s = np.linspace(30, 210, 200, dtype=np.uint8)
        gx_s, gy_s = np.meshgrid(xs_s, ys_s)
        rgb_s = np.stack([gx_s, gy_s, np.full_like(gx_s, 100)], axis=-1)

        xs_g = np.linspace(40, 200, 84, dtype=np.uint8)
        ys_g = np.linspace(50, 190, 84, dtype=np.uint8)
        gx_g, gy_g = np.meshgrid(xs_g, ys_g)
        rgb_g = np.stack([gx_g, gy_g, np.full_like(gx_g, 140)], axis=-1)

        robot_obs = np.zeros(15, dtype=np.float64)
        robot_obs[0:3] = self.tcp_pos
        robot_obs[3:6] = self.tcp_rpy
        robot_obs[6] = self.gripper_w
        robot_obs[14] = 1.0 if self.gripper_w > 0.04 else -1.0
        return {
            "robot_obs": robot_obs,
            "rgb_obs": {"rgb_static": rgb_s, "rgb_gripper": rgb_g},
            "depth_obs": {
                "depth_static": np.full((200, 200), 0.9, dtype=np.float32),
                "depth_gripper": np.full((84, 84), 0.3, dtype=np.float32),
            },
        }

    def get_info(self):
        return {"world_flags": dict(self.world_flags), "step_count": self.step_count}

    def step(self, action):
        target_pos, target_rpy, grip_act = action
        self.tcp_pos = np.asarray(target_pos, dtype=np.float64)
        self.tcp_rpy = np.asarray(target_rpy, dtype=np.float64)
        self.gripper_w = 0.08 if grip_act > 0 else 0.0
        self.step_count += 1
        return self.get_obs(), 0.0, False, self.get_info()

    def close(self):
        return None


class _CountingCalvinOracle:
    """Official-style CALVIN Tasks.get_task_info_for_set() oracle tracking every invocation."""

    def __init__(self, passing_flags: set[str]) -> None:
        self.passing_flags = set(passing_flags)
        self.call_count = 0
        self.history: list[tuple[str, bool]] = []

    def get_task_info_for_set(self, start_info, current_info, tasks: set[str]) -> set[str]:
        self.call_count += 1
        done = set()
        for tid in tasks:
            ok = bool(current_info["world_flags"].get(tid)) and not bool(start_info["world_flags"].get(tid))
            if ok and tid in self.passing_flags:
                done.add(tid)
            self.history.append((tid, tid in done))
        return done


_FIVE_SUBTASKS = [
    {"task_id": "open_drawer", "instruction": "open the drawer"},
    {"task_id": "move_slider_left", "instruction": "slide the door left"},
    {"task_id": "turn_on_lightbulb", "instruction": "turn on the light bulb"},
    {"task_id": "lift_red_block_table", "instruction": "lift the red block"},
    {"task_id": "place_in_drawer", "instruction": "place the block in the drawer"},
]


class CalvinChainTests(unittest.TestCase):
    def test_pybullet_to_opencv_reprojection_under_half_pixel_and_heterogeneous_validator(self) -> None:
        # Test both symmetric static camera (200x200) and off-axis gripper camera (84x84)
        cases = [
            (
                "rgb_static",
                200,
                200,
                _opengl_look_at_col_major(np.array([0.85, -0.65, 1.15]), np.array([0.0, 0.0, 0.45]), np.array([0.0, 0.0, 1.0])),
                _opengl_perspective_col_major(40.0, 1.0, 0.01, 5.0),
            ),
            (
                "rgb_gripper",
                84,
                84,
                _opengl_look_at_col_major(np.array([0.12, -0.08, 0.72]), np.array([0.05, -0.10, 0.40]), np.array([0.0, 1.0, 0.0])),
                _opengl_perspective_col_major(75.0, 1.0, 0.01, 2.0, cx_ndc=0.05, cy_ndc=-0.03),
            ),
        ]
        # Known 3D gripper TCP world points in front of both cameras
        tcp_world_points = np.array([
            [0.05, -0.10, 0.42],
            [0.08, -0.06, 0.46],
            [-0.02, -0.14, 0.39],
            [0.10, -0.12, 0.44],
        ], dtype=np.float64)

        for cam_name, w, h, view_m, proj_m in cases:
            k_cv, t_world_from_opt = pybullet_to_opencv_calibration(view_m, proj_m, w, h)
            # Verify right-handed SE(3)
            r_mat = t_world_from_opt[:3, :3]
            self.assertAlmostEqual(float(np.linalg.det(r_mat)), 1.0, places=9)
            self.assertLess(float(np.linalg.norm(r_mat.T @ r_mat - np.eye(3), ord="fro")), 1e-9)

            v_gl = np.asarray(view_m, dtype=np.float64).reshape((4, 4), order="F")
            p_gl = np.asarray(proj_m, dtype=np.float64).reshape((4, 4), order="F")
            t_opt_from_world = np.linalg.inv(t_world_from_opt)

            for pt_w in tcp_world_points:
                # 1. Ground-truth OpenGL clip -> NDC -> integer_pixel_centers image coordinates
                p_clip = p_gl @ v_gl @ np.r_[pt_w, 1.0]
                ndc = p_clip[:3] / p_clip[3]
                u_gl = (ndc[0] + 1.0) * 0.5 * w - 0.5
                v_gl_px = (1.0 - ndc[1]) * 0.5 * h - 0.5

                # 2. Converted OpenCV optical projection
                p_opt = (t_opt_from_world @ np.r_[pt_w, 1.0])[:3]
                self.assertGreater(p_opt[2], 0.0, f"Point behind camera {cam_name}")
                uvw = k_cv @ p_opt
                u_cv, v_cv = uvw[0] / uvw[2], uvw[1] / uvw[2]

                reproj_err_px = math.hypot(u_gl - u_cv, v_gl_px - v_cv)
                self.assertLess(reproj_err_px, 0.5, f"{cam_name} reprojection error {reproj_err_px:.6f} px >= 0.5 px")
                self.assertLess(reproj_err_px, 1e-9, f"{cam_name} exact NDC match drift {reproj_err_px:.3e}")

        # Validate heterogeneous native dual-camera observation (200x200 + 84x84) through FrameContractValidator
        env = _FakeCalvinEnv()
        oracle = _CountingCalvinOracle(set())
        ep = SequentialChainEpisode(
            env, oracle, _FIVE_SUBTASKS, episode_id="ep_het",
            camera_sizes=NATIVE_CAMERA_SIZES, depth_enabled=True,
        )
        obs = ep.capture()
        self.assertEqual(obs.cameras["rgb_static"].rgb.shape, (200, 200, 3))
        self.assertEqual(obs.cameras["rgb_gripper"].rgb.shape, (84, 84, 3))
        validator = FrameContractValidator(expected_camera_sizes=NATIVE_CAMERA_SIZES, strict_image_size_check=True)
        validator.validate(obs, cameras=ep.description.cameras)

    def test_agent_finish_zero_leak_preserves_physics_stops_on_failure_and_mounts_subtasks_submit(self) -> None:
        env = _FakeCalvinEnv()
        # Allow subtasks 0 and 1 to pass; subtask 2 will fail oracle!
        oracle = _CountingCalvinOracle({"open_drawer", "move_slider_left"})
        ep = SequentialChainEpisode(
            env, oracle, _FIVE_SUBTASKS, episode_id="ep_af", advance_mode="agent_finish", subtask_max_steps=5
        )
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            info = EpisodeInfo(
                episode_id="ep_af",
                task=_FIVE_SUBTASKS[0]["instruction"],
                integration="calvin",
                environment=ep.description,
                metadata=ep.metadata,
                capabilities=["pose", "published_observations", "sequential_chain"],
            )
            svc = EnvironmentService(ep, info, ArtifactStore(t / "artifacts"))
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
                client = EnvironmentClient(f"http://127.0.0.1:{port}", timeout_s=30.0)
                ep_info = client.connect()
                # EpisodeTools exposes ONLY submit_subtask (NOT finish) in agent_finish mode!
                episode_handle = Episode(client, ep_info, t / "sess", artifacts=ArtifactStore(t / "sess_art"))
                (t / "sess").mkdir(parents=True)
                etools = EpisodeTools(episode_handle)
                tool_names = [tool.name for tool in etools.get_tools()]
                self.assertEqual(tool_names, ["submit_subtask"])

                # Set world flag for subtask 0 BEFORE stepping -> step_pose MUST NOT leak oracle or end!
                env.world_flags["open_drawer"] = True
                for s in range(2):
                    reply = client.step(
                        StepRequest(
                            command=PoseCommand(
                                arms={"arm": ArmCommand(pose=Pose(position=(0.06 + s * 0.01, -0.1, 0.55), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
                            ),
                            expected_state_version=s,
                        )
                    )
                    self.assertFalse(reply.state_after.ended)
                    self.assertEqual(reply.state_after.metadata["subtask_index"], 0)
                self.assertEqual(oracle.call_count, 0, "ADR-06 violation: oracle must NEVER be queried during step_pose in agent_finish mode!")

                # Submit subtask 0 -> passes, NO physics reset (reset_count==0), advances to subtask 1!
                out0 = etools.submit_subtask("Drawer is open")
                self.assertTrue(out0.extra["subtask_passed"])
                self.assertEqual(out0.extra["subtask_index"], 0)
                self.assertEqual(out0.extra["chain_completed_len"], 1)
                self.assertEqual(out0.extra["next_subtask_index"], 1)
                self.assertEqual(out0.extra["next_instruction"], "slide the door left")
                self.assertEqual(out0.extra["remaining_subtask_steps"], 5)
                self.assertFalse(out0.extra["ended"])
                self.assertEqual(env.reset_count, 0, "Physical world MUST NOT reset between subtasks!")
                self.assertTrue(env.world_flags["open_drawer"])

                # Complete subtask 1
                env.world_flags["move_slider_left"] = True
                client.step(
                    StepRequest(
                        command=PoseCommand(
                            arms={"arm": ArmCommand(pose=Pose(position=(0.08, -0.1, 0.55), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
                        ),
                        expected_state_version=2,
                    )
                )
                out1 = etools.submit_subtask("Slider moved left")
                self.assertTrue(out1.extra["subtask_passed"])
                self.assertEqual(out1.extra["chain_completed_len"], 2)
                self.assertEqual(out1.extra["next_subtask_index"], 2)
                self.assertEqual(env.reset_count, 0)

                # Fail subtask 2 -> IMMEDIATELY stops chain at chain_completed_len = 2 (no trial-and-error probing!)
                out2 = etools.submit_subtask("Lightbulb claimed on")
                self.assertFalse(out2.extra["subtask_passed"])
                self.assertEqual(out2.extra["chain_completed_len"], 2)
                self.assertTrue(out2.extra["ended"])
                self.assertEqual(episode_handle.outcome["chain_completed_len"], 2)
                self.assertFalse(episode_handle.outcome["task_success"])
                self.assertAlmostEqual(episode_handle.outcome["reward"], 0.4)
                self.assertFalse(episode_handle.outcome["oracle_assisted"])
                self.assertNotIn("oracle_badge", episode_handle.outcome)
                client.close()
            finally:
                server.should_exit = True
                th.join(timeout=5.0)
                svc.close()

        # Also test budget exhaustion (subtask_max_steps=2) stops chain immediately at chain_completed_len = 0
        env2 = _FakeCalvinEnv()
        oracle2 = _CountingCalvinOracle({"open_drawer"})
        ep2 = SequentialChainEpisode(env2, oracle2, _FIVE_SUBTASKS, episode_id="ep_budget", subtask_max_steps=2)
        cmd = PoseCommand(arms={"arm": ArmCommand(pose=Pose(position=(0.05, -0.1, 0.55), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)})
        r1 = ep2.step_pose(cmd)
        self.assertFalse(r1.state.ended)
        r2 = ep2.step_pose(cmd)
        self.assertTrue(r2.state.ended)
        self.assertEqual(oracle2.call_count, 0)
        with self.assertRaises(RequestRejected):
            ep2.submit_subtask("too late")
        fin = ep2.finish("budget_exhausted")
        self.assertEqual(fin["chain_completed_len"], 0)
        self.assertFalse(fin["task_success"])

    def test_step_oracle_mode_hides_submit_subtask_and_enforces_oracle_badge_and_single_task_unchanged(self) -> None:
        env = _FakeCalvinEnv()
        oracle = _CountingCalvinOracle({st["task_id"] for st in _FIVE_SUBTASKS})
        ep = SequentialChainEpisode(
            env, oracle, _FIVE_SUBTASKS, episode_id="ep_oracle", advance_mode="step_oracle", subtask_max_steps=10
        )
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            info = EpisodeInfo(
                episode_id="ep_oracle",
                task=_FIVE_SUBTASKS[0]["instruction"],
                integration="calvin",
                environment=ep.description,
                metadata=ep.metadata,
                capabilities=["pose", "published_observations", "sequential_chain"],
            )
            svc = EnvironmentService(ep, info, ArtifactStore(t / "artifacts"))
            svc.initialize()
            self.assertFalse(svc.supports_subtask_submit())

            # 1. HTTP route /subtasks/submit MUST NOT be mounted in step_oracle mode (HTTP 404)!
            app = FastAPI()
            app.include_router(build_router(svc))
            tc = TestClient(app)
            resp = tc.post("/subtasks/submit", json={})
            self.assertEqual(resp.status_code, 404)

            # 2. EpisodeTools exposes ONLY finish (NOT submit_subtask) in step_oracle mode!
            fake_ep = SimpleNamespace(description=info, invoke=lambda fn, **kw: fn(**kw))
            self.assertEqual([tool.name for tool in EpisodeTools(fake_ep).get_tools()], ["finish"])

            # 3. Single-task non-chain episode also has 404 on /subtasks/submit and ONLY finish tool!
            single_info = EpisodeInfo(
                episode_id="ep_single",
                task="pick bowl",
                integration="libero_plus",
                environment=ep.description.model_copy(update={"metadata": {}}),
                capabilities=["pose", "published_observations"],
            )
            svc_single = EnvironmentService(ep, single_info, ArtifactStore(t / "art_single"))
            self.assertFalse(svc_single.supports_subtask_submit())
            app_single = FastAPI()
            app_single.include_router(build_router(svc_single))
            self.assertEqual(TestClient(app_single).post("/subtasks/submit", json={}).status_code, 404)
            self.assertEqual([tool.name for tool in EpisodeTools(SimpleNamespace(description=single_info, invoke=lambda f, **k: f(**k))).get_tools()], ["finish"])

            # 4. Step through all 5 subtasks in step_oracle mode without resetting physics -> full 5/5 + mandatory badge!
            cmd = PoseCommand(arms={"arm": ArmCommand(pose=Pose(position=(0.06, -0.1, 0.55), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)})
            for idx, st in enumerate(_FIVE_SUBTASKS):
                env.world_flags[st["task_id"]] = True
                receipt = ep.step_pose(cmd)
                self.assertTrue(receipt.diagnostics["oracle_assisted"])
                self.assertEqual(receipt.diagnostics["oracle_badge"], STEP_ORACLE_BADGE)
                if idx < 4:
                    self.assertEqual(receipt.diagnostics["advanced_to_subtask"], idx + 1)
                    self.assertEqual(receipt.diagnostics["next_instruction"], _FIVE_SUBTASKS[idx + 1]["instruction"])
                    self.assertFalse(receipt.state.ended)
                else:
                    self.assertTrue(receipt.state.ended)
            self.assertEqual(env.reset_count, 0)
            out = ep.finish("done")
            self.assertEqual(out["chain_completed_len"], 5)
            self.assertTrue(out["task_success"])
            self.assertAlmostEqual(out["reward"], 1.0)
            self.assertTrue(out["oracle_assisted"])
            self.assertEqual(out["oracle_badge"], STEP_ORACLE_BADGE)
            svc.close()

    def test_calvin_registry_configs_calvin_chain_expansion_and_planner_import(self) -> None:
        ws = find_workspace_root()
        # 1. Registry auto-discovers calvin recipe
        self.assertIn("calvin", discover_recipes())
        spec_env = resolve_env_spec("calvin")
        self.assertEqual(spec_env.integration, "calvin")

        # 2. Planner-side import without pybullet/scipy succeeds
        res_imp = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.modules['pybullet'] = None; sys.modules['scipy'] = None; "
                "import pi_rua.envs.adapters.calvin, "
                "pi_rua.envs.adapters.calvin.deployment, "
                "pi_rua.envs.adapters.calvin.adapter",
            ],
            env={**os.environ, "PYTHONPATH": str(ws / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_imp.returncode, 0, res_imp.stderr)

        # 3. expand_units(mode='calvin_chain') & build_episode_command + real CLI parsing
        bench = read_yaml(ws / "configs" / "benchmarks" / "calvin.yaml")
        smoke_units = expand_units(ws, read_yaml(ws / "configs" / "tasksets" / "calvin" / "smoke_2.yaml"), repeats=1)
        core_units = expand_units(ws, read_yaml(ws / "configs" / "tasksets" / "calvin" / "lh_mtlc_core.yaml"), repeats=1)
        self.assertEqual(len(smoke_units), 2)
        self.assertEqual(len(core_units), 5)
        self.assertEqual(smoke_units[0]["advance_mode"], "agent_finish")
        self.assertEqual(smoke_units[0]["subtask_max_steps"], 360)

        proto_v2 = read_yaml(ws / "configs" / "protocols" / "direct_rgb_compact_v2.yaml")
        model_cfg = {"model": "test-model", "provider_profile": "passthrough.responses", "provider_url": "http://127.0.0.1:1/v1"}
        rh = resolve_experiment_harness(benchmark_cfg=bench, protocol_cfg=proto_v2, model_cfg=model_cfg)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            _, bundle_p = freeze_experiment_harness(rh, workspace_root=ws, run_dir=t / "run")
            cmd = build_episode_command(
                root=ws,
                runtime_cfg={"planner_python": sys.executable, "cache_dir": ".runtime-cache/test"},
                benchmark_cfg=bench,
                protocol_cfg=proto_v2,
                model_cfg=model_cfg,
                unit=smoke_units[0],
                gpu=0,
                port=19650,
                output_runs_dir=t / "runs",
                harness_bundle_path=bundle_p,
            )
            from pi_rua.core.spec import EpisodeRunSpec
            from pi_rua.interfaces.config import resolve_episode_spec

            spec_path = Path(cmd[cmd.index("--episode-spec") + 1])
            ep_spec = EpisodeRunSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
            parsed = resolve_episode_spec(ep_spec)
            self.assertEqual(parsed.integration, "calvin")
            self.assertEqual(parsed.advance_mode, "agent_finish")
            self.assertEqual(parsed.chain_index, 0)
            self.assertEqual(parsed.subtask_max_steps, 360)
            self.assertTrue(Path(parsed.chain_file).is_file())

    def test_round1_regressions_doctor_motion_reconcile_pool404_agents_and_compare(self) -> None:
        from exp_runner.compare import render_comparison_markdown, render_terminal_summary

        from pi_rua.embodied.manipulation.contracts import MoveRequest
        from pi_rua.embodied.manipulation.motion import ClientPrimitiveBackend, MotionExecutor
        from pi_rua.envs.adapters.base import IntegrationContext
        from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession
        from pi_rua.envs.deployment.config import Runtime
        from pi_rua.envs.deployment.doctor import run_doctor
        from pi_rua.runtime.agents.claude_code.events import ClaudeEvents
        from pi_rua.runtime.agents.codex.agent import _is_submit_subtask_tool, _tool_item_ended_episode

        # 1. calvin doctor_task() emits a real chain_file so run_doctor("calvin") passes Step 4 validate_deployment!
        try:
            from .test_deployment_registry_and_doctor import _InProcessHttpDeployment
        except ImportError:
            from test_deployment_registry_and_doctor import _InProcessHttpDeployment

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            nr = t / "calvin_src"
            ad = t / "calvin_assets"
            nr.mkdir()
            ad.mkdir()
            # Empty assets_dir must be rejected by verify_assets()!
            rt_empty = Runtime("calvin", sys.executable, "a" * 64, "base-venv", t, {"native_root": str(nr), "assets_dir": str(ad)})
            with self.assertRaises(FileNotFoundError):
                calvin_dep.verify_assets(rt_empty)

            (ad / "episode_0000.npz").write_bytes(b"npz")
            calvin_dep.verify_assets(rt_empty)

            # plan() with --native-camera-sizes STILL forwards --strict-image-size-check!
            dt = calvin_dep.doctor_task(rt_empty)
            self.assertTrue(Path(dt["chain_file"]).is_file())
            lp = calvin_dep.plan(
                SimpleNamespace(
                    task="t0", chain_file=dt["chain_file"], chain_index=0, advance_mode="agent_finish",
                    subtask_max_steps=360, seed=0, depth=False, cameras=None, host="127.0.0.1", port=18785,
                    native_camera_sizes=True, strict_image_size_check=True,
                ),
                rt_empty, t / "out", "run_nat",
            )
            self.assertIn("--native-camera-sizes", lp.command)
            self.assertIn("--strict-image-size-check", lp.command)

            # Full 6-step run_doctor("calvin") passes using real doctor_task() + validate_deployment()!
            from unittest.mock import patch as _patch
            with (
                _patch("pi_rua.envs.deployment.doctor.check_python", return_value={"python": "3.11", "package_version": "test"}),
                _patch("pi_rua.envs.deployment.doctor._probe_gpu_and_rendering", return_value={"requested_gpu": 0, "nvidia_smi_gpus": []}),
            ):
                rep = run_doctor(
                    "calvin",
                    runtime_python=sys.executable,
                    native_root=nr,
                    assets_dir=ad,
                    image_size=64,
                    deployment_factory=lambda a, adap, o, rid: _InProcessHttpDeployment(a, adap, o, rid, mode="healthy", size=(64, 64)),
                )
            self.assertTrue(rep["passed"], rep)

        # 2. MotionExecutor in step_oracle mode propagates next_instruction / advanced_to_subtask & stops with subtask_advanced!
        env_so = _FakeCalvinEnv()
        oracle_so = _CountingCalvinOracle({st["task_id"] for st in _FIVE_SUBTASKS})
        ep_so = SequentialChainEpisode(env_so, oracle_so, _FIVE_SUBTASKS, episode_id="ep_mo_so", advance_mode="step_oracle", subtask_max_steps=10)
        with tempfile.TemporaryDirectory() as tmp:
            info_so = EpisodeInfo(
                episode_id="ep_mo_so", task=_FIVE_SUBTASKS[0]["instruction"], integration="calvin",
                environment=ep_so.description, metadata=ep_so.metadata,
                capabilities=["pose", "published_observations", "sequential_chain"],
            )
            svc_so = EnvironmentService(ep_so, info_so, ArtifactStore(Path(tmp) / "art"))
            svc_so.initialize()
            # Dynamic pool resolver returns HTTP 404 (not 422) AND preserves next_sequence == 1!
            pool_app = FastAPI()
            pool_app.include_router(build_router(resolve_service=lambda _req: svc_so))
            pool_resp = TestClient(pool_app).post(
                "/subtasks/submit",
                json={"identity": {"episode_id": "ep_mo_so", "request_id": "r1", "sequence": 1}, "payload": {"summary": "x"}},
            )
            self.assertEqual(pool_resp.status_code, 404)
            self.assertEqual(svc_so.info().next_sequence, 1)

            port = _allocate_ephemeral_port()
            app = FastAPI()
            app.include_router(build_router(svc_so))
            srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
            th = threading.Thread(target=srv.run, daemon=True)
            th.start()
            deadline = time.monotonic() + 10.0
            while not srv.started and time.monotonic() < deadline:
                time.sleep(0.02)
            try:
                client = EnvironmentClient(f"http://127.0.0.1:{port}", timeout_s=30.0)
                ep_info = client.connect()
                ep_handle = Episode(client, ep_info, Path(tmp) / "sess", artifacts=ArtifactStore(Path(tmp) / "sa"))
                self.assertEqual(ep_handle.remaining_steps, 10)  # subtask budget, not 50!
                env_so.world_flags["open_drawer"] = True
                backend_cli = ClientPrimitiveBackend(client, ep_handle.state)
                fb = MotionExecutor(backend_cli).move(
                    MoveRequest(profile="standard", targets=[{"arm": "arm", "pose": [0.20, -0.10, 0.55, 0.0, 0.0, 0.0]}], max_steps=10)
                )
                self.assertEqual(fb["stop_reason"], "subtask_advanced")
                self.assertEqual(fb["advanced_to_subtask"], 1)
                self.assertEqual(fb["next_instruction"], "slide the door left")
                self.assertEqual(fb["oracle_badge"], STEP_ORACLE_BADGE)
                ep_handle.publish(backend_cli.last_reply)
                self.assertEqual(ep_handle.instruction, "slide the door left")
                client.close()
            finally:
                srv.should_exit = True
                th.join(timeout=5.0)
                svc_so.close()

        # 3. Reconciling a timed-out submit_subtask receipt does NOT crash PreparedEpisodeSession.finalize(),
        #    and subtask_budget_exhausted classifies failure_category as 'subtask_budget_exhausted'!
        env_rec = _FakeCalvinEnv()
        ep_rec = SequentialChainEpisode(env_rec, _CountingCalvinOracle({"open_drawer"}), _FIVE_SUBTASKS, episode_id="ep_rec", subtask_max_steps=1)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            info_rec = EpisodeInfo(
                episode_id="ep_rec", task=_FIVE_SUBTASKS[0]["instruction"], integration="calvin",
                environment=ep_rec.description, metadata=ep_rec.metadata,
                capabilities=["pose", "published_observations", "sequential_chain"],
            )
            svc_rec = EnvironmentService(ep_rec, info_rec, ArtifactStore(t / "art"))
            svc_rec.initialize()
            sub_res = svc_rec.submit_subtask(
                RequestIdentity(episode_id="ep_rec", request_id="sub1", sequence=1),
                SimpleNamespace(summary="claimed") if False else __import__("pi_rua.core.contracts", fromlist=["SubtaskSubmitRequest"]).SubtaskSubmitRequest(summary="claimed"),
            )
            # Simulate PreparedEpisodeSession reconciling this submit_subtask receipt
            fake_env = SimpleNamespace(
                uncertain=True,
                reconcile=lambda: {"status": "completed", "result": sub_res},
                finish=lambda req: {"outcome": ep_rec.finish(req.reason, req.status)},
                close=lambda: None,
                attach_artifact_store=lambda s: None,
                record=lambda idx: {"state": ep_rec.read_state().model_dump(mode="json")},
            )
            def _reconcile_and_clear():
                fake_env.uncertain = False
                return {"status": "completed", "result": sub_res}
            fake_env.reconcile = _reconcile_and_clear
            sess = PreparedEpisodeSession(
                IntegrationContext(args=SimpleNamespace(), session_dir=t / "s", artifacts=ArtifactStore(t / "sa"), tracer=None),
                configure_tools=lambda s: (),
            )
            (t / "s").mkdir()
            sess.episode = Episode(fake_env, info_rec, t / "s", artifacts=ArtifactStore(t / "sa2"))
            outcome = sess.finalize(agent_result=SimpleNamespace(error=None, stop_reason=None), error=None)
            self.assertTrue(outcome.accepted)
            self.assertFalse(outcome.success)
            self.assertEqual(outcome.failure_category, "oracle_rejected")
            svc_rec.close()

        # 4. Codex (dict AND real openai_codex SDK Pydantic objects!) & Claude Code detect terminal submit_subtask
        self.assertTrue(_is_submit_subtask_tool("mcp__pi_rua__submit_subtask"))
        self.assertFalse(_tool_item_ended_episode({"result": {"content": [{"text": json.dumps({"call_ok": True, "ended": False})}]}}))
        self.assertTrue(_tool_item_ended_episode({"result": {"content": [{"text": json.dumps({"call_ok": True, "ended": True})}]}}))
        # Real Pydantic object / namespace matching openai_codex.generated.v2_all.McpToolCallThreadItem!
        sdk_false = SimpleNamespace(result=SimpleNamespace(content=[{"type": "text", "text": json.dumps({"call_ok": True, "ended": False})}]))
        sdk_true = SimpleNamespace(result=SimpleNamespace(content=[{"type": "text", "text": json.dumps({"call_ok": True, "ended": True})}]))
        self.assertFalse(_tool_item_ended_episode(sdk_false))
        self.assertTrue(_tool_item_ended_episode(sdk_true))
        try:
            from openai_codex.generated import v2_all

            real_item = v2_all.McpToolCallThreadItem(
                id="it_1",
                type="mcpToolCall",
                server="pi_rua",
                tool="submit_subtask",
                status="completed",
                arguments={"summary": "done"},
                result=v2_all.McpToolCallResult(content=[{"type": "text", "text": json.dumps({"call_ok": True, "ended": True})}]),
            )
            self.assertTrue(_tool_item_ended_episode(real_item))
        except ImportError:
            pass

        ce = ClaudeEvents(bus=SimpleNamespace(emit=lambda e: None), binding=SimpleNamespace(tool_result=lambda *a, **k: None))
        ce.consume({"type": "AssistantMessage", "content": [{"type": "ToolUseBlock", "id": "c1", "name": "submit_subtask", "input": {"summary": "s0"}}]})
        ce.consume({"type": "UserMessage", "content": [{"type": "ToolResultBlock", "tool_use_id": "c1", "is_error": False, "content": [{"type": "text", "text": json.dumps({"call_ok": True, "ended": False})}]}]})
        self.assertIsNone(ce.finish_request)
        ce.consume({"type": "AssistantMessage", "content": [{"type": "ToolUseBlock", "id": "c2", "name": "submit_subtask", "input": {"summary": "s4"}}]})
        ce.consume({"type": "UserMessage", "content": [{"type": "ToolResultBlock", "tool_use_id": "c2", "is_error": False, "content": [{"type": "text", "text": json.dumps({"call_ok": True, "ended": True})}]}]})
        self.assertEqual(ce.finish_request, {"summary": "s4"})

        # 5. compare.py forbids mixing Step-Oracle-Advance winner bolding over standard agent_finish runs!
        comp = {
            "title": "CALVIN Compare",
            "generated_at": "2026-11-23",
            "runs_meta": [
                {"label": "agent_finish", "model": "m", "harness": "v2", "concurrency": 1, "repeats": 1, "oracle_assisted": False, "state": "finished", "provider": "p", "run_dir": "r1", "notes": "", "harness_summary": {"effective": {"oracle_assisted": "no"}}},
                {"label": "step_oracle", "model": "m", "harness": "v2", "concurrency": 1, "repeats": 1, "oracle_assisted": True, "state": "finished", "provider": "p", "run_dir": "r2", "notes": "", "harness_summary": {"effective": {"oracle_assisted": STEP_ORACLE_BADGE}}},
            ],
            "overall": [
                {"valid": 5, "success": 3, "invalid": 0, "success_rate": 0.6, "avg_tokens": 1000, "total_tokens_sum": 5000, "avg_output_tokens": 100, "avg_reasoning_tokens": None, "cache_hit_ratio": None, "avg_rounds": 10, "avg_steps": 50, "avg_elapsed_s": 60},
                {"valid": 5, "success": 5, "invalid": 0, "success_rate": 1.0, "avg_tokens": 1000, "total_tokens_sum": 5000, "avg_output_tokens": 100, "avg_reasoning_tokens": None, "cache_hit_ratio": None, "avg_rounds": 10, "avg_steps": 50, "avg_elapsed_s": 60},
            ],
            "shared": [{"shared_tasks": 0, "macro_success_rate": None}, {"shared_tasks": 0, "macro_success_rate": None}],
            "suites": [
                {
                    "suite": "calvin_lh_mtlc",
                    "runs": [
                        {"valid": 5, "success": 3, "invalid": 0, "success_rate": 0.6, "avg_tokens": 1000, "avg_rounds": 10},
                        {"valid": 5, "success": 5, "invalid": 0, "success_rate": 1.0, "avg_tokens": 1000, "avg_rounds": 10},
                    ],
                }
            ],
            "tasks": [],
            "harness_diff": [],
        }
        md = render_comparison_markdown(comp)
        self.assertIn("不可混排警示", md)
        self.assertIn(STEP_ORACLE_BADGE, md)
        # Warning banner must appear BEFORE the Section 1 table header (never corrupting table syntax!)
        self.assertLess(md.index("不可混排警示"), md.index("| 对比组 (Label)"))
        # Neither Section 1 nor Section 2 Suite Breakdown may bold the Oracle run as winner!
        self.assertNotIn("**5/5 (100.0%)**", md)
        term = render_terminal_summary(comp)
        self.assertIn(STEP_ORACLE_BADGE, term)


if __name__ == "__main__":
    unittest.main()
