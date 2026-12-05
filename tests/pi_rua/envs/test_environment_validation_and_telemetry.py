"""Tests for Phase 2 unified FrameContractValidator and EpisodeTelemetryRecorder."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pi_rua.core.contracts import (
    ArmCommand,
    ArmDescription,
    ArmState,
    CameraDescription,
    CaptureRequest,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    FinishRequest,
    Pose,
    PoseCommand,
    RequestIdentity,
    StepReceipt,
    StepRequest,
)
from pi_rua.envs.adapters.simulation import serve_episode, server_parser
from pi_rua.envs.services.environment.service import EnvironmentService, ServiceError
from pi_rua.envs.services.environment.snapshots import CameraFrame, CapturedObservation
from pi_rua.envs.services.environment.telemetry import EpisodeTelemetryRecorder
from pi_rua.envs.services.environment.validation import FrameContractValidator
from pi_rua.runtime.artifacts.store import ArtifactStore


def _make_rgb(h: int, w: int, seed: int = 0) -> np.ndarray:
    xs = np.linspace(10 + seed, 220, w, dtype=np.uint8)
    ys = np.linspace(20, 210, h, dtype=np.uint8)
    gx, gy = np.meshgrid(xs, ys)
    b = ((gx.astype(np.uint16) + gy.astype(np.uint16)) // 2).astype(np.uint8)
    return np.stack([gx, gy, b], axis=-1)


def _make_k(h: int, w: int, fovy_deg: float = 45.0) -> np.ndarray:
    f = 0.5 * h / np.tan(np.deg2rad(fovy_deg) / 2.0)
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_t(tx: float = 0.5, ty: float = 0.0, tz: float = 0.8) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = [tx, ty, tz]
    return t


class _DummyBackend:
    """Minimal EnvironmentBackend for testing validator and telemetry hooks."""

    def __init__(
        self,
        *,
        sizes_by_step: list[dict[str, tuple[int, int]]] | None = None,
        cameras: list[CameraDescription] | None = None,
        use_sample_physics: bool = False,
    ) -> None:
        self.sizes_by_step = sizes_by_step or [{"agentview": (64, 64), "wrist": (64, 64)}]
        self.cameras_desc = cameras or [
            CameraDescription(name="agentview", has_depth=False, has_calibration=True),
            CameraDescription(name="wrist", has_depth=False, has_calibration=True),
        ]
        self.use_sample_physics = use_sample_physics
        self.steps = 0
        self.pos = [0.1, 0.2, 0.3]
        self.closed = False
        self.description = EnvironmentDescription(
            arms=[ArmDescription(name="arm", control_frame="world", grasp_site_description="tip", rotation_radius_m=0.1)],
            cameras=self.cameras_desc,
            control_frequency_hz=20.0,
            max_episode_steps=50,
        )

    def episode_identity(self):
        return "test instruction", {"task_id": "dummy_task", "seed": 7, "max_steps": 50}

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(
            arms={
                "arm": ArmState(
                    control_pose=Pose(position=tuple(self.pos), quaternion=(1.0, 0.0, 0.0, 0.0)),
                    gripper=1.0,
                    gripper_command=1.0,
                )
            },
            state_version=self.steps,
            native_steps=self.steps,
            ended=False,
        )

    def validate_commands(self, commands, mode: str) -> None:
        return None

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        self.steps += 1
        self.pos = list(command.arms["arm"].pose.position)
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    def step_joints(self, command) -> StepReceipt:
        raise NotImplementedError

    def step_native(self, command) -> StepReceipt:
        raise NotImplementedError

    def preview_joints(self, commands):
        return {}

    def sample_physics(self):
        if not self.use_sample_physics:
            return None
        return {"t": self.steps * 0.05 + 0.001, "f": 2.5 * self.steps}

    def capture(self, cameras=None, *, high_resolution: bool = False) -> CapturedObservation:
        idx = min(self.steps, len(self.sizes_by_step) - 1)
        size_map = self.sizes_by_step[idx]
        selected = [c.name for c in self.cameras_desc] if cameras is None else list(cameras)
        frames = {}
        for cam in self.cameras_desc:
            if cam.name not in selected:
                continue
            h, w = size_map[cam.name]
            rgb = _make_rgb(h, w, seed=self.steps * 5)
            k = _make_k(h, w) if cam.has_calibration else None
            t = _make_t() if cam.has_calibration else None
            frames[cam.name] = CameraFrame(rgb=rgb, intrinsic_K=k, T_world_from_optical=t)
        return CapturedObservation(
            episode_id="ep_val_tel",
            state_version=self.steps,
            captured_at=float(self.steps),
            state=self.read_state().model_dump(mode="json"),
            cameras=frames,
        )

    def finish(self, reason: str, status: str | None = None) -> dict:
        return {"task_success": status == "success", "native_steps": self.steps, "reason": reason}

    def close(self) -> None:
        self.closed = True


class FrameContractValidatorTests(unittest.TestCase):
    def test_uniform_and_heterogeneous_camera_sizes(self) -> None:
        # 1. Uniform 320x320
        v_uniform = FrameContractValidator(expected_size=320, strict_image_size_check=True)
        obs_ok = CapturedObservation(
            episode_id="ep1",
            state_version=0,
            captured_at=0.0,
            state={},
            cameras={
                "agentview": CameraFrame(_make_rgb(320, 320), intrinsic_K=_make_k(320, 320), T_world_from_optical=_make_t()),
                "wrist": CameraFrame(_make_rgb(320, 320), intrinsic_K=_make_k(320, 320), T_world_from_optical=_make_t()),
            },
        )
        descs = [
            CameraDescription(name="agentview", has_depth=False, has_calibration=True),
            CameraDescription(name="wrist", has_depth=False, has_calibration=True),
        ]
        v_uniform.validate(obs_ok, cameras=descs)

        obs_wrong = CapturedObservation(
            episode_id="ep1",
            state_version=1,
            captured_at=1.0,
            state={},
            cameras={
                "agentview": CameraFrame(_make_rgb(256, 256), intrinsic_K=_make_k(256, 256), T_world_from_optical=_make_t()),
            },
        )
        with self.assertRaises(ValueError) as ctx:
            v_uniform.validate(obs_wrong, cameras=descs)
        self.assertIn("(256, 256) != required (320, 320)", str(ctx.exception))

        # 2. Heterogeneous per-camera sizes (CALVIN: rgb_static 200x200 + rgb_gripper 84x84)
        v_calvin = FrameContractValidator(
            expected_camera_sizes={"rgb_static": (200, 200), "rgb_gripper": (84, 84)},
            strict_image_size_check=True,
        )
        calvin_descs = [
            CameraDescription(name="rgb_static", has_depth=False, has_calibration=True),
            CameraDescription(name="rgb_gripper", has_depth=False, has_calibration=True),
        ]
        obs_calvin = CapturedObservation(
            episode_id="ep_calvin",
            state_version=0,
            captured_at=0.0,
            state={},
            cameras={
                "rgb_static": CameraFrame(_make_rgb(200, 200), intrinsic_K=_make_k(200, 200), T_world_from_optical=_make_t()),
                "rgb_gripper": CameraFrame(_make_rgb(84, 84), intrinsic_K=_make_k(84, 84), T_world_from_optical=_make_t()),
            },
        )
        v_calvin.validate(obs_calvin, cameras=calvin_descs)

        obs_calvin_bad = CapturedObservation(
            episode_id="ep_calvin",
            state_version=1,
            captured_at=1.0,
            state={},
            cameras={
                "rgb_static": CameraFrame(_make_rgb(200, 200), intrinsic_K=_make_k(200, 200), T_world_from_optical=_make_t()),
                "rgb_gripper": CameraFrame(_make_rgb(100, 100), intrinsic_K=_make_k(100, 100), T_world_from_optical=_make_t()),
            },
        )
        with self.assertRaises(ValueError) as ctx2:
            v_calvin.validate(obs_calvin_bad, cameras=calvin_descs)
        self.assertIn("rgb_gripper", str(ctx2.exception))

    def test_rgb_dtype_channels_and_calibration_invariants(self) -> None:
        v = FrameContractValidator(expected_size=32, strict_image_size_check=True)
        cal_desc = [CameraDescription(name="cam", has_depth=False, has_calibration=True)]
        uncal_desc = [CameraDescription(name="cam", has_depth=False, has_calibration=False)]

        # Reject non-uint8 RGB (before SnapshotStore freeze silently casts it)
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(np.zeros((32, 32, 3), dtype=np.float32), intrinsic_K=_make_k(32, 32), T_world_from_optical=_make_t()), has_calibration=True)

        # Reject 4-channel RGBA
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(np.zeros((32, 32, 4), dtype=np.uint8), intrinsic_K=_make_k(32, 32), T_world_from_optical=_make_t()), has_calibration=True)

        # Reject missing K or T when has_calibration=True
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(_make_rgb(32, 32), intrinsic_K=None, T_world_from_optical=None), has_calibration=True)
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(_make_rgb(32, 32), intrinsic_K=_make_k(32, 32), T_world_from_optical=None), has_calibration=True)

        # Reject non-positive focal length & reflection matrix det(R) = -1
        bad_k = _make_k(32, 32)
        bad_k[0, 0] = -10.0
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(_make_rgb(32, 32), intrinsic_K=bad_k, T_world_from_optical=_make_t()), has_calibration=True)
        bad_t = _make_t()
        bad_t[0, 0] = -1.0
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(_make_rgb(32, 32), intrinsic_K=_make_k(32, 32), T_world_from_optical=bad_t), has_calibration=True)

        # has_calibration=False allows None K/T (distorted_agentview) and explicit intrinsics_only,
        # while strictly blocking leaked K or T without explicit intrinsics_only metadata.
        obs_uncal = CapturedObservation("ep", 0, 0.0, {}, {"cam": CameraFrame(_make_rgb(32, 32), intrinsic_K=None, T_world_from_optical=None)})
        v.validate(obs_uncal, cameras=uncal_desc)
        obs_leaked_k = CapturedObservation("ep", 0, 0.0, {}, {"cam": CameraFrame(_make_rgb(32, 32), intrinsic_K=_make_k(32, 32), T_world_from_optical=None)})
        with self.assertRaisesRegex(ValueError, "leaked calibration matrices"):
            v.validate(obs_leaked_k, cameras=uncal_desc)
        obs_leaked_t = CapturedObservation(
            "ep", 0, 0.0, {},
            {"cam": CameraFrame(_make_rgb(32, 32), intrinsic_K=_make_k(32, 32), T_world_from_optical=_make_t(), calibration={"status": "intrinsics_only"})},
        )
        with self.assertRaisesRegex(ValueError, "leaked calibration matrices"):
            v.validate(obs_leaked_t, cameras=uncal_desc)
        obs_intr_only = CapturedObservation(
            "ep", 0, 0.0, {},
            {"cam": CameraFrame(_make_rgb(32, 32), intrinsic_K=_make_k(32, 32), T_world_from_optical=None, calibration={"status": "intrinsics_only"})},
        )
        v.validate(obs_intr_only, cameras=uncal_desc)
        # Valid calibrated passes
        obs_cal = CapturedObservation("ep", 0, 0.0, {}, {"cam": CameraFrame(_make_rgb(32, 32), intrinsic_K=_make_k(32, 32), T_world_from_optical=_make_t())})
        v.validate(obs_cal, cameras=cal_desc)

    def test_validator_rejects_empty_unknown_zero_size_bad_depth_and_non_pinhole_K(self) -> None:
        v = FrameContractValidator(expected_size=None, strict_image_size_check=False)
        cal_desc = [CameraDescription(name="cam", has_depth=True, has_calibration=True)]
        good_rgb = _make_rgb(32, 32)
        good_k = _make_k(32, 32)
        good_t = _make_t()

        # 1. Empty cameras dict rejected
        with self.assertRaises(ValueError):
            v.validate(CapturedObservation("ep", 0, 0.0, {}, {}), cameras=cal_desc)

        # 2. Unknown camera name rejected
        with self.assertRaises(ValueError):
            v.validate(
                CapturedObservation("ep", 0, 0.0, {}, {"rogue_cam": CameraFrame(good_rgb, intrinsic_K=good_k, T_world_from_optical=good_t)}),
                cameras=cal_desc,
            )

        # 3. 0x0 RGB rejected even when strict_image_size_check=False
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(np.zeros((0, 0, 3), dtype=np.uint8)), has_calibration=False)

        # 4. Invalid depth_m: non-numeric, bool, NaN, Inf, negative
        for bad_depth in (
            np.full((32, 32), "0.5"),
            np.ones((32, 32), dtype=bool),
            np.full((32, 32), np.nan, dtype=np.float32),
            np.full((32, 32), np.inf, dtype=np.float32),
            np.full((32, 32), -0.1, dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                v.validate_frame(
                    "cam",
                    CameraFrame(good_rgb, depth_m=bad_depth, intrinsic_K=good_k, T_world_from_optical=good_t),
                    has_calibration=True,
                )
        # Valid nonnegative finite depth passes
        v.validate_frame(
            "cam",
            CameraFrame(good_rgb, depth_m=np.full((32, 32), 0.75, dtype=np.float32), intrinsic_K=good_k, T_world_from_optical=good_t),
            has_calibration=True,
        )

        # 5. Non-pinhole K bottom row & bool K/T rejected
        bad_row2 = good_k.copy()
        bad_row2[2, 0] = 0.25
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(good_rgb, intrinsic_K=bad_row2, T_world_from_optical=good_t), has_calibration=True)
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(good_rgb, intrinsic_K=np.eye(3, dtype=bool), T_world_from_optical=good_t), has_calibration=True)
        with self.assertRaises(ValueError):
            v.validate_frame("cam", CameraFrame(good_rgb, intrinsic_K=good_k, T_world_from_optical=np.eye(4, dtype=bool)), has_calibration=True)

    def test_service_enforces_validator_on_initial_and_subsequent_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # First frame 64x64 passes, step 1 drifts to 48x48 -> caught!
            backend = _DummyBackend(
                sizes_by_step=[
                    {"agentview": (64, 64), "wrist": (64, 64)},
                    {"agentview": (48, 48), "wrist": (64, 64)},
                ]
            )
            store = ArtifactStore(Path(tmp) / "artifacts")
            info = EpisodeInfo(
                episode_id="ep_drift",
                task="drift test",
                integration="libero_plus",
                environment=backend.description,
                capabilities=["pose", "published_observations"],
            )
            validator = FrameContractValidator(expected_size=64, strict_image_size_check=True)
            svc = EnvironmentService(backend, info, store, validator=validator)
            try:
                svc.initialize()
                # Step 1 triggers capture -> publication_error records size mismatch; explicit capture fails with ServiceError
                step_reply = svc.step(
                    RequestIdentity(episode_id="ep_drift", request_id="r1", sequence=1),
                    StepRequest(
                        command=PoseCommand(
                            arms={"arm": ArmCommand(pose=Pose(position=(0.11, 0.2, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
                        ),
                        expected_state_version=0,
                    ),
                )
                self.assertIn("(48, 48) != required (64, 64)", step_reply["artifact_error"])
                with self.assertRaises(ServiceError) as ctx:
                    svc.capture(RequestIdentity(episode_id="ep_drift", request_id="r2", sequence=2), CaptureRequest())
                self.assertEqual(ctx.exception.code, "capture_failed")
            finally:
                svc.close()


class EpisodeTelemetryRecorderTests(unittest.TestCase):
    def test_recorder_writes_recording_mp4_physics_jsonl_and_result_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            native_dir = out / "native"
            backend = _DummyBackend(
                sizes_by_step=[{"agentview": (64, 64), "wrist": (64, 64)}],
                use_sample_physics=True,
            )
            store = ArtifactStore(out / "artifacts")
            info = EpisodeInfo(
                episode_id="ep_tel",
                task="telemetry smoke",
                integration="libero_plus",
                environment=backend.description,
                metadata={"task_id": "lp_spatial_0", "seed": 3, "max_steps": 50},
                capabilities=["pose", "published_observations"],
            )
            validator = FrameContractValidator(expected_size=64, strict_image_size_check=True)
            recorder = EpisodeTelemetryRecorder(
                native_dir,
                primary_camera="agentview",
                frame_every=2,
                fps=20,
                control_frequency_hz=20.0,
                metadata=info.metadata,
                max_steps=50,
            )
            svc = EnvironmentService(backend, info, store, validator=validator, recorder=recorder)
            svc.initialize()
            for seq, dx in enumerate((0.12, 0.14, 0.16, 0.18), start=1):
                svc.step(
                    RequestIdentity(episode_id="ep_tel", request_id=f"step_{seq}", sequence=seq),
                    StepRequest(
                        command=PoseCommand(
                            arms={"arm": ArmCommand(pose=Pose(position=(dx, 0.2, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=0.5)}
                        ),
                        expected_state_version=seq - 1,
                    ),
                )
            svc.finish(
                RequestIdentity(episode_id="ep_tel", request_id="fin", sequence=5),
                FinishRequest(reason="completed", status="success"),
            )
            svc.close()

            # 1. physics.jsonl matches robouse {i, ee, t, f} schema
            physics_path = native_dir / "physics.jsonl"
            self.assertTrue(physics_path.is_file())
            rows = [json.loads(line) for line in physics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 4)
            self.assertEqual([r["i"] for r in rows], [1, 2, 3, 4])
            for idx, r in enumerate(rows, start=1):
                self.assertEqual(set(r.keys()), {"i", "ee", "t", "f"})
                self.assertEqual(len(r["ee"]), 3)
                self.assertAlmostEqual(r["t"], idx * 0.05 + 0.001, places=4)
                self.assertAlmostEqual(r["f"], 2.5 * idx, places=3)

            # 2. result.json has standardized fields
            result_path = native_dir / "result.json"
            self.assertTrue(result_path.is_file())
            res = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertTrue(res["success"])
            self.assertTrue(res["task_success"])
            self.assertEqual(res["steps_used"], 4)
            self.assertEqual(res["max_steps"], 50)
            self.assertEqual(res["task"], "lp_spatial_0")
            self.assertEqual(res["seed"], 3)

            # 3. recording.mp4 is a valid H.264 MP4 (when ffmpeg or imageio is present)
            mp4_path = native_dir / "recording.mp4"
            if shutil.which("ffmpeg"):
                self.assertTrue(mp4_path.is_file())
                raw = mp4_path.read_bytes()
                self.assertGreater(len(raw), 100)
                self.assertIn(b"ftyp", raw[:32])
                self.assertEqual(res.get("video_size"), [64, 64])
                if shutil.which("ffprobe"):
                    probe = subprocess.run(
                        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,codec_name", "-of", "json", str(mp4_path)],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    stream = json.loads(probe.stdout)["streams"][0]
                    self.assertEqual((stream["width"], stream["height"]), (64, 64))
                    self.assertEqual(stream["codec_name"], "h264")

    def test_serve_episode_wires_validator_and_recorder_and_parser_flags(self) -> None:
        p = server_parser("test", 18999)
        parsed = p.parse_args([
            "--native-root", "/tmp",
            "--task", "0",
            "--run-id", "run1",
            "--output-dir", "/tmp/out",
            "--image-size", "320",
            "--strict-image-size-check",
            "--cameras", "agentview", "wrist",
        ])
        self.assertEqual(parsed.image_size, 320)
        self.assertTrue(parsed.strict_image_size_check)
        self.assertEqual(parsed.cameras, ["agentview", "wrist"])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "env_out"
            args = SimpleNamespace(
                native_root=Path(tmp),
                task="0",
                run_id="ep_srv",
                output_dir=out_dir,
                seed=0,
                depth=False,
                image_size=64,
                strict_image_size_check=True,
                cameras=["agentview", "wrist"],
                host="127.0.0.1",
                port=18999,
            )

            # Intercept serve() so we exercise full serve_episode setup, initialization, and shutdown teardown!
            with patch("pi_rua.runtime.transport.hosting.serve", return_value=None):
                serve_episode(lambda: _DummyBackend(sizes_by_step=[{"agentview": (64, 64), "wrist": (64, 64)}]), args, "libero_plus")

            self.assertTrue((out_dir / "native" / "physics.jsonl").is_file())
            self.assertTrue((out_dir / "native" / "result.json").is_file())
            if shutil.which("ffmpeg"):
                self.assertTrue((out_dir / "native" / "recording.mp4").is_file())

            # Mismatched image size with strict_image_size_check=True fails fast during serve_episode()!
            out_bad = Path(tmp) / "env_out_bad"
            args_bad = SimpleNamespace(**{**vars(args), "output_dir": out_bad, "image_size": 320})
            with patch("pi_rua.runtime.transport.hosting.serve", return_value=None):
                with self.assertRaises(ValueError) as ctx:
                    serve_episode(lambda: _DummyBackend(sizes_by_step=[{"agentview": (64, 64), "wrist": (64, 64)}]), args_bad, "libero_plus")
            self.assertIn("(64, 64) != required (320, 320)", str(ctx.exception))

    def test_video_failure_preserves_physics_and_result_and_close_never_truncates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            native_dir = out / "native"
            backend = _DummyBackend(sizes_by_step=[{"agentview": (64, 64), "wrist": (64, 64)}])
            store = ArtifactStore(out / "artifacts")
            info = EpisodeInfo(
                episode_id="ep_vid_fail",
                task="vid fail test",
                integration="libero_plus",
                environment=backend.description,
                metadata={"task_id": "0", "seed": 1, "max_steps": 10},
                capabilities=["pose", "published_observations"],
            )
            recorder = EpisodeTelemetryRecorder(native_dir, primary_camera="agentview", frame_every=1)
            svc = EnvironmentService(backend, info, store, recorder=recorder)
            svc.initialize()
            svc.step(
                RequestIdentity(episode_id="ep_vid_fail", request_id="s1", sequence=1),
                StepRequest(
                    command=PoseCommand(
                        arms={"arm": ArmCommand(pose=Pose(position=(0.15, 0.2, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
                    ),
                    expected_state_version=0,
                ),
            )
            # Simulate catastrophic video encoder failure on finish() while still closing real ffmpeg subprocess cleanly
            orig_close = recorder._video.close
            try:
                with patch.object(recorder._video, "close", side_effect=RuntimeError("codec crashed")):
                    svc.finish(
                        RequestIdentity(episode_id="ep_vid_fail", request_id="f1", sequence=2),
                        FinishRequest(reason="done", status="success"),
                    )
            finally:
                orig_close()
            # Calling close() and re-calling on_finish() afterwards must NEVER truncate physics.jsonl!
            svc.close()
            recorder.on_finish({"task_success": True, "native_steps": 1, "reason": "done"}, info=info)

            phys_rows = [
                json.loads(ln)
                for ln in (native_dir / "physics.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(phys_rows), 1)
            self.assertEqual(phys_rows[0]["i"], 1)
            res = json.loads((native_dir / "result.json").read_text(encoding="utf-8"))
            self.assertTrue(res["success"])
            self.assertNotIn("video_size", res)

            # Zero-step episode: close() before finish() still preserves physics.jsonl without truncating
            out0 = Path(tmp) / "zero_step"
            rec0 = EpisodeTelemetryRecorder(out0 / "native", primary_camera="agentview")
            svc0 = EnvironmentService(_DummyBackend(), info, ArtifactStore(out0 / "artifacts"), recorder=rec0)
            svc0.initialize()
            svc0.close("server_shutdown")
            self.assertTrue((out0 / "native" / "physics.jsonl").is_file())
            res0 = json.loads((out0 / "native" / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(res0["steps_used"], 0)


if __name__ == "__main__":
    unittest.main()
