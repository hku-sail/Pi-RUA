"""Pure-CPU conformance test suite across all embodied environment adapters (C01-C12)
plus targeted Phase 3B hardening regressions.

Zero GPU, zero MuJoCo/Isaac/SAPIEN/PyBullet/Habitat simulator binaries required.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from pi_rua.core.contracts import (
    ActionCommand,
    ArmCommand,
    ArmControlCapabilities,
    ArmState,
    CameraDescription,
    CaptureRequest,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    FinishRequest,
    JointCommand,
    JointTarget,
    NativeCommand,
    Pose,
    PoseCommand,
    RequestIdentity,
    RequestRejected,
    StepReceipt,
    StepRequest,
)
from pi_rua.core.perception_contracts import TextQuery
from pi_rua.core.tool_contracts import TOOL_TAG_OBSERVATION
from pi_rua.embodied.perception.calibration import (
    PIXEL_COORDINATES_INTEGER_CENTERS,
    scale_intrinsic_integer_centers,
)
from pi_rua.envs.adapters._shared.camera import (
    intrinsic_from_replicator_projection,
    replicator_projection_metadata,
)
from pi_rua.envs.adapters._shared.control import rotation as shared_rotation
from pi_rua.envs.adapters._shared.deployment_helpers import DEFAULT_PORTS
from pi_rua.envs.adapters._shared.libero import LiberoAdapter
from pi_rua.envs.adapters._shared.mujoco_camera import (
    optical_calibration as mujoco_optical_calibration,
)
from pi_rua.envs.adapters.calvin.adapter import (
    SequentialChainEpisode,
    pybullet_to_opencv_calibration,
)
from pi_rua.envs.adapters.habitat.adapter import HabitatAdapter
from pi_rua.envs.adapters.libero_plus.adapter import LiberoAdapter as LiberoPlusAdapter
from pi_rua.envs.adapters.robocasa.adapter import RoboCasaAdapter
from pi_rua.envs.adapters.robodojo.environment.adapter import Adapter as RoboDojoAdapter
from pi_rua.envs.adapters.robodojo.environment.geometry import CAMERA_ALIASES as ROBODOJO_CAMERAS
from pi_rua.envs.adapters.robolab.environment.adapter import RoboLabAdapter
from pi_rua.envs.adapters.robotwin.adapter import RoboTwinAdapter
from pi_rua.envs.adapters.robouse import deployment as robouse_deployment
from pi_rua.envs.adapters.robouse.environment.adapter import RoboUseAdapter
from pi_rua.envs.deployment.doctor import (
    AssetsIntegrityStage,
    CleanupAndPortReleaseStage,
    DoctorContext,
    EpisodeContractSmokeStage,
    GpuAndRenderingStage,
    InterpreterAndImportsStage,
    ServiceLaunchStage,
    run_doctor,
)
from pi_rua.envs.deployment.launchers import rewrite_command_for_container
from pi_rua.envs.deployment.process import OwnedProcess, clean_python_env
from pi_rua.envs.deployment.registry import discover_recipes
from pi_rua.envs.observation.hub import ObservationData, ObservationHub, ObservationStore
from pi_rua.envs.observation.tools import build_observation_tools
from pi_rua.envs.services.environment.owner import OwnedAdapter
from pi_rua.envs.services.environment.service import EnvironmentService
from pi_rua.envs.services.environment.snapshots import CameraFrame, CapturedObservation
from pi_rua.envs.services.environment.validation import FrameContractValidator
from pi_rua.envs.services.perception.backend import SegmentInput
from pi_rua.envs.services.perception.backends.sam3 import Sam3Backend
from pi_rua.runtime.artifacts.store import ArtifactStore

ALL_ADAPTERS: tuple[str, ...] = (
    "libero",
    "libero_plus",
    "libero_pro",
    "robocasa",
    "calvin",
    "habitat",
    "robotwin",
    "robodojo",
    "robolab",
    "robouse",
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ADAPTERS_ROOT = REPO_ROOT / "src" / "pi_rua" / "envs" / "adapters"


def _make_intrinsic(width: int = 32, height: int = 24, fx: float = 28.0, fy: float = 28.0) -> np.ndarray:
    return np.array(
        [
            [fx, 0.0, width / 2.0 - 0.5],
            [0.0, fy, height / 2.0 - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _make_extrinsic() -> np.ndarray:
    ext = np.eye(4, dtype=np.float64)
    ext[:3, :3] = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    ext[:3, 3] = np.array([0.0, -0.8, 0.6], dtype=np.float64)
    return ext


def _make_rgb(height: int = 24, width: int = 32, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)


def _make_depth(height: int = 24, width: int = 32, value: float = 1.25) -> np.ndarray:
    return np.full((height, width), value, dtype=np.float32)


def _make_calibrated_frame(
    *,
    width: int = 32,
    height: int = 24,
    depth_enabled: bool = False,
    source: str = "fake_camera",
) -> CameraFrame:
    return CameraFrame(
        rgb=_make_rgb(height, width),
        depth_m=_make_depth(height, width) if depth_enabled else None,
        intrinsic_K=_make_intrinsic(width, height),
        T_world_from_optical=_make_extrinsic(),
        calibration={
            "status": "calibrated",
            "pixel_coordinates": PIXEL_COORDINATES_INTEGER_CENTERS,
            "source": source,
        },
    )


def _zero_quat_pose() -> Pose:
    return Pose.model_construct(position=(0.1, 0.2, 0.3), quaternion=(0.0, 0.0, 0.0, 0.0))


def _opengl_projection(fovy_deg: float, width: int, height: int, near: float = 0.05, far: float = 10.0) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    aspect = float(width) / float(height)
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -2.0 * far * near / (far - near)
    proj[3, 2] = -1.0
    return proj


def _opengl_view_from_extrinsic(T_world_from_optical: np.ndarray) -> np.ndarray:
    # optical (+x right, +y down, +z forward) -> OpenGL camera (+x right, +y up, -z forward)
    T_optical_from_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    T_world_from_gl = T_world_from_optical @ T_optical_from_gl
    return np.linalg.inv(T_world_from_gl)


@dataclass
class AdapterConformanceCase:
    name: str
    adapter: Any
    valid_command: ActionCommand
    valid_mode: str
    bad_commands: list[tuple[ActionCommand, str]]
    step_fn: Callable[[Any, ActionCommand], StepReceipt]
    calibrated: bool
    capture_high_resolution: bool = False
    use_service_validator: bool = True
    close_counter: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pure-CPU fake factories for all 10 adapters
# ---------------------------------------------------------------------------


class _FakeOscBinding:
    """Minimal OSC binding that validates quaternions with real _shared/control.py math."""

    def __init__(self, action_dim: int = 7, *, arm_name: str = "arm") -> None:
        self.action_dim = action_dim
        self.names = (arm_name,)
        self.hz = 20.0
        self.control_point = "panda_fingerpad_midpoint"
        self.constraint = "Full world-frame pose control."
        self.actor_control = ArmControlCapabilities(
            commands=["pose"],
            rotation="full",
            rotation_reference="measured",
        )
        self.hand_geometry = None
        self.model = None
        self.data = None
        self._pos = [0.2, 0.0, 0.4]
        self._quat = [1.0, 0.0, 0.0, 0.0]

    def read(self, commands: dict[str, float]) -> dict[str, ArmState]:
        return {
            name: ArmState(
                control_pose=Pose(
                    position=(self._pos[0], self._pos[1], self._pos[2]),
                    quaternion=(self._quat[0], self._quat[1], self._quat[2], self._quat[3]),
                ),
                gripper=float(commands.get(name, 1.0)),
                gripper_command=float(commands.get(name, 1.0)),
            )
            for name in self.names
        }

    def encode(self, arms: dict[str, ArmCommand]) -> np.ndarray:
        arm_cmd = arms[self.names[0]]
        # Validates finite non-zero quaternion via shared pure-CPU rotation helper.
        shared_rotation(arm_cmd.pose.quaternion)
        arr = np.zeros(self.action_dim, dtype=np.float64)
        arr[:3] = np.asarray(arm_cmd.pose.position, dtype=np.float64) - np.asarray(self._pos, dtype=np.float64)
        arr[min(6, self.action_dim - 1)] = -1.0 if arm_cmd.gripper >= 0.5 else 1.0
        return arr


def _install_fake_robosuite(monkeypatch: pytest.MonkeyPatch, *, height: int = 24, width: int = 32) -> None:
    robosuite_mod = ModuleType("robosuite")
    utils_mod = ModuleType("robosuite.utils")
    cam_mod = ModuleType("robosuite.utils.camera_utils")

    def get_camera_intrinsic_matrix(_sim: Any, _name: str, h: int, w: int) -> np.ndarray:
        # Deliberately emit robosuite 1.4.0 convention (cx=W/2, cy=H/2) so LiberoAdapter shifts -0.5px.
        return np.array(
            [
                [28.0, 0.0, w / 2.0],
                [0.0, 28.0, h / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def get_camera_extrinsic_matrix(_sim: Any, _name: str) -> np.ndarray:
        return _make_extrinsic()

    def get_real_depth_map(_sim: Any, raw: np.ndarray) -> np.ndarray:
        return np.asarray(raw, dtype=np.float32)

    cam_mod.get_camera_intrinsic_matrix = get_camera_intrinsic_matrix  # type: ignore[attr-defined]
    cam_mod.get_camera_extrinsic_matrix = get_camera_extrinsic_matrix  # type: ignore[attr-defined]
    cam_mod.get_real_depth_map = get_real_depth_map  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "robosuite", robosuite_mod)
    monkeypatch.setitem(sys.modules, "robosuite.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "robosuite.utils.camera_utils", cam_mod)


def _build_libero_case(
    name: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    calibration_enabled: bool = True,
    extrinsics_enabled: bool = True,
) -> AdapterConformanceCase:
    _install_fake_robosuite(monkeypatch)
    close_counter: list[int] = []
    obs = {
        "agentview_image": _make_rgb(24, 32, seed=1),
        "robot0_eye_in_hand_image": _make_rgb(24, 32, seed=2),
        "agentview_depth": _make_depth(24, 32),
        "robot0_eye_in_hand_depth": _make_depth(24, 32),
    }

    class _FakeLiberoEnv:
        def __init__(self) -> None:
            self.sim = SimpleNamespace(
                model=SimpleNamespace(_model=object()),
                data=SimpleNamespace(_data=object(), time=0.0),
            )
            self.env = SimpleNamespace(sim=self.sim)
            self.done = False

        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            self.sim.data.time += 0.05
            return obs, 0.0, False, {}

        def check_success(self) -> bool:
            return False

        def close(self) -> None:
            close_counter.append(1)

    monkeypatch.setattr(
        "pi_rua.envs.adapters._shared.libero._create_osc_binding",
        lambda _native, _kind: _FakeOscBinding(action_dim=7),
    )
    cls = LiberoPlusAdapter if name == "libero_plus" else LiberoAdapter
    adapter = cls(
        _FakeLiberoEnv(),
        obs,
        episode_id=f"ep-{name}",
        instruction="Pick up the mug",
        metadata={"benchmark": name, "suite": "libero_spatial", "task_id": 0, "init_state_index": 0},
        max_steps=20,
        depth_enabled=False,
        calibration_enabled=calibration_enabled,
        extrinsics_enabled=extrinsics_enabled,
        convention="opencv",
    )
    valid_cmd = PoseCommand(
        arms={"arm": ArmCommand(pose=Pose(position=(0.25, 0.0, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=0.5)},
    )
    bad_cmds: list[tuple[ActionCommand, str]] = [
        (
            PoseCommand(
                arms={"wrong": ArmCommand(pose=Pose(position=(0.2, 0.0, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
            ),
            "pose",
        ),
        (PoseCommand(arms={"arm": ArmCommand(pose=_zero_quat_pose(), gripper=0.5)}), "pose"),
        (JointCommand(arms={"arm": JointTarget(joints=[0.0] * 7, gripper=1.0)}), "joints"),
    ]
    return AdapterConformanceCase(
        name=name,
        adapter=adapter,
        valid_command=valid_cmd,
        valid_mode="pose",
        bad_commands=bad_cmds,
        step_fn=lambda a, cmd: a.step_pose(cmd),
        calibrated=bool(calibration_enabled and extrinsics_enabled),
        close_counter=close_counter,
    )


def _build_robocasa_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    calibration_enabled: bool = True,
    extrinsics_enabled: bool = True,
) -> AdapterConformanceCase:
    close_counter: list[int] = []
    cam_close_counter: list[int] = []

    class _FakeRoboCasaEnv:
        action_dim = 12

        def __init__(self) -> None:
            self.sim = SimpleNamespace(
                model=SimpleNamespace(_model=object()),
                data=SimpleNamespace(_data=object(), time=0.0),
            )

        def get_ep_meta(self) -> dict[str, Any]:
            return {"lang": "Open the microwave"}

        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            self.sim.data.time += 0.05
            return {}, 0.0, False, {}

        def _check_success(self) -> bool:
            return False

        def close(self) -> None:
            close_counter.append(1)

    class _FakeCameraCapture:
        def __init__(self, names: dict[str, str], *, depth_enabled: bool) -> None:
            self.cameras = dict(names)
            self.depth_enabled = depth_enabled

        def capture(self, names: list[str]) -> dict[str, CameraFrame]:
            return {
                n: _make_calibrated_frame(depth_enabled=self.depth_enabled, source="mujoco_camera")
                for n in names
            }

        def close(self) -> None:
            cam_close_counter.append(1)

    monkeypatch.setattr(
        "pi_rua.envs.adapters.robocasa.adapter._create_osc_binding",
        lambda _native, fixed_orientation=False: _FakeOscBinding(action_dim=12),
    )
    monkeypatch.setattr(
        "pi_rua.envs.adapters.robocasa.adapter._create_camera_capture",
        lambda _m, _d, cams, depth_enabled=False, size=320, scene_option=None: _FakeCameraCapture(
            cams, depth_enabled=depth_enabled
        ),
    )
    adapter = RoboCasaAdapter(
        _FakeRoboCasaEnv(),
        episode_id="ep-robocasa",
        instruction="Open the microwave",
        metadata={"benchmark": "robocasa", "task_id": "OpenSingleDoor"},
        max_steps=20,
        depth_enabled=False,
        calibration_enabled=calibration_enabled,
        extrinsics_enabled=extrinsics_enabled,
        finish_settle_steps=0,
    )
    valid_cmd = PoseCommand(
        arms={"arm": ArmCommand(pose=Pose(position=(0.25, 0.0, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=0.5)},
    )
    bad_cmds: list[tuple[ActionCommand, str]] = [
        (
            PoseCommand(
                arms={"wrong": ArmCommand(pose=Pose(position=(0.2, 0.0, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
            ),
            "pose",
        ),
        (PoseCommand(arms={"arm": ArmCommand(pose=_zero_quat_pose(), gripper=0.5)}), "pose"),
        (NativeCommand(values=[0.0] * 12), "native"),
    ]
    return AdapterConformanceCase(
        name="robocasa",
        adapter=adapter,
        valid_command=valid_cmd,
        valid_mode="pose",
        bad_commands=bad_cmds,
        step_fn=lambda a, cmd: a.step_pose(cmd),
        calibrated=bool(calibration_enabled and extrinsics_enabled),
        close_counter=close_counter,
    )


def _build_calvin_case() -> AdapterConformanceCase:
    close_counter: list[int] = []
    ext = _make_extrinsic()
    view_mat = _opengl_view_from_extrinsic(ext)
    proj_static = _opengl_projection(50.0, 32, 24)
    proj_gripper = _opengl_projection(60.0, 24, 24)

    class _FakeCalvinCamera:
        def __init__(self, name: str, proj: np.ndarray, view: np.ndarray) -> None:
            self.name = name
            # PyBullet stores column-major flat 16-element matrices.
            self.projectionMatrix = proj.T.reshape(16).tolist()
            self.viewMatrix = view.T.reshape(16).tolist()

    class _FakeCalvinEnv:
        def __init__(self) -> None:
            self.cameras = [
                _FakeCalvinCamera("static", proj_static, view_mat),
                _FakeCalvinCamera("gripper", proj_gripper, view_mat),
            ]
            self.robot_obs = np.array(
                [0.2, 0.0, 0.4, 0.0, 0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                dtype=np.float64,
            )

        def get_obs(self) -> dict[str, Any]:
            return {
                "rgb_obs": {
                    "rgb_static": _make_rgb(24, 32, seed=11),
                    "rgb_gripper": _make_rgb(24, 24, seed=12),
                },
                "depth_obs": {
                    "depth_static": _make_depth(24, 32),
                    "depth_gripper": _make_depth(24, 24),
                },
                "robot_obs": self.robot_obs.copy(),
            }

        def get_info(self) -> dict[str, Any]:
            return {"robot_info": {}, "scene_info": {"step": 0}}

        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            return self.get_obs(), 0.0, False, self.get_info()

        def close(self) -> None:
            close_counter.append(1)

    class _FakeOracle:
        def get_task_info_for_set(self, _start: Any, _cur: Any, _tasks: set[str]) -> set[str]:
            return set()

    adapter = SequentialChainEpisode(
        _FakeCalvinEnv(),
        _FakeOracle(),
        [{"task_id": "open_drawer", "instruction": "Open the drawer"}],
        episode_id="ep-calvin",
        metadata={"benchmark": "calvin", "split": "D->D"},
        subtask_max_steps=20,
        depth_enabled=True,
        camera_sizes={"rgb_static": (24, 32), "rgb_gripper": (24, 24)},
    )
    valid_cmd = PoseCommand(
        arms={"arm": ArmCommand(pose=Pose(position=(0.22, 0.0, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)},
    )
    bad_cmds: list[tuple[ActionCommand, str]] = [
        (
            PoseCommand(
                arms={"wrong": ArmCommand(pose=Pose(position=(0.2, 0.0, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
            ),
            "pose",
        ),
        (PoseCommand(arms={"arm": ArmCommand(pose=_zero_quat_pose(), gripper=1.0)}), "pose"),
        (JointCommand(arms={"arm": JointTarget(joints=[0.0] * 7, gripper=1.0)}), "joints"),
    ]
    return AdapterConformanceCase(
        name="calvin",
        adapter=adapter,
        valid_command=valid_cmd,
        valid_mode="pose",
        bad_commands=bad_cmds,
        step_fn=lambda a, cmd: a.step_pose(cmd),
        calibrated=True,
        close_counter=close_counter,
    )


def _build_habitat_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AdapterConformanceCase:
    close_counter: list[int] = []
    scene_file = tmp_path / "scene.glb"
    scene_file.write_bytes(b"glb")
    scene_file.with_suffix(".navmesh").write_bytes(b"navmesh")

    @dataclass(frozen=True)
    class _FakeBody:
        depth: Any = None

    episode_obj = SimpleNamespace(
        episode_id="ep_001",
        instruction="Walk down the hallway and stop at the door.",
        scene=SimpleNamespace(scene_file=str(scene_file)),
        gt_path=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )

    class _FakeHabitatEnv:
        metadata = {"render_fps": 10.0}

        def __init__(self, _episodes: Any, **_kwargs: Any) -> None:
            self._steps = 0

        def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
            return {"rgb": _make_rgb(24, 32, seed=21)}, {
                "distance_to_goal": 2.5,
                "success": 0.0,
                "spl": 0.0,
                "oracle_success": 0.0,
                "path_length": 0.0,
                "geodesic_distance": 2.5,
                "agent_position": [0.0, 0.0, 0.0],
                "agent_rotation": [1.0, 0.0, 0.0, 0.0],
            }

        def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            self._steps += 1
            terminated = action == 0
            return (
                {"rgb": _make_rgb(24, 32, seed=21 + self._steps)},
                0.0,
                terminated,
                False,
                {
                    "distance_to_goal": 2.0,
                    "success": 1.0 if terminated else 0.0,
                    "spl": 0.8 if terminated else 0.0,
                    "oracle_success": 1.0 if terminated else 0.0,
                    "path_length": 0.25 * self._steps,
                    "geodesic_distance": 2.5,
                    "agent_position": [0.25 * self._steps, 0.0, 0.0],
                    "agent_rotation": [1.0, 0.0, 0.0, 0.0],
                },
            )

        def close(self) -> None:
            close_counter.append(1)

    class _FakeSpec:
        body = _FakeBody()
        dtg_policy = "fast"

        def episodes(self, _split: str, *, scene_root: Any = None) -> list[Any]:
            return [episode_obj]

        def metrics(self, env: Any) -> Any:
            return env

    root_mod = ModuleType("embodiedscore_envs")
    bench_mod = ModuleType("embodiedscore_envs.benchmarks")
    env_pkg = ModuleType("embodiedscore_envs.benchmarks.env")
    hab_mod = ModuleType("embodiedscore_envs.benchmarks.env.habitat_env")
    presets_pkg = ModuleType("embodiedscore_envs.benchmarks.presets")
    actions_mod = ModuleType("embodiedscore_envs.benchmarks.presets.actions")
    bench_mod.benchmark = lambda _name: _FakeSpec()  # type: ignore[attr-defined]
    hab_mod.HabitatEnv = _FakeHabitatEnv  # type: ignore[attr-defined]
    actions_mod.NAV = ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT")  # type: ignore[attr-defined]
    for mod_name, mod in (
        ("embodiedscore_envs", root_mod),
        ("embodiedscore_envs.benchmarks", bench_mod),
        ("embodiedscore_envs.benchmarks.env", env_pkg),
        ("embodiedscore_envs.benchmarks.env.habitat_env", hab_mod),
        ("embodiedscore_envs.benchmarks.presets", presets_pkg),
        ("embodiedscore_envs.benchmarks.presets.actions", actions_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    args = SimpleNamespace(
        split="val_unseen",
        scene_root=str(tmp_path),
        task="ep_001",
        max_steps=20,
        seed=0,
        run_id="ep-habitat",
    )
    adapter = HabitatAdapter(args)
    valid_cmd = NativeCommand(values=[1])
    bad_cmds: list[tuple[ActionCommand, str]] = [
        (NativeCommand(values=[99]), "native"),
        (NativeCommand(values=[1, 2]), "native"),
        (
            PoseCommand(
                arms={"arm": ArmCommand(pose=Pose(position=(0.0, 0.0, 0.0), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
            ),
            "pose",
        ),
    ]
    return AdapterConformanceCase(
        name="habitat",
        adapter=adapter,
        valid_command=valid_cmd,
        valid_mode="native",
        bad_commands=bad_cmds,
        step_fn=lambda a, cmd: a.step_native(cmd),
        calibrated=False,
        close_counter=close_counter,
    )


def _build_robotwin_case() -> AdapterConformanceCase:
    close_counter: list[int] = []

    class _FakeJoint:
        def __init__(self, name: str, jtype: str = "revolute", limits: tuple[float, float] = (-2.0, 2.0)) -> None:
            self._name = name
            self._type = jtype
            self._limits = np.array([[limits[0], limits[1]]], dtype=np.float64)

        def get_name(self) -> str:
            return self._name

        def get_type(self) -> str:
            return self._type

        def get_limits(self) -> np.ndarray:
            return self._limits

    class _FakeEntity:
        def __init__(self, side: str) -> None:
            self.arm_joints = [_FakeJoint(f"{side}_j{i}") for i in range(6)]
            self.grip_joint = _FakeJoint(f"{side}_grip", jtype="prismatic", limits=(0.0, 0.045))
            self._joints = [*self.arm_joints, self.grip_joint]
            self._qpos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.045], dtype=np.float64)

        def get_active_joints(self) -> list[_FakeJoint]:
            return self._joints

        def get_qpos(self) -> np.ndarray:
            return self._qpos.copy()

    class _FakeRobot:
        def __init__(self) -> None:
            self.left_entity = _FakeEntity("left")
            self.right_entity = _FakeEntity("right")
            self.left_arm_joints = self.left_entity.arm_joints
            self.right_arm_joints = self.right_entity.arm_joints
            self.left_gripper = [(self.left_entity.grip_joint, 1.0, 0.0)]
            self.right_gripper = [(self.right_entity.grip_joint, 1.0, 0.0)]
            self.left_gripper_scale = (0.0, 0.045)
            self.right_gripper_scale = (0.0, 0.045)

        def get_left_tcp_pose(self) -> list[float]:
            return [-0.2, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]

        def get_right_tcp_pose(self) -> list[float]:
            return [0.2, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]

        def get_left_gripper_val(self) -> float:
            return 1.0

        def get_right_gripper_val(self) -> float:
            return 1.0

    world_to_optical = np.linalg.inv(_make_extrinsic())[:3, :]

    class _FakeRoboTwinEnv:
        def __init__(self) -> None:
            self.robot = _FakeRobot()
            self.take_action_cnt = 0
            self.step_lim = 20
            self.eval_success = False

        def get_obs(self) -> dict[str, Any]:
            obs_cams = {}
            for idx, cam in enumerate(("head_camera", "left_camera", "right_camera")):
                obs_cams[cam] = {
                    "rgb": _make_rgb(24, 32, seed=30 + idx),
                    "depth": _make_depth(24, 32, value=1200.0),  # millimetres
                    "intrinsic_cv": _make_intrinsic(32, 24),
                    "extrinsic_cv": world_to_optical.copy(),
                }
            return {"observation": obs_cams}

        def take_action(self, action: Any, *, action_type: str = "ee") -> None:
            self.take_action_cnt += 1

        def close_env(self) -> None:
            close_counter.append(1)

    adapter = RoboTwinAdapter(
        _FakeRoboTwinEnv(),
        episode_id="ep-robotwin",
        instruction="Stack the two blocks",
        metadata={"benchmark": "robotwin", "task": "stack_blocks_two"},
        depth_enabled=True,
    )
    valid_cmd = PoseCommand(
        arms={
            "left": ArmCommand(pose=Pose(position=(-0.2, 0.0, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0),
            "right": ArmCommand(pose=Pose(position=(0.2, 0.0, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0),
        }
    )
    bad_cmds: list[tuple[ActionCommand, str]] = [
        (
            PoseCommand(
                arms={"left": ArmCommand(pose=Pose(position=(-0.2, 0.0, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
            ),
            "pose",
        ),
        (
            PoseCommand(
                arms={
                    "left": ArmCommand(pose=_zero_quat_pose(), gripper=1.0),
                    "right": ArmCommand(pose=Pose(position=(0.2, 0.0, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0),
                }
            ),
            "pose",
        ),
        (NativeCommand(values=[0.0]), "native"),
    ]
    return AdapterConformanceCase(
        name="robotwin",
        adapter=adapter,
        valid_command=valid_cmd,
        valid_mode="pose",
        bad_commands=bad_cmds,
        step_fn=lambda a, cmd: a.step_pose(cmd),
        calibrated=True,
        close_counter=close_counter,
    )


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64)

    def __getitem__(self, key: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[key])

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr.copy()


class _FakeRoboDojoRobot:
    def __init__(self, side: str, urdf_path: Path) -> None:
        self.type = "target"
        self.robot_name = "x5"
        self.arm_name = f"{side}_arm"
        self.gripper_name = f"{side}_gripper"
        self.arm_joints_name = [f"{side}_j{i}" for i in range(6)]
        self.arm_joint_indices = list(range(6))
        self.gripper_joint_indices = [6, 7]
        self.gripper_scale = 1.0
        self.gripper_move = {"mimic": 1.0, "sign": 1.0}
        self.urdf_path = str(urdf_path)
        self.entity_origin_pose = np.eye(4, dtype=np.float64)
        self.q = np.zeros(6, dtype=np.float64)
        self.grip_val = 0.044


class _FakeRoboDojoRobotKey:
    def __init__(self) -> None:
        limits = np.zeros((1, 8, 2), dtype=np.float64)
        limits[0, :6, 0] = -2.5
        limits[0, :6, 1] = 2.5
        limits[0, 6:, 0] = 0.0
        limits[0, 6:, 1] = 0.044
        self.data = SimpleNamespace(
            joint_pos_limits=_FakeTensor(limits),
            soft_joint_pos_limits=_FakeTensor(limits),
        )


class _FakeRoboDojoRobotManager:
    def __init__(self, urdf_path: Path) -> None:
        self.robot_list = [_FakeRoboDojoRobot("left", urdf_path), _FakeRoboDojoRobot("right", urdf_path)]
        self.robot_key = [_FakeRoboDojoRobotKey(), _FakeRoboDojoRobotKey()]

    def process_name(self, name: str) -> str:
        return name

    def get_real_endpose(self, robot: _FakeRoboDojoRobot, *, is_relative: bool = True) -> np.ndarray:
        x = -0.2 if robot.arm_name.startswith("left") else 0.2
        return np.array([[x, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    def get_end_effector_real_val(self, robot: _FakeRoboDojoRobot) -> np.ndarray:
        return np.array([[robot.grip_val]], dtype=np.float64)

    def get_link_pose(
        self, robot: _FakeRoboDojoRobot, _link: str, *, env_idx_list: list[int], is_relative: bool = True
    ) -> np.ndarray:
        return np.array([[0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    def get_joint(self, robot: _FakeRoboDojoRobot) -> np.ndarray:
        return np.array([robot.q], dtype=np.float64)


class _FakeRoboDojoEnv:
    def __init__(self, urdf_path: Path, close_counter: list[int]) -> None:
        self._close_counter = close_counter
        self.dt = 1.0 / 50.0  # physics_per_tick = 2 -> 25 Hz
        self.step_lim = 20
        self.robot_manager = _FakeRoboDojoRobotManager(urdf_path)
        self.seed_manager = SimpleNamespace(seed_info={})
        self.take_action_cnt = [0]
        self.end_flag = [False]
        self.success = [False]
        self.reward_manager = SimpleNamespace(
            get_score=lambda: [0.0],
            get_reward=lambda final_check=False: [0.0],
        )

    def reset(self, *, seed: list[int]) -> None:
        return None

    def run_reward(self) -> None:
        return None

    def get_score(self) -> list[float]:
        return [0.0]

    def get_obs(self) -> dict[str, Any]:
        return {
            "instruction": "Move the cup to the tray",
            "state": {"left_ee_joint_state": [1.0], "right_ee_joint_state": [1.0]},
        }

    def get_obs_batch(self, *, env_idx_list: list[int], last_frame: bool = True) -> list[dict[str, Any]]:
        return [
            {
                "vision": {
                    "cam_head": {"color": _make_rgb(24, 32, seed=41)},
                    "cam_left_wrist": {"color": _make_rgb(24, 32, seed=42)},
                    "cam_right_wrist": {"color": _make_rgb(24, 32, seed=43)},
                }
            }
        ]

    def take_action(self, action: dict[str, Any]) -> None:
        self.take_action_cnt[0] += 1
        for r in self.robot_manager.robot_list:
            if r.arm_name in action:
                r.q = np.asarray(action[r.arm_name], dtype=np.float64)

    def save_video(self, _slot: int, _path: str, _reason: str) -> None:
        return None

    def close(self) -> None:
        self._close_counter.append(1)


class _FakeRoboDojoFk:
    def check(self) -> None:
        return None

    def root(self, _name: str) -> np.ndarray:
        return np.eye(4, dtype=np.float64)


class _FakeRoboDojoGripperGeom:
    model = {"kind": "x5_v1"}
    summary = {"max_opening_m": 0.088}

    def target_opening(self, target: float) -> float:
        return float(target) * 0.088

    def measure(self, _bodies: Any) -> float:
        return 0.088


class _FakeRoboDojoSolver:
    def release(self) -> None:
        return None


def _fake_robodojo_capture_geometry(
    _env: Any,
    *,
    slot: int,
    cameras: list[str],
    depth_enabled: bool = True,
    calibration_enabled: bool = True,
    native_call: Any = None,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for idx, cam in enumerate(cameras):
        out[cam] = {
            "rgb": _make_rgb(24, 32, seed=50 + idx),
            "depth": _make_depth(24, 32) if depth_enabled else None,
            "intrinsic": _make_intrinsic(32, 24) if calibration_enabled else None,
            "extrinsic": _make_extrinsic() if calibration_enabled else None,
            "calibration": {
                "status": "calibrated" if calibration_enabled else "disabled",
                "pixel_coordinates": PIXEL_COORDINATES_INTEGER_CENTERS,
                "source": "isaac_replicator",
            },
        }
    return out


def _build_robodojo_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AdapterConformanceCase:
    close_counter: list[int] = []
    layout_path = tmp_path / "layout.json"
    layout_bytes = json.dumps({"scene": "test"}).encode("utf-8")
    layout_path.write_bytes(layout_bytes)
    layout_sha = hashlib.sha256(layout_bytes).hexdigest()

    monkeypatch.setattr(
        "pi_rua.envs.adapters.robodojo.environment.adapter.DualKinematics",
        lambda _env, slot=0: _FakeRoboDojoFk(),
    )
    monkeypatch.setattr(
        RoboDojoAdapter,
        "_initialize_robot_geometry",
        lambda self: setattr(
            self,
            "gripper_geometry",
            {"left": _FakeRoboDojoGripperGeom(), "right": _FakeRoboDojoGripperGeom()},
        ),
    )
    monkeypatch.setattr(
        "pi_rua.envs.adapters.robodojo.environment.adapter.capture_geometry",
        _fake_robodojo_capture_geometry,
    )
    env = _FakeRoboDojoEnv(tmp_path / "X5A.urdf", close_counter)
    adapter = RoboDojoAdapter(
        env,
        output=tmp_path / "out",
        layout=layout_path,
        layout_sha256=layout_sha,
        episode_id="ep-robodojo",
        native_call=lambda e, fn, **_kw: fn(e),
        solver_factory=lambda _e: {"left": _FakeRoboDojoSolver(), "right": _FakeRoboDojoSolver()},
    )
    adapter.start(reset=True)
    assert set(ROBODOJO_CAMERAS) == {"head", "left_wrist", "right_wrist"}
    valid_cmd = JointCommand(
        arms={
            "left": JointTarget(joints=[0.05, 0.0, 0.0, 0.0, 0.0, 0.0], gripper=1.0),
            "right": JointTarget(joints=[0.05, 0.0, 0.0, 0.0, 0.0, 0.0], gripper=1.0),
        }
    )
    bad_cmds: list[tuple[ActionCommand, str]] = [
        (JointCommand(arms={"left": JointTarget(joints=[0.0] * 6, gripper=1.0)}), "joints"),
        (
            JointCommand(
                arms={
                    "left": JointTarget(joints=[0.0] * 3, gripper=1.0),
                    "right": JointTarget(joints=[0.0] * 6, gripper=1.0),
                }
            ),
            "joints",
        ),
        (
            PoseCommand(
                arms={
                    "left": ArmCommand(pose=_zero_quat_pose(), gripper=1.0),
                    "right": ArmCommand(pose=Pose(position=(0.2, 0.0, 0.8), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0),
                }
            ),
            "pose",
        ),
        (NativeCommand(values=[0.0]), "native"),
    ]
    return AdapterConformanceCase(
        name="robodojo",
        adapter=adapter,
        valid_command=valid_cmd,
        valid_mode="joints",
        bad_commands=bad_cmds,
        step_fn=lambda a, cmd: a.step_joints(cmd),
        calibrated=True,
        capture_high_resolution=True,
        # EnvironmentService.initialize() calls low-res capture(high_resolution=False), which intentionally
        # omits calibration in RoboDojo; calibrated validation is enforced explicitly in C03 via high_resolution=True.
        use_service_validator=False,
        close_counter=close_counter,
    )


def _build_robolab_case(tmp_path: Path) -> AdapterConformanceCase:
    close_counter: list[int] = []
    # Build synthetic Replicator camera_params (row-vector perspective projection) so real _native_camera_state runs!
    proj = _opengl_projection(55.0, 32, 24)
    # Row-vector flattened projection as returned by Isaac Replicator camera_params (M_row = M_col.T).
    rep_params = {
        "cameraModel": "pinhole",
        "cameraProjection": proj.T.reshape(16).tolist(),
        "renderProductResolution": [32, 24],
    }

    class _FakeSensor:
        def __init__(self) -> None:
            self.render_product_path = "/Render/RenderProduct_cam"
            self.data = SimpleNamespace(
                output={"camera_params": rep_params},
                pos_w=np.array([[0.0, -0.8, 0.6]], dtype=np.float64),
                quat_w_opengl=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            )

    class _FakeRoboLabEnv:
        num_envs = 1
        step_dt = 1.0 / 15.0
        max_episode_length = 20
        all_terminated = False
        recorder_manager = None

        def __init__(self) -> None:
            self.episode_length_buf = np.array([0], dtype=np.int64)
            self.scene = {
                "ext_cam": _FakeSensor(),
                "wrist_cam": _FakeSensor(),
            }
            self.action_manager = SimpleNamespace(total_action_dim=8)

        def reset_eval_state(self) -> None:
            self.episode_length_buf[0] = 0

        def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
            return {
                "image_obs": {
                    "ext_cam": np.expand_dims(_make_rgb(24, 32, seed=61), axis=0),
                    "wrist_cam": np.expand_dims(_make_rgb(24, 32, seed=62), axis=0),
                }
            }, {}

        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            self.episode_length_buf[0] += 1
            return (
                {
                    "image_obs": {
                        "ext_cam": np.expand_dims(_make_rgb(24, 32, seed=63), axis=0),
                        "wrist_cam": np.expand_dims(_make_rgb(24, 32, seed=64), axis=0),
                    }
                },
                0.0,
                False,
                False,
                {},
            )

        def get_env_results(self) -> list[dict[str, Any]]:
            return [{"env_id": 0, "success": False}]

        def close(self) -> None:
            close_counter.append(1)

    class _FakeDroidGripper:
        public = {"reachable_opening_m": [0.0, 0.085]}
        commands = np.array([0.0, 1.0], dtype=np.float64)
        widths = np.array([0.085, 0.0], dtype=np.float64)

        def native_command(self, opening_m: float) -> float:
            return float(np.clip(1.0 - opening_m / 0.085, 0.0, 1.0))

    class _FakeDroidModel:
        arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        lower = np.full(7, -2.5, dtype=np.float64)
        upper = np.full(7, 2.5, dtype=np.float64)
        gripper = _FakeDroidGripper()
        public = {"model": "droid_fake"}

        def clearance(self, _q: Any, _g: Any) -> float:
            return 0.1

        def sweep_bound(self, _qa: Any, _qb: Any, _ga: Any, _gb: Any) -> float:
            return 0.001

    state_q = np.zeros(7, dtype=np.float64)

    def _robot_state() -> dict[str, Any]:
        return {
            "position": [0.3, 0.0, 0.4],
            "quaternion": [1.0, 0.0, 0.0, 0.0],
            "joints": state_q.tolist(),
            "joint_velocities": [0.0] * 7,
            "finger_joint_rad": 0.0,
            "gripper_opening_m": 0.085,
            "root_position": [0.0, 0.0, 0.0],
            "root_quaternion": [1.0, 0.0, 0.0, 0.0],
        }

    owner = SimpleNamespace(run=lambda fn: fn())
    adapter = RoboLabAdapter(
        _FakeRoboLabEnv(),
        _FakeDroidModel(),
        episode_id="ep-robolab",
        metadata={"benchmark": "robolab", "task": "droid_pick"},
        output_dir=tmp_path / "robolab_out",
        owner=owner,
        make_action=lambda row: np.asarray(row, dtype=np.float32),
        robot_state=_robot_state,
    )
    adapter.reset()
    valid_cmd = JointCommand(arms={"right": JointTarget(joints=[0.01] * 7, gripper=1.0)})
    bad_cmds: list[tuple[ActionCommand, str]] = [
        (JointCommand(arms={"left": JointTarget(joints=[0.0] * 7, gripper=1.0)}), "joints"),
        (JointCommand(arms={"right": JointTarget(joints=[0.0] * 3, gripper=1.0)}), "joints"),
        (PoseCommand(arms={"right": ArmCommand(pose=_zero_quat_pose(), gripper=1.0)}), "pose"),
        (NativeCommand(values=[0.0] * 8), "native"),
    ]
    return AdapterConformanceCase(
        name="robolab",
        adapter=adapter,
        valid_command=valid_cmd,
        valid_mode="joints",
        bad_commands=bad_cmds,
        step_fn=lambda a, cmd: a.step_joints(cmd),
        calibrated=True,
        close_counter=close_counter,
    )


def _build_robouse_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    calibration_enabled: bool = True,
    extrinsics_enabled: bool = True,
) -> AdapterConformanceCase:
    close_counter: list[int] = []

    class _FakeRoboUseEpisode:
        def __init__(self) -> None:
            self.spec = {"backend": "mujoco"}
            self.backend = SimpleNamespace(action_spec=SimpleNamespace(dim=7), pi_rua_worker=False)
            self.max_steps = 20
            self.steps = 0
            self.finished = False
            self.success_mode = "native"
            self.run_dir = tmp_path / "robouse_run"
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.result: dict[str, Any] = {"success": False, "outcome": "agent_exited"}

        def act(self, action: Any, *, repeat: int = 1) -> dict[str, Any]:
            self.steps += repeat
            return {"ok": True, "result": {"executed_steps": repeat}}

        def finish(self, outcome: str, _msg: str) -> None:
            self.finished = True
            self.result = {"success": outcome == "done", "outcome": outcome}

        def close(self) -> None:
            close_counter.append(1)

    class _FakeRoboUseCam:
        def __init__(self, _m: Any, _d: Any, views: Any, *, depth_enabled: bool, size: int, scene_option: Any = None) -> None:
            self.cameras = {name: name for name in views}
            self.depth_enabled = depth_enabled

        def capture(self, names: list[str]) -> dict[str, CameraFrame]:
            return {
                n: _make_calibrated_frame(depth_enabled=self.depth_enabled, source="mujoco_camera")
                for n in names
            }

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "pi_rua.envs.adapters.robouse.environment.adapter.create",
        lambda _backend, _kind: _FakeOscBinding(action_dim=7),
    )
    monkeypatch.setattr(
        "pi_rua.envs.adapters.robouse.environment.adapter.resolve_cameras",
        lambda _backend, _kind, _model, cameras: {name: name for name in cameras},
    )
    monkeypatch.setattr(
        "pi_rua.envs.adapters.robouse.environment.adapter.CameraCapture",
        _FakeRoboUseCam,
    )
    adapter = RoboUseAdapter(
        _FakeRoboUseEpisode(),
        episode_id="ep-robouse",
        cameras=["front", "wrist"],
        depth_enabled=False,
        calibration_enabled=calibration_enabled,
        extrinsics_enabled=extrinsics_enabled,
    )
    valid_cmd = PoseCommand(
        arms={"arm": ArmCommand(pose=Pose(position=(0.25, 0.0, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=0.5)},
    )
    bad_cmds: list[tuple[ActionCommand, str]] = [
        (
            PoseCommand(
                arms={"wrong": ArmCommand(pose=Pose(position=(0.2, 0.0, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0)}
            ),
            "pose",
        ),
        (PoseCommand(arms={"arm": ArmCommand(pose=_zero_quat_pose(), gripper=0.5)}), "pose"),
        (JointCommand(arms={"arm": JointTarget(joints=[0.0] * 7, gripper=1.0)}), "joints"),
    ]
    return AdapterConformanceCase(
        name="robouse",
        adapter=adapter,
        valid_command=valid_cmd,
        valid_mode="pose",
        bad_commands=bad_cmds,
        step_fn=lambda a, cmd: a.step_pose(cmd),
        calibrated=bool(calibration_enabled and extrinsics_enabled),
        close_counter=close_counter,
    )


def _make_case(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AdapterConformanceCase:
    if name in ("libero", "libero_plus", "libero_pro"):
        return _build_libero_case(name, monkeypatch)
    if name == "robocasa":
        return _build_robocasa_case(monkeypatch)
    if name == "calvin":
        return _build_calvin_case()
    if name == "habitat":
        return _build_habitat_case(monkeypatch, tmp_path)
    if name == "robotwin":
        return _build_robotwin_case()
    if name == "robodojo":
        return _build_robodojo_case(monkeypatch, tmp_path)
    if name == "robolab":
        return _build_robolab_case(tmp_path)
    if name == "robouse":
        return _build_robouse_case(monkeypatch, tmp_path)
    raise AssertionError(f"Unknown adapter: {name}")


@pytest.fixture(params=ALL_ADAPTERS)
def adapter_case(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> AdapterConformanceCase:
    case = _make_case(str(request.param), monkeypatch, tmp_path)
    yield case
    case.adapter.close()


# ---------------------------------------------------------------------------
# C01 - C10: Mandatory Per-Adapter Conformance Suite (all 10 adapters)
# ---------------------------------------------------------------------------


def test_c01_protocol_surface(adapter_case: AdapterConformanceCase) -> None:
    adapter = adapter_case.adapter
    assert isinstance(adapter.description, EnvironmentDescription)
    for method in (
        "read_state",
        "capture",
        "validate_commands",
        "step_pose",
        "step_joints",
        "step_native",
        "preview_joints",
        "finish",
        "close",
    ):
        assert callable(getattr(adapter, method, None)), f"{adapter_case.name} missing method {method}"


def test_c02_initial_read_state(adapter_case: AdapterConformanceCase) -> None:
    state = adapter_case.adapter.read_state()
    assert isinstance(state, EnvironmentState)
    assert state.state_version == 0
    assert state.native_steps == 0
    assert state.ended is False
    expected_arms = {arm.name for arm in adapter_case.adapter.description.arms}
    assert set(state.arms) == expected_arms


def test_c03_capture_and_calibration_contract(adapter_case: AdapterConformanceCase) -> None:
    adapter = adapter_case.adapter
    obs = adapter.capture(high_resolution=adapter_case.capture_high_resolution)
    assert isinstance(obs, CapturedObservation)
    expected_cams = [cam.name for cam in adapter.description.cameras]
    assert set(obs.cameras) == set(expected_cams)

    validator = FrameContractValidator(strict_image_size_check=False, require_extrinsics=True)
    validator.validate(obs, cameras=adapter.description.cameras)

    for cam_desc in adapter.description.cameras:
        frame = obs.cameras[cam_desc.name]
        assert frame.rgb.dtype == np.uint8
        assert frame.rgb.ndim == 3 and frame.rgb.shape[2] == 3
        if cam_desc.has_calibration:
            assert frame.intrinsic_K is not None
            assert frame.T_world_from_optical is not None
            assert isinstance(frame.calibration, Mapping)
            assert frame.calibration.get("pixel_coordinates") == PIXEL_COORDINATES_INTEGER_CENTERS
        else:
            assert frame.intrinsic_K is None
            assert frame.T_world_from_optical is None


def test_c03_calibration_disabled_no_leak_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ensure calibration_enabled=False emits zero K/T matrices and leak guard blocks violations."""
    disabled_cases = [
        _build_libero_case("libero", monkeypatch, calibration_enabled=False, extrinsics_enabled=False),
        _build_robocasa_case(monkeypatch, calibration_enabled=False, extrinsics_enabled=False),
        _build_robouse_case(monkeypatch, tmp_path, calibration_enabled=False, extrinsics_enabled=False),
    ]
    validator = FrameContractValidator(strict_image_size_check=False, require_extrinsics=True)
    for case in disabled_cases:
        obs = case.adapter.capture()
        validator.validate(obs, cameras=case.adapter.description.cameras)
        for cam in case.adapter.description.cameras:
            assert cam.has_calibration is False
            frame = obs.cameras[cam.name]
            assert frame.intrinsic_K is None
            assert frame.T_world_from_optical is None
        case.adapter.close()

    # Leak guard must reject non-None K or T when has_calibration=False unless status == intrinsics_only.
    cam_no_cal = CameraDescription(name="front", role="scene", has_depth=False, has_calibration=False)
    leaked_k_obs = CapturedObservation(
        episode_id="ep-leak",
        state_version=0,
        captured_at=time.time(),
        state={},
        cameras={"front": CameraFrame(_make_rgb(), None, _make_intrinsic(), None, {"status": "disabled"})},
    )
    with pytest.raises(ValueError, match="leaked calibration"):
        validator.validate(leaked_k_obs, cameras=[cam_no_cal])

    leaked_t_obs = CapturedObservation(
        episode_id="ep-leak",
        state_version=0,
        captured_at=time.time(),
        state={},
        cameras={
            "front": CameraFrame(
                _make_rgb(), None, _make_intrinsic(), _make_extrinsic(), {"status": "intrinsics_only"}
            )
        },
    )
    with pytest.raises(ValueError, match="leaked calibration"):
        validator.validate(leaked_t_obs, cameras=[cam_no_cal])


def test_c04_camera_validation(adapter_case: AdapterConformanceCase) -> None:
    adapter = adapter_case.adapter
    first_cam = adapter.description.cameras[0].name
    with pytest.raises(RequestRejected):
        adapter.capture(["__nonexistent_camera__"])
    with pytest.raises(RequestRejected):
        adapter.capture([])
    with pytest.raises(RequestRejected):
        adapter.capture([first_cam, first_cam])


def test_c05_command_validation_rejects_bad_inputs(adapter_case: AdapterConformanceCase) -> None:
    adapter = adapter_case.adapter
    adapter.validate_commands([adapter_case.valid_command], adapter_case.valid_mode)
    for bad_cmd, mode in adapter_case.bad_commands:
        with pytest.raises(RequestRejected):
            adapter.validate_commands([bad_cmd], mode)


def test_c06_step_advances_state_version_and_native_steps(adapter_case: AdapterConformanceCase) -> None:
    receipt = adapter_case.step_fn(adapter_case.adapter, adapter_case.valid_command)
    assert isinstance(receipt, StepReceipt)
    assert receipt.accepted is True
    assert receipt.state.state_version == 1
    assert receipt.state.native_steps == 1
    after = adapter_case.adapter.read_state()
    assert after.state_version == 1
    assert after.native_steps == 1


def test_c07_stale_state_version_rejected_by_service(
    adapter_case: AdapterConformanceCase,
    tmp_path: Path,
) -> None:
    adapter = adapter_case.adapter
    info = EpisodeInfo(
        episode_id=f"svc-{adapter_case.name}",
        task="Test instruction",
        integration=adapter_case.name,
        environment=adapter.description,
    )
    artifacts = ArtifactStore(tmp_path / f"artifacts_c07_{adapter_case.name}")
    validator = (
        FrameContractValidator(strict_image_size_check=False, require_extrinsics=True)
        if adapter_case.use_service_validator
        else None
    )
    service = EnvironmentService(adapter, info, artifacts, validator=validator)
    try:
        service.initialize()
        identity = RequestIdentity(episode_id=info.episode_id, request_id="req-stale", sequence=1)
        stale_req = StepRequest(expected_state_version=999, command=adapter_case.valid_command)
        with pytest.raises(RequestRejected, match="Stale"):
            service.step(identity, stale_req)
        assert adapter.read_state().state_version == 0
    finally:
        service.close()


def test_c08_finish_idempotent_and_blocks_post_finish_step(adapter_case: AdapterConformanceCase) -> None:
    adapter = adapter_case.adapter
    first = adapter.finish("completed", "success")
    second = adapter.finish("different_reason", "failure")
    assert isinstance(first, dict)
    assert first == second
    with pytest.raises(RequestRejected):
        adapter_case.step_fn(adapter, adapter_case.valid_command)


def test_c09_close_is_idempotent(adapter_case: AdapterConformanceCase) -> None:
    adapter = adapter_case.adapter
    adapter.close()
    adapter.close()
    assert len(adapter_case.close_counter) <= 1


def test_c10_environment_service_full_roundtrip(
    adapter_case: AdapterConformanceCase,
    tmp_path: Path,
) -> None:
    adapter = adapter_case.adapter
    info = EpisodeInfo(
        episode_id=f"roundtrip-{adapter_case.name}",
        task="Complete the task",
        integration=adapter_case.name,
        environment=adapter.description,
    )
    artifacts = ArtifactStore(tmp_path / f"artifacts_c10_{adapter_case.name}")
    validator = (
        FrameContractValidator(strict_image_size_check=False, require_extrinsics=True)
        if adapter_case.use_service_validator
        else None
    )
    service = EnvironmentService(adapter, info, artifacts, validator=validator)
    try:
        init_snap = service.initialize()
        assert init_snap["state_version"] == 0
        ep_info = service.info()
        assert ep_info.episode_id == info.episode_id
        assert ep_info.lifecycle == "active"

        cap = service.capture(
            RequestIdentity(episode_id=info.episode_id, request_id="req-cap", sequence=1),
            CaptureRequest(),
        )
        assert cap["state_version"] == 0

        step_res = service.step(
            RequestIdentity(episode_id=info.episode_id, request_id="req-step", sequence=2),
            StepRequest(expected_state_version=0, command=adapter_case.valid_command),
        )
        assert step_res["execution_status"] == "completed"
        assert step_res["state_after"]["state_version"] == 1

        fin_res = service.finish(
            RequestIdentity(episode_id=info.episode_id, request_id="req-fin", sequence=3),
            FinishRequest(reason="done", status="success"),
        )
        assert "outcome" in fin_res
        assert service.info().lifecycle == "finished"
    finally:
        service.close()


# ---------------------------------------------------------------------------
# C11: Deployment Registry, Global Port Uniqueness & Zero Cross-Adapter Imports
# ---------------------------------------------------------------------------


def test_c11_global_ports_registry_and_zero_cross_adapter_imports() -> None:
    # 1. Zero port collisions in global DEFAULT_PORTS map.
    port_values = list(DEFAULT_PORTS.values())
    assert len(port_values) == len(set(port_values)), f"Duplicate ports in DEFAULT_PORTS: {DEFAULT_PORTS}"
    assert DEFAULT_PORTS["robolab"] == 18770
    assert DEFAULT_PORTS["perception_sam3"] == 18762

    # 2. discover_recipes() produces unique aliases, includes robolab, and omits retired robouse profiles.
    recipes = discover_recipes()
    assert "robolab" in recipes
    assert recipes["robolab"].integration == "robolab"
    assert "robouse_libero" not in recipes
    assert "robouse_robocasa" not in recipes
    assert all(spec.integration in DEFAULT_PORTS for spec in recipes.values())

    # 3. robouse.deployment explicitly rejects retired libero / robocasa profiles everywhere.
    for retired in ("libero", "robocasa"):
        args = SimpleNamespace(runtime_profile=retired, command="setup")
        with pytest.raises(ValueError, match="retired"):
            robouse_deployment.recipe(args)
        with pytest.raises(ValueError, match="retired"):
            robouse_deployment.validate(args)
        with pytest.raises(ValueError, match="retired"):
            robouse_deployment.doctor_task(SimpleNamespace(data={"profile": retired}))

    # 4. AST check: zero cross-adapter imports across all 10 adapter packages (shared code lives under _shared/).
    for pkg in ALL_ADAPTERS:
        forbidden = {other for other in ALL_ADAPTERS if other != pkg}
        for py_file in (ADAPTERS_ROOT / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        if len(parts) >= 4 and parts[:3] == ["pi_rua", "envs", "adapters"]:
                            assert parts[3] not in forbidden, (
                                f"{py_file} cross-imports sibling {parts[3]}: {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    parts = node.module.split(".")
                    if len(parts) >= 4 and parts[:3] == ["pi_rua", "envs", "adapters"]:
                        assert parts[3] not in forbidden, (
                            f"{py_file} cross-imports sibling {parts[3]}: {node.module}"
                        )


# ---------------------------------------------------------------------------
# C12: Numerical -0.5px Pixel-Center & Resizing Invariants (< 1e-12)
# ---------------------------------------------------------------------------


def test_c12_pixel_center_and_scaling_invariants() -> None:
    # 1. CALVIN OpenGL projection/view -> integer_pixel_centers (< 1e-12).
    w, h = 200, 150
    proj = _opengl_projection(50.0, w, h)
    ext = _make_extrinsic()
    view = _opengl_view_from_extrinsic(ext)
    k_calvin, t_calvin = pybullet_to_opencv_calibration(
        view.T.reshape(16).tolist(),
        proj.T.reshape(16).tolist(),
        width=w,
        height=h,
    )
    assert np.allclose(t_calvin, ext, atol=1e-12)

    # Project arbitrary 3D world point through both OpenGL clip-space and K @ T^-1.
    p_world = np.array([0.13, 0.27, 0.72, 1.0], dtype=np.float64)
    clip = proj @ view @ p_world
    ndc = clip[:3] / clip[3]
    u_gl = (ndc[0] + 1.0) * 0.5 * w - 0.5
    v_gl = (1.0 - ndc[1]) * 0.5 * h - 0.5

    p_opt = np.linalg.inv(t_calvin) @ p_world
    uvw = k_calvin @ p_opt[:3]
    u_pinhole = uvw[0] / uvw[2]
    v_pinhole = uvw[1] / uvw[2]
    assert abs(u_pinhole - u_gl) < 1e-12
    assert abs(v_pinhole - v_gl) < 1e-12

    # 2. Replicator / Isaac projection -> integer_pixel_centers (< 1e-12).
    rep_params = {
        "cameraModel": "pinhole",
        "cameraProjection": proj.T.reshape(16).tolist(),
        "renderProductResolution": [w, h],
    }
    k_rep = intrinsic_from_replicator_projection(rep_params, (h, w))
    meta_rep = replicator_projection_metadata(rep_params, "/Render/Product")
    assert meta_rep["pixel_coordinates"] == PIXEL_COORDINATES_INTEGER_CENTERS
    assert np.allclose(k_rep, k_calvin, atol=1e-12)

    # 3. MuJoCo optical_calibration on the exact same symmetric frustum and pose -> matches to < 1e-12.
    near = 0.05
    half_top = near * math.tan(math.radians(50.0) / 2.0)
    mj_cam = SimpleNamespace(
        forward=ext[:3, 2],
        up=-ext[:3, 1],
        pos=ext[:3, 3],
        frustum_near=near,
        frustum_top=half_top,
        frustum_bottom=-half_top,
        frustum_center=0.0,
    )
    k_mj, t_mj = mujoco_optical_calibration(mj_cam, width=w, height=h)
    assert np.allclose(t_mj, ext, atol=1e-12)
    assert np.allclose(k_mj, k_calvin, atol=1e-12)

    # 4. scale_intrinsic_integer_centers preserves normalized (u + 0.5)/W and (v + 0.5)/H (< 1e-12).
    k_scaled = scale_intrinsic_integer_centers(k_calvin, (w, h), (320, 180))
    uvw2 = k_scaled @ p_opt[:3]
    u2, v2 = uvw2[0] / uvw2[2], uvw2[1] / uvw2[2]
    assert abs((u2 + 0.5) / 320.0 - (u_pinhole + 0.5) / w) < 1e-12
    assert abs((v2 + 0.5) / 180.0 - (v_pinhole + 0.5) / h) < 1e-12

    # Round-trip (W1, H1) -> (W2, H2) -> (W1, H1) recovers K exactly (< 1e-12).
    k_roundtrip = scale_intrinsic_integer_centers(k_scaled, (320, 180), (w, h))
    assert np.allclose(k_roundtrip, k_calvin, atol=1e-12)


# ---------------------------------------------------------------------------
# Phase 3B Targeted Hardening Regressions
# ---------------------------------------------------------------------------


def test_owned_adapter_thread_affinity_and_close_semantics() -> None:
    creation_tid: list[int] = []
    call_tids: list[int] = []
    closed_count = 0

    class _Backend:
        description = EnvironmentDescription(
            arms=[],
            cameras=[CameraDescription(name="ego", role="egocentric", has_depth=False, has_calibration=False)],
            control_frequency_hz=10.0,
            max_episode_steps=10,
            action_binding="discrete_navigation",
        )

        def __init__(self) -> None:
            creation_tid.append(threading.get_ident())

        def read_state(self) -> EnvironmentState:
            call_tids.append(threading.get_ident())
            return EnvironmentState(arms={}, state_version=0, native_steps=0, ended=False)

        def close(self) -> None:
            nonlocal closed_count
            call_tids.append(threading.get_ident())
            closed_count += 1

    owned = OwnedAdapter(_Backend)
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(5):
                owned.read_state()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(creation_tid) == 1
    assert all(tid == creation_tid[0] for tid in call_tids)

    owned.close()
    owned.close()  # idempotent
    assert closed_count == 1
    with pytest.raises(RuntimeError, match="OwnedAdapter is closed"):
        owned.read_state()


def test_environment_service_lightweight_reads_during_motion(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    class _SlowBackend:
        description = EnvironmentDescription(
            arms=[],
            cameras=[CameraDescription(name="ego", role="egocentric", has_depth=False, has_calibration=False)],
            control_frequency_hz=10.0,
            max_episode_steps=10,
            action_binding="discrete_navigation",
        )
        steps = 0

        def read_state(self) -> EnvironmentState:
            return EnvironmentState(arms={}, state_version=self.steps, native_steps=self.steps, ended=False)

        def validate_commands(self, commands: Any, mode: str) -> None:
            return None

        def step_native(self, command: Any) -> StepReceipt:
            started.set()
            release.wait(timeout=5.0)
            self.steps += 1
            return StepReceipt(accepted=True, state=self.read_state())

        def step_pose(self, command: Any) -> StepReceipt:
            raise RequestRejected("unsupported")

        def step_joints(self, command: Any) -> StepReceipt:
            raise RequestRejected("unsupported")

        def preview_joints(self, commands: Any) -> dict[str, Any]:
            raise RequestRejected("unsupported")

        def capture(self, cameras: Any = None, *, high_resolution: bool = False) -> CapturedObservation:
            return CapturedObservation(
                "ep-slow",
                self.steps,
                time.time(),
                self.read_state().model_dump(mode="json"),
                {"ego": CameraFrame(_make_rgb())},
            )

        def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
            return {"task_success": False, "native_steps": self.steps, "reason": reason}

        def close(self) -> None:
            return None

    backend = _SlowBackend()
    info = EpisodeInfo(episode_id="ep-slow", task="wait", integration="habitat", environment=backend.description)
    service = EnvironmentService(backend, info, ArtifactStore(tmp_path / "slow_artifacts"))
    try:
        service.initialize()
        step_thread = threading.Thread(
            target=lambda: service.step(
                RequestIdentity(episode_id="ep-slow", request_id="r1", sequence=1),
                StepRequest(expected_state_version=0, command=NativeCommand(values=[1])),
            )
        )
        step_thread.start()
        assert started.wait(timeout=5.0)

        # Lightweight properties and info() must NOT block on _motion_lock!
        t0 = time.monotonic()
        assert service.episode_id == "ep-slow"
        assert service.next_sequence == 2
        assert service.info().lifecycle == "active"
        assert time.monotonic() - t0 < 1.0

        release.set()
        step_thread.join(timeout=5.0)
        assert not step_thread.is_alive()
    finally:
        release.set()
        service.close()


def test_deployment_process_and_container_rewrites(tmp_path: Path) -> None:
    # clean_python_env strips inherited PYTHONPATH and enforces safe flags.
    base = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "/leaked/host/src"}
    cleaned = clean_python_env(base)
    assert "PYTHONPATH" not in cleaned
    assert cleaned["PYTHONNOUSERSITE"] == "1"
    assert cleaned["PYTHONSAFEPATH"] == "1"

    # Empty override must not reintroduce empty PYTHONPATH (which adds CWD to sys.path).
    cleaned_empty = clean_python_env(base, {"PYTHONPATH": ""})
    assert "PYTHONPATH" not in cleaned_empty

    # Explicit non-empty override is preserved.
    cleaned_explicit = clean_python_env(base, {"PYTHONPATH": "/opt/overlay"})
    assert cleaned_explicit["PYTHONPATH"] == "/opt/overlay"

    # OwnedProcess(isolate_python=True) runs cleanly and close() is idempotent.
    out_log = tmp_path / "owned.log"
    proc = OwnedProcess(
        [sys.executable, "-c", "import os; print('PY=' + os.environ.get('PYTHONPATH', 'NONE'))"],
        log_path=out_log,
        isolate_python=True,
    )
    proc.start()
    assert proc.wait() == 0
    proc.close()
    proc.close()
    assert "PY=NONE" in out_log.read_text(encoding="utf-8")

    # rewrite_command_for_container translates --host, --worker-python, and mounted paths.
    host_out = tmp_path / "run_out"
    host_assets = tmp_path / "assets"
    host_out.mkdir()
    host_assets.mkdir()
    cmd = [
        "/host/venv/bin/python",
        "-m",
        "pi_rua.envs.adapters.libero.server",
        "--host",
        "127.0.0.1",
        "--worker-python=/host/worker/bin/python",
        "--output-dir",
        str(host_out),
        f"--assets-dir={host_assets}",
        "--task",
        "pick_up_bowl",
    ]
    rewritten = rewrite_command_for_container(
        cmd,
        container_python="/opt/env/bin/python",
        path_rewrites={host_out: "/workspace/output", host_assets: "/workspace/assets"},
    )
    assert rewritten[0] == "/opt/env/bin/python"
    assert "--host" in rewritten and rewritten[rewritten.index("--host") + 1] == "0.0.0.0"
    assert "--worker-python=/opt/env/bin/python" in rewritten
    assert rewritten[rewritten.index("--output-dir") + 1] == "/workspace/output"
    assert "--assets-dir=/workspace/assets" in rewritten
    assert rewritten[-1] == "pick_up_bowl"


def test_doctor_six_stage_architecture_and_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Static check: doctor.py has 0 nonlocal, 0 assert, and 0 C901 suppressions.
    doctor_src = (REPO_ROOT / "src" / "pi_rua" / "envs" / "deployment" / "doctor.py").read_text(encoding="utf-8")
    assert "noqa: C901" not in doctor_src
    tree = ast.parse(doctor_src)
    assert not any(isinstance(n, ast.Nonlocal) for n in ast.walk(tree))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))

    # Runtime check: all 6 stages execute in canonical order and populate the report.
    expected_stages = [
        InterpreterAndImportsStage.name,
        GpuAndRenderingStage.name,
        AssetsIntegrityStage.name,
        ServiceLaunchStage.name,
        EpisodeContractSmokeStage.name,
        CleanupAndPortReleaseStage.name,
    ]
    seen: list[str] = []

    class _StubStage:
        stop_on_failure = True

        def __init__(self, stage_name: str) -> None:
            self.name = stage_name

        def run(self, ctx: DoctorContext) -> dict[str, Any]:
            seen.append(self.name)
            return {"stub": True}

    monkeypatch.setattr(
        "pi_rua.envs.deployment.doctor._DOCTOR_STAGES",
        tuple(_StubStage(n) for n in expected_stages),
    )
    report = run_doctor(
        "libero",
        cache_dir=tmp_path / "cache",
        report_path=tmp_path / "report.json",
    )
    assert report["passed"] is True
    assert seen == expected_stages
    assert [s["name"] for s in report["steps"]] == expected_stages


def test_sam3_backend_post_close_and_base_exception_propagation() -> None:
    buf = io.BytesIO()
    Image.fromarray(_make_rgb(16, 16)).save(buf, format="PNG")
    img_bytes = buf.getvalue()
    req = SegmentInput(image_bytes=img_bytes, query=TextQuery(text="cup"), min_score=0.5)

    # 1. Post-close returns RuntimeError("SAM3 backend is closed"), never AttributeError.
    backend = Sam3Backend(model=object(), processor=object(), device="cpu")
    backend.close()
    res = backend.process_batch([req])
    assert len(res) == 1
    assert isinstance(res[0], RuntimeError)
    assert "closed" in str(res[0]).lower()

    # 2. BaseException (e.g. KeyboardInterrupt) propagates instead of being swallowed.
    class _InterruptBackend(Sam3Backend):
        def _infer_text(self, request: Any) -> Any:
            raise KeyboardInterrupt("user cancelled")

    interrupt_backend = _InterruptBackend(model=object(), processor=object(), device="cpu")
    with pytest.raises(KeyboardInterrupt, match="user cancelled"):
        interrupt_backend.process_batch([req])


def test_observation_store_orphan_skip_rollback_and_tools_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. ObservationStore skips pre-existing orphan directory obs_000001.
    store = ObservationStore(tmp_path / "obs_root")
    orphan = tmp_path / "obs_root" / "observations" / "obs_000001"
    orphan.mkdir(parents=True)
    sentinel = orphan / "state.json"
    sentinel.write_text('{"orphan": true}', encoding="utf-8")

    snap = store.save(ObservationData(source="test", state={"step": 1}, image_paths={}), mutation_epoch=1)
    assert snap.observation_id == "obs_000002"
    assert snap.observation_seq == 2
    assert sentinel.read_text(encoding="utf-8") == '{"orphan": true}'

    # 2. ObservationStore rolls back created directory if write_json_atomic fails.
    def _boom(_path: Any, _payload: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("pi_rua.envs.observation.hub.write_json_atomic", _boom)
    with pytest.raises(OSError, match="disk full"):
        store.save(ObservationData(source="test", state={"step": 2}, image_paths={}), mutation_epoch=2)
    assert not (tmp_path / "obs_root" / "observations" / "obs_000003").exists()

    # 3. ObservationTools schema, bool rejection, and TOOL_TAG_OBSERVATION tagging.
    class _StubProvider:
        def capture(self) -> ObservationData:
            return ObservationData(source="test", state={"step": 3}, image_paths={})

    hub = ObservationHub(provider=_StubProvider(), root=tmp_path / "obs_tools_root")
    defs = {d.name: d for d in build_observation_tools(hub)}
    read_only = {
        "capture_observation",
        "get_latest_observation",
        "get_observation",
        "list_observations",
        "get_latest_insight",
        "read_insight_updates",
    }
    for name in read_only:
        assert defs[name].metadata is not None
        assert TOOL_TAG_OBSERVATION in defs[name].metadata.tags

    # Confidence schema uses standard JSON Schema minimum/maximum (not ge/le).
    publish_schema = defs["publish_insight"].spec["input_schema"]
    conf_schema = publish_schema["properties"]["confidence"]
    any_of = conf_schema.get("anyOf", [conf_schema])
    num_branch = next(b for b in any_of if b.get("type") == "number")
    assert num_branch.get("minimum") == 0
    assert num_branch.get("maximum") == 1
    assert "ge" not in num_branch and "le" not in num_branch

    # Bool rejected for NonBoolInt and ConfidenceFloat fields.
    assert defs["list_observations"].args_model is not None
    assert defs["publish_insight"].args_model is not None
    with pytest.raises(ValidationError):
        defs["list_observations"].args_model.model_validate({"limit": True})
    with pytest.raises(ValidationError):
        defs["publish_insight"].args_model.model_validate(
            {"observer_id": "obs1", "observation_id": "obs_000002", "facts": ["a"], "confidence": True}
        )


def test_habitat_finish_sanitizes_numpy_scalars_and_preserves_native_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    case = _build_habitat_case(monkeypatch, tmp_path)
    adapter = case.adapter
    try:
        adapter.env.metrics = {
            "spl": np.float32(1.0),
            "steps_count": np.int64(5),
            "success": np.bool_(True),
            "distance_to_goal": np.float32(np.nan),
            "inf_metric": np.float64(np.inf),
        }
        outcome = adapter.finish("completion_claimed", "success")
        assert outcome["task_success"] is True
        assert outcome["stop_reason"] == "completion_claimed"
        assert outcome["native_outcome"] is None

        nav_metrics = outcome["navigation_metrics"]
        assert type(nav_metrics["spl"]) is float and nav_metrics["spl"] == 1.0
        assert type(nav_metrics["steps_count"]) is int and nav_metrics["steps_count"] == 5
        assert type(nav_metrics["success"]) is bool and nav_metrics["success"] is True
        assert nav_metrics["distance_to_goal"] is None
        assert nav_metrics["inf_metric"] is None

        # Finish remains idempotent and blocks subsequent steps.
        assert adapter.finish("different_reason", "failure") == outcome
        with pytest.raises(RequestRejected):
            adapter.step_native(NativeCommand(values=[1]))
    finally:
        adapter.close()

    # When episode terminates natively via STOP action, native_outcome records "stop".
    native_case = _build_habitat_case(monkeypatch, tmp_path)
    native_adapter = native_case.adapter
    try:
        native_adapter.env.metrics = {"success": np.bool_(True), "spl": np.float32(0.75)}
        native_adapter.step_native(NativeCommand(values=[0]))
        native_outcome = native_adapter.finish("completion_claimed", "success")
        assert native_outcome["stop_reason"] == "stop"
        assert native_outcome["native_outcome"] == "stop"
        assert native_outcome["task_success"] is True
    finally:
        native_adapter.close()
