"""Keep Habitat state and navigation metrics within the environment process."""

from __future__ import annotations

import math
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from pi_rua.core.contracts import (
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    NativeCommand,
    RequestRejected,
    StepReceipt,
)
from pi_rua.envs.services.environment.snapshots import CameraFrame, CapturedObservation


def _sanitize_metric(value: Any) -> bool | int | float | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return None


def _parse_discrete_action(command: Any) -> int:
    if not isinstance(command, NativeCommand) and getattr(command, "kind", "native") != "native":
        raise RequestRejected("Use discrete navigation actions in Habitat")
    values = getattr(command, "values", None)
    if not isinstance(values, (list, tuple)) or len(values) != 1:
        raise RequestRejected("Supply one discrete navigation action in the range 0–3")
    raw = values[0]
    if isinstance(raw, bool):
        raise RequestRejected("Boolean values are not valid discrete navigation actions")
    if isinstance(raw, int):
        action = raw
    elif isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
        action = int(raw)
    else:
        raise RequestRejected("Discrete navigation action must be an integer in the range 0–3")
    if action not in (0, 1, 2, 3):
        raise RequestRejected("Supply one discrete navigation action in the range 0–3")
    return action


class HabitatAdapter:
    def __init__(self, args: Any) -> None:
        from embodiedscore_envs.benchmarks import benchmark  # type: ignore[import-not-found]
        from embodiedscore_envs.benchmarks.env.habitat_env import HabitatEnv  # type: ignore[import-not-found]
        from embodiedscore_envs.benchmarks.presets.actions import NAV  # type: ignore[import-not-found]

        spec = benchmark("vlnce-r2r")
        episode = next(
            (item for item in spec.episodes(args.split, scene_root=args.scene_root) if item.episode_id == args.task),
            None,
        )
        if episode is None:
            raise ValueError(f"R2R-CE split {args.split!r} has no episode {args.task!r}")
        scene = Path(episode.scene.scene_file)
        for asset in (scene, scene.with_suffix(".navmesh")):
            if not asset.is_file():
                raise FileNotFoundError(f"Missing Habitat asset for {args.split}/{args.task}: {asset}")
        if not episode.gt_path:
            raise ValueError(f"R2R-CE episode {args.split}/{args.task} is missing its reference trajectory")

        self.episode = episode
        self.args = args
        self.native_steps = 0
        self.stop_reason: str | None = None
        self._closed = False
        self._outcome: dict[str, Any] | None = None
        self.description = EnvironmentDescription(
            arms=[],
            cameras=[CameraDescription(name="ego", role="egocentric", has_depth=False, has_calibration=False)],
            control_frequency_hz=HabitatEnv.metadata["render_fps"],
            max_episode_steps=args.max_steps,
            action_binding="discrete_navigation",
            observation_interval_steps=1,
        )
        seed = int(getattr(args, "seed", 0) or 0)
        random.seed(seed)
        np.random.seed(seed)
        env = HabitatEnv([episode], body=replace(spec.body, depth=None), actions=NAV, dtg_policy=spec.dtg_policy)
        try:
            self.env = spec.metrics(env)
            observation, info = self.env.reset(seed=seed, options={"episode_id": episode.episode_id})
            distance = info.get("distance_to_goal")
            if distance is None or not math.isfinite(distance):
                raise ValueError(f"Goal is unreachable on the navmesh for {args.split}/{args.task}")
            self.rgb = observation["rgb"].copy()
        except BaseException:
            env.close()
            raise

    def episode_identity(self) -> tuple[str, dict[str, Any]]:
        return self.episode.instruction, {"task_id": self.args.task, "suite": self.args.split, "seed": self.args.seed}

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(
            arms={},
            state_version=self.native_steps,
            native_steps=self.native_steps,
            ended=self.stop_reason is not None,
            metadata={"stop_reason": self.stop_reason} if self.stop_reason else {},
        )

    def validate_commands(self, commands: Any, mode: str) -> None:
        if mode != "native":
            raise RequestRejected("Use discrete navigation actions in Habitat")
        for command in commands:
            _parse_discrete_action(command)

    def capture(self, cameras: Any = None, *, high_resolution: bool = False) -> CapturedObservation:
        if cameras is not None and list(cameras) != ["ego"]:
            raise RequestRejected("Habitat provides one egocentric camera named ego")
        return CapturedObservation(
            self.args.run_id,
            self.native_steps,
            time.time(),
            self.read_state().model_dump(mode="json"),
            {"ego": CameraFrame(self.rgb)},
            terminated=self.stop_reason == "stop",
            truncated=self.stop_reason == "budget_exhausted",
        )

    def step_native(self, command: Any) -> StepReceipt:
        if self.stop_reason or self._outcome is not None:
            raise RequestRejected("The navigation episode has ended")
        action = _parse_discrete_action(command)
        obs, _, terminated, truncated, _ = self.env.step(action)
        self.native_steps += 1
        self.rgb = obs["rgb"].copy()
        if terminated:
            self.stop_reason = "stop"
        elif truncated or self.native_steps >= self.args.max_steps:
            self.stop_reason = "budget_exhausted"
        return StepReceipt(accepted=True, state=self.read_state())

    def step_pose(self, command: Any) -> StepReceipt:
        raise RequestRejected("Use discrete navigation actions in Habitat")

    step_joints = step_pose
    preview_joints = step_pose

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        if self._outcome is None:
            raw_metrics = getattr(self.env, "metrics", None) or {}
            metrics = {name: _sanitize_metric(value) for name, value in raw_metrics.items()}
            native_outcome = self.stop_reason
            stop_reason = native_outcome or reason
            if self.stop_reason is None:
                self.stop_reason = stop_reason
            self._outcome = {
                "task_success": bool(metrics.get("success", False)),
                "steps": self.native_steps,
                "native_steps": self.native_steps,
                "stop_reason": stop_reason,
                "native_outcome": native_outcome,
                "navigation_metrics": metrics,
            }
        return dict(self._outcome)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.env.close()
