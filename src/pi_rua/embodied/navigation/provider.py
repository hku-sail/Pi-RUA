"""Model-facing discrete navigation tools (observe / step)."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_serializer

from pi_rua.core.contracts import CaptureRequest, NativeCommand, StepRequest
from pi_rua.core.tool_contracts import (
    TOOL_TAG_INITIAL_SCENE,
    TOOL_TAG_OBSERVATION,
    TOOL_TAG_PHYSICAL,
    ToolConfigSpec,
    ToolExecutionPolicy,
    ToolSpec,
)
from pi_rua.embodied.guidance.skill_router import PredicateOutcome, SkillRule
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput, ToolProvider, tool

NAMES = ("observe", "step")

_DEFAULT_STAGNANT_MAE_THRESHOLD = 2.5

_STEP_DESCRIPTION_BASE = (
    "Execute actions in order: 0 = STOP, 1 = forward 0.25 m, 2 = left 15°, 3 = right 15°. "
    "Every action (including 0 = STOP) consumes 1 step from remaining_steps; you may append 0 "
    "at the end of a sequence while len(actions) <= remaining_steps (e.g. [1, 0] when remaining_steps >= 2, "
    "or [0] alone at remaining_steps == 1). "
    "Actions after STOP or budget exhaustion are ignored. Observe again to see the new view."
)
_STEP_DESCRIPTION_WITH_OBS = (
    "Execute actions in order: 0 = STOP, 1 = forward 0.25 m, 2 = left 15°, 3 = right 15°. "
    "Every action (including 0 = STOP) consumes 1 step from remaining_steps; you may append 0 "
    "at the end of a sequence while len(actions) <= remaining_steps (e.g. [1, 0] when remaining_steps >= 2, "
    "or [0] alone at remaining_steps == 1). "
    "Actions after STOP or budget exhaustion are ignored. "
    "Automatically returns the updated forward-facing RGB view after the sequence finishes "
    "(except after STOP or budget exhaustion), so do not call observe() redundantly after step()."
)


def _no_bool(value):
    if isinstance(value, bool):
        raise ValueError("boolean values are not valid numeric values")
    return value


NavigationAction = Annotated[Literal[0, 1, 2, 3], BeforeValidator(_no_bool)]
_StagnantMaeThreshold = Annotated[
    float,
    BeforeValidator(_no_bool),
    Field(default=_DEFAULT_STAGNANT_MAE_THRESHOLD, ge=0.0, le=50.0, allow_inf_nan=False),
]


class NavigationToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = False
    observe_after_step: bool = False
    visual_progress: bool = False
    stagnant_mae_threshold: _StagnantMaeThreshold = _DEFAULT_STAGNANT_MAE_THRESHOLD

    @model_serializer(mode="plain")
    def _serialize(self) -> bool | dict[str, Any]:
        if (
            not self.observe_after_step
            and not self.visual_progress
            and self.stagnant_mae_threshold == _DEFAULT_STAGNANT_MAE_THRESHOLD
        ):
            return bool(self.enabled)
        return {
            "enabled": bool(self.enabled),
            "observe_after_step": bool(self.observe_after_step),
            "visual_progress": bool(self.visual_progress),
            "stagnant_mae_threshold": float(self.stagnant_mae_threshold),
        }


class _EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NavigationStepArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actions: list[NavigationAction] = Field(min_length=1, max_length=50)


NAVIGATION_TOOL_CONFIG = ToolConfigSpec(
    name="navigation",
    options_model=NavigationToolConfig,
    default_enabled=False,
    is_baseline_v2=False,
    exposed_tool_names=NAMES,
)

TOOL_CONFIG_SPECS: tuple[ToolConfigSpec, ...] = (NAVIGATION_TOOL_CONFIG,)


def _eval_nav_stagnant(feedback: Mapping[str, Any]) -> PredicateOutcome:
    if bool(feedback.get("done")) or bool(feedback.get("no_execution")):
        return "ignore"
    vp = feedback.get("visual_progress")
    if vp == "stagnant":
        return "match"
    if vp == "moved":
        return "reset"
    return "ignore"


def _eval_nav_turn_oscillation(feedback: Mapping[str, Any]) -> PredicateOutcome:
    if bool(feedback.get("done")) or bool(feedback.get("no_execution")):
        return "ignore"
    if feedback.get("turn_oscillation") is True:
        return "match"
    if feedback.get("visual_progress") == "moved":
        return "reset"
    return "ignore"


NAVIGATION_SKILL_RULES: tuple[SkillRule, ...] = (
    SkillRule(
        tool_name="step",
        skill="nav-obstacle-and-doorway-recovery",
        min_streak=2,
        predicate_name="nav:visual_stagnant",
        predicate=_eval_nav_stagnant,
    ),
    SkillRule(
        tool_name="step",
        skill="nav-disorientation-reset",
        min_streak=1,
        predicate_name="nav:turn_oscillation",
        predicate=_eval_nav_turn_oscillation,
    ),
)


def tool_policies() -> dict[str, ToolExecutionPolicy]:
    return {
        desc.tool_name: desc.policy
        for desc in NavigationTools.declared_tool_descriptors()
    }


def _ego_rgb_sha256(snapshot: Any) -> str | None:
    if not isinstance(snapshot, Mapping):
        return None
    cameras = snapshot.get("cameras")
    if not isinstance(cameras, Mapping):
        return None
    ego = cameras.get("ego")
    if not isinstance(ego, Mapping):
        return None
    rgb = ego.get("rgb")
    if not isinstance(rgb, Mapping):
        return None
    sha = rgb.get("sha256")
    return sha if isinstance(sha, str) and sha else None


def _compute_ego_rgb_mae(episode: Any, pre_snapshot: Any, post_snapshot: Any) -> float | None:
    pre_sha = _ego_rgb_sha256(pre_snapshot)
    post_sha = _ego_rgb_sha256(post_snapshot)
    if pre_sha is not None and pre_sha == post_sha:
        return 0.0

    pre_path = Path(episode.image_paths(pre_snapshot)["ego"])
    post_path = Path(episode.image_paths(post_snapshot)["ego"])
    import numpy as np
    from PIL import Image

    with Image.open(pre_path) as pre_img:
        pre_arr = np.asarray(pre_img.convert("RGB"), dtype=np.float32)
    with Image.open(post_path) as post_img:
        post_arr = np.asarray(post_img.convert("RGB"), dtype=np.float32)
    if pre_arr.shape != post_arr.shape:
        return None
    return float(np.abs(post_arr - pre_arr).mean())


def _record_episode_snapshot(episode: Any, snapshot: Any) -> None:
    record_snapshot = getattr(episode, "record_snapshot", None)
    if callable(record_snapshot):
        record_snapshot(snapshot)
    else:
        episode.latest_snapshot = snapshot


def _prepare_step(provider: NavigationTools, spec: ToolSpec) -> ToolSpec:
    if not provider.observe_after_step:
        return spec
    meta = replace(
        spec.metadata,
        tags=spec.metadata.tags | frozenset({TOOL_TAG_OBSERVATION, "state_observation"}),
    )
    return replace(spec, description=_STEP_DESCRIPTION_WITH_OBS, metadata=meta)


class NavigationTools(ToolProvider):
    provider_id = "navigation"
    group = "@navigation"

    def __init__(
        self,
        episode,
        *,
        observe_after_step: bool = False,
        visual_progress: bool = False,
        stagnant_mae_threshold: float = _DEFAULT_STAGNANT_MAE_THRESHOLD,
        skill_router=None,
    ) -> None:
        self.episode = episode
        self.observe_after_step = bool(observe_after_step)
        self.visual_progress = bool(visual_progress)
        self.stagnant_mae_threshold = float(stagnant_mae_threshold)
        self.skill_router = skill_router
        self._lock = threading.RLock()
        self._stagnant_streak: int = 0
        self._turn_history: list[str] = []

    def _invoke_tool(self, handler, *args, **arguments):
        return self.episode.invoke(handler, *args, **arguments)

    @tool(
        description="See the current forward-facing RGB image without moving.",
        args_model=_EmptyArgs,
        policy=ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
        tags=(TOOL_TAG_OBSERVATION, "state_observation", TOOL_TAG_INITIAL_SCENE),
        readonly=True,
    )
    def observe(self) -> ToolOutput:
        episode = self.episode
        snapshot = episode.latest_snapshot
        if snapshot is None or snapshot.get("state_version") != episode.state.state_version:
            snapshot = episode.env.capture(CaptureRequest(cameras=["ego"]))
            _record_episode_snapshot(episode, snapshot)
        path = Path(episode.image_paths(snapshot)["ego"])
        return ToolOutput(images=[ImageAttachment(path.read_bytes(), "image/png", "ego")])

    def _update_turn_oscillation(self, executed_actions: list[int], extra: dict[str, Any]) -> None:
        if not executed_actions or not all(a in (2, 3) for a in executed_actions):
            return
        with self._lock:
            n_left = sum(1 for a in executed_actions if a == 2)
            n_right = len(executed_actions) - n_left
            if n_left == n_right:
                extra["turn_oscillation"] = True
                self._turn_history.clear()
                return

            cur_dir = "L" if n_left > n_right else "R"
            internal_flips = sum(
                1 for prev, curr in zip(executed_actions, executed_actions[1:], strict=False) if prev != curr
            )
            if internal_flips >= 2:
                extra["turn_oscillation"] = True
                self._turn_history = [cur_dir]
                return

            flipped = bool(self._turn_history) and cur_dir != self._turn_history[-1]
            self._turn_history.append(cur_dir)
            self._turn_history = self._turn_history[-6:]
            if flipped:
                flips = sum(
                    1
                    for prev, curr in zip(self._turn_history, self._turn_history[1:], strict=False)
                    if prev != curr
                )
                if flips >= 2:
                    extra["turn_oscillation"] = True
                    self._turn_history = [cur_dir]

    @tool(
        description=_STEP_DESCRIPTION_BASE,
        args_model=NavigationStepArgs,
        policy=ToolExecutionPolicy(resource_key="episode", concurrency="exclusive", mutates_world=True),
        tags=(TOOL_TAG_PHYSICAL, "motion"),
        prepare=_prepare_step,
    )
    def step(self, actions: list[int]) -> ToolOutput:
        episode = self.episode
        episode.require_active()
        start_state = (
            episode.state.model_copy(deep=True)
            if hasattr(episode.state, "model_copy")
            else episode.state
        )
        executed = 0
        executed_actions: list[int] = []
        last_reply: Any = None
        ended_stop_reason: str | None = None
        snap_before_trailing_fwd = episode.latest_snapshot
        state_version_before_trailing_fwd = episode.state.state_version
        trailing_fwd_count = 0
        for action in actions:
            reply = episode.env.step(
                StepRequest(
                    command=NativeCommand(values=[float(action)]),
                    expected_state_version=episode.state.state_version,
                )
            )
            episode.accept_primitive(reply)
            last_reply = reply
            executed += 1
            executed_actions.append(action)
            if action in (2, 3):
                snap_before_trailing_fwd = reply.snapshot
                state_version_before_trailing_fwd = episode.state.state_version
                trailing_fwd_count = 0
            elif action == 1:
                trailing_fwd_count += 1
            if reply.artifact_error:
                episode.storage_errors[f"navigation_step_{episode.state.native_steps}"] = reply.artifact_error
            if episode.state.ended:
                ended_stop_reason = (
                    (getattr(episode.state, "metadata", None) or {}).get("stop_reason") or "native_end"
                )
                episode.finalize(reason=ended_stop_reason)
                break

        feedback_payload: dict[str, Any] = {"steps_executed": executed}
        if ended_stop_reason is not None:
            feedback_payload["stop_reason"] = ended_stop_reason

        extra: dict[str, Any] = {
            "steps_executed": executed,
            "steps_taken": episode.state.native_steps,
            "remaining_steps": episode.remaining_steps,
            "done": episode.state.ended,
            "feedback": feedback_payload,
        }
        images: list[ImageAttachment] = []
        snapshot: Mapping[str, Any] | None = None

        if not episode.state.ended:
            pre_snap_valid = (
                isinstance(snap_before_trailing_fwd, Mapping)
                and snap_before_trailing_fwd.get("state_version") == state_version_before_trailing_fwd
            )
            needs_visual_mae = self.visual_progress and trailing_fwd_count >= 1 and pre_snap_valid

            if self.observe_after_step or needs_visual_mae:
                try:
                    snapshot = episode.latest_snapshot
                    if snapshot is None or snapshot.get("state_version") != episode.state.state_version:
                        snapshot = episode.env.capture(CaptureRequest(cameras=["ego"]))
                        _record_episode_snapshot(episode, snapshot)
                except Exception as err:
                    err_msg = f"{type(err).__name__}: {err}"
                    episode.storage_errors[f"navigation_obs_{episode.state.native_steps}"] = err_msg
                    extra["observation_error"] = err_msg
                    snapshot = None

                if self.observe_after_step and snapshot is not None:
                    try:
                        ego_path = Path(episode.image_paths(snapshot)["ego"])
                        images.append(ImageAttachment(ego_path.read_bytes(), "image/png", "ego"))
                    except Exception as err:
                        err_msg = f"{type(err).__name__}: {err}"
                        episode.storage_errors[f"navigation_obs_{episode.state.native_steps}"] = err_msg
                        extra["observation_error"] = err_msg

                if needs_visual_mae and snapshot is not None:
                    try:
                        mae = _compute_ego_rgb_mae(episode, snap_before_trailing_fwd, snapshot)
                        if mae is not None:
                            with self._lock:
                                if mae < self.stagnant_mae_threshold:
                                    self._stagnant_streak += 1
                                    extra["visual_progress"] = "stagnant"
                                    extra["stagnant_streak"] = self._stagnant_streak
                                else:
                                    self._stagnant_streak = 0
                                    self._turn_history.clear()
                                    extra["visual_progress"] = "moved"
                    except Exception as err:
                        err_msg = f"{type(err).__name__}: {err}"
                        episode.storage_errors[f"navigation_mae_{episode.state.native_steps}"] = err_msg

            if self.visual_progress:
                self._update_turn_oscillation(executed_actions, extra)

            if self.skill_router is not None:
                suggested = self.skill_router.evaluate("step", extra)
                if suggested is not None:
                    extra["suggested_skill"] = suggested

        publish = getattr(episode, "publish", None)
        if callable(publish) and last_reply is not None:
            published_snapshot = snapshot if snapshot is not None else getattr(last_reply, "snapshot", None)
            if hasattr(last_reply, "model_copy"):
                receipt = last_reply.model_copy(
                    update={
                        "state_before": start_state,
                        "feedback": feedback_payload,
                        "snapshot": published_snapshot,
                    }
                )
            else:
                receipt = SimpleNamespace(
                    state_before=start_state,
                    state_after=last_reply.state_after,
                    feedback=feedback_payload,
                    snapshot=published_snapshot,
                    artifact_error=getattr(last_reply, "artifact_error", None),
                )
            publish(receipt)

        return ToolOutput(extra=extra, images=images)
