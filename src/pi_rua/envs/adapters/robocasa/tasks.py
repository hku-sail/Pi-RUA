"""RoboCasa task registry and bundled deterministic ep_meta resolution.

Zero runtime dependencies on robouse, scipy, mujoco, robosuite, or robocasa at import time.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from importlib import resources
from typing import Any

DEFAULT_MAX_STEPS = 400

DEFAULT_MAX_STEPS_BY_ENV: dict[str, int] = {
    "CloseDrawer": 400,
    "PickPlaceCounterToSink": 800,
    "PickPlaceCounterToCabinet": 800,
    "TurnOnToaster": 300,
    "CloseElectricKettleLid": 400,
    "TurnOffSinkFaucet": 400,
    "TurnOnStove": 500,
    "TurnOffStove": 500,
}


def _pinned(env_name: str, layout_id: int, seed: int, style_id: int | None = None) -> dict[str, Any]:
    return {
        "env_name": env_name,
        "layout_id": int(layout_id),
        "style_id": int(layout_id if style_id is None else style_id),
        "seed": int(seed),
        "max_steps": DEFAULT_MAX_STEPS_BY_ENV[env_name],
    }


PINNED_TASKS: dict[str, dict[str, Any]] = {
    "robocasa-close-drawer-kitchen2": _pinned("CloseDrawer", 2, 0),
    "robocasa-close-drawer-kitchen7": _pinned("CloseDrawer", 7, 1),
    "robocasa-close-drawer-kitchen10": _pinned("CloseDrawer", 10, 4),
    "robocasa-pick-place-counter-to-sink": _pinned("PickPlaceCounterToSink", 1, 2),
    "robocasa-pick-place-counter-to-sink-kitchen2": _pinned("PickPlaceCounterToSink", 2, 0),
    "robocasa-pick-place-counter-to-sink-kitchen2b": _pinned("PickPlaceCounterToSink", 2, 2),
    "robocasa-pick-place-counter-to-sink-kitchen3": _pinned("PickPlaceCounterToSink", 3, 6),
    "robocasa-pick-place-counter-to-sink-kitchen4": _pinned("PickPlaceCounterToSink", 4, 0),
    "robocasa-pick-place-counter-to-sink-kitchen5": _pinned("PickPlaceCounterToSink", 5, 0),
    "robocasa-pick-place-counter-to-sink-kitchen6": _pinned("PickPlaceCounterToSink", 6, 0),
    "robocasa-pick-place-counter-to-cabinet-kitchen3": _pinned("PickPlaceCounterToCabinet", 3, 1),
    "robocasa-pick-place-counter-to-cabinet-kitchen8": _pinned("PickPlaceCounterToCabinet", 8, 1),
    "robocasa-pick-place-counter-to-cabinet-kitchen9": _pinned("PickPlaceCounterToCabinet", 9, 0),
    "robocasa-turn-on-toaster-kitchen7": _pinned("TurnOnToaster", 7, 0),
    "robocasa-turn-on-toaster-kitchen8": _pinned("TurnOnToaster", 8, 0),
    "robocasa-close-kettle-lid-kitchen1": _pinned("CloseElectricKettleLid", 1, 0),
    "robocasa-close-kettle-lid-kitchen6": _pinned("CloseElectricKettleLid", 6, 0),
    "robocasa-close-kettle-lid-kitchen10": _pinned("CloseElectricKettleLid", 10, 0),
    "robocasa-turn-off-faucet-kitchen2": _pinned("TurnOffSinkFaucet", 2, 0),
    "robocasa-turn-off-faucet-kitchen9": _pinned("TurnOffSinkFaucet", 9, 0),
    "robocasa-turn-on-stove-kitchen2": _pinned("TurnOnStove", 2, 1),
    "robocasa-turn-on-stove-kitchen7": _pinned("TurnOnStove", 7, 1),
    "robocasa-turn-off-stove-kitchen2": _pinned("TurnOffStove", 2, 0),
    "robocasa-turn-off-stove-kitchen9": _pinned("TurnOffStove", 9, 0),
}


@dataclass(frozen=True)
class RoboCasaTaskSpec:
    """Resolved RoboCasa episode specification (either a bundled pinned layout or free-form)."""

    task_id: str
    env_name: str
    layout_id: int
    style_id: int
    seed: int
    max_steps: int
    ep_meta: dict[str, Any] | None = None
    pinned: bool = False


def list_pinned_tasks() -> tuple[str, ...]:
    """Return all bundled pinned RoboCasa task IDs in sorted order."""
    return tuple(sorted(PINNED_TASKS))


def load_bundled_ep_meta(task_id: str) -> dict[str, Any]:
    """Load the bundled deterministic RoboCasa ``ep_meta`` JSON snapshot for ``task_id``."""
    if task_id not in PINNED_TASKS:
        raise KeyError(f"Unknown bundled RoboCasa task {task_id!r}")
    ep_resource = resources.files(__package__ or "pi_rua.envs.adapters.robocasa").joinpath("episodes", f"{task_id}.json")
    if not ep_resource.is_file():
        raise FileNotFoundError(f"Missing bundled RoboCasa episode layout for {task_id!r}: episodes/{task_id}.json")
    return json.loads(ep_resource.read_text(encoding="utf-8"))


def resolve_ep_meta_paths(
    ep_meta: dict[str, Any],
    assets_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Resolve relative ``objects/...`` MJCF paths in ``ep_meta`` against RoboCasa's installed asset root."""
    if assets_root is None:
        import robocasa.models  # type: ignore[import-not-found]

        root = os.path.abspath(robocasa.models.assets_root)
    else:
        root = os.path.abspath(os.fspath(assets_root))

    resolved = copy.deepcopy(ep_meta)
    for cfg in resolved.get("object_cfgs", []):
        info = cfg.get("info")
        if not isinstance(info, dict):
            continue
        path = info.get("mjcf_path")
        if isinstance(path, str) and not os.path.isabs(path):
            full = os.path.join(root, path)
            if not os.path.exists(full):
                raise FileNotFoundError(f"RoboCasa object model {path!r} is not installed under {root}")
            info["mjcf_path"] = full
    return resolved


def resolve_task(
    task_id: str | None = None,
    *,
    env_name: str | None = None,
    layout_id: int | None = None,
    style_id: int | None = None,
    seed: int | None = None,
    max_steps: int | None = None,
) -> RoboCasaTaskSpec:
    """Resolve either one of the 24 bundled pinned episodes or an arbitrary ``(env_name, layout_id, style_id, seed)``."""
    if (
        task_id is not None
        and task_id in PINNED_TASKS
        and env_name is None
        and layout_id is None
        and style_id is None
    ):
        entry = PINNED_TASKS[task_id]
        ep_meta = load_bundled_ep_meta(task_id)
        resolved_env = str(entry["env_name"])
        resolved_layout = int(ep_meta.get("layout_id", entry["layout_id"]))
        resolved_style = int(ep_meta.get("style_id", entry["style_id"]))
        raw_pinned_seed = ep_meta.get("seed")
        if raw_pinned_seed is None:
            raw_pinned_seed = ep_meta.get("robouse_seed", entry["seed"])
        resolved_seed = int(raw_pinned_seed)
        if seed is not None:
            if isinstance(seed, bool) or int(seed) < 0:
                raise ValueError("seed must be a nonnegative integer")
            if int(seed) != resolved_seed:
                raise ValueError(
                    f"Pinned RoboCasa task {task_id!r} requires seed={resolved_seed}; "
                    f"got conflicting --seed {seed}"
                )
        resolved_max_steps = int(entry["max_steps"] if max_steps is None else max_steps)
        if resolved_max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        return RoboCasaTaskSpec(
            task_id=task_id,
            env_name=resolved_env,
            layout_id=resolved_layout,
            style_id=resolved_style,
            seed=resolved_seed,
            max_steps=resolved_max_steps,
            ep_meta=ep_meta,
            pinned=True,
        )

    resolved_env = str(env_name or task_id or "").strip()
    if not resolved_env:
        raise ValueError("Specify a RoboCasa --task or --env-name")
    if resolved_env in PINNED_TASKS and env_name is None:
        resolved_env = str(PINNED_TASKS[resolved_env]["env_name"])

    default_layout = PINNED_TASKS[task_id]["layout_id"] if task_id in PINNED_TASKS else 1
    resolved_layout = int(default_layout if layout_id is None else layout_id)
    resolved_style = int(resolved_layout if style_id is None else style_id)
    resolved_seed = int(0 if seed is None else seed)
    resolved_max_steps = int(
        DEFAULT_MAX_STEPS_BY_ENV.get(resolved_env, DEFAULT_MAX_STEPS) if max_steps is None else max_steps
    )
    if resolved_layout < 0 or resolved_style < 0 or resolved_seed < 0:
        raise ValueError("layout_id, style_id, and seed must be nonnegative integers")
    if resolved_max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    resolved_id = str(task_id).strip() if task_id else f"{resolved_env}-layout{resolved_layout}-style{resolved_style}"
    return RoboCasaTaskSpec(
        task_id=resolved_id,
        env_name=resolved_env,
        layout_id=resolved_layout,
        style_id=resolved_style,
        seed=resolved_seed,
        max_steps=resolved_max_steps,
        ep_meta=None,
        pinned=False,
    )
