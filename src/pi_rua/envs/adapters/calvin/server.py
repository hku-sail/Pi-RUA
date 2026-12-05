"""Serve one CALVIN LH-MTLC sequential-chain episode through the shared EnvironmentService."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters.calvin.adapter import (
    CAMERAS,
    NATIVE_CAMERA_SIZES,
    VALID_ADVANCE_MODES,
    SequentialChainEpisode,
)
from pi_rua.envs.adapters.simulation import serve_episode, server_parser


def load_chain_spec(chain_file: Path, chain_index: int = 0) -> dict[str, Any]:
    """Load one chain entry (subtasks + optional initial_state) from JSON or YAML chain file."""
    path = Path(chain_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CALVIN chain file not found: {path}")
    text = path.read_text(encoding="utf-8")
    raw = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if isinstance(raw, list):
        chains = raw
    elif isinstance(raw, dict) and isinstance(raw.get("chains"), list):
        chains = raw["chains"]
    elif isinstance(raw, dict) and isinstance(raw.get("subtasks"), list):
        chains = [raw]
    else:
        raise ValueError(f"Invalid CALVIN chain file schema: {path}")
    if chain_index < 0 or chain_index >= len(chains):
        raise ValueError(f"chain_index {chain_index} out of range (0..{len(chains) - 1}) for {path}")
    entry = chains[chain_index]
    if not isinstance(entry, dict) or not entry.get("subtasks"):
        raise ValueError(f"CALVIN chain[{chain_index}] missing non-empty 'subtasks'")
    return entry


def parser() -> Any:
    p = server_parser(__doc__, default_port_for("calvin"))
    # Default to None on CALVIN so omitting --image-size preserves native heterogeneous (200x200 + 84x84).
    p.set_defaults(image_size=None)
    p.add_argument("--chain-file", type=Path, required=True, help="JSON/YAML file defining 5-subtask CALVIN chains")
    p.add_argument("--chain-index", type=int, default=0)
    p.add_argument("--advance-mode", choices=VALID_ADVANCE_MODES, default="agent_finish")
    p.add_argument("--subtask-max-steps", type=int, default=360)
    p.add_argument("--assets-dir", type=Path, default=None, help="CALVIN dataset/env root (e.g. task_D_D/validation)")
    p.add_argument(
        "--native-camera-sizes",
        action="store_true",
        default=False,
        help="Keep native CALVIN heterogeneous camera resolutions (rgb_static 200x200 + rgb_gripper 84x84)",
    )
    return p


def resolve_camera_sizes(args) -> dict[str, tuple[int, int]]:
    selected = tuple(args.cameras) if getattr(args, "cameras", None) else CAMERAS
    raw_sz = getattr(args, "image_size", None)
    if getattr(args, "native_camera_sizes", False) or raw_sz is None:
        return {cam: NATIVE_CAMERA_SIZES[cam] for cam in selected}
    sz = int(raw_sz)
    return {cam: (sz, sz) for cam in selected}


def prepare(args):
    if args.seed < 0 or args.chain_index < 0 or args.subtask_max_steps < 1:
        raise ValueError("--seed and --chain-index must be nonnegative; --subtask-max-steps must be positive")
    chain = load_chain_spec(args.chain_file, args.chain_index)
    selected = tuple(args.cameras) if getattr(args, "cameras", None) else CAMERAS
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(CAMERAS):
        raise ValueError(f"--cameras must be a unique non-empty subset of {CAMERAS}")
    camera_sizes = resolve_camera_sizes(args)

    import sys

    root = Path(args.native_root).expanduser().resolve()
    if root.is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import hydra  # type: ignore[import-not-found]
    from calvin_env.envs.play_table_env import get_env  # type: ignore[import-not-found]
    from omegaconf import OmegaConf  # type: ignore[import-not-found]

    assets_dir = Path(args.assets_dir).expanduser().resolve() if args.assets_dir else (root / "dataset" / "validation")
    if not assets_dir.is_dir():
        raise FileNotFoundError(f"CALVIN assets/validation directory not found: {assets_dir}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    env = get_env(assets_dir, show_gui=False)
    try:
        task_cfg = OmegaConf.load(root / "conf" / "tasks" / "new_playtable_tasks.yaml")
        oracle = hydra.utils.instantiate(task_cfg)
        init_state = chain.get("initial_state") or {}
        if "robot_obs" in init_state and "scene_obs" in init_state:
            env.reset(robot_obs=init_state["robot_obs"], scene_obs=init_state["scene_obs"])
        else:
            env.reset()
        return SequentialChainEpisode(
            env,
            oracle,
            chain["subtasks"],
            episode_id=args.run_id,
            metadata={
                "task_id": str(args.task),
                "chain_id": str(chain.get("id") or f"chain_{args.chain_index}"),
                "chain_file": str(Path(args.chain_file).expanduser().resolve()),
                "chain_index": args.chain_index,
                "seed": args.seed,
            },
            advance_mode=args.advance_mode,
            subtask_max_steps=args.subtask_max_steps,
            depth_enabled=bool(args.depth),
            cameras=selected,
            camera_sizes=camera_sizes,
        )
    except BaseException:
        if hasattr(env, "close"):
            env.close()
        raise


def main():
    args = parser().parse_args()
    expected_sizes = resolve_camera_sizes(args)
    serve_episode(
        lambda: prepare(args),
        args,
        "calvin",
        expected_camera_sizes=expected_sizes,
        capabilities=["pose", "published_observations", "sequential_chain"],
    )


if __name__ == "__main__":
    main()
