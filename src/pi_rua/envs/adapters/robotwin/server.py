"""Prepare a pinned RoboTwin episode and expose the shared environment service."""
import argparse
import logging
import os
import random
import re
from pathlib import Path

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters.simulation import serve_episode, server_parser, source_root

REVISION = "ea8b21121ebb3cd201ff5b3fe361944ac94eda3f"
_MAX_EXPERT_SEED_ATTEMPTS = 20
_LOG = logging.getLogger(__name__)


def _find_admissible_seed(
    env,
    config,
    start_seed: int,
    *,
    strict_seed: bool = False,
    max_attempts: int = _MAX_EXPERT_SEED_ATTEMPTS,
    strict_retries: int = 3,
):
    """Find an admissible seed passing the upstream expert check.

    When ``strict_seed=True``, only ``start_seed`` is ever tested (up to
    ``strict_retries`` attempts to absorb transient planner/GPU noise) and the
    seed is never incremented to ``start_seed + 1``. When ``strict_seed=False``,
    falls back sequentially from ``start_seed`` up to ``max_attempts`` seeds
    (matching upstream RoboTwin ``eval_policy``).
    """
    attempts = strict_retries if strict_seed else max_attempts
    last_planning = False
    last_task = False
    for attempt in range(attempts):
        candidate_seed = start_seed if strict_seed else start_seed + attempt
        last_planning = False
        last_task = False
        admissible = False
        expert_info = None
        unstable_err: Exception | None = None
        try:
            env.setup_demo(now_ep_num=0, seed=candidate_seed, is_test=True, **config)
            expert_info = env.play_once()
            last_planning = bool(env.plan_success)
            last_task = bool(env.check_success())
            admissible = last_planning and last_task
        except Exception as exc:
            if type(exc).__name__ == "UnStableError":
                unstable_err = exc
            else:
                raise
        finally:
            env.close_env()
        if admissible:
            if candidate_seed != start_seed:
                _LOG.warning(
                    "Requested seed %d rejected by upstream expert check; "
                    "fell back to admissible seed %d (after %d attempt(s)).",
                    start_seed,
                    candidate_seed,
                    attempt,
                )
            elif strict_seed and attempt > 0:
                _LOG.warning(
                    "Strict seed %d passed upstream expert check on retry %d/%d.",
                    start_seed,
                    attempt + 1,
                    attempts,
                )
            return candidate_seed, expert_info
        if unstable_err is not None:
            _LOG.warning(
                "Seed %d rejected due to unstable object initialization (%s); %s (%d/%d).",
                candidate_seed,
                unstable_err,
                "retrying same seed" if strict_seed else "trying next seed",
                attempt + 1,
                attempts,
            )
            continue
        if strict_seed:
            _LOG.warning(
                "Strict seed %d rejected by upstream expert check "
                "(planning_succeeded=%s, task_succeeded=%s); retrying same seed (%d/%d).",
                candidate_seed,
                last_planning,
                last_task,
                attempt + 1,
                attempts,
            )
        else:
            _LOG.warning(
                "Seed %d rejected by upstream expert check "
                "(planning_succeeded=%s, task_succeeded=%s); trying next seed (%d/%d).",
                candidate_seed,
                last_planning,
                last_task,
                attempt + 1,
                attempts,
            )
    if strict_seed:
        raise ValueError(
            f"Strict seed {start_seed} rejected by upstream expert check "
            f"after {attempts} attempt(s) "
            f"(last: planning_succeeded={last_planning}, task_succeeded={last_task}); "
            "do not count as an agent failure"
        )
    raise ValueError(
        f"No admissible seed found in [{start_seed}, {start_seed + max_attempts - 1}] "
        f"after {max_attempts} upstream expert checks "
        f"(last: planning_succeeded={last_planning}, task_succeeded={last_task}); "
        "do not count as an agent failure"
    )


def parser():
    p = server_parser(__doc__, default_port_for("robotwin"))
    p.add_argument("--task-config", choices=("demo_clean", "demo_randomized"), default="demo_clean")
    p.add_argument("--instruction-type", choices=("seen", "unseen"))
    p.add_argument("--max-steps", type=int)
    p.add_argument("--strict-seed", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-mode", action=argparse.BooleanOptionalAction, default=True)
    return p


def prepare(args):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.task) or args.seed < 0:
        raise ValueError("Use an upstream task identifier and nonnegative seed")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    root = source_root(args.native_root, REVISION)
    output = args.output_dir.expanduser().resolve()
    # Upstream asset and embodiment paths are relative to its checkout. This is
    # a dedicated native process; never change cwd in the planner process.
    os.chdir(root)
    import numpy as np
    from scripts import eval_policy_xpolicylab as native  # type: ignore[import-not-found]

    from .adapter import RoboTwinAdapter

    native_file = getattr(native, "__file__", None)
    if not native_file or not Path(native_file).resolve().is_relative_to(root):
        raise ValueError("A different RoboTwin runtime was imported")
    config, embodiment = native.load_task_args({"task_name": args.task, "task_config": args.task_config,
                                               "policy_name": "pi_rua", "ckpt_setting": "direct"})
    if embodiment != "aloha-agilex":
        raise ValueError("This binding admits the official aloha-agilex parallel-gripper embodiment")
    eval_mode = bool(getattr(args, "eval_mode", True))
    config.update(eval_mode=eval_mode, render_freq=0, save_data=False, eval_video_save_dir=None,
                  save_path=str(output / "native"))
    config["data_type"] = {"rgb": True, "depth": args.depth, "endpose": True, "qpos": True}
    instruction_type = native.resolve_eval_instruction({"instruction_type": args.instruction_type}, config)
    env = native.class_decorator(args.task)
    strict_seed = bool(getattr(args, "strict_seed", False))
    # Apply the upstream expert seed-admission check (retrying only args.seed
    # when strict_seed=True, or falling back sequentially otherwise), then reset
    # the resolved seed for the agent. No expert trajectories enter public metadata.
    resolved_seed, expert_info = _find_admissible_seed(env, config, args.seed, strict_seed=strict_seed)
    try:
        random.seed(resolved_seed)
        np.random.seed(resolved_seed)
        env.setup_demo(now_ep_num=0, seed=resolved_seed, is_test=True, **config)
        instruction = native.build_instruction(config, expert_info, instruction_type, 50, resolved_seed)
        env.set_instruction(instruction=instruction)
        if args.max_steps is not None:
            env.step_lim = args.max_steps
        return RoboTwinAdapter(env, episode_id=args.run_id, instruction=instruction, depth_enabled=args.depth,
            metadata={"task_id": args.task, "benchmark": "robotwin", "native_revision": REVISION,
                      "seed": args.seed, "resolved_seed": resolved_seed,
                      "strict_seed": strict_seed,
                      "seed_fallback_used": resolved_seed != args.seed,
                      "task_config": args.task_config, "embodiment": embodiment,
                      "instruction_type": instruction_type, "expert_seed_check": True,
                      "max_steps": int(env.step_lim), "evaluation_profile": "direct-rgbd" if args.depth else "direct-rgb"})
    except BaseException:
        env.close_env()
        raise


def main():
    args = parser().parse_args()
    serve_episode(lambda: prepare(args), args, "robotwin")


if __name__ == "__main__":
    main()
