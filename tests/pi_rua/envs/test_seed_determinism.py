"""Tests for benchmark seed determinism, strict RoboTwin seed pinning, and LIBERO-PRO _env asset verification."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pi_rua.envs.adapters.libero import deployment as libero_dep
from pi_rua.envs.adapters.libero_plus import deployment as libero_plus_dep
from pi_rua.envs.adapters.libero_pro import deployment as libero_pro_dep
from pi_rua.envs.adapters.libero_pro.server import REVISION as LPRO_REVISION
from pi_rua.envs.adapters.robotwin import deployment as robotwin_dep
from pi_rua.envs.adapters.robotwin.server import _find_admissible_seed
from pi_rua.envs.adapters.robotwin.server import parser as robotwin_parser
from pi_rua.envs.deployment.config import Runtime


class _SequencedFakeRoboTwinEnv:
    """Fake RoboTwin env returning outcomes per call index (or per seed)."""

    def __init__(self, outcomes: list[tuple[bool, bool]] | dict[int, tuple[bool, bool]]) -> None:
        self._outcomes = outcomes
        self.tried_seeds: list[int] = []
        self.close_count = 0
        self.plan_success = False
        self._current_task_success = False

    def setup_demo(self, *, now_ep_num: int, seed: int, is_test: bool, **config) -> None:
        call_idx = len(self.tried_seeds)
        self.tried_seeds.append(seed)
        if isinstance(self._outcomes, list):
            self.plan_success, self._current_task_success = (
                self._outcomes[call_idx] if call_idx < len(self._outcomes) else (False, False)
            )
        else:
            self.plan_success, self._current_task_success = self._outcomes.get(seed, (False, False))

    def play_once(self):
        return {"seed": self.tried_seeds[-1], "attempt": len(self.tried_seeds)}

    def check_success(self) -> bool:
        return self._current_task_success

    def close_env(self) -> None:
        self.close_count += 1


def test_robotwin_strict_seed_retries_same_seed_and_succeeds_on_second_attempt() -> None:
    env = _SequencedFakeRoboTwinEnv([(True, False), (True, True), (False, False)])
    seed, info = _find_admissible_seed(env, {}, 100001, strict_seed=True, strict_retries=3)
    assert seed == 100001
    assert info == {"seed": 100001, "attempt": 2}
    assert env.tried_seeds == [100001, 100001]
    assert env.close_count == 2


def test_robotwin_strict_seed_never_increments_and_raises_after_retries_exhausted() -> None:
    # Even if start_seed + 1 would succeed, strict_seed=True must never try it.
    env = _SequencedFakeRoboTwinEnv({100001: (True, False), 100002: (True, True)})
    with pytest.raises(ValueError, match=r"Strict seed 100001 rejected.*3 attempt"):
        _find_admissible_seed(env, {}, 100001, strict_seed=True, strict_retries=3)
    assert env.tried_seeds == [100001, 100001, 100001]
    assert env.close_count == 3


def test_robotwin_non_strict_seed_preserves_sequential_fallback() -> None:
    env = _SequencedFakeRoboTwinEnv({100001: (True, False), 100002: (True, True)})
    seed, info = _find_admissible_seed(env, {}, 100001, strict_seed=False, max_attempts=5)
    assert seed == 100002
    assert info == {"seed": 100002, "attempt": 2}
    assert env.tried_seeds == [100001, 100002]
    assert env.close_count == 2


def test_robotwin_server_parser_strict_seed_flag() -> None:
    base = [
        "--native-root", "/tmp/rt",
        "--task", "stack_blocks_two",
        "--seed", "42",
        "--run-id", "run_1",
        "--output-dir", "/tmp/out",
    ]
    assert robotwin_parser().parse_args(base).strict_seed is False
    assert robotwin_parser().parse_args([*base, "--strict-seed"]).strict_seed is True
    assert robotwin_parser().parse_args([*base, "--no-strict-seed"]).strict_seed is False


def test_robotwin_plan_strict_seed_and_pythonhashseed_without_vulkan_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ROBOTWIN_VULKAN_DIR", raising=False)
    native_root = tmp_path / "robotwin_src"
    (native_root / "envs").mkdir(parents=True)
    (native_root / "envs" / "stack_blocks_two.py").write_text("# stub\n", encoding="utf-8")

    rt = Runtime(
        "robotwin",
        sys.executable,
        "a" * 64,
        "base-venv",
        tmp_path,
        {"native_root": str(native_root)},
        environment={},
    )

    strict_plan = robotwin_dep.plan(
        SimpleNamespace(
            task="stack_blocks_two",
            seed=100007,
            task_config="demo_clean",
            strict_seed=True,
            depth=False,
            host="127.0.0.1",
            port=18783,
        ),
        rt,
        tmp_path / "out_strict",
        "run_strict",
    )
    assert "--strict-seed" in strict_plan.command
    assert "--no-strict-seed" not in strict_plan.command
    assert strict_plan.expected["metadata.resolved_seed"] == 100007
    assert strict_plan.environment["PYTHONHASHSEED"] == "0"

    non_strict_plan = robotwin_dep.plan(
        SimpleNamespace(
            task="stack_blocks_two",
            seed=100007,
            task_config="demo_clean",
            strict_seed=False,
            depth=False,
            host="127.0.0.1",
            port=18783,
        ),
        rt,
        tmp_path / "out_relaxed",
        "run_relaxed",
    )
    assert "--no-strict-seed" in non_strict_plan.command
    assert "--strict-seed" not in non_strict_plan.command
    assert "metadata.resolved_seed" not in non_strict_plan.expected
    assert non_strict_plan.environment["PYTHONHASHSEED"] == "0"


def test_libero_family_and_native_libero_plans_set_pythonhashseed(tmp_path: Path) -> None:
    rt_libero = Runtime("libero-native", sys.executable, "a" * 64, "base-venv", tmp_path, {}, environment={})
    lp_plan = libero_dep.plan(
        SimpleNamespace(task="libero-spatial-0", seed=0, depth=False, host="127.0.0.1", port=18783),
        rt_libero,
        tmp_path / "out_libero",
        "run_libero",
    )
    assert lp_plan.environment["PYTHONHASHSEED"] == "0"

    src = tmp_path / "lp_src"
    src.mkdir()
    rt_family = Runtime(
        "libero-pro",
        sys.executable,
        "b" * 64,
        "base-venv",
        tmp_path,
        {"native_root": str(src)},
        environment={"MUJOCO_GL": "egl"},
    )
    for dep_mod, suite in ((libero_plus_dep, "libero_spatial"), (libero_pro_dep, "libero_spatial_env")):
        plan = dep_mod.plan(
            SimpleNamespace(
                task="0",
                suite=suite,
                init_state_index=0,
                settle_steps=10,
                max_steps=None,
                seed=0,
                depth=False,
                cameras=None,
                host="127.0.0.1",
                port=18782,
            ),
            rt_family,
            tmp_path / f"out_{suite}",
            f"run_{suite}",
        )
        assert plan.environment["PYTHONHASHSEED"] == "0"


def test_libero_pro_verify_assets_requires_all_four_env_suites(tmp_path: Path) -> None:
    fake_checkout = tmp_path / "libero_pro_src"
    libero_root = fake_checkout / "libero" / "libero"
    for sub in ("bddl_files", "init_files", "assets"):
        (libero_root / sub).mkdir(parents=True)
    (fake_checkout / ".git").mkdir()

    required_env_suites = (
        "libero_spatial_env",
        "libero_object_env",
        "libero_goal_env",
        "libero_10_env",
    )
    # Create only 3 of the 4 suites (missing libero_spatial_env).
    for suite_name in required_env_suites[1:]:
        (libero_root / "bddl_files" / suite_name).mkdir(parents=True)
        (libero_root / "init_files" / suite_name).mkdir(parents=True)

    rt = Runtime(
        "libero-pro",
        sys.executable,
        "c" * 64,
        "base-venv",
        tmp_path,
        {"native_root": str(fake_checkout)},
    )

    with (
        patch(
            "pi_rua.envs.adapters._shared.libero.subprocess.check_output",
            side_effect=[LPRO_REVISION, ""],
        ),
        pytest.raises(FileNotFoundError, match=r"libero_spatial_env"),
    ):
        libero_pro_dep.verify_assets(rt)

    # Create bddl_files/libero_spatial_env only (still missing init_files/libero_spatial_env).
    (libero_root / "bddl_files" / "libero_spatial_env").mkdir(parents=True)
    with (
        patch(
            "pi_rua.envs.adapters._shared.libero.subprocess.check_output",
            side_effect=[LPRO_REVISION, ""],
        ),
        pytest.raises(FileNotFoundError, match=r"init_files.*libero_spatial_env"),
    ):
        libero_pro_dep.verify_assets(rt)

    # Create init_files/libero_spatial_env as well -> verify_assets passes!
    (libero_root / "init_files" / "libero_spatial_env").mkdir(parents=True)
    with patch(
        "pi_rua.envs.adapters._shared.libero.subprocess.check_output",
        side_effect=[LPRO_REVISION, ""],
    ):
        result = libero_pro_dep.verify_assets(rt)
    assert result["assets_ok"] is True
    assert result["revision"] == LPRO_REVISION
