"""Tests for RoboTwin expert seed-check fallback in server.py."""

from __future__ import annotations

import pytest

from pi_rua.envs.adapters.robotwin.server import _find_admissible_seed


class _FakeRoboTwinEnv:
    def __init__(self, outcomes: dict[int, tuple[bool, bool]]) -> None:
        self._outcomes = outcomes
        self.tried_seeds: list[int] = []
        self.close_count = 0
        self.plan_success = False
        self._current_task_success = False

    def setup_demo(self, *, now_ep_num: int, seed: int, is_test: bool, **config) -> None:
        self.tried_seeds.append(seed)
        self.plan_success, self._current_task_success = self._outcomes.get(seed, (False, False))

    def play_once(self):
        return {"seed": self.tried_seeds[-1]}

    def check_success(self) -> bool:
        return self._current_task_success

    def close_env(self) -> None:
        self.close_count += 1


def test_find_admissible_seed_accepts_requested_seed_immediately():
    env = _FakeRoboTwinEnv({100001: (True, True)})
    seed, info = _find_admissible_seed(env, {}, 100001, max_attempts=5)
    assert seed == 100001
    assert info == {"seed": 100001}
    assert env.tried_seeds == [100001]
    assert env.close_count == 1


def test_find_admissible_seed_falls_back_sequentially():
    env = _FakeRoboTwinEnv(
        {
            100001: (True, False),   # planning ok, physics failed
            100002: (False, False),  # planning failed
            100003: (True, True),    # admissible
        }
    )
    seed, info = _find_admissible_seed(env, {}, 100001, max_attempts=5)
    assert seed == 100003
    assert info == {"seed": 100003}
    assert env.tried_seeds == [100001, 100002, 100003]
    assert env.close_count == 3


def test_find_admissible_seed_raises_after_budget_exhausted():
    env = _FakeRoboTwinEnv({100001: (True, False), 100002: (False, False)})
    with pytest.raises(ValueError, match=r"No admissible seed found in \[100001, 100003\]"):
        _find_admissible_seed(env, {}, 100001, max_attempts=3)
    assert env.tried_seeds == [100001, 100002, 100003]
    assert env.close_count == 3
