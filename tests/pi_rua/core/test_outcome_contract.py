"""Unit tests for the unified Harness outcome contract (Milestone 2a §4.1)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pi_rua.envs.adapters.base import EpisodeOutcome
from pi_rua.envs.adapters.i2rt.session import I2rtSession
from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession
from pi_rua.envs.adapters.robolab.session import Session as RoboLabSession
from pi_rua.envs.services.environment.client import ExecutionUncertain
from pi_rua.runtime.agents.contracts import AgentResult
from pi_rua.runtime.artifacts.run import OUTCOME_CONTRACT_VERSION, build_run_result
from pi_rua.runtime.provider.recording.exchanges import get_model_exchange_failure
from pi_rua.runtime.runner import _finalize_run, _result_exit_code


class _FakeEnv:
    def __init__(self, *, uncertain: bool = False) -> None:
        self.uncertain = uncertain

    def reconcile(self):
        return None

    def close(self) -> None:
        pass


class _FakeEpisode:
    def __init__(
        self,
        *,
        task_success,
        uncertain: bool = False,
        finished: bool = False,
        finish_request: dict | None = None,
        extra_outcome: dict | None = None,
        finalize_error: Exception | None = None,
    ) -> None:
        self.task_success = task_success
        self.env = _FakeEnv(uncertain=uncertain)
        self.finished = finished
        self.finish_request = finish_request
        self.extra_outcome = dict(extra_outcome or {})
        self.finalize_error = finalize_error
        self.storage_errors: dict[str, str] = {}
        self.finalized_reason: str | None = None

    def finalize(self, *, reason: str) -> dict:
        if self.finalize_error is not None:
            raise self.finalize_error
        self.finalized_reason = reason
        return {"stop_reason": reason, "steps": 10, **self.extra_outcome}

    def close(self) -> None:
        pass


class _DummyContext:
    def __init__(self) -> None:
        self.args = SimpleNamespace()


class _FakeExecutor:
    def __init__(self, close_error: Exception | None = None) -> None:
        self.close_error = close_error

    def close(self) -> None:
        if self.close_error is not None:
            raise self.close_error


class _FakeSubscriptions:
    def __init__(self) -> None:
        self.errors: dict[str, str] = {}

    def close(self) -> None:
        pass


class _FakeArtifacts:
    def close(self) -> None:
        pass

    def status(self) -> dict:
        return {"failed": 0, "pending": 0, "close_error": None}


class _FixedIntegrationSession:
    def __init__(self, outcome: EpisodeOutcome | Exception) -> None:
        self._outcome = outcome

    def finalize(self, *, agent_result, error) -> EpisodeOutcome:
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _make_args(integration: str = "robouse") -> SimpleNamespace:
    return SimpleNamespace(
        integration=integration,
        agent_backend="codex",
        model="deepseek-chat",
        task="libero-goal-7",
        instruction="turn on stove",
        max_turns=50,
        episode_timeout_s=3600,
        reasoning_effort=None,
        _episode_identity={"metadata": {"task_id": "libero-goal-7", "seed": 0}},
    )


class OutcomeContractTests(unittest.TestCase):
    def _make_session(self, **kwargs) -> PreparedEpisodeSession:
        sess = PreparedEpisodeSession(_DummyContext(), configure_tools=lambda _s: ())
        sess.episode = _FakeEpisode(**kwargs)
        return sess

    def test_episode_outcome_invariants_enforced_at_construction(self) -> None:
        with self.assertRaises(ValueError):
            EpisodeOutcome(success=False, accepted=True, failure_category="agent_error")
        with self.assertRaises(ValueError):
            EpisodeOutcome(success=False, accepted=True, failure_category="user_interrupted")
        with self.assertRaises(ValueError):
            EpisodeOutcome(success=None, accepted=True)
        with self.assertRaises(ValueError):
            EpisodeOutcome(success=True, accepted=True, failure_category="agent_stopped_early")
        with self.assertRaises(ValueError):
            EpisodeOutcome(success=False, accepted=True, retryable=True)

    def test_agent_error_never_produces_accepted_true_when_task_not_succeeded(self) -> None:
        sess = self._make_session(task_success=False)
        res = sess.finalize(
            agent_result=AgentResult(success=False, error="RuntimeError: boom"),
            error="Agent crashed: RuntimeError: boom",
        )
        self.assertFalse(res.accepted)
        self.assertIsNone(res.success)
        self.assertFalse(res.retryable)
        self.assertEqual(res.failure_category, "agent_error")

    def test_non_accepted_stop_reasons_cannot_leak_as_accepted_true(self) -> None:
        for stop_reason in ("provider_error", "execution_uncertain", "user_interrupted", "agent_error"):
            sess = self._make_session(task_success=False)
            res = sess.finalize(agent_result=AgentResult(success=False, stop_reason=stop_reason), error=None)
            self.assertFalse(res.accepted, f"{stop_reason} must not be accepted=True")
            self.assertFalse(res.retryable)

    def test_valid_task_failure_is_accepted_without_error(self) -> None:
        sess = self._make_session(task_success=False)
        res = sess.finalize(
            agent_result=AgentResult(success=True, stop_reason="agent_stopped_early"),
            error=None,
        )
        self.assertTrue(res.accepted)
        self.assertIs(res.success, False)
        self.assertFalse(res.retryable)
        self.assertEqual(res.failure_category, "agent_stopped_early")

    def test_native_budget_survives_late_client_error_or_interrupt(self) -> None:
        for sealed in (True, False):
            sess = self._make_session(task_success=False, finished=sealed,
                                      extra_outcome={"native_outcome": "budget_exhausted"})
            result = sess.finalize(agent_result=AgentResult(success=False), error=None)
            self.assertTrue(result.accepted)
            self.assertEqual(result.failure_category, "budget_exhausted")
        sess = self._make_session(task_success=False, extra_outcome={"native_outcome": "budget_exhausted"})
        result = sess.finalize(agent_result=AgentResult(success=False), error="worker crashed")
        self.assertTrue(result.accepted)
        self.assertFalse(result.retryable)
        self.assertEqual(result.failure_category, "budget_exhausted")
        sess = self._make_session(task_success=False, extra_outcome={"native_outcome": "budget_exhausted"})
        result = sess.finalize(agent_result=AgentResult(success=False, stop_reason="interrupted"), error=None)
        self.assertTrue(result.accepted)
        self.assertEqual(result.failure_category, "budget_exhausted")

    def test_user_interrupt_produces_unaccepted_user_interrupted_and_exit_130(self) -> None:
        for err_msg, stop_reason in (
            ("Interrupted by user (Ctrl-C)", "interrupted"),
            ("KeyboardInterrupt: sigint", None),
        ):
            sess = self._make_session(task_success=False)
            res = sess.finalize(agent_result=AgentResult(success=False, stop_reason=stop_reason), error=err_msg)
            self.assertFalse(res.accepted)
            self.assertIsNone(res.success)
            self.assertFalse(res.retryable)
            self.assertEqual(res.failure_category, "user_interrupted")
            self.assertEqual(_result_exit_code(outcome=res, task_success=res.success, agent_result=None, error_msg=err_msg), 130)

    def test_sealed_success_and_sealed_task_failure_both_survive_late_interrupt_or_error(self) -> None:
        # Sealed success survives late interrupt
        sess_ok = self._make_session(task_success=True, finished=True, finish_request={"reason": "completion_claimed"})
        res_ok = sess_ok.finalize(
            agent_result=AgentResult(success=False, stop_reason="interrupted", error="late error"),
            error="Interrupted by user (Ctrl-C)",
        )
        self.assertTrue(res_ok.accepted)
        self.assertIs(res_ok.success, True)
        self.assertIsNone(res_ok.failure_category)
        self.assertEqual(_result_exit_code(outcome=res_ok, task_success=True, agent_result=None, error_msg="late error"), 0)

        # Sealed task_failure ALSO survives late interrupt/error (no survivorship bias!)
        sess_fail = self._make_session(task_success=False, finished=True, finish_request={"reason": "completion_claimed"})
        res_fail = sess_fail.finalize(
            agent_result=AgentResult(success=False, stop_reason="interrupted", error="late error"),
            error="Interrupted by user (Ctrl-C)",
        )
        self.assertTrue(res_fail.accepted)
        self.assertIs(res_fail.success, False)
        self.assertEqual(res_fail.failure_category, "completion_claimed")
        self.assertEqual(_result_exit_code(outcome=res_fail, task_success=False, agent_result=None, error_msg="late error"), 1)

    def test_execution_uncertain_is_never_retryable_and_emits_top_level_flag(self) -> None:
        sess = self._make_session(task_success=None, uncertain=True)
        res = sess.finalize(agent_result=AgentResult(success=False), error=None)
        self.assertFalse(res.accepted)
        self.assertFalse(res.retryable)
        self.assertEqual(res.failure_category, "execution_uncertain")
        self.assertTrue(res.metadata.get("execution_uncertain"))
        self.assertEqual(_result_exit_code(outcome=res, task_success=None, agent_result=None, error_msg=None), 1)

        rec = build_run_result(_make_args(), agent_result=None, error_msg=None, elapsed_s=1.0, outcome=res)
        self.assertTrue(rec["execution_uncertain"])
        self.assertEqual(rec["outcome_contract_version"], OUTCOME_CONTRACT_VERSION)

    def test_i2rt_sealed_finish_survives_late_agent_error(self) -> None:
        context = _DummyContext()
        sess = I2rtSession(context, configure_tools=lambda _s: ())
        sess.episode = SimpleNamespace(
            description=SimpleNamespace(metadata={"mode": "preview_only"}),
            finished=True,
            outcome={"task_success": None, "reason": "preview_complete", "physical_task_evaluated": False},
        )

        result = sess.finalize(
            agent_result=AgentResult(success=False, error="late provider error"),
            error="late provider error",
        )

        self.assertFalse(result.accepted)
        self.assertIsNone(result.success)
        self.assertEqual(result.failure_category, "preview_only")
        self.assertEqual(result.metadata["reason"], "preview_complete")

    def test_robolab_preserves_interrupted_agent_error_and_uncertain(self) -> None:
        # Ctrl-C on robolab with native metadata failure_category="episode_incomplete" must stay user_interrupted
        sess = RoboLabSession(_DummyContext(), configure_tools=lambda _s: ())
        sess.episode = _FakeEpisode(task_success=None, extra_outcome={"failure_category": "episode_incomplete"})
        res_int = sess.finalize(
            agent_result=AgentResult(success=False, stop_reason="interrupted"),
            error="Interrupted by user (Ctrl-C)",
        )
        self.assertFalse(res_int.accepted)
        self.assertEqual(res_int.failure_category, "user_interrupted")

        # environment_error forces accepted=False, success=None
        sess_env = RoboLabSession(_DummyContext(), configure_tools=lambda _s: ())
        sess_env.episode = _FakeEpisode(task_success=False, extra_outcome={"failure_category": "environment_error"})
        res_env = sess_env.finalize(agent_result=AgentResult(success=True, stop_reason="agent_stopped_early"), error=None)
        self.assertFalse(res_env.accepted)
        self.assertIsNone(res_env.success)
        self.assertEqual(res_env.failure_category, "environment_error")

        # ExecutionUncertain exception emits execution_uncertain
        sess_unc = RoboLabSession(_DummyContext(), configure_tools=lambda _s: ())
        sess_unc.episode = _FakeEpisode(task_success=None, finalize_error=ExecutionUncertain("lost ack"))
        res_unc = sess_unc.finalize(agent_result=AgentResult(success=False), error=None)
        self.assertFalse(res_unc.accepted)
        self.assertEqual(res_unc.failure_category, "execution_uncertain")
        self.assertTrue(res_unc.metadata.get("execution_uncertain"))

    def test_finalize_run_provider_http_status_classification_and_no_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def run_case(
                *,
                session_outcome: EpisodeOutcome | Exception,
                agent_result: AgentResult,
                allow_automatic_retry: bool = True,
                executor_error: Exception | None = None,
            ):
                sdir = Path(tmp) / f"sess_{id(agent_result)}_{allow_automatic_retry}"
                sdir.mkdir(parents=True, exist_ok=True)
                assembly = SimpleNamespace(
                    executor=_FakeExecutor(close_error=executor_error),
                    observation_profile=None,
                    integration_session=_FixedIntegrationSession(session_outcome),
                    allow_automatic_retry=allow_automatic_retry,
                    artifacts=_FakeArtifacts(),
                    session_dir=sdir,
                )
                return _finalize_run(assembly, _FakeSubscriptions(), _make_args(), agent_result, None, 0.0)

            # 1. HTTP 401 -> authentication_error, non-retryable, exit 1
            r401 = run_case(
                session_outcome=EpisodeOutcome(success=None, accepted=False, failure_category="agent_error"),
                agent_result=AgentResult(provider_error="HTTP 401", provider_http_status=401),
            )
            self.assertEqual(r401.record["failure_category"], "authentication_error")
            self.assertFalse(r401.record["retryable"])
            self.assertEqual(r401.exit_code, 1)

            # 2. HTTP 403 -> permission_error, non-retryable
            r403 = run_case(
                session_outcome=EpisodeOutcome(success=None, accepted=False, failure_category="agent_error"),
                agent_result=AgentResult(provider_error="HTTP 403", provider_http_status=403),
            )
            self.assertEqual(r403.record["failure_category"], "permission_error")
            self.assertFalse(r403.record["retryable"])

            # 3. HTTP 400 / 402 / 404 -> non-retryable
            for status, expected_cat in ((400, "provider_client_error"), (402, "quota_exceeded"), (404, "config_error")):
                rx = run_case(
                    session_outcome=EpisodeOutcome(success=None, accepted=False, failure_category="agent_error"),
                    agent_result=AgentResult(provider_error=f"HTTP {status}", provider_http_status=status),
                )
                self.assertEqual(rx.record["failure_category"], expected_cat)
                self.assertFalse(rx.record["retryable"])

            # 4. HTTP 429 & 503 -> retryable (exit 75), unless allow_automatic_retry=False
            r429 = run_case(
                session_outcome=EpisodeOutcome(success=None, accepted=False, failure_category="agent_error"),
                agent_result=AgentResult(provider_error="HTTP 429", provider_http_status=429),
            )
            self.assertEqual(r429.record["failure_category"], "rate_limit")
            self.assertTrue(r429.record["retryable"])
            self.assertEqual(r429.exit_code, 75)

            r429_no_retry = run_case(
                session_outcome=EpisodeOutcome(success=None, accepted=False, failure_category="agent_error"),
                agent_result=AgentResult(provider_error="HTTP 429", provider_http_status=429),
                allow_automatic_retry=False,
            )
            self.assertFalse(r429_no_retry.record["retryable"])
            self.assertEqual(r429_no_retry.exit_code, 1)

            # 5. provider_error MUST NOT clobber execution_uncertain, session_finalize_failed, or accepted task_failure!
            r_unc = run_case(
                session_outcome=EpisodeOutcome(
                    success=None, accepted=False, retryable=False,
                    failure_category="execution_uncertain", metadata={"execution_uncertain": True},
                ),
                agent_result=AgentResult(provider_error="HTTP 503", provider_http_status=503),
            )
            self.assertEqual(r_unc.record["failure_category"], "execution_uncertain")
            self.assertFalse(r_unc.record["retryable"])
            self.assertTrue(r_unc.record["execution_uncertain"])

            r_fin_fail = run_case(
                session_outcome=RuntimeError("finalize boom"),
                agent_result=AgentResult(provider_error="HTTP 503", provider_http_status=503),
            )
            self.assertEqual(r_fin_fail.record["failure_category"], "session_finalize_failed")
            self.assertFalse(r_fin_fail.record["retryable"])

            r_sealed_fail = run_case(
                session_outcome=EpisodeOutcome(success=False, accepted=True, failure_category="completion_claimed"),
                agent_result=AgentResult(provider_error="HTTP 503", provider_http_status=503),
            )
            self.assertTrue(r_sealed_fail.record["accepted"])
            self.assertIs(r_sealed_fail.record["task_success"], False)
            self.assertFalse(r_sealed_fail.record["retryable"])

            # 6. executor.close() failure -> execution_uncertain with retryable=False and exit 1
            r_exec_fail = run_case(
                session_outcome=EpisodeOutcome(success=True, accepted=True),
                agent_result=AgentResult(success=True),
                executor_error=RuntimeError("drain failed"),
            )
            self.assertEqual(r_exec_fail.record["failure_category"], "execution_uncertain")
            self.assertFalse(r_exec_fail.record["retryable"])
            self.assertTrue(r_exec_fail.record["execution_uncertain"])
            self.assertEqual(r_exec_fail.exit_code, 1)

    def test_get_model_exchange_failure_reports_structured_http_status(self) -> None:
        detail, status = get_model_exchange_failure(
            [{"index": 0, "complete": False, "status": 401, "error": "Unauthorized"}]
        )
        self.assertIsNotNone(detail)
        self.assertEqual(status, 401)

        detail2, status2 = get_model_exchange_failure(
            [{"index": 0, "complete": False, "http_status": 403, "error": "Forbidden"}]
        )
        self.assertIsNotNone(detail2)
        self.assertEqual(status2, 403)

    def test_prepared_episode_fallback_for_ended_state_without_native_outcome(self) -> None:
        # Native ended with remaining_steps=0 falls back to budget_exhausted (even if stop_reason="" or late max_turns)
        sess_zero = self._make_session(task_success=False)
        sess_zero.episode.state = SimpleNamespace(ended=True, metadata={"stop_reason": ""})
        sess_zero.episode.remaining_steps = 0
        res_zero = sess_zero.finalize(agent_result=AgentResult(success=False, stop_reason="max_turns"), error=None)
        self.assertTrue(res_zero.accepted)
        self.assertIs(res_zero.success, False)
        self.assertEqual(res_zero.failure_category, "budget_exhausted")

        # Native ended with remaining_steps > 0 falls back to native_end
        sess_end = self._make_session(task_success=False)
        sess_end.episode.state = SimpleNamespace(ended=True, metadata={})
        sess_end.episode.remaining_steps = 12
        res_end = sess_end.finalize(agent_result=AgentResult(success=False), error=None)
        self.assertTrue(res_end.accepted)
        self.assertIs(res_end.success, False)
        self.assertEqual(res_end.failure_category, "native_end")

    def test_adapter_finish_budget_exhausted_for_libero_robotwin_and_calvin(self) -> None:
        from pi_rua.envs.adapters.calvin.adapter import SequentialChainEpisode
        from pi_rua.envs.adapters.libero_plus.adapter import LiberoAdapter
        from pi_rua.envs.adapters.robotwin.adapter import RoboTwinAdapter

        # 1. LiberoAdapter: exhausted failure -> budget_exhausted; success at max_steps / early stop -> no budget_exhausted
        lib = object.__new__(LiberoAdapter)
        lib.outcome = None
        lib.ended = False
        lib.success = False
        lib.steps = 300
        lib.max_steps = 300
        lib.metadata = {"benchmark": "libero_goal", "init_state_index": 0}
        out_lib = lib.finish("agent_stopped_early")
        self.assertEqual(out_lib["native_outcome"], "budget_exhausted")
        self.assertFalse(out_lib["task_success"])

        lib_ok = object.__new__(LiberoAdapter)
        lib_ok.outcome = None
        lib_ok.ended = True
        lib_ok.success = True
        lib_ok.steps = 300
        lib_ok.max_steps = 300
        lib_ok.metadata = {"benchmark": "libero_goal", "init_state_index": 0}
        self.assertNotIn("native_outcome", lib_ok.finish("completion_claimed"))

        lib_early = object.__new__(LiberoAdapter)
        lib_early.outcome = None
        lib_early.ended = False
        lib_early.success = False
        lib_early.steps = 120
        lib_early.max_steps = 300
        lib_early.metadata = {"benchmark": "libero_goal", "init_state_index": 0}
        self.assertNotIn("native_outcome", lib_early.finish("agent_stopped_early"))

        # 2. RoboTwinAdapter: exhausted failure -> budget_exhausted; success at step_lim -> no budget_exhausted
        rt = object.__new__(RoboTwinAdapter)
        rt.outcome = None
        rt.finished = False
        rt.env = SimpleNamespace(eval_success=False, take_action_cnt=250, step_lim=250)
        out_rt = rt.finish("agent_stopped_early")
        self.assertEqual(out_rt["native_outcome"], "budget_exhausted")
        self.assertFalse(out_rt["task_success"])

        rt_ok = object.__new__(RoboTwinAdapter)
        rt_ok.outcome = None
        rt_ok.finished = False
        rt_ok.env = SimpleNamespace(eval_success=True, take_action_cnt=250, step_lim=250)
        self.assertNotIn("native_outcome", rt_ok.finish("completion_claimed"))

        # 3. CALVIN SequentialChainEpisode emits native_outcome='budget_exhausted' on subtask_budget_exhausted
        cal = object.__new__(SequentialChainEpisode)
        cal.outcome = None
        cal.ended = True
        cal.subtasks = ["a", "b"]
        cal.chain_completed_len = 1
        cal.subtask_results = [{"passed": True}, {"passed": False}]
        cal.advance_mode = "agent_finish"
        cal.oracle_assisted = False
        cal.steps = 360
        cal.subtask_max_steps = 360
        cal._end_reason = "subtask_budget_exhausted"
        out_cal = cal.finish("subtask_budget_exhausted")
        self.assertEqual(out_cal["native_outcome"], "budget_exhausted")
        self.assertFalse(out_cal["task_success"])

    def test_robodojo_adapter_clean_stop_final_check_and_budget_exhausted(self) -> None:
        try:
            from pi_rua.envs.adapters.robodojo.environment.adapter import Adapter as RoboDojoAdapter
        except ModuleNotFoundError as exc:
            self.skipTest(f"optional robodojo dependency missing: {exc}")

        class _FakeRewardMgr:
            def __init__(self, score: float) -> None:
                self._score = score
                self.final_checked = False

            def get_reward(self, *, final_check: bool = False):
                self.final_checked = final_check
                return [self._score]

            def get_score(self):
                return [self._score * 100.0]

        def _make_rd(*, steps: int, end_flag: bool, score: float = 0.0):
            rd = object.__new__(RoboDojoAdapter)
            rd.sealed = False
            rd.started = True
            rd.slot = 0
            rd.stop_reason = None
            rd.finish_request = None
            rd.output = Path("/tmp")
            rm = _FakeRewardMgr(score)
            rd.env = SimpleNamespace(
                step_lim=200,
                take_action_cnt=[steps],
                success=[False],
                end_flag=[end_flag],
                reward_manager=rm,
                save_video=lambda *a, **kw: None,
            )
            return rd, rm

        # Clean early stops (agent_stopped_early, session_finished) run final_check
        for reason in ("agent_stopped_early", "session_finished"):
            rd_stop, rm_stop = _make_rd(steps=40, end_flag=False)
            out_rd = rd_stop.finish(reason, status=None)
            self.assertTrue(rm_stop.final_checked, msg=f"{reason} should run final_check")
            self.assertIs(out_rd["task_success"], False)
            self.assertNotIn("native_outcome", out_rd)

        # Fault stops (user_interrupted, agent_error) must NOT run final_check
        for reason in ("user_interrupted", "agent_error"):
            rd_fault, rm_fault = _make_rd(steps=40, end_flag=False)
            out_fault = rd_fault.finish(reason, status=None)
            self.assertFalse(rm_fault.final_checked, msg=f"{reason} must not run final_check")
            self.assertIsNone(out_fault["task_success"])

        # Native truncation emits native_outcome='budget_exhausted'
        rd_trunc, _ = _make_rd(steps=200, end_flag=True)
        out_rd_trunc = rd_trunc.finish("budget_exhausted", status=None)
        self.assertEqual(out_rd_trunc["native_outcome"], "budget_exhausted")


if __name__ == "__main__":
    unittest.main()
