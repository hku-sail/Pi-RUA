"""Contract and motion tests for gripper default steps and settle-aware early stopping."""

from __future__ import annotations

import inspect
import json
import unittest
from types import SimpleNamespace

from pydantic import BaseModel

from pi_rua.core.contracts import (
    ActionReply,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    Pose,
    RequestIdentity,
    StepReceipt,
)
from pi_rua.embodied.manipulation.contracts import (
    DEFAULT_GRIPPER_STEPS,
    MAX_GRIPPER_STEPS,
    GripperRequest,
    HoldRequest,
)
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.embodied.manipulation.provider import GripperTools, tool_specs
from pi_rua.embodied.presentation import compact_embodied_tool_payload as compact_tool_payload
from pi_rua.runtime.tools.presentation import receipt_summary


class _FakeGripperBackend:
    """Minimal deterministic backend driving scripted per-step gripper openings."""

    def __init__(
        self,
        openings_by_arm: dict[str, list[float]],
        *,
        opening_models: dict | None = None,
        metric_by_arm: dict[str, list[float | None]] | None = None,
        gripper_capability: str = "continuous",
        reject_at_step: int | None = None,
        initial_commands: dict[str, float] | None = None,
    ) -> None:
        self._openings = {name: list(seq) for name, seq in openings_by_arm.items()}
        self._metrics = {name: list(seq) for name, seq in (metric_by_arm or {}).items()}
        self._step_idx = 0
        self._reject_at_step = reject_at_step
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=name,
                    control_frame="world",
                    grasp_site_description="test",
                    rotation_radius_m=0.15,
                    control=ArmControlCapabilities(commands=["pose"], gripper=gripper_capability),
                )
                for name in openings_by_arm
            ],
            cameras=[],
            control_frequency_hz=20.0,
            max_episode_steps=200,
            metadata={"gripper_opening_models": opening_models} if opening_models else {},
        )
        init_cmds = (
            dict(initial_commands)
            if initial_commands is not None
            else {name: self._openings[name][0] for name in openings_by_arm}
        )
        self._state = self._make_state(0, init_cmds)

    def _make_state(self, step: int, commands: dict[str, float]) -> EnvironmentState:
        arms = {}
        for name, seq in self._openings.items():
            val = seq[min(step, len(seq) - 1)]
            meta = {}
            if name in self._metrics:
                mseq = self._metrics[name]
                mval = mseq[min(step, len(mseq) - 1)]
                if mval is not None:
                    meta["gripper_opening_m"] = mval
            arms[name] = ArmState(
                control_pose=Pose(position=(0.0, 0.0, 1.0), quaternion=(1.0, 0.0, 0.0, 0.0)),
                joints=[],
                gripper=val,
                gripper_command=commands[name],
                metadata=meta,
            )
        return EnvironmentState(arms=arms, state_version=step, native_steps=step, ended=False)

    def read_state(self) -> EnvironmentState:
        return self._state.model_copy(deep=True)

    def step_pose(self, command) -> StepReceipt:
        next_idx = self._step_idx + 1
        if self._reject_at_step is not None and next_idx == self._reject_at_step:
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics={"reason": "ik_failed", "arm": next(iter(self._openings))},
            )
        self._step_idx = next_idx
        commands = {name: arm_cmd.gripper for name, arm_cmd in command.arms.items()}
        self._state = self._make_state(self._step_idx, commands)
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={})


class GripperSettleAndDefaultsTests(unittest.TestCase):
    @staticmethod
    def _affine_model() -> dict:
        return {
            "kind": "affine_pad_gap_v1",
            "min_opening_m": 0.0,
            "max_opening_m": 0.08,
            "closed_command": 0.0,
            "command_offset_m": 0.0,
            "command_scale_m": 0.08,
        }

    def test_defaults_and_tool_schema_and_handler_contract(self) -> None:
        self.assertEqual(DEFAULT_GRIPPER_STEPS, 16)
        self.assertEqual(MAX_GRIPPER_STEPS, 16)
        req = GripperRequest(arms=["arm"], action="grasp")
        self.assertEqual(req.steps, 16)

        specs = {spec.name: spec for spec in tool_specs(["arm"])}
        for name in ("grasp", "release"):
            steps_schema = specs[name].input_schema["properties"]["steps"]
            self.assertEqual(steps_schema["default"], 16)
            self.assertEqual(steps_schema["maximum"], 16)
            self.assertIn("gripper_settled", specs[name].description)
            self.assertIn("opening_reached/opening_stalled", specs[name].description)
            self.assertIn("opening_unavailable", specs[name].description)
            handler_default = inspect.signature(getattr(GripperTools, name)).parameters["steps"].default
            self.assertEqual(handler_default, 16)
        self.assertIn("<=3 cm", specs["move"].description)

    def test_wide_object_clamps_and_stops_early(self) -> None:
        backend = _FakeGripperBackend({"arm": [1.0, 0.91, 0.82, 0.78, 0.78, 0.78, 0.78, 0.78]})
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb["stop_reason"], "gripper_settled")
        self.assertEqual(fb["steps_executed"], 5)
        self.assertTrue(fb["arms"]["arm"]["settled"])

    def test_default_steps_settles_empirical_thin_empty_closure_curve(self) -> None:
        # Mirrors LIBERO Panda curve: 8->0.268, 10->0.103, 12->0.050, 14->0.018, 15->0.016, 16->0.016
        curve = [1.0, 0.92, 0.83, 0.73, 0.63, 0.52, 0.42, 0.34, 0.268, 0.18, 0.103, 0.072, 0.050, 0.030, 0.018, 0.016, 0.016]
        backend_short = _FakeGripperBackend({"arm": curve})
        fb_short = MotionExecutor(backend_short).gripper(GripperRequest(arms=["arm"], action="grasp", steps=8))
        self.assertEqual(fb_short["stop_reason"], "requested_step_budget")
        self.assertEqual(fb_short["steps_executed"], 8)
        self.assertFalse(fb_short["arms"]["arm"]["settled"])

        # Default GripperRequest (omitted steps -> 16) settles cleanly without explicit override
        backend_default = _FakeGripperBackend({"arm": curve})
        fb_default = MotionExecutor(backend_default).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb_default["stop_reason"], "gripper_settled")
        self.assertEqual(fb_default["steps_executed"], 16)
        self.assertTrue(fb_default["arms"]["arm"]["settled"])

    def test_normalized_full_release_settles_early(self) -> None:
        curve = [0.12, 0.35, 0.62, 0.85, 0.99, 0.99, 0.99, 0.99]
        backend = _FakeGripperBackend({"arm": curve})
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="release"))
        self.assertEqual(fb["stop_reason"], "gripper_settled")
        self.assertEqual(fb["steps_executed"], 6)
        self.assertTrue(fb["arms"]["arm"]["settled"])

    def test_startup_actuator_latency_does_not_false_trigger_early_stop(self) -> None:
        curve = [1.0, 1.0, 1.0, 1.0, 0.85, 0.65, 0.45, 0.40, 0.40, 0.40, 0.40]
        backend = _FakeGripperBackend({"arm": curve})
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb["stop_reason"], "gripper_settled")
        self.assertEqual(fb["steps_executed"], 9)
        self.assertTrue(fb["arms"]["arm"]["settled"])

    def test_already_clamped_static_fallback_stops_at_step_8_only_when_already_closing(self) -> None:
        # Already gripping a thick object with closing preload (initial_command=0.0) and zero drift -> settles at step 8
        backend = _FakeGripperBackend({"arm": [0.75] * 16}, initial_commands={"arm": 0.0})
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb["stop_reason"], "gripper_settled")
        self.assertEqual(fb["steps_executed"], 8)
        self.assertTrue(fb["arms"]["arm"]["settled"])

        # Reversing from an open command (initial_command=1.0) with long startup latency must NOT false-settle at step 8
        backend_reversing = _FakeGripperBackend({"arm": [0.75] * 16}, initial_commands={"arm": 1.0})
        fb_rev = MotionExecutor(backend_reversing).gripper(GripperRequest(arms=["arm"], action="grasp", steps=10))
        self.assertEqual(fb_rev["stop_reason"], "requested_step_budget")
        self.assertEqual(fb_rev["steps_executed"], 10)
        self.assertFalse(fb_rev["arms"]["arm"]["settled"])

    def test_release_reversing_closing_preload_does_not_prematurely_settle_at_step_6(self) -> None:
        # Reproduces QWEN/DS/GPT libero-10-0 thick-can release preload reversal (~6 slow steps before opening)
        curve = [
            0.780, 0.781, 0.782, 0.783, 0.784, 0.785, 0.786,
            0.805, 0.850, 0.905, 0.945, 0.960, 0.968, 0.973, 0.974, 0.974, 0.974,
        ]
        backend = _FakeGripperBackend({"arm": curve}, initial_commands={"arm": 0.0})
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="release"))
        self.assertEqual(fb["stop_reason"], "gripper_settled")
        self.assertGreaterEqual(fb["steps_executed"], 12)
        self.assertTrue(fb["arms"]["arm"]["settled"])
        self.assertGreaterEqual(backend.read_state().arms["arm"].gripper, 0.95)

    def test_release_jammed_mid_travel_reports_budget_not_settled(self) -> None:
        # If release stays blocked at g=0.78 for the full budget, never lie and claim gripper_settled
        backend = _FakeGripperBackend({"arm": [0.78] * 17}, initial_commands={"arm": 0.0})
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="release"))
        self.assertEqual(fb["stop_reason"], "requested_step_budget")
        self.assertEqual(fb["steps_executed"], 16)
        self.assertFalse(fb["arms"]["arm"]["settled"])

    def test_grasp_slow_creep_from_partial_open_does_not_hit_static_fallback(self) -> None:
        # Reproduces GPT object-1 slow start (0.6115 -> 0.6003 over 6 steps, total_drift=0.0112 > 0.003)
        curve = [
            0.6115, 0.6095, 0.6075, 0.6055, 0.6035, 0.6018, 0.6003,
            0.590, 0.560, 0.500, 0.440, 0.400, 0.400, 0.400, 0.400,
        ]
        backend = _FakeGripperBackend({"arm": curve}, initial_commands={"arm": 0.0})
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb["stop_reason"], "gripper_settled")
        self.assertEqual(fb["steps_executed"], 13)
        self.assertTrue(fb["arms"]["arm"]["settled"])
        self.assertAlmostEqual(backend.read_state().arms["arm"].gripper, 0.400)

    def test_empty_grasp_and_full_release_near_limit_tail_settle_before_budget(self) -> None:
        # Mirrors LIBERO exponential tail near 0.0 (deltas 0.008 -> 0.007 <= 0.010 inside <= 0.05)
        empty_grasp = [
            1.0, 0.92, 0.83, 0.73, 0.63, 0.52, 0.42, 0.34,
            0.268, 0.18, 0.103, 0.068, 0.044, 0.036, 0.029, 0.0274, 0.0274,
        ]
        fb_g = MotionExecutor(_FakeGripperBackend({"arm": empty_grasp}, initial_commands={"arm": 1.0})).gripper(
            GripperRequest(arms=["arm"], action="grasp")
        )
        self.assertEqual(fb_g["stop_reason"], "gripper_settled")
        self.assertEqual(fb_g["steps_executed"], 14)
        self.assertTrue(fb_g["arms"]["arm"]["settled"])

        full_release = [
            0.02, 0.10, 0.20, 0.31, 0.43, 0.55, 0.66, 0.76,
            0.84, 0.90, 0.935, 0.956, 0.964, 0.971, 0.9726, 0.9726, 0.9726,
        ]
        fb_r = MotionExecutor(_FakeGripperBackend({"arm": full_release}, initial_commands={"arm": 0.0})).gripper(
            GripperRequest(arms=["arm"], action="release")
        )
        self.assertEqual(fb_r["stop_reason"], "gripper_settled")
        self.assertEqual(fb_r["steps_executed"], 13)
        self.assertTrue(fb_r["arms"]["arm"]["settled"])

    def test_thin_rim_grasp_still_requires_strict_delta_tolerance(self) -> None:
        # Thin bowl rim settles around g ~ 0.10 (> 0.05 target tol): 0.007/step must NOT trigger near-target tol
        thin_rim = [
            1.0, 0.88, 0.74, 0.60, 0.46, 0.33, 0.23, 0.16,
            0.130, 0.123, 0.116, 0.109, 0.108, 0.107, 0.107, 0.107,
        ]
        fb = MotionExecutor(_FakeGripperBackend({"arm": thin_rim}, initial_commands={"arm": 1.0})).gripper(
            GripperRequest(arms=["arm"], action="grasp")
        )
        self.assertEqual(fb["stop_reason"], "gripper_settled")
        # Must wait until steps 11->12->13 (0.109->0.108->0.107, <= 0.003), not stop at step 10 (0.123->0.116)
        self.assertEqual(fb["steps_executed"], 13)
        self.assertTrue(fb["arms"]["arm"]["settled"])

    def test_fixed_and_binary_gripper_capabilities(self) -> None:
        # Fixed gripper never falsely reports settled via static fallback
        fixed_backend = _FakeGripperBackend({"arm": [0.5] * 16}, gripper_capability="fixed")
        fb_fixed = MotionExecutor(fixed_backend).gripper(GripperRequest(arms=["arm"], action="grasp", steps=8))
        self.assertEqual(fb_fixed["stop_reason"], "requested_step_budget")
        self.assertEqual(fb_fixed["steps_executed"], 8)
        self.assertFalse(fb_fixed["arms"]["arm"]["settled"])

        # Binary gripper settles cleanly once opening reaches 0.0 and holds
        binary_backend = _FakeGripperBackend({"arm": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, gripper_capability="binary")
        fb_bin = MotionExecutor(binary_backend).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb_bin["stop_reason"], "gripper_settled")
        self.assertEqual(fb_bin["steps_executed"], 4)
        self.assertTrue(fb_bin["arms"]["arm"]["settled"])

    def test_rejected_primitive_step_stops_without_settling(self) -> None:
        backend = _FakeGripperBackend(
            {"arm": [1.0, 0.90, 0.80, 0.70, 0.70, 0.70]},
            reject_at_step=3,
        )
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb["stop_reason"], "planning_rejected")
        self.assertEqual(fb["steps_executed"], 2)
        self.assertFalse(fb["arms"]["arm"]["settled"])

    def test_hold_never_early_stops(self) -> None:
        backend = _FakeGripperBackend({"arm": [0.5] * 20})
        fb = MotionExecutor(backend).hold(HoldRequest(steps=10))
        self.assertEqual(fb["stop_reason"], "requested_step_budget")
        self.assertEqual(fb["steps_executed"], 10)
        self.assertEqual(fb["arms"], {})

    def test_calibrated_opening_min_steps_partial_release_stalled_and_unavailable(self) -> None:
        model = self._affine_model()

        # Release reaches 0.08m by step 2, but enforces executed >= 3 minimum
        backend_open = _FakeGripperBackend(
            {"arm": [0.1, 0.6, 1.0, 1.0, 1.0]},
            opening_models={"arm": model},
            metric_by_arm={"arm": [0.008, 0.048, 0.08, 0.08, 0.08]},
        )
        fb_open = MotionExecutor(backend_open).gripper(GripperRequest(arms=["arm"], action="release"))
        self.assertEqual(fb_open["stop_reason"], "opening_reached")
        self.assertEqual(fb_open["steps_executed"], 3)
        self.assertTrue(fb_open["arms"]["arm"]["settled"])

        # Calibrated partial release to 0.04m (normalized 0.5)
        backend_partial = _FakeGripperBackend(
            {"arm": [0.0, 0.25, 0.5, 0.5, 0.5]},
            opening_models={"arm": model},
            metric_by_arm={"arm": [0.0, 0.02, 0.04, 0.04, 0.04]},
        )
        fb_partial = MotionExecutor(backend_partial).gripper(
            GripperRequest(arms=["arm"], action="release", openings={"arm": 0.5})
        )
        self.assertEqual(fb_partial["stop_reason"], "opening_reached")
        self.assertEqual(fb_partial["steps_executed"], 3)
        self.assertTrue(fb_partial["arms"]["arm"]["settled"])

        # Grasp stalls against wide object at 0.05m -> opening_stalled
        backend_clamp = _FakeGripperBackend(
            {"arm": [1.0, 0.7, 0.625] + [0.625] * 14},
            opening_models={"arm": model},
            metric_by_arm={"arm": [0.08, 0.056, 0.05] + [0.05] * 14},
        )
        fb_clamp = MotionExecutor(backend_clamp).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb_clamp["stop_reason"], "opening_stalled")
        self.assertLess(fb_clamp["steps_executed"], 16)
        self.assertTrue(fb_clamp["arms"]["arm"]["settled"])

        # Calibrated arm with unavailable metric telemetry NEVER falls back to gripper_settled
        backend_missing = _FakeGripperBackend(
            {"arm": [1.0, 0.8, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78]},
            opening_models={"arm": model},
            metric_by_arm={"arm": [None] * 8},
        )
        fb_missing = MotionExecutor(backend_missing).gripper(GripperRequest(arms=["arm"], action="grasp", steps=6))
        self.assertEqual(fb_missing["stop_reason"], "opening_unavailable")
        self.assertEqual(fb_missing["steps_executed"], 6)
        self.assertEqual(fb_missing["arms"]["arm"]["opening_status"], "unknown")
        self.assertFalse(fb_missing["arms"]["arm"]["settled"])

    def test_dual_arm_normalized_and_calibrated_mixed_settling(self) -> None:
        # Normalized dual-arm waits for slower arm
        backend = _FakeGripperBackend({
            "left": [1.0, 0.85, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78],
            "right": [1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.50, 0.50, 0.50, 0.50],
        })
        fb = MotionExecutor(backend).gripper(GripperRequest(arms=["left", "right"], action="grasp"))
        self.assertEqual(fb["stop_reason"], "gripper_settled")
        self.assertEqual(fb["steps_executed"], 7)
        self.assertTrue(fb["arms"]["left"]["settled"])
        self.assertTrue(fb["arms"]["right"]["settled"])

        # Calibrated dual-arm: left reaches 0.0, right stalls at 0.05m -> stops as opening_stalled
        model = self._affine_model()
        backend_mixed = _FakeGripperBackend(
            {"left": [1.0, 0.3, 0.0] + [0.0] * 14, "right": [1.0, 0.7, 0.625] + [0.625] * 14},
            opening_models={"left": model, "right": model},
            metric_by_arm={"left": [0.08, 0.024, 0.0] + [0.0] * 14, "right": [0.08, 0.056, 0.05] + [0.05] * 14},
        )
        fb_mixed = MotionExecutor(backend_mixed).gripper(GripperRequest(arms=["left", "right"], action="grasp"))
        self.assertEqual(fb_mixed["stop_reason"], "opening_stalled")
        self.assertTrue(fb_mixed["arms"]["left"]["settled"])
        self.assertTrue(fb_mixed["arms"]["right"]["settled"])

        # Calibrated dual-arm: left reaches 0.0, right telemetry unavailable -> opening_unavailable
        backend_unavail = _FakeGripperBackend(
            {"left": [1.0, 0.3, 0.0] + [0.0] * 10, "right": [1.0, 0.7, 0.625] + [0.625] * 10},
            opening_models={"left": model, "right": model},
            metric_by_arm={"left": [0.08, 0.024, 0.0] + [0.0] * 10, "right": [None] * 13},
        )
        fb_unavail = MotionExecutor(backend_unavail).gripper(
            GripperRequest(arms=["left", "right"], action="grasp", steps=6)
        )
        self.assertEqual(fb_unavail["stop_reason"], "opening_unavailable")
        self.assertTrue(fb_unavail["arms"]["left"]["settled"])
        self.assertFalse(fb_unavail["arms"]["right"]["settled"])

    def test_compact_projection_and_typed_result_preserve_settled(self) -> None:
        # Unsettled (False)
        backend_short = _FakeGripperBackend({"arm": [1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20]})
        fb_short = MotionExecutor(backend_short).gripper(GripperRequest(arms=["arm"], action="grasp", steps=6))
        compacted_short = compact_tool_payload("grasp", {"call_ok": True, "feedback": fb_short})
        self.assertEqual(compacted_short["feedback"]["stop_reason"], "requested_step_budget")
        self.assertIs(compacted_short["feedback"]["arms"]["arm"]["settled"], False)

        # Settled (True) preserved by compact projection
        backend_ok = _FakeGripperBackend({"arm": [1.0, 0.90, 0.80, 0.78, 0.78, 0.78, 0.78]})
        fb_ok = MotionExecutor(backend_ok).gripper(GripperRequest(arms=["arm"], action="grasp"))
        payload = {"call_ok": True, "feedback": fb_ok}
        compacted_ok = compact_tool_payload("grasp", payload)
        self.assertEqual(compacted_ok["feedback"]["stop_reason"], "gripper_settled")
        self.assertIs(compacted_ok["feedback"]["arms"]["arm"]["settled"], True)

        class _ReceiptFields(BaseModel):
            call_ok: bool
            feedback: dict

        typed = _ReceiptFields.model_validate(payload)
        summary_text = receipt_summary(typed, data=payload, images=(), call_id="c1")
        self.assertNotIn(": ", summary_text)
        self.assertNotIn(", ", summary_text)
        summary = json.loads(summary_text)
        self.assertIs(summary["feedback"]["arms"]["arm"]["settled"], True)

    def test_slow_creep_boundary_threshold(self) -> None:
        # After initial progress >= 0.03, steps still moving by 0.004 (> 0.003 tol) do NOT settle early
        moving_curve = [1.0, 0.90, 0.80, 0.796, 0.792, 0.788, 0.784, 0.780]
        fb_moving = MotionExecutor(_FakeGripperBackend({"arm": moving_curve})).gripper(
            GripperRequest(arms=["arm"], action="grasp", steps=7)
        )
        self.assertEqual(fb_moving["stop_reason"], "requested_step_budget")
        self.assertEqual(fb_moving["steps_executed"], 7)
        self.assertFalse(fb_moving["arms"]["arm"]["settled"])

        # Steps moving by <= 0.003 (0.0029 < 0.003 tol) for 2 consecutive steps satisfy the settle threshold
        creeping_curve = [1.0, 0.90, 0.80, 0.7971, 0.7942, 0.7913, 0.7884]
        fb_creep = MotionExecutor(_FakeGripperBackend({"arm": creeping_curve})).gripper(
            GripperRequest(arms=["arm"], action="grasp", steps=7)
        )
        self.assertEqual(fb_creep["stop_reason"], "gripper_settled")
        self.assertEqual(fb_creep["steps_executed"], 4)
        self.assertTrue(fb_creep["arms"]["arm"]["settled"])

    def test_public_gripper_tools_release_opening_m_conversion(self) -> None:
        model = self._affine_model()
        backend = _FakeGripperBackend(
            {"arm": [0.0, 0.25, 0.5, 0.5, 0.5]},
            opening_models={"arm": model},
            metric_by_arm={"arm": [0.0, 0.02, 0.04, 0.04, 0.04]},
        )

        class _FakeEnvClient:
            def __init__(self, inner: _FakeGripperBackend) -> None:
                self._inner = inner
                self._seq = 0
                self.info = SimpleNamespace(environment=inner.description)
                self.commands = []

            def step(self, step_req):
                before = self._inner.read_state()
                self.commands.append(step_req.command)
                receipt = self._inner.step_pose(step_req.command)
                self._seq += 1
                return ActionReply(
                    identity=RequestIdentity(episode_id="ep1", request_id=f"r{self._seq}", sequence=self._seq),
                    state_before=before,
                    state_after=receipt.state,
                    feedback={"accepted": receipt.accepted},
                )

        env_client = _FakeEnvClient(backend)
        episode = SimpleNamespace(
            env=env_client,
            description=SimpleNamespace(environment=backend.description),
            state=backend.read_state(),
            remaining_steps=200,
            artifact_mirror=None,
            require_active=lambda: None,
            accept_primitive=lambda reply: setattr(episode, "state", reply.state_after),
            publish=lambda reply: setattr(episode, "state", reply.state_after),
        )
        tools = GripperTools(episode)
        out = tools.release(targets=[{"arm": "arm", "opening_m": 0.04}])
        fb = out.extra["feedback"]
        self.assertEqual(fb["stop_reason"], "opening_reached")
        self.assertEqual(fb["steps_executed"], 3)
        self.assertTrue(fb["arms"]["arm"]["settled"])
        self.assertAlmostEqual(fb["opening_requests"]["arm"]["requested_opening_m"], 0.04)
        self.assertAlmostEqual(env_client.commands[0].arms["arm"].gripper, 0.5)

    def test_fixed_orientation_with_three_tier_profiles_and_gripper_settle(self) -> None:
        import math

        import numpy as np

        from pi_rua.core.contracts import RequestRejected
        from pi_rua.embodied.manipulation.contracts import MoveRequest
        from pi_rua.embodied.manipulation.pose import quaternion_distance, quaternion_to_rpy, rpy_to_quaternion

        class _FixedOriSettleBackend:
            def __init__(self, gripper_curve: list[float]) -> None:
                self.target_q = (0.0, 1.0, 0.0, 0.0)
                self.measured_q = tuple(rpy_to_quaternion([math.pi, 0.08, 0.0]).tolist())
                self.pos = np.array([0.20, 0.10, 0.90], dtype=float)
                self.curve = list(gripper_curve)
                self.gripper_cmd = 1.0
                self.steps = 0
                self.description = EnvironmentDescription(
                    arms=[
                        ArmDescription(
                            name="arm",
                            control_frame="robocasa_tcp",
                            grasp_site_description="tcp",
                            rotation_radius_m=0.15,
                            control=ArmControlCapabilities(
                                commands=["pose"], rotation="fixed", rotation_reference="target", gripper="continuous"
                            ),
                        )
                    ],
                    cameras=[],
                    control_frequency_hz=20.0,
                    max_episode_steps=200,
                )

            def read_state(self) -> EnvironmentState:
                g = self.curve[min(self.steps, len(self.curve) - 1)]
                return EnvironmentState(
                    arms={
                        "arm": ArmState(
                            control_pose=Pose(position=tuple(self.pos.tolist()), quaternion=self.measured_q),
                            gripper=g,
                            gripper_command=self.gripper_cmd,
                            metadata={"target_quaternion": list(self.target_q)},
                        )
                    },
                    state_version=self.steps,
                    native_steps=self.steps,
                    ended=False,
                )

            def step_pose(self, command) -> StepReceipt:
                arm_cmd = command.arms["arm"]
                if quaternion_distance(arm_cmd.pose.quaternion, self.target_q) > 0.03:
                    raise RequestRejected("fixed_rotation violation")
                target_p = np.asarray(arm_cmd.pose.position, dtype=float)
                self.pos = self.pos + np.clip(target_p - self.pos, -0.02, 0.02)
                self.gripper_cmd = float(arm_cmd.gripper)
                self.steps += 1
                return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

        # All 3 profiles (standard / approach / precision) accept drifted measured orientation without RequestRejected
        for prof in ("standard", "approach", "precision"):
            backend = _FixedOriSettleBackend([1.0] * 20)
            measured_rpy = quaternion_to_rpy(backend.measured_q).tolist()
            fb = MotionExecutor(backend).move(
                MoveRequest(profile=prof, targets=[{"arm": "arm", "pose": [0.24, 0.12, 0.90, *measured_rpy]}], max_steps=12)
            )
            self.assertTrue(fb["pose_reached"], f"profile={prof}: {fb}")
            self.assertEqual(fb["stop_reason"], "pose_reached")

            with self.assertRaises(RequestRejected):
                MotionExecutor(backend).move(
                    MoveRequest(profile=prof, targets=[{"arm": "arm", "pose": [0.24, 0.12, 0.90, 0.0, 0.0, 1.57]}], max_steps=4)
                )

        # Default grasp (16 steps) on fixed-orientation arm settles early while preserving target_quaternion
        backend_g = _FixedOriSettleBackend([1.0, 0.88, 0.78, 0.72, 0.72, 0.72, 0.72, 0.72])
        fb_g = MotionExecutor(backend_g).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb_g["stop_reason"], "gripper_settled")
        self.assertEqual(fb_g["steps_executed"], 5)
        self.assertTrue(fb_g["arms"]["arm"]["settled"])

    def test_step_oracle_subtask_advanced_interaction_with_settle_and_pose_tracker(self) -> None:
        from pi_rua.embodied.manipulation.contracts import MoveRequest

        class _StepOracleBackend(_FakeGripperBackend):
            def __init__(self, openings: list[float], *, advance_at_step: int, fixed_ori: bool = False) -> None:
                self._pos = [0.0, 0.0, 1.0]
                self._advance_at_step = advance_at_step
                super().__init__({"arm": openings})
                if fixed_ori:
                    self.description.arms[0].control = ArmControlCapabilities(
                        commands=["pose"], rotation="fixed", rotation_reference="target", gripper="continuous"
                    )

            def _make_state(self, step: int, commands: dict[str, float]) -> EnvironmentState:
                st = super()._make_state(step, commands)
                st.arms["arm"].control_pose = Pose(position=tuple(self._pos), quaternion=(1.0, 0.0, 0.0, 0.0))
                st.arms["arm"].metadata["target_quaternion"] = [1.0, 0.0, 0.0, 0.0]
                return st

            def step_pose(self, command) -> StepReceipt:
                # Keep position stationary during move to verify <4-step PoseTracker.update() never crashes
                receipt = super().step_pose(command)
                if self._step_idx == self._advance_at_step:
                    receipt.diagnostics.update(
                        {
                            "advanced_to_subtask": 1,
                            "next_instruction": "slide the door left",
                            "chain_completed_len": 1,
                            "oracle_assisted": True,
                            "oracle_badge": "[Step-Oracle-Advance]",
                        }
                    )
                return receipt

        # 1. Move with approach profile + fixed_orientation + step_oracle advance at step 2 (<4 steps)
        bm_move = _StepOracleBackend([1.0] * 10, advance_at_step=2, fixed_ori=True)
        fb_m = MotionExecutor(bm_move).move(
            MoveRequest(profile="approach", targets=[{"arm": "arm", "pose": [0.20, 0.0, 1.0, 0.0, 0.0, 0.0]}], max_steps=10)
        )
        self.assertEqual(fb_m["stop_reason"], "subtask_advanced")
        self.assertEqual(fb_m["steps_executed"], 2)
        self.assertEqual(fb_m["advanced_to_subtask"], 1)
        self.assertEqual(fb_m["next_instruction"], "slide the door left")
        self.assertTrue(fb_m["oracle_assisted"])

        # 2. Grasp when step_oracle fires at step 2 (< _SETTLE_MIN_STEPS): subtask_advanced & settled=False
        bm_early = _StepOracleBackend([1.0, 0.85, 0.70, 0.60, 0.50], advance_at_step=2)
        fb_early = MotionExecutor(bm_early).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb_early["stop_reason"], "subtask_advanced")
        self.assertEqual(fb_early["steps_executed"], 2)
        self.assertFalse(fb_early["arms"]["arm"]["settled"])
        self.assertEqual(fb_early["next_instruction"], "slide the door left")

        # 3. Grasp when BOTH gripper settles AND step_oracle fires on the same step (step 4):
        #    subtask_advanced wins over gripper_settled while histories update keeps settled=True accurate!
        bm_same = _StepOracleBackend([1.0, 0.88, 0.75, 0.75, 0.75, 0.75], advance_at_step=4)
        fb_same = MotionExecutor(bm_same).gripper(GripperRequest(arms=["arm"], action="grasp"))
        self.assertEqual(fb_same["stop_reason"], "subtask_advanced")
        self.assertEqual(fb_same["steps_executed"], 4)
        self.assertTrue(fb_same["arms"]["arm"]["settled"])
        self.assertEqual(fb_same["advanced_to_subtask"], 1)
        self.assertEqual(fb_same["oracle_badge"], "[Step-Oracle-Advance]")

    def test_fixed_orientation_with_fix_r4_position_rotate_and_stop_diagnostics(self) -> None:
        import math

        import numpy as np

        from pi_rua.core.contracts import RequestRejected
        from pi_rua.embodied.manipulation.contracts import MOTION_PROFILES, MoveRequest, MoveTarget, RelativeRotation
        from pi_rua.embodied.manipulation.pose import quaternion_distance, relative_rotation, rpy_to_quaternion
        from pi_rua.embodied.manipulation.tracker import PoseTracker
        from pi_rua.embodied.presentation import feedback_for_model

        class _StrictFixedOriR4Backend:
            def __init__(self, *, drift_rad: float = 0.08, step_fn=None) -> None:
                self.target_q = (0.0, 1.0, 0.0, 0.0)
                self.measured_q = tuple(rpy_to_quaternion([math.pi, drift_rad, 0.0]).tolist())
                self.pos = np.array([0.20, 0.10, 0.90], dtype=float)
                self.gripper_cmd = 1.0
                self.steps = 0
                self.step_fn = step_fn
                self.commands = []
                self.description = EnvironmentDescription(
                    arms=[
                        ArmDescription(
                            name="arm",
                            control_frame="robocasa_tcp",
                            grasp_site_description="tcp",
                            rotation_radius_m=0.15,
                            control=ArmControlCapabilities(
                                commands=["pose"], rotation="fixed", rotation_reference="target", gripper="continuous"
                            ),
                        )
                    ],
                    cameras=[],
                    control_frequency_hz=20.0,
                    max_episode_steps=200,
                )

            def read_state(self) -> EnvironmentState:
                return EnvironmentState(
                    arms={
                        "arm": ArmState(
                            control_pose=Pose(position=tuple(self.pos.tolist()), quaternion=self.measured_q),
                            gripper=1.0,
                            gripper_command=self.gripper_cmd,
                            metadata={"target_quaternion": list(self.target_q)},
                        )
                    },
                    state_version=self.steps,
                    native_steps=self.steps,
                    ended=False,
                )

            def step_pose(self, command) -> StepReceipt:
                arm_cmd = command.arms["arm"]
                if quaternion_distance(arm_cmd.pose.quaternion, self.target_q) > 0.03:
                    raise RequestRejected("fixed_rotation violation")
                self.commands.append(arm_cmd)
                self.steps += 1
                if self.step_fn is not None:
                    self.step_fn(self, arm_cmd)
                else:
                    target_p = np.asarray(arm_cmd.pose.position, dtype=float)
                    self.pos = self.pos + np.clip(target_p - self.pos, -0.02, 0.02)
                self.gripper_cmd = float(arm_cmd.gripper)
                return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

        # 1. Pure translation via Fix r4 position=[x,y,z] (no rotate) locks target_quaternion across all 3 profiles
        for prof in ("standard", "approach", "precision"):
            backend = _StrictFixedOriR4Backend(drift_rad=0.08)
            fb = MotionExecutor(backend).move(
                MoveRequest(profile=prof, targets=[MoveTarget(arm="arm", position=(0.24, 0.12, 0.90))], max_steps=12)
            )
            self.assertEqual(fb["stop_reason"], "pose_reached", f"profile={prof}: {fb}")
            self.assertTrue(fb["pose_reached"])
            self.assertAlmostEqual(
                quaternion_distance(fb["arms"]["arm"]["target_quaternion"], backend.target_q), 0.0, places=9
            )
            self.assertGreater(len(backend.commands), 0)

        # 2. Explicit rotate={axis, angle_rad} MUST be rejected on fixed_orientation arms (zero steps executed)
        #    covering: large >0.25 rad, combined position+rotate, subtle -0.30 rad moving near target_q, small 0.10 rad, and 0.0 rad
        backend_rot = _StrictFixedOriR4Backend(drift_rad=0.08)
        executor_rot = MotionExecutor(backend_rot)
        rejected_targets = [
            MoveTarget(arm="arm", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=1.57, frame="world")),
            MoveTarget(
                arm="arm",
                position=(0.24, 0.12, 0.90),
                rotate=RelativeRotation(axis=(0.0, 1.0, 0.0), angle_rad=0.50, frame="local"),
            ),
            MoveTarget(arm="arm", rotate=RelativeRotation(axis=(0.0, 1.0, 0.0), angle_rad=-0.30, frame="world")),
            MoveTarget(arm="arm", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=0.10, frame="world")),
            MoveTarget(
                arm="arm",
                position=(0.22, 0.10, 0.90),
                rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=0.10, frame="world"),
            ),
            MoveTarget(arm="arm", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=0.0, frame="world")),
        ]
        for bad_target in rejected_targets:
            with self.assertRaises(RequestRejected):
                executor_rot.move(MoveRequest(profile="standard", targets=[bad_target], max_steps=6))
        self.assertEqual(len(backend_rot.commands), 0)

        # Prompt contribution for all-fixed-orientation arms uses translation-only guidance without rotate/pose
        ep_fixed = SimpleNamespace(
            description=SimpleNamespace(environment=backend_rot.description),
            invoke=lambda fn, **kw: fn(**kw),
        )
        prompt_text = "".join(c.system or "" for c in GripperTools(ep_fixed).prompt_contributions)
        self.assertIn("Arms use fixed orientation (translation-only)", prompt_text)
        self.assertIn("position=[x,y,z]", prompt_text)
        self.assertNotIn("position/rotate", prompt_text)

        # 3. Obstructed fixed-orientation arm with 0.18 rad (>0.15 rad orient floor & >0.05 rad otol) drift:
        #    stalls in 4 steps via position transit floor, reports orientation_reached=True, no orient-floor boost
        def _blocked_with_orient_wiggle(be, _cmd):
            be.pos = be.pos + np.array([0.00025, 0.0, 0.0])
            # Wiggling measured orientation drift down by 0.01 rad/step must NOT mask a translation stall!
            be.measured_q = tuple(rpy_to_quaternion([math.pi, max(0.06, 0.18 - 0.01 * be.steps), 0.0]).tolist())

        be_stall = _StrictFixedOriR4Backend(drift_rad=0.18, step_fn=_blocked_with_orient_wiggle)
        fb_stall = MotionExecutor(be_stall).move(
            MoveRequest(
                profile="approach",
                targets=[MoveTarget(arm="arm", position=(0.30, 0.10, 0.90))],
                max_steps=16,
                position_tolerance_m=0.004,
                orientation_tolerance_rad=0.02,
            )
        )
        self.assertEqual(fb_stall["stop_reason"], "stalled")
        self.assertEqual(fb_stall["steps_executed"], 4)
        ev = fb_stall["stop_evidence"]
        self.assertFalse(ev["position_reached"])
        self.assertTrue(ev["orientation_reached"])
        self.assertAlmostEqual(ev["orientation_improvement_threshold_rad"], 0.002, places=6)
        self.assertGreater(ev["remaining_delta_xyz"][0], 0.09)
        compact_ev = feedback_for_model(fb_stall)["stop_evidence"]
        self.assertNotIn("failures", compact_ev)
        self.assertTrue(compact_ev["orientation_reached"])

        # 4. Final settling on fixed-orientation arm with 0.18 rad drift does NOT false stall and reaches cleanly
        def _slow_settle(be, _cmd):
            be.pos = be.pos + np.array([0.0002, 0.0, 0.0])

        be_settle = _StrictFixedOriR4Backend(drift_rad=0.18, step_fn=_slow_settle)
        fb_settle = MotionExecutor(be_settle).move(
            MoveRequest(
                profile="standard",
                targets=[MoveTarget(arm="arm", position=(0.205, 0.10, 0.90))],
                max_steps=12,
                position_tolerance_m=0.004,
            )
        )
        self.assertEqual(fb_settle["stop_reason"], "pose_reached")
        self.assertTrue(fb_settle["pose_reached"])

        # 5. max_steps on fixed-orientation arm with 0.18 rad drift emits stop_diagnostics with orientation_reached=True
        def _slow_transit(be, _cmd):
            be.pos = be.pos + np.array([0.01, 0.0, 0.0])

        be_max = _StrictFixedOriR4Backend(drift_rad=0.18, step_fn=_slow_transit)
        fb_max = MotionExecutor(be_max).move(
            MoveRequest(profile="approach", targets=[MoveTarget(arm="arm", position=(0.35, 0.10, 0.90))], max_steps=3)
        )
        self.assertEqual(fb_max["stop_reason"], "max_steps")
        arm_diag = fb_max["stop_evidence"]["arms"]["arm"]
        self.assertFalse(arm_diag["position_reached"])
        self.assertTrue(arm_diag["orientation_reached"])
        self.assertAlmostEqual(arm_diag["total_translation_m"], 0.03, places=5)
        self.assertAlmostEqual(arm_diag["remaining_delta_xyz"][0], 0.12, places=5)

        # 6. Diverging on fixed-orientation arm: orientation drift alone does NOT diverge; position divergence does
        #    and reports orientation_weight=0.0 & orientation_reached=True
        target_q = (0.0, 1.0, 0.0, 0.0)
        q_drift1 = relative_rotation(target_q, [0.0, 1.0, 0.0], 0.18, "world")
        q_drift2 = relative_rotation(target_q, [0.0, 1.0, 0.0], 0.40, "world")
        q_drift3 = relative_rotation(target_q, [0.0, 1.0, 0.0], 0.65, "world")
        tracker_fix = PoseTracker(
            initial_pose=[0.0, 0.0, 0.0, *q_drift1],
            target_xyz=[0.05, 0.0, 0.0],
            target_quaternion=target_q,
            gripper=1.0,
            rotation_radius_m=0.15,
            profile=MOTION_PROFILES["approach"],
            fixed_orientation=target_q,
        )
        # Position improves while orientation drifts strongly -> no diverging!
        self.assertIsNone(tracker_fix.update([0.01, 0.0, 0.0, *q_drift2]))
        self.assertIsNone(tracker_fix.update([0.02, 0.0, 0.0, *q_drift3]))
        # Now position diverges twice -> diverging with orientation_weight=0.0 and orientation_reached=True
        self.assertIsNone(tracker_fix.update([-0.01, 0.0, 0.0, *q_drift3]))
        div = tracker_fix.update([-0.04, 0.0, 0.0, *q_drift3])
        self.assertIsNotNone(div)
        self.assertEqual(div[0], "diverging")
        self.assertEqual(div[1]["orientation_weight"], 0.0)
        self.assertFalse(div[1]["position_reached"])
        self.assertTrue(div[1]["orientation_reached"])

        # 7. goal_recovery set_execution_goal clamps recovered orientation back to fixed_orientation
        tracker_fix.set_execution_goal(Pose(position=(0.055, 0.0, 0.0), quaternion=tuple(q_drift3.tolist())))
        self.assertAlmostEqual(quaternion_distance(tracker_fix.execution_quaternion, target_q), 0.0, places=9)

        # 8. fixed_orientation with rotation_reference="measured" ignores stale metadata["target_quaternion"]
        class _MeasuredFixedOriBackend(_StrictFixedOriR4Backend):
            def __init__(self) -> None:
                super().__init__(drift_rad=0.12)
                self.description.arms[0].control = ArmControlCapabilities(
                    commands=["pose"], rotation="fixed", rotation_reference="measured", gripper="continuous"
                )

            def step_pose(self, command) -> StepReceipt:
                arm_cmd = command.arms["arm"]
                if quaternion_distance(arm_cmd.pose.quaternion, self.measured_q) > 1e-6:
                    raise RequestRejected("measured fixed_orientation mismatch")
                self.commands.append(arm_cmd)
                self.pos = np.asarray(arm_cmd.pose.position, dtype=float)
                self.steps += 1
                return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

        be_meas = _MeasuredFixedOriBackend()
        fb_meas = MotionExecutor(be_meas).move(
            MoveRequest(profile="standard", targets=[MoveTarget(arm="arm", position=(0.24, 0.12, 0.90))], max_steps=6)
        )
        self.assertEqual(fb_meas["stop_reason"], "pose_reached")
        self.assertAlmostEqual(
            quaternion_distance(fb_meas["arms"]["arm"]["target_quaternion"], be_meas.measured_q), 0.0, places=9
        )

        # 9. Dual-arm mixed (fixed_orientation + 6-DoF): simultaneous move & unlisted fixed arm held at target_q
        class _DualMixedBackend:
            def __init__(self) -> None:
                self.fixed_target_q = (0.0, 1.0, 0.0, 0.0)
                self.fixed_drifted_q = tuple(rpy_to_quaternion([math.pi, 0.10, 0.0]).tolist())
                self.free_q = tuple(rpy_to_quaternion([math.pi, 0.0, 0.0]).tolist())
                self.fixed_pos = np.array([0.0, 0.2, 0.9], dtype=float)
                self.free_pos = np.array([0.0, -0.2, 0.9], dtype=float)
                self.steps = 0
                self.commands = []
                self.description = EnvironmentDescription(
                    arms=[
                        ArmDescription(
                            name="fixed_arm",
                            control_frame="world",
                            grasp_site_description="tcp",
                            rotation_radius_m=0.15,
                            control=ArmControlCapabilities(
                                commands=["pose"], rotation="fixed", rotation_reference="target", gripper="continuous"
                            ),
                        ),
                        ArmDescription(
                            name="free_arm",
                            control_frame="world",
                            grasp_site_description="tcp",
                            rotation_radius_m=0.15,
                            control=ArmControlCapabilities(
                                commands=["pose"], rotation="full", rotation_reference="measured", gripper="continuous"
                            ),
                        ),
                    ],
                    cameras=[],
                    control_frequency_hz=20.0,
                    max_episode_steps=100,
                )

            def read_state(self) -> EnvironmentState:
                return EnvironmentState(
                    arms={
                        "fixed_arm": ArmState(
                            control_pose=Pose(position=tuple(self.fixed_pos.tolist()), quaternion=self.fixed_drifted_q),
                            gripper=1.0,
                            gripper_command=1.0,
                            metadata={"target_quaternion": list(self.fixed_target_q)},
                        ),
                        "free_arm": ArmState(
                            control_pose=Pose(position=tuple(self.free_pos.tolist()), quaternion=self.free_q),
                            gripper=1.0,
                            gripper_command=1.0,
                        ),
                    },
                    state_version=self.steps,
                    native_steps=self.steps,
                    ended=False,
                )

            def step_pose(self, command) -> StepReceipt:
                # Enforce fixed_arm NEVER receives drifted quaternion whether active or held!
                if quaternion_distance(command.arms["fixed_arm"].pose.quaternion, self.fixed_target_q) > 1e-6:
                    raise RequestRejected("fixed_arm target_quaternion violated")
                self.commands.append(command)
                self.fixed_pos = np.asarray(command.arms["fixed_arm"].pose.position, dtype=float)
                self.free_pos = np.asarray(command.arms["free_arm"].pose.position, dtype=float)
                self.free_q = command.arms["free_arm"].pose.quaternion
                self.steps += 1
                return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

        be_dual = _DualMixedBackend()
        fb_dual_both = MotionExecutor(be_dual).move(
            MoveRequest(
                profile="standard",
                targets=[
                    MoveTarget(arm="fixed_arm", position=(0.04, 0.2, 0.9)),
                    MoveTarget(
                        arm="free_arm",
                        position=(0.0, -0.24, 0.9),
                        rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=0.6, frame="world"),
                    ),
                ],
                max_steps=10,
            )
        )
        self.assertEqual(fb_dual_both["stop_reason"], "pose_reached")
        # Move ONLY free_arm -> unlisted fixed_arm held via _held() at fixed_target_q (NOT drifted_q)
        fb_dual_hold = MotionExecutor(be_dual).move(
            MoveRequest(
                profile="standard",
                targets=[MoveTarget(arm="free_arm", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=-0.4, frame="world"))],
                max_steps=10,
            )
        )
        self.assertEqual(fb_dual_hold["stop_reason"], "pose_reached")

    def test_step_oracle_with_fix_r4_max_rotation_and_max_steps_diagnostics(self) -> None:
        import math

        from pi_rua.embodied.manipulation.contracts import MoveRequest, MoveTarget, RelativeRotation
        from pi_rua.embodied.manipulation.pose import quaternion_distance, rpy_to_quaternion
        from pi_rua.envs.adapters.simulation import direct_spec
        from pi_rua.runtime.context.prompt import _PROMPT_REGISTRY, PromptContext, get_prompt_builder

        class _StepOracle6DoFBackend:
            def __init__(self, *, advance_at_step: int | None, follow_command: bool = True) -> None:
                self._pos = (0.0, 0.0, 0.6)
                self._quat = tuple(rpy_to_quaternion([math.pi, 0.0, 0.0]).tolist())
                self._advance_at_step = advance_at_step
                self._follow_command = follow_command
                self._step_idx = 0
                self.step_rotations: list[float] = []
                self.description = EnvironmentDescription(
                    arms=[
                        ArmDescription(
                            name="arm",
                            control_frame="world",
                            grasp_site_description="tcp",
                            rotation_radius_m=0.10,
                        )
                    ],
                    cameras=[],
                    control_frequency_hz=20.0,
                    max_episode_steps=200,
                )

            def read_state(self) -> EnvironmentState:
                return EnvironmentState(
                    arms={
                        "arm": ArmState(
                            control_pose=Pose(position=self._pos, quaternion=self._quat),
                            gripper=1.0,
                            gripper_command=1.0,
                        )
                    },
                    state_version=self._step_idx,
                    native_steps=self._step_idx,
                    ended=False,
                )

            def step_pose(self, command) -> StepReceipt:
                arm_cmd = command.arms["arm"]
                rot_delta = quaternion_distance(arm_cmd.pose.quaternion, self._quat)
                self.step_rotations.append(rot_delta)
                if self._follow_command:
                    self._pos = arm_cmd.pose.position
                    self._quat = arm_cmd.pose.quaternion
                self._step_idx += 1
                diag = {}
                if self._advance_at_step is not None and self._step_idx == self._advance_at_step:
                    diag.update(
                        {
                            "advanced_to_subtask": 1,
                            "next_instruction": "slide the door left",
                            "chain_completed_len": 1,
                            "oracle_assisted": True,
                            "oracle_badge": "[Step-Oracle-Advance]",
                        }
                    )
                return StepReceipt(accepted=True, state=self.read_state(), diagnostics=diag)

        # 1. Step-oracle fires on the exact final step (step == max_steps == 3) during an approach rotate call:
        #    every waypoint respects approach.max_rotation_rad=0.20, AND subtask_advanced is NOT overwritten by max_steps!
        be_exact = _StepOracle6DoFBackend(advance_at_step=3, follow_command=True)
        fb_exact = MotionExecutor(be_exact).move(
            MoveRequest(
                profile="approach",
                targets=[MoveTarget(arm="arm", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=1.5, frame="world"))],
                max_steps=3,
            )
        )
        self.assertEqual(fb_exact["stop_reason"], "subtask_advanced")
        self.assertIsNone(fb_exact["stop_evidence"])
        self.assertEqual(fb_exact["steps_executed"], 3)
        self.assertEqual(fb_exact["advanced_to_subtask"], 1)
        self.assertEqual(fb_exact["next_instruction"], "slide the door left")
        self.assertTrue(all(abs(r - 0.20) < 1e-6 for r in be_exact.step_rotations))

        # Verify CALVIN chain_advance keys survive compact_tool_payload / feedback_for_model
        comp_adv = compact_tool_payload("move", {"call_ok": True, "feedback": fb_exact})
        for key in ("advanced_to_subtask", "next_instruction", "chain_completed_len", "oracle_assisted", "oracle_badge"):
            self.assertEqual(comp_adv["feedback"][key], fb_exact[key], msg=key)
        self.assertEqual(comp_adv["feedback"]["stop_reason"], "subtask_advanced")

        # 2. Step-oracle fires on step 4 simultaneously with a stationary stall: subtask_advanced wins over stalled!
        be_stall_adv = _StepOracle6DoFBackend(advance_at_step=4, follow_command=False)
        fb_stall_adv = MotionExecutor(be_stall_adv).move(
            MoveRequest(
                profile="approach",
                targets=[MoveTarget(arm="arm", position=(0.20, 0.0, 0.6))],
                max_steps=8,
            )
        )
        self.assertEqual(fb_stall_adv["stop_reason"], "subtask_advanced")
        self.assertIsNone(fb_stall_adv["stop_evidence"])
        self.assertEqual(fb_stall_adv["steps_executed"], 4)
        self.assertEqual(fb_stall_adv["advanced_to_subtask"], 1)

        # 3. Without step-oracle advance, hitting max_steps=3 populates Fix r4 stop_diagnostics() cleanly
        be_no_adv = _StepOracle6DoFBackend(advance_at_step=None, follow_command=True)
        fb_no_adv = MotionExecutor(be_no_adv).move(
            MoveRequest(
                profile="approach",
                targets=[MoveTarget(arm="arm", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=1.5, frame="world"))],
                max_steps=3,
            )
        )
        self.assertEqual(fb_no_adv["stop_reason"], "max_steps")
        self.assertNotIn("advanced_to_subtask", fb_no_adv)
        arm_ev = fb_no_adv["stop_evidence"]["arms"]["arm"]
        self.assertTrue(arm_ev["position_reached"])
        self.assertFalse(arm_ev["orientation_reached"])
        self.assertAlmostEqual(arm_ev["total_rotation_rad"], 0.60, places=5)

        # 4. simulation.direct_spec merges M3 agent_finish submit_subtask prompt + Fix r3 Turn-0 pose formatting
        direct_spec("_test_merged_calvin_sim")
        self.addCleanup(_PROMPT_REGISTRY.pop, "_test_merged_calvin_sim", None)
        chain_env = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name="arm",
                    control_frame="world",
                    grasp_site_description="tcp",
                    rotation_radius_m=0.15,
                )
            ],
            cameras=[],
            control_frequency_hz=20.0,
            max_episode_steps=360,
            metadata={"sequential_chain": {"advance_mode": "agent_finish", "total_subtasks": 5}},
        )
        chain_ep = SimpleNamespace(
            instruction="open the drawer",
            description=SimpleNamespace(
                task="open_drawer",
                capabilities=["pose", "published_observations", "sequential_chain"],
                environment=chain_env,
            ),
            state=EnvironmentState(
                state_version=0,
                native_steps=0,
                arms={
                    "arm": ArmState(
                        control_pose=Pose(
                            position=(0.05, -0.10, 0.55),
                            quaternion=tuple(rpy_to_quaternion([math.pi, 0.0, 0.25]).tolist()),
                        ),
                        gripper=1.0,
                        gripper_command=1.0,
                    )
                },
            ),
        )
        builder = get_prompt_builder("_test_merged_calvin_sim")
        p_compact = builder(
            PromptContext(integration_name="_test_merged_calvin_sim", task="open the drawer", episode=chain_ep, presentation_mode="compact")
        )
        self.assertIn("submit_subtask(summary=...)", p_compact.system or "")
        self.assertIn('"pose":', p_compact.user)
        p_raw = builder(
            PromptContext(integration_name="_test_merged_calvin_sim", task="open the drawer", episode=chain_ep, presentation_mode="raw")
        )
        self.assertIn("submit_subtask(summary=...)", p_raw.system or "")
        self.assertNotIn('"pose":', p_raw.user)

        # 5. session._write_effective_audit_artifacts combines M3 CALVIN submit_subtask/oracle_badge + Fix r4 rule 4 (incl. dangling symlink)
        import tempfile
        from pathlib import Path

        import yaml

        from pi_rua.core.resolver import resolve_harness
        from pi_rua.runtime.audit import _write_effective_audit_artifacts
        from pi_rua.runtime.context.prompt import Prompt

        repo_root = Path(__file__).resolve().parents[3]
        proto_mcp = yaml.safe_load((repo_root / "configs/protocols/direct_rgb_compact_v2.yaml").read_text())
        resolved_mcp = resolve_harness(
            proto_mcp,
            benchmark={"name": "calvin", "cameras": ["rgb_static", "rgb_gripper"]},
            model={"model": "m"},
        )
        bundle_mcp = SimpleNamespace(resolved=resolved_mcp, harness_sha256="abc")
        calvin_schemas = [
            {"name": n} for n in (*resolved_mcp.mcp_tools.enabled_tool_names(), "submit_subtask")
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sess"
            (sdir / "scratch").mkdir(parents=True)
            # Clean agent_finish CALVIN session passes strict_startup_audit (rule 1 allows submit_subtask, rule 4 passes)
            _write_effective_audit_artifacts(
                harness_bundle=bundle_mcp,
                session=SimpleNamespace(episode=chain_ep),
                session_dir=sdir,
                final_schemas=calvin_schemas,
                assembled_prompt=Prompt(user="u", system="clean"),
                allow_storage_access=False,
            )
            # Dangling symlink at scratch/snap_tools.py MUST be rejected by rule 4 when storage/shell is disabled
            (sdir / "scratch" / "snap_tools.py").symlink_to(sdir / "nonexistent_target.py")
            with self.assertRaises(RuntimeError) as ctx_sym:
                _write_effective_audit_artifacts(
                    harness_bundle=bundle_mcp,
                    session=SimpleNamespace(episode=chain_ep),
                    session_dir=sdir,
                    final_schemas=calvin_schemas,
                    assembled_prompt=Prompt(user="u", system="clean"),
                    allow_storage_access=False,
                )
            self.assertIn("snap_tools.py", str(ctx_sym.exception))


if __name__ == "__main__":
    unittest.main()
