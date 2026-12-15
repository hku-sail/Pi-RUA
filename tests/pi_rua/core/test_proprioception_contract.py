"""Phase 3b (Workstream B6) cross-backend proprioception contract & compliance tests."""
from __future__ import annotations

import math
import subprocess
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from pydantic import ValidationError

from pi_rua.core.proprioception import (
    ArmProprioception,
    HandGeometry,
    JointLimitTightest,
    compute_revolute_joint_limits,
    rotate_local_axis,
)
from pi_rua.embodied.manipulation.diagnostics import (
    CauseHint,
    diagnose_proactive,
    diagnose_stop,
)
from pi_rua.embodied.manipulation.provider import GripperTools, tool_specs
from pi_rua.envs.adapters.robotwin.adapter import (
    ALOHA_HAND_GEOMETRY,
    RoboTwinAdapter,
    measured_arm,
)


class _FakeSapienJoint:
    def __init__(self, name: str, jtype: str, limits):
        self._name = name
        self._type = jtype
        self._limits = limits

    def get_name(self) -> str:
        return self._name

    def get_type(self) -> str:
        return self._type

    def get_limits(self):
        return self._limits


class _FakeSapienEntity:
    def __init__(self, active_joints, qpos):
        self._active_joints = list(active_joints)
        self._qpos = np.asarray(qpos, dtype=float)

    def get_active_joints(self):
        return list(self._active_joints)

    def get_qpos(self):
        return self._qpos.copy()


def _make_fake_robotwin_robot(*, left_q6: float = 0.0, right_q6: float = 0.0, include_extra_joint: bool = False):
    """Build a minimal SAPIEN-like dual-arm ALOHA robot for RoboTwin adapter tests."""
    # Rotated 90 deg about world +Z so local +X -> world +Y, local +Y -> world -X
    quat_z90 = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    quat_id = [1.0, 0.0, 0.0, 0.0]

    def _make_arm(prefix: str, q6_val: float):
        arm_joints = [
            _FakeSapienJoint(f"{prefix}_joint1", "revolute", np.array([[-3.0, 3.0]], dtype=np.float32)),
            _FakeSapienJoint(f"{prefix}_joint2", "revolute", np.array([[-2.0, 2.0]], dtype=np.float32)),
            _FakeSapienJoint(f"{prefix}_joint3", "revolute_unwrapped", np.array([[-2.0, 2.0]], dtype=np.float32)),
            _FakeSapienJoint(f"{prefix}_joint4", "revolute", np.array([[-np.inf, np.inf]], dtype=np.float32)),
            _FakeSapienJoint(f"{prefix}_joint5", "revolute", np.array([[-1.5, 1.5]], dtype=np.float32)),
            _FakeSapienJoint(f"{prefix}_joint6", "revolute", np.array([[-2.5, 2.5]], dtype=np.float32)),
        ]
        qvals = [0.1, -0.2, 0.3, 4.2, 0.0, q6_val]
        if include_extra_joint:
            # Prismatic joint inside arm_joints list must be ignored by revolute extractor
            arm_joints.append(
                _FakeSapienJoint(f"{prefix}_slider", "prismatic", np.array([[0.0, 0.05]], dtype=np.float32))
            )
            qvals.append(0.001)
        grip_joint = _FakeSapienJoint(f"{prefix}_joint7", "prismatic", np.array([[0.0, 0.04765]], dtype=np.float32))
        active = list(arm_joints) + [grip_joint]
        qpos = qvals + [0.02]
        return _FakeSapienEntity(active, qpos), arm_joints, [(grip_joint, 1.0, 0.0)]

    l_ent, l_arm, l_grip = _make_arm("fl", left_q6)
    r_ent, r_arm, r_grip = _make_arm("fr", right_q6)
    return SimpleNamespace(
        left_entity=l_ent,
        right_entity=r_ent,
        left_arm_joints=l_arm,
        right_arm_joints=r_arm,
        left_gripper=l_grip,
        right_gripper=r_grip,
        left_gripper_scale=(-0.01, 0.045),
        right_gripper_scale=(-0.01, 0.045),
        get_left_tcp_pose=lambda: [0.1, 0.2, 0.3, *quat_z90],
        get_right_tcp_pose=lambda: [-0.1, 0.2, 0.3, *quat_id],
        get_left_gripper_val=lambda: 0.55,
        get_right_gripper_val=lambda: 0.55,
    )


class ProprioceptionContractTests(unittest.TestCase):
    def test_hand_geometry_validation_and_orthogonality(self) -> None:
        hg = HandGeometry(
            closing_axis_local=[0.0, 2.0, -0.0],
            approach_axis_local=[3.0, 0.0, 0.0],
            housing_closing_span_m=0.14,
            housing_perp_span_m=0.06,
            housing_back_m=0.12,
            fingertip_forward_m=0.038,
            max_opening_m=0.09,
        )
        meta = hg.to_metadata()
        self.assertEqual(meta["closing_axis_local"], [0.0, 1.0, 0.0])
        self.assertEqual(meta["approach_axis_local"], [1.0, 0.0, 0.0])
        for v in meta["closing_axis_local"]:
            self.assertFalse(math.copysign(1.0, v) < 0.0 and v == 0.0)

        # Non-orthogonal closing & approach axes are rejected
        with self.assertRaises(ValidationError):
            HandGeometry(
                closing_axis_local=[0.0, 1.0, 0.0],
                approach_axis_local=[0.7, 0.7, 0.0],
            )
        # Negative / NaN / bool extents rejected
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local=[0.0, 1.0, 0.0], housing_closing_span_m=-0.01)
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local=[0.0, 1.0, 0.0], max_opening_m=0.0)
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local=[0.0, 1.0, 0.0], housing_back_m=True)  # type: ignore[arg-type]

    def test_joint_limit_tightest_and_arm_proprioception_validation(self) -> None:
        t1 = JointLimitTightest(
            joint="j2",
            index=2,
            total_joints=6,
            bound="upper",
            margin_rad=0.05,
        )
        self.assertNotIn("escape_rotation_axis_world", t1.to_metadata())

        # index > total_joints rejected
        with self.assertRaises(ValidationError):
            JointLimitTightest(joint="j7", index=7, total_joints=6, bound="lower", margin_rad=0.02)
        # bool index rejected
        with self.assertRaises(ValidationError):
            JointLimitTightest(joint="j1", index=True, total_joints=6, bound="lower", margin_rad=0.02)  # type: ignore[arg-type]

        # Tier-1 arm omits closing_axis_world cleanly
        ap = ArmProprioception(
            approach_axis_world=[0.0, 0.0, -2.0],
            joint_limit_margin_rad=0.05,
            joint_limit_tightest=t1,
        )
        meta = ap.to_metadata()
        self.assertEqual(meta["approach_axis_world"], [0.0, 0.0, -1.0])
        self.assertNotIn("closing_axis_world", meta)
        self.assertNotIn("gripper_opening_m", meta)

    def test_rotate_local_axis_matches_rotation_matrix_and_handles_edge_cases(self) -> None:
        def _quat_wxyz_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
            q = q_wxyz / np.linalg.norm(q_wxyz)
            w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            return np.array(
                [
                    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                    [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                    [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
                ],
                dtype=float,
            )

        rng = np.random.default_rng(42)
        for _ in range(16):
            q_wxyz = rng.normal(size=4)
            if np.linalg.norm(q_wxyz) < 1e-3:
                q_wxyz = np.array([1.0, 0.0, 0.0, 0.0])
            q_wxyz = q_wxyz * 2.5  # non-unit
            local = rng.normal(size=3)
            if np.linalg.norm(local) < 1e-3:
                local = np.array([1.0, 0.0, 0.0])
            expected = _quat_wxyz_to_mat(q_wxyz) @ (local / np.linalg.norm(local))
            got = rotate_local_axis(q_wxyz, local)
            self.assertIsNotNone(got)
            np.testing.assert_allclose(got, expected, atol=1e-12)

        # Positive-zero canonicalization
        got_zero = rotate_local_axis([1.0, 0.0, 0.0, 0.0], [-0.0, 1.0, -0.0])
        self.assertEqual(got_zero, [0.0, 1.0, 0.0])
        for v in got_zero:
            self.assertFalse(math.copysign(1.0, v) < 0.0 and v == 0.0)

        # Malformed / zero / NaN inputs return None
        self.assertIsNone(rotate_local_axis([0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0]))
        self.assertIsNone(rotate_local_axis([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
        self.assertIsNone(rotate_local_axis([float("nan"), 0.0, 0.0, 0.0], [1.0, 0.0, 0.0]))
        self.assertIsNone(rotate_local_axis([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]))

    def test_compute_revolute_joint_limits_tiers_and_boundaries(self) -> None:
        # Empty returns (None, None)
        self.assertEqual(compute_revolute_joint_limits([], [], [], []), (None, None))
        # Mismatched lengths raise ValueError
        with self.assertRaises(ValueError):
            compute_revolute_joint_limits(["j1", "j2"], [0.0], [-1.0, -1.0], [1.0, 1.0])

        # Unlimited joint (None / inf / lo>=hi) skipped from min but still counted in total_joints
        margin, tightest = compute_revolute_joint_limits(
            ["j1", "j2_unlimited", "j3", "j4_inf"],
            [0.0, 99.0, 0.92, -50.0],
            [-1.0, None, -1.0, -math.inf],
            [1.0, None, 1.0, math.inf],
            joint_axes_world=None,
        )
        self.assertAlmostEqual(margin, 0.08, places=7)
        self.assertEqual(
            tightest,
            {"joint": "j3", "index": 3, "total_joints": 4, "bound": "upper", "margin_rad": 0.08},
        )
        self.assertNotIn("escape_rotation_axis_world", tightest)

        # Tier-3 escape axis attached with right-hand sign (+ lower, - upper)
        _, tightest_lo = compute_revolute_joint_limits(
            ["j1", "j2"],
            [-0.95, 0.0],
            [-1.0, -1.0],
            [1.0, 1.0],
            joint_axes_world=[[0.0, 2.0, -0.0], [0.0, 0.0, 1.0]],
        )
        self.assertEqual(tightest_lo["bound"], "lower")
        self.assertEqual(tightest_lo["escape_rotation_axis_world"], [0.0, 1.0, 0.0])

        _, tightest_hi = compute_revolute_joint_limits(
            ["j1", "j2"],
            [0.0, 0.96],
            [-1.0, -1.0],
            [1.0, 1.0],
            joint_axes_world=[[1.0, 0.0, 0.0], [0.6, -0.8, 0.0]],
        )
        self.assertEqual(tightest_hi["bound"], "upper")
        self.assertEqual(tightest_hi["escape_rotation_axis_world"], [-0.6, 0.8, 0.0])

        # Rounding boundary at 0.14999 -> rounds to 0.15 -> omitted
        margin_edge, tightest_edge = compute_revolute_joint_limits(
            ["j1"], [1.0 - 0.14999], [-1.0], [1.0]
        )
        self.assertAlmostEqual(margin_edge, 0.14999, places=7)
        self.assertIsNone(tightest_edge)

        # Overshoot clamps to 0.0
        margin_over, tightest_over = compute_revolute_joint_limits(
            ["j1"], [1.05], [-1.0], [1.0]
        )
        self.assertEqual(margin_over, 0.0)
        self.assertEqual(tightest_over["margin_rad"], 0.0)
        self.assertEqual(tightest_over["bound"], "upper")

    def test_four_tier_degradation_with_diagnostics(self) -> None:
        # Tier 0: empty metadata -> graceful empty dict (never fabricates cues), no proactive warning
        arm_t0 = SimpleNamespace(metadata={})
        self.assertEqual(diagnose_proactive(arm_t0), {})
        self.assertEqual(
            diagnose_stop(arm_t0, remaining_delta_xyz=[0.0, 0.08, 0.0], hand_geometry=None),
            {},
        )
        # Joints known free without approach_axis_world -> EXTERNAL_COLLISION_JOINTS_FREE fallback
        arm_t0_jlm = SimpleNamespace(metadata={"joint_limit_margin_rad": 0.80})
        d0_free = diagnose_stop(arm_t0_jlm, remaining_delta_xyz=[0.0, 0.08, 0.0], hand_geometry=None)
        self.assertEqual(d0_free["cause_hint"], CauseHint.EXTERNAL_COLLISION_JOINTS_FREE.value)

        # Tier 1 (e.g. suction cup on revolute arm): approach + jlm + tightest (NO closing/hand_geometry/escape)
        _, tight_t1 = compute_revolute_joint_limits(["j1", "j2"], [0.0, 0.89], [-1.0, -1.0], [1.0, 1.0])
        arm_t1_tight = SimpleNamespace(
            metadata=ArmProprioception(
                approach_axis_world=[0.0, 0.0, -1.0],
                joint_limit_margin_rad=0.11,
                joint_limit_tightest=tight_t1,
            ).to_metadata()
        )
        pro1 = diagnose_proactive(arm_t1_tight)
        self.assertIn("joint_limit_tightest", pro1)
        self.assertNotIn("escape_rotation_axis_world", pro1["joint_limit_tightest"])

        arm_t1_free = SimpleNamespace(
            metadata=ArmProprioception(
                approach_axis_world=[0.0, 0.0, -1.0],
                joint_limit_margin_rad=0.80,
            ).to_metadata()
        )
        # Lateral stall -> LATERAL_STOP_OR_WRIST_CLEARANCE + wrist_clearance_tilt_axis_world (never overhang!)
        d1_lat = diagnose_stop(arm_t1_free, remaining_delta_xyz=[0.0, 0.08, 0.0], hand_geometry=None)
        self.assertEqual(d1_lat["cause_hint"], CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE.value)
        self.assertEqual(d1_lat["wrist_clearance_tilt_axis_world"], [1.0, 0.0, 0.0])
        # Axial stall -> AXIAL_CONTACT_TIP_OR_HOUSING
        d1_ax = diagnose_stop(arm_t1_free, remaining_delta_xyz=[0.0, 0.0, -0.08], hand_geometry=None)
        self.assertEqual(d1_ax["cause_hint"], CauseHint.AXIAL_CONTACT_TIP_OR_HOUSING.value)

        # Tier 2 (ALOHA parallel-jaw on 6-DoF IK): unlocks housing-overhang yaw attribution, no Tier-3 escape
        arm_t2_free = SimpleNamespace(
            metadata=ArmProprioception(
                approach_axis_world=[1.0, 0.0, 0.0],
                closing_axis_world=[0.0, 1.0, 0.0],
                joint_limit_margin_rad=0.80,
            ).to_metadata()
        )
        d2_overhang = diagnose_stop(
            arm_t2_free,
            remaining_delta_xyz=[0.0, 0.08, 0.0],
            hand_geometry=ALOHA_HAND_GEOMETRY.to_metadata(),
        )
        self.assertEqual(d2_overhang["cause_hint"], CauseHint.HOUSING_OVERHANG.value)

    def test_robotwin_adapter_tier_0_to_2_and_diagnostics_e2e(self) -> None:
        # Left arm has tight j6 (margin=0.05 rad < 0.15); right arm is free; extra prismatic joint excluded
        robot = _make_fake_robotwin_robot(left_q6=2.45, right_q6=0.0, include_extra_joint=True)
        left_state = measured_arm(robot, "left")
        right_state = measured_arm(robot, "right")

        # Left TCP is rotated +90 deg about Z: local +X -> world +Y, local +Y -> world -X
        np.testing.assert_allclose(left_state.metadata["approach_axis_world"], [0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(left_state.metadata["closing_axis_world"], [-1.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(left_state.metadata["joint_limit_margin_rad"], 0.05, places=6)
        self.assertEqual(
            left_state.metadata["joint_limit_tightest"],
            {
                "joint": "fl_joint6",
                "index": 6,
                "total_joints": 6,  # prismatic slider excluded; unlimited fl_joint4 included in chain count
                "bound": "upper",
                "margin_rad": 0.05,
            },
        )
        # Tier-3 escape axis intentionally omitted on RoboTwin 6-DoF IK
        self.assertNotIn("escape_rotation_axis_world", left_state.metadata["joint_limit_tightest"])

        # Right arm is free -> joint_limit_tightest omitted
        np.testing.assert_allclose(right_state.metadata["approach_axis_world"], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(right_state.metadata["closing_axis_world"], [0.0, 1.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(right_state.metadata["joint_limit_margin_rad"], 1.5, places=6)
        self.assertNotIn("joint_limit_tightest", right_state.metadata)

        # RoboTwinAdapter exposes hand_geometry for both arms and feeds cleanly into diagnostics
        obs = {"observation": {c: {} for c in ("head_camera", "left_camera", "right_camera")}}
        env = SimpleNamespace(
            robot=robot,
            step_lim=100,
            take_action_cnt=0,
            eval_success=False,
            get_obs=lambda: obs,
        )
        adapter = RoboTwinAdapter(
            env, episode_id="ep1", instruction="pick cube", metadata={}, depth_enabled=False
        )
        hg_map = adapter.description.metadata["hand_geometry"]
        self.assertEqual(set(hg_map.keys()), {"left", "right"})
        self.assertEqual(hg_map["left"], ALOHA_HAND_GEOMETRY.to_metadata())

        # End-to-end: right arm stalled laterally along its wide closing axis (+Y) -> overhang attribution
        diag_right = diagnose_stop(
            right_state,
            remaining_delta_xyz=[0.0, 0.08, 0.0],
            hand_geometry=hg_map["right"],
        )
        self.assertEqual(diag_right["cause_hint"], CauseHint.HOUSING_OVERHANG.value)

        # End-to-end: left arm pinned at j6 -> JOINT_LIMIT_PINNED without escape_rotation_axis_world
        diag_left = diagnose_stop(
            left_state,
            remaining_delta_xyz=[0.0, 0.08, 0.0],
            hand_geometry=hg_map["left"],
        )
        self.assertEqual(diag_left["cause_hint"], CauseHint.JOINT_LIMIT_PINNED.value)
        self.assertNotIn("escape_rotation_axis_world", diag_left["joint_limit_tightest"])

    def test_gripper_schema_gates_suggested_skill_and_lazy_package_import(self) -> None:
        # 1. skill_routing_enabled=False omits suggested_skill everywhere
        specs_off = {s.name: s for s in tool_specs(["arm"], skill_routing_enabled=False)}
        for name in ("move", "grasp", "release"):
            self.assertNotIn("suggested_skill", specs_off[name].description)

        # 2. skill_routing_enabled=True includes suggested_skill on move and grasp, NOT release
        specs_on = {s.name: s for s in tool_specs(["arm"], skill_routing_enabled=True)}
        self.assertIn("suggested_skill", specs_on["move"].description)
        self.assertIn("suggested_skill", specs_on["grasp"].description)
        self.assertNotIn("suggested_skill", specs_on["release"].description)

        # 3. _run_motion_program does NOT call skill_router.evaluate when backend.last_reply is None
        calls = []

        class _SpyRouter:
            def evaluate(self, tool_name, feedback):
                calls.append((tool_name, feedback))
                return "should_not_fire"

        class _ZeroStepExecutor:
            def __init__(self, backend):
                self._backend = backend

            def move(self, request):
                return {"stop_reason": "planning_rejected", "steps_executed": 0, "no_execution": True}

        import pi_rua.embodied.manipulation.provider as prov_mod
        from pi_rua.core.contracts import RequestRejected

        class _FakeState:
            def model_copy(self, deep: bool = True):
                return self

        fake_state = _FakeState()
        fake_desc = SimpleNamespace(environment=SimpleNamespace(arms=[], metadata={}))
        fake_ep = SimpleNamespace(
            description=fake_desc,
            require_active=lambda: None,
            state=fake_state,
            env=SimpleNamespace(info=fake_desc),
            accept_primitive=lambda reply: None,
        )
        tools = GripperTools(fake_ep, skill_router=_SpyRouter())
        orig_exec = prov_mod.MotionExecutor
        prov_mod.MotionExecutor = _ZeroStepExecutor
        try:
            with self.assertRaises(RequestRejected):
                tools._run_motion_program(SimpleNamespace(), "move", tool_name="move")
        finally:
            prov_mod.MotionExecutor = orig_exec
        self.assertEqual(calls, [])

        # 4. Lazy tools/gripper/__init__.py: importing diagnostics does not pull in provider or PIL
        code = (
            "import sys; "
            "import pi_rua.embodied.manipulation.diagnostics; "
            "assert 'pi_rua.embodied.manipulation.provider' not in sys.modules, 'provider eagerly imported'; "
            "assert 'PIL' not in sys.modules, 'PIL eagerly imported'; "
            "from pi_rua.embodied.manipulation import GripperTools; "
            "assert GripperTools.__name__ == 'GripperTools'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"Lazy import check failed:\n{proc.stderr}")

    def test_proprioception_module_is_numpy_free_and_supports_numpy_duck_typing(self) -> None:
        import ast
        from pathlib import Path

        import pi_rua.core.proprioception as proprio_mod

        # 1. Static AST check: proprioception.py never imports numpy
        tree = ast.parse(Path(proprio_mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "numpy")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotEqual(node.module.split(".")[0], "numpy")

        # 2. Fresh subprocess check: importing proprioception does not load numpy
        code = (
            "import sys; "
            "import pi_rua.core.proprioception as p; "
            "assert 'numpy' not in sys.modules, 'numpy eagerly imported by proprioception'; "
            "assert p.rotate_local_axis([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0]) == [1.0, 0.0, 0.0]"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"Numpy-free import check failed:\n{proc.stderr}")

        # 3. NumPy scalars and 1D arrays accepted via duck-typing
        hg = HandGeometry(
            closing_axis_local=np.array([0.0, 2.0, -0.0], dtype=np.float64),
            approach_axis_local=np.array([3.0, 0.0, 0.0], dtype=np.float32),
            housing_closing_span_m=np.float64(0.14),
            housing_perp_span_m=np.float32(0.06),
            housing_back_m=np.int64(0),
            fingertip_forward_m=np.float64(0.038),
            max_opening_m=np.float64(0.09),
        )
        self.assertEqual(hg.closing_axis_local, [0.0, 1.0, 0.0])
        self.assertEqual(hg.approach_axis_local, [1.0, 0.0, 0.0])
        self.assertEqual(hg.housing_back_m, 0.0)

        t = JointLimitTightest(
            joint="j2",
            index=np.int64(2),
            total_joints=np.int32(6),
            bound="upper",
            margin_rad=np.float64(0.05),
            escape_rotation_axis_world=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )
        self.assertIs(type(t.index), int)
        self.assertIs(type(t.total_joints), int)
        self.assertEqual(t.index, 2)
        self.assertEqual(t.total_joints, 6)

        ap = ArmProprioception(
            approach_axis_world=np.array([0.0, 0.0, -2.0], dtype=np.float64),
            closing_axis_world=np.array([0.0, 2.0, 0.0], dtype=np.float32),
            joint_limit_margin_rad=np.float64(0.05),
            gripper_opening_m=np.float32(0.04),
            joint_limit_tightest=t,
        )
        self.assertEqual(ap.approach_axis_world, [0.0, 0.0, -1.0])
        self.assertEqual(ap.closing_axis_world, [0.0, 1.0, 0.0])

        margin, tightest = compute_revolute_joint_limits(
            ["j1", "j2"],
            np.array([-0.95, 0.0], dtype=np.float64),
            np.array([-1.0, -1.0], dtype=np.float64),
            np.array([1.0, 1.0], dtype=np.float64),
            joint_axes_world=np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        )
        self.assertAlmostEqual(margin, 0.05, places=7)
        self.assertEqual(tightest["escape_rotation_axis_world"], [0.0, 1.0, 0.0])

        # 4. np.bool_ rejected everywhere (including NumPy 2.x numpy.bool)
        with self.assertRaises(ValidationError):
            JointLimitTightest(joint="j1", index=np.bool_(True), total_joints=6, bound="lower", margin_rad=0.05)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            JointLimitTightest(joint="j1", index=1, total_joints=np.bool_(True), bound="lower", margin_rad=0.05)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            JointLimitTightest(joint="j1", index=1, total_joints=6, bound="lower", margin_rad=np.bool_(False))  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local=[0.0, 1.0, 0.0], housing_back_m=np.bool_(True))  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local=np.array([True, False, False]))  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            ArmProprioception(joint_limit_margin_rad=np.bool_(True))  # type: ignore[arg-type]
        self.assertIsNone(rotate_local_axis(np.array([True, False, False, False]), [1.0, 0.0, 0.0]))
        self.assertEqual(
            compute_revolute_joint_limits(["j1"], [np.bool_(True)], [-1.0], [1.0]),  # type: ignore[list-item]
            (None, None),
        )

        # 5. Non-1D arrays and strings/dicts/sets rejected cleanly
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local=np.eye(3))
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local=np.array(1.0))
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local="123")
        with self.assertRaises(ValidationError):
            HandGeometry(closing_axis_local={0: 1.0, 1: 0.0, 2: 0.0})
        self.assertIsNone(rotate_local_axis(np.eye(2), [1.0, 0.0, 0.0]))
        self.assertIsNone(rotate_local_axis("1234", "123"))


if __name__ == "__main__":
    unittest.main()
