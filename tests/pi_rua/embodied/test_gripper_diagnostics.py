"""Unit and end-to-end tests for the 3-stage gripper diagnostics pipeline (Phase 3 / Iter-7 Pillar 2)."""

from __future__ import annotations

import math
import unittest
from types import MappingProxyType, SimpleNamespace

import numpy as np

from pi_rua.core.contracts import (
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    Pose,
    StepReceipt,
)
from pi_rua.embodied.manipulation.contracts import MoveRequest, MoveTarget
from pi_rua.embodied.manipulation.diagnostics import (
    DEFAULT_CONFIG,
    CauseHint,
    DiagnosticConfig,
    analyze_housing_clearance,
    analyze_joint_limits,
    analyze_motion_direction,
    classify_stall_cause,
    diagnose_proactive,
    diagnose_stop,
    sanitize_joint_limit_tightest,
)
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.embodied.manipulation.pose import (
    relative_rotation,
    rotate_vector,
    rpy_to_quaternion,
)
from pi_rua.embodied.presentation import compact_embodied_tool_payload as compact_tool_payload

PANDA_HG = {
    "housing_closing_span_m": 0.2044,
    "housing_perp_span_m": 0.0634,
    "housing_back_m": 0.1193,
    "fingertip_forward_m": 0.0128,
}

SYM_HG = {
    "housing_closing_span_m": 0.08,
    "housing_perp_span_m": 0.07,
    "housing_back_m": 0.10,
    "fingertip_forward_m": 0.02,
}


def _tightest(margin_rad: float = 0.05, *, escape_axis=None) -> dict:
    payload = {
        "joint": "robot0_joint4",
        "index": 4,
        "total_joints": 7,
        "bound": "upper",
        "margin_rad": margin_rad,
    }
    if escape_axis is not None:
        payload["escape_rotation_axis_world"] = escape_axis
    return payload


def _arm(metadata: dict | MappingProxyType | None = None):
    return SimpleNamespace(metadata={} if metadata is None else metadata)


class _ScriptedMoveEnv:
    """Minimal mock backend for end-to-end MotionExecutor.move() diagnostics tests."""

    def __init__(self, arms_meta: dict[str, dict], hg: dict[str, dict] | None, pos_fn):
        self.description = EnvironmentDescription(
            control_frequency_hz=20.0,
            max_episode_steps=100,
            arms=[
                ArmDescription(
                    name=name,
                    control_frame=f"{name}_ee",
                    grasp_site_description="pad center",
                    rotation_radius_m=0.1,
                )
                for name in arms_meta
            ],
            metadata={"hand_geometry": hg} if hg is not None else {},
        )
        self._v = 0
        self._arms_meta = arms_meta
        self._pos_fn = pos_fn

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(
            state_version=self._v,
            native_steps=self._v,
            arms={
                name: ArmState(
                    control_pose=Pose(
                        position=self._pos_fn(name, self._v),
                        quaternion=(1.0, 0.0, 0.0, 0.0),
                    ),
                    gripper=1.0,
                    gripper_command=1.0,
                    metadata=dict(meta),
                )
                for name, meta in self._arms_meta.items()
            },
        )

    def step_pose(self, command) -> StepReceipt:
        self._v += 1
        return StepReceipt(accepted=True, state=self.read_state())


class GripperDiagnosticsTests(unittest.TestCase):
    def test_wrist_clearance_tilt_axis_sign_end_to_end_3d_orientations(self):
        """Rotating +0.5 rad around wrist_clearance_tilt_axis_world tilts +a toward +u and -a away from +u."""
        cases = [
            # Vertical downward approach (canonical LIBERO-10-3 & LIBERO-10-9): a = [0, 0, -1]
            ("down_push_pos_y", rpy_to_quaternion([math.pi, 0.0, 0.0]), [0.0, 0.0, 1.0], [0.0, 0.08, 0.0], [1.0, 0.0, 0.0]),
            ("down_push_neg_y", rpy_to_quaternion([math.pi, 0.0, 0.0]), [0.0, 0.0, 1.0], [0.0, -0.08, 0.0], [-1.0, 0.0, 0.0]),
            ("down_push_pos_x", rpy_to_quaternion([math.pi, 0.0, 0.0]), [0.0, 0.0, 1.0], [0.08, 0.0, 0.0], [0.0, -1.0, 0.0]),
            ("down_push_neg_x", rpy_to_quaternion([math.pi, 0.0, 0.0]), [0.0, 0.0, 1.0], [-0.08, 0.0, 0.0], [0.0, 1.0, 0.0]),
            # Mixed lateral + slight downward (axial_cos = 0.447 < 0.70 -> lateral)
            ("down_mixed_lat", rpy_to_quaternion([math.pi, 0.0, 0.0]), [0.0, 0.0, 1.0], [0.0, 0.08, -0.04], [1.0, 0.0, 0.0]),
            # Horizontal +X approach: a = [1, 0, 0], blocked lifting +Z -> axis = [0, -1, 0]
            ("horiz_x_push_pos_z", rpy_to_quaternion([0.0, math.pi / 2.0, 0.0]), [0.0, 0.0, 1.0], [0.0, 0.0, 0.06], [0.0, -1.0, 0.0]),
            ("horiz_x_push_pos_y", rpy_to_quaternion([0.0, math.pi / 2.0, 0.0]), [0.0, 0.0, 1.0], [0.0, 0.06, 0.0], [0.0, 0.0, 1.0]),
            # Tilted 45 deg in XZ
            ("tilted_45_xz", rpy_to_quaternion([0.0, 3.0 * math.pi / 4.0, 0.0]), [0.0, 0.0, 1.0], [0.0, 0.07, 0.0], None),
            # Arbitrary 3D orientations with diverse tool-local approach conventions (+Z, -Z, +X)
            ("arb_1_z", rpy_to_quaternion([0.37, -0.61, 1.14]), [0.0, 0.0, 1.0], [0.05, 0.06, -0.02], None),
            ("arb_2_neg_z", rpy_to_quaternion([-1.2, 0.45, -2.1]), [0.0, 0.0, -1.0], [0.07, 0.02, 0.05], None),
            ("arb_3_pos_x", rpy_to_quaternion([2.3, 0.85, -0.7]), [1.0, 0.0, 0.0], [0.02, 0.05, 0.06], None),
        ]

        theta = 0.5
        for label, q_start, local_approach, rem_raw, expected_axis in cases:
            with self.subTest(case=label):
                a_world = rotate_vector(q_start, local_approach)
                a_world = a_world / float(np.linalg.norm(a_world))
                rem = np.asarray(rem_raw, dtype=float)
                # Ensure test case is genuinely non-axial (lateral)
                self.assertLess(abs(float(np.dot(rem / np.linalg.norm(rem), a_world))), 0.70)

                rem_perp = rem - float(np.dot(rem, a_world)) * a_world
                u_world = rem_perp / float(np.linalg.norm(rem_perp))

                arm = _arm(
                    {
                        "joint_limit_margin_rad": 0.9,
                        "approach_axis_world": a_world.tolist(),
                    }
                )
                diag = diagnose_stop(
                    arm,
                    remaining_delta_xyz=rem.tolist(),
                    position_reached=False,
                    hand_geometry=None,
                    kind="stall",
                )
                self.assertEqual(diag["cause_hint"], CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE.value)
                axis = diag["wrist_clearance_tilt_axis_world"]
                self.assertEqual(len(axis), 3)
                # Positive-zero canonicalization check
                for comp in axis:
                    if comp == 0.0:
                        self.assertGreater(math.copysign(1.0, comp), 0.0)
                if expected_axis is not None:
                    self.assertEqual(axis, expected_axis)

                axis_arr = np.asarray(axis, dtype=float)
                self.assertAlmostEqual(float(np.linalg.norm(axis_arr)), 1.0, delta=2e-3)

                # Apply real world-frame relative_rotation(+theta) and verify fingertip/wrist motion
                q_pos = relative_rotation(q_start, axis, +theta, "world")
                a_pos = rotate_vector(q_pos, local_approach)
                wrist_pos = -a_pos

                # Fingertip axis +a tilts strictly toward +u by sin(theta)
                self.assertGreater(float(np.dot(a_pos, u_world)), 0.45)
                self.assertAlmostEqual(float(np.dot(a_pos, u_world)), math.sin(theta), delta=2e-3)
                # Wrist/back-of-hand -a swings strictly away from +u (toward -u)
                self.assertLess(float(np.dot(wrist_pos, u_world)), -0.45)
                self.assertAlmostEqual(float(np.dot(wrist_pos, u_world)), -math.sin(theta), delta=2e-3)
                # Pure rotation in span(a, u): remains orthogonal to tilt axis
                self.assertLess(abs(float(np.dot(a_pos, axis_arr))), 2e-3)

                # Opposite sign (-theta) would lean the wrist INTO +u (proving sign correctness)
                q_neg = relative_rotation(q_start, axis, -theta, "world")
                wrist_neg = -rotate_vector(q_neg, local_approach)
                self.assertGreater(float(np.dot(wrist_neg, u_world)), 0.45)

    def test_axial_stalls_never_emit_housing_overhang_or_wrist_tilt(self):
        arm_asym = _arm(
            {
                "joint_limit_margin_rad": 0.9,
                "approach_axis_world": [0.0, 0.0, -1.0],
                "closing_axis_world": [0.0, 1.0, 0.0],
            }
        )
        # Pure down (+a), pure up (-a), exact boundary cos=0.70, and oblique cos=0.80 where yaw would reduce extent
        s_lat = math.sqrt(1.0 - 0.70 * 0.70)
        axial_deltas = [
            [0.0, 0.0, -0.05],
            [0.0, 0.0, 0.05],
            [0.0, 0.1 * s_lat, -0.1 * 0.70],
            [0.0, 0.06, -0.08],  # cos = 0.80, yaw_reduces_extent = 0.6*(0.1022-0.0317) = 0.0423 >= 0.02
        ]
        for delta in axial_deltas:
            with self.subTest(delta=delta):
                diag = diagnose_stop(
                    arm_asym,
                    remaining_delta_xyz=delta,
                    position_reached=False,
                    hand_geometry=PANDA_HG,
                    kind="stall",
                )
                self.assertEqual(diag["cause_hint"], CauseHint.AXIAL_CONTACT_TIP_OR_HOUSING.value)
                self.assertNotEqual(diag["cause_hint"], CauseHint.HOUSING_OVERHANG.value)
                self.assertNotIn("wrist_clearance_tilt_axis_world", diag)
                self.assertEqual(diag["housing_wide_axis_world"], [0.0, 1.0, 0.0])
                self.assertEqual(diag["housing_lateral_half_extents_m"], [0.1022, 0.0317])

        # Axial stall with symmetric housing omits housing_wide_axis_world but stays neutral axial
        diag_sym = diagnose_stop(
            arm_asym,
            remaining_delta_xyz=[0.0, 0.0, -0.05],
            position_reached=False,
            hand_geometry=SYM_HG,
            kind="stall",
        )
        self.assertEqual(diag_sym["cause_hint"], CauseHint.AXIAL_CONTACT_TIP_OR_HOUSING.value)
        self.assertNotIn("housing_wide_axis_world", diag_sym)
        self.assertNotIn("wrist_clearance_tilt_axis_world", diag_sym)

        # Axial stall without hand_geometry or closing_axis_world still classifies axial
        arm_no_closing = _arm({"joint_limit_margin_rad": 0.9, "approach_axis_world": [0.0, 0.0, -1.0]})
        diag_no_hg = diagnose_stop(
            arm_no_closing,
            remaining_delta_xyz=[0.0, 0.0, -0.05],
            position_reached=False,
            hand_geometry=None,
            kind="stall",
        )
        self.assertEqual(
            diag_no_hg,
            {
                "joint_limit_margin_rad": 0.9,
                "cause_hint": CauseHint.AXIAL_CONTACT_TIP_OR_HOUSING.value,
            },
        )

    def test_lateral_overhang_vs_lateral_wrist_clearance_and_boundary(self):
        # Just below axial_min_cos (0.699 < 0.70): lateral!
        cos_lat = 0.699
        sin_lat = math.sqrt(1.0 - cos_lat * cos_lat)
        delta_edge_lat = [0.0, 0.1 * sin_lat, -0.1 * cos_lat]

        # Wide face along +Y -> yaw_reduces_extent=True -> HOUSING_OVERHANG (no wrist tilt)
        arm_wide = _arm(
            {
                "joint_limit_margin_rad": 0.9,
                "approach_axis_world": [0.0, 0.0, -1.0],
                "closing_axis_world": [0.0, 1.0, 0.0],
            }
        )
        diag_overhang = diagnose_stop(
            arm_wide,
            remaining_delta_xyz=delta_edge_lat,
            position_reached=False,
            hand_geometry=PANDA_HG,
            kind="stall",
        )
        self.assertEqual(diag_overhang["cause_hint"], CauseHint.HOUSING_OVERHANG.value)
        self.assertGreater(
            diag_overhang["hand_extent_along_remaining_m"],
            diag_overhang["hand_min_extent_after_yaw_m"],
        )
        self.assertEqual(diag_overhang["housing_wide_axis_world"], [0.0, 1.0, 0.0])
        self.assertEqual(diag_overhang["housing_lateral_half_extents_m"], [0.1022, 0.0317])
        self.assertNotIn("wrist_clearance_tilt_axis_world", diag_overhang)

        # Narrow face along +Y -> yaw_reduces_extent=False -> LATERAL_STOP_OR_WRIST_CLEARANCE + tilt axis
        arm_narrow = _arm(
            {
                "joint_limit_margin_rad": 0.9,
                "approach_axis_world": [0.0, 0.0, -1.0],
                "closing_axis_world": [1.0, 0.0, 0.0],
            }
        )
        diag_narrow = diagnose_stop(
            arm_narrow,
            remaining_delta_xyz=delta_edge_lat,
            position_reached=False,
            hand_geometry=PANDA_HG,
            kind="stall",
        )
        self.assertEqual(diag_narrow["cause_hint"], CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE.value)
        self.assertEqual(diag_narrow["wrist_clearance_tilt_axis_world"], [1.0, 0.0, 0.0])
        self.assertEqual(diag_narrow["housing_wide_axis_world"], [1.0, 0.0, 0.0])
        self.assertEqual(diag_narrow["housing_lateral_half_extents_m"], [0.1022, 0.0317])

        # Symmetric housing on lateral stall -> LATERAL_STOP_OR_WRIST_CLEARANCE + tilt axis, no wide_axis
        diag_sym_lat = diagnose_stop(
            arm_wide,
            remaining_delta_xyz=[0.0, 0.08, 0.0],
            position_reached=False,
            hand_geometry=SYM_HG,
            kind="stall",
        )
        self.assertEqual(diag_sym_lat["cause_hint"], CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE.value)
        self.assertEqual(diag_sym_lat["wrist_clearance_tilt_axis_world"], [1.0, 0.0, 0.0])
        self.assertNotIn("housing_wide_axis_world", diag_sym_lat)
        self.assertNotIn("housing_lateral_half_extents_m", diag_sym_lat)

        # No hand_geometry and no closing_axis_world -> Stage 2 alone produces LATERAL_STOP_OR_WRIST_CLEARANCE
        arm_approach_only = _arm(
            {
                "joint_limit_margin_rad": 0.9,
                "approach_axis_world": [0.0, 0.0, -1.0],
            }
        )
        diag_no_hg = diagnose_stop(
            arm_approach_only,
            remaining_delta_xyz=[0.0, 0.08, 0.0],
            position_reached=False,
            hand_geometry=None,
            kind="stall",
        )
        self.assertEqual(
            diag_no_hg,
            {
                "joint_limit_margin_rad": 0.9,
                "cause_hint": CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE.value,
                "wrist_clearance_tilt_axis_world": [1.0, 0.0, 0.0],
            },
        )

    def test_external_collision_joints_free_fallbacks(self):
        # 1. Missing approach_axis_world (RoboTwin/CALVIN/IK compatibility)
        arm_no_approach = _arm({"joint_limit_margin_rad": 0.75, "closing_axis_world": [0.0, 1.0, 0.0]})
        self.assertEqual(
            diagnose_stop(arm_no_approach, remaining_delta_xyz=[0.0, 0.08, 0.0], hand_geometry=PANDA_HG),
            {"joint_limit_margin_rad": 0.75, "cause_hint": CauseHint.EXTERNAL_COLLISION_JOINTS_FREE.value},
        )

        # 2. Tiny remaining delta (<= 1e-4) or missing/non-finite delta
        arm_full = _arm(
            {
                "joint_limit_margin_rad": 0.75,
                "approach_axis_world": [0.0, 0.0, -1.0],
                "closing_axis_world": [0.0, 1.0, 0.0],
            }
        )
        for small_delta in ([0.0, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 5e-5, 0.0], None, [0.0, float("nan"), 0.0]):
            with self.subTest(small_delta=small_delta):
                self.assertEqual(
                    diagnose_stop(arm_full, remaining_delta_xyz=small_delta, hand_geometry=PANDA_HG),
                    {"joint_limit_margin_rad": 0.75, "cause_hint": CauseHint.EXTERNAL_COLLISION_JOINTS_FREE.value},
                )

        # 3. Pure orientation stall (position_reached=True even with non-zero drift)
        self.assertEqual(
            diagnose_stop(
                arm_full,
                remaining_delta_xyz=[0.0, 0.05, 0.0],
                position_reached=True,
                hand_geometry=PANDA_HG,
            ),
            {"joint_limit_margin_rad": 0.75, "cause_hint": CauseHint.EXTERNAL_COLLISION_JOINTS_FREE.value},
        )

    def test_exact_rounding_boundaries_across_stages_and_entrypoints(self):
        boundary_cases = [
            # (raw_jlm, expected_margin, expected_status, expect_tightest, expect_stall_cause, expect_proactive)
            (-0.05, 0.0, "pinned", True, CauseHint.JOINT_LIMIT_PINNED.value, True),
            (-0.0, 0.0, "pinned", True, CauseHint.JOINT_LIMIT_PINNED.value, True),
            (0.07994, 0.0799, "pinned", True, CauseHint.JOINT_LIMIT_PINNED.value, True),
            (0.07999, 0.08, "warn", True, None, True),
            (0.08, 0.08, "warn", True, None, True),
            (0.14994, 0.1499, "warn", True, None, True),
            (0.14999, 0.15, "mid", False, None, False),
            (0.15, 0.15, "mid", False, None, False),
            (0.20, 0.20, "mid", False, None, False),
            (0.20004, 0.20, "mid", False, None, False),
            (0.20006, 0.2001, "free", False, CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE.value, False),
        ]

        for raw_jlm, exp_margin, exp_status, exp_tight, exp_cause, exp_proactive in boundary_cases:
            with self.subTest(raw_jlm=raw_jlm):
                arm = _arm(
                    {
                        "joint_limit_margin_rad": raw_jlm,
                        "joint_limit_tightest": _tightest(raw_jlm, escape_axis=[0.0, 1.0, 0.0]),
                        "approach_axis_world": [0.0, 0.0, -1.0],
                        "closing_axis_world": [1.0, 0.0, 0.0],
                    }
                )
                ja = analyze_joint_limits(arm)
                self.assertEqual(ja.margin_rad, exp_margin)
                if exp_margin == 0.0:
                    self.assertGreater(math.copysign(1.0, ja.margin_rad), 0.0)
                self.assertEqual(ja.status, exp_status)
                self.assertEqual(ja.tightest is not None, exp_tight)

                diag = diagnose_stop(
                    arm,
                    remaining_delta_xyz=[0.0, 0.08, 0.0],
                    position_reached=False,
                    hand_geometry=PANDA_HG,
                    kind="stall",
                )
                self.assertEqual(diag["joint_limit_margin_rad"], exp_margin)
                self.assertEqual("joint_limit_tightest" in diag, exp_tight)
                self.assertEqual(diag.get("cause_hint"), exp_cause)
                if exp_status == "pinned":
                    self.assertNotIn("hand_extent_along_remaining_m", diag)
                    self.assertNotIn("housing_wide_axis_world", diag)
                    self.assertNotIn("wrist_clearance_tilt_axis_world", diag)
                elif exp_status == "free":
                    self.assertIn("hand_extent_along_remaining_m", diag)
                    self.assertEqual(diag["wrist_clearance_tilt_axis_world"], [1.0, 0.0, 0.0])
                else:
                    # warn / mid: housing extents kept, no cause_hint, no wrist_clearance_tilt_axis_world
                    self.assertIn("hand_extent_along_remaining_m", diag)
                    self.assertNotIn("wrist_clearance_tilt_axis_world", diag)

                proactive = diagnose_proactive(arm)
                if exp_proactive:
                    self.assertIn("joint_limit_tightest", proactive)
                    self.assertEqual(proactive["joint_limit_tightest"]["margin_rad"], exp_margin)
                else:
                    self.assertEqual(proactive, {})

        # Non-finite / bool / missing jlm -> status="unknown"
        for bad_jlm in (None, True, False, np.bool_(True), float("nan"), float("inf"), "0.05"):
            with self.subTest(bad_jlm=bad_jlm):
                arm = _arm({"joint_limit_margin_rad": bad_jlm, "joint_limit_tightest": _tightest(0.02)})
                ja = analyze_joint_limits(arm)
                self.assertIsNone(ja.margin_rad)
                self.assertEqual(ja.status, "unknown")
                self.assertIsNone(ja.tightest)
                self.assertEqual(diagnose_proactive(arm), {})

    def test_max_steps_preserves_only_if_tight_contract(self):
        # 1. Pinned (< 0.08): margin + tightest + joint_limit_pinned ONLY (zero housing/wrist-tilt)
        arm_pinned = _arm(
            {
                "joint_limit_margin_rad": 0.07994,
                "joint_limit_tightest": _tightest(0.07994, escape_axis=[0.0, 3.0, 4.0]),
                "approach_axis_world": [0.0, 0.0, -1.0],
                "closing_axis_world": [0.0, 1.0, 0.0],
            }
        )
        ms_pinned = diagnose_stop(
            arm_pinned,
            remaining_delta_xyz=[0.0, 0.08, 0.0],
            hand_geometry=PANDA_HG,
            kind="max_steps",
        )
        self.assertEqual(
            ms_pinned,
            {
                "joint_limit_margin_rad": 0.0799,
                "joint_limit_tightest": {
                    "joint": "robot0_joint4",
                    "index": 4,
                    "total_joints": 7,
                    "bound": "upper",
                    "margin_rad": 0.0799,
                    "escape_rotation_axis_world": [0.0, 0.6, 0.8],
                },
                "cause_hint": CauseHint.JOINT_LIMIT_PINNED.value,
            },
        )

        # 2. Warn ([0.08, 0.15)): margin + tightest, NO cause_hint, NO housing/wrist-tilt
        for warn_jlm, expected in ((0.07999, 0.08), (0.12, 0.12), (0.14994, 0.1499)):
            arm_warn = _arm(
                {
                    "joint_limit_margin_rad": warn_jlm,
                    "joint_limit_tightest": _tightest(warn_jlm),
                    "approach_axis_world": [0.0, 0.0, -1.0],
                    "closing_axis_world": [0.0, 1.0, 0.0],
                }
            )
            ms_warn = diagnose_stop(
                arm_warn,
                remaining_delta_xyz=[0.0, 0.08, 0.0],
                hand_geometry=PANDA_HG,
                kind="max_steps",
            )
            self.assertEqual(ms_warn["joint_limit_margin_rad"], expected)
            self.assertIn("joint_limit_tightest", ms_warn)
            self.assertNotIn("cause_hint", ms_warn)
            self.assertNotIn("hand_extent_along_remaining_m", ms_warn)
            self.assertNotIn("wrist_clearance_tilt_axis_world", ms_warn)

        # 3. >= 0.15 or unknown: strictly empty {} (never collision/housing/wrist-tilt)
        for free_jlm in (0.14999, 0.15, 0.25, 0.9, None):
            arm_free = _arm(
                {
                    "joint_limit_margin_rad": free_jlm,
                    "joint_limit_tightest": _tightest(0.05),
                    "approach_axis_world": [0.0, 0.0, -1.0],
                    "closing_axis_world": [0.0, 1.0, 0.0],
                }
            )
            self.assertEqual(
                diagnose_stop(
                    arm_free,
                    remaining_delta_xyz=[0.0, 0.08, 0.0],
                    hand_geometry=PANDA_HG,
                    kind="max_steps",
                ),
                {},
            )

        with self.assertRaises(ValueError):
            diagnose_stop(arm_pinned, kind="unknown_kind")  # type: ignore[arg-type]

    def test_sanitize_joint_limit_tightest_and_motion_executor_delegate(self):
        self.assertIs(MotionExecutor._sanitize_joint_limit_tightest, sanitize_joint_limit_tightest)
        raw = MappingProxyType(
            {
                "joint": "  robot0_joint6  ",
                "index": np.int64(6),
                "total_joints": np.int64(7),
                "bound": "lower",
                "margin_rad": np.float64(-0.002),
                "escape_rotation_axis_world": np.array([0.0, -3.0, 4.0]),
            }
        )
        sanitized = sanitize_joint_limit_tightest(raw)
        self.assertEqual(
            sanitized,
            {
                "joint": "robot0_joint6",
                "index": 6,
                "total_joints": 7,
                "bound": "lower",
                "margin_rad": 0.0,
                "escape_rotation_axis_world": [0.0, -0.6, 0.8],
            },
        )
        self.assertGreater(math.copysign(1.0, sanitized["margin_rad"]), 0.0)
        for bad in (
            None,
            "not-a-dict",
            {"joint": "   ", "index": 1, "total_joints": 7, "bound": "lower", "margin_rad": 0.0},
            {"joint": "j1", "index": np.bool_(True), "total_joints": 7, "bound": "lower", "margin_rad": 0.0},
            {"joint": "j1", "index": 0, "total_joints": 7, "bound": "lower", "margin_rad": 0.0},
            {"joint": "j1", "index": 8, "total_joints": 7, "bound": "lower", "margin_rad": 0.0},
            {"joint": "j1", "index": 1, "total_joints": 7, "bound": "middle", "margin_rad": 0.0},
            {"joint": "j1", "index": 1, "total_joints": 7, "bound": "upper", "margin_rad": True},
        ):
            self.assertIsNone(sanitize_joint_limit_tightest(bad))

    def test_stage_isolation_and_custom_config(self):
        cfg = DiagnosticConfig(
            jlm_pinned_rad=0.10,
            jlm_warn_rad=0.20,
            jlm_free_rad=0.30,
            axial_min_cos=0.80,
            housing_asym_min_half_m=0.05,
        )
        arm = _arm(
            {
                "joint_limit_margin_rad": 0.09,
                "joint_limit_tightest": _tightest(0.09),
                "approach_axis_world": [0.0, 0.0, -1.0],
                "closing_axis_world": [0.0, 1.0, 0.0],
            }
        )
        self.assertEqual(analyze_joint_limits(arm, cfg=cfg).status, "pinned")
        self.assertEqual(analyze_joint_limits(arm, cfg=DEFAULT_CONFIG).status, "warn")

        # cos=0.75 is axial under default 0.70, lateral under custom 0.80
        delta = [0.0, math.sqrt(1.0 - 0.75 * 0.75), -0.75]
        self.assertTrue(analyze_motion_direction(arm, delta, cfg=DEFAULT_CONFIG).is_axial)
        dir_custom = analyze_motion_direction(arm, delta, cfg=cfg)
        self.assertIsNotNone(dir_custom)
        self.assertFalse(dir_custom.is_axial)
        self.assertEqual(dir_custom.wrist_clearance_tilt_axis_world, [1.0, 0.0, 0.0])

        # Stage 3 safely returns None when direction is None
        self.assertIsNone(analyze_housing_clearance(arm, PANDA_HG, None))

        # Direct classify_stall_cause check
        free_j = analyze_joint_limits(_arm({"joint_limit_margin_rad": 0.5}))
        self.assertEqual(
            classify_stall_cause(free_j, None, None, position_reached=False),
            CauseHint.EXTERNAL_COLLISION_JOINTS_FREE,
        )

    def test_proactive_warning_on_motion_executor_move_receipts(self):
        # 1. pose_reached=True with jlm=0.065 (< 0.15) attaches proactive joint_limit_tightest
        tight_meta = {
            "joint_limit_margin_rad": 0.065,
            "joint_limit_tightest": _tightest(0.065, escape_axis=[0.0, 0.0, 2.0]),
            "approach_axis_world": [0.0, 0.0, -1.0],
        }
        env_reach_tight = _ScriptedMoveEnv(
            {"arm": tight_meta},
            {"arm": PANDA_HG},
            lambda _n, v: (0.0, 0.05 if v >= 1 else 0.0, 1.0),
        )
        fb_reach_tight = MotionExecutor(env_reach_tight).move(
            MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.05, 1.0))], profile="standard", max_steps=5)
        )
        self.assertTrue(fb_reach_tight["pose_reached"])
        self.assertEqual(fb_reach_tight["stop_reason"], "pose_reached")
        self.assertIsNone(fb_reach_tight["stop_evidence"])
        self.assertEqual(
            fb_reach_tight["arms"]["arm"]["joint_limit_tightest"],
            {
                "joint": "robot0_joint4",
                "index": 4,
                "total_joints": 7,
                "bound": "upper",
                "margin_rad": 0.065,
                "escape_rotation_axis_world": [0.0, 0.0, 1.0],
            },
        )
        compact_reach = compact_tool_payload("move", {"call_ok": True, "feedback": fb_reach_tight})
        self.assertEqual(
            compact_reach["feedback"]["arms"]["arm"]["joint_limit_tightest"],
            fb_reach_tight["arms"]["arm"]["joint_limit_tightest"],
        )

        # 2. Boundary check on pose_reached=True: 0.14994 attaches, 0.14999 omits, 0.50 omits, None omits
        for jlm_val, expect_present in ((0.14994, True), (0.14999, False), (0.50, False), (None, False)):
            with self.subTest(jlm_val=jlm_val):
                meta = {"joint_limit_tightest": _tightest(0.14 if jlm_val is None else jlm_val)}
                if jlm_val is not None:
                    meta["joint_limit_margin_rad"] = jlm_val
                env = _ScriptedMoveEnv(
                    {"arm": meta},
                    {"arm": PANDA_HG},
                    lambda _n, v: (0.0, 0.05 if v >= 1 else 0.0, 1.0),
                )
                fb = MotionExecutor(env).move(
                    MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.05, 1.0))], profile="standard", max_steps=5)
                )
                self.assertTrue(fb["pose_reached"])
                self.assertEqual("joint_limit_tightest" in fb["arms"]["arm"], expect_present)

        # 3. Dual-arm pose_reached=True: tight left gets proactive warning, free right does not
        env_dual = _ScriptedMoveEnv(
            {
                "left": {"joint_limit_margin_rad": 0.10, "joint_limit_tightest": _tightest(0.10)},
                "right": {"joint_limit_margin_rad": 0.65, "joint_limit_tightest": _tightest(0.65)},
            },
            {"left": PANDA_HG, "right": PANDA_HG},
            lambda _n, v: (0.0, 0.05 if v >= 1 else 0.0, 1.0),
        )
        fb_dual = MotionExecutor(env_dual).move(
            MoveRequest(
                targets=[
                    MoveTarget(arm="left", position=(0.0, 0.05, 1.0)),
                    MoveTarget(arm="right", position=(0.0, 0.05, 1.0)),
                ],
                profile="standard",
                max_steps=5,
            )
        )
        self.assertTrue(fb_dual["pose_reached"])
        self.assertIn("joint_limit_tightest", fb_dual["arms"]["left"])
        self.assertNotIn("joint_limit_tightest", fb_dual["arms"]["right"])

    def test_end_to_end_motion_executor_lateral_wrist_tilt_and_axial_contact(self):
        # 1. Narrow-face lateral push stall (+Y) -> lateral_contact_check_stop_or_wrist_clearance + [1, 0, 0]
        env_lat = _ScriptedMoveEnv(
            {
                "arm": {
                    "joint_limit_margin_rad": 0.85,
                    "closing_axis_world": [1.0, 0.0, 0.0],
                    "approach_axis_world": [0.0, 0.0, -1.0],
                }
            },
            {"arm": PANDA_HG},
            lambda _n, _v: (0.0, 0.0, 1.0),
        )
        fb_lat = MotionExecutor(env_lat).move(
            MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.10, 1.0))], profile="standard", max_steps=10)
        )
        self.assertEqual(fb_lat["stop_reason"], "stalled")
        self.assertEqual(
            fb_lat["stop_evidence"]["cause_hint"],
            CauseHint.LATERAL_STOP_OR_WRIST_CLEARANCE.value,
        )
        self.assertEqual(fb_lat["stop_evidence"]["wrist_clearance_tilt_axis_world"], [1.0, 0.0, 0.0])
        self.assertNotIn("joint_limit_tightest", fb_lat["arms"]["arm"])
        compact_lat = compact_tool_payload("move", {"call_ok": True, "feedback": fb_lat})
        self.assertEqual(
            compact_lat["feedback"]["stop_evidence"]["wrist_clearance_tilt_axis_world"],
            [1.0, 0.0, 0.0],
        )

        # 2. Axial downward stall (-Z) -> axial_contact_tip_or_housing, NO wrist_clearance_tilt_axis_world
        env_ax = _ScriptedMoveEnv(
            {
                "arm": {
                    "joint_limit_margin_rad": 0.85,
                    "closing_axis_world": [0.0, 1.0, 0.0],
                    "approach_axis_world": [0.0, 0.0, -1.0],
                }
            },
            {"arm": PANDA_HG},
            lambda _n, _v: (0.0, 0.0, 1.0),
        )
        fb_ax = MotionExecutor(env_ax).move(
            MoveRequest(targets=[MoveTarget(arm="arm", position=(0.0, 0.0, 0.90))], profile="standard", max_steps=10)
        )
        self.assertEqual(fb_ax["stop_reason"], "stalled")
        self.assertEqual(fb_ax["stop_evidence"]["cause_hint"], CauseHint.AXIAL_CONTACT_TIP_OR_HOUSING.value)
        self.assertEqual(fb_ax["stop_evidence"]["housing_wide_axis_world"], [0.0, 1.0, 0.0])
        self.assertNotIn("wrist_clearance_tilt_axis_world", fb_ax["stop_evidence"])


if __name__ == "__main__":
    unittest.main()
