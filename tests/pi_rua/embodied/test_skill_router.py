"""Unit tests for thread-safe one-shot event-driven SkillRouter."""

from __future__ import annotations

import threading
import unittest

from pi_rua.embodied.guidance.skill_router import (
    DEFAULT_SKILL_RULES,
    SkillRouter,
    SkillRule,
    extract_skill_name_from_read_output,
)
from pi_rua.runtime.tools.toolkit import ToolOutput

ALL_SKILLS = (
    "evidence-driven-gripper",
    "rgb-grounding",
    "pose-targeting",
    "grasp-geometry",
    "held-object-geometry",
    "placement-and-engagement",
    "contact-effect",
    "motion-recovery",
)


def _move_stall_feedback(cause_hint: str | None, *, arm: str = "arm") -> dict:
    diag = {"stop_reason": "stalled", "position_reached": False}
    if cause_hint is not None:
        diag["cause_hint"] = cause_hint
    return {
        "pose_reached": False,
        "stop_reason": "stalled",
        "no_execution": False,
        "steps_executed": 5,
        "arms": {arm: {"pose_reached": False}},
        "stop_evidence": {"arm": arm, **diag, "failures": {arm: dict(diag)}},
    }


def _grasp_feedback(
    statuses: dict[str, str],
    *,
    stop_reason: str = "gripper_settled",
    no_execution: bool = False,
    steps_executed: int = 8,
) -> dict:
    return {
        "action": "grasp",
        "stop_reason": stop_reason,
        "no_execution": no_execution,
        "steps_executed": steps_executed,
        "arms": {
            arm: {"opening_status": status, "opening_reached": status == "reached"}
            for arm, status in statuses.items()
        },
    }


class SkillRouterTests(unittest.TestCase):
    def test_rule1_joint_limit_pinned_single_and_multi_arm(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        fb = _move_stall_feedback("joint_limit_pinned")
        self.assertEqual(router.evaluate("move", fb), "motion-recovery")
        self.assertTrue(router.has_suggested("motion-recovery"))

        # Multi-arm max_steps shape where only arm2 has cause_hint under stop_evidence["arms"]
        router_multi = SkillRouter(ALL_SKILLS)
        fb_max_steps = {
            "stop_reason": "max_steps",
            "no_execution": False,
            "steps_executed": 24,
            "arms": {"left": {"pose_reached": False}, "right": {"pose_reached": False}},
            "stop_evidence": {
                "arms": {
                    "left": {"position_reached": False},
                    "right": {"position_reached": False, "cause_hint": "joint_limit_pinned"},
                }
            },
        }
        self.assertEqual(router_multi.evaluate("move", fb_max_steps), "motion-recovery")

        # Direct per-arm cause_hint in feedback["arms"]
        router_arms = SkillRouter(ALL_SKILLS)
        fb_direct = {"arms": {"left": {}, "right": {"cause_hint": "joint_limit_pinned"}}}
        self.assertEqual(router_arms.evaluate("move", fb_direct), "motion-recovery")

    def test_rule2_housing_overhang_single_and_multi_arm(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        fb = _move_stall_feedback("external_collision_check_housing_overhang")
        self.assertEqual(router.evaluate("move", fb), "motion-recovery")

        # Multi-arm failures dict: arm1 neutral, arm2 housing overhang
        router_multi = SkillRouter(ALL_SKILLS)
        fb_multi = {
            "stop_reason": "stalled",
            "no_execution": False,
            "arms": {"left": {}, "right": {}},
            "stop_evidence": {
                "arm": "left",
                "cause_hint": "axial_contact_tip_or_housing",
                "failures": {
                    "left": {"cause_hint": "axial_contact_tip_or_housing"},
                    "right": {"cause_hint": "external_collision_check_housing_overhang"},
                },
            },
        }
        self.assertEqual(router_multi.evaluate("move", fb_multi), "motion-recovery")

    def test_rule3_lateral_contact_single_and_multi_arm(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        fb = _move_stall_feedback("lateral_contact_check_stop_or_wrist_clearance")
        self.assertEqual(router.evaluate("move", fb), "contact-effect")
        self.assertTrue(router.has_suggested("contact-effect"))

        # Multi-arm where arm1 triggers already-suggested motion-recovery and arm2 triggers contact-effect
        router_both = SkillRouter(ALL_SKILLS)
        self.assertEqual(
            router_both.evaluate("move", _move_stall_feedback("joint_limit_pinned")),
            "motion-recovery",
        )
        fb_multi = {
            "stop_reason": "stalled",
            "no_execution": False,
            "arms": {"left": {}, "right": {}},
            "stop_evidence": {
                "arm": "left",
                "cause_hint": "joint_limit_pinned",
                "failures": {
                    "left": {"cause_hint": "joint_limit_pinned"},
                    "right": {"cause_hint": "lateral_contact_check_stop_or_wrist_clearance"},
                },
            },
        }
        self.assertEqual(router_both.evaluate("move", fb_multi), "contact-effect")

    def test_non_triggering_move_hints_return_none(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        for hint in (None, "axial_contact_tip_or_housing", "external_collision_joints_free"):
            self.assertIsNone(router.evaluate("move", _move_stall_feedback(hint)))
        self.assertIsNone(router.evaluate("move", None))
        self.assertIsNone(router.evaluate("release", _grasp_feedback({"arm": "reached"})))

    def test_one_shot_deduplication(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        self.assertEqual(
            router.evaluate("move", _move_stall_feedback("joint_limit_pinned")),
            "motion-recovery",
        )
        # Same rule again -> None
        self.assertIsNone(
            router.evaluate("move", _move_stall_feedback("joint_limit_pinned"))
        )
        # Different rule targeting the same skill ("motion-recovery") -> None
        self.assertIsNone(
            router.evaluate("move", _move_stall_feedback("external_collision_check_housing_overhang"))
        )

    def test_suppression_after_mark_read_variants(self) -> None:
        r1 = SkillRouter(ALL_SKILLS)
        r1.mark_read("motion-recovery")
        self.assertTrue(r1.has_read("motion-recovery"))
        self.assertTrue(r1.has_read("motion-recovery/SKILL.md"))
        self.assertIsNone(r1.evaluate("move", _move_stall_feedback("joint_limit_pinned")))
        self.assertFalse(r1.has_suggested("motion-recovery"))

        r2 = SkillRouter(ALL_SKILLS)
        r2.mark_read("motion-recovery/SKILL.md")
        self.assertTrue(r2.has_read("motion-recovery"))
        self.assertIsNone(
            r2.evaluate("move", _move_stall_feedback("external_collision_check_housing_overhang"))
        )

        r3 = SkillRouter(ALL_SKILLS)
        r3.mark_read("grasp-geometry/references/contact-calculation.md")
        self.assertTrue(r3.has_read("grasp-geometry"))
        empty = _grasp_feedback({"arm": "reached"})
        self.assertIsNone(r3.evaluate("grasp", empty))
        self.assertIsNone(r3.evaluate("grasp", empty))
        self.assertFalse(r3.has_suggested("grasp-geometry"))

        # Whitespace/empty mark_read is a safe no-op
        r3.mark_read("   ")
        self.assertFalse(r3.has_read(""))

    def test_extract_skill_name_from_read_output(self) -> None:
        ok_main = ToolOutput(success=True, extra={"path": "motion-recovery/SKILL.md"})
        self.assertEqual(extract_skill_name_from_read_output(ok_main), "motion-recovery")

        ok_ref = ToolOutput(
            success=True,
            extra={"path": "grasp-geometry/references/contact-calculation.md"},
        )
        self.assertEqual(extract_skill_name_from_read_output(ok_ref), "grasp-geometry")

        ok_bare = ToolOutput(success=True, extra={"path": " contact-effect "})
        self.assertEqual(extract_skill_name_from_read_output(ok_bare), "contact-effect")

        # Failed outputs must NOT suppress skill suggestions
        failed_flag = ToolOutput(success=False, extra={"path": "motion-recovery/SKILL.md"})
        failed_err = ToolOutput(
            success=True, error="read failed", extra={"path": "motion-recovery/SKILL.md"}
        )
        missing_path = ToolOutput(success=True, extra={})
        none_path = ToolOutput(success=True, extra={"path": None})
        empty_path = ToolOutput(success=True, extra={"path": "  "})

        for bad in (None, failed_flag, failed_err, missing_path, none_path, empty_path):
            self.assertIsNone(extract_skill_name_from_read_output(bad))

        router = SkillRouter(ALL_SKILLS)
        extracted = extract_skill_name_from_read_output(failed_flag)
        if extracted is not None:
            router.mark_read(extracted)
        self.assertEqual(
            router.evaluate("move", _move_stall_feedback("joint_limit_pinned")),
            "motion-recovery",
        )

    def test_rule4_streak_semantics_and_multi_arm(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        empty = _grasp_feedback({"arm": "reached"})
        # 1st empty grasp -> None; interleaved clean move does not break streak
        self.assertIsNone(router.evaluate("grasp", empty))
        self.assertIsNone(router.evaluate("move", {"pose_reached": True, "stop_reason": "pose_reached"}))
        # 2nd consecutive empty grasp -> "grasp-geometry"
        self.assertEqual(router.evaluate("grasp", empty), "grasp-geometry")
        # 3rd empty grasp -> None (one-shot)
        self.assertIsNone(router.evaluate("grasp", empty))

        # Dual-arm: both arms reached triggers after 2 consecutive calls
        router_dual = SkillRouter(ALL_SKILLS)
        both_empty = _grasp_feedback({"left": "reached", "right": "reached"})
        self.assertIsNone(router_dual.evaluate("grasp", both_empty))
        self.assertEqual(router_dual.evaluate("grasp", both_empty), "grasp-geometry")

    def test_rule4_guard_no_execution_ignored(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        empty = _grasp_feedback({"arm": "reached"})
        self.assertIsNone(router.evaluate("grasp", empty))
        # no_execution=True neither increments nor resets streak
        self.assertIsNone(
            router.evaluate(
                "grasp",
                _grasp_feedback({"arm": "reached"}, no_execution=True, steps_executed=0),
            )
        )
        self.assertIsNone(
            router.evaluate(
                "grasp",
                _grasp_feedback({"arm": "stalled"}, no_execution=True, steps_executed=0),
            )
        )
        # 2nd real empty grasp STILL triggers
        self.assertEqual(router.evaluate("grasp", empty), "grasp-geometry")

    def test_rule4_guard_planning_rejected_ignored(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        empty = _grasp_feedback({"arm": "reached"})
        self.assertIsNone(router.evaluate("grasp", empty))
        self.assertIsNone(
            router.evaluate(
                "grasp",
                _grasp_feedback({"arm": "reached"}, stop_reason="planning_rejected"),
            )
        )
        self.assertIsNone(
            router.evaluate(
                "grasp",
                _grasp_feedback({"arm": "stalled"}, stop_reason="planning_rejected"),
            )
        )
        self.assertEqual(router.evaluate("grasp", empty), "grasp-geometry")

    def test_rule4_guard_unavailable_and_empty_arms_ignored(self) -> None:
        router = SkillRouter(ALL_SKILLS)
        empty = _grasp_feedback({"arm": "reached"})
        self.assertIsNone(router.evaluate("grasp", empty))

        # Single-arm opening_status="unavailable" -> ignored
        self.assertIsNone(router.evaluate("grasp", _grasp_feedback({"arm": "unavailable"})))
        # Multi-arm where one arm is "unavailable" -> ignored
        self.assertIsNone(
            router.evaluate("grasp", _grasp_feedback({"left": "reached", "right": "unavailable"}))
        )
        # Calibrated missing telemetry (opening_unavailable / unknown) -> ignored
        self.assertIsNone(
            router.evaluate(
                "grasp",
                _grasp_feedback({"arm": "unknown"}, stop_reason="opening_unavailable"),
            )
        )
        # No targeted arms -> ignored
        self.assertIsNone(router.evaluate("grasp", {"arms": {}, "stop_reason": "gripper_settled"}))
        self.assertIsNone(router.evaluate("grasp", {"stop_reason": "gripper_settled"}))

        # 2nd valid empty grasp STILL triggers because none of the ignored calls reset the streak
        self.assertEqual(router.evaluate("grasp", empty), "grasp-geometry")

    def test_rule4_valid_non_empty_grasp_resets_streak(self) -> None:
        for non_empty_status in ("stalled", "held", "object_held", "pending"):
            with self.subTest(non_empty_status=non_empty_status):
                router = SkillRouter(ALL_SKILLS)
                empty = _grasp_feedback({"arm": "reached"})
                self.assertIsNone(router.evaluate("grasp", empty))
                # Valid non-empty grasp resets streak to 0
                self.assertIsNone(
                    router.evaluate("grasp", _grasp_feedback({"arm": non_empty_status}))
                )
                # Next empty grasp is only streak=1 -> None
                self.assertIsNone(router.evaluate("grasp", empty))
                # Following empty grasp reaches streak=2 -> triggers
                self.assertEqual(router.evaluate("grasp", empty), "grasp-geometry")

        # Multi-arm where one arm reached and the other stalled -> valid non-empty grasp resets streak
        router_dual = SkillRouter(ALL_SKILLS)
        both_empty = _grasp_feedback({"left": "reached", "right": "reached"})
        self.assertIsNone(router_dual.evaluate("grasp", both_empty))
        self.assertIsNone(
            router_dual.evaluate("grasp", _grasp_feedback({"left": "reached", "right": "stalled"}))
        )
        self.assertIsNone(router_dual.evaluate("grasp", both_empty))
        self.assertEqual(router_dual.evaluate("grasp", both_empty), "grasp-geometry")

    def test_capability_gating_zero_leak(self) -> None:
        # motion-recovery filtered out by capabilities -> never suggested
        limited = [s for s in ALL_SKILLS if s != "motion-recovery"]
        router = SkillRouter(limited)
        self.assertIsNone(router.evaluate("move", _move_stall_feedback("joint_limit_pinned")))
        self.assertIsNone(
            router.evaluate("move", _move_stall_feedback("external_collision_check_housing_overhang"))
        )
        self.assertFalse(router.has_suggested("motion-recovery"))
        # Other available skill still works
        self.assertEqual(
            router.evaluate("move", _move_stall_feedback("lateral_contact_check_stop_or_wrist_clearance")),
            "contact-effect",
        )

        # Skills disabled (empty available_skills) -> zero leak across all rules
        disabled_router = SkillRouter(())
        self.assertIsNone(disabled_router.evaluate("move", _move_stall_feedback("joint_limit_pinned")))
        self.assertIsNone(
            disabled_router.evaluate("move", _move_stall_feedback("lateral_contact_check_stop_or_wrist_clearance"))
        )
        empty = _grasp_feedback({"arm": "reached"})
        self.assertIsNone(disabled_router.evaluate("grasp", empty))
        self.assertIsNone(disabled_router.evaluate("grasp", empty))

    def test_custom_rules_and_validation(self) -> None:
        self.assertEqual(len(DEFAULT_SKILL_RULES), 4)
        custom = [
            SkillRule(
                tool_name="locate",
                skill="rgb-grounding",
                min_streak=2,
                predicate_name="custom_inconsistent",
                predicate=lambda fb: bool(fb.get("inconsistent")),
            )
        ]
        router = SkillRouter(ALL_SKILLS, rules=custom)
        self.assertIsNone(router.evaluate("locate", {"inconsistent": True}))
        self.assertEqual(router.evaluate("locate", {"inconsistent": True}), "rgb-grounding")
        self.assertIsNone(router.evaluate("locate", {"inconsistent": True}))

        with self.assertRaises(ValueError):
            SkillRule(tool_name="move", skill="motion-recovery", min_streak=0)
        with self.assertRaises(ValueError):
            SkillRouter(ALL_SKILLS, rules=[SkillRule(tool_name="move", skill="motion-recovery", predicate_name="bad")])

    def test_thread_safety_one_shot_and_read_suppression(self) -> None:
        # 1. Concurrent evaluations across many threads: each skill suggested at most once
        router = SkillRouter(ALL_SKILLS)
        num_threads = 16
        iterations = 200
        barrier = threading.Barrier(num_threads)
        results_lock = threading.Lock()
        suggestions: list[str] = []
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for i in range(iterations):
                    if tid % 4 == 0:
                        s = router.evaluate("move", _move_stall_feedback("joint_limit_pinned"))
                    elif tid % 4 == 1:
                        s = router.evaluate(
                            "move",
                            _move_stall_feedback("lateral_contact_check_stop_or_wrist_clearance"),
                        )
                    elif tid % 4 == 2:
                        s = router.evaluate("grasp", _grasp_feedback({"arm": "reached"}))
                    else:
                        if i == 10:
                            router.mark_read("motion-recovery/SKILL.md")
                        elif i == 20:
                            router.mark_read("contact-effect")
                        elif i == 30:
                            router.mark_read("grasp-geometry/references/contact-calculation.md")
                        s = None
                    if s is not None:
                        with results_lock:
                            suggestions.append(s)
            except BaseException as exc:  # noqa: BLE001
                with results_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        # Strict one-shot invariant: no skill can ever be suggested more than once
        self.assertEqual(len(suggestions), len(set(suggestions)))
        for s in suggestions:
            self.assertIn(s, {"motion-recovery", "contact-effect", "grasp-geometry"})
            self.assertTrue(router.has_suggested(s))

        # 2. Pre-read skill is strictly suppressed under concurrent evaluation
        router_read = SkillRouter(ALL_SKILLS)
        router_read.mark_read("motion-recovery/SKILL.md")
        barrier2 = threading.Barrier(8)
        leaked: list[str] = []

        def eval_worker() -> None:
            barrier2.wait()
            for _ in range(100):
                s = router_read.evaluate("move", _move_stall_feedback("joint_limit_pinned"))
                if s is not None:
                    with results_lock:
                        leaked.append(s)

        threads2 = [threading.Thread(target=eval_worker) for _ in range(8)]
        for t in threads2:
            t.start()
        for t in threads2:
            t.join()

        self.assertEqual(leaked, [])
        self.assertFalse(router_read.has_suggested("motion-recovery"))

    def test_skill_read_listener_compact_dedup_and_v4_protocol_freeze(self) -> None:
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        import yaml

        from pi_rua.core.resolver import resolve_harness
        from pi_rua.embodied.guidance.skills import SkillTools
        from pi_rua.embodied.presentation import compact_embodied_tool_payload as compact_tool_payload
        from pi_rua.runtime.artifacts.assets import freeze_assets, load_and_verify_bundle
        from pi_rua.runtime.tools.toolkit import ToolOutput

        # 1. SkillTools lifecycle listener marks read only on successful skill_read event
        router = SkillRouter(ALL_SKILLS)
        dummy_ep = SimpleNamespace(description=SimpleNamespace(integration="libero", metadata={}))
        listener = SkillTools(dummy_ep, skill_router=router).lifecycle_listeners(dummy_ep)[0]
        listener.on_tool_event(
            SimpleNamespace(
                phase="finished",
                tool_name="read_skill",
                tags=frozenset({"skill_read"}),
                error=None,
                output=ToolOutput(success=False, error="not found", extra={"path": "motion-recovery/SKILL.md"}),
            )
        )
        self.assertFalse(router.has_read("motion-recovery"))
        listener.on_tool_event(
            SimpleNamespace(
                phase="finished",
                tool_name="read_skill",
                tags=frozenset({"skill_read"}),
                error=None,
                output=ToolOutput(success=True, extra={"path": "motion-recovery/SKILL.md"}),
            )
        )
        self.assertTrue(router.has_read("motion-recovery"))
        self.assertIsNone(router.evaluate("move", _move_stall_feedback("joint_limit_pinned")))

        # 2. compact_tool_payload preserves suggested_skill & deduplicates joint_limit_tightest on move
        jlt = {
            "joint": "joint_7",
            "index": 7,
            "total_joints": 7,
            "bound": "upper",
            "margin_rad": 0.11,
            "escape_rotation_axis_world": [0.0, 0.0, -1.0],
        }
        raw_move_payload = {
            "state": {
                "state_version": 5,
                "arms": {
                    "arm": {
                        "control_pose": {"position": [0.1, 0.2, 0.3], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "metadata": {"joint_limit_margin_rad": 0.11, "joint_limit_tightest": dict(jlt)},
                    }
                },
            },
            "feedback": {
                "pose_reached": True,
                "suggested_skill": "motion-recovery",
                "arms": {
                    "arm": {
                        "pose_reached": True,
                        "joint_limit_tightest": dict(jlt),
                    }
                },
            },
        }
        compact_move = compact_tool_payload("move", raw_move_payload)
        self.assertEqual(compact_move["feedback"]["suggested_skill"], "motion-recovery")
        self.assertIn("joint_limit_tightest", compact_move["feedback"]["arms"]["arm"])
        self.assertNotIn("joint_limit_tightest", compact_move["state"]["arms"]["arm"].get("metadata", {}))
        # Raw payload untouched
        self.assertIn("joint_limit_tightest", raw_move_payload["state"]["arms"]["arm"]["metadata"])

        # capture_scene preserves joint_limit_tightest in state.arms[arm].metadata and sanitizes invalid entries
        compact_cap = compact_tool_payload("capture_scene", {"state": raw_move_payload["state"]})
        self.assertIn("joint_limit_tightest", compact_cap["state"]["arms"]["arm"]["metadata"])
        bad_cap = compact_tool_payload(
            "capture_scene",
            {
                "state": {
                    "arms": {
                        "arm": {
                            "metadata": {"joint_limit_tightest": {"joint": "j1", "side": "bad", "margin_rad": -1.0}}
                        }
                    }
                }
            },
        )
        self.assertNotIn("joint_limit_tightest", bad_cap["state"]["arms"]["arm"].get("metadata", {}))

        # 3. direct_rgb_compact_v4.yaml resolves & freezes cleanly end-to-end
        repo_root = Path(__file__).resolve().parents[3]
        proto_v4 = yaml.safe_load((repo_root / "configs/protocols/direct_rgb_compact_v4.yaml").read_text(encoding="utf-8"))
        bench = yaml.safe_load((repo_root / "configs/benchmarks/libero.yaml").read_text(encoding="utf-8"))
        model = yaml.safe_load((repo_root / "configs/models/deepseek_official.yaml").read_text(encoding="utf-8"))
        resolved = resolve_harness(proto_v4, benchmark=bench, model=model)
        self.assertTrue(resolved.skills.event_routing)
        self.assertEqual(resolved.mcp_tools.locate.methods, ("triangulate", "epipolar", "project"))
        self.assertEqual(resolved.prompts.system_files, ("context/prompts/general/manipulation_v2.md",))
        with tempfile.TemporaryDirectory() as tmp:
            bundle = freeze_assets(resolved, workspace_root=repo_root, run_dir=Path(tmp))
            verified = load_and_verify_bundle(Path(tmp) / "resolved_harness.json")
            self.assertEqual(verified.harness_sha256, bundle.harness_sha256)


if __name__ == "__main__":
    unittest.main()
