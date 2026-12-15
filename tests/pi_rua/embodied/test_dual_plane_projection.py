"""Contract tests for dual-plane ModelPayloadProjector, pure presentation, jobs, and finish guardrails."""

from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.spec import GuardrailsPolicy, PresentationPolicy
from pi_rua.embodied.episode import EpisodeTools
from pi_rua.embodied.perception.perception import snapshot_metadata
from pi_rua.embodied.registry import default_embodied_tool_metadata
from pi_rua.runtime.context.projection import SNAPSHOT_ALIASES_FILENAME, ModelPayloadProjector
from pi_rua.runtime.execution.scheduler import JobRegistry, ResourceScheduler
from pi_rua.runtime.mcp.results import encode_call_result
from pi_rua.runtime.tools.jobs import JobTools
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput


class _DummyMirror:
    def local_path(self, ref):
        return Path("/tmp/session/images") / f"{ref['artifact_id']}.png"


class DualPlaneProjectionTests(unittest.TestCase):
    def _sample_move_output(self, sha: str) -> ToolOutput:
        return ToolOutput(
            extra={
                "snapshot_id": sha,
                "state_version": 12,
                "image_state_version": 12,
                "captured_at": 1700000123.456789,
                "cameras": ["agentview"],
                "image_cameras": ["agentview"],
                "camera_calibration": {
                    "agentview": {
                        "image_size": [320, 320],
                        "intrinsic_K": [[386.1234567, 0.0, 160.0], [0.0, 386.1234567, 160.0], [0.0, 0.0, 1.0]],
                        "T_world_from_optical": [
                            [0.12345678, -0.0, 0.9923456, 0.5],
                            [0.0, 1.0, 0.0, -0.123456],
                            [-0.9923456, 0.0, 0.12345678, 1.2],
                            [0.0, 0.0, 0.0, 1.0],
                        ],
                        "image_path": "/tmp/session/images/frame.png",
                    }
                },
                "state": {
                    "state_version": 12,
                    "native_steps": 12,
                    "ended": False,
                    "arms": {
                        "arm": {
                            "control_pose": {"position": [0.12345678, 0.0, 0.5], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                            "joints": [],
                            "gripper": 0.9999999,
                            "gripper_command": 1.0,
                            "metadata": {},
                        }
                    },
                    "metadata": {},
                },
                "feedback": {
                    "targets_reached": True,
                    "pose_reached": True,
                    "stop_reason": "pose_reached",
                    "steps_executed": 5,
                    "executed_native_steps": 5,
                    "no_execution": False,
                    "control_frames": {"arm": "world"},
                    "stop_evidence": {},
                    "arms": {
                        "arm": {
                            "actual_pose": [0.12345678, 0.0, 0.5, 3.1415926, 0.0, 0.0],
                            "target_pose": [0.12, 0.0, 0.5, 3.14159, 0.0, 0.0],
                            "actual_position": [0.12345678, 0.0, 0.5],
                            "actual_quaternion": [1.0, 0.0, 0.0, 0.0],
                            "target_position": [0.12, 0.0, 0.5],
                            "target_quaternion": [1.0, 0.0, 0.0, 0.0],
                            "actual_gripper": 1.0,
                            "target_gripper": 1.0,
                            "position_error_m": 0.0034567,
                            "orientation_error_rad": 0.0001234,
                            "pose_reached": True,
                            "opening_status": "not_requested",
                            "opening_reached": None,
                            "execution_target_position": [0.12, 0.0, 0.5],
                            "execution_target_quaternion": [1.0, 0.0, 0.0, 0.0],
                            "goal_recovery": {"used": False},
                        }
                    },
                },
            },
            images=[ImageAttachment(b"png", name="agentview")],
        )

    def test_snapshot_metadata_raw_retains_full_float64(self) -> None:
        manifest = {
            "snapshot_id": "a" * 64,
            "state_version": 1,
            "captured_at": 1700000000.9876543,
            "state": {},
            "cameras": {
                "agentview": {
                    "image_size": [320, 320],
                    "intrinsic_K": [[386.123456789, 0.0, 160.0], [0.0, 386.123456789, 160.0], [0.0, 0.0, 1.0]],
                    "T_world_from_optical": [[1.0, 0.0, 0.0, 0.123456789]] * 4,
                    "rgb": {"artifact_id": "img1"},
                }
            },
        }
        raw_meta = snapshot_metadata(manifest, ["agentview"], mirror=_DummyMirror(), raw=True)
        self.assertEqual(raw_meta["captured_at"], 1700000000.9876543)
        self.assertEqual(raw_meta["camera_calibration"]["agentview"]["intrinsic_K"][0][0], 386.123456789)
        self.assertEqual(raw_meta["camera_calibration"]["agentview"]["T_world_from_optical"][0][3], 0.123456789)

    def test_compact_projection_preserves_raw_output_and_persists_aliases(self) -> None:
        sha = "b" * 64
        raw_out = self._sample_move_output(sha)
        raw_snapshot_before = deepcopy(raw_out.to_dict(for_model=False))

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp)
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                omit_image_path=True,
                session_dir=session_dir,
                tool_metadata=default_embodied_tool_metadata(),
            )
            m1 = projector.project("call_1", "move", raw_out)
            m2 = projector.project("call_1", "move", raw_out)

            # Idempotent for identical (result_id, delivery_context)
            self.assertEqual(m1.payload, m2.payload)
            # Raw ToolOutput & internal for_model=False event are 100% untouched (full SHA256 + float64)
            self.assertEqual(raw_out.to_dict(for_model=False), raw_snapshot_before)
            self.assertEqual(raw_out.extra["snapshot_id"], sha)
            self.assertEqual(
                raw_out.extra["camera_calibration"]["agentview"]["intrinsic_K"][0][0],
                386.1234567,
            )

            # Projected model payload checks
            p = m1.payload
            self.assertEqual(p["snapshot_id"], "s1")
            self.assertEqual(projector.resolve_snapshot_id("s1"), sha)
            self.assertEqual(projector.resolve_snapshot_id(sha), sha)
            self.assertNotIn("image_path", p["camera_calibration"]["agentview"])
            self.assertEqual(p["camera_calibration"]["agentview"]["intrinsic_K"][0][0], 386.1)
            self.assertNotIn("image_state_version", p)
            self.assertNotIn("cameras", p)
            self.assertNotIn("state_version", p["state"])
            self.assertNotIn("joints", p["state"]["arms"]["arm"])
            self.assertNotIn("metadata", p["state"]["arms"]["arm"])
            self.assertNotIn("control_frames", p["feedback"])
            self.assertNotIn("executed_native_steps", p["feedback"])
            arm_fb = p["feedback"]["arms"]["arm"]
            self.assertIn("actual_pose", arm_fb)
            self.assertIn("position_error_m", arm_fb)
            for dropped in ("actual_position", "actual_quaternion", "target_position", "opening_status", "goal_recovery"):
                self.assertNotIn(dropped, arm_fb)

            # Aliases file persisted on disk
            aliases = json.loads((session_dir / SNAPSHOT_ALIASES_FILENAME).read_text())
            self.assertEqual(aliases["alias_to_snapshot"]["s1"], sha)

    def test_raw_mode_disables_compaction_and_short_ids(self) -> None:
        sha = "c" * 64
        raw_out = self._sample_move_output(sha)
        projector = ModelPayloadProjector(
            PresentationPolicy(mode="raw", calibration_delta="off", short_snapshot_ids=False),
            omit_image_path=True,
        )
        projected = projector.project("call_raw", "move", raw_out).payload
        self.assertEqual(projected["snapshot_id"], sha)
        self.assertIn("image_path", projected["camera_calibration"]["agentview"])
        self.assertIn("actual_position", projected["feedback"]["arms"]["arm"])

    def test_jobs_wait_and_get_share_identity_without_double_projection(self) -> None:
        sha = "d" * 64
        raw_out = self._sample_move_output(sha)
        projector = ModelPayloadProjector(
            PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
            omit_image_path=True,
            tool_metadata=default_embodied_tool_metadata(),
        )
        registry = JobRegistry()
        scheduler = ResourceScheduler(registry)
        record = registry.create("move", {}, "episode")
        registry.complete(record.job_id, raw_out)
        job_tools = JobTools(registry, scheduler, projector=projector)

        # wait_for_tools projects sub-job once and returns container marked source_tool_name='wait_for_tools'
        w_res = job_tools.wait_for_tools([record.job_id], timeout=1.0)
        encoded_batch = encode_call_result(w_res, tool_name="wait_for_tools", result_id="c_batch", projector=projector)
        batch_payload = json.loads(encoded_batch["content"][-1]["text"])
        self.assertEqual(batch_payload["results"][0]["output"]["snapshot_id"], "s1")

        # get_tool_result reuses the same (job_id, 'move') identity -> same s1 alias
        g_res = job_tools.get_tool_result(record.job_id)
        encoded_single = encode_call_result(g_res, tool_name="get_tool_result", result_id="c_get", projector=projector)
        single_text = encoded_single["content"][-1]["text"]
        self.assertNotIn(": ", single_text)
        self.assertNotIn(", ", single_text)
        single_payload = json.loads(single_text)
        self.assertEqual(single_payload["snapshot_id"], "s1")

    def test_finish_guardrails_zero_oracle_and_oracle_mode(self) -> None:
        finalized = []
        ep = SimpleNamespace(
            state=SimpleNamespace(ended=False, state_version=3),
            invoke=lambda fn, **kw: fn(**kw),
            finalize=lambda **kw: finalized.append(kw),
        )
        # 1. Zero-oracle require_observation_after_motion
        et = EpisodeTools(ep, guardrails=GuardrailsPolicy(require_observation_after_motion=True))
        et.record_tool_completed("move", 3, tags=frozenset({"motion"}))
        with self.assertRaises(RequestRejected):
            et.finish("success", "looks done")
        et.record_tool_completed("capture_scene", 3, tags=frozenset({"observation", "state_observation"}))
        out = et.finish("success", "verified in latest image")
        self.assertTrue(out.extra["submitted"])
        self.assertEqual(len(finalized), 1)

        # 2. Non-oracle mode rejects finish on budget exhaustion (ended=True, remaining_steps=0)
        #    and on duplicate calls (finished=True), while STILL allowing first-success finish (ended=True, remaining_steps>0)
        ep_exhausted = SimpleNamespace(
            state=SimpleNamespace(ended=True, state_version=5),
            remaining_steps=0,
            finished=False,
            invoke=lambda fn, **kw: fn(**kw),
            finalize=lambda **kw: finalized.append(kw),
        )
        et_exhausted = EpisodeTools(ep_exhausted, guardrails=GuardrailsPolicy())
        with self.assertRaisesRegex(RequestRejected, "budget is already exhausted"):
            et_exhausted.finish("success", "too late")
        self.assertEqual(len(finalized), 1)

        ep_first_success = SimpleNamespace(
            state=SimpleNamespace(ended=True, state_version=5),
            remaining_steps=42,
            finished=False,
            invoke=lambda fn, **kw: fn(**kw),
            finalize=lambda **kw: finalized.append(kw),
        )
        et_first_success = EpisodeTools(ep_first_success, guardrails=GuardrailsPolicy())
        self.assertTrue(et_first_success.finish("success", "verified first-success completion").extra["submitted"])
        self.assertEqual(len(finalized), 2)

        ep_already = SimpleNamespace(
            state=SimpleNamespace(ended=False, state_version=5),
            remaining_steps=10,
            finished=True,
            invoke=lambda fn, **kw: fn(**kw),
            finalize=lambda **kw: finalized.append(kw),
        )
        et_already = EpisodeTools(ep_already, guardrails=GuardrailsPolicy())
        with self.assertRaisesRegex(RequestRejected, "already finalized"):
            et_already.finish("success", "duplicate")
        self.assertEqual(len(finalized), 2)

        # 2b. submit_subtask checks ended/finished BEFORE observation guardrail
        ep_sub_ended = SimpleNamespace(
            state=SimpleNamespace(ended=True, state_version=5),
            finished=False,
            invoke=lambda fn, **kw: fn(**kw),
        )
        et_sub_ended = EpisodeTools(ep_sub_ended, guardrails=GuardrailsPolicy(require_observation_after_motion=True))
        et_sub_ended.record_tool_completed("move", 5, tags=frozenset({"motion"}))
        with self.assertRaisesRegex(RequestRejected, "ended natively"):
            et_sub_ended.submit_subtask("subtask done")

        # 3. Oracle mode blocks until state.ended=True, then accepts finish (even at remaining_steps=0)
        et_oracle = EpisodeTools(ep, guardrails=GuardrailsPolicy(oracle_require_native_ended=True))
        with self.assertRaises(RequestRejected):
            et_oracle.finish("success", "claiming early")
        ep.state.ended = True
        ep.remaining_steps = 0
        self.assertTrue(et_oracle.finish("success", "ended").extra["submitted"])

    def test_dedup_static_fields_slims_wire_json_and_preserves_diagnostics(self) -> None:
        # 1. Default False omits key from model_dump so baseline fingerprints stay byte-identical
        default_pol = PresentationPolicy()
        self.assertNotIn("dedup_static_fields", default_pol.model_dump())
        enabled_pol = PresentationPolicy(dedup_static_fields=True)
        self.assertIs(enabled_pol.model_dump()["dedup_static_fields"], True)

        # 2. Raw mode & non-identity context policies reject dedup_static_fields=True
        with self.assertRaises(ValueError):
            ModelPayloadProjector(
                PresentationPolicy(mode="raw", short_snapshot_ids=False, dedup_static_fields=True)
            )
        from pi_rua.core.resolver import resolve_harness
        from pi_rua.core.spec import HarnessSpec

        base_spec = HarnessSpec(
            name="test_dedup_sw",
            sensors={"cameras": ["agentview", "wrist"], "image_size": 320},
            presentation={"mode": "compact", "dedup_static_fields": True},
            execution={
                "context_policy": "sliding_window",
                "context_options": {"max_input_tokens": 120000, "target_input_tokens": 80000},
            },
        )
        with self.assertRaisesRegex(ValueError, "dedup_static_fields"):
            resolve_harness(base_spec)
        id_spec = HarnessSpec(
            name="test_dedup_id",
            sensors={"cameras": ["agentview", "wrist"], "image_size": 320},
            presentation={"mode": "compact", "dedup_static_fields": True},
            execution={"context_policy": "identity"},
        )
        self.assertTrue(resolve_harness(id_spec).presentation.dedup_static_fields)

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp)
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="compact", short_snapshot_ids=True, dedup_static_fields=True),
                omit_image_path=True,
                session_dir=session_dir,
                write_scratch_snapshot=True,
                tool_metadata=default_embodied_tool_metadata(),
            )

            # Call 1: capture_scene with fixed agentview + moving wrist + target_quaternion + hand_geometry
            cap1 = self._sample_move_output("1" * 64)
            cap1.extra.pop("feedback")
            cap1.extra["state_version"] = 0
            cap1.extra["image_state_version"] = 0
            cap1.extra["state"]["state_version"] = 0
            cap1.extra["state"]["native_steps"] = 0
            cap1.extra["state"]["arms"]["arm"]["metadata"] = {
                "target_quaternion": [-0.02700344338478356, 0.989406430425676, 0.02337760425584069, 0.14070969084232976],
                "hand_geometry": {"width_m": 0.08},
            }
            cap1.extra["camera_calibration"]["wrist"] = {
                "image_size": [320, 320],
                "intrinsic_K": [[208.5, 0.0, 160.0], [0.0, 208.5, 160.0], [0.0, 0.0, 1.0]],
                "T_world_from_optical": [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]],
                "image_path": "/tmp/session/images/wrist1.png",
            }
            p1 = projector.project("c1", "capture_scene", cap1).payload
            self.assertNotIn("captured_at", p1)
            self.assertNotIn("ended", p1["state"])
            self.assertNotIn("native_steps", p1["state"])
            # pose derived from control_pose -> control_pose dropped
            self.assertIn("pose", p1["state"]["arms"]["arm"])
            self.assertNotIn("control_pose", p1["state"]["arms"]["arm"])
            # First emission includes full calibration, rounded target_quaternion, hand_geometry
            self.assertIn("agentview", p1["camera_calibration"])
            self.assertIn("wrist", p1["camera_calibration"])
            self.assertEqual(p1["state"]["arms"]["arm"]["metadata"]["target_quaternion"], [-0.027, 0.98941, 0.02338, 0.14071])
            self.assertEqual(p1["state"]["arms"]["arm"]["metadata"]["hand_geometry"], {"width_m": 0.08})

            # Idempotency check across delivery_context: re-projecting c1 returns identical first-emission payload
            p1_again = projector.project("c1", "capture_scene", cap1, delivery_context="job_result").payload
            self.assertEqual(p1, p1_again)

            # Call 2: clean pose_reached move; agentview static, wrist T_world_from_optical moved
            move_ok = self._sample_move_output("2" * 64)
            move_ok.extra["state"]["arms"]["arm"]["metadata"] = deepcopy(cap1.extra["state"]["arms"]["arm"]["metadata"])
            move_ok.extra["camera_calibration"]["wrist"] = deepcopy(cap1.extra["camera_calibration"]["wrist"])
            move_ok.extra["camera_calibration"]["wrist"]["T_world_from_optical"][0][3] = 0.25
            move_ok.extra["feedback"]["profile"] = "standard"
            move_ok.extra["feedback"]["requested_max_steps"] = 32
            move_ok.extra["feedback"]["arms"]["arm"]["position_tolerance_m"] = 0.03
            move_ok.extra["feedback"]["arms"]["arm"]["orientation_tolerance_rad"] = 0.1
            move_ok.extra["feedback"]["arms"]["arm"]["gripper_command_submitted"] = True
            move_ok.extra["feedback"]["arms"]["arm"]["opening_status"] = "unavailable"
            p2 = projector.project("c2", "move", move_ok).payload
            # Static agentview omitted; wrist keeps only changed T_world_from_optical
            self.assertNotIn("agentview", p2["camera_calibration"])
            self.assertEqual(list(p2["camera_calibration"]["wrist"].keys()), ["T_world_from_optical"])
            self.assertEqual(p2["camera_calibration"]["wrist"]["T_world_from_optical"][0][3], 0.25)
            # Scratch snapshot STILL received full camera_calibration before dedup!
            scratch = json.loads((session_dir / "scratch" / "latest_snapshot.json").read_text())
            self.assertIn("agentview", scratch["camera_calibration"])
            self.assertIn("intrinsic_K", scratch["camera_calibration"]["wrist"])
            # Static arm metadata omitted on repeat
            self.assertNotIn("metadata", p2["state"]["arms"]["arm"])
            # Clean pose_reached feedback slims echo fields while keeping error metrics
            self.assertNotIn("profile", p2["feedback"])
            self.assertNotIn("requested_max_steps", p2["feedback"])
            self.assertNotIn("targets_reached", p2["feedback"])
            fb_arm = p2["feedback"]["arms"]["arm"]
            self.assertNotIn("actual_pose", fb_arm)
            self.assertNotIn("target_pose", fb_arm)
            self.assertNotIn("position_tolerance_m", fb_arm)
            self.assertNotIn("opening_status", fb_arm)
            self.assertIn("position_error_m", fb_arm)

            # Call 3: stalled move must preserve ALL failure diagnostics (actual_pose, target_pose, stop_evidence)
            move_stall = self._sample_move_output("3" * 64)
            move_stall.extra["state_version"] = 20
            move_stall.extra["image_state_version"] = 20
            move_stall.extra["state"]["state_version"] = 20
            move_stall.extra["feedback"]["pose_reached"] = False
            move_stall.extra["feedback"]["targets_reached"] = False
            move_stall.extra["feedback"]["stop_reason"] = "stalled"
            move_stall.extra["feedback"]["profile"] = "approach"
            move_stall.extra["feedback"]["stop_evidence"] = {"cause_hint": "external_collision"}
            move_stall.extra["feedback"]["arms"]["arm"]["pose_reached"] = False
            p3 = projector.project("c3", "move", move_stall).payload
            self.assertEqual(p3["feedback"]["stop_reason"], "stalled")
            self.assertEqual(p3["feedback"]["profile"], "approach")
            self.assertEqual(p3["feedback"]["stop_evidence"]["cause_hint"], "external_collision")
            self.assertIn("actual_pose", p3["feedback"]["arms"]["arm"])
            self.assertIn("target_pose", p3["feedback"]["arms"]["arm"])

            # Call 4: batch crop_zoom strips verbose keys & nested artifact_id
            crop_batch = ToolOutput(
                extra={
                    "snapshot_id": "1" * 64,
                    "state_version": 0,
                    "coordinate_order": "xyxy",
                    "crops": [
                        {
                            "index": 1,
                            "camera": "agentview",
                            "source_image_size_wh": [320, 320],
                            "crop_box_xyxy": [10, 10, 90, 90],
                            "zoomed_image_size_wh": [320, 320],
                            "scale_xy": [4.0, 4.0],
                            "draw_grid": True,
                            "artifact": {"artifact_id": "deadbeef"},
                            "image_camera": "crop_zoom_1_agentview",
                        }
                    ],
                    "image_cameras": ["crop_zoom_1_agentview"],
                    "message": "Zoomed ROIs",
                },
                images=[ImageAttachment(b"png", name="crop_zoom_1_agentview", width=320, height=320)],
            )
            p4 = projector.project("c4", "crop_zoom", crop_batch).payload
            self.assertEqual(p4["snapshot_id"], "s1")
            self.assertNotIn("coordinate_order", p4)
            self.assertNotIn("message", p4)
            self.assertEqual(p4["image_sizes_wh"], {"crop_zoom_1_agentview": [320, 320]})
            c0 = p4["crops"][0]
            self.assertNotIn("artifact", c0)
            # source_image_size_wh is preserved as the coordinate domain of crop_box_xyxy;
            # zoomed_image_size_wh is stripped because image_sizes_wh carries it uniformly.
            self.assertEqual(c0["source_image_size_wh"], [320, 320])
            self.assertNotIn("zoomed_image_size_wh", c0)
            self.assertNotIn("scale_xy", c0)
            self.assertEqual(c0["crop_box_xyxy"], [10, 10, 90, 90])

            projector.close()


if __name__ == "__main__":
    unittest.main()
