"""Tests for translation-only `move` tool schema, descriptions, prompt, and execution."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from pi_rua.core.contracts import (
    ActionReply,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    Pose,
    PoseCommand,
    RequestIdentity,
    RequestRejected,
    StepReceipt,
)
from pi_rua.embodied.manipulation.pose import quaternion_distance, rpy_to_quaternion
from pi_rua.embodied.manipulation.provider import GripperTools, tool_specs
from pi_rua.runtime.tools.toolkit import Toolkit


class _FakeEnvClient:
    """Minimal EnvironmentClient driving GripperTools.move through MotionExecutor."""

    def __init__(self, arms: list[ArmDescription], *, initial_pos=(0.20, 0.10, 0.90)) -> None:
        self.target_q = (0.0, 1.0, 0.0, 0.0)
        self.measured_q = tuple(rpy_to_quaternion([math.pi, 0.06, 0.0]).tolist())
        self.pos_by_arm = {arm.name: np.array(initial_pos, dtype=float) for arm in arms}
        self.gripper_by_arm = {arm.name: 1.0 for arm in arms}
        self.commands: list[PoseCommand] = []
        self._seq = 0
        self.description = EnvironmentDescription(
            arms=arms,
            cameras=[],
            control_frequency_hz=20.0,
            max_episode_steps=200,
        )
        self.info = SimpleNamespace(environment=self.description)

    def read_state(self) -> EnvironmentState:
        arm_states = {}
        for arm in self.description.arms:
            meta = {}
            if arm.control is not None and arm.control.rotation_reference == "target":
                meta["target_quaternion"] = list(self.target_q)
            arm_states[arm.name] = ArmState(
                control_pose=Pose(
                    position=tuple(self.pos_by_arm[arm.name].tolist()),
                    quaternion=self.measured_q,
                ),
                gripper=self.gripper_by_arm[arm.name],
                gripper_command=self.gripper_by_arm[arm.name],
                metadata=meta,
            )
        return EnvironmentState(
            arms=arm_states,
            state_version=self._seq,
            native_steps=self._seq,
            ended=False,
        )

    def step(self, step_req) -> ActionReply:
        before = self.read_state()
        command = step_req.command
        self.commands.append(command)
        for arm in self.description.arms:
            arm_cmd = command.arms[arm.name]
            if arm.control is not None and arm.control.rotation == "fixed":
                ref_q = self.target_q if arm.control.rotation_reference == "target" else self.measured_q
                if quaternion_distance(arm_cmd.pose.quaternion, ref_q) > 0.03:
                    raise RequestRejected("fixed_rotation violation")
            target_p = np.asarray(arm_cmd.pose.position, dtype=float)
            self.pos_by_arm[arm.name] = self.pos_by_arm[arm.name] + np.clip(
                target_p - self.pos_by_arm[arm.name], -0.04, 0.04
            )
            self.gripper_by_arm[arm.name] = float(arm_cmd.gripper)
        self._seq += 1
        after = self.read_state()
        receipt = StepReceipt(accepted=True, state=after, diagnostics={"executed_steps": 1})
        return ActionReply(
            identity=RequestIdentity(episode_id="ep1", request_id=f"r{self._seq}", sequence=self._seq),
            state_before=before,
            state_after=receipt.state,
            feedback={"accepted": receipt.accepted, "diagnostics": receipt.diagnostics},
        )


def _make_episode(env_client: _FakeEnvClient):
    episode = SimpleNamespace(
        env=env_client,
        description=SimpleNamespace(environment=env_client.description),
        state=env_client.read_state(),
        remaining_steps=200,
        artifact_mirror=None,
        require_active=lambda: None,
        accept_primitive=lambda reply: setattr(episode, "state", reply.state_after),
        publish=lambda reply: setattr(episode, "state", reply.state_after),
        invoke=lambda handler, *args, **kwargs: handler(*args, **kwargs),
    )
    return episode


class MoveTranslationOnlySchemaTests(unittest.TestCase):
    def test_fixed_rotation_omits_rotation_fields_and_guidance_and_executes(self) -> None:
        env_client = _FakeEnvClient(
            [
                ArmDescription(
                    name="arm",
                    control_frame="robocasa_tcp",
                    grasp_site_description="tcp",
                    rotation_radius_m=0.15,
                    control=ArmControlCapabilities(
                        commands=["pose"],
                        rotation="fixed",
                        rotation_reference="target",
                        gripper="continuous",
                    ),
                )
            ]
        )
        episode = _make_episode(env_client)
        provider = GripperTools(episode)
        tools = {td.name: td for td in provider.get_tools()}
        move_td = tools["move"]

        # 1. Exported JSON schema omits rotate, pose, and orientation_tolerance_rad
        schema = move_td.spec["input_schema"]
        top_props = schema["properties"]
        self.assertIn("position_tolerance_m", top_props)
        self.assertNotIn("orientation_tolerance_rad", top_props)

        item_schema = top_props["targets"]["items"]
        item_props = item_schema["properties"]
        self.assertIn("arm", item_props)
        self.assertIn("position", item_props)
        self.assertIn("gripper", item_props)
        self.assertNotIn("rotate", item_props)
        self.assertNotIn("pose", item_props)
        self.assertEqual(item_schema["required"], ["arm", "position"])

        # Raw Pydantic schema ($defs) also omits _RotateInput, rotate, pose, orientation_tolerance_rad
        raw_schema = move_td.args_model.model_json_schema()
        self.assertNotIn("orientation_tolerance_rad", raw_schema["properties"])
        self.assertIn("position_tolerance_m", raw_schema["properties"])
        defs = raw_schema.get("$defs", {})
        self.assertNotIn("_RotateInput", defs)
        target_def_props = defs["DynamicMoveTarget"]["properties"]
        self.assertIn("position", target_def_props)
        self.assertNotIn("rotate", target_def_props)
        self.assertNotIn("pose", target_def_props)

        # 2. Move tool description and prompt_contributions do not instruct rotate or 6D pose
        desc = move_td.spec["description"]
        self.assertIn("position=[x,y,z]", desc)
        self.assertIn("Translation-only", desc)
        self.assertNotIn("rotate", desc.lower())
        self.assertNotIn("pose=[", desc)
        self.assertNotIn("orientation_tolerance_rad", desc)
        self.assertNotIn("roll,pitch,yaw", desc)

        prompt_text = "".join(c.system or "" for c in provider.prompt_contributions)
        self.assertIn("translation-only", prompt_text.lower())
        self.assertIn("position=[x,y,z]", prompt_text)
        self.assertNotIn("rotate", prompt_text.lower())
        self.assertNotIn("6-value pose", prompt_text)
        self.assertNotIn("orientation_tolerance_rad", prompt_text)

        # 3. Toolkit execution (validated DynamicMoveTarget path) succeeds without AttributeError
        toolkit = Toolkit()
        toolkit.register_tools(provider.get_tools())
        result = toolkit.execute_tool(
            "move",
            {"targets": [{"arm": "arm", "position": [0.24, 0.12, 0.90]}]},
        )
        self.assertTrue(result.success, msg=result.error)
        self.assertEqual(result.extra["feedback"]["stop_reason"], "pose_reached")
        self.assertTrue(result.extra["feedback"]["pose_reached"])
        self.assertGreater(len(env_client.commands), 0)
        for cmd in env_client.commands:
            self.assertIsInstance(cmd, PoseCommand)
            self.assertAlmostEqual(
                quaternion_distance(cmd.arms["arm"].pose.quaternion, env_client.target_q), 0.0, places=9
            )
        final_pos = env_client.commands[-1].arms["arm"].pose.position
        self.assertTrue(np.allclose(final_pos, [0.24, 0.12, 0.90], atol=1e-6))

        # 4. Schema rejects unsupported rotate / pose / orientation_tolerance_rad before backend execution
        prev_cmds = len(env_client.commands)
        for bad_args in (
            {"targets": [{"arm": "arm", "position": [0.24, 0.12, 0.90], "rotate": {"axis": [0, 0, 1], "angle_rad": 0.5}}]},
            {"targets": [{"arm": "arm", "pose": [0.24, 0.12, 0.90, 3.14, 0.0, 0.0]}]},
            {"targets": [{"arm": "arm", "position": [0.24, 0.12, 0.90]}], "orientation_tolerance_rad": 0.05},
        ):
            bad_out = toolkit.execute_tool("move", bad_args)
            self.assertFalse(bad_out.success, msg=f"should reject: {bad_args}")
            self.assertTrue(bad_out.extra.get("no_execution"))
        self.assertEqual(len(env_client.commands), prev_cmds)

    def test_full_rotation_and_mixed_arms_keep_full_schema_and_guidance(self) -> None:
        # Single-arm full rotation
        full_client = _FakeEnvClient(
            [
                ArmDescription(
                    name="arm",
                    control_frame="world",
                    grasp_site_description="tcp",
                    rotation_radius_m=0.15,
                    control=ArmControlCapabilities(commands=["pose"], rotation="full"),
                )
            ]
        )
        full_provider = GripperTools(_make_episode(full_client))
        full_move = {td.name: td for td in full_provider.get_tools()}["move"]
        full_schema = full_move.spec["input_schema"]
        self.assertIn("position_tolerance_m", full_schema["properties"])
        self.assertIn("orientation_tolerance_rad", full_schema["properties"])
        full_item_props = full_schema["properties"]["targets"]["items"]["properties"]
        for field_name in ("arm", "position", "rotate", "pose", "gripper"):
            self.assertIn(field_name, full_item_props)

        full_raw = full_move.args_model.model_json_schema()
        self.assertIn("_RotateInput", full_raw.get("$defs", {}))
        self.assertIn("rotate", full_move.spec["description"])
        self.assertIn("pose=[", full_move.spec["description"])

        full_prompt = "".join(c.system or "" for c in full_provider.prompt_contributions)
        self.assertIn("position/rotate", full_prompt)

        # Mixed dual-arm (one fixed, one full) must NOT drop rotation fields
        mixed_client = _FakeEnvClient(
            [
                ArmDescription(
                    name="left",
                    control_frame="world",
                    grasp_site_description="tcp",
                    rotation_radius_m=0.15,
                    control=ArmControlCapabilities(
                        commands=["pose"], rotation="fixed", rotation_reference="target"
                    ),
                ),
                ArmDescription(
                    name="right",
                    control_frame="world",
                    grasp_site_description="tcp",
                    rotation_radius_m=0.15,
                    control=ArmControlCapabilities(commands=["pose"], rotation="full"),
                ),
            ]
        )
        mixed_provider = GripperTools(_make_episode(mixed_client))
        mixed_move = {td.name: td for td in mixed_provider.get_tools()}["move"]
        mixed_schema = mixed_move.spec["input_schema"]
        self.assertIn("orientation_tolerance_rad", mixed_schema["properties"])
        mixed_item_props = mixed_schema["properties"]["targets"]["items"]["properties"]
        self.assertTrue({"arm", "position", "rotate", "pose"} <= set(mixed_item_props))
        mixed_prompt = "".join(c.system or "" for c in mixed_provider.prompt_contributions)
        self.assertIn("position/rotate", mixed_prompt)
        self.assertIn("position (without rotate)", mixed_prompt)

    def test_tool_specs_direct_translation_only_flag_and_dual_fixed_arms(self) -> None:
        specs = {s.name: s for s in tool_specs(["left", "right"], translation_only=True)}
        move_spec = specs["move"]
        self.assertNotIn("orientation_tolerance_rad", move_spec.input_schema["properties"])
        item_props = move_spec.input_schema["properties"]["targets"]["items"]["properties"]
        self.assertEqual(item_props["arm"]["enum"], ["left", "right"])
        self.assertIn("position", item_props)
        self.assertNotIn("rotate", item_props)
        self.assertNotIn("pose", item_props)
        self.assertIn("Unlisted arms hold", move_spec.description)
        self.assertNotIn("rotate", move_spec.description.lower())


if __name__ == "__main__":
    unittest.main()
