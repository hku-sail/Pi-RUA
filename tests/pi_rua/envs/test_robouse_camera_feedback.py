import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pi_rua.embodied.manipulation.provider import GripperTools
from pi_rua.envs.adapters.robouse.environment import adapter


class RoboUseCameraFeedbackTests(unittest.TestCase):
    def environment(self, cameras, backend, kind):
        episode = SimpleNamespace(spec={"backend": kind}, max_steps=280, backend=backend)
        state = SimpleNamespace(gripper=1, control_pose=SimpleNamespace(quaternion=(1, 0, 0, 0)))
        binding = SimpleNamespace(names=("arm",), read=Mock(return_value={"arm": state}), hz=20,
                                  model=None, data=None, constraint="Test fixture")
        with patch.object(adapter, "create", return_value=binding), patch.object(adapter, "resolve_cameras"), \
             patch.object(adapter, "CameraCapture") as capture:
            env = adapter.RoboUseAdapter(episode, episode_id="test", cameras=cameras, depth_enabled=False)
        return env.description, capture.call_args.kwargs["scene_option"]

    def test_libero_uses_native_visibility_and_returns_wrist_after_motion(self):
        option = object()
        backend = SimpleNamespace(record_scene_option=lambda: option)
        names = ["agentview", "robot0_eye_in_hand"]
        description, used_option = self.environment(names, backend, "libero")
        self.assertIs(used_option, option)
        self.assertEqual([c.role for c in description.cameras], ["scene", "wrist"])
        tools = GripperTools(SimpleNamespace(description=SimpleNamespace(environment=description)))
        with patch.object(tools, "_run_motion_program") as dispatch:
            tools.grasp([{"arm": "arm"}])
            self.assertEqual(dispatch.call_args.kwargs["cameras"], names)
            tools.hold()
            self.assertEqual(dispatch.call_args.kwargs["cameras"], ["agentview"])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires the native OSC runtime")
    def test_libero_plus_native_observations_expose_the_same_wrist_role(self):
        from pi_rua.envs.adapters.libero_plus.adapter import LiberoAdapter

        env = SimpleNamespace(sim=None)
        with patch("pi_rua.envs.adapters.libero_plus.adapter.OSC") as osc:
            osc.return_value.constraint = "test"
            adapter = LiberoAdapter(env, {}, episode_id="test", instruction="test",
                                    metadata={}, max_steps=280, depth_enabled=False, convention="opengl")
        self.assertEqual([(c.name, c.role) for c in adapter.description.cameras],
                         [("agentview", "scene"), ("robot0_eye_in_hand", "wrist")])

    def test_direct_backend_without_recording_options_keeps_scene_view(self):
        for backend in (SimpleNamespace(), SimpleNamespace(record_scene_option=None),
                        SimpleNamespace(record_scene_option=lambda: None)):
            with self.subTest(backend=backend):
                description, option = self.environment(["front"], backend, "kitchen")
                self.assertIsNone(option)
                self.assertEqual(description.cameras[0].role, "scene")
