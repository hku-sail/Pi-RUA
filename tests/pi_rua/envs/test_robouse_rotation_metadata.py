import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pi_rua.core.contracts import ArmControlCapabilities
from pi_rua.envs.adapters.robouse.environment import adapter


class RotationMetadataTests(unittest.TestCase):
    def test_environment_prompt_agrees_with_the_binding(self):
        for rotation, backend_yaw, expected in (("full", False, True), ("fixed", True, False),
                                                (None, True, True), (None, False, False)):
            with self.subTest(rotation=rotation, backend_yaw=backend_yaw):
                episode = SimpleNamespace(spec={"backend": "libero"}, max_steps=280,
                                          backend=SimpleNamespace(yaw_enabled=backend_yaw))
                control = ArmControlCapabilities(commands=["pose"], rotation=rotation) if rotation else None
                state = SimpleNamespace(gripper=1, control_pose=SimpleNamespace(quaternion=(1, 0, 0, 0)))
                binding = SimpleNamespace(names=("arm",), actor_control=control, read=Mock(return_value={"arm": state}),
                                          hz=20, model=None, data=None, constraint="Test fixture")
                with patch.object(adapter, "create", return_value=binding), patch.object(adapter, "resolve_cameras"), \
                     patch.object(adapter, "CameraCapture"):
                    env = adapter.RoboUseAdapter(episode, episode_id="test", cameras=["agentview"], depth_enabled=False)
                self.assertEqual(env.description.metadata["yaw_enabled"], expected)
