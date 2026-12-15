"""Compose RoboUse episodes with the shared gripper tool family."""

def get_integration_spec():
    from importlib import import_module

    from pi_rua.core.integration_contracts import SensorCapabilitiesSpec
    from pi_rua.envs.adapters.gripper import build_gripper_spec, validate_gripper_cli

    import_module(".prompt", __name__)

    spec = build_gripper_spec(name="robouse", create_session=create_session, validate_cli=validate_gripper_cli)
    spec.deployment_module = "pi_rua.envs.adapters.robouse.deployment"
    spec.sensor_capabilities = SensorCapabilitiesSpec(supports_extrinsics_toggle=True)
    return spec


def create_session(context):
    from pi_rua.envs.adapters.gripper import create_session as build

    return build(context)


def create_observation_profile(episode, session_dir):
    from pi_rua.envs.observation.episode import create_observation_profile
    return create_observation_profile(episode, session_dir)
