"""i2rt prepared perception, planning and explicitly selected live execution."""


def get_integration_spec():
    from pi_rua.core.integration_contracts import IntegrationSpec
    from pi_rua.embodied.guidance.skills import SkillTools
    from pi_rua.embodied.perception.provider import SceneTools
    from pi_rua.envs.adapters.gripper import GripperOptions, add_gripper_cli_args, validate_gripper_cli
    from pi_rua.envs.adapters.i2rt.manipulation import I2rtGripperTools as GripperTools
    from pi_rua.envs.adapters.i2rt.planning import PlanningTools

    from . import prompt  # noqa: F401
    from .session import PreviewCompletion, create_session

    providers = (SceneTools, PlanningTools, GripperTools, PreviewCompletion, SkillTools)
    return IntegrationSpec(
        name="i2rt",
        create_session=create_session,
        add_cli_args=add_gripper_cli_args,
        validate_cli=validate_gripper_cli,
        config_model=GripperOptions,
        eval_tool_names=tuple(d.tool_name for cls in providers for d in cls.declared_tool_descriptors()),
        tool_policies={d.tool_name: d.policy for cls in providers for d in cls.declared_tool_descriptors()},
        allow_automatic_retry=False,
    )
