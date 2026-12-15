"""R2R-CE with a first-person RGB camera and discrete navigation tools."""

from pi_rua.envs.adapters.base import IntegrationSpec


def get_integration_spec():
    from pi_rua.embodied import navigation
    from pi_rua.embodied.guidance import skills as skills_mod
    from pi_rua.embodied.navigation import NAMES as NAV_NAMES
    from pi_rua.envs.adapters.habitat import deployment
    from pi_rua.envs.adapters.habitat.session import create_session
    from pi_rua.runtime.context.prompt import Prompt, register_prompt_builder

    @register_prompt_builder("habitat")
    def prompt(context):
        return Prompt(
            system=(
                "You are a first-person navigation agent using a forward-facing RGB camera "
                "to follow the route instruction with the registered navigation tools. "
                "Call step(actions=[0]) when you have reached the destination to stop permanently."
            ),
            user=context.task or context.episode.instruction,
        )

    return IntegrationSpec(
        name="habitat", create_session=create_session, add_cli_args=deployment.add_cli_args,
        eval_tool_names=NAV_NAMES + ("read_skill",),
        tool_policies={**skills_mod.tool_policies(), **navigation.tool_policies()},
        config_model=deployment.R2ROptions, deployment_module=deployment.__name__,
    )
