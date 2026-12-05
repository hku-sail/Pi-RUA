"""RoboDojo entrypoints and environment-specific task requirements."""

from argparse import BooleanOptionalAction

from pi_rua.envs.adapters.gripper import GripperOptions


class RobodojoOptions(GripperOptions):
    include_extra_task_requirements: bool = True



def add_cli_args(parser):
    from pi_rua.envs.adapters.gripper import add_gripper_cli_args

    add_gripper_cli_args(parser)
    group = parser.add_argument_group("RoboDojo task instructions")
    group.add_argument(
        "--include-extra-task-requirements",
        action=BooleanOptionalAction,
        default=True,
        help="Append RoboDojo instruction_supplements.json guidance for the prepared task (default: enabled)",
    )


def validate_cli(args):
    from pi_rua.envs.adapters.gripper import validate_gripper_cli

    validate_gripper_cli(args)


def create_session(context):
    from pi_rua.envs.adapters.gripper import create_session as build
    from pi_rua.envs.adapters.robodojo.prompt import load_task_requirements

    loader = load_task_requirements if context.args.include_extra_task_requirements else None
    return build(context, requirements_loader=loader)


def get_integration_spec():
    from pi_rua.envs.adapters.gripper import build_gripper_spec

    from . import prompt  # noqa: F401 - register RoboDojo prompt builder on load.

    spec = build_gripper_spec(name="robodojo", create_session=create_session,
                              add_cli_args=add_cli_args, validate_cli=validate_cli, config_model=RobodojoOptions)
    spec.deployment_module = "pi_rua.envs.adapters.robodojo.deployment"
    return spec


def create_observation_profile(episode, session_dir):
    from pi_rua.envs.observation.episode import create_observation_profile as build
    from pi_rua.runtime.context.prompt import get_prompts_dir

    return build(episode, session_dir,
                 extra_guides=(get_prompts_dir() / "observer/robodojo_main.md",))
