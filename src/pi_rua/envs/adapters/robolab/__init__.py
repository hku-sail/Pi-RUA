"""RoboLab episodes composed from the shared gripper tools."""

from dataclasses import replace

from pi_rua.envs.adapters.gripper import GripperOptions


class RobolabOptions(GripperOptions):
    seed: int = 0
    instruction_type: str = "default"



def add_cli_args(parser):
    from pi_rua.envs.adapters.gripper import add_gripper_cli_args
    add_gripper_cli_args(parser)
    group = parser.add_argument_group("RoboLab episode identity")
    group.add_argument("--seed", type=int, default=0)
    group.add_argument("--instruction-type", default="default")


def validate_cli(args):
    from pi_rua.envs.adapters.gripper import validate_gripper_cli
    validate_gripper_cli(args)
    if not args.task:
        raise ValueError("RoboLab requires --task with the expected native task class")
    if args.sam3_url:
        raise ValueError("This RoboLab profile requires --no-sam3")


def get_integration_spec():
    from importlib import import_module

    from pi_rua.envs.adapters.gripper import build_gripper_spec

    from .session import create_session

    import_module(".prompt", __name__)  # Register environment context without loading Isaac.
    spec = replace(
        build_gripper_spec(
            name="robolab",
            create_session=create_session,
            add_cli_args=add_cli_args,
            validate_cli=validate_cli,
            config_model=RobolabOptions,
        ),
        allow_automatic_retry=False,
    )
    spec.deployment_module = "pi_rua.envs.adapters.robolab.deployment"
    return spec
