"""CALVIN LH-MTLC through the shared Direct gripper tools with sequential_chain capability."""


def get_integration_spec():
    from pi_rua.envs.adapters.calvin.deployment import (
        CalvinOptions,
        add_calvin_cli_args,
        validate_calvin_cli,
    )
    from pi_rua.envs.adapters.simulation import direct_spec

    spec = direct_spec(
        "calvin",
        add_cli_args=add_calvin_cli_args,
        validate_cli=validate_calvin_cli,
        config_model=CalvinOptions,
        deployment_module="pi_rua.envs.adapters.calvin.deployment",
    )
    if "submit_subtask" not in spec.eval_tool_names:
        spec.eval_tool_names = (*spec.eval_tool_names, "submit_subtask")
    return spec
