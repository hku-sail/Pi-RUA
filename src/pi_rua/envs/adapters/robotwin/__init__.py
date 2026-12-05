"""RoboTwin 2.0 with the shared Direct dual-arm gripper tools."""


def get_integration_spec():
    from pi_rua.envs.adapters.robotwin import deployment
    from pi_rua.envs.adapters.simulation import direct_spec

    return direct_spec("robotwin", add_cli_args=deployment.add_cli_args,
                       config_model=deployment.RoboTwinOptions,
                       deployment_module=deployment.__name__)
