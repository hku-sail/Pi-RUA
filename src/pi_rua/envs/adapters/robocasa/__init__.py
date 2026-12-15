"""Native single-process RoboCasa kitchen manipulation through shared Direct gripper tools."""


def get_integration_spec():
    from pi_rua.core.integration_contracts import SensorCapabilitiesSpec
    from pi_rua.envs.adapters.robocasa.deployment import (
        RoboCasaOptions,
        add_robocasa_cli_args,
        validate_robocasa_cli,
    )
    from pi_rua.envs.adapters.simulation import direct_spec

    spec = direct_spec(
        "robocasa",
        add_cli_args=add_robocasa_cli_args,
        validate_cli=validate_robocasa_cli,
        config_model=RoboCasaOptions,
        deployment_module="pi_rua.envs.adapters.robocasa.deployment",
    )
    spec.sensor_capabilities = SensorCapabilitiesSpec(supports_extrinsics_toggle=True)
    return spec
