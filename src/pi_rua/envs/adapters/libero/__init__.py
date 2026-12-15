"""Native LIBERO through the shared Direct gripper tools (zero robouse dependency)."""


def get_integration_spec():
    from pi_rua.core.integration_contracts import SensorCapabilitiesSpec
    from pi_rua.envs.adapters.libero.deployment import (
        LiberoOptions,
        add_libero_cli_args,
        validate_libero_cli,
    )
    from pi_rua.envs.adapters.simulation import direct_spec

    spec = direct_spec(
        "libero",
        add_cli_args=add_libero_cli_args,
        validate_cli=validate_libero_cli,
        config_model=LiberoOptions,
        deployment_module="pi_rua.envs.adapters.libero.deployment",
    )
    spec.sensor_capabilities = SensorCapabilitiesSpec(supports_extrinsics_toggle=True)
    return spec
