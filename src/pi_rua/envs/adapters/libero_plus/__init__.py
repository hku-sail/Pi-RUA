"""LIBERO-Plus through the shared Direct gripper tools."""


def get_integration_spec():
    from pi_rua.envs.adapters._shared.libero import (
        BUDGETS,
        LiberoFamilyOptions,
        add_libero_family_cli_args,
        validate_libero_family_cli,
    )
    from pi_rua.envs.adapters.simulation import direct_spec

    return direct_spec(
        "libero_plus",
        add_cli_args=add_libero_family_cli_args,
        validate_cli=lambda args: validate_libero_family_cli(args, integration="libero_plus", suites=tuple(BUDGETS)),
        config_model=LiberoFamilyOptions,
        deployment_module="pi_rua.envs.adapters.libero_plus.deployment",
    )
