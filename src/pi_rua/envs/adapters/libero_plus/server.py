"""Serve one LIBERO-Plus task with its official perturbations and initial state."""

from __future__ import annotations

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters._shared.libero import (
    BUDGETS,
    LIBERO_PLUS_REVISION,
    family_parser,
    prepare_libero_family,
)
from pi_rua.envs.adapters.simulation import serve_episode

REVISION = LIBERO_PLUS_REVISION


def parser(*, suites: tuple[str, ...] = tuple(BUDGETS), description: str | None = __doc__, port: int | None = None):
    return family_parser(
        suites=suites,
        description=description,
        port=default_port_for("libero_plus") if port is None else port,
    )


def prepare(args, *, benchmark_name: str = "libero_plus", revision: str = REVISION):
    return prepare_libero_family(args, benchmark_name=benchmark_name, revision=revision)


def main() -> None:
    args = parser().parse_args()
    serve_episode(lambda: prepare(args), args, "libero_plus")


if __name__ == "__main__":
    main()
