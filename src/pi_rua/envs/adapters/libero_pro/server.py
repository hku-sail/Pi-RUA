"""Serve a pinned LIBERO-PRO task without generating or rewriting its assets."""

from __future__ import annotations

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters._shared.libero import BUDGETS, family_parser, prepare_libero_family
from pi_rua.envs.adapters.simulation import serve_episode

REVISION = "eafdb809426b13153aa1e4c42d6601844217dfec"
SUITES = tuple(base + suffix for base in BUDGETS for suffix in ("", "_env", "_object", "_swap", "_task", "_lan"))


def parser():
    return family_parser(suites=SUITES, description=__doc__, port=default_port_for("libero_pro"))


def main() -> None:
    args = parser().parse_args()
    serve_episode(
        lambda: prepare_libero_family(args, benchmark_name="libero_pro", revision=REVISION),
        args,
        "libero_pro",
    )


if __name__ == "__main__":
    main()
