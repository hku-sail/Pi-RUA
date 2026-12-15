"""Expose an EmbodiedScore R2R-CE episode on the shared environment service."""

from __future__ import annotations

from pathlib import Path

from pi_rua.envs.adapters._shared.deployment_helpers import default_port_for
from pi_rua.envs.adapters.habitat.deployment import add_cli_args
from pi_rua.envs.adapters.simulation import serve_episode


def main() -> None:
    import argparse

    from pi_rua.envs.adapters.habitat.adapter import HabitatAdapter

    parser = argparse.ArgumentParser(description=__doc__)
    add_cli_args(parser)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=default_port_for("habitat"))
    args = parser.parse_args()
    if args.task is None:
        parser.error("--task is required")
    serve_episode(
        lambda: HabitatAdapter(args),
        args,
        "habitat",
        expected_camera_sizes={"ego": (512, 512)},
        capabilities=["discrete_navigation", "published_observations"],
    )


if __name__ == "__main__":
    main()
