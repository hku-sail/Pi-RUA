"""CLI entry point for `python -m traj_store`."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    try:
        from traj_store.cli import main as cli_main
    except ImportError as exc:
        print(f"traj_store CLI not yet available: {exc}", file=sys.stderr)
        return 2
    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
