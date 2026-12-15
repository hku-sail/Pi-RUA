"""Standalone executable entry point for Thin Overlay Venv management (stdlib-only)."""

from __future__ import annotations

import sys
from pathlib import Path


def _main() -> int:
    # Support direct execution (`PYTHONPATH="" python .../exp_runner/overlay/__main__.py ...`) on clean base venvs.
    if __package__ in (None, ""):
        pkg_parent = str(Path(__file__).resolve().parents[2])
        if pkg_parent not in sys.path:
            sys.path.insert(0, pkg_parent)
        from exp_runner.overlay.cli import _cli_main
    else:
        from .cli import _cli_main
    return _cli_main()


if __name__ == "__main__":
    raise SystemExit(_main())
