"""Installed package version lookup without importing runtime dependencies."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version


def _installed_version() -> str:
    installed: dict[str, str] = {}
    for name in ("pi-rua", "pi-rua-runtime"):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            pass
    if len(installed) > 1:
        raise RuntimeError(
            "pi-rua and pi-rua-runtime share module files and must be "
            "installed in separate environments. Recreate this environment with only one package."
        )
    return next(iter(installed.values()), "unknown (not installed)")


__version__ = _installed_version()

__all__ = ["__version__", "_installed_version"]
