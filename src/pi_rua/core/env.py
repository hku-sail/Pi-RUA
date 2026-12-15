"""Pure environment-variable and configuration sanitization helpers."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

SECRET_ENV_KEY_TOKENS: tuple[str, ...] = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "API_KEY",
    "CREDENTIAL",
    "PRIVATE_KEY",
)


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def _positive(value: str) -> int:
    number = _nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def runtime_env(name: str, default: str | None = None) -> str | None:
    """Read a setting from the product's environment-variable namespace."""
    return os.environ.get(f"PI_RUA_{name}", os.environ.get(f"UNI_ROBOT_AGENT_{name}", default))


def validate_non_secret_env_keys(
    env: Mapping[str, str],
    *,
    context: str = "deploy.runtime_env",
) -> Mapping[str, str]:
    """Validate that an env mapping uses valid identifiers and contains no secret key names."""
    for key in env:
        if not isinstance(key, str) or not key.isidentifier():
            raise ValueError(f"Invalid {context} key: {key!r}")
        upper = key.upper()
        if any(word in upper for word in SECRET_ENV_KEY_TOKENS):
            raise ValueError(
                f"Do not persist credentials in {context} ({key!r}); use the process environment"
            )
    return env


def sanitize_public_url(value: str) -> str:
    """Strip credentials and query/fragment tokens from a URL before logging or printing."""
    parsed = urlsplit(value)
    return urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))


def public_config(args: Any) -> dict[str, Any]:
    """Produce a secret-free, JSON-friendly configuration dictionary for logging or CLI output."""
    to_public = getattr(args, "to_public_dict", None)
    if callable(to_public):
        raw_result = to_public()
        result: dict[str, Any] = dict(raw_result) if isinstance(raw_result, Mapping) else {}
    else:
        result = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in {"print_config", "validate_config", "api_key"}
            and not k.startswith("_")
            and not callable(v)
        }
        harness_sha = getattr(args, "_harness_sha256", None)
        if harness_sha:
            result["harness_sha256"] = harness_sha
    # URLs may contain credentials or query tokens; strip them from all configuration output.
    for name, value in list(result.items()):
        if (name.endswith("_url") or name.endswith("_endpoint")) and isinstance(value, str) and value:
            result[name] = sanitize_public_url(value)
    return result


__all__ = [
    "SECRET_ENV_KEY_TOKENS",
    "_nonnegative",
    "_positive",
    "public_config",
    "runtime_env",
    "sanitize_public_url",
    "validate_non_secret_env_keys",
]
