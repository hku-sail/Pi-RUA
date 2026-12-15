"""Deployment-only model allowlist. Credentials never enter the sandbox or metadata."""

import json
import os
from pathlib import Path

PROFILES = {
    "deepseek": dict(
        label="DeepSeek",
        model="deepseek-flash",
        provider="deepseek",
        base_url="https://api.deepseek.com",
        key_env="DEEPSEEK_API_KEY",
        context_window=1048576,
    ),
    **{
        name: dict(
            label=label,
            model=name,
            provider="m3_lab",
            base_url="https://api.m3-lab.site/v1",
            key_env="M3_LAB_API_KEY",
            context_window=None,
        )
        for name, label in [
            ("gpt-6-astra", "GPT-6-Astra"),
            ("gpt-6.2-astra", "GPT-6.2-Astra"),
            ("gpt-6.1-sol", "GPT-6.1-sol"),
        ]
    },
}


def profile(name="deepseek", *, require_key=False):
    if name not in PROFILES:
        raise ValueError("Unknown station model profile")
    result = dict(PROFILES[name], id=name)
    if require_key and not os.environ.get(result["key_env"]):
        raise ValueError(result["provider"] + " credentials are not configured on the station")
    return result


def public_profiles(verification_path=None):
    checks = {}
    if verification_path and Path(verification_path).exists():
        checks = {row["model"]: row for row in json.loads(Path(verification_path).read_text())}
    return [
        dict(
            id=n,
            label=p["label"],
            model=p["model"],
            provider=p["provider"],
            configured=bool(os.environ.get(p["key_env"])),
            last_check=checks.get(p["model"]),
        )
        for n, p in PROFILES.items()
    ]
