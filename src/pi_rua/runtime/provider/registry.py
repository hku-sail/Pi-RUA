"""Provider profiles and supported client/upstream protocol pairs."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pi_rua.runtime.provider.contracts import ProviderAdapter


@dataclass(frozen=True)
class ProviderProfile:
    name: str
    client_protocol: str
    upstream_protocol: str
    target: str | Callable[..., ProviderAdapter]
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Provider profile name must be a non-empty string")
        if not isinstance(self.client_protocol, str) or not self.client_protocol.strip():
            raise ValueError("Provider profile client_protocol must be a non-empty string")
        if not isinstance(self.upstream_protocol, str) or not self.upstream_protocol.strip():
            raise ValueError("Provider profile upstream_protocol must be a non-empty string")
        if isinstance(self.target, str):
            module_path, sep, cls_name = self.target.rpartition(":")
            if sep != ":" or not module_path.strip() or not cls_name.strip():
                raise ValueError(
                    f"Provider profile target {self.target!r} must use 'module.path:ClassName' format"
                )
        elif not callable(self.target):
            raise TypeError(
                f"Provider profile target must be a 'module.path:ClassName' string or callable, got {type(self.target).__name__}"
            )
        object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))

    def build(self) -> ProviderAdapter:
        if callable(self.target):
            return self.target(**self.kwargs) if self.kwargs else self.target()
        module_path, cls_name = self.target.rsplit(":", 1)
        cls = getattr(importlib.import_module(module_path), cls_name)
        return cls(**self.kwargs) if self.kwargs else cls()


_BUILTIN_PROFILES: tuple[ProviderProfile, ...] = (
    ProviderProfile(
        "qwen.responses",
        "responses",
        "responses",
        "pi_rua.runtime.provider.backends.qwen.responses:QwenResponsesAdapter",
    ),
    ProviderProfile(
        "sglang.chat_completions",
        "responses",
        "chat_completions",
        "pi_rua.runtime.provider.backends.sglang.chat_completions:SGLangChatCompletionsAdapter",
    ),
    ProviderProfile(
        "sglang.responses",
        "responses",
        "responses",
        "pi_rua.runtime.provider.backends.sglang.responses:SGLangResponsesAdapter",
    ),
    ProviderProfile(
        "sglang.qwen_responses",
        "responses",
        "responses",
        "pi_rua.runtime.provider.backends.sglang.responses:SGLangQwenResponsesAdapter",
    ),
    ProviderProfile(
        "seed.messages",
        "messages",
        "chat_completions",
        "pi_rua.runtime.provider.backends.seed.messages:SeedMessagesAdapter",
    ),
    ProviderProfile(
        "seed.chat_completions",
        "responses",
        "chat_completions",
        "pi_rua.runtime.provider.backends.seed.chat_completions:SeedChatCompletionsAdapter",
    ),
    ProviderProfile(
        "aliyun.gemini_chat_completions",
        "gemini",
        "chat_completions",
        "pi_rua.runtime.provider.backends.aliyun.gemini_chat_completions:AliyunGeminiChatAdapter",
    ),
    ProviderProfile(
        "passthrough.responses",
        "responses",
        "responses",
        "pi_rua.runtime.provider.backends.passthrough:PassthroughAdapter",
        {"protocol": "responses"},
    ),
    ProviderProfile(
        "passthrough.messages",
        "messages",
        "messages",
        "pi_rua.runtime.provider.backends.passthrough:PassthroughAdapter",
        {"protocol": "messages"},
    ),
    ProviderProfile(
        "aliyun.chat_completions",
        "responses",
        "chat_completions",
        "pi_rua.runtime.provider.backends.aliyun.chat_completions:AliyunChatCompletionsAdapter",
    ),
    ProviderProfile(
        "aliyun.messages",
        "messages",
        "messages",
        "pi_rua.runtime.provider.backends.aliyun.messages:AliyunMessagesAdapter",
    ),
    ProviderProfile(
        "tencent.responses",
        "responses",
        "responses",
        "pi_rua.runtime.provider.backends.tencent.responses:TencentResponsesAdapter",
    ),
    ProviderProfile(
        "moonshot.chat_completions",
        "responses",
        "chat_completions",
        "pi_rua.runtime.provider.backends.moonshot.chat_completions:MoonshotChatCompletionsAdapter",
    ),
    ProviderProfile(
        "deepseek.chat_completions",
        "responses",
        "chat_completions",
        "pi_rua.runtime.provider.backends.deepseek.chat_completions:DeepSeekChatCompletionsAdapter",
    ),
    ProviderProfile(
        "minimax.chat_completions",
        "responses",
        "chat_completions",
        "pi_rua.runtime.provider.backends.minimax.chat_completions:MiniMaxChatCompletionsAdapter",
    ),
)

_PROFILES: dict[str, ProviderProfile] = {
    profile.name: profile for profile in _BUILTIN_PROFILES
}


def register_provider_profile(
    profile: ProviderProfile,
    *,
    replace: bool = False,
) -> ProviderProfile:
    """Register a provider profile for lazy or programmatic adapter lookup."""
    if profile.name in _PROFILES and not replace:
        raise ValueError(f"Provider profile already registered: {profile.name!r}")
    _PROFILES[profile.name] = profile
    return profile


def list_provider_profiles(*, client_protocol: str | None = None) -> tuple[str, ...]:
    return tuple(
        name
        for name, profile in _PROFILES.items()
        if client_protocol is None or profile.client_protocol == client_protocol
    )


def validate_provider_profile(name: str, *, client_protocol: str) -> ProviderProfile:
    try:
        profile = _PROFILES[name]
    except KeyError:
        raise ValueError(
            f"Unknown provider profile {name!r}; choose from {', '.join(list_provider_profiles())}"
        ) from None
    if profile.client_protocol != client_protocol:
        raise ValueError(
            f"Provider profile {name!r} requires {profile.client_protocol} input, "
            f"not {client_protocol}; choose from {', '.join(list_provider_profiles(client_protocol=client_protocol))}"
        )
    return profile


def build_provider_adapter(name: str, *, client_protocol: str) -> ProviderAdapter:
    return validate_provider_profile(name, client_protocol=client_protocol).build()


def _load_local_provider_overlays() -> None:
    """Auto-discover and register optional local/inhouse provider backend overlays."""
    override_root = os.environ.get("PI_RUA_PROVIDER_OVERLAY", "").strip()
    if override_root:
        overlay_root = Path(override_root).expanduser().resolve()
        register_file = overlay_root / "provider_backends" / "register.py"
        search_root = overlay_root.parent
        module_name = f"{overlay_root.name}.provider_backends.register"
    else:
        search_root = Path(__file__).resolve().parents[4]
        register_file = search_root / "inhouse" / "provider_backends" / "register.py"
        module_name = "inhouse.provider_backends.register"
    if not register_file.is_file():
        return
    search_root_str = str(search_root)
    if search_root_str not in sys.path:
        sys.path.insert(0, search_root_str)
    mod = importlib.import_module(module_name)
    register_fn = getattr(mod, "register_profiles", None)
    if callable(register_fn):
        register_fn(register_provider_profile)


_load_local_provider_overlays()
