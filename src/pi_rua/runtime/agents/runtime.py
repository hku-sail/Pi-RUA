"""Model services supplied by an agent to the shared session owner."""
from collections.abc import Callable
from dataclasses import dataclass

from pi_rua.runtime.provider.contracts import ModelBinding, ModelProtocol, ProviderAdapter


@dataclass(frozen=True)
class ModelContextSpec:
    """Backend-agnostic model context window and auto-compaction budget.

    Each agent backend adapter translates this specification to its own native runtime
    mechanism (e.g. Codex `model_catalog_json`, Claude Code env vars).
    """

    context_window: int | None = None
    auto_compact_token_limit: int | None = None

    def __post_init__(self) -> None:
        if self.context_window is not None and (
            isinstance(self.context_window, bool) or not isinstance(self.context_window, int) or self.context_window <= 0
        ):
            raise ValueError("context_window must be a positive integer")
        if self.auto_compact_token_limit is not None and (
            isinstance(self.auto_compact_token_limit, bool)
            or not isinstance(self.auto_compact_token_limit, int)
            or self.auto_compact_token_limit <= 0
        ):
            raise ValueError("auto_compact_token_limit must be a positive integer")
        if (
            self.context_window is not None
            and self.auto_compact_token_limit is not None
            and self.auto_compact_token_limit > self.context_window
        ):
            raise ValueError(
                f"auto_compact_token_limit ({self.auto_compact_token_limit}) "
                f"cannot exceed context_window ({self.context_window})"
            )

    def resolved_auto_compact_limit(self, *, default_ratio: float = 0.9) -> int | None:
        if self.auto_compact_token_limit is not None:
            return self.auto_compact_token_limit
        if self.context_window is not None:
            return max(1, int(self.context_window * default_ratio))
        return None


def resolve_model_context_spec(args) -> ModelContextSpec:
    """Resolve unified model context settings with backward-compatible Codex flag fallback."""
    backend = getattr(args, "agent_backend", None)
    allow_codex_legacy = backend in (None, "codex")

    unified_cw = getattr(args, "model_context_window", None)
    legacy_cw = getattr(args, "codex_context_window", None)
    if legacy_cw is not None and not allow_codex_legacy:
        raise ValueError("--codex-context-window requires --agent codex; use --model-context-window")
    if unified_cw is not None and legacy_cw is not None and unified_cw != legacy_cw:
        raise ValueError(
            f"Conflicting context window values: --model-context-window={unified_cw} "
            f"vs --codex-context-window={legacy_cw}"
        )
    cw = unified_cw if unified_cw is not None else legacy_cw

    unified_ac = getattr(args, "model_auto_compact_token_limit", None)
    legacy_ac = getattr(args, "codex_auto_compact_token_limit", None)
    if legacy_ac is not None and not allow_codex_legacy:
        raise ValueError("--codex-auto-compact-token-limit requires --agent codex; use --model-auto-compact-token-limit")
    if unified_ac is not None and legacy_ac is not None and unified_ac != legacy_ac:
        raise ValueError(
            f"Conflicting auto-compact limits: --model-auto-compact-token-limit={unified_ac} "
            f"vs --codex-auto-compact-token-limit={legacy_ac}"
        )
    ac = unified_ac if unified_ac is not None else legacy_ac
    return ModelContextSpec(context_window=cw, auto_compact_token_limit=ac)


@dataclass(frozen=True)
class ModelRuntime:
    trace_directory: str
    adapter: ProviderAdapter
    protocol: ModelProtocol
    binding: ModelBinding | None
    finalize_records: Callable


def add_model_arguments(parser):
    """Shared transport options, independent of installed agent SDKs."""
    import argparse

    from pi_rua.core.env import _nonnegative, _positive
    from pi_rua.runtime.context.history import list_context_policies
    from pi_rua.runtime.provider.registry import list_provider_profiles
    options = parser.add_argument_group("Model transport and context")
    options.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Reasoning effort (default: max for Codex, none for Claude)",
    )
    options.add_argument("--provider-url")
    options.add_argument(
        "--provider-profile",
        choices=list_provider_profiles(),
        default=None,
        help="Provider service and protocol (default: passthrough for the selected agent protocol)",
    )
    options.add_argument(
        "--provider-timeout-s",
        type=_positive,
        default=600,
        help="Main agent HTTP request timeout in seconds",
    )
    options.add_argument(
        "--provider-retries",
        type=_nonnegative,
        default=2,
        help="Additional attempts for a main agent HTTP request",
    )
    options.add_argument("--provider-retry-backoff-s", type=_nonnegative, default=5)
    options.add_argument(
        "--model-parallel-tool-calls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow multiple model tool calls per response",
    )
    options.add_argument(
        "--model-context-window",
        type=_positive,
        default=None,
        help="Real model context window in tokens; translated by each agent backend adapter",
    )
    options.add_argument(
        "--model-auto-compact-token-limit",
        type=_positive,
        default=None,
        help="Optional native SDK auto-compaction threshold in tokens (default: backend-specific ~90%% of model context window)",
    )
    context = parser.add_argument_group("Context policy")
    context.add_argument(
        "--context-policy", choices=list_context_policies(), default="identity"
    )
    import json
    context.add_argument("--context-memory", type=json.loads, help="Memory policy options as a JSON object")
    context.add_argument(
        "--context-max-input-tokens",
        type=_positive,
        help="Maximum estimated input tokens",
    )
    context.add_argument(
        "--context-target-input-tokens",
        type=_positive,
        help="Target estimated input tokens after trimming",
    )
    def _optional_nonnegative(value: str) -> int | None:
        if value.strip().lower() in {"none", "off", "null"}:
            return None
        return _nonnegative(value)

    def _tool_name_tuple(value: str) -> tuple[str, ...]:
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"none", "off", "null"}:
            return ()
        return tuple(dict.fromkeys(part.strip() for part in cleaned.split(",") if part.strip()))

    for name, default, value_type in (
        ("keep-recent-blocks", 4, _nonnegative),
        ("keep-observation-blocks", 1, _nonnegative),
        ("min-recent-tool-images", 3, _nonnegative),
        ("image-eviction-batch-size", 20, _positive),
        ("min-recent-reasoning-items", None, _optional_nonnegative),
        ("reasoning-eviction-batch-size", 8, _positive),
        ("ephemeral-image-tools", (), _tool_name_tuple),
    ):
        context.add_argument(
            "--context-" + name,
            type=value_type,
            default=default,
        )
    context.add_argument(
        "--context-ephemeral-image-scope",
        choices=("turn", "state_version"),
        default="turn",
    )
