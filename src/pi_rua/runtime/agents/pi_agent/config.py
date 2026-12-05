"""Pi Coding Agent (`@earendil-works/pi-coding-agent`) configuration, defaults, and validation."""

from __future__ import annotations

import argparse
import math
import os
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pi_rua.core.env import _positive, runtime_env
from pi_rua.core.resolver import PI_THINKING_FROM_REASONING

PI_THINKING_LEVELS: tuple[str, ...] = (
    "off",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
PI_DEFAULT_BINARY = "pi"
PI_DEFAULT_STARTUP_TIMEOUT_S = 60.0
PI_DEFAULT_MCP_TIMEOUT_S = 10800
PI_DEFAULT_CONTEXT_WINDOW = 128000
PI_DEFAULT_MAX_OUTPUT_TOKENS = 16384

# Strip host API keys and provider routing overrides so the isolated `pi --offline`
# subprocess can only talk to Pi-RUA's local ProviderGateway and HttpMcpServer.
PI_AGENT_ENV_STRIP_EXACT: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_ORGANIZATION",
        "OPENAI_PROJECT",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_CLOUD_PROJECT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "MISTRAL_API_KEY",
        "GROQ_API_KEY",
        "XAI_API_KEY",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "CEREBRAS_API_KEY",
        "TOGETHER_API_KEY",
        "FIREWORKS_API_KEY",
        "COHERE_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "COPILOT_GITHUB_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_BEARER_TOKEN_BEDROCK",
        "PI_CODING_AGENT_DIR",
        "PI_OFFLINE",
        "PI_SKIP_VERSION_CHECK",
    }
)

_CODEX_ONLY_FLAGS: frozenset[str] = frozenset(
    {
        "--codex-base-prompt",
        "--codex-isolated",
        "--codex-web-search",
        "--codex-shell-tools",
        "--no-codex-shell-tools",
        "--mcp-parallel-dispatch",
        "--no-mcp-parallel-dispatch",
        "--agent-python",
    }
)

_CLAUDE_ONLY_FLAGS: frozenset[str] = frozenset(
    {
        "--claude-effort",
        "--claude-max-budget-usd",
    }
)


def validate_pi_binary(value: str | None) -> str | None:
    """Validate an explicit Pi CLI binary path or command name."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        raise ValueError("--pi-binary must be a non-empty executable path or command name")
    if os.sep in text or (os.altsep and os.altsep in text) or text.startswith("~"):
        path = Path(os.path.abspath(Path(text).expanduser()))
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"--pi-binary is not an executable file: {path}")
        return str(path)
    resolved = shutil.which(text)
    if resolved is None:
        raise ValueError(f"--pi-binary command not found on PATH: {text!r}")
    return resolved


def resolve_pi_binary(binary: str | None = None) -> str:
    """Resolve the Pi Coding Agent CLI executable path at launch time."""
    if binary is not None:
        validated = validate_pi_binary(binary)
        assert validated is not None
        return validated

    env_bin = os.environ.get("PI_AGENT_BIN")
    if env_bin and env_bin.strip():
        validated = validate_pi_binary(env_bin)
        assert validated is not None
        return validated

    found = shutil.which(PI_DEFAULT_BINARY)
    if found is not None:
        return found

    npm_global_candidate = Path.home() / ".npm-global" / "bin" / PI_DEFAULT_BINARY
    if npm_global_candidate.is_file() and os.access(npm_global_candidate, os.X_OK):
        return str(npm_global_candidate)

    raise FileNotFoundError(
        "Pi Coding Agent CLI ('pi') was not found on PATH or at ~/.npm-global/bin/pi. "
        "Install @earendil-works/pi-coding-agent or set pi_agent.binary / PI_AGENT_BIN."
    )


def build_isolated_env(
    *,
    agent_dir: Path,
    mcp_url: str,
    mcp_token: str,
    mcp_timeout_s: int,
    allowed_native_tools: tuple[str, ...],
    tool_prefix: str,
    model_endpoint: str,
    stop_on_episode_ended: bool = False,
    max_turns: int | None = None,
    completion_tools: tuple[str, ...] = (),
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct a host-credential-free environment for the isolated `pi --offline` subprocess."""
    source = os.environ if base_env is None else base_env
    env = {k: v for k, v in source.items() if k not in PI_AGENT_ENV_STRIP_EXACT}

    existing_no_proxy = env.get("NO_PROXY") or env.get("no_proxy") or ""
    bypass_hosts = [h.strip() for h in existing_no_proxy.split(",") if h.strip()]
    for host in ("127.0.0.1", "localhost", urlsplit(model_endpoint).hostname):
        if host and host not in bypass_hosts:
            bypass_hosts.append(host)
    bypass_str = ",".join(bypass_hosts)

    import json

    env.update(
        {
            "PI_CODING_AGENT_DIR": str(agent_dir.resolve()),
            "PI_OFFLINE": "1",
            "PI_SKIP_VERSION_CHECK": "1",
            "PI_RUA_MCP_URL": mcp_url,
            "PI_RUA_MCP_TOKEN": mcp_token,
            "PI_RUA_MCP_TIMEOUT_S": str(int(mcp_timeout_s)),
            "PI_RUA_ALLOWED_NATIVE_TOOLS": json.dumps(list(allowed_native_tools)),
            "PI_RUA_TOOL_PREFIX": tool_prefix,
            "PI_RUA_STOP_ON_EPISODE_ENDED": "1" if stop_on_episode_ended else "0",
            "PI_RUA_MAX_TURNS": str(int(max_turns)) if max_turns and max_turns > 0 else "0",
            "PI_RUA_COMPLETION_TOOLS": json.dumps([t.lower() for t in completion_tools]),
            "NO_PROXY": bypass_str,
            "no_proxy": bypass_str,
        }
    )
    return env


class PiAgentConfig:
    """Pi Coding Agent backend settings, CLI options, and configuration validation."""

    model_protocol = "responses"

    @classmethod
    def add_cli_arguments(cls, parser: argparse.ArgumentParser) -> None:
        options = parser.add_argument_group("Pi Coding Agent CLI")
        options.add_argument(
            "--pi-thinking-level",
            choices=PI_THINKING_LEVELS,
            default=argparse.SUPPRESS,
            help="Pi Coding Agent thinking level (default: mapped from --reasoning-effort or off)",
        )
        options.add_argument(
            "--pi-binary",
            default=argparse.SUPPRESS,
            help="Explicit path or command name for the @earendil-works/pi-coding-agent CLI binary",
        )
        options.add_argument(
            "--pi-startup-timeout-s",
            type=float,
            default=argparse.SUPPRESS,
            help="Startup RPC handshake timeout in seconds (default: 60)",
        )
        options.add_argument(
            "--pi-mcp-timeout-s",
            type=_positive,
            default=argparse.SUPPRESS,
            help="Per-tool HTTP MCP call timeout in seconds (default: 10800)",
        )
        options.add_argument(
            "--pi-auto-compaction",
            action=argparse.BooleanOptionalAction,
            default=argparse.SUPPRESS,
            help="Override Pi Coding Agent internal auto-compaction (default: disabled under sliding_window)",
        )

    @classmethod
    def resolve_defaults(cls, args: Any) -> None:
        raw_thinking = getattr(args, "pi_thinking_level", None)
        if raw_thinking is None:
            reasoning = getattr(args, "reasoning_effort", None)
            args.pi_thinking_level = (
                PI_THINKING_FROM_REASONING.get(str(reasoning), "off")
                if reasoning is not None
                else "off"
            )
        else:
            args.pi_thinking_level = raw_thinking

        args.pi_binary = getattr(args, "pi_binary", None)
        startup = getattr(args, "pi_startup_timeout_s", None)
        args.pi_startup_timeout_s = PI_DEFAULT_STARTUP_TIMEOUT_S if startup is None else float(startup)

        mcp_timeout = getattr(args, "pi_mcp_timeout_s", None)
        if mcp_timeout is None:
            fallback_mcp = getattr(args, "mcp_timeout_s", None)
            mcp_timeout = PI_DEFAULT_MCP_TIMEOUT_S if fallback_mcp is None else int(fallback_mcp)
        args.pi_mcp_timeout_s = int(mcp_timeout)
        args.pi_auto_compaction = getattr(args, "pi_auto_compaction", None)

        if getattr(args, "provider_url", None) is None:
            args.provider_url = runtime_env("PROVIDER_URL")

    @classmethod
    def validate_config(cls, args: Any, explicit: set[str]) -> None:
        if explicit & _CODEX_ONLY_FLAGS:
            raise ValueError("Codex-specific CLI options require --agent codex")
        if explicit & _CLAUDE_ONLY_FLAGS:
            raise ValueError("Claude Code CLI options require --agent claude_code")

        thinking_level = getattr(args, "pi_thinking_level", "off")
        if thinking_level not in PI_THINKING_LEVELS:
            raise ValueError(
                f"Unsupported --pi-thinking-level: {thinking_level!r}; "
                f"expected one of {', '.join(PI_THINKING_LEVELS)}"
            )

        args.pi_binary = validate_pi_binary(getattr(args, "pi_binary", None))

        startup_timeout = getattr(args, "pi_startup_timeout_s", PI_DEFAULT_STARTUP_TIMEOUT_S)
        if (
            isinstance(startup_timeout, bool)
            or not isinstance(startup_timeout, (int, float))
            or not math.isfinite(startup_timeout)
            or startup_timeout <= 0
        ):
            raise ValueError("--pi-startup-timeout-s must be a positive finite number")

        mcp_timeout = getattr(args, "pi_mcp_timeout_s", PI_DEFAULT_MCP_TIMEOUT_S)
        if isinstance(mcp_timeout, bool) or not isinstance(mcp_timeout, int) or mcp_timeout <= 0:
            raise ValueError("--pi-mcp-timeout-s must be a positive integer")

        context_policy = getattr(args, "context_policy", "identity")
        if context_policy not in {"identity", "sliding_window"}:
            raise ValueError(
                f"Pi Agent supports context_policy 'identity' or 'sliding_window', got {context_policy!r}"
            )

        provider_url = getattr(args, "provider_url", None)
        if not provider_url:
            raise ValueError("Pi Agent requires --provider-url or PI_RUA_PROVIDER_URL")
        if urlsplit(provider_url).scheme not in {"http", "https"}:
            raise ValueError("Pi Agent provider URL must use HTTP or HTTPS")

    @classmethod
    def config_options(cls, args: Any) -> dict[str, Any]:
        from pi_rua.runtime.agents.runtime import resolve_model_context_spec

        ctx = resolve_model_context_spec(args)
        pi_cw = getattr(args, "pi_context_window", None)
        pi_ac = getattr(args, "pi_auto_compact_token_limit", None)
        return {
            "api_key": getattr(args, "_api_key", None),
            "thinking_level": getattr(args, "pi_thinking_level", "off") or "off",
            "binary": getattr(args, "pi_binary", None),
            "startup_timeout_s": float(
                getattr(args, "pi_startup_timeout_s", None) or PI_DEFAULT_STARTUP_TIMEOUT_S
            ),
            "mcp_timeout_s": int(
                getattr(args, "pi_mcp_timeout_s", None) or PI_DEFAULT_MCP_TIMEOUT_S
            ),
            "auto_compaction": getattr(args, "pi_auto_compaction", None),
            "context_policy": str(getattr(args, "context_policy", "identity") or "identity"),
            "context_window": ctx.context_window if ctx.context_window is not None else pi_cw,
            "auto_compact_token_limit": (
                ctx.auto_compact_token_limit if ctx.auto_compact_token_limit is not None else pi_ac
            ),
            "stop_on_episode_ended": bool(getattr(args, "stop_on_episode_ended", False)),
        }
