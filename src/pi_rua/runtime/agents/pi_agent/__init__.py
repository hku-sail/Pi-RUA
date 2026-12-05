"""Pi Coding Agent (`@earendil-works/pi-coding-agent`) runtime backend package."""

from .agent import PiAgent
from .artifacts import TRACE_DIRECTORY, TRACE_FORMAT, finalize_model_records
from .config import (
    PI_AGENT_ENV_STRIP_EXACT,
    PI_THINKING_LEVELS,
    PiAgentConfig,
    build_isolated_env,
    resolve_pi_binary,
    validate_pi_binary,
)
from .events import (
    PiAgentEventAdapter,
    PiRunState,
    bare_tool_name,
    discover_completion_tool_name,
    discover_completion_tools,
    normalize_tool_call_id,
    tool_result_completed_ok,
    tool_result_reports_episode_ended,
)
from .model_binding import (
    PiAgentResponsesBinding,
    extract_responses_tool_calls,
    normalize_pi_responses_request,
    strip_trailing_cwd,
)
from .transport import (
    PiRpcClosedError,
    PiRpcError,
    PiRpcTimeoutError,
    PiRpcTransport,
    parse_lf_jsonl_buffer,
)

__all__ = [
    "PI_AGENT_ENV_STRIP_EXACT",
    "PI_THINKING_LEVELS",
    "PiAgent",
    "PiAgentConfig",
    "PiAgentEventAdapter",
    "PiAgentResponsesBinding",
    "PiRpcClosedError",
    "PiRpcError",
    "PiRpcTimeoutError",
    "PiRpcTransport",
    "PiRunState",
    "TRACE_DIRECTORY",
    "TRACE_FORMAT",
    "bare_tool_name",
    "build_isolated_env",
    "discover_completion_tool_name",
    "discover_completion_tools",
    "extract_responses_tool_calls",
    "finalize_model_records",
    "normalize_pi_responses_request",
    "normalize_tool_call_id",
    "parse_lf_jsonl_buffer",
    "resolve_pi_binary",
    "strip_trailing_cwd",
    "tool_result_completed_ok",
    "tool_result_reports_episode_ended",
    "validate_pi_binary",
]
