"""Canonical artifact filenames, event wire schema constants, and telemetry contracts."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# 1. Canonical artifact filenames (single source of truth across runtime/exp_runner/traj_store/viewer)
TRAJECTORY_JSONL = "trajectory.jsonl"
MONITOR_FRAMES_JSONL = "monitor_frames.jsonl"
MODEL_METRICS_JSONL = "model_metrics.jsonl"
RESULT_JSON = "result.json"
MONITOR_JSON = "monitor.json"
DEPLOYMENT_JSON = "deployment.json"
SUPERVISOR_JSON = "supervisor.json"
NATIVE_OUTCOME_JSON = "native_outcome.json"
EPISODE_OUTCOME_JSON = "episode_outcome.json"
RESOLVED_HARNESS_JSON = "resolved_harness.json"
TOOLS_JSON = "tools.json"
TOOL_SELECTION_JSON = "tool_selection.json"
EFFECTIVE_PROMPT_MD = "effective_prompt.md"
SCRATCH_LATEST_SNAPSHOT_RELPATH = Path("scratch") / "latest_snapshot.json"
FROZEN_ASSETS_DIR = "frozen_assets"
ARTIFACTS_DIR = "artifacts"
IMAGES_DIR = "images"

RUN_METADATA_FILENAMES: tuple[str, ...] = (
    RESULT_JSON,
    MONITOR_JSON,
    DEPLOYMENT_JSON,
    SUPERVISOR_JSON,
    NATIVE_OUTCOME_JSON,
)

OUTCOME_CONTRACT_VERSION = 2

# 2. Event wire-type name mapping (shared by EventJsonlSubscriber and RunReader)
EVENT_WIRE_TYPE_MAP: Mapping[str, str] = {
    "AgentRunStarted": "SessionStart",
    "AgentRunFinished": "SessionEnd",
}


# 3. Domain-inversion contract for run telemetry extraction
@runtime_checkable
class TelemetryExtractor(Protocol):
    """Extract domain telemetry points and step counts from ToolResult outputs."""

    domain: str

    def extract_point(
        self,
        tool_name: str,
        output: Mapping[str, Any],
    ) -> dict[str, Any] | None: ...

    def extract_steps(self, output: Mapping[str, Any]) -> int | None: ...


class NullTelemetryExtractor:
    """Domain-agnostic default TelemetryExtractor for Layer 1."""

    domain = "generic"

    def extract_point(
        self,
        tool_name: str,
        output: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        return None

    def extract_steps(self, output: Mapping[str, Any]) -> int | None:
        state = output.get("state")
        if isinstance(state, Mapping):
            steps = state.get("steps")
            if isinstance(steps, int) and not isinstance(steps, bool):
                return steps
        return None


_EXTRACTOR_LOCK = threading.Lock()
_DEFAULT_TELEMETRY_DOMAIN = "generic"
_TELEMETRY_EXTRACTORS: dict[str, TelemetryExtractor] = {
    "generic": NullTelemetryExtractor(),
}


def register_telemetry_extractor(
    extractor: TelemetryExtractor,
    *,
    default: bool = False,
) -> None:
    """Register a domain TelemetryExtractor by its domain name."""
    global _DEFAULT_TELEMETRY_DOMAIN
    with _EXTRACTOR_LOCK:
        _TELEMETRY_EXTRACTORS[extractor.domain] = extractor
        if default:
            _DEFAULT_TELEMETRY_DOMAIN = extractor.domain


def get_telemetry_extractor(domain: str) -> TelemetryExtractor:
    """Look up a registered TelemetryExtractor, falling back to NullTelemetryExtractor."""
    with _EXTRACTOR_LOCK:
        return _TELEMETRY_EXTRACTORS.get(domain, _TELEMETRY_EXTRACTORS["generic"])


def get_default_telemetry_extractor() -> TelemetryExtractor:
    """Return the active default TelemetryExtractor (NullTelemetryExtractor unless overridden)."""
    with _EXTRACTOR_LOCK:
        return _TELEMETRY_EXTRACTORS.get(
            _DEFAULT_TELEMETRY_DOMAIN,
            _TELEMETRY_EXTRACTORS["generic"],
        )


__all__ = [
    "ARTIFACTS_DIR",
    "DEPLOYMENT_JSON",
    "EFFECTIVE_PROMPT_MD",
    "EPISODE_OUTCOME_JSON",
    "EVENT_WIRE_TYPE_MAP",
    "FROZEN_ASSETS_DIR",
    "IMAGES_DIR",
    "MODEL_METRICS_JSONL",
    "MONITOR_FRAMES_JSONL",
    "MONITOR_JSON",
    "NATIVE_OUTCOME_JSON",
    "NullTelemetryExtractor",
    "OUTCOME_CONTRACT_VERSION",
    "RESOLVED_HARNESS_JSON",
    "RESULT_JSON",
    "RUN_METADATA_FILENAMES",
    "SCRATCH_LATEST_SNAPSHOT_RELPATH",
    "SUPERVISOR_JSON",
    "TRAJECTORY_JSONL",
    "TOOLS_JSON",
    "TOOL_SELECTION_JSON",
    "TelemetryExtractor",
    "get_default_telemetry_extractor",
    "get_telemetry_extractor",
    "register_telemetry_extractor",
]
