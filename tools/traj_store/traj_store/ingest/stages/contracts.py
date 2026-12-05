"""Immutable intermediate stage contracts and shared pure helpers for the 5-stage ingest pipeline."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol

from traj_store.alignment import AlignmentOutcome, InternalToolResultSpec, WireToolCallSpec
from traj_store.ingest.protocol import IMAGE_REF_KEY, RawTurn
from traj_store.media import MediaRegistry
from traj_store.models import (
    EpisodeCalibrationPrecision,
    ExchangeRecord,
    ExchangeUsage,
    extract_media_blob_ids_from_content,
    make_content_version_key,
)

OutcomeClassification = Literal[
    "success", "task_failure", "invalid", "interrupted", "needs_review"
]
WireCaptureMode = Literal["training_and_provider", "provider_only", "partial"]


@dataclass(frozen=True, slots=True)
class IngestOptions:
    """Configuration options controlling the 5-stage ingest pipeline."""

    embed_legacy_atif_extra: bool = False
    default_image_ref_key: str = IMAGE_REF_KEY
    strict_outcome_parity: bool = True


@dataclass
class ExchangeTiming:
    ttft_ms: float | None = None
    latency_s: float | None = None


@dataclass
class SessionArtifacts:
    session_dir: Path
    run_meta: dict[str, Any]
    events: list[dict[str, Any]]
    activity_bridge: dict[str, set[str]]
    internal_tool_results: list[InternalToolResultSpec]
    results_by_execution_id: dict[str, list[InternalToolResultSpec]]
    alias_to_snapshot: dict[str, str]
    snapshot_to_alias: dict[str, str]
    effective_harness: dict[str, Any]
    effective_tools: dict[str, Any]
    effective_skills: dict[str, Any]
    effective_prompt_text: str | None
    result_json: dict[str, Any]
    native_outcome: dict[str, Any]
    native_result: dict[str, Any]
    physics_by_step: dict[int, dict[str, Any]]
    exchange_timings: dict[str, ExchangeTiming]
    has_any_calibration: bool = False
    session_start_event: dict[str, Any] = field(default_factory=dict)
    session_opened_event: dict[str, Any] = field(default_factory=dict)
    session_end_event: dict[str, Any] = field(default_factory=dict)
    session_closed_event: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BillingLedger:
    """Aggregated HTTP billing attempts and token counters across all wire turns."""

    billing_http_attempts: int = 0
    billing_retries: int = 0
    usage_unknown_attempts: int = 0
    cum_input: int = 0
    cum_cached: int = 0
    cum_output: int = 0
    cum_reasoning: int = 0
    cum_total: int = 0
    saw_input: bool = False
    saw_cached: bool = False
    saw_output: bool = False
    saw_reasoning: bool = False
    saw_total: bool = False
    peak_prompt_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class Stage1Artifacts:
    """Stage 1 output: discovered session artifacts, canonical identity, and 5-class outcome."""

    session_dir: Path
    episode_key: str
    episode_file_key: str
    identity: dict[str, Any]
    classification: OutcomeClassification | None
    accepted: bool
    task_success: bool | None
    events: tuple[dict[str, Any], ...]
    internal_results: tuple[InternalToolResultSpec, ...]
    snapshot_aliases: dict[str, str]
    raw_wire_dirs: tuple[Path, ...]
    video_relpath: str | None
    artifacts: SessionArtifacts
    episode_cal_precision: EpisodeCalibrationPrecision


@dataclass(frozen=True, slots=True)
class Stage2Turns:
    """Stage 2 output: decoded/replayed wire turns, O(N) input signatures, and completeness flags."""

    turns: tuple[RawTurn, ...]
    input_signatures: tuple[tuple[str, ...], ...]
    provider_wire_complete: bool
    training_wire_complete: bool
    wire_capture_mode: WireCaptureMode
    context_reset_indices: tuple[int, ...]
    wire_tool_calls: tuple[WireToolCallSpec, ...]
    billing: BillingLedger
    steps: list[dict[str, Any]]
    exchanges: tuple[ExchangeRecord, ...]
    content_versions: dict[str, dict[str, Any]]
    media_registry: MediaRegistry
    obs_ids_by_call_id: dict[str, list[str]]
    recorded_obs_for_call: frozenset[str]
    call_id_to_step_id: dict[str, int]
    baseline_tools: list[dict[str, Any]]
    baseline_tools_sha: str | None
    tool_schema_changed: bool
    stripped_tools: tuple[str, ...]
    completeness_notes: list[str]
    train_issues: list[str]
    any_partial: bool
    any_missing_wire: bool
    all_failed_mode: bool


@dataclass(frozen=True, slots=True)
class Stage3Aligned:
    """Stage 3 output: deterministic 3-tier alignment linking wire tool calls to internal results."""

    alignment: AlignmentOutcome
    enriched_steps: tuple[dict[str, Any], ...]
    exchanges: tuple[ExchangeRecord, ...]
    content_versions: dict[str, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class Stage4Media:
    """Stage 4 output: enriched MediaRegistry, blob lookup index, and derived crop calibrations."""

    registry: MediaRegistry
    blob_id_by_ref: dict[str, str]
    calibrated_crops: dict[str, dict[str, Any]]


class IngestStage(Protocol):
    name: str


# ---------------------------------------------------------------------------
# Pure helper utilities shared across stages and adapters
# ---------------------------------------------------------------------------


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def resolve_agent_name(provenance: Mapping[str, Any] | None) -> str:
    """Return ATIF `agent.name` from provenance (`pi-rua` when `pi_rua_version` is non-empty, else `uni-robot-agent`)."""
    if isinstance(provenance, Mapping):
        pi_ver = provenance.get("pi_rua_version")
        if isinstance(pi_ver, str) and pi_ver.strip():
            return "pi-rua"
    return "uni-robot-agent"


def compute_canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def ts_to_iso(ts: Any) -> str | None:
    if ts is None or isinstance(ts, bool):
        return None
    if isinstance(ts, str):
        return ts
    try:
        return datetime.fromtimestamp(float(ts), tz=UTC).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def safe_resolve_session_relpath(session_dir: Path, relpath: str) -> Path | None:
    """Resolve a session-relative image/artifact path safely within session_dir."""
    if not relpath or relpath.startswith("/") or "\\" in relpath:
        return None
    posix = PurePosixPath(relpath)
    if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
        return None
    candidate = session_dir / posix.as_posix()
    if not candidate.exists():
        return None
    try:
        resolved = candidate.resolve(strict=True)
        root_resolved = session_dir.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(root_resolved) or not resolved.is_file():
        return None
    return resolved


def read_maybe_gzip_bytes(path: Path) -> bytes | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        return gzip.decompress(raw) if path.suffix == ".gz" else raw
    except (OSError, EOFError, gzip.BadGzipFile):
        return None


def read_wire_request_json(
    ex_dir: Path,
    *,
    fallback_names: tuple[str, ...],
) -> tuple[dict[str, Any] | None, bool]:
    primary = [ex_dir / "request.training.json.gz", ex_dir / "request.training.json"]
    fallbacks = [ex_dir / name for name in fallback_names]
    for idx, cand in enumerate(primary + fallbacks):
        raw = read_maybe_gzip_bytes(cand)
        if raw is None:
            continue
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            return obj, (idx < len(primary))
    return None, False


def read_wire_response_bytes(
    ex_dir: Path,
    *,
    fallback_names: tuple[str, ...],
) -> tuple[bytes | None, bool]:
    candidates: list[tuple[bool, str]] = [(True, "response.training.body.gz")]
    candidates.extend((False, name) for name in fallback_names)
    for is_training, name in candidates:
        raw = read_maybe_gzip_bytes(ex_dir / name)
        if raw is not None:
            return raw, is_training
    return None, False


def iter_wire_exchange_dirs(wire_dir: Path) -> list[tuple[int, Path]]:
    dirs = sorted(
        (
            p
            for p in wire_dir.iterdir()
            if p.is_dir() and p.name.startswith("exchange_") and p.name[9:].isdecimal()
        ),
        key=lambda p: int(p.name[9:]),
    )
    return [(int(p.name[9:]), p) for p in dirs]


def read_exchange_meta(ex_dir: Path) -> dict[str, Any]:
    meta_p = ex_dir / "meta.json"
    if not meta_p.is_file():
        return {}
    try:
        loaded = json.loads(meta_p.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        return {}


def int_or_none(val: Any) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def first_int(*vals: Any) -> int | None:
    for v in vals:
        parsed = int_or_none(v)
        if parsed is not None:
            return parsed
    return None


def merge_usage(
    primary: ExchangeUsage,
    fallback: ExchangeUsage,
    *,
    compute_total: bool = False,
) -> ExchangeUsage:
    in_t = primary.input_tokens if primary.input_tokens is not None else fallback.input_tokens
    out_t = primary.output_tokens if primary.output_tokens is not None else fallback.output_tokens
    tot_t = primary.total_tokens if primary.total_tokens is not None else fallback.total_tokens
    if compute_total and tot_t is None and in_t is not None and out_t is not None:
        tot_t = in_t + out_t
    return ExchangeUsage(
        input_tokens=in_t,
        cached_tokens=(
            primary.cached_tokens if primary.cached_tokens is not None else fallback.cached_tokens
        ),
        cache_write_tokens=(
            primary.cache_write_tokens
            if primary.cache_write_tokens is not None
            else fallback.cache_write_tokens
        ),
        output_tokens=out_t,
        reasoning_tokens=(
            primary.reasoning_tokens
            if primary.reasoning_tokens is not None
            else fallback.reasoning_tokens
        ),
        total_tokens=tot_t,
    )


def content_signature(content: Any) -> str:
    return json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_plain_text_for_snaps(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def pick_monotonic_step(candidates: list[int], used: set[int], min_step_id: int) -> int | None:
    for sid in candidates:
        if sid not in used and sid > min_step_id:
            return sid
    for sid in candidates:
        if sid not in used:
            return sid
    return None


def extract_timing_from_dict(timing: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract (ttft_ms, latency_s) from provider timing dicts across model_metrics and meta.json."""
    ttft_s: float | None = None
    for key in ("first_content_s", "first_token_s", "first_byte_s", "headers_s"):
        val = timing.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            ttft_s = float(val)
            break

    latency_s: float | None = None
    for key in ("response_end_s", "total_s", "elapsed_s"):
        val = timing.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            latency_s = float(val)
            break

    return (ttft_s * 1000.0 if ttft_s is not None else None), latency_s


def extract_snapshot_ids_from_text(text: str, alias_to_snapshot: dict[str, str]) -> list[str]:
    """Extract snapshot_id / requested_snapshot_id / target_snapshot_id values (short alias or 64-hex)."""
    found: list[str] = []
    if not text:
        return found

    candidates = [text]
    if "Output:" in text:
        candidates.append(text.split("Output:", 1)[1].strip())
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict):
            for key in ("snapshot_id", "requested_snapshot_id", "target_snapshot_id"):
                sid = obj.get(key)
                if isinstance(sid, str) and sid:
                    resolved = alias_to_snapshot.get(sid, sid)
                    if resolved not in found:
                        found.append(resolved)
            if found:
                return found

    for match in re.finditer(r'"(?:requested_|target_)?snapshot_id"\s*:\s*"([^"]+)"', text):
        raw = match.group(1)
        resolved = alias_to_snapshot.get(raw, raw)
        if resolved not in found:
            found.append(resolved)
    return found


class VersionRegistry:
    """Manages immutable content_versions for step_message / step_reasoning / step_tool_result / external_message."""

    def __init__(self) -> None:
        self.versions: dict[str, dict[str, Any]] = {}
        self._sigs: dict[str, dict[str, int]] = {}
        self._v1_blobs: dict[str, list[str]] = {}
        self._external_keys_by_sig: dict[tuple[str, str], str] = {}
        self._external_counter = 0

    def register(self, key: str, content: Any) -> tuple[int, list[str]]:
        sig = content_signature(content)
        sig_map = self._sigs.setdefault(key, {})
        ver_map = self.versions.setdefault(key, {})
        if sig in sig_map:
            ver = sig_map[sig]
        else:
            ver = len(ver_map) + 1
            ver_map[str(ver)] = content
            sig_map[sig] = ver
            if ver == 1:
                self._v1_blobs[key] = extract_media_blob_ids_from_content(content)

        v1_blobs = self._v1_blobs.get(key, [])
        cur_blobs = set(extract_media_blob_ids_from_content(content))
        omitted = [b for b in v1_blobs if b not in cur_blobs]
        return ver, omitted

    def register_external(self, role: str, content: Any) -> tuple[str, int, list[str]]:
        """Deduplicate external_message keys across exchanges by (role, content_signature)."""
        sig = content_signature(content)
        lookup = (role, sig)
        key = self._external_keys_by_sig.get(lookup)
        if key is None:
            self._external_counter += 1
            key = make_content_version_key(
                "external_message", None, extra_id=f"{role}_{self._external_counter}"
            )
            self._external_keys_by_sig[lookup] = key
        ver, omitted = self.register(key, content)
        return key, ver, omitted

    def pruned_versions(self) -> dict[str, dict[str, Any]]:
        """Return only multi-version step keys and external_message keys."""
        return {
            key: dict(vmap)
            for key, vmap in self.versions.items()
            if key.startswith("external_message:") or len(vmap) > 1
        }
