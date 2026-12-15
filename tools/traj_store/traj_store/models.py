"""Domain models, ATIF-v1.8 validation, content fingerprinting, and exchange context reconstruction."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

try:
    import atif as _atif
except ImportError:  # pragma: no cover - optional in planner venv without traj-tools
    _atif = None
from pydantic import BaseModel, ConfigDict, Field

CompletenessLevel = Literal["wire_complete", "training_only", "events_only", "partial"]
EpisodeCalibrationPrecision = Literal["float64_raw", "v1_quantized", "unavailable"]
ObsCalibrationPrecision = Literal["float64_raw", "v1_quantized", "derived_crop", "unavailable"]
AlignmentStatus = Literal["matched", "ambiguous", "unmatched"]
AlignmentMethod = Literal["explicit_id_bridge", "direct_same_id", "content_anchor", "none"]
ImageMediaType = Literal["image/png", "image/jpeg", "image/webp", "image/gif"]


class MediaBlob(BaseModel):
    """Pure image byte content deduplicated strictly by raw SHA256 (P0-4)."""

    model_config = ConfigDict(extra="forbid")

    blob_id: str
    sha256: str
    media_type: ImageMediaType = "image/png"
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    size_bytes: int = Field(ge=1)
    data: bytes = Field(repr=False)

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "blob_id": self.blob_id,
            "sha256": self.sha256,
            "media_type": self.media_type,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
        }


class ImageObservation(BaseModel):
    """Per-appearance image observation identity and calibration metadata (P0-4)."""

    model_config = ConfigDict(extra="forbid")

    obs_id: str
    blob_id: str
    source_role: Literal["user_initial", "tool_output"]
    step_id: int = Field(ge=1)
    tool_call_id: str | None = None
    camera: str | None = None
    snapshot_id: str | None = None
    short_snapshot_id: str | None = None
    parent_obs_id: str | None = None
    crop_box_xyxy: list[int] | None = None
    scale_xy: list[float] | None = None
    calibration_precision: ObsCalibrationPrecision = "unavailable"
    calibration_json: str | None = None


class DepthObservation(BaseModel):
    """Optional depth observation record."""

    model_config = ConfigDict(extra="forbid")

    obs_id: str
    camera: str
    snapshot_id: str | None = None
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    encoding: Literal["uint16_mm_png", "float32_raw"]
    data: bytes = Field(repr=False)


class AlignmentRecord(BaseModel):
    """Deterministic wire-to-internal tool call alignment record (P0-2)."""

    model_config = ConfigDict(extra="forbid")

    wire_call_id: str
    status: AlignmentStatus
    method: AlignmentMethod
    internal_call_id: str | None = None
    candidate_internal_call_ids: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)


class AlignmentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched: int = 0
    ambiguous: int = 0
    unmatched: int = 0


class ContextPolicyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "identity"
    truncated: bool = False
    dropped_item_ids: list[str] = Field(default_factory=list)


class ExchangeInputRef(BaseModel):
    """Explicit reference to one item present in a model exchange's input (P0-1)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal[
        "step_message",
        "step_reasoning",
        "step_tool_call",
        "step_tool_result",
        "external_message",
    ]
    step_id: int | None = None
    role: str | None = None
    tool_call_id: str | None = None
    content_version: int = Field(default=1, ge=1)
    omitted_blob_ids: list[str] = Field(default_factory=list)
    content_key: str | None = None


class ExchangeUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int | None = None
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None


class ExchangeRecord(BaseModel):
    """Per-effective-exchange context reconstruction record (P0-1)."""

    model_config = ConfigDict(extra="forbid")

    exchange_index: int = Field(ge=0)
    exchange_id: str
    http_attempts: int = Field(default=1, ge=1)
    provider_response_id: str | None = None
    previous_response_id: str | None = None
    tool_definitions_sha256: str | None = None
    context_policy: ContextPolicyDecision = Field(default_factory=ContextPolicyDecision)
    input_refs: list[ExchangeInputRef] = Field(default_factory=list)
    output_step_id: int | None = None
    usage: ExchangeUsage = Field(default_factory=ExchangeUsage)
    status: str = "completed"
    partial: bool = False
    ttft_ms: float | None = None
    latency_s: float | None = None


class EpisodeRecord(BaseModel):
    """Canonical in-memory representation of one packed episode attempt."""

    model_config = ConfigDict(extra="forbid")

    # 1. Identity, content fingerprint, and config keys
    episode_key: str
    episode_file_key: str
    episode_content_sha256: str
    revision: int = Field(default=1, ge=1)
    run_id: str
    episode_id: str
    attempt_id: str
    benchmark: str
    suite: str
    task: str
    seed: int = 0
    repeat: int = 0
    model: str
    backend: str
    protocol: str
    harness_schema_version: int = 2
    resolved_harness_sha256: str = ""
    effective_tools_sha256: str = ""
    effective_prompt_sha256: str = ""

    # 2. Completeness, alignment quality, outcome, and scaling scalars
    completeness: CompletenessLevel
    calibration_precision: EpisodeCalibrationPrecision = "unavailable"
    alignment_matched: int = 0
    alignment_ambiguous: int = 0
    alignment_unmatched: int = 0
    task_success: bool | None = None
    accepted: bool = False
    trainable: bool = False
    oracle_assisted: bool = False
    reward: float | None = None
    chain_completed_len: int | None = None
    failure_category: str | None = None
    num_turns: int = 0
    num_tool_calls: int = 0
    num_steps: int | None = None
    num_media_blobs: int = 0
    num_image_observations: int = 0
    total_tokens: int | None = None
    cumulative_input_tokens: int | None = None
    peak_prompt_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    billing_http_attempts: int = 0
    usage_unknown_attempts: int = 0
    elapsed_s: float | None = None
    created_at_utc: str

    # 3. Rich payloads
    trajectory: dict[str, Any]
    exchanges: list[ExchangeRecord] = Field(default_factory=list)
    content_versions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    media_blobs: list[MediaBlob] = Field(default_factory=list)
    image_observations: list[ImageObservation] = Field(default_factory=list)
    depth_observations: list[DepthObservation] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeBundle:
    """Loaded episode bundle returned by TrajectoryReader.get_episode() and traj_store.reader."""

    episode_key: str
    episode_file_key: str
    revision: int
    scalars: dict[str, Any]
    trajectory: dict[str, Any]
    exchanges: list[ExchangeRecord]
    media_blobs: list[MediaBlob] | None
    image_observations: list[ImageObservation]
    depth_observations: list[DepthObservation] | None
    extra: dict[str, Any]


def validate_atif_dict(trajectory_dict: dict[str, Any]) -> Any:
    """Validate an ATIF-v1.8 trajectory dict with the pinned upstream `atif==1.8.0` validator."""
    version = trajectory_dict.get("schema_version")
    if version != "ATIF-v1.8":
        raise ValueError(f"Expected schema_version='ATIF-v1.8', got {version!r}")
    if _atif is not None:
        return _atif.Trajectory.model_validate(trajectory_dict)
    if not isinstance(trajectory_dict.get("session_id"), str) or not trajectory_dict["session_id"]:
        raise ValueError("ATIF trajectory missing non-empty session_id")
    if not isinstance(trajectory_dict.get("agent"), dict):
        raise ValueError("ATIF trajectory missing agent object")
    if not isinstance(trajectory_dict.get("steps"), list):
        raise ValueError("ATIF trajectory missing steps list")
    return trajectory_dict


def compute_episode_content_sha256(
    *,
    trajectory: dict[str, Any],
    exchanges: list[ExchangeRecord],
    media_blobs: list[MediaBlob],
    image_observations: list[ImageObservation],
    depth_observations: list[DepthObservation],
    extra: dict[str, Any],
) -> str:
    """Compute a deterministic content fingerprint independent of packing timestamps."""
    payload = {
        "trajectory": trajectory,
        "exchanges": [ex.model_dump(mode="json") for ex in exchanges],
        "media_blobs": [b.metadata_dict() for b in media_blobs],
        "image_observations": [obs.model_dump(mode="json") for obs in image_observations],
        "depth_observations": [
            {
                "obs_id": d.obs_id,
                "camera": d.camera,
                "snapshot_id": d.snapshot_id,
                "width": d.width,
                "height": d.height,
                "encoding": d.encoding,
                "sha256": hashlib.sha256(d.data).hexdigest(),
            }
            for d in depth_observations
        ],
        "extra": extra,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()


def make_content_version_key(
    kind: str,
    step_id: int | None,
    tool_call_id: str | None = None,
    extra_id: str | None = None,
) -> str:
    """Build canonical key into ATIF.extra.content_versions."""
    if kind == "step_tool_result":
        return f"step_tool_result:{step_id}:{tool_call_id or ''}"
    if kind == "step_message":
        return f"step_message:{step_id}"
    if kind == "step_reasoning":
        return f"step_reasoning:{step_id}"
    if kind == "external_message":
        return f"external_message:{extra_id or ''}"
    return f"{kind}:{step_id}:{tool_call_id or extra_id or ''}"


def extract_media_blob_ids_from_content(content: Any) -> list[str]:
    """Return ordered media blob_ids referenced via media://blob_XXXX in ATIF content."""
    blob_ids: list[str] = []
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image":
                continue
            source = part.get("source")
            if isinstance(source, dict):
                path = source.get("path")
                if isinstance(path, str) and path.startswith("media://"):
                    blob_ids.append(path[len("media://") :])
    return blob_ids


def _require_step(steps_by_id: dict[int, dict[str, Any]], step_id: Any) -> tuple[int, dict[str, Any]]:
    if step_id is None:
        raise KeyError("Exchange input_ref references missing step_id=None")
    sid = int(step_id)
    step = steps_by_id.get(sid)
    if step is None:
        raise KeyError(f"Exchange input_ref references missing step_id={step_id}")
    return sid, step


def _reconstruct_step_message(
    ref: dict[str, Any],
    steps_by_id: dict[int, dict[str, Any]],
    versions: dict[str, dict[str, Any]],
    version_str: str,
) -> dict[str, Any]:
    sid, step = _require_step(steps_by_id, ref.get("step_id"))
    ckey = ref.get("content_key") or make_content_version_key("step_message", sid)
    if ckey in versions and version_str in versions[ckey]:
        content = copy.deepcopy(versions[ckey][version_str])
    else:
        content = copy.deepcopy(step.get("message", ""))
    role = ref.get("role")
    if not role:
        src = step.get("source")
        if src == "system":
            role = (step.get("extra") or {}).get("source_role") or "system"
        elif src == "agent":
            role = "assistant"
        else:
            role = "user"
    entry: dict[str, Any] = {
        "kind": "message",
        "role": role,
        "step_id": sid,
        "content": content,
        "content_version": int(version_str),
    }
    if ref.get("omitted_blob_ids"):
        entry["omitted_blob_ids"] = list(ref["omitted_blob_ids"])
    return entry


def _reconstruct_step_reasoning(
    ref: dict[str, Any],
    steps_by_id: dict[int, dict[str, Any]],
    versions: dict[str, dict[str, Any]],
    version_str: str,
) -> dict[str, Any]:
    sid, step = _require_step(steps_by_id, ref.get("step_id"))
    ckey = ref.get("content_key") or make_content_version_key("step_reasoning", sid)
    if ckey in versions and version_str in versions[ckey]:
        content = copy.deepcopy(versions[ckey][version_str])
    else:
        content = copy.deepcopy(step.get("reasoning_content") or "")
    return {
        "kind": "reasoning",
        "step_id": sid,
        "content": content,
        "content_version": int(version_str),
    }


def _reconstruct_step_tool_call(
    ref: dict[str, Any],
    steps_by_id: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    sid, step = _require_step(steps_by_id, ref.get("step_id"))
    tc_id = ref.get("tool_call_id")
    matched_tc = next(
        (tc for tc in (step.get("tool_calls") or []) if tc.get("tool_call_id") == tc_id),
        None,
    )
    if matched_tc is None:
        raise KeyError(f"Exchange input_ref references missing tool_call_id={tc_id!r} on step {sid}")
    tc_extra = matched_tc.get("extra") or {}
    return {
        "kind": "tool_call",
        "step_id": sid,
        "tool_call_id": matched_tc["tool_call_id"],
        "function_name": matched_tc["function_name"],
        "arguments": copy.deepcopy(matched_tc.get("arguments", {})),
        "raw_arguments_text": tc_extra.get("raw_arguments_text"),
    }


def _reconstruct_step_tool_result(
    ref: dict[str, Any],
    steps_by_id: dict[int, dict[str, Any]],
    versions: dict[str, dict[str, Any]],
    version_str: str,
) -> dict[str, Any]:
    sid, step = _require_step(steps_by_id, ref.get("step_id"))
    tc_id = ref.get("tool_call_id")
    ckey = ref.get("content_key") or make_content_version_key("step_tool_result", sid, tc_id)
    if ckey in versions and version_str in versions[ckey]:
        content = copy.deepcopy(versions[ckey][version_str])
    else:
        obs_results = (step.get("observation") or {}).get("results") or []
        matched_res = next(
            (r for r in obs_results if r.get("source_call_id") == tc_id),
            None,
        )
        if matched_res is None:
            raise KeyError(
                f"Exchange input_ref references missing tool_result={tc_id!r} on step {sid}"
            )
        content = copy.deepcopy(matched_res.get("content"))
    entry: dict[str, Any] = {
        "kind": "tool_result",
        "step_id": sid,
        "tool_call_id": tc_id,
        "content": content,
        "content_version": int(version_str),
    }
    if ref.get("omitted_blob_ids"):
        entry["omitted_blob_ids"] = list(ref["omitted_blob_ids"])
    return entry


def _reconstruct_external_message(
    ref: dict[str, Any],
    versions: dict[str, dict[str, Any]],
    version_str: str,
) -> dict[str, Any]:
    ckey = ref.get("content_key")
    if not ckey or ckey not in versions or version_str not in versions[ckey]:
        raise KeyError(
            f"Exchange external_message ref missing content_versions[{ckey!r}][{version_str!r}]"
        )
    ext_role = ref.get("role") or "user"
    if ext_role == "reasoning":
        return {
            "kind": "reasoning",
            "step_id": None,
            "content": copy.deepcopy(versions[ckey][version_str]),
            "content_version": int(version_str),
        }
    ext_entry: dict[str, Any] = {
        "kind": "message",
        "role": ext_role,
        "step_id": None,
        "content": copy.deepcopy(versions[ckey][version_str]),
        "content_version": int(version_str),
    }
    if ref.get("tool_call_id"):
        ext_entry["tool_call_id"] = ref["tool_call_id"]
    return ext_entry


def reconstruct_exchange_context(
    trajectory: dict[str, Any],
    exchange: ExchangeRecord | dict[str, Any],
    content_versions: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Reconstruct exact ordered provider input items for a single exchange (P0-1).

    Uses ONLY `exchange.input_refs`, `trajectory['steps']`, and immutable `content_versions`,
    preserving reasoning inclusion/omission, image evictions, text rewrites, and dropped turns.
    """
    ex_dict = exchange.model_dump(mode="json") if isinstance(exchange, ExchangeRecord) else exchange
    versions: dict[str, dict[str, Any]] = (
        content_versions
        if content_versions is not None
        else ((trajectory.get("extra") or {}).get("content_versions") or {})
    )
    steps_by_id: dict[int, dict[str, Any]] = {
        int(step["step_id"]): step for step in (trajectory.get("steps") or []) if "step_id" in step
    }

    reconstructed: list[dict[str, Any]] = []
    for ref in ex_dict.get("input_refs") or []:
        kind = ref.get("kind")
        version_str = str(ref.get("content_version", 1))
        if kind == "step_message":
            reconstructed.append(_reconstruct_step_message(ref, steps_by_id, versions, version_str))
        elif kind == "step_reasoning":
            reconstructed.append(_reconstruct_step_reasoning(ref, steps_by_id, versions, version_str))
        elif kind == "step_tool_call":
            reconstructed.append(_reconstruct_step_tool_call(ref, steps_by_id))
        elif kind == "step_tool_result":
            reconstructed.append(
                _reconstruct_step_tool_result(ref, steps_by_id, versions, version_str)
            )
        elif kind == "external_message":
            reconstructed.append(_reconstruct_external_message(ref, versions, version_str))
        else:
            raise ValueError(f"Unknown exchange input_ref kind: {kind!r}")

    return reconstructed
