"""Session-scoped stateful ModelPayloadProjector for dual-plane tool outputs.

Implements handoff/architecture_v2/yaml/README.md §7.4 & v2.3 ProjectionRule inversion:
- Owns attempt-local short snapshot_id mapping (s1 <-> sha256) and idempotent delivery cache.
- Never mutates raw ToolOutput or offline records.
- Persists snapshot_aliases.json for offline audit/correlation.
- mode == 'raw' strictly disables new compaction, short IDs, and delta.
- Driven purely by ToolMetadata (tags + compact_fn) and injected ProjectionRule pipeline;
  zero hardcoded embodied tool names or domain schema keys.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pi_rua.core.spec import PresentationPolicy
from pi_rua.core.tool_contracts import ImageAttachment, ToolMetadata
from pi_rua.runtime.artifacts.atomic import write_json_atomic
from pi_rua.runtime.artifacts.contracts import SCRATCH_LATEST_SNAPSHOT_RELPATH
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.tools.jobs import JobTools
from pi_rua.runtime.tools.presentation import compact_tool_payload
from pi_rua.runtime.tools.toolkit import ToolOutput

logger = get_logger("payload_projector")

PROJECTION_VERSION = 1
SNAPSHOT_ALIASES_FILENAME = "snapshot_aliases.json"
_SNAPSHOT_ID_KEYS = frozenset({"snapshot_id", "target_snapshot_id"})


def extract_state_version(payload: Mapping[str, Any]) -> int | None:
    """Extract canonical integer ``state_version`` from a projected tool payload."""
    top = payload.get("state_version")
    if isinstance(top, int) and not isinstance(top, bool):
        return top
    state = payload.get("state")
    if isinstance(state, Mapping):
        sv = state.get("state_version")
        if isinstance(sv, int) and not isinstance(sv, bool):
            return sv
    img_sv = payload.get("image_state_version")
    if isinstance(img_sv, int) and not isinstance(img_sv, bool):
        return img_sv
    return None


@dataclass(frozen=True)
class ProjectionContext:
    """Immutable metadata handed to each ProjectionRule inside ``ModelPayloadProjector``."""

    result_id: str
    tool_name: str
    tool_metadata: ToolMetadata
    delivery_context: str
    session_dir: Path | None
    omit_image_path: bool
    write_observation_artifact: bool
    is_passthrough: bool
    dedup_static_fields: bool
    call_succeeded: bool

    @property
    def write_scratch_snapshot(self) -> bool:
        """Deprecated compatibility alias for ``write_observation_artifact``."""
        return self.write_observation_artifact


@runtime_checkable
class ProjectionRule(Protocol):
    """Domain projection rule executed sequentially under ``ModelPayloadProjector`` lock."""

    rule_id: str

    def apply(
        self,
        payload: dict[str, Any],
        ctx: ProjectionContext,
    ) -> dict[str, Any]: ...

    def close(self) -> None: ...


_RULE_FACTORY_LOCK = threading.Lock()
_PROJECTION_RULE_FACTORIES: dict[str, Callable[[], ProjectionRule]] = {}


def register_projection_rule_factory(
    rule_id: str,
    factory: Callable[[], ProjectionRule],
) -> None:
    """Register a per-projector ProjectionRule factory by stable ``rule_id``."""
    with _RULE_FACTORY_LOCK:
        _PROJECTION_RULE_FACTORIES[rule_id] = factory


def create_default_projection_rules() -> tuple[ProjectionRule, ...]:
    """Instantiate fresh per-session ProjectionRule objects from registered factories."""
    with _RULE_FACTORY_LOCK:
        factories = tuple(_PROJECTION_RULE_FACTORIES.values())
    return tuple(factory() for factory in factories)


_CONTROL_METADATA_CACHE: Mapping[str, ToolMetadata] | None = None


def _default_control_tool_metadata() -> Mapping[str, ToolMetadata]:
    global _CONTROL_METADATA_CACHE
    if _CONTROL_METADATA_CACHE is None:
        _CONTROL_METADATA_CACHE = {
            tool_def.name: tool_def.metadata
            for tool_def in JobTools.declared_tool_defs_static()
        }
    return _CONTROL_METADATA_CACHE


def inject_image_sizes_wh(
    payload: dict[str, Any],
    images: Sequence[ImageAttachment],
) -> tuple[str, ...]:
    """Attach monomorphic ``image_sizes_wh: {name: [W, H]}`` for attached images.

    Model-facing wire contract: sizes are always explicit ``[width, height]``.
    If duplicate or empty image names occur on a non-aggregator tool, disambiguate
    names deterministically as ``f"{name}_{idx}"`` (or ``f"image_{idx}"``) and
    synchronize ``payload["image_cameras"]`` so keys always stay unique and aligned.
    """
    if not images:
        return ()

    raw_names = [(img.name or "").strip() for img in images]
    name_counts = Counter(name for name in raw_names if name)
    used: set[str] = set()
    resolved_names: list[str] = []
    disambiguated = False

    for idx, raw_name in enumerate(raw_names):
        if not raw_name:
            candidate = f"image_{idx}"
            disambiguated = True
        elif name_counts[raw_name] > 1 or raw_name in used:
            candidate = f"{raw_name}_{idx}"
            disambiguated = True
        else:
            candidate = raw_name
        while candidate in used:
            candidate = f"{candidate}_{idx}"
            disambiguated = True
        used.add(candidate)
        resolved_names.append(candidate)

    sizes_wh: dict[str, list[int]] = {}
    for resolved_name, img in zip(resolved_names, images, strict=True):
        dims = img.dimensions()
        if dims is not None:
            sizes_wh[resolved_name] = [int(dims[0]), int(dims[1])]

    if sizes_wh:
        payload["image_sizes_wh"] = sizes_wh
    if disambiguated and ("image_cameras" in payload or sizes_wh):
        payload["image_cameras"] = list(resolved_names)
    return tuple(resolved_names)


@dataclass(frozen=True)
class ModelOutput:
    """Immutable projected model-facing view of a single tool result."""

    payload: dict[str, Any]
    image_refs: tuple[str, ...]
    projection_version: int = PROJECTION_VERSION
    result_id: str = ""
    tool_name: str = ""
    delivery_context: str = "direct"


class ModelPayloadProjector:
    """Project raw ToolOutput into model-facing wire payloads with stable short IDs."""

    def __init__(
        self,
        policy: PresentationPolicy,
        *,
        omit_image_path: bool = False,
        session_dir: Path | str | None = None,
        write_observation_artifact: bool = False,
        write_scratch_snapshot: bool | None = None,
        tool_metadata: Mapping[str, ToolMetadata] | None = None,
        rules: Sequence[ProjectionRule] | None = None,
    ) -> None:
        if policy.calibration_delta != "off":
            raise ValueError(
                "ModelPayloadProjector M1a requires calibration_delta='off' until request-level "
                "dependency tracking is implemented."
            )
        if policy.mode == "raw" and (policy.short_snapshot_ids or policy.dedup_static_fields):
            raise ValueError(
                "presentation.mode='raw' forbids short_snapshot_ids=true or dedup_static_fields=true"
            )
        self._policy = policy
        self._omit_image_path = bool(omit_image_path)
        self._session_dir = Path(session_dir).resolve() if session_dir is not None else None
        self._write_observation_artifact = bool(
            write_observation_artifact
            if write_scratch_snapshot is None
            else (write_observation_artifact or write_scratch_snapshot)
        )
        self._tool_metadata: dict[str, ToolMetadata] = dict(tool_metadata or {})
        self._rules: tuple[ProjectionRule, ...] = (
            tuple(rules) if rules is not None else create_default_projection_rules()
        )
        self._lock = threading.Lock()
        self._snap_to_alias: dict[str, str] = {}
        self._alias_to_snap: dict[str, str] = {}
        self._next_alias_num = 1
        self._cache: dict[str, ModelOutput] = {}

    def set_tool_metadata(self, tool_metadata: Mapping[str, ToolMetadata]) -> None:
        with self._lock:
            self._tool_metadata = dict(tool_metadata)

    @property
    def policy(self) -> PresentationPolicy:
        return self._policy

    def _alias_for_locked(self, full_id: str) -> str:
        existing = self._snap_to_alias.get(full_id)
        if existing is not None:
            return existing
        # If caller already passed an alias we minted, return it unchanged.
        if full_id in self._alias_to_snap:
            return full_id
        alias = f"s{self._next_alias_num}"
        self._next_alias_num += 1
        self._snap_to_alias[full_id] = alias
        self._alias_to_snap[alias] = full_id
        self._persist_aliases_locked()
        return alias

    def _persist_aliases_locked(self) -> None:
        if self._session_dir is None or not self._alias_to_snap:
            return
        write_json_atomic(
            self._session_dir / SNAPSHOT_ALIASES_FILENAME,
            {
                "projection_version": PROJECTION_VERSION,
                "alias_to_snapshot": dict(self._alias_to_snap),
                "snapshot_to_alias": dict(self._snap_to_alias),
            },
        )

    def _rewrite_snapshot_ids_locked(self, node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in _SNAPSHOT_ID_KEYS and isinstance(value, str) and value:
                    node[key] = self._alias_for_locked(value)
                elif isinstance(value, (dict, list)):
                    self._rewrite_snapshot_ids_locked(value)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    self._rewrite_snapshot_ids_locked(item)

    def _resolve_meta_locked(self, tool_name: str) -> ToolMetadata:
        meta = self._tool_metadata.get(tool_name)
        if meta is not None:
            return meta
        return _default_control_tool_metadata().get(tool_name, ToolMetadata())

    def project(
        self,
        result_id: str,
        tool_name: str,
        raw_output: ToolOutput,
        *,
        delivery_context: str = "direct",
    ) -> ModelOutput:
        """Deterministically project raw_output for result_id without mutating input."""
        cache_key = result_id or None
        with self._lock:
            if cache_key is not None and cache_key in self._cache:
                cached = self._cache[cache_key]
                return ModelOutput(
                    payload=deepcopy(cached.payload),
                    image_refs=cached.image_refs,
                    projection_version=cached.projection_version,
                    result_id=cached.result_id,
                    tool_name=cached.tool_name,
                    delivery_context=delivery_context,
                )

            base = deepcopy(raw_output.to_dict(for_model=True))
            meta = self._resolve_meta_locked(tool_name)
            call_succeeded = bool(raw_output.success and not raw_output.error)
            is_aggregator = "aggregates_projected_outputs" in meta.tags

            # Never double-project outer aggregation containers; each sub-job output was already
            # projected once using its own (job_id, tool_name).
            is_passthrough = is_aggregator or self._policy.mode == "raw"
            if is_passthrough:
                projected_payload = base
            else:
                projected_payload = compact_tool_payload(
                    base,
                    compact_fn=meta.compact_fn,
                    omit_image_path=self._omit_image_path,
                    dedup_static_fields=self._policy.dedup_static_fields,
                )
                if self._policy.short_snapshot_ids and call_succeeded:
                    self._rewrite_snapshot_ids_locked(projected_payload)

            ctx = ProjectionContext(
                result_id=result_id,
                tool_name=tool_name,
                tool_metadata=meta,
                delivery_context=delivery_context,
                session_dir=self._session_dir,
                omit_image_path=self._omit_image_path,
                write_observation_artifact=self._write_observation_artifact,
                is_passthrough=is_passthrough,
                dedup_static_fields=bool(self._policy.dedup_static_fields),
                call_succeeded=call_succeeded,
            )
            for rule in self._rules:
                projected_payload = rule.apply(projected_payload, ctx)

            # Inject monomorphic image_sizes_wh AFTER compaction and rules so no downstream
            # compaction or static-field dedup can strip per-image pixel dimensions.
            if raw_output.images and not is_aggregator:
                image_refs = inject_image_sizes_wh(projected_payload, raw_output.images)
            else:
                image_refs = tuple(
                    img.name or f"image_{idx}" for idx, img in enumerate(raw_output.images)
                )

            result = ModelOutput(
                payload=projected_payload,
                image_refs=image_refs,
                projection_version=PROJECTION_VERSION,
                result_id=result_id,
                tool_name=tool_name,
                delivery_context=delivery_context,
            )
            if cache_key is not None:
                self._cache[cache_key] = ModelOutput(
                    payload=deepcopy(projected_payload),
                    image_refs=image_refs,
                    projection_version=PROJECTION_VERSION,
                    result_id=result_id,
                    tool_name=tool_name,
                    delivery_context=delivery_context,
                )
            return result

    def resolve_snapshot_id(self, token: str) -> str:
        """Resolve a short alias ('s1') back to the full SHA256; pass through unknown/full hashes."""
        with self._lock:
            return self._alias_to_snap.get(token, token)

    def snapshot_aliases(self) -> dict[str, str]:
        with self._lock:
            return dict(self._alias_to_snap)

    def close(self) -> None:
        with self._lock:
            self._persist_aliases_locked()
            self._cache.clear()
            for rule in self._rules:
                rule.close()


__all__ = [
    "ModelOutput",
    "ModelPayloadProjector",
    "PROJECTION_VERSION",
    "ProjectionContext",
    "ProjectionRule",
    "SCRATCH_LATEST_SNAPSHOT_RELPATH",
    "SNAPSHOT_ALIASES_FILENAME",
    "create_default_projection_rules",
    "extract_state_version",
    "inject_image_sizes_wh",
    "register_projection_rule_factory",
]
