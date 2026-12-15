"""Scheduled and high-water-mark memory handoffs for Codex Responses.

Domain-neutral Layer 1 engine: all domain-specific extraction, keyframe selection,
boundary classification, liveness inspection, and structured card rendering are
delegated to an injected :class:`MemoryDomainAdapter`.

Each projection starts with the original full input so prefixes remain
deterministic, content-addressed, and KV-cache friendly.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from pi_rua.core.spec import DETERMINISTIC_MEMORY_MODES, MemoryOptions
from pi_rua.core.tool_contracts import ToolMetadata
from pi_rua.runtime.context.history import (
    ContextDecision,
    ContextPolicyRuntime,
    MemoryInputValidationError,
    count_images,
    estimate_tokens,
    register_context_policy,
)
from pi_rua.runtime.context.memory.auxiliary import AuxiliaryWriter
from pi_rua.runtime.context.memory.checkpoints import Checkpoints
from pi_rua.runtime.context.memory.contracts import (
    EpisodeLiveness,
    KeyframeCandidate,
    MemoryDomainAdapter,
    MemoryRenderContext,
    RoundEvidence,
    get_memory_domain_adapter,
)
from pi_rua.runtime.context.memory.evidence import compact, text_from, text_part
from pi_rua.runtime.context.memory.native_pruning import prune_native_prefix
from pi_rua.runtime.context.memory.rounds import History, digest, split_rounds
from pi_rua.runtime.context.memory.writers import facts, notes, summary
from pi_rua.runtime.context.responses_items import ImageHashCache

_ADAPTIVE_HEAD_SCAN_CAP = 8
_EXTREME_ENDGAME_HARD_SUPPRESS_STEPS = 30
_EMERGENCY_TOKEN_MARGIN = 25_000
_EMERGENCY_IMAGE_MARGIN = 16
_MAX_CACHED_THREADS = 32
_MAX_ROUNDS_PER_THREAD = 256


def _non_bool_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


@dataclass
class _ThreadCacheEntry:
    """Thread-safe bounded per-thread memory cache for image hashes, round evidence, and usage."""

    image_hashes: ImageHashCache = field(default_factory=ImageHashCache)
    rounds: OrderedDict[tuple[int, str], RoundEvidence] = field(default_factory=OrderedDict)
    last_usage: tuple[str, int, int] | None = None
    max_rounds: int = _MAX_ROUNDS_PER_THREAD
    lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    def get_round(self, key: tuple[int, str]) -> RoundEvidence | None:
        with self.lock:
            hit = self.rounds.get(key)
            if hit is not None:
                self.rounds.move_to_end(key)
            return hit

    def put_round(self, key: tuple[int, str], evidence: RoundEvidence) -> None:
        with self.lock:
            self.rounds[key] = evidence
            self.rounds.move_to_end(key)
            if len(self.rounds) > self.max_rounds:
                self.rounds.popitem(last=False)


class _ThreadMemoryCache:
    """Thread-safe bounded LRU cache (max 32 threads) preventing cross-episode leaks."""

    def __init__(self, max_threads: int = _MAX_CACHED_THREADS) -> None:
        self._max_threads = max(1, int(max_threads))
        self._lock = Lock()
        self._entries: OrderedDict[str, _ThreadCacheEntry] = OrderedDict()

    def get_entry(self, thread_id: str) -> _ThreadCacheEntry:
        with self._lock:
            entry = self._entries.get(thread_id)
            if entry is None:
                entry = _ThreadCacheEntry()
                self._entries[thread_id] = entry
                if len(self._entries) > self._max_threads:
                    self._entries.popitem(last=False)
            else:
                self._entries.move_to_end(thread_id)
            return entry

    def observe_usage(
        self,
        thread_id: str,
        effective_items: Sequence[Any],
        input_tokens: int,
    ) -> None:
        if isinstance(input_tokens, bool) or not isinstance(input_tokens, int) or input_tokens <= 0:
            return
        items_list = list(effective_items)
        if not items_list:
            return
        prefix_digest = digest(items_list)
        with self._lock:
            entry = self._entries.get(thread_id)
            if entry is None:
                entry = _ThreadCacheEntry()
                self._entries[thread_id] = entry
                if len(self._entries) > self._max_threads:
                    self._entries.popitem(last=False)
            else:
                self._entries.move_to_end(thread_id)
            entry.last_usage = (prefix_digest, len(items_list), int(input_tokens))

    def resolve_usage_tokens(
        self,
        thread_id: str,
        current_items: Sequence[Any],
        est_tokens: int,
    ) -> tuple[int, str]:
        with self._lock:
            entry = self._entries.get(thread_id)
            usage_snap = entry.last_usage if entry is not None else None
        if usage_snap is None:
            return est_tokens, "estimate"
        last_digest, last_len, last_actual = usage_snap
        if (
            last_len > 0
            and len(current_items) >= last_len
            and digest(list(current_items[:last_len])) == last_digest
        ):
            delta_items = list(current_items[last_len:])
            delta_tok = estimate_tokens(delta_items) if delta_items else 0
            return last_actual + delta_tok, "usage_delta"
        return est_tokens, "estimate"

    def thread_count(self) -> int:
        with self._lock:
            return len(self._entries)


def _split_rounds_hwm(items: Sequence[Any]) -> History:
    """Split rounds for high_water_mark without letting continuation nudges unlatch epochs."""
    return split_rounds(items, ignore_continuation_nudges=True)


def _is_valid_epoch_entry(entry: Any, count: int, digests: Sequence[str]) -> bool:
    if not isinstance(entry, dict):
        return False
    cutoff = _non_bool_int(entry.get("cutoff_round"))
    if cutoff is None or not (1 <= cutoff < count) or digests[cutoff - 1] != entry.get("cutoff_digest"):
        return False
    hr = entry.get("head_rounds", 0)
    if not isinstance(hr, int) or isinstance(hr, bool) or hr < 0:
        return False
    if hr == 0:
        return entry.get("head_digest") in (None, "")
    return hr < cutoff and digests[hr - 1] == entry.get("head_digest")


def _build_tail_token_table(
    items: Sequence[Any],
    history: History,
    min_round: int,
) -> dict[int, int]:
    """Precompute tail token estimates for cutoffs r in [max(0, min_round), count]."""
    count = len(history.ends)
    lo = max(0, min_round)
    starts = (history.start, *history.ends)
    trailing = items[history.ends[count - 1] :] if count > 0 else items[history.start :]
    acc = estimate_tokens(trailing) if trailing else 0
    table: dict[int, int] = {count: acc}
    for r in range(count, lo, -1):
        round_slice = items[starts[r - 1] : history.ends[r - 1]]
        if round_slice:
            acc += estimate_tokens(round_slice)
        table[r - 1] = acc
    return table


def _is_emergency_override(
    *,
    at_emergency: bool,
    liveness_env_ended: bool,
    extreme_endgame: bool,
    since_last: int,
    normal_hard_cooldown: int,
) -> bool:
    return bool(
        at_emergency
        and (liveness_env_ended or extreme_endgame or since_last < normal_hard_cooldown)
    )


def _select_cutoff_no_token_cap(
    *,
    cfg: MemoryOptions,
    floor_round: int,
    max_cutoff: int,
    prefix_bound: int,
    since_last: int,
    at_hard: bool,
    at_emergency: bool,
    liveness_env_ended: bool,
    extreme_endgame: bool,
    ensure_prefix: Callable[[int], list[RoundEvidence]],
    find_boundary: Callable[..., tuple[int, str] | None],
) -> tuple[int | None, str | None, str | None, bool]:
    min_cutoff = (floor_round + 4) if floor_round > 0 else min(4, max_cutoff)
    if at_hard:
        normal_hard_cooldown = max(4, cfg.keep_recent)
        min_hard_cooldown = 2 if at_emergency else normal_hard_cooldown
        if since_last >= min_hard_cooldown:
            prefix = ensure_prefix(prefix_bound)
            near_min = max(min_cutoff, max_cutoff - 4) if min_cutoff <= max_cutoff else max_cutoff
            hit = find_boundary(prefix, near_min, max_cutoff)
            emergency_override = _is_emergency_override(
                at_emergency=at_emergency,
                liveness_env_ended=liveness_env_ended,
                extreme_endgame=extreme_endgame,
                since_last=since_last,
                normal_hard_cooldown=normal_hard_cooldown,
            )
            if hit is not None:
                return hit[0], hit[1], None, emergency_override
            return max_cutoff, "hard_limit", None, emergency_override
    elif since_last >= cfg.min_rounds_between_handoffs and min_cutoff <= max_cutoff:
        prefix = ensure_prefix(prefix_bound)
        soft_min = max(min_cutoff, max_cutoff - cfg.keep_recent)
        hit = find_boundary(prefix, soft_min, max_cutoff)
        if hit is not None:
            return hit[0], hit[1], None, False
    return None, None, "awaiting_semantic_boundary", False


def _select_cutoff_within_token_cap(
    *,
    cfg: MemoryOptions,
    floor_round: int,
    max_cutoff: int,
    prefix_bound: int,
    since_last: int,
    at_hard: bool,
    at_emergency: bool,
    liveness_env_ended: bool,
    extreme_endgame: bool,
    tail_tokens: Callable[[int], int],
    ensure_prefix: Callable[[int], list[RoundEvidence]],
    find_boundary: Callable[..., tuple[int, str] | None],
) -> tuple[int | None, str | None, str | None, bool]:
    if max_cutoff <= floor_round:
        return None, None, "below_water_mark", False
    min_cutoff = (floor_round + 4) if floor_round > 0 else min(4, max_cutoff)
    lookback = min(4, cfg.keep_recent)
    if at_hard:
        normal_hard_cooldown = max(4, cfg.keep_recent)
        min_hard_cooldown = 2 if at_emergency else normal_hard_cooldown
        if since_last >= min_hard_cooldown:
            prefix = ensure_prefix(prefix_bound)
            near_min = max(min_cutoff, max_cutoff - 4) if min_cutoff <= max_cutoff else max_cutoff
            lo = max(near_min, floor_round + 1)
            while lo < max_cutoff and tail_tokens(lo) > cfg.keep_recent_max_tokens:
                lo += 1
            hit = find_boundary(prefix, lo, max_cutoff)
            emergency_override = _is_emergency_override(
                at_emergency=at_emergency,
                liveness_env_ended=liveness_env_ended,
                extreme_endgame=extreme_endgame,
                since_last=since_last,
                normal_hard_cooldown=normal_hard_cooldown,
            )
            if hit is not None:
                return hit[0], hit[1], None, emergency_override
            return max_cutoff, "hard_limit", None, emergency_override
    elif since_last >= cfg.min_rounds_between_handoffs and min_cutoff <= max_cutoff:
        prefix = ensure_prefix(prefix_bound)
        lo = max(min_cutoff, floor_round + 1, max_cutoff - lookback)
        while lo < max_cutoff and tail_tokens(lo) > cfg.keep_recent_max_tokens:
            lo += 1
        hit = find_boundary(prefix, lo, max_cutoff)
        if hit is not None:
            return hit[0], hit[1], None, False
    return None, None, "awaiting_semantic_boundary", False


def _select_cutoff_shrunk_tail(
    *,
    cfg: MemoryOptions,
    floor_round: int,
    nom: int,
    hard_hi: int,
    prefix_bound: int,
    since_last: int,
    at_hard: bool,
    at_emergency: bool,
    liveness_env_ended: bool,
    extreme_endgame: bool,
    tail_tokens: Callable[[int], int],
    ensure_prefix: Callable[[int], list[RoundEvidence]],
    find_boundary: Callable[..., tuple[int, str] | None],
) -> tuple[int | None, str | None, str | None, bool]:
    r_star = hard_hi
    for r in range(nom + 1, hard_hi + 1):
        if tail_tokens(r) <= cfg.keep_recent_max_tokens:
            r_star = r
            break
    min_cutoff = (floor_round + 4) if floor_round > 0 else min(4, hard_hi)
    search_lo = max(r_star, min_cutoff)

    if at_hard:
        normal_hard_cooldown = max(4, cfg.keep_recent)
        min_hard_cooldown = 2 if at_emergency else normal_hard_cooldown
        if since_last >= min_hard_cooldown:
            prefix = ensure_prefix(prefix_bound)
            hit = find_boundary(prefix, search_lo, hard_hi, prefer="earliest")
            if hit is None and r_star < search_lo:
                hit = find_boundary(prefix, r_star, min(hard_hi, search_lo - 1), prefer="earliest")
            emergency_override = _is_emergency_override(
                at_emergency=at_emergency,
                liveness_env_ended=liveness_env_ended,
                extreme_endgame=extreme_endgame,
                since_last=since_last,
                normal_hard_cooldown=normal_hard_cooldown,
            )
            if hit is not None:
                return hit[0], hit[1], None, emergency_override
            return r_star, "tail_token_cap", None, emergency_override
    elif since_last >= cfg.min_rounds_between_handoffs and min_cutoff <= hard_hi:
        prefix = ensure_prefix(prefix_bound)
        hit = find_boundary(prefix, search_lo, hard_hi, prefer="earliest")
        if hit is not None:
            return hit[0], hit[1], None, False
        return search_lo, "tail_token_cap", None, False
    return None, None, "awaiting_semantic_boundary", False


def _select_handoff_cutoff(
    *,
    cfg: MemoryOptions,
    items: Sequence[Any],
    history: History,
    floor_round: int,
    since_last: int,
    at_hard: bool,
    at_emergency: bool,
    liveness_env_ended: bool,
    extreme_endgame: bool,
    ensure_prefix: Callable[[int], list[RoundEvidence]],
    find_boundary: Callable[..., tuple[int, str] | None],
) -> tuple[int | None, str | None, str | None, bool]:
    """Select ``(cutoff, boundary_kind, idle_reason, emergency_override)`` for high_water_mark."""
    count = len(history.ends)
    eff_min_keep = (
        min(cfg.min_keep_recent, cfg.keep_recent)
        if cfg.keep_recent_max_tokens > 0
        else cfg.keep_recent
    )
    hard_hi = count - eff_min_keep
    max_cutoff = count - cfg.keep_recent
    prefix_bound = max(max_cutoff, hard_hi)

    if cfg.keep_recent_max_tokens == 0:
        return _select_cutoff_no_token_cap(
            cfg=cfg,
            floor_round=floor_round,
            max_cutoff=max_cutoff,
            prefix_bound=prefix_bound,
            since_last=since_last,
            at_hard=at_hard,
            at_emergency=at_emergency,
            liveness_env_ended=liveness_env_ended,
            extreme_endgame=extreme_endgame,
            ensure_prefix=ensure_prefix,
            find_boundary=find_boundary,
        )

    nom = max(max_cutoff, floor_round)
    tail_table = _build_tail_token_table(items, history, floor_round)

    def tail_tokens(r: int) -> int:
        return tail_table[max(0, r)]

    if tail_tokens(nom) <= cfg.keep_recent_max_tokens:
        return _select_cutoff_within_token_cap(
            cfg=cfg,
            floor_round=floor_round,
            max_cutoff=max_cutoff,
            prefix_bound=prefix_bound,
            since_last=since_last,
            at_hard=at_hard,
            at_emergency=at_emergency,
            liveness_env_ended=liveness_env_ended,
            extreme_endgame=extreme_endgame,
            tail_tokens=tail_tokens,
            ensure_prefix=ensure_prefix,
            find_boundary=find_boundary,
        )
    return _select_cutoff_shrunk_tail(
        cfg=cfg,
        floor_round=floor_round,
        nom=nom,
        hard_hi=hard_hi,
        prefix_bound=prefix_bound,
        since_last=since_last,
        at_hard=at_hard,
        at_emergency=at_emergency,
        liveness_env_ended=liveness_env_ended,
        extreme_endgame=extreme_endgame,
        tail_tokens=tail_tokens,
        ensure_prefix=ensure_prefix,
        find_boundary=find_boundary,
    )


def _format_handoff_header(
    prefix_label: str,
    cutoff: int,
    *,
    epoch: int | None = None,
    head_rounds: int = 0,
) -> str:
    if head_rounds > 0:
        head_span = (
            "round 1 also preserved verbatim above"
            if head_rounds == 1
            else f"rounds 1..{head_rounds} also preserved verbatim above"
        )
        if epoch is not None:
            return (
                f"{prefix_label} through round {cutoff} "
                f"(epoch {epoch}; summary covers rounds 1..{cutoff}, "
                f"{head_span}; "
                "subsequent rounds preserved verbatim below):"
            )
        return (
            f"{prefix_label} through round {cutoff} "
            f"(summary covers rounds 1..{cutoff}, "
            f"{head_span}):"
        )
    if epoch is not None:
        return (
            f"{prefix_label} through round {cutoff} "
            f"(epoch {epoch}, archived rounds 1..{cutoff}; subsequent rounds preserved verbatim below):"
        )
    return f"{prefix_label} through round {cutoff}:"


def _build_interleaved_content(
    header: str,
    checkpoint: Mapping[str, Any],
    selected_frames: Sequence[KeyframeCandidate],
) -> list[dict[str, Any]]:
    raw_segments = checkpoint.get("segments")
    if not isinstance(raw_segments, list):
        raise MemoryInputValidationError("Invalid segments list in interleaved checkpoint")
    content: list[dict[str, Any]] = []
    text_chunks: list[str] = [header]
    seen_indices: set[int] = set()
    for seg in raw_segments:
        if not isinstance(seg, dict):
            raise MemoryInputValidationError("Invalid segment in interleaved checkpoint")
        kind = seg.get("kind")
        if kind == "text":
            chunk = seg.get("text")
            if not isinstance(chunk, str):
                raise MemoryInputValidationError("Invalid text segment in interleaved checkpoint")
            if chunk:
                text_chunks.append(chunk)
        elif kind == "frame":
            idx = seg.get("frame_index")
            if (
                not isinstance(idx, int)
                or isinstance(idx, bool)
                or not (0 <= idx < len(selected_frames))
            ):
                raise MemoryInputValidationError("Invalid frame_index in interleaved checkpoint")
            if idx in seen_indices:
                raise MemoryInputValidationError("Duplicate frame_index in interleaved checkpoint")
            seen_indices.add(idx)
            frame = selected_frames[idx]
            if seg.get("label") != frame.label:
                raise MemoryInputValidationError("Frame label mismatch in interleaved checkpoint")
            caption = seg.get("caption")
            if not isinstance(caption, str) or not caption.strip():
                raise MemoryInputValidationError("Missing or empty frame caption in interleaved checkpoint")
            text_chunks.append(caption)
            content.append(text_part("\n".join(text_chunks)))
            text_chunks = []
            content.append(dict(frame.image_block))
        else:
            raise MemoryInputValidationError(f"Unsupported interleaved segment kind: {kind!r}")
    if len(seen_indices) != len(selected_frames):
        raise MemoryInputValidationError("Missing frame segments in interleaved checkpoint")
    if text_chunks:
        content.append(text_part("\n".join(text_chunks)))
    return content


def _resolve_domain_adapter(
    domain_adapter: MemoryDomainAdapter | str | None,
    runtime: ContextPolicyRuntime | None,
) -> MemoryDomainAdapter:
    if isinstance(domain_adapter, str):
        return get_memory_domain_adapter(domain_adapter)
    if domain_adapter is not None:
        return domain_adapter
    if runtime is not None and runtime.memory_domain_adapter is not None:
        return runtime.memory_domain_adapter
    return get_memory_domain_adapter(None)


@dataclass(frozen=True)
class _ActiveEpochProjection:
    active_epoch: dict[str, Any] | None
    head_rounds: int
    prefix: list[RoundEvidence]
    active_key: str | None
    current_items: list[Any]
    current_req: Any
    est_proj_tokens: int
    proj_tokens: int
    proj_images: int
    token_source: str
    active_kept_ids: tuple[str, ...]
    active_dropped_ids: tuple[str, ...]
    active_extra_opts: dict[str, Any]


@register_context_policy("memory")
class MemoryPolicy:
    name = "memory"
    version = "2.1"

    def __init__(
        self,
        *,
        directory=None,
        auxiliary=None,
        runtime: ContextPolicyRuntime | None = None,
        domain_adapter: MemoryDomainAdapter | str | None = None,
        tool_metadata: Mapping[str, ToolMetadata] | None = None,
        **options,
    ):
        self.settings = MemoryOptions.model_validate(options)
        self.adapter: MemoryDomainAdapter = _resolve_domain_adapter(domain_adapter, runtime)
        self._tool_metadata: dict[str, ToolMetadata] = (
            dict(tool_metadata)
            if tool_metadata is not None
            else (dict(runtime.tool_metadata) if runtime is not None and runtime.tool_metadata else {})
        )
        needs_aux = self.settings.mode not in DETERMINISTIC_MEMORY_MODES
        self._owned_aux_client = None
        if runtime is not None:
            if directory is not None or auxiliary is not None:
                raise ValueError(
                    "Memory options cannot override runtime-managed directory or auxiliary"
                )
            if runtime.trace_dir is None:
                raise ValueError("Memory requires an episode trace directory")
            if needs_aux and runtime.adapter_profile != "passthrough.responses":
                raise ValueError("Memory notes and summary require passthrough.responses")
            directory = Path(runtime.trace_dir) / "memory"
        elif directory is None:
            raise ValueError("Memory requires an episode trace directory")
        self.directory = Path(directory)
        self._scopes_lock = Lock()
        self._scope_locks: dict[str, Lock] = {}
        self._thread_cache = _ThreadMemoryCache(max_threads=_MAX_CACHED_THREADS)
        if auxiliary is None and needs_aux:
            if runtime is None or runtime.aux_client_factory is None:
                raise ValueError("Notes and summary require an auxiliary model client")
            aux_client = runtime.aux_client_factory()
            try:
                auxiliary = AuxiliaryWriter(
                    aux_client,
                    runtime.memory_api_key,
                    self.settings,
                    prompts=self.adapter.auxiliary_prompts,
                )
            except BaseException:
                aux_client.close()
                raise
            self._owned_aux_client = aux_client
        self.auxiliary = auxiliary

    def authorize(self, authorization: str | None):
        authorize_fn = getattr(self.auxiliary, "authorize", None)
        return authorize_fn(authorization) if callable(authorize_fn) else nullcontext()

    def cancel(self) -> None:
        if self._owned_aux_client is not None:
            self._owned_aux_client.cancel()

    def close(self) -> None:
        client, self._owned_aux_client = self._owned_aux_client, None
        if client is not None:
            client.close()

    @property
    def options(self) -> dict[str, Any]:
        return self.settings.model_dump()

    def select(self, request):
        return self._project(request)

    def _extract_prefix(
        self,
        items: Sequence[Any],
        history: History,
        upto: int,
        *,
        thread_id: str,
        existing: Sequence[RoundEvidence] | None = None,
    ) -> list[RoundEvidence]:
        prefix = list(existing) if existing else []
        already = len(prefix)
        if already >= upto:
            return prefix
        entry = self._thread_cache.get_entry(thread_id)
        starts = (history.start, *history.ends)
        for n in range(already + 1, upto + 1):
            round_digest = history.digests[n - 1]
            cache_key = (n, round_digest)
            cached = entry.get_round(cache_key)
            if cached is None:
                round_slice = items[starts[n - 1] : history.ends[n - 1]]
                cached = self.adapter.extract_round(
                    n,
                    round_digest,
                    round_slice,
                    tool_metadata=self._tool_metadata,
                    image_hash_fn=entry.image_hashes.hash_part,
                )
                entry.put_round(cache_key, cached)
            prefix.append(cached)
        return prefix

    def _resolve_head_rounds(
        self,
        items: Sequence[Any],
        history: History,
        *,
        thread_id: str,
    ) -> int:
        cfg = self.settings
        if (cfg.pin_head_until_tool is None and cfg.pin_head_max_rounds <= 0) or not history.ends:
            return 0
        if cfg.pin_head_until_tool is None:
            scan_limit = min(len(history.ends), cfg.pin_head_max_rounds)
        else:
            cap = cfg.pin_head_max_rounds if cfg.pin_head_max_rounds > 0 else _ADAPTIVE_HEAD_SCAN_CAP
            scan_limit = min(len(history.ends), cap)
        candidate_rounds = self._extract_prefix(items, history, scan_limit, thread_id=thread_id)
        prefix_token_counts: list[int] | None = None
        if cfg.pin_head_max_tokens > 0:
            prefix_token_counts = [
                estimate_tokens(items[history.start : history.ends[k - 1]])
                for k in range(1, scan_limit + 1)
            ]
        return self.adapter.resolve_head_round_count(
            candidate_rounds,
            requested_head_rounds=cfg.pin_head_max_rounds,
            pin_head_until_tool=cfg.pin_head_until_tool,
            pin_head_max_tokens=cfg.pin_head_max_tokens,
            prefix_token_counts=prefix_token_counts,
            tool_metadata=self._tool_metadata,
        )

    def observe_response_usage(
        self,
        *,
        thread_id: str,
        effective_items: Sequence[Any],
        input_tokens: int,
    ) -> None:
        self._thread_cache.observe_usage(thread_id, effective_items, input_tokens)

    def _select_keyframe_records(
        self,
        old: Sequence[RoundEvidence],
        *,
        head_rounds: int = 0,
    ) -> tuple[KeyframeCandidate, ...]:
        cfg = self.settings
        use_v2 = bool(
            cfg.preserve_initial_frame
            or cfg.max_keyframes is not None
            or cfg.max_milestone_keyframes > 0
            or head_rounds > 0
        )
        if not use_v2:
            return self.adapter.select_keyframes(
                old,
                legacy=True,
                chronological=(
                    cfg.card_layout == "interleaved_timeline" or cfg.mode == "native_pruning"
                ),
            )
        pinned_keys = (
            {kf.dedup_key for entry in old[:head_rounds] for kf in entry.keyframes}
            if head_rounds > 0
            else frozenset()
        )
        return self.adapter.select_keyframes(
            old,
            max_keyframes=cfg.max_keyframes,
            preserve_initial_frame=cfg.preserve_initial_frame,
            max_milestone_keyframes=cfg.max_milestone_keyframes,
            pinned_frame_keys=pinned_keys,
            legacy=False,
        )

    def _build_handoff_message(
        self,
        cutoff: int,
        checkpoint: Mapping[str, Any],
        images: list[dict[str, Any]] | None = None,
        *,
        selected_frames: Sequence[KeyframeCandidate] = (),
        epoch: int | None = None,
        head_rounds: int = 0,
    ) -> dict[str, Any]:
        header = _format_handoff_header(
            self.adapter.auxiliary_prompts.handoff_header_prefix,
            cutoff,
            epoch=epoch,
            head_rounds=head_rounds,
        )
        if self.settings.card_layout != "interleaved_timeline":
            text_body = checkpoint.get("text")
            if not isinstance(text_body, str):
                raise MemoryInputValidationError("Missing or invalid text in committed memory checkpoint")
            if images is None:
                images = [
                    part
                    for frame in selected_frames
                    for part in (text_part(compact(dict(frame.label))), dict(frame.image_block))
                ]
            return {
                "type": "message",
                "role": "user",
                "content": [text_part(f"{header}\n{text_body}"), *images],
            }
        content = _build_interleaved_content(header, checkpoint, selected_frames)
        return {
            "type": "message",
            "role": "user",
            "content": content,
        }

    def _load_or_build_handoff(
        self,
        store: Checkpoints,
        task: str,
        old: Sequence[RoundEvidence],
        cutoff: int,
        history: History,
        *,
        epoch: int | None = None,
        head_rounds: int = 0,
    ) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
        selected_frames = self._select_keyframe_records(old, head_rounds=head_rounds)
        labels = [dict(frame.label) for frame in selected_frames]
        key = (
            f"handoff-h{head_rounds}-{cutoff}-{history.digests[cutoff - 1]}"
            if head_rounds > 0
            else f"handoff-{cutoff}-{history.digests[cutoff - 1]}"
        )
        checkpoint = store.read(key)
        if checkpoint is None:
            fact_rows = {k: v for entry in old for k, v in entry.facts.items()}
            checkpoint = self._handoff(
                store,
                key,
                task,
                old,
                fact_rows,
                cutoff,
                labels,
                history,
                head_rounds=head_rounds,
                selected_frames=selected_frames,
            )
        if not isinstance(checkpoint, dict) or checkpoint.get("frames") != labels:
            raise MemoryInputValidationError("Keyframes changed for committed memory checkpoint")
        if self.settings.mode == "native_pruning":
            if (
                checkpoint.get("mode") != "native_pruning"
                or _non_bool_int(checkpoint.get("head_rounds")) != head_rounds
            ):
                raise MemoryInputValidationError(
                    "Invalid native_pruning metadata in committed memory checkpoint"
                )
            return key, checkpoint, None
        if self.settings.card_layout == "interleaved_timeline":
            if (
                checkpoint.get("layout") != "interleaved_timeline"
                or not isinstance(checkpoint.get("segments"), list)
            ):
                raise MemoryInputValidationError(
                    "Invalid interleaved layout in committed memory checkpoint"
                )
        message = self._build_handoff_message(
            cutoff,
            checkpoint,
            selected_frames=selected_frames,
            epoch=epoch,
            head_rounds=head_rounds,
        )
        return key, checkpoint, message

    def _assemble_projection(
        self,
        items: Sequence[Any],
        indexes: tuple[str, ...],
        history: History,
        *,
        cutoff: int,
        head_rounds: int,
        checkpoint: Mapping[str, Any],
        message: dict[str, Any] | None,
        thread_id: str,
        epoch: int | None = None,
    ) -> tuple[list[Any], tuple[str, ...], tuple[str, ...], dict[str, Any]]:
        end = history.ends[cutoff - 1]
        if self.settings.mode == "native_pruning":
            entry = self._thread_cache.get_entry(thread_id)
            res = prune_native_prefix(
                items,
                history,
                cutoff=cutoff,
                head_rounds=head_rounds,
                kept_labels=checkpoint["frames"],
                epoch=epoch,
                image_hash_cache=entry.image_hashes,
            )
            projected_items = [
                *items[: history.start],
                *res.pruned_items,
                res.checkpoint_message,
                *items[end:],
            ]
            kept_ids = (
                indexes[: history.start]
                + tuple(indexes[i] for i in res.kept_indices)
                + indexes[end:]
            )
            dropped_ids = tuple(indexes[i] for i in res.dropped_indices)
            extra_opts: dict[str, Any] = {
                "handoff_item_index": history.start + len(res.pruned_items),
                "omitted_images": res.images_omitted,
                "retained_in_place_images": (
                    res.head_images_retained + res.keyframe_images_retained
                ),
            }
            if head_rounds > 0:
                extra_opts["head_rounds"] = head_rounds
                extra_opts["head_prefix_end"] = history.start + res.pruned_head_len
            return projected_items, kept_ids, dropped_ids, extra_opts
        head_end = history.ends[head_rounds - 1] if head_rounds > 0 else history.start
        projected_items = [*items[:head_end], message, *items[end:]]
        kept_ids = indexes[:head_end] + indexes[end:]
        dropped_ids = indexes[head_end:end]
        extra_opts = (
            {"head_rounds": head_rounds, "handoff_item_index": head_end}
            if head_rounds > 0
            else {}
        )
        return projected_items, kept_ids, dropped_ids, extra_opts

    def _find_semantic_boundary(
        self,
        prefix: Sequence[RoundEvidence],
        min_cutoff: int,
        max_cutoff: int,
        *,
        prefer: Literal["latest", "earliest"] = "latest",
    ) -> tuple[int, str] | None:
        if min_cutoff > max_cutoff:
            return None
        priority = self.adapter.boundary_priority
        if not priority:
            return None
        if prefer == "earliest":
            priority_set = set(priority)
            for r in range(min_cutoff, max_cutoff + 1):
                kind = prefix[r - 1].boundary_kind
                if kind in priority_set:
                    return r, str(kind)
            return None
        for kind in priority:
            for r in range(max_cutoff, min_cutoff - 1, -1):
                if prefix[r - 1].boundary_kind == kind:
                    return r, kind
        return None

    def _project(self, request):
        if request.wire_format != "responses":
            raise MemoryInputValidationError("Memory requires Responses history")
        items = request.items
        indexes = tuple(f"item_{i:04d}" for i in range(len(items)))
        before = estimate_tokens(request.body)
        decision: dict[str, Any] = {
            "policy": self.name,
            "version": self.version,
            "estimated_tokens_before": before,
        }

        def unchanged(reason: str, extra_options: dict[str, Any] | None = None) -> ContextDecision:
            opts = {**self.options, **extra_options} if extra_options else self.options
            return ContextDecision(
                request=request,
                truncated=False,
                estimated_tokens_after=before,
                kept_item_ids=indexes,
                reason=reason,
                options=opts,
                **decision,
            )

        if request.preserve_history:
            return unchanged("native_compaction")
        if request.body.get("previous_response_id"):
            raise MemoryInputValidationError("Memory requires a self-contained Responses history")
        cfg = self.settings
        history = (
            _split_rounds_hwm(items)
            if cfg.trigger_policy == "high_water_mark"
            else split_rounds(items)
        )
        count = len(history.ends)
        if not count:
            return unchanged("before_handoff")

        if cfg.trigger_policy == "high_water_mark":
            return self._project_high_water_mark(
                request, items, indexes, before, decision, history, unchanged
            )
        return self._project_fixed_round(
            request, items, indexes, decision, history, unchanged
        )

    def _scope_for(self, request, items: Sequence[Any], history: History) -> str:
        return digest((self.version, self.adapter.name, self.options, request.thread_id, items[: history.start]))

    def _scope_lock(self, scope: str) -> Lock:
        with self._scopes_lock:
            return self._scope_locks.setdefault(scope, Lock())

    def _project_fixed_round(self, request, items, indexes, decision, history, unchanged):
        cfg = self.settings
        count = len(history.ends)
        if count < cfg.first_round and cfg.mode != "notes":
            return unchanged("before_handoff")
        scope = self._scope_for(request, items, history)
        store = Checkpoints(self.directory / scope)
        task = "\n".join(text_from(i) for i in items[: history.start] if i.get("role") == "user")
        cutoff = 0
        if count >= cfg.first_round:
            elapsed = count - cfg.first_round
            cutoff = cfg.first_round + (elapsed // cfg.interval) * cfg.interval - cfg.keep_recent
        needed = count if cfg.mode == "notes" else cutoff
        prefix = self._extract_prefix(items, history, needed, thread_id=request.thread_id)
        with self._scope_lock(scope):
            if cfg.mode == "notes":
                self._update_notes(store, task, prefix, history.digests)
            if count < cfg.first_round:
                return unchanged("collecting_notes")
            old = prefix[:cutoff]
            key, checkpoint, message = self._load_or_build_handoff(
                store, task, old, cutoff, history
            )
        projected_items, kept_ids, dropped_ids, extra_opts = self._assemble_projection(
            items,
            indexes,
            history,
            cutoff=cutoff,
            head_rounds=0,
            checkpoint=checkpoint,
            message=message,
            thread_id=request.thread_id,
            epoch=None,
        )
        effective = request.with_items(projected_items)
        return ContextDecision(
            request=effective,
            truncated=True,
            estimated_tokens_after=estimate_tokens(effective.body),
            kept_item_ids=kept_ids,
            dropped_item_ids=dropped_ids,
            reason="memory_handoff",
            options={
                **self.options,
                "round": count,
                "cutoff": cutoff,
                "scope": scope,
                "segment_start_item": history.start,
                "checkpoint": key,
                **extra_opts,
            },
            **decision,
        )

    def _evaluate_active_epoch(
        self,
        *,
        request,
        items: Sequence[Any],
        indexes: tuple[str, ...],
        before: int,
        history: History,
        store: Checkpoints,
        task: str,
        valid_epochs: Sequence[dict[str, Any]],
    ) -> _ActiveEpochProjection:
        active_epoch = valid_epochs[-1] if valid_epochs else None
        head_rounds = active_epoch.get("head_rounds", 0) if active_epoch is not None else 0
        prefix: list[RoundEvidence] = []
        active_key: str | None = None
        active_kept_ids = indexes
        active_dropped_ids: tuple[str, ...] = ()
        active_extra_opts: dict[str, Any] = {}

        if active_epoch is not None:
            active_cutoff = active_epoch["cutoff_round"]
            prefix = self._extract_prefix(
                items, history, active_cutoff, thread_id=request.thread_id
            )
            active_key, active_ckpt, active_msg = self._load_or_build_handoff(
                store,
                task,
                prefix,
                active_cutoff,
                history,
                epoch=active_epoch["epoch"],
                head_rounds=head_rounds,
            )
            (
                current_items,
                active_kept_ids,
                active_dropped_ids,
                active_extra_opts,
            ) = self._assemble_projection(
                items,
                indexes,
                history,
                cutoff=active_cutoff,
                head_rounds=head_rounds,
                checkpoint=active_ckpt,
                message=active_msg,
                thread_id=request.thread_id,
                epoch=active_epoch["epoch"],
            )
            current_req = request.with_items(current_items)
            est_proj_tokens = estimate_tokens(current_req.body)
            proj_images = count_images(current_items)
        else:
            current_items = list(items)
            current_req = request
            est_proj_tokens = before
            proj_images = count_images(items)

        proj_tokens, token_source = self._thread_cache.resolve_usage_tokens(
            request.thread_id, current_items, est_proj_tokens
        )
        return _ActiveEpochProjection(
            active_epoch=active_epoch,
            head_rounds=head_rounds,
            prefix=prefix,
            active_key=active_key,
            current_items=current_items,
            current_req=current_req,
            est_proj_tokens=est_proj_tokens,
            proj_tokens=proj_tokens,
            proj_images=proj_images,
            token_source=token_source,
            active_kept_ids=active_kept_ids,
            active_dropped_ids=active_dropped_ids,
            active_extra_opts=active_extra_opts,
        )

    def _reuse_active_or_unchanged(
        self,
        *,
        idle_reason: str,
        active: _ActiveEpochProjection,
        items: Sequence[Any],
        history: History,
        scope: str,
        decision: dict[str, Any],
        unchanged: Callable[[str, dict[str, Any] | None], ContextDecision],
    ) -> ContextDecision:
        count = len(history.ends)
        if active.active_epoch is None:
            return unchanged(
                idle_reason,
                {
                    "round": count,
                    "epoch": 0,
                    "projected_tokens_before": active.proj_tokens,
                    "projected_images_before": active.proj_images,
                    "token_source": active.token_source,
                },
            )
        ep = active.active_epoch
        trig_items = _non_bool_int(ep.get("triggered_item_count"))
        same_trigger_round = (
            _non_bool_int(ep.get("triggered_at_round")) == count
            and (trig_items is None or trig_items == len(items))
        )
        opt_tokens_before = (
            ep.get("projected_tokens_before", active.proj_tokens)
            if same_trigger_round
            else active.proj_tokens
        )
        opt_images_before = (
            ep.get("projected_images_before", active.proj_images)
            if same_trigger_round
            else active.proj_images
        )
        opt_token_source = (
            (ep.get("token_source") or active.token_source)
            if same_trigger_round
            else active.token_source
        )
        opt_tokens_after = active.est_proj_tokens if same_trigger_round else active.proj_tokens
        active_opts: dict[str, Any] = {
            **self.options,
            "round": count,
            "cutoff": ep["cutoff_round"],
            "scope": scope,
            "segment_start_item": history.start,
            "checkpoint": active.active_key,
            "epoch": ep["epoch"],
            "boundary_kind": ep["boundary_kind"],
            "projected_tokens_before": opt_tokens_before,
            "projected_images_before": opt_images_before,
            "projected_images_after": active.proj_images,
            "token_source": opt_token_source,
            **active.active_extra_opts,
        }
        if same_trigger_round and ep.get("emergency_override"):
            active_opts["emergency_override"] = True
        if not same_trigger_round and idle_reason in (
            "endgame_handoff_suppressed",
            "terminal_handoff_suppressed",
        ):
            active_opts["handoff_suppressed"] = idle_reason
        if self.settings.keep_recent_max_tokens > 0:
            active_tail_start = history.ends[ep["cutoff_round"] - 1]
            active_opts["tail_tokens_after"] = (
                estimate_tokens(items[active_tail_start:])
                if active_tail_start < len(items)
                else 0
            )
        return ContextDecision(
            request=active.current_req,
            truncated=True,
            estimated_tokens_after=opt_tokens_after,
            kept_item_ids=active.active_kept_ids,
            dropped_item_ids=active.active_dropped_ids,
            reason="memory_handoff",
            options=active_opts,
            **decision,
        )

    def _check_endgame_suppression(
        self,
        liveness: EpisodeLiveness,
        *,
        at_hard: bool,
        at_emergency: bool,
    ) -> tuple[str | None, bool]:
        if liveness.phase == "finalized":
            return "terminal_handoff_suppressed", False
        if liveness.phase == "env_ended" and not at_emergency:
            return "terminal_handoff_suppressed", False
        cfg = self.settings
        if liveness.phase != "active" or (
            cfg.min_remaining_steps_for_handoff <= 0
            and cfg.min_remaining_ratio_for_handoff <= 0.0
        ):
            return None, False
        remaining_steps, total_steps = liveness.remaining_steps, liveness.total_steps
        if remaining_steps is None:
            return None, False
        in_endgame = (
            cfg.min_remaining_steps_for_handoff > 0
            and remaining_steps < cfg.min_remaining_steps_for_handoff
        ) or (
            cfg.min_remaining_ratio_for_handoff > 0.0
            and total_steps is not None
            and total_steps > 0
            and (remaining_steps / total_steps) < cfg.min_remaining_ratio_for_handoff
        )
        extreme_endgame = in_endgame and remaining_steps <= _EXTREME_ENDGAME_HARD_SUPPRESS_STEPS
        if in_endgame and not at_emergency and (not at_hard or extreme_endgame):
            return "endgame_handoff_suppressed", extreme_endgame
        return None, extreme_endgame

    def _project_high_water_mark(self, request, items, indexes, before, decision, history, unchanged):
        cfg = self.settings
        count = len(history.ends)
        scope = self._scope_for(request, items, history)
        store = Checkpoints(self.directory / scope)
        task = "\n".join(text_from(i) for i in items[: history.start] if i.get("role") == "user")

        with self._scope_lock(scope):
            schedule = store.read("epoch_schedule") or {"epochs": []}
            raw_epochs = schedule.get("epochs") if isinstance(schedule, dict) else []
            valid_epochs = [
                e for e in (raw_epochs or []) if _is_valid_epoch_entry(e, count, history.digests)
            ]
            active = self._evaluate_active_epoch(
                request=request,
                items=items,
                indexes=indexes,
                before=before,
                history=history,
                store=store,
                task=task,
                valid_epochs=valid_epochs,
            )

            def reuse(idle_reason: str) -> ContextDecision:
                return self._reuse_active_or_unchanged(
                    idle_reason=idle_reason,
                    active=active,
                    items=items,
                    history=history,
                    scope=scope,
                    decision=decision,
                    unchanged=unchanged,
                )

            below_soft = active.proj_tokens < cfg.soft_input_tokens and active.proj_images < cfg.soft_images
            at_hard = active.proj_tokens >= cfg.hard_input_tokens or active.proj_images >= cfg.hard_images
            emergency_tokens = cfg.hard_input_tokens + min(
                _EMERGENCY_TOKEN_MARGIN, max(2_000, cfg.hard_input_tokens // 8)
            )
            emergency_images = cfg.hard_images + min(
                _EMERGENCY_IMAGE_MARGIN, max(4, cfg.hard_images // 8)
            )
            at_emergency = active.proj_tokens >= emergency_tokens or active.proj_images >= emergency_images
            prev_cutoff = active.active_epoch["cutoff_round"] if active.active_epoch is not None else 0
            since_last = count - (
                active.active_epoch["triggered_at_round"] if active.active_epoch is not None else 0
            )
            eff_min_keep = (
                min(cfg.min_keep_recent, cfg.keep_recent)
                if cfg.keep_recent_max_tokens > 0
                else cfg.keep_recent
            )
            hard_hi = count - eff_min_keep

            if (
                below_soft
                or count <= eff_min_keep
                or (active.active_epoch is None and cfg.pin_head_max_rounds > 0 and count < cfg.pin_head_max_rounds)
            ):
                return reuse("below_water_mark")

            head_rounds = (
                self._resolve_head_rounds(items, history, thread_id=request.thread_id)
                if active.active_epoch is None
                else active.head_rounds
            )
            floor_round = max(prev_cutoff, head_rounds)
            if hard_hi <= floor_round:
                return reuse("below_water_mark")

            liveness = self.adapter.inspect_liveness(
                active.prefix,
                raw_items=items,
                segment_start=history.start,
                tool_metadata=self._tool_metadata,
            )
            suppress_reason, extreme_endgame = self._check_endgame_suppression(
                liveness, at_hard=at_hard, at_emergency=at_emergency
            )
            if suppress_reason is not None:
                return reuse(suppress_reason)

            prefix = list(active.prefix)

            def ensure_prefix(upto: int) -> list[RoundEvidence]:
                nonlocal prefix
                prefix = self._extract_prefix(
                    items, history, upto, thread_id=request.thread_id, existing=prefix
                )
                return prefix

            new_cutoff, boundary_kind, idle_reason, emergency_override = _select_handoff_cutoff(
                cfg=cfg,
                items=items,
                history=history,
                floor_round=floor_round,
                since_last=since_last,
                at_hard=at_hard,
                at_emergency=at_emergency,
                liveness_env_ended=(liveness.phase == "env_ended"),
                extreme_endgame=extreme_endgame,
                ensure_prefix=ensure_prefix,
                find_boundary=self._find_semantic_boundary,
            )
            if new_cutoff is None:
                return reuse(idle_reason or "awaiting_semantic_boundary")

            new_epoch_num = (active.active_epoch["epoch"] + 1) if active.active_epoch is not None else 1
            new_key, new_ckpt, new_msg = self._load_or_build_handoff(
                store,
                task,
                prefix[:new_cutoff],
                new_cutoff,
                history,
                epoch=new_epoch_num,
                head_rounds=head_rounds,
            )
            projected_items, kept_ids, dropped_ids, extra_opts = self._assemble_projection(
                items,
                indexes,
                history,
                cutoff=new_cutoff,
                head_rounds=head_rounds,
                checkpoint=new_ckpt,
                message=new_msg,
                thread_id=request.thread_id,
                epoch=new_epoch_num,
            )
            new_entry: dict[str, Any] = {
                "epoch": new_epoch_num,
                "triggered_at_round": count,
                "triggered_item_count": len(items),
                "cutoff_round": new_cutoff,
                "cutoff_digest": history.digests[new_cutoff - 1],
                "boundary_kind": boundary_kind,
                "projected_tokens_before": active.proj_tokens,
                "projected_images_before": active.proj_images,
                "token_source": active.token_source,
            }
            if head_rounds > 0:
                new_entry["head_rounds"] = head_rounds
                new_entry["head_digest"] = history.digests[head_rounds - 1]
            if emergency_override:
                new_entry["emergency_override"] = True
            store.save("epoch_schedule", {"epochs": [*valid_epochs, new_entry]})

        effective = request.with_items(projected_items)
        after_tokens = estimate_tokens(effective.body)
        new_opts: dict[str, Any] = {
            **self.options,
            "round": count,
            "cutoff": new_cutoff,
            "scope": scope,
            "segment_start_item": history.start,
            "checkpoint": new_key,
            "epoch": new_epoch_num,
            "boundary_kind": boundary_kind,
            "projected_tokens_before": active.proj_tokens,
            "projected_images_before": active.proj_images,
            "projected_images_after": count_images(effective.items),
            "token_source": active.token_source,
            **extra_opts,
        }
        if emergency_override:
            new_opts["emergency_override"] = True
        if cfg.keep_recent_max_tokens > 0:
            new_tail_start = history.ends[new_cutoff - 1]
            new_opts["tail_tokens_after"] = (
                estimate_tokens(items[new_tail_start:])
                if new_tail_start < len(items)
                else 0
            )
        return ContextDecision(
            request=effective,
            truncated=True,
            estimated_tokens_after=after_tokens,
            kept_item_ids=kept_ids,
            dropped_item_ids=dropped_ids,
            reason="memory_handoff",
            options=new_opts,
            **decision,
        )

    def _require_auxiliary(self) -> Any:
        if self.auxiliary is None:
            raise MemoryInputValidationError(
                f"Memory mode {self.settings.mode!r} requires an auxiliary client"
            )
        return self.auxiliary

    def _update_notes(
        self,
        store: Checkpoints,
        task: str,
        prefix: Sequence[RoundEvidence],
        hashes: Sequence[str],
    ) -> None:
        auxiliary = self._require_auxiliary()
        prior: list[dict[str, Any]] = []
        delta: list[RoundEvidence] = []
        known: dict[str, Any] = {}
        lineage: list[str] = []
        notes_prompt = self.adapter.auxiliary_prompts.notes_prompt
        for n, entry in enumerate(prefix, 1):
            delta.append(entry)
            known.update(entry.facts)
            if n % self.settings.note_interval and not entry.refresh:
                continue
            key = f"note-at-{n}-{hashes[n - 1]}"
            version = store.read(key)
            if version is None:
                prior_facts = {row["id"]: known[row["id"]] for row in prior}
                visible_ids = set(prior_facts)
                visible_ids.update(k for block in delta for k in block.facts)
                version = notes.update(
                    prior,
                    delta,
                    prior_facts=prior_facts,
                    generate=auxiliary.generate,
                    prompt=notes_prompt,
                    task=task,
                    facts=tuple(sorted(visible_ids)),
                    store=store,
                    through=n,
                )
                version.update(
                    from_round=n - len(delta) + 1,
                    exchange_ids=[*lineage, version["exchange_id"]],
                )
                store.save(key, version)
            prior, delta, lineage = version["entries"], [], version["exchange_ids"]

    def _handoff(
        self,
        store: Checkpoints,
        key: str,
        task: str,
        prefix: Sequence[RoundEvidence],
        rows: Mapping[str, Any],
        cutoff: int,
        labels: list[dict[str, Any]],
        history: History,
        *,
        head_rounds: int = 0,
        selected_frames: Sequence[KeyframeCandidate] = (),
    ) -> dict[str, Any]:
        exchange_ids: list[str] = []
        segments: list[dict[str, Any]] | None = None
        if self.settings.mode == "facts":
            text = facts.render(rows)
            cited = list(rows)
        elif self.settings.mode == "structured_facts":
            skip_notes = frozenset(range(1, head_rounds + 1)) if head_rounds > 0 else frozenset()
            render_res = self.adapter.render_structured_facts(
                MemoryRenderContext(
                    prefix_rounds=tuple(prefix),
                    selected_keyframes=tuple(selected_frames),
                    card_layout=self.settings.card_layout,
                    skip_note_rounds=skip_notes,
                    tool_metadata=self._tool_metadata,
                )
            )
            text = render_res.plain_text
            cited = list(render_res.cited_evidence_ids)
            if self.settings.card_layout == "interleaved_timeline":
                segments = [seg.to_checkpoint_dict() for seg in render_res.segments]
        elif self.settings.mode == "native_pruning":
            value: dict[str, Any] = {
                "mode": "native_pruning",
                "through_round": cutoff,
                "source_hash": history.digests[cutoff - 1],
                "head_rounds": head_rounds,
                "text": "",
                "frames": labels,
                "evidence_ids": sorted({lbl["id"] for lbl in labels}),
                "exchange_ids": [],
            }
            store.save(key, value)
            return value
        else:
            if self.settings.mode == "notes":
                version = store.read(f"note-at-{cutoff}-{history.digests[cutoff - 1]}")
                if not isinstance(version, dict):
                    raise MemoryInputValidationError(f"Missing notes memory version for cutoff {cutoff}")
            else:
                version = summary.summarize(
                    prefix,
                    generate=self._require_auxiliary().generate,
                    prompt=self.adapter.auxiliary_prompts.summary_prompt,
                    task=task,
                    facts=rows,
                    store=store,
                    through=cutoff,
                )
            if version.get("through_round") != cutoff:
                raise MemoryInputValidationError("Wrong memory version for cutoff")
            entries = version["entries"]
            cited = list(dict.fromkeys(entry["id"] for entry in entries))
            text = (
                compact(entries)
                + "\nCited tool facts:\n"
                + facts.render({k: rows[k] for k in cited})
            )
            exchange_ids = version.get("exchange_ids", [version["exchange_id"]])
        value = {
            "through_round": cutoff,
            "source_hash": history.digests[cutoff - 1],
            "text": text,
            "frames": labels,
            "evidence_ids": cited,
            "exchange_ids": exchange_ids,
        }
        if segments is not None:
            value["layout"] = "interleaved_timeline"
            value["segments"] = segments
        store.save(key, value)
        return value


__all__ = [
    "EpisodeLiveness",
    "MemoryPolicy",
    "_ThreadMemoryCache",
    "_split_rounds_hwm",
]
