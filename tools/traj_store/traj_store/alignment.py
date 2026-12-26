"""Three-tier deterministic wire-to-internal tool call alignment (P0-2)."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from traj_store.models import AlignmentRecord, AlignmentSummary


def strip_tool_namespace(name: str) -> str:
    """Normalize namespaced MCP tool names (e.g. mcp__pi_rua__move, mcp__uni_robot_agent__move -> move)."""
    if not name:
        return ""
    if "__" in name:
        return name.rsplit("__", 1)[-1]
    return name


def resolve_snapshot_aliases(
    value: Any,
    alias_to_snapshot: dict[str, str],
) -> Any:
    """Recursively replace short snapshot aliases (e.g. 's1') with 64-char SHA256s in args."""
    if not alias_to_snapshot:
        return value
    if isinstance(value, dict):
        resolved: dict[str, Any] = {}
        for key, item in value.items():
            if key in {"snapshot_id", "requested_snapshot_id", "target_snapshot_id"} and isinstance(item, str):
                resolved[key] = alias_to_snapshot.get(item, item)
            elif key == "snapshot_ids" and isinstance(item, list):
                resolved[key] = [
                    alias_to_snapshot.get(x, x) if isinstance(x, str) else x for x in item
                ]
            else:
                resolved[key] = resolve_snapshot_aliases(item, alias_to_snapshot)
        return resolved
    if isinstance(value, list):
        return [resolve_snapshot_aliases(item, alias_to_snapshot) for item in value]
    return value


def _normalize_numeric(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _normalize_numeric(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_numeric(v) for v in value]
    return value


def _canonical_args(value: Any) -> str:
    return json.dumps(_normalize_numeric(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class WireToolCallSpec:
    wire_call_id: str
    function_name: str
    arguments: dict[str, Any]
    resolved_arguments: dict[str, Any]
    output_image_sha256s: tuple[str, ...] = ()
    output_snapshot_ids: tuple[str, ...] = ()
    has_wire_output: bool = True


@dataclass(frozen=True)
class InternalToolResultSpec:
    internal_call_id: str
    tool_name: str
    arguments: dict[str, Any] | None
    success: bool | None
    output: Any
    images: list[dict[str, Any]] = field(default_factory=list)
    image_sha256s: tuple[str | None, ...] = ()
    snapshot_id: str | None = None
    execution_id: str | None = None
    duration_s: float | None = None
    physics_step_range: tuple[int, int] | None = None
    physics_steps: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    subtask_index: int | None = None
    event_seq: int | None = None

    @property
    def valid_image_sha256s(self) -> tuple[str, ...]:
        return tuple(s for s in self.image_sha256s if s is not None)


@dataclass(frozen=True)
class AlignmentOutcome:
    records_by_wire_id: dict[str, AlignmentRecord]
    matched_results_by_wire_id: dict[str, InternalToolResultSpec]
    summary: AlignmentSummary


def _base_call_id(call_id: str) -> str:
    """Strip pipe-suffixed Responses item ID (`call_1|fc_1` -> `call_1`)."""
    if "|" in call_id:
        head = call_id.split("|", 1)[0].strip()
        if head:
            return head
    return call_id


def _build_pipe_indexes(
    results_by_id: dict[str, list[InternalToolResultSpec]],
    bridge: dict[str, set[str]],
) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    results_by_base: dict[str, list[str]] = {}
    for cid in results_by_id:
        if "|" in cid:
            results_by_base.setdefault(_base_call_id(cid), []).append(cid)
    for cids in results_by_base.values():
        cids.sort()

    bridge_by_base: dict[str, set[str]] = {}
    for key, targets in bridge.items():
        if "|" in key:
            bridge_by_base.setdefault(_base_call_id(key), set()).update(targets)
    return results_by_base, bridge_by_base


def _lookup_bridged_ids(
    wid: str,
    bridge: dict[str, set[str]],
    bridge_by_base: dict[str, set[str]],
) -> list[str]:
    exact = sorted(cid for cid in bridge.get(wid, set()) if cid)
    if exact:
        return exact
    base = _base_call_id(wid)
    if base != wid:
        from_bare = sorted(cid for cid in bridge.get(base, set()) if cid)
        if from_bare:
            return from_bare
    return sorted(cid for cid in bridge_by_base.get(base, set()) if cid)


def _lookup_direct_internal_ids(
    wid: str,
    results_by_id: dict[str, list[InternalToolResultSpec]],
    results_by_base: dict[str, list[str]],
) -> list[str]:
    if wid in results_by_id:
        return [wid]
    base = _base_call_id(wid)
    if base != wid and base in results_by_id:
        return [base]
    return list(results_by_base.get(base, []))


def _align_tier1_ids(
    wire_calls: list[WireToolCallSpec],
    results_by_id: dict[str, list[InternalToolResultSpec]],
    duplicate_internal_ids: set[str],
    bridge: dict[str, set[str]],
) -> tuple[
    dict[str, AlignmentRecord],
    dict[str, InternalToolResultSpec],
    set[str],
    list[WireToolCallSpec],
]:
    """Tier 1: Exact explicit_id_bridge or direct_same_id matching."""
    records: dict[str, AlignmentRecord] = {}
    matched_results: dict[str, InternalToolResultSpec] = {}
    claimed_internal_ids: set[str] = set(duplicate_internal_ids)
    tier2_pending: list[WireToolCallSpec] = []
    tier1_claims: dict[str, list[str]] = {}
    tier1_provisional: dict[str, tuple[str, AlignmentRecord]] = {}
    results_by_base, bridge_by_base = _build_pipe_indexes(results_by_id, bridge)

    for wc in wire_calls:
        wid = wc.wire_call_id
        raw_bridged = _lookup_bridged_ids(wid, bridge, bridge_by_base)
        if raw_bridged:
            # Explicit bridge exists: NEVER fall through to Tier 2!
            if len(raw_bridged) > 1:
                claimed_internal_ids.update(raw_bridged)
                records[wid] = AlignmentRecord(
                    wire_call_id=wid,
                    status="ambiguous",
                    method="explicit_id_bridge",
                    internal_call_id=None,
                    candidate_internal_call_ids=raw_bridged,
                    evidence={"reason": "multiple_transport_call_ids", "candidates": raw_bridged},
                )
            else:
                cid = raw_bridged[0]
                if cid in duplicate_internal_ids:
                    records[wid] = AlignmentRecord(
                        wire_call_id=wid,
                        status="ambiguous",
                        method="explicit_id_bridge",
                        internal_call_id=None,
                        candidate_internal_call_ids=[cid],
                        evidence={"reason": "duplicate_internal_call_id", "transport_call_id": cid},
                    )
                elif cid not in results_by_id:
                    records[wid] = AlignmentRecord(
                        wire_call_id=wid,
                        status="unmatched",
                        method="explicit_id_bridge",
                        internal_call_id=None,
                        candidate_internal_call_ids=[],
                        evidence={"reason": "bridged_internal_result_missing", "transport_call_id": cid},
                    )
                else:
                    tier1_claims.setdefault(cid, []).append(wid)
                    tier1_provisional[wid] = (
                        cid,
                        AlignmentRecord(
                            wire_call_id=wid,
                            status="matched",
                            method="explicit_id_bridge",
                            internal_call_id=cid,
                            candidate_internal_call_ids=[cid],
                            evidence={"transport_call_id": cid},
                        ),
                    )
            continue

        direct_cands = _lookup_direct_internal_ids(wid, results_by_id, results_by_base)
        if len(direct_cands) > 1:
            claimed_internal_ids.update(direct_cands)
            records[wid] = AlignmentRecord(
                wire_call_id=wid,
                status="ambiguous",
                method="direct_same_id",
                internal_call_id=None,
                candidate_internal_call_ids=direct_cands,
                evidence={"reason": "multiple_canonical_call_ids", "candidates": direct_cands},
            )
        elif len(direct_cands) == 1:
            matched_cid = direct_cands[0]
            if matched_cid in duplicate_internal_ids:
                records[wid] = AlignmentRecord(
                    wire_call_id=wid,
                    status="ambiguous",
                    method="direct_same_id",
                    internal_call_id=None,
                    candidate_internal_call_ids=[matched_cid],
                    evidence={"reason": "duplicate_internal_call_id", "same_call_id": matched_cid},
                )
            else:
                tier1_claims.setdefault(matched_cid, []).append(wid)
                tier1_provisional[wid] = (
                    matched_cid,
                    AlignmentRecord(
                        wire_call_id=wid,
                        status="matched",
                        method="direct_same_id",
                        internal_call_id=matched_cid,
                        candidate_internal_call_ids=[matched_cid],
                        evidence={"same_call_id": matched_cid},
                    ),
                )
        else:
            tier2_pending.append(wc)

    # Reserve ALL Tier 1 claimed or contested internal IDs so Tier 2 can NEVER steal them.
    for wid, (cid, rec) in tier1_provisional.items():
        claimed_internal_ids.add(cid)
        claimants = tier1_claims.get(cid, [])
        if len(claimants) == 1:
            records[wid] = rec
            matched_results[wid] = results_by_id[cid][0]
        else:
            records[wid] = AlignmentRecord(
                wire_call_id=wid,
                status="ambiguous",
                method=rec.method,
                internal_call_id=None,
                candidate_internal_call_ids=[cid],
                evidence={"reason": "shared_internal_call_id", "competing_wire_ids": sorted(claimants)},
            )

    return records, matched_results, claimed_internal_ids, tier2_pending


def _find_content_anchor_candidates(
    wc: WireToolCallSpec,
    unclaimed_results: list[InternalToolResultSpec],
    aliases: dict[str, str],
) -> tuple[list[InternalToolResultSpec], dict[str, Any]]:
    norm_wire_name = strip_tool_namespace(wc.function_name)
    wire_img_counter = Counter(wc.output_image_sha256s)
    wire_snaps = {aliases.get(s, s) for s in wc.output_snapshot_ids if s}
    wire_arg_snap = wc.resolved_arguments.get("snapshot_id")
    wire_canon_args = _canonical_args(wc.resolved_arguments)

    pool = [
        res for res in unclaimed_results if strip_tool_namespace(res.tool_name) == norm_wire_name
    ]
    evidence: dict[str, Any] = {"normalized_tool_name": norm_wire_name}

    if wire_img_counter:
        pool = [res for res in pool if Counter(res.valid_image_sha256s) == wire_img_counter]
        evidence["image_sha256s"] = sorted(wire_img_counter.keys())

    if wire_snaps:
        pool = [res for res in pool if res.snapshot_id and res.snapshot_id in wire_snaps]
        evidence["output_snapshot_ids"] = sorted(wire_snaps)

    args_matched: list[InternalToolResultSpec] = []
    for res in pool:
        if res.arguments is None:
            if wire_img_counter or wire_snaps:
                args_matched.append(res)
        else:
            res_resolved_args = resolve_snapshot_aliases(res.arguments, aliases)
            if _canonical_args(res_resolved_args) == wire_canon_args:
                args_matched.append(res)
    if wire_arg_snap:
        evidence["arg_snapshot_id"] = wire_arg_snap

    return args_matched, evidence


def _align_tier2_content_anchors(
    tier2_pending: list[WireToolCallSpec],
    unclaimed_results: list[InternalToolResultSpec],
    aliases: dict[str, str],
) -> tuple[dict[str, AlignmentRecord], dict[str, InternalToolResultSpec]]:
    """Tier 2: Unique content-anchor matching without positional fallback."""
    records: dict[str, AlignmentRecord] = {}
    matched_results: dict[str, InternalToolResultSpec] = {}
    tier2_candidates: dict[str, tuple[list[InternalToolResultSpec], dict[str, Any]]] = {}

    for wc in tier2_pending:
        if not wc.has_wire_output:
            records[wc.wire_call_id] = AlignmentRecord(
                wire_call_id=wc.wire_call_id,
                status="unmatched",
                method="none",
                internal_call_id=None,
                candidate_internal_call_ids=[],
                evidence={
                    "normalized_tool_name": strip_tool_namespace(wc.function_name),
                    "reason": "orphan_wire_call_without_output",
                },
            )
            continue
        tier2_candidates[wc.wire_call_id] = _find_content_anchor_candidates(
            wc, unclaimed_results, aliases
        )

    # Track only results that could match. Calls with multiple candidates still compete for them.
    tier2_claims: dict[str, list[str]] = {
        cands[0].internal_call_id: [] for cands, _ in tier2_candidates.values() if len(cands) == 1
    }
    for wid, (cands, _ev) in tier2_candidates.items():
        for candidate in cands:
            if candidate.internal_call_id in tier2_claims:
                tier2_claims[candidate.internal_call_id].append(wid)

    for wid, (cands, ev) in tier2_candidates.items():
        cand_ids = [c.internal_call_id for c in cands]
        if len(cands) == 0:
            records[wid] = AlignmentRecord(
                wire_call_id=wid,
                status="unmatched",
                method="none",
                internal_call_id=None,
                candidate_internal_call_ids=[],
                evidence={**ev, "reason": "no_matching_internal_result"},
            )
        elif len(cands) > 1:
            records[wid] = AlignmentRecord(
                wire_call_id=wid,
                status="ambiguous",
                method="content_anchor",
                internal_call_id=None,
                candidate_internal_call_ids=cand_ids,
                evidence={**ev, "reason": "multiple_content_anchor_candidates"},
            )
        else:
            cid = cand_ids[0]
            claimants = tier2_claims[cid]
            if len(claimants) == 1:
                records[wid] = AlignmentRecord(
                    wire_call_id=wid,
                    status="matched",
                    method="content_anchor",
                    internal_call_id=cid,
                    candidate_internal_call_ids=[cid],
                    evidence=ev,
                )
                matched_results[wid] = cands[0]
            else:
                records[wid] = AlignmentRecord(
                    wire_call_id=wid,
                    status="ambiguous",
                    method="content_anchor",
                    internal_call_id=None,
                    candidate_internal_call_ids=[cid],
                    evidence={
                        **ev,
                        "reason": "competing_wire_calls_for_same_candidate",
                        "competing_wire_ids": sorted(set(claimants)),
                    },
                )

    return records, matched_results


def align_tool_calls(
    wire_calls: list[WireToolCallSpec],
    internal_results: list[InternalToolResultSpec],
    *,
    activity_bridge: dict[str, set[str]] | None = None,
    alias_to_snapshot: dict[str, str] | None = None,
) -> AlignmentOutcome:
    """Deterministically align wire tool calls to internal ToolResult records (P0-2).

    Tier 1:
      - `explicit_id_bridge`: AgentActivity.item_id / tool_calls[*].call_id -> transport_call_id.
        If an explicit bridge entry exists for wire_call_id, it NEVER falls through to Tier 2.
      - `direct_same_id`: Wire call_id == internal ToolResult.call_id (e.g. Claude Code).
    Tier 2 (only when Tier 1 has no ID link and wire call has a recorded wire output):
      - `content_anchor`: tool_name + resolved snapshot_id / output image sha256s / normalized args.
        Marked `matched` ONLY when candidate set has len == 1 and no other wire call competes for
        the same internal result.
    Never falls back silently to positional/order matching: >1 candidates -> `ambiguous`,
    0 candidates -> `unmatched`, and ambiguous/unmatched records NEVER populate `matched_results_by_wire_id`.
    """
    aliases = alias_to_snapshot or {}
    bridge = activity_bridge or {}

    results_by_id: dict[str, list[InternalToolResultSpec]] = {}
    for res in internal_results:
        if res.internal_call_id:
            results_by_id.setdefault(res.internal_call_id, []).append(res)
    duplicate_internal_ids = {cid for cid, items in results_by_id.items() if len(items) > 1}

    records, matched_results, claimed_internal_ids, tier2_pending = _align_tier1_ids(
        wire_calls, results_by_id, duplicate_internal_ids, bridge
    )

    unclaimed_results = [
        res for res in internal_results if res.internal_call_id not in claimed_internal_ids
    ]
    t2_records, t2_matched = _align_tier2_content_anchors(
        tier2_pending, unclaimed_results, aliases
    )
    records.update(t2_records)
    matched_results.update(t2_matched)

    summary = AlignmentSummary(
        matched=sum(1 for r in records.values() if r.status == "matched"),
        ambiguous=sum(1 for r in records.values() if r.status == "ambiguous"),
        unmatched=sum(1 for r in records.values() if r.status == "unmatched"),
    )
    return AlignmentOutcome(
        records_by_wire_id=records,
        matched_results_by_wire_id=matched_results,
        summary=summary,
    )
