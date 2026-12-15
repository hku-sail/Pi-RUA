"""Offline self-consistent store verifier + optional source work_dir reconciliation (§6.2 / §8 Phase 3)."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq

from traj_store.atif_io import (
    load_atif_directory_bundle,
    verify_atif_directory,
)
from traj_store.config import (
    make_episode_file_key,
    make_episode_key,
    read_store_config,
)
from traj_store.models import (
    DepthObservation,
    ExchangeRecord,
    ImageObservation,
    MediaBlob,
    compute_episode_content_sha256,
    reconstruct_exchange_context,
    validate_atif_dict,
)
from traj_store.raw_writer import (
    RAW_MANIFEST_FILENAME,
    _hash_file,
    _scan_session_tree,
    verify_raw_dir,
)
from traj_store.saver import discover_run_sessions, read_save_report
from traj_store.storage.parquet_store import (
    CorruptedParquetError,
    TrajectoryReader,
    resolve_safe_data_relpath,
)
from traj_store.storage.schema import EPISODE_SCALAR_COLUMNS


@dataclass(frozen=True)
class VerifyReport:
    store_root: Path
    ok: bool
    checked_raw_episodes: int = 0
    checked_parquet_episodes: int = 0
    checked_atif_dir_episodes: int = 0
    checked_videos: int = 0
    source_run_checked: bool = False
    reconciliation: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_root": str(self.store_root),
            "ok": self.ok,
            "checked_raw_episodes": self.checked_raw_episodes,
            "checked_parquet_episodes": self.checked_parquet_episodes,
            "checked_atif_dir_episodes": self.checked_atif_dir_episodes,
            "checked_videos": self.checked_videos,
            "source_run_checked": self.source_run_checked,
            "reconciliation": self.reconciliation,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _is_safe_store_relpath(relpath: str) -> bool:
    if not relpath or relpath.startswith("/") or "\\" in relpath:
        return False
    posix = PurePosixPath(relpath)
    return (
        not posix.is_absolute()
        and posix.as_posix() == relpath
        and all(part not in {"", ".", ".."} for part in posix.parts)
    )


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_parquet_leaf_codecs(parquet_path: Path) -> list[str]:
    """Verify leaf codecs across ALL row groups in parquet_path."""
    errs: list[str] = []
    try:
        with pq.ParquetFile(parquet_path) as pf:
            for rg_idx in range(pf.num_row_groups):
                rg = pf.metadata.row_group(rg_idx)
                for idx in range(rg.num_columns):
                    col = rg.column(idx)
                    path = col.path_in_schema
                    if path.startswith("media_blobs.") and path.endswith(".data"):
                        if col.compression != "UNCOMPRESSED":
                            errs.append(
                                f"{parquet_path.name} rg[{rg_idx}]: expected UNCOMPRESSED for {path}, "
                                f"got {col.compression}"
                            )
                    elif col.compression != "ZSTD":
                        errs.append(
                            f"{parquet_path.name} rg[{rg_idx}]: expected ZSTD for {path}, "
                            f"got {col.compression}"
                        )
    except Exception as exc:
        errs.append(f"Failed inspecting codecs for {parquet_path}: {exc}")
    return errs


def _collect_all_image_source_paths(content: Any) -> list[str]:
    out: list[str] = []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                src = part.get("source")
                if isinstance(src, dict) and isinstance(src.get("path"), str):
                    out.append(src["path"])
    return out


def _check_step_monotonicity(
    episode_key: str,
    steps: list[Any],
) -> tuple[set[int], list[str]]:
    """Validate step_id uniqueness and monotonic order."""
    errs: list[str] = []
    step_ids: set[int] = set()
    prev_sid = 0
    for step in steps:
        if not isinstance(step, dict) or "step_id" not in step:
            continue
        sid = int(step["step_id"])
        if sid <= prev_sid:
            errs.append(f"{episode_key}: non-monotonic step_id={sid} after {prev_sid}")
        step_ids.add(sid)
        prev_sid = sid
    return step_ids, errs


def _check_media_ref_closure(
    episode_key: str,
    steps: list[Any],
    content_versions: dict[str, Any],
    media_blobs: list[Any],
    image_observations: list[Any],
    *,
    scalars: dict[str, Any] | None,
    check_media_uri_only: bool,
) -> list[str]:
    """Validate MediaBlob hashes/sizes, ImageObservation refs, scalar counts, and step media URIs."""
    errs: list[str] = []
    blobs_by_id: dict[str, Any] = {}
    for blob in media_blobs:
        if blob.blob_id in blobs_by_id:
            errs.append(f"{episode_key}: duplicate blob_id={blob.blob_id}")
            continue
        blobs_by_id[blob.blob_id] = blob
        actual_sha = hashlib.sha256(blob.data).hexdigest()
        if actual_sha != blob.sha256:
            errs.append(
                f"{episode_key}: MediaBlob {blob.blob_id} sha256 mismatch "
                f"(declared={blob.sha256}, actual={actual_sha})"
            )
        if len(blob.data) != blob.size_bytes:
            errs.append(
                f"{episode_key}: MediaBlob {blob.blob_id} size mismatch "
                f"(declared={blob.size_bytes}, actual={len(blob.data)})"
            )

    if scalars is not None:
        n_blobs = scalars.get("num_media_blobs")
        if n_blobs is not None and int(n_blobs) != len(media_blobs):
            errs.append(
                f"{episode_key}: num_media_blobs scalar ({n_blobs}) != actual ({len(media_blobs)})"
            )
        n_obs = scalars.get("num_image_observations")
        if n_obs is not None and int(n_obs) != len(image_observations):
            errs.append(
                f"{episode_key}: num_image_observations scalar ({n_obs}) != actual ({len(image_observations)})"
            )

    obs_ids: set[str] = set()
    for obs in image_observations:
        if obs.obs_id in obs_ids:
            errs.append(f"{episode_key}: duplicate obs_id={obs.obs_id}")
        obs_ids.add(obs.obs_id)
        if obs.blob_id not in blobs_by_id:
            errs.append(
                f"{episode_key}: ImageObservation {obs.obs_id} references missing blob_id={obs.blob_id}"
            )
    for obs in image_observations:
        if obs.parent_obs_id is not None and obs.parent_obs_id not in obs_ids:
            errs.append(
                f"{episode_key}: ImageObservation {obs.obs_id} references missing parent_obs_id={obs.parent_obs_id}"
            )

    referenced_paths: list[str] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        referenced_paths.extend(_collect_all_image_source_paths(step.get("message")))
        obs_dict = step.get("observation")
        if isinstance(obs_dict, dict):
            for res in obs_dict.get("results") or []:
                if isinstance(res, dict):
                    referenced_paths.extend(_collect_all_image_source_paths(res.get("content")))
    for vmap in content_versions.values():
        if isinstance(vmap, dict):
            for val in vmap.values():
                referenced_paths.extend(_collect_all_image_source_paths(val))

    for path in referenced_paths:
        if path.startswith("media://"):
            bid = path[len("media://") :]
            if bid not in blobs_by_id:
                errs.append(f"{episode_key}: trajectory references missing media://{bid}")
        elif check_media_uri_only:
            errs.append(
                f"{episode_key}: non-media:// image path found inside Parquet trajectory: {path!r}"
            )

    return errs


def _check_exchange_coverage(
    episode_key: str,
    trajectory: dict[str, Any],
    traj_extra: dict[str, Any],
    content_versions: dict[str, Any],
    exchanges: list[Any],
    image_observations: list[Any],
    step_ids: set[int],
) -> list[str]:
    """Validate ExchangeRecord step coverage, context reconstruction, and optional legacy extra parity."""
    errs: list[str] = []
    # Parquet columns are primary; if legacy trajectory.extra.{exchanges, image_observations} are embedded,
    # maintain backward-compatible parity validation.
    legacy_exchanges = traj_extra.get("exchanges")
    if isinstance(legacy_exchanges, list) and len(legacy_exchanges) != len(exchanges):
        errs.append(
            f"{episode_key}: trajectory.extra.exchanges len ({len(legacy_exchanges)}) "
            f"!= exchanges column len ({len(exchanges)})"
        )
    legacy_obs = traj_extra.get("image_observations")
    if isinstance(legacy_obs, list) and len(legacy_obs) != len(image_observations):
        errs.append(
            f"{episode_key}: trajectory.extra.image_observations len ({len(legacy_obs)}) "
            f"!= image_observations column len ({len(image_observations)})"
        )

    for ex in exchanges:
        if ex.output_step_id is not None and int(ex.output_step_id) not in step_ids:
            errs.append(
                f"{episode_key}: ExchangeRecord {ex.exchange_id} references missing output_step_id={ex.output_step_id}"
            )
        try:
            reconstruct_exchange_context(trajectory, ex, content_versions)
        except Exception as exc:
            errs.append(
                f"{episode_key}: ExchangeRecord {getattr(ex, 'exchange_id', '?')} "
                f"context reconstruction failed: {exc}"
            )
    return errs


def _check_episode_internal_closure(
    episode_key: str,
    trajectory: dict[str, Any],
    exchanges: list[Any],
    media_blobs: list[Any],
    image_observations: list[Any],
    *,
    scalars: dict[str, Any] | None = None,
    check_media_uri_only: bool = True,
) -> list[str]:
    try:
        validate_atif_dict(trajectory)
    except Exception as exc:
        return [f"{episode_key}: ATIF-v1.8 validation failed: {exc}"]

    steps = trajectory.get("steps") or []
    raw_extra = trajectory.get("extra")
    traj_extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
    raw_cv = traj_extra.get("content_versions")
    content_versions: dict[str, Any] = raw_cv if isinstance(raw_cv, dict) else {}

    step_ids, errs = _check_step_monotonicity(episode_key, steps)
    errs.extend(
        _check_media_ref_closure(
            episode_key,
            steps,
            content_versions,
            media_blobs,
            image_observations,
            scalars=scalars,
            check_media_uri_only=check_media_uri_only,
        )
    )
    errs.extend(
        _check_exchange_coverage(
            episode_key,
            trajectory,
            traj_extra,
            content_versions,
            exchanges,
            image_observations,
            step_ids,
        )
    )
    return errs


def _reconcile_raw_with_source_session(
    raw_dir: Path,
    source_session_dir: Path,
    episode_key: str,
) -> list[str]:
    """Compare archived raw_manifest.json file SHA256s against actual source session files (§6.2)."""
    errs: list[str] = []
    manifest_p = raw_dir / RAW_MANIFEST_FILENAME
    if not manifest_p.is_file():
        return [f"{episode_key}: raw_manifest.json missing in {raw_dir}"]
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{episode_key}: failed to read raw_manifest.json: {exc}"]

    archived_by_rel = {
        str(f["relpath"]): (int(f["size_bytes"]), str(f["sha256"]))
        for f in (manifest.get("files") or [])
        if isinstance(f, dict) and isinstance(f.get("relpath"), str)
    }

    src_files, _empty_dirs, _dangling, _special = _scan_session_tree(source_session_dir)
    src_rels: set[str] = set()
    for relpath, src_path in src_files:
        src_rels.add(relpath)
        if relpath not in archived_by_rel:
            errs.append(f"{episode_key}: source file missing from raw archive: {relpath}")
            continue
        arch_size, arch_sha = archived_by_rel[relpath]
        src_sha, src_size = _hash_file(src_path)
        if src_size != arch_size or src_sha != arch_sha:
            errs.append(
                f"{episode_key}: raw file mismatch vs source for {relpath} "
                f"(source={src_sha[:12]}/{src_size}B, raw={arch_sha[:12]}/{arch_size}B)"
            )
    for rel in sorted(set(archived_by_rel.keys()) - src_rels):
        errs.append(f"{episode_key}: raw archive has extra file not in source session: {rel}")
    return errs


@dataclass
class _StoreLayout:
    store_cfg: dict[str, Any] | None
    has_parquet_files: bool
    has_atif_dir: bool
    has_raw_dir: bool
    cur_ptr: Path
    atif_base: Path
    raw_base: Path


def _verify_store_config(root: Path) -> tuple[_StoreLayout, list[str]]:
    """Phase 1: Validate store_config.json and physical container layout."""
    errors: list[str] = []
    store_cfg: dict[str, Any] | None = None
    try:
        store_cfg = read_store_config(root)
    except Exception as exc:
        errors.append(f"Invalid store_config.json: {exc}")

    data_dir = root / "data"
    cur_ptr = data_dir / "CURRENT"
    has_parquet_files = (
        cur_ptr.exists()
        or cur_ptr.is_symlink()
        or (
            data_dir.is_dir()
            and any(
                (data_dir / sub).is_dir() and any((data_dir / sub).iterdir())
                for sub in ("shards", "_staging", "manifests")
            )
        )
    )
    atif_base = root / "atif"
    has_atif_dir = atif_base.is_dir() and not atif_base.is_symlink() and any(
        (p.is_dir() or p.is_symlink()) and not p.name.startswith(".") for p in atif_base.iterdir()
    )
    raw_base = root / "raw"
    has_raw_dir = raw_base.is_dir() and not raw_base.is_symlink() and any(
        (p.is_dir() or p.is_symlink()) and not p.name.startswith(".") for p in raw_base.iterdir()
    )

    for name, path in (("atif/", atif_base), ("raw/", raw_base), ("data/", data_dir)):
        if path.is_symlink():
            errors.append(f"{name} must not be a symlink")

    if has_parquet_files and has_atif_dir:
        errors.append("Store contains both Parquet (data/) and directory (atif/) containers")

    if store_cfg is not None:
        cfg_outputs = set(store_cfg.get("outputs") or [])
        cfg_container = store_cfg.get("atif_container")
        if "atif" in cfg_outputs:
            if cfg_container == "parquet" and not (cur_ptr.is_file() and not cur_ptr.is_symlink()):
                errors.append(
                    "store_config.json declares atif_container='parquet' but data/CURRENT is missing or invalid"
                )
            if cfg_container == "directory" and not has_atif_dir:
                errors.append("store_config.json declares atif_container='directory' but atif/ has no episodes")
        if "raw" in cfg_outputs and not has_raw_dir:
            errors.append("store_config.json declares outputs containing 'raw' but raw/ has no episodes")
    elif not has_parquet_files and not has_atif_dir and not has_raw_dir:
        errors.append(f"Store {root} is empty or uninitialized (no store_config.json, data/, atif/, or raw/)")

    layout = _StoreLayout(
        store_cfg=store_cfg,
        has_parquet_files=has_parquet_files,
        has_atif_dir=has_atif_dir,
        has_raw_dir=has_raw_dir,
        cur_ptr=cur_ptr,
        atif_base=atif_base,
        raw_base=raw_base,
    )
    return layout, errors


def _verify_raw_layer(raw_base: Path) -> tuple[int, set[str], dict[str, Path], list[str]]:
    """Phase 2: Verify every episode directory under raw/."""
    errors: list[str] = []
    checked_raw = 0
    raw_episode_keys: set[str] = set()
    raw_dir_by_key: dict[str, Path] = {}
    if not raw_base.is_dir() or raw_base.is_symlink():
        return checked_raw, raw_episode_keys, raw_dir_by_key, errors

    for entry in sorted(raw_base.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_symlink():
            errors.append(f"raw/{entry.name}: symlink forbidden in raw/")
            continue
        if not entry.is_dir():
            continue
        ok, raw_errs = verify_raw_dir(entry)
        checked_raw += 1
        if not ok:
            errors.extend(f"raw/{entry.name}: {e}" for e in raw_errs)
            continue
        try:
            m = json.loads((entry / RAW_MANIFEST_FILENAME).read_text(encoding="utf-8"))
            if isinstance(m.get("episode_key"), str):
                raw_episode_keys.add(m["episode_key"])
                raw_dir_by_key[m["episode_key"]] = entry
        except (OSError, ValueError):
            pass

    return checked_raw, raw_episode_keys, raw_dir_by_key, errors


def _verify_parquet_row(
    manifest_row: dict[str, Any],
    py_row: dict[str, Any],
) -> tuple[dict[str, int | None], list[str]]:
    """Validate one Parquet row decoded from its Row Group against manifest & internal closure."""
    ep_key = str(manifest_row["episode_key"])
    expected_rev = int(manifest_row["revision"])
    errors: list[str] = []

    if py_row.get("episode_key") != ep_key or int(py_row.get("revision", -1)) != expected_rev:
        errors.append(
            f"{ep_key}: Parquet row key/revision mismatch "
            f"(got key={py_row.get('episode_key')!r}, rev={py_row.get('revision')!r})"
        )
        return {}, errors

    scalars = {col: py_row[col] for col in EPISODE_SCALAR_COLUMNS}
    trajectory = json.loads(py_row["trajectory_json"])
    exchanges = [ExchangeRecord.model_validate(item) for item in json.loads(py_row["exchanges_json"])]
    observations = [ImageObservation.model_validate(item) for item in py_row["image_observations"]]
    media_blobs = [MediaBlob.model_validate(item) for item in py_row["media_blobs"]]
    depth_obs = [DepthObservation.model_validate(item) for item in py_row["depth_observations"]]
    extra = json.loads(py_row["extra_json"])

    errors.extend(
        _check_episode_internal_closure(
            ep_key,
            trajectory,
            exchanges,
            media_blobs,
            observations,
            scalars=scalars,
            check_media_uri_only=True,
        )
    )

    manifest_sha = str(manifest_row["episode_content_sha256"])
    row_sha = str(scalars.get("episode_content_sha256") or "")
    recomputed_sha = compute_episode_content_sha256(
        trajectory=trajectory,
        exchanges=exchanges,
        media_blobs=media_blobs,
        image_observations=observations,
        depth_observations=depth_obs,
        extra=extra,
    )
    if manifest_sha != row_sha:
        errors.append(
            f"{ep_key}: manifest episode_content_sha256 ({manifest_sha[:12]}) "
            f"!= Parquet row ({row_sha[:12]})"
        )
    if recomputed_sha != row_sha:
        errors.append(
            f"{ep_key}: episode_content_sha256 tampered or corrupt "
            f"(declared={row_sha[:12]}, recomputed={recomputed_sha[:12]})"
        )

    usage = {
        "total_tokens": scalars.get("total_tokens"),
        "input_tokens": scalars.get("cumulative_input_tokens"),
        "output_tokens": scalars.get("output_tokens"),
        "cached_tokens": scalars.get("cached_tokens"),
        "reasoning_tokens": scalars.get("reasoning_tokens"),
        "http_attempts": scalars.get("billing_http_attempts"),
    }
    return usage, errors


def _verify_parquet_grouped(
    root: Path,
    layout: _StoreLayout,
) -> tuple[int, set[str], dict[str, dict[str, int | None]], list[str]]:
    """Phase 3: Verify Parquet store reading each (data_relpath, row_group_index) ONCE."""
    errors: list[str] = []
    checked_parquet = 0
    parquet_episode_keys: set[str] = set()
    per_episode_usage: dict[str, dict[str, int | None]] = {}

    if not layout.has_parquet_files:
        return checked_parquet, parquet_episode_keys, per_episode_usage, errors
    if not layout.cur_ptr.is_file() or layout.cur_ptr.is_symlink():
        errors.append("data/ contains Parquet files but data/CURRENT is missing or invalid")
        return checked_parquet, parquet_episode_keys, per_episode_usage, errors

    try:
        with TrajectoryReader(root) as reader:
            manifest_rows = reader.list_episodes()
    except Exception as exc:
        errors.append(f"Parquet store verification failed: {exc}")
        return checked_parquet, parquet_episode_keys, per_episode_usage, errors

    grouped: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in manifest_rows:
        parquet_episode_keys.add(str(row["episode_key"]))
        grouped[str(row["data_relpath"])][int(row["row_group_index"])].append(row)

    data_dir = root / "data"
    for relpath in sorted(grouped):
        try:
            data_path = resolve_safe_data_relpath(data_dir, relpath)
        except CorruptedParquetError as exc:
            errors.append(f"Unsafe or symlinked Parquet path {relpath!r}: {exc}")
            continue
        if not data_path.is_file():
            errors.append(f"Referenced Parquet file missing: {data_path}")
            continue
        errors.extend(_check_parquet_leaf_codecs(data_path))
        try:
            with pq.ParquetFile(data_path) as pf:
                for rg_idx in sorted(grouped[relpath]):
                    if rg_idx < 0 or rg_idx >= pf.num_row_groups:
                        errors.append(
                            f"Out-of-bounds row_group_index={rg_idx} in {data_path} "
                            f"(num_row_groups={pf.num_row_groups})"
                        )
                        continue
                    rg_rows = pf.read_row_group(rg_idx).to_pylist()
                    for m_row in grouped[relpath][rg_idx]:
                        ep_key = str(m_row["episode_key"])
                        row_i = int(m_row["row_in_group"])
                        if row_i < 0 or row_i >= len(rg_rows):
                            errors.append(
                                f"{ep_key}: out-of-bounds row_in_group={row_i} in {relpath} rg={rg_idx}"
                            )
                            continue
                        checked_parquet += 1
                        usage, row_errs = _verify_parquet_row(m_row, rg_rows[row_i])
                        errors.extend(row_errs)
                        if usage:
                            per_episode_usage[ep_key] = usage
        except Exception as exc:
            errors.append(f"Parquet store verification failed for {relpath}: {exc}")

    return checked_parquet, parquet_episode_keys, per_episode_usage, errors


def _verify_atif_layer(
    atif_base: Path,
) -> tuple[int, set[str], dict[str, dict[str, int | None]], list[str]]:
    """Phase 4: Verify ATIF directory container under atif/."""
    errors: list[str] = []
    checked_atif_dir = 0
    atif_dir_episode_keys: set[str] = set()
    per_episode_usage: dict[str, dict[str, int | None]] = {}

    if not atif_base.is_dir() or atif_base.is_symlink():
        return checked_atif_dir, atif_dir_episode_keys, per_episode_usage, errors

    for ep_dir in sorted(atif_base.iterdir()):
        if ep_dir.name.startswith("."):
            continue
        if ep_dir.is_symlink():
            errors.append(f"atif/{ep_dir.name}: symlink forbidden in atif/")
            continue
        if not ep_dir.is_dir():
            continue
        ok, d_errs = verify_atif_directory(ep_dir)
        checked_atif_dir += 1
        if not ok:
            errors.extend(f"atif/{ep_dir.name}: {e}" for e in d_errs)
            continue
        try:
            bundle = load_atif_directory_bundle(ep_dir, include_media=True)
            atif_dir_episode_keys.add(bundle.episode_key)
            errors.extend(
                _check_episode_internal_closure(
                    bundle.episode_key,
                    bundle.trajectory,
                    bundle.exchanges,
                    bundle.media_blobs or [],
                    bundle.image_observations,
                    scalars=None,
                    check_media_uri_only=True,
                )
            )
            raw_fm = bundle.trajectory.get("final_metrics")
            fm: dict[str, Any] = raw_fm if isinstance(raw_fm, dict) else {}
            raw_fm_ex = fm.get("extra")
            fm_ex: dict[str, Any] = raw_fm_ex if isinstance(raw_fm_ex, dict) else {}
            per_episode_usage[bundle.episode_key] = {
                "total_tokens": fm_ex.get("total_tokens") if _is_int_not_bool(fm_ex.get("total_tokens")) else None,
                "input_tokens": fm.get("total_prompt_tokens") if _is_int_not_bool(fm.get("total_prompt_tokens")) else None,
                "output_tokens": fm.get("total_completion_tokens") if _is_int_not_bool(fm.get("total_completion_tokens")) else None,
                "cached_tokens": fm.get("total_cached_tokens") if _is_int_not_bool(fm.get("total_cached_tokens")) else None,
                "reasoning_tokens": fm_ex.get("total_reasoning_tokens") if _is_int_not_bool(fm_ex.get("total_reasoning_tokens")) else None,
                "http_attempts": fm_ex.get("billing_attempts_total") if _is_int_not_bool(fm_ex.get("billing_attempts_total")) else None,
            }
        except Exception as exc:
            errors.append(f"atif/{ep_dir.name}: load failed: {exc}")

    return checked_atif_dir, atif_dir_episode_keys, per_episode_usage, errors


def _verify_save_report_output(
    root: Path,
    resolved_root: Path,
    ep_key: str,
    kind: str,
    out_st: dict[str, Any],
    *,
    has_parquet_files: bool,
    parquet_episode_keys: set[str],
    raw_episode_keys: set[str],
    atif_dir_episode_keys: set[str],
) -> list[str]:
    errors: list[str] = []
    status_val = out_st.get("status")
    if status_val in {"failed", "pending"}:
        errors.append(
            f"{ep_key}: save_report.json reports {kind} status={status_val!r} "
            f"(error={out_st.get('error')!r})"
        )
        return errors
    if status_val not in {"complete", "partial"} or not isinstance(out_st.get("path"), str):
        return errors

    rel = out_st["path"]
    if not _is_safe_store_relpath(rel):
        errors.append(f"{ep_key}: unsafe save_report {kind} path: {rel!r}")
    elif kind == "atif" and (rel.startswith("data/") or has_parquet_files):
        if ep_key not in parquet_episode_keys:
            errors.append(
                f"{ep_key}: save_report.json reports atif={status_val!r} but episode "
                f"is missing from committed Parquet manifest"
            )
    else:
        target_p = root / rel
        if target_p.is_symlink() or not target_p.exists():
            errors.append(f"{ep_key}: save_report {kind} path missing or symlinked: {rel!r}")
        elif not target_p.resolve().is_relative_to(resolved_root):
            errors.append(f"{ep_key}: save_report {kind} path escapes store_root: {rel!r}")
        elif kind == "raw" and ep_key not in raw_episode_keys:
            errors.append(f"{ep_key}: save_report raw episode missing from verified raw/")
        elif kind == "atif" and ep_key not in atif_dir_episode_keys:
            errors.append(f"{ep_key}: save_report atif episode missing from verified atif/")
    return errors


def _verify_save_report(
    root: Path,
    resolved_root: Path,
    *,
    has_parquet_files: bool,
    parquet_episode_keys: set[str],
    raw_episode_keys: set[str],
    atif_dir_episode_keys: set[str],
) -> tuple[int, list[str]]:
    """Phase 5: Verify save_report.json outputs (raw, atif, video) with path confinement."""
    errors: list[str] = []
    checked_videos = 0
    try:
        save_report = read_save_report(root)
    except Exception as exc:
        return checked_videos, [f"Failed to read save_report.json: {exc}"]

    if not isinstance(save_report, dict):
        return checked_videos, errors

    episodes = save_report.get("episodes")
    if not isinstance(episodes, dict):
        return checked_videos, errors

    for ep_key, ep_rec in episodes.items():
        if not isinstance(ep_rec, dict):
            continue
        outs = ep_rec.get("outputs")
        if not isinstance(outs, dict):
            continue
        for kind in ("raw", "atif"):
            out_st = outs.get(kind)
            if isinstance(out_st, dict):
                errors.extend(
                    _verify_save_report_output(
                        root,
                        resolved_root,
                        str(ep_key),
                        kind,
                        out_st,
                        has_parquet_files=has_parquet_files,
                        parquet_episode_keys=parquet_episode_keys,
                        raw_episode_keys=raw_episode_keys,
                        atif_dir_episode_keys=atif_dir_episode_keys,
                    )
                )

        vid = outs.get("video")
        if isinstance(vid, dict) and vid.get("status") == "complete" and vid.get("path"):
            rel = str(vid["path"])
            checked_videos += 1
            if not _is_safe_store_relpath(rel):
                errors.append(f"{ep_key}: unsafe video path in save_report.json: {rel!r}")
                continue
            vpath = root / rel
            if vpath.is_symlink() or not vpath.is_file():
                errors.append(f"{ep_key}: video missing or symlinked at {rel}")
            elif not vpath.resolve().is_relative_to(resolved_root):
                errors.append(f"{ep_key}: video path escapes store_root: {rel}")
            elif vid.get("sha256") and _sha256_file(vpath) != vid["sha256"]:
                errors.append(f"{ep_key}: video SHA256 mismatch at {rel}")

    return checked_videos, errors


def _reconcile_source_tokens(
    summary_path: Path,
    expected_keys: set[str],
    per_episode_usage: dict[str, dict[str, int | None]],
) -> tuple[dict[str, Any], list[str], list[str]]:
    reconciliation_patch: dict[str, Any] = {}
    errors: list[str] = []
    warnings: list[str] = []

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        usage = summary.get("usage") if isinstance(summary, dict) else None
    except (OSError, ValueError) as exc:
        usage = None
        warnings.append(f"Failed to parse {summary_path}: {exc}")

    fields = (
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "http_attempts",
    )
    scoped_sums: dict[str, int | None] = {}
    for field_name in fields:
        vals: list[int] = []
        for k in expected_keys:
            ep_u = per_episode_usage.get(k)
            if ep_u is None:
                continue
            raw_v = ep_u.get(field_name)
            if raw_v is not None:
                vals.append(int(raw_v))
        scoped_sums[field_name] = sum(vals) if vals else None
    reconciliation_patch["token_sums_store"] = scoped_sums

    if isinstance(usage, dict):
        token_diffs: dict[str, dict[str, int | None]] = {}
        any_src_token = False
        for src_key in fields:
            src_val = usage.get(src_key)
            if _is_int_not_bool(src_val):
                if src_key != "http_attempts":
                    any_src_token = True
                st_val = scoped_sums.get(src_key)
                if st_val != src_val:
                    token_diffs[src_key] = {"source": src_val, "store": st_val}
        if not any_src_token:
            warnings.append(
                f"{summary_path.name} has null token usage totals; skipped token reconciliation"
            )
        reconciliation_patch["token_diffs"] = token_diffs
        if token_diffs:
            errors.append(f"Token/attempt ledger mismatch vs {summary_path.name}: {token_diffs}")

    return reconciliation_patch, errors, warnings


def _verify_source_run_coverage(
    root: Path,
    source_run: Path | str,
    layout: _StoreLayout,
    *,
    parquet_episode_keys: set[str],
    atif_dir_episode_keys: set[str],
    raw_episode_keys: set[str],
    raw_dir_by_key: dict[str, Path],
    per_episode_usage: dict[str, dict[str, int | None]],
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Phase 6: Reconcile store coverage, raw hashes, and token ledgers against source_run."""
    reconciliation: dict[str, Any] = {}
    errors: list[str] = []
    warnings: list[str] = []

    src_path = Path(source_run)
    if not src_path.is_dir():
        return reconciliation, [f"Source run directory does not exist: {src_path}"], warnings

    discovered = discover_run_sessions(src_path)
    expected_by_key = {
        make_episode_key(
            str(d.run_meta["run_id"]),
            str(d.run_meta["episode_id"]),
            str(d.run_meta["attempt_id"]),
        ): d.session_dir
        for d in discovered
    }
    expected_keys = set(expected_by_key.keys())
    reconciliation["expected_episodes"] = len(expected_keys)

    outputs_enabled = set((layout.store_cfg or {}).get("outputs") or [])
    present_atif = parquet_episode_keys | atif_dir_episode_keys
    if layout.has_parquet_files or layout.has_atif_dir or "atif" in outputs_enabled:
        missing_atif = sorted(expected_keys - present_atif)
        reconciliation["atif_present"] = len(expected_keys & present_atif)
        reconciliation["atif_missing"] = missing_atif
        if missing_atif:
            errors.append(f"Missing ATIF episodes from source run: {missing_atif}")

    if layout.has_raw_dir or "raw" in outputs_enabled:
        missing_raw = sorted(expected_keys - raw_episode_keys)
        reconciliation["raw_present"] = len(expected_keys & raw_episode_keys)
        reconciliation["raw_missing"] = missing_raw
        if missing_raw:
            errors.append(f"Missing raw episodes from source run: {missing_raw}")
        raw_files_checked = 0
        for ekey in sorted(expected_keys & raw_episode_keys):
            rdir = raw_dir_by_key.get(ekey)
            if rdir is None:
                parts = ekey.split("/", 2)
                if len(parts) == 3:
                    rdir = root / "raw" / make_episode_file_key(parts[0], parts[1], parts[2])
            if rdir is not None and rdir.is_dir():
                raw_files_checked += 1
                errors.extend(_reconcile_raw_with_source_session(rdir, expected_by_key[ekey], ekey))
        reconciliation["raw_sessions_compared"] = raw_files_checked

    summary_path = src_path / "summary.json"
    if summary_path.is_file() and (layout.has_parquet_files or layout.has_atif_dir):
        patch, tok_errs, tok_warns = _reconcile_source_tokens(
            summary_path, expected_keys, per_episode_usage
        )
        reconciliation.update(patch)
        errors.extend(tok_errs)
        warnings.extend(tok_warns)

    return reconciliation, errors, warnings


def verify_store(
    store_root: Path | str,
    *,
    source_run: Path | str | None = None,
) -> VerifyReport:
    """Verify internal consistency of a store (works offline without source work_dir) + optional source reconciliation."""
    root = Path(store_root)
    if not root.is_dir():
        return VerifyReport(
            store_root=root,
            ok=False,
            errors=[f"Store directory does not exist: {root}"],
        )

    resolved_root = root.resolve()
    layout, errors = _verify_store_config(root)
    warnings: list[str] = []

    checked_raw, raw_episode_keys, raw_dir_by_key, raw_errs = _verify_raw_layer(layout.raw_base)
    errors.extend(raw_errs)

    checked_parquet, parquet_episode_keys, pq_usage, pq_errs = _verify_parquet_grouped(root, layout)
    errors.extend(pq_errs)

    checked_atif_dir, atif_dir_episode_keys, atif_usage, atif_errs = _verify_atif_layer(
        layout.atif_base
    )
    errors.extend(atif_errs)

    per_episode_usage: dict[str, dict[str, int | None]] = {**pq_usage, **atif_usage}

    checked_videos, sr_errs = _verify_save_report(
        root,
        resolved_root,
        has_parquet_files=layout.has_parquet_files,
        parquet_episode_keys=parquet_episode_keys,
        raw_episode_keys=raw_episode_keys,
        atif_dir_episode_keys=atif_dir_episode_keys,
    )
    errors.extend(sr_errs)

    reconciliation: dict[str, Any] = {}
    source_checked = False
    if source_run is not None:
        source_checked = True
        reconciliation, src_errs, src_warns = _verify_source_run_coverage(
            root,
            source_run,
            layout,
            parquet_episode_keys=parquet_episode_keys,
            atif_dir_episode_keys=atif_dir_episode_keys,
            raw_episode_keys=raw_episode_keys,
            raw_dir_by_key=raw_dir_by_key,
            per_episode_usage=per_episode_usage,
        )
        errors.extend(src_errs)
        warnings.extend(src_warns)

    return VerifyReport(
        store_root=root,
        ok=(len(errors) == 0),
        checked_raw_episodes=checked_raw,
        checked_parquet_episodes=checked_parquet,
        checked_atif_dir_episodes=checked_atif_dir,
        checked_videos=checked_videos,
        source_run_checked=source_checked,
        reconciliation=reconciliation,
        errors=errors,
        warnings=warnings,
    )
