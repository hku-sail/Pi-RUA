"""Standard ATIF-v1.8 directory container writer, unpacker, and loader (R4 / §3 / §4.1)."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from traj_store.config import (
    atomic_write_bytes,
    file_lock,
    fsync_directory,
)
from traj_store.media import MediaRegistry, _inspect_image_bytes
from traj_store.models import (
    EpisodeBundle,
    EpisodeRecord,
    ExchangeRecord,
    ImageObservation,
    MediaBlob,
    validate_atif_dict,
)

_MIME_TO_EXT: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_SAFE_BLOB_ID_RE = re.compile(r"^[0-9A-Za-z._-]+$")


class AtifDirectoryError(RuntimeError):
    """Base error for ATIF directory container operations."""


class AtifDirectoryConflictError(AtifDirectoryError):
    """Raised when an ATIF directory already exists with different content without overwrite=True."""


@dataclass(frozen=True)
class AtifDirWriteResult:
    episode_key: str
    episode_file_key: str
    target_dir: Path
    trajectory_path: Path
    image_count: int
    total_bytes: int
    content_sha256: str
    skipped: bool


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _validate_blob_id(blob_id: str) -> None:
    if not blob_id or blob_id in {".", ".."} or not _SAFE_BLOB_ID_RE.match(blob_id):
        raise AtifDirectoryError(f"Unsafe or invalid blob_id: {blob_id!r}")


def _blob_filename(blob: MediaBlob) -> str:
    _validate_blob_id(blob.blob_id)
    ext = _MIME_TO_EXT.get(blob.media_type, ".png")
    return f"{blob.blob_id}{ext}"


def _rewrite_media_refs_in_content(
    content: Any,
    blob_id_to_relpath: dict[str, str],
) -> Any:
    if isinstance(content, list):
        rewritten: list[Any] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                new_part = copy.deepcopy(part)
                source = new_part.get("source")
                if isinstance(source, dict):
                    path = source.get("path")
                    if isinstance(path, str) and path.startswith("media://"):
                        bid = path[len("media://") :]
                        if bid not in blob_id_to_relpath:
                            raise AtifDirectoryError(
                                f"Trajectory references missing media blob: {path!r}"
                            )
                        source["path"] = blob_id_to_relpath[bid]
                rewritten.append(new_part)
            else:
                rewritten.append(copy.deepcopy(part))
        return rewritten
    return copy.deepcopy(content)


def rewrite_trajectory_media_to_relative_paths(
    trajectory: dict[str, Any],
    media_blobs: list[MediaBlob],
) -> dict[str, Any]:
    """Rewrite all `media://blob_XXXX` references in a trajectory to `images/blob_XXXX.<ext>`."""
    blob_map: dict[str, str] = {}
    seen_filenames: set[str] = set()
    for b in media_blobs:
        fname = _blob_filename(b)
        if b.blob_id in blob_map:
            raise AtifDirectoryError(f"Duplicate blob_id in media_blobs: {b.blob_id!r}")
        if fname in seen_filenames:
            raise AtifDirectoryError(f"Duplicate output image filename: {fname!r}")
        seen_filenames.add(fname)
        blob_map[b.blob_id] = f"images/{fname}"

    doc = copy.deepcopy(trajectory)

    for step in doc.get("steps") or []:
        if not isinstance(step, dict):
            continue
        if isinstance(step.get("message"), list):
            step["message"] = _rewrite_media_refs_in_content(step["message"], blob_map)
        obs = step.get("observation")
        if isinstance(obs, dict) and isinstance(obs.get("results"), list):
            for res in obs["results"]:
                if isinstance(res, dict) and isinstance(res.get("content"), list):
                    res["content"] = _rewrite_media_refs_in_content(res["content"], blob_map)

    extra = doc.get("extra")
    if isinstance(extra, dict) and isinstance(extra.get("content_versions"), dict):
        new_cv: dict[str, dict[str, Any]] = {}
        for key, vmap in extra["content_versions"].items():
            if not isinstance(vmap, dict):
                continue
            new_cv[key] = {
                ver: _rewrite_media_refs_in_content(val, blob_map)
                for ver, val in vmap.items()
            }
        extra["content_versions"] = new_cv

    return doc


def _rewrite_relative_paths_to_media_refs(
    content: Any,
    relpath_to_blob_id: dict[str, str],
) -> Any:
    if isinstance(content, list):
        rewritten: list[Any] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                new_part = copy.deepcopy(part)
                source = new_part.get("source")
                if isinstance(source, dict):
                    path = source.get("path")
                    if isinstance(path, str) and path in relpath_to_blob_id:
                        source["path"] = f"media://{relpath_to_blob_id[path]}"
                rewritten.append(new_part)
            else:
                rewritten.append(copy.deepcopy(part))
        return rewritten
    return copy.deepcopy(content)


def _compute_atif_dir_fingerprint(
    trajectory_bytes: bytes,
    media_blobs: list[MediaBlob],
) -> str:
    payload = {
        "trajectory_sha256": hashlib.sha256(trajectory_bytes).hexdigest(),
        "blobs": [[_blob_filename(b), b.size_bytes, b.sha256] for b in media_blobs],
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _existing_atif_dir_matches(
    target_dir: Path,
    traj_bytes: bytes,
    media_blobs: list[MediaBlob],
) -> bool:
    if target_dir.is_symlink() or not target_dir.is_dir():
        return False
    traj_path = target_dir / "trajectory.json"
    if traj_path.is_symlink() or not traj_path.is_file():
        return False
    if traj_path.read_bytes() != traj_bytes:
        return False

    expected_top = {"trajectory.json"}
    if media_blobs:
        expected_top.add("images")
    actual_top = {p.name for p in target_dir.iterdir()}
    if actual_top != expected_top:
        return False

    images_dir = target_dir / "images"
    if not media_blobs:
        return not images_dir.exists() and not images_dir.is_symlink()
    if images_dir.is_symlink() or not images_dir.is_dir():
        return False

    expected_img_names = {_blob_filename(b) for b in media_blobs}
    actual_img_names = {p.name for p in images_dir.iterdir()}
    if actual_img_names != expected_img_names:
        return False
    for b in media_blobs:
        img_p = images_dir / _blob_filename(b)
        if img_p.is_symlink() or not img_p.is_file() or img_p.read_bytes() != b.data:
            return False
    return True


def _materialize_dir_extra(
    rewritten_traj: dict[str, Any],
    *,
    exchanges: list[ExchangeRecord] | None,
    image_observations: list[ImageObservation] | None,
) -> dict[str, Any]:
    """Ensure standalone ATIF directory trajectory.json embeds exchanges and image_observations."""
    if exchanges is None and image_observations is None:
        return rewritten_traj
    extra = rewritten_traj.setdefault("extra", {})
    if isinstance(extra, dict):
        if exchanges is not None and "exchanges" not in extra:
            extra["exchanges"] = [ex.model_dump(mode="json") for ex in exchanges]
        if image_observations is not None and "image_observations" not in extra:
            extra["image_observations"] = [obs.model_dump(mode="json") for obs in image_observations]
    return rewritten_traj


def _write_atif_dir_to_target(
    *,
    episode_key: str,
    episode_file_key: str,
    trajectory: dict[str, Any],
    media_blobs: list[MediaBlob],
    target_dir: Path,
    lock_path: Path | None,
    overwrite: bool,
    exchanges: list[ExchangeRecord] | None = None,
    image_observations: list[ImageObservation] | None = None,
) -> AtifDirWriteResult:
    resolved_target = target_dir.resolve()
    rewritten_traj = rewrite_trajectory_media_to_relative_paths(trajectory, media_blobs)
    rewritten_traj = _materialize_dir_extra(
        rewritten_traj,
        exchanges=exchanges,
        image_observations=image_observations,
    )
    validate_atif_dict(rewritten_traj)

    traj_bytes = (json.dumps(rewritten_traj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    content_sha = _compute_atif_dir_fingerprint(traj_bytes, media_blobs)
    total_bytes = len(traj_bytes) + sum(len(b.data) for b in media_blobs)

    resolved_target.parent.mkdir(parents=True, exist_ok=True)

    def _do_write() -> AtifDirWriteResult:
        if resolved_target.exists() or resolved_target.is_symlink():
            if _existing_atif_dir_matches(resolved_target, traj_bytes, media_blobs):
                return AtifDirWriteResult(
                    episode_key=episode_key,
                    episode_file_key=episode_file_key,
                    target_dir=resolved_target,
                    trajectory_path=resolved_target / "trajectory.json",
                    image_count=len(media_blobs),
                    total_bytes=total_bytes,
                    content_sha256=content_sha,
                    skipped=True,
                )
            if not overwrite:
                raise AtifDirectoryConflictError(
                    f"ATIF directory already exists at {resolved_target} with different content; "
                    f"pass overwrite=True to replace"
                )

        stage_dir = (
            resolved_target.parent
            / f".{resolved_target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            if media_blobs:
                images_dir = stage_dir / "images"
                images_dir.mkdir(parents=True, exist_ok=True)
                for b in media_blobs:
                    atomic_write_bytes(images_dir / _blob_filename(b), b.data)
            atomic_write_bytes(stage_dir / "trajectory.json", traj_bytes)

            ok, errs = verify_atif_directory(stage_dir)
            if not ok:
                raise AtifDirectoryError(f"Staged ATIF directory failed self-check: {errs}")

            if not resolved_target.exists() and not resolved_target.is_symlink():
                os.replace(stage_dir, resolved_target)
                fsync_directory(resolved_target.parent)
            else:
                backup_path = (
                    resolved_target.parent
                    / f".{resolved_target.name}.bak.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                )
                os.replace(resolved_target, backup_path)
                try:
                    os.replace(stage_dir, resolved_target)
                except BaseException:
                    os.replace(backup_path, resolved_target)
                    raise
                fsync_directory(resolved_target.parent)
                if backup_path.is_dir() and not backup_path.is_symlink():
                    shutil.rmtree(backup_path, ignore_errors=True)
                else:
                    backup_path.unlink(missing_ok=True)
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        return AtifDirWriteResult(
            episode_key=episode_key,
            episode_file_key=episode_file_key,
            target_dir=resolved_target,
            trajectory_path=resolved_target / "trajectory.json",
            image_count=len(media_blobs),
            total_bytes=total_bytes,
            content_sha256=content_sha,
            skipped=False,
        )

    if lock_path is not None:
        with file_lock(lock_path):
            return _do_write()
    return _do_write()


def write_atif_directory(
    record: EpisodeRecord,
    store_root: Path | str,
    *,
    overwrite: bool = False,
) -> AtifDirWriteResult:
    """Write a self-contained ATIF-v1.8 episode directory into `<store_root>/atif/<episode_file_key>/`."""
    root = Path(store_root)
    atif_base = root / "atif"
    target_dir = atif_base / record.episode_file_key
    lock_path = atif_base / f".{record.episode_file_key}.lock"
    return _write_atif_dir_to_target(
        episode_key=record.episode_key,
        episode_file_key=record.episode_file_key,
        trajectory=record.trajectory,
        media_blobs=record.media_blobs,
        target_dir=target_dir,
        lock_path=lock_path,
        overwrite=overwrite,
        exchanges=record.exchanges,
        image_observations=record.image_observations,
    )


def _is_safe_image_relpath(relpath: str) -> bool:
    if not relpath or relpath.startswith("/") or "\\" in relpath:
        return False
    posix = PurePosixPath(relpath)
    return (
        not posix.is_absolute()
        and posix.as_posix() == relpath
        and len(posix.parts) == 2
        and posix.parts[0] == "images"
        and all(part not in {"", ".", ".."} for part in posix.parts)
    )


def _collect_image_paths_from_content(content: Any) -> list[str]:
    paths: list[str] = []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                src = part.get("source")
                if isinstance(src, dict) and isinstance(src.get("path"), str):
                    paths.append(src["path"])
    return paths


def _verify_atif_json_schema(ep_dir: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if ep_dir.is_symlink() or not ep_dir.is_dir():
        return None, [f"ATIF episode directory missing or symlinked: {ep_dir}"]
    traj_path = ep_dir / "trajectory.json"
    if traj_path.is_symlink() or not traj_path.is_file():
        return None, [f"Missing or invalid trajectory.json in {ep_dir}"]
    try:
        traj = json.loads(traj_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, [f"Failed to parse {traj_path}: {exc}"]
    if not isinstance(traj, dict):
        return None, [f"{traj_path} must contain a JSON object"]
    try:
        validate_atif_dict(traj)
    except Exception as exc:
        return None, [f"ATIF-v1.8 schema validation failed: {exc}"]
    return traj, []


def _collect_all_referenced_image_paths(traj: dict[str, Any]) -> set[str]:
    referenced_paths: set[str] = set()
    for step in traj.get("steps") or []:
        if not isinstance(step, dict):
            continue
        referenced_paths.update(_collect_image_paths_from_content(step.get("message")))
        obs = step.get("observation")
        if isinstance(obs, dict):
            for res in obs.get("results") or []:
                if isinstance(res, dict):
                    referenced_paths.update(_collect_image_paths_from_content(res.get("content")))
    extra = traj.get("extra")
    if isinstance(extra, dict) and isinstance(extra.get("content_versions"), dict):
        for vmap in extra["content_versions"].values():
            if isinstance(vmap, dict):
                for val in vmap.values():
                    referenced_paths.update(_collect_image_paths_from_content(val))
    return referenced_paths


def _verify_atif_image_refs(
    ep_dir: Path,
    resolved_ep_dir: Path,
    referenced_paths: set[str],
    *,
    verify_images: bool,
) -> list[str]:
    errors: list[str] = []
    for rel in sorted(referenced_paths):
        if rel.startswith("media://"):
            errors.append(f"Unrewritten internal media URI in ATIF directory: {rel!r}")
            continue
        if not _is_safe_image_relpath(rel):
            errors.append(f"Unsafe image relative path in trajectory.json: {rel!r}")
            continue
        img_path = ep_dir / rel
        if img_path.is_symlink() or not img_path.is_file():
            errors.append(f"Missing or symlinked image file: {rel}")
            continue
        try:
            resolved_img = img_path.resolve(strict=True)
        except OSError as exc:
            errors.append(f"Failed to resolve image file {rel}: {exc}")
            continue
        if not resolved_img.is_relative_to(resolved_ep_dir):
            errors.append(f"Image file escapes ATIF directory: {rel}")
            continue
        if verify_images:
            try:
                _inspect_image_bytes(resolved_img.read_bytes())
            except Exception as exc:
                errors.append(f"Corrupted or unreadable image file {rel}: {exc}")
    return errors


def _verify_atif_images_dir(
    images_dir: Path,
    referenced_paths: set[str],
    *,
    verify_images: bool,
) -> list[str]:
    errors: list[str] = []
    if images_dir.is_symlink():
        return ["images/ directory must not be a symlink"]
    if images_dir.exists() and not images_dir.is_dir():
        return ["images/ exists but is not a directory"]
    if not images_dir.is_dir():
        return []

    seen_stems: dict[str, str] = {}
    for entry in sorted(images_dir.iterdir()):
        rel = f"images/{entry.name}"
        if entry.is_symlink():
            errors.append(f"Symlink forbidden inside ATIF images/: {rel}")
            continue
        if not entry.is_file():
            errors.append(f"Non-regular entry inside ATIF images/: {rel}")
            continue
        if entry.stem in seen_stems:
            errors.append(
                f"Duplicate image stem inside ATIF images/: {seen_stems[entry.stem]} and {entry.name}"
            )
        else:
            seen_stems[entry.stem] = entry.name
        if verify_images and rel not in referenced_paths:
            try:
                _inspect_image_bytes(entry.read_bytes())
            except Exception as exc:
                errors.append(f"Corrupted image file in images/: {rel}: {exc}")
    return errors


def verify_atif_directory(
    atif_ep_dir: Path | str,
    *,
    verify_images: bool = True,
) -> tuple[bool, list[str]]:
    """Validate an ATIF-v1.8 directory with upstream `atif==1.8.0`, image integrity, and symlink confinement."""
    ep_dir = Path(atif_ep_dir)
    traj, schema_errs = _verify_atif_json_schema(ep_dir)
    if traj is None:
        return False, schema_errs

    resolved_ep_dir = ep_dir.resolve()
    referenced_paths = _collect_all_referenced_image_paths(traj)
    errors: list[str] = []
    errors.extend(
        _verify_atif_image_refs(
            ep_dir, resolved_ep_dir, referenced_paths, verify_images=verify_images
        )
    )
    errors.extend(
        _verify_atif_images_dir(
            ep_dir / "images", referenced_paths, verify_images=verify_images
        )
    )
    return (len(errors) == 0), errors


def load_atif_directory_bundle(
    atif_ep_dir: Path | str,
    *,
    include_media: bool = True,
) -> EpisodeBundle:
    """Load an ATIF-v1.8 directory back into a canonical EpisodeBundle (with `media://` URIs)."""
    ep_dir = Path(atif_ep_dir)
    ok, errs = verify_atif_directory(ep_dir, verify_images=include_media)
    if not ok:
        raise AtifDirectoryError(f"Invalid ATIF directory {ep_dir}: {errs}")

    traj_raw = json.loads((ep_dir / "trajectory.json").read_text(encoding="utf-8"))
    extra = _as_dict(traj_raw.get("extra"))
    outcome = _as_dict(extra.get("outcome"))
    agent = _as_dict(traj_raw.get("agent"))
    agent_extra = _as_dict(agent.get("extra"))

    # Assign collision-free blob_ids deterministically; skip PIL decode when include_media=False!
    media_blobs: list[MediaBlob] | None = [] if include_media else None
    relpath_to_blob_id: dict[str, str] = {}
    images_dir = ep_dir / "images"
    if images_dir.is_dir() and not images_dir.is_symlink():
        img_paths = sorted(
            p for p in images_dir.iterdir() if p.is_file() and not p.is_symlink()
        )
        used_blob_ids: set[str] = set()
        assigned_id_by_path: dict[Path, str] = {}
        for img_path in img_paths:
            if img_path.stem.startswith("blob_") and img_path.stem not in used_blob_ids:
                assigned_id_by_path[img_path] = img_path.stem
                used_blob_ids.add(img_path.stem)
        next_idx = 0
        for img_path in img_paths:
            if img_path not in assigned_id_by_path:
                while f"blob_{next_idx:04d}" in used_blob_ids:
                    next_idx += 1
                bid = f"blob_{next_idx:04d}"
                assigned_id_by_path[img_path] = bid
                used_blob_ids.add(bid)

        reg = MediaRegistry() if include_media else None
        for img_path in img_paths:
            rel = f"images/{img_path.name}"
            bid = assigned_id_by_path[img_path]
            relpath_to_blob_id[rel] = bid
            if include_media and reg is not None and media_blobs is not None:
                blob = reg.register_file(img_path)
                if blob.blob_id != bid:
                    blob = blob.model_copy(update={"blob_id": bid})
                media_blobs.append(blob)

    traj = copy.deepcopy(traj_raw)
    for step in traj.get("steps") or []:
        if isinstance(step, dict):
            if isinstance(step.get("message"), list):
                step["message"] = _rewrite_relative_paths_to_media_refs(
                    step["message"], relpath_to_blob_id
                )
            obs = step.get("observation")
            if isinstance(obs, dict):
                for res in obs.get("results") or []:
                    if isinstance(res, dict) and isinstance(res.get("content"), list):
                        res["content"] = _rewrite_relative_paths_to_media_refs(
                            res["content"], relpath_to_blob_id
                        )
    traj_extra = traj.get("extra")
    if isinstance(traj_extra, dict) and isinstance(traj_extra.get("content_versions"), dict):
        for key, vmap in traj_extra["content_versions"].items():
            if isinstance(vmap, dict):
                traj_extra["content_versions"][key] = {
                    ver: _rewrite_relative_paths_to_media_refs(val, relpath_to_blob_id)
                    for ver, val in vmap.items()
                }

    episode_key = str(traj_raw.get("session_id") or ep_dir.name)
    episode_file_key = str(extra.get("episode_file_key") or ep_dir.name)
    exchanges = [ExchangeRecord.model_validate(item) for item in (extra.get("exchanges") or [])]
    observations = [
        ImageObservation.model_validate(item) for item in (extra.get("image_observations") or [])
    ]
    scalars: dict[str, Any] = {
        "episode_key": episode_key,
        "episode_file_key": episode_file_key,
        "run_id": str(extra.get("run_id") or ""),
        "episode_id": str(extra.get("episode_id") or ""),
        "attempt_id": str(extra.get("attempt_id") or ""),
        "benchmark": str(extra.get("benchmark") or "unknown"),
        "suite": str(extra.get("suite") or "unknown"),
        "task": str(extra.get("task") or ""),
        "seed": int(extra.get("seed") or 0),
        "repeat": int(extra.get("repeat") or 0),
        "model": str(agent.get("model_name") or ""),
        "backend": str(agent_extra.get("backend") or ""),
        "resolved_harness_sha256": str(extra.get("resolved_harness_sha256") or ""),
        "effective_tools_sha256": str(agent_extra.get("effective_tools_sha256") or ""),
        "completeness": str(extra.get("completeness") or "wire_complete"),
        "task_success": outcome.get("task_success"),
        "accepted": bool(outcome.get("accepted", False)),
        "trainable": bool(outcome.get("trainable", False)),
        "oracle_assisted": bool(outcome.get("oracle_assisted", False)),
        "num_turns": sum(1 for s in (traj.get("steps") or []) if s.get("source") == "agent"),
    }
    return EpisodeBundle(
        episode_key=episode_key,
        episode_file_key=episode_file_key,
        revision=1,
        scalars=scalars,
        trajectory=traj,
        exchanges=exchanges,
        media_blobs=media_blobs,
        image_observations=observations,
        depth_observations=[] if include_media else None,
        extra=extra,
    )


def unpack_episode(
    store_root: Path | str,
    episode_key: str,
    output_dir: Path | str,
    *,
    overwrite: bool = False,
) -> AtifDirWriteResult:
    """Unpack one episode from a Parquet or ATIF-directory store into a validated ATIF-v1.8 directory."""
    root = Path(store_root)
    out = Path(output_dir).resolve()

    if (root / "data" / "CURRENT").is_file():
        from traj_store.storage.parquet_store import TrajectoryReader

        with TrajectoryReader(root) as reader:
            bundle = reader.get_episode(episode_key, include_media=True)
    elif (root / "atif").is_dir():
        matched_dir: Path | None = None
        for ep_dir in sorted(p for p in (root / "atif").iterdir() if p.is_dir() and not p.is_symlink()):
            if ep_dir.name.startswith("."):
                continue
            if ep_dir.name == episode_key:
                matched_dir = ep_dir
                break
            traj_p = ep_dir / "trajectory.json"
            if not traj_p.is_file() or traj_p.is_symlink():
                continue
            try:
                head = json.loads(traj_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(head, dict) and head.get("session_id") == episode_key:
                matched_dir = ep_dir
                break
        if matched_dir is None:
            raise KeyError(f"Episode {episode_key!r} not found in {root / 'atif'}")
        bundle = load_atif_directory_bundle(matched_dir, include_media=True)
    else:
        raise FileNotFoundError(f"No ATIF Parquet or directory container found in {root}")

    return _write_atif_dir_to_target(
        episode_key=bundle.episode_key,
        episode_file_key=bundle.episode_file_key,
        trajectory=bundle.trajectory,
        media_blobs=bundle.media_blobs or [],
        target_dir=out,
        lock_path=None,
        overwrite=overwrite,
        exchanges=bundle.exchanges,
        image_observations=bundle.image_observations,
    )
