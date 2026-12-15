"""Unified read facade over raw session directories, ATIF directories, and Parquet stores.

Provides a single Python API (`load_episode_atif`, `load_episode_bundle`, `load_episode_media`,
`list_episode_wire_files`, `list_store_episodes`, `read_episode_wire_request`) used by
`tools/viewer` and analysis scripts. When invoked from a Python environment without
`pyarrow`/`duckdb` (for example the viewer/planner venv), Parquet Store reads transparently
delegate to a persistent `.venvs/traj-tools/bin/python -m traj_store.reader --stdio-worker`
process that reuses an in-process `ReaderPool` and bounded Row-Group LRU cache.
"""

from __future__ import annotations

import atexit
import base64
import json
import mimetypes
import os
import select
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal

from traj_store.atif_io import load_atif_directory_bundle
from traj_store.ingest import ingest_session
from traj_store.ingest.pipeline import (
    iter_wire_exchange_dirs,
    read_exchange_meta,
    read_maybe_gzip_bytes,
    safe_resolve_session_relpath,
)
from traj_store.models import (
    DepthObservation,
    EpisodeBundle,
    EpisodeRecord,
    ExchangeRecord,
    ImageObservation,
    MediaBlob,
    reconstruct_exchange_context,
)

SourceKind = Literal["parquet_store", "atif_dir", "atif_store", "raw_session", "unknown"]

_FALLBACK_SCALAR_FIELDS: tuple[str, ...] = (
    "episode_key",
    "episode_file_key",
    "episode_content_sha256",
    "revision",
    "run_id",
    "episode_id",
    "attempt_id",
    "benchmark",
    "suite",
    "task",
    "seed",
    "repeat",
    "model",
    "backend",
    "protocol",
    "harness_schema_version",
    "resolved_harness_sha256",
    "effective_tools_sha256",
    "effective_prompt_sha256",
    "completeness",
    "calibration_precision",
    "alignment_matched",
    "alignment_ambiguous",
    "alignment_unmatched",
    "task_success",
    "accepted",
    "trainable",
    "oracle_assisted",
    "reward",
    "chain_completed_len",
    "failure_category",
    "num_turns",
    "num_tool_calls",
    "num_steps",
    "num_media_blobs",
    "num_image_observations",
    "total_tokens",
    "cumulative_input_tokens",
    "peak_prompt_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "billing_http_attempts",
    "usage_unknown_attempts",
    "elapsed_s",
    "created_at_utc",
)

try:
    from traj_store.storage.schema import EPISODE_SCALAR_COLUMNS as _SCALAR_FIELDS
except ImportError:  # pragma: no cover - lightweight venv without pyarrow
    _SCALAR_FIELDS = _FALLBACK_SCALAR_FIELDS

_DEFAULT_HELPER_IDLE_TIMEOUT_S = 300.0


def _has_parquet_runtime() -> bool:
    try:
        import duckdb  # noqa: F401
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def _find_traj_tools_python() -> Path | None:
    env_py = os.environ.get("TRAJ_TOOLS_PYTHON")
    if env_py:
        cand = Path(env_py)
        if cand.is_file():
            return cand
    repo_root = Path(__file__).resolve().parents[3]
    cand = repo_root / ".venvs" / "traj-tools" / "bin" / "python"
    if cand.is_file():
        return cand
    return None


def _build_helper_env() -> dict[str, str]:
    env = dict(os.environ)
    traj_pkg_root = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{traj_pkg_root}:{existing_pp}" if existing_pp else traj_pkg_root
    return env


class _TrajHelperWorker:
    """Thread-safe persistent JSONL stdio worker reusing traj-tools Python + ReaderPool."""

    def __init__(self, *, idle_timeout_s: float = _DEFAULT_HELPER_IDLE_TIMEOUT_S) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_buf: deque[str] = deque(maxlen=64)
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None
        self._last_used = 0.0
        self._idle_timeout_s = idle_timeout_s

    @staticmethod
    def _drain_stderr(
        stream: Any,
        buf: deque[str],
        buf_lock: threading.Lock,
    ) -> None:
        try:
            while True:
                chunk = stream.readline(4096)
                if not chunk:
                    break
                cleaned = chunk.rstrip("\r\n")
                if len(cleaned) > 1024:
                    cleaned = cleaned[:1024] + "..."
                with buf_lock:
                    buf.append(cleaned)
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _snapshot_stderr(self) -> str:
        with self._stderr_lock:
            return "\n".join(self._stderr_buf).strip()

    def _effective_idle_timeout(self) -> float:
        raw = os.environ.get("TRAJ_STORE_HELPER_IDLE_TIMEOUT_S", "").strip()
        if raw:
            try:
                val = float(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
        return self._idle_timeout_s

    def _spawn_unlocked(self) -> subprocess.Popen[str]:
        py = _find_traj_tools_python()
        if py is None:
            raise RuntimeError(
                "Reading a Parquet store requires pyarrow/duckdb in the active Python environment "
                "or an available .venvs/traj-tools/bin/python (override with TRAJ_TOOLS_PYTHON)."
            )
        idle_s = self._effective_idle_timeout()
        proc = subprocess.Popen(
            [str(py), "-m", "traj_store.reader", "--stdio-worker", f"--idle-timeout={idle_s}"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=_build_helper_env(),
        )
        stderr_buf: deque[str] = deque(maxlen=64)
        stderr_lock = threading.Lock()
        stderr_thread: threading.Thread | None = None
        if proc.stderr is not None:
            stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr, stderr_buf, stderr_lock),
                name="traj-helper-stderr",
                daemon=True,
            )
            stderr_thread.start()
        self._proc = proc
        self._stderr_buf = stderr_buf
        self._stderr_lock = stderr_lock
        self._stderr_thread = stderr_thread
        self._last_used = time.monotonic()
        return proc

    def _stop_unlocked(self, *, graceful: bool = True) -> None:
        proc = self._proc
        stderr_thread = self._stderr_thread
        self._proc = None
        self._stderr_thread = None
        self._stderr_buf = deque(maxlen=64)
        self._stderr_lock = threading.Lock()
        if proc is None:
            return
        if graceful and proc.poll() is None and proc.stdin is not None:
            try:
                proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                proc.stdin.flush()
            except OSError:
                pass
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if proc.poll() is None:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        if stderr_thread is not None:
            stderr_thread.join(timeout=1.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            self._stop_unlocked(graceful=True)

    def _roundtrip_unlocked(self, request: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        idle_s = self._effective_idle_timeout()
        if self._proc is not None:
            if self._proc.poll() is not None or (time.monotonic() - self._last_used) >= idle_s:
                self._stop_unlocked(graceful=False)

        proc = self._proc if self._proc is not None else self._spawn_unlocked()
        if proc.stdin is None or proc.stdout is None:
            self._stop_unlocked(graceful=False)
            raise BrokenPipeError("traj_store helper stdio pipes are unavailable")

        proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        ready, _, _ = select.select([proc.stdout], [], [], timeout_s)
        if not ready:
            stderr_txt = self._snapshot_stderr()
            self._stop_unlocked(graceful=False)
            suffix = f": {stderr_txt}" if stderr_txt else ""
            raise TimeoutError(f"traj_store.reader helper timed out after {timeout_s}s{suffix}")

        line = proc.stdout.readline()
        if not line:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
            stderr_txt = self._snapshot_stderr()
            self._stop_unlocked(graceful=False)
            raise EOFError(f"traj_store.reader helper exited unexpectedly: {stderr_txt}")

        self._last_used = time.monotonic()
        reply = json.loads(line)
        if not isinstance(reply, dict):
            raise RuntimeError(f"Invalid helper reply: {reply!r}")
        return reply

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        timeout_s = float(os.environ.get("TRAJ_STORE_READER_TIMEOUT_S") or 60.0)
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    reply = self._roundtrip_unlocked(request, timeout_s)
                    break
                except (BrokenPipeError, EOFError, OSError) as exc:
                    last_exc = exc
                    self._stop_unlocked(graceful=False)
                    if attempt == 1:
                        raise RuntimeError(f"traj_store.reader helper failed after restart: {exc}") from exc
            else:  # pragma: no cover - defensive
                raise RuntimeError(f"traj_store.reader helper failed: {last_exc}")

        if not reply.get("ok"):
            err_msg = str(reply.get("error") or "Unknown helper error")
            err_type = str(reply.get("error_type") or "")
            if err_type == "FileNotFoundError":
                raise FileNotFoundError(err_msg)
            if err_type == "KeyError":
                raise KeyError(err_msg)
            raise RuntimeError(f"traj_store.reader helper error ({err_type or 'Error'}): {err_msg}")
        payload = reply.get("payload")
        return payload if isinstance(payload, dict) else {}


_HELPER_WORKER = _TrajHelperWorker()
atexit.register(_HELPER_WORKER.close)


def _run_traj_tools_helper(args: list[str]) -> dict[str, Any]:
    """Dispatch helper requests via persistent stdio worker (falls back to one-shot for unknown args)."""
    if args and args[0] == "list" and len(args) >= 2:
        return _HELPER_WORKER.call({"op": "episodes", "store_root": args[1]})
    if args and args[0] == "bundle" and len(args) >= 3:
        return _HELPER_WORKER.call(
            {
                "op": "bundle",
                "store_root": args[1],
                "episode_key": args[2],
                "include_media": "--no-media" not in args[3:],
            }
        )
    if args and args[0] == "media" and len(args) >= 4:
        return _HELPER_WORKER.call(
            {
                "op": "media",
                "store_root": args[1],
                "episode_key": args[2],
                "ref": args[3],
            }
        )
    if args and args[0] == "wires" and len(args) >= 2:
        return _HELPER_WORKER.call(
            {
                "op": "wires",
                "store_root": args[1],
                "episode_key": args[2] if len(args) >= 3 else None,
            }
        )

    py = _find_traj_tools_python()
    if py is None:
        raise RuntimeError(
            "Reading a Parquet store requires pyarrow/duckdb in the active Python environment "
            "or an available .venvs/traj-tools/bin/python (override with TRAJ_TOOLS_PYTHON)."
        )
    timeout_s = float(os.environ.get("TRAJ_STORE_READER_TIMEOUT_S") or 60.0)
    proc = subprocess.run(
        [str(py), "-m", "traj_store.reader", *args],
        capture_output=True,
        text=True,
        env=_build_helper_env(),
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"traj_store.reader helper failed (rc={proc.returncode}): {err}")
    return json.loads(proc.stdout)


def detect_source_kind(source: Path | str) -> SourceKind:
    """Classify a path as `parquet_store`, `atif_dir`, `atif_store`, `raw_session`, or `unknown`."""
    path = Path(source)
    if not path.exists():
        return "unknown"
    if path.is_file():
        if path.name == "trajectory.json":
            return "atif_dir"
        return "unknown"

    if (path / "trajectory.json").is_file():
        return "atif_dir"
    if (
        (path / "data" / "CURRENT").is_file()
        or (path / "data" / "manifests").is_dir()
        or (path / "CURRENT").is_file()
        or (path / "manifests").is_dir()
    ):
        return "parquet_store"
    if (path / "atif").is_dir() and any((path / "atif").glob("*/trajectory.json")):
        return "atif_store"
    if any(
        (path / name).exists()
        for name in (
            "codex_responses",
            "claude_messages",
            "pi_agent_responses",
            "events.jsonl",
            "session_events.jsonl",
            "train.jsonl",
            "model_metrics.jsonl",
        )
    ):
        return "raw_session"
    return "unknown"


def _record_to_bundle(
    record: EpisodeRecord,
    session_dir: Path,
    *,
    include_media: bool = True,
) -> EpisodeBundle:
    media_blobs: list[MediaBlob] | None = list(record.media_blobs) if include_media else None

    scalars = {k: getattr(record, k, None) for k in _SCALAR_FIELDS}
    extra = dict(record.extra)
    video_path = session_dir / "environment" / "native" / "recording.mp4"
    if video_path.is_file():
        extra.setdefault("video_local_path", str(video_path))
    return EpisodeBundle(
        episode_key=record.episode_key,
        episode_file_key=record.episode_file_key,
        revision=record.revision,
        scalars=scalars,
        trajectory=record.trajectory,
        exchanges=record.exchanges,
        media_blobs=media_blobs,
        image_observations=record.image_observations,
        depth_observations=record.depth_observations,
        extra=extra,
    )


def _bundle_to_wire_dict(bundle: EpisodeBundle, *, include_media: bool = True) -> dict[str, Any]:
    blobs_out: list[dict[str, Any]] | None = None
    if include_media and bundle.media_blobs is not None:
        blobs_out = []
        for b in bundle.media_blobs:
            d = b.model_dump(mode="json", exclude={"data"})
            if b.data is not None:
                d["data_b64"] = base64.b64encode(b.data).decode("ascii")
            blobs_out.append(d)
    depth_out: list[dict[str, Any]] | None = None
    if include_media and bundle.depth_observations is not None:
        depth_out = []
        for dep in bundle.depth_observations:
            dd = dep.model_dump(mode="json", exclude={"data"})
            if dep.data is not None:
                dd["data_b64"] = base64.b64encode(dep.data).decode("ascii")
            depth_out.append(dd)
    return {
        "episode_key": bundle.episode_key,
        "episode_file_key": bundle.episode_file_key,
        "revision": bundle.revision,
        "scalars": bundle.scalars,
        "trajectory": bundle.trajectory,
        "exchanges": [e.model_dump(mode="json") for e in bundle.exchanges],
        "media_blobs": blobs_out,
        "image_observations": [o.model_dump(mode="json") for o in bundle.image_observations],
        "depth_observations": depth_out,
        "extra": bundle.extra,
    }


def _bundle_from_wire_dict(payload: dict[str, Any]) -> EpisodeBundle:
    media_blobs: list[MediaBlob] | None = None
    if payload.get("media_blobs") is not None:
        media_blobs = []
        for item in payload["media_blobs"]:
            copy_item = dict(item)
            raw_b64 = copy_item.pop("data_b64", None)
            copy_item["data"] = base64.b64decode(raw_b64) if isinstance(raw_b64, str) and raw_b64 else b""
            media_blobs.append(MediaBlob.model_validate(copy_item))
    depth_obs: list[DepthObservation] | None = None
    if payload.get("depth_observations") is not None:
        depth_obs = []
        for item in payload["depth_observations"]:
            copy_item = dict(item)
            raw_b64 = copy_item.pop("data_b64", None)
            copy_item["data"] = base64.b64decode(raw_b64) if isinstance(raw_b64, str) and raw_b64 else b""
            depth_obs.append(DepthObservation.model_validate(copy_item))
    return EpisodeBundle(
        episode_key=str(payload["episode_key"]),
        episode_file_key=str(payload["episode_file_key"]),
        revision=int(payload.get("revision") or 0),
        scalars=dict(payload.get("scalars") or {}),
        trajectory=dict(payload.get("trajectory") or {}),
        exchanges=[ExchangeRecord.model_validate(e) for e in (payload.get("exchanges") or [])],
        media_blobs=media_blobs,
        image_observations=[
            ImageObservation.model_validate(o) for o in (payload.get("image_observations") or [])
        ],
        depth_observations=depth_obs,
        extra=dict(payload.get("extra") or {}),
    )


def _bundle_summary_row(bundle: EpisodeBundle, *, source_path: str | None = None) -> dict[str, Any]:
    row = dict(bundle.scalars)
    row.setdefault("episode_key", bundle.episode_key)
    row.setdefault("episode_file_key", bundle.episode_file_key)
    row.setdefault("revision", bundle.revision)
    if source_path is not None:
        row["source_path"] = source_path
    return row


def _normalize_parquet_store_root(path: Path) -> Path:
    if (path / "data" / "CURRENT").is_file() or (path / "data" / "manifests").is_dir():
        return path
    if path.name == "data" and ((path / "CURRENT").is_file() or (path / "manifests").is_dir()):
        return path.parent
    return path


def list_store_episodes(source: Path | str) -> list[dict[str, Any]]:
    """List episode summary dicts from a Parquet store, ATIF store, ATIF dir, or raw session dir."""
    path = Path(source)
    kind = detect_source_kind(path)
    if kind == "parquet_store":
        store_root = _normalize_parquet_store_root(path)
        if _has_parquet_runtime():
            from traj_store.storage.parquet_store import ReaderPool

            reader = ReaderPool.acquire(store_root)
            return reader.list_episodes()
        return _run_traj_tools_helper(["list", str(store_root)]).get("episodes", [])

    if kind == "atif_store":
        rows: list[dict[str, Any]] = []
        for ep_dir in sorted((path / "atif").iterdir()):
            if not ep_dir.is_dir() or not (ep_dir / "trajectory.json").is_file():
                continue
            bundle = load_atif_directory_bundle(ep_dir, include_media=False)
            rows.append(_bundle_summary_row(bundle, source_path=str(ep_dir)))
        return rows

    if kind == "atif_dir":
        ep_dir = path.parent if path.is_file() else path
        bundle = load_atif_directory_bundle(ep_dir, include_media=False)
        return [_bundle_summary_row(bundle, source_path=str(ep_dir))]

    if kind == "raw_session":
        record = ingest_session(path)
        bundle = _record_to_bundle(record, path, include_media=False)
        return [_bundle_summary_row(bundle, source_path=str(path))]

    return []


def load_episode_bundle(
    source: Path | str,
    episode_key: str | None = None,
    *,
    run_meta: dict[str, Any] | None = None,
    include_media: bool = True,
) -> EpisodeBundle:
    """Load an `EpisodeBundle` transparently from a raw session, ATIF dir/store, or Parquet store."""
    path = Path(source)
    kind = detect_source_kind(path)

    if kind == "parquet_store":
        store_root = _normalize_parquet_store_root(path)
        if _has_parquet_runtime():
            from traj_store.storage.parquet_store import ReaderPool

            reader = ReaderPool.acquire(store_root)
            if not episode_key:
                eps = reader.list_episodes()
                if not eps:
                    raise FileNotFoundError(f"No episodes found in Parquet store: {store_root}")
                episode_key = str(eps[0]["episode_key"])
            return reader.get_episode(episode_key, include_media=include_media)
        if not episode_key:
            eps = list_store_episodes(store_root)
            if not eps:
                raise FileNotFoundError(f"No episodes found in Parquet store: {store_root}")
            episode_key = str(eps[0]["episode_key"])
        args = ["bundle", str(store_root), episode_key]
        if not include_media:
            args.append("--no-media")
        payload = _run_traj_tools_helper(args)
        return _bundle_from_wire_dict(payload)

    if kind == "atif_store":
        atif_root = path / "atif"
        if episode_key:
            direct = safe_resolve_session_relpath(atif_root, episode_key)
            if direct is not None and (direct / "trajectory.json").is_file():
                return load_atif_directory_bundle(direct, include_media=include_media)
            for ep_dir in sorted(atif_root.iterdir()):
                if (ep_dir / "trajectory.json").is_file():
                    b = load_atif_directory_bundle(ep_dir, include_media=False)
                    if b.episode_key == episode_key or b.episode_file_key == episode_key:
                        return (
                            load_atif_directory_bundle(ep_dir, include_media=True)
                            if include_media
                            else b
                        )
            raise KeyError(f"Episode {episode_key!r} not found in ATIF store: {path}")
        for ep_dir in sorted(atif_root.iterdir()):
            if (ep_dir / "trajectory.json").is_file():
                return load_atif_directory_bundle(ep_dir, include_media=include_media)
        raise FileNotFoundError(f"No ATIF episodes found in {atif_root}")

    if kind == "atif_dir":
        ep_dir = path.parent if path.is_file() else path
        return load_atif_directory_bundle(ep_dir, include_media=include_media)

    if kind == "raw_session":
        record = ingest_session(path, run_meta=run_meta)
        return _record_to_bundle(record, path, include_media=include_media)

    raise FileNotFoundError(f"Unsupported or missing trajectory source: {path}")


def load_episode_atif(
    source: Path | str,
    episode_key: str | None = None,
    *,
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load the ATIF-v1.8 trajectory dict for an episode from any supported source."""
    bundle = load_episode_bundle(
        source, episode_key=episode_key, run_meta=run_meta, include_media=False
    )
    return bundle.trajectory


def _guess_mime(ref: str, fallback: str = "application/octet-stream") -> str:
    guessed, _ = mimetypes.guess_type(ref)
    return guessed or fallback


def _is_video_ref(clean_ref: str) -> bool:
    return clean_ref.endswith(".mp4") or clean_ref in {"video", "recording", "recording.mp4"}


def _load_parquet_store_media(
    store_root: Path,
    clean_ref: str,
    *,
    episode_key: str | None,
    orig_ref: str,
) -> tuple[bytes, str]:
    """Direct O(1) column-pruned media read for Parquet stores via ReaderPool (no full bundle decode)."""
    if not _has_parquet_runtime():
        if not episode_key:
            eps = list_store_episodes(store_root)
            if not eps:
                raise FileNotFoundError(f"No episodes found in Parquet store: {store_root}")
            episode_key = str(eps[0]["episode_key"])
        payload = _run_traj_tools_helper(["media", str(store_root), episode_key, clean_ref])
        return base64.b64decode(payload["data_b64"]), str(payload["media_type"])

    from traj_store.storage.parquet_store import ReaderPool

    reader = ReaderPool.acquire(store_root)
    if not episode_key:
        eps = reader.list_episodes()
        if not eps:
            raise FileNotFoundError(f"No episodes found in Parquet store: {store_root}")
        episode_key = str(eps[0]["episode_key"])

    if _is_video_ref(clean_ref):
        try:
            vid_rel = reader.get_video_relpath(episode_key)
        except KeyError as exc:
            raise FileNotFoundError(
                f"Episode {episode_key!r} not found in {store_root}"
            ) from exc
        if isinstance(vid_rel, str) and vid_rel:
            resolved_vid = safe_resolve_session_relpath(store_root, vid_rel)
            if resolved_vid is not None and resolved_vid.suffix.lower() == ".mp4" and resolved_vid.is_file():
                return resolved_vid.read_bytes(), "video/mp4"
        raise FileNotFoundError(f"Video ref {orig_ref!r} not found in {store_root} (episode={episode_key!r})")

    stem = Path(clean_ref).stem
    candidates = [clean_ref] if stem == clean_ref else [clean_ref, stem]
    for blob_cand in candidates:
        try:
            raw_bytes, mime = reader.get_blob_bytes(episode_key, blob_cand)
            return raw_bytes, mime or _guess_mime(clean_ref, "image/png")
        except KeyError:
            continue

    raise FileNotFoundError(f"Media ref {orig_ref!r} not found in {store_root} (episode={episode_key!r})")


def load_episode_media(
    source: Path | str,
    ref: str,
    *,
    episode_key: str | None = None,
) -> tuple[bytes, str]:
    """Load media bytes and MIME type for a `media://<blob_id>`, blob_id, video, or relative path."""
    path = Path(source)
    kind = detect_source_kind(path)
    clean_ref = ref[len("media://") :] if ref.startswith("media://") else ref

    if kind == "raw_session":
        resolved = safe_resolve_session_relpath(path, clean_ref)
        if resolved is not None and resolved.is_file():
            return resolved.read_bytes(), _guess_mime(resolved.name)

    if kind == "atif_dir":
        ep_dir = path.parent if path.is_file() else path
        resolved = safe_resolve_session_relpath(ep_dir, clean_ref)
        if resolved is not None and resolved.is_file():
            return resolved.read_bytes(), _guess_mime(resolved.name)

    if kind == "parquet_store":
        store_root = _normalize_parquet_store_root(path)
        return _load_parquet_store_media(
            store_root,
            clean_ref,
            episode_key=episode_key,
            orig_ref=ref,
        )

    bundle = load_episode_bundle(path, episode_key=episode_key, include_media=True)
    stem = Path(clean_ref).stem
    for blob in bundle.media_blobs or []:
        if blob.blob_id == clean_ref or blob.blob_id == stem:
            if blob.data is not None:
                return blob.data, blob.media_type or _guess_mime(clean_ref, "image/png")

    if _is_video_ref(clean_ref):
        vid_rel = (
            ((bundle.trajectory.get("extra") or {}).get("viz") or {}).get("video_relpath")
            or bundle.extra.get("video_relpath")
        )
        base_dir = path.parent if path.is_file() else path
        search_roots = [base_dir]
        if kind == "atif_dir" and base_dir.parent.name == "atif":
            search_roots.append(base_dir.parent.parent)
        candidates: list[Path] = []
        if kind == "raw_session":
            raw_vid = safe_resolve_session_relpath(base_dir, "environment/native/recording.mp4")
            if raw_vid is not None:
                candidates.append(raw_vid)
        if isinstance(vid_rel, str) and vid_rel:
            for root_cand in search_roots:
                resolved_vid = safe_resolve_session_relpath(root_cand, vid_rel)
                if resolved_vid is not None and resolved_vid.suffix.lower() == ".mp4":
                    candidates.append(resolved_vid)
        for cand in candidates:
            if cand.is_file():
                return cand.read_bytes(), "video/mp4"

    raise FileNotFoundError(f"Media ref {ref!r} not found in {path} (episode={episode_key!r})")


def list_episode_wire_files(
    source: Path | str,
    episode_key: str | None = None,
) -> list[dict[str, Any]]:
    """List wire request/response descriptors for an episode with consistent 1-based indexing."""
    path = Path(source)
    kind = detect_source_kind(path)

    if kind == "raw_session":
        entries: list[dict[str, Any]] = []
        for wire_subdir in ("codex_responses", "claude_messages", "pi_agent_responses"):
            wire_dir = path / wire_subdir
            if not wire_dir.is_dir():
                continue
            for pos, (raw_idx, ex_dir) in enumerate(iter_wire_exchange_dirs(wire_dir), start=1):
                meta = read_exchange_meta(ex_dir)
                req_file = None
                for cand in (
                    "request.training.json.gz",
                    "request.training.json",
                    "request.provider.json.gz",
                    "request.codex.json.gz",
                    "request.claude.json.gz",
                    "request.pi_agent.json.gz",
                ):
                    if (ex_dir / cand).is_file():
                        req_file = ex_dir / cand
                        break
                resp_file = None
                for cand in (
                    "response.training.body.gz",
                    "response.training.body",
                    "response.body.gz",
                    "response.codex.body.gz",
                    "response.claude.body.gz",
                    "response.pi_agent.body.gz",
                ):
                    if (ex_dir / cand).is_file():
                        resp_file = ex_dir / cand
                        break
                entries.append(
                    {
                        "index": pos,
                        "raw_index": raw_idx,
                        "exchange_id": ex_dir.name,
                        "protocol": wire_subdir,
                        "request_path": str(req_file) if req_file else None,
                        "response_path": str(resp_file) if resp_file else None,
                        "size_bytes": req_file.stat().st_size if req_file else 0,
                        "meta": meta,
                    }
                )
        return entries

    bundle = load_episode_bundle(path, episode_key=episode_key, include_media=False)
    exchanges = _extract_bundle_exchanges(bundle)
    entries = []
    for idx, ex in enumerate(exchanges, start=1):
        entries.append(
            {
                "index": idx,
                "exchange_id": str(ex.get("exchange_id") or f"exchange_{idx:04d}"),
                "protocol": str(bundle.scalars.get("protocol") or ""),
                "request_path": None,
                "response_path": None,
                "size_bytes": 0,
                "meta": {
                    "model": ex.get("model") or bundle.scalars.get("model"),
                    "status": ex.get("status"),
                    "usage": ex.get("usage"),
                    "output_step_id": ex.get("output_step_id"),
                },
            }
        )
    return entries


def _extract_bundle_exchanges(bundle: EpisodeBundle) -> list[dict[str, Any]]:
    if bundle.exchanges:
        return [ex.model_dump(mode="json") for ex in bundle.exchanges]
    raw_exchanges = (bundle.trajectory.get("extra") or {}).get("exchanges")
    if isinstance(raw_exchanges, list) and raw_exchanges:
        return [ex for ex in raw_exchanges if isinstance(ex, dict)]
    return []


def read_episode_wire_request(
    source: Path | str,
    exchange_index: int,
    episode_key: str | None = None,
) -> dict[str, Any]:
    """Read or reconstruct the JSON request payload for 1-based `exchange_index`."""
    path = Path(source)
    kind = detect_source_kind(path)
    if kind == "raw_session":
        files = list_episode_wire_files(path)
        for item in files:
            if item["index"] == exchange_index and item.get("request_path"):
                raw = read_maybe_gzip_bytes(Path(item["request_path"]))
                if raw:
                    parsed = json.loads(raw.decode("utf-8", errors="replace"))
                    if isinstance(parsed, dict):
                        return parsed
        raise FileNotFoundError(f"Exchange {exchange_index} not found in {path}")

    bundle = load_episode_bundle(path, episode_key=episode_key, include_media=False)
    exchanges = _extract_bundle_exchanges(bundle)
    if not (1 <= exchange_index <= len(exchanges)):
        raise FileNotFoundError(
            f"Exchange {exchange_index} not found in {path} (episode={episode_key!r})"
        )
    target_ex = exchanges[exchange_index - 1]
    reconstructed = reconstruct_exchange_context(bundle.trajectory, target_ex)
    return {
        "exchange_index": exchange_index,
        "exchange_id": target_ex.get("exchange_id"),
        "model": target_ex.get("model") or bundle.scalars.get("model"),
        "status": target_ex.get("status"),
        "usage": target_ex.get("usage"),
        "tools": (bundle.trajectory.get("agent") or {}).get("tool_definitions") or [],
        "input": reconstructed,
        "reconstructed_from_atif": True,
    }


def _handle_stdio_request(req: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Execute one stdio-worker RPC request and return (reply_dict, should_exit)."""
    op = str(req.get("op") or "")
    if op == "shutdown":
        return {"ok": True, "payload": {"shutdown": True}}, True
    try:
        if op in {"episodes", "list"}:
            payload: dict[str, Any] = {"episodes": list_store_episodes(str(req["store_root"]))}
        elif op == "bundle":
            include_media = bool(req.get("include_media", True))
            bundle = load_episode_bundle(
                str(req["store_root"]),
                episode_key=req.get("episode_key"),
                include_media=include_media,
            )
            payload = _bundle_to_wire_dict(bundle, include_media=include_media)
        elif op == "media":
            data, mime = load_episode_media(
                str(req["store_root"]),
                str(req["ref"]),
                episode_key=req.get("episode_key"),
            )
            payload = {
                "media_type": mime,
                "data_b64": base64.b64encode(data).decode("ascii"),
            }
        elif op == "wires":
            payload = {
                "wires": list_episode_wire_files(
                    str(req["store_root"]),
                    episode_key=req.get("episode_key"),
                )
            }
        else:
            return {"ok": False, "error": f"Unknown op: {op!r}", "error_type": "ValueError"}, False
        return {"ok": True, "payload": payload}, False
    except Exception as exc:
        return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}, False


def _run_stdio_worker(idle_timeout_s: float = _DEFAULT_HELPER_IDLE_TIMEOUT_S) -> int:
    """Serve JSONL stdio RPC requests while keeping ReaderPool warm until idle timeout or shutdown."""
    try:
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], idle_timeout_s)
            if not ready:
                break
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError as exc:
                reply = {"ok": False, "error": f"Invalid JSON: {exc}", "error_type": "ValueError"}
                should_exit = False
            else:
                if not isinstance(req, dict):
                    reply = {"ok": False, "error": "Request must be a JSON object", "error_type": "ValueError"}
                    should_exit = False
                else:
                    reply, should_exit = _handle_stdio_request(req)
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            if should_exit:
                break
    finally:
        if _has_parquet_runtime():
            from traj_store.storage.parquet_store import ReaderPool

            ReaderPool.clear_default()
    return 0


def _cli_main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        sys.stderr.write("Usage: python -m traj_store.reader <list|bundle|media|--stdio-worker> ...\n")
        return 2
    if args[0] == "--stdio-worker":
        idle_s = _DEFAULT_HELPER_IDLE_TIMEOUT_S
        for extra in args[1:]:
            if extra.startswith("--idle-timeout="):
                try:
                    val = float(extra.split("=", 1)[1])
                    if val > 0:
                        idle_s = val
                except ValueError:
                    pass
        return _run_stdio_worker(idle_timeout_s=idle_s)

    cmd = args[0]
    if cmd == "list" and len(args) >= 2:
        episodes = list_store_episodes(args[1])
        sys.stdout.write(json.dumps({"episodes": episodes}, ensure_ascii=False))
        return 0
    if cmd == "bundle" and len(args) >= 3:
        include_media = "--no-media" not in args[3:]
        bundle = load_episode_bundle(args[1], episode_key=args[2], include_media=include_media)
        sys.stdout.write(
            json.dumps(_bundle_to_wire_dict(bundle, include_media=include_media), ensure_ascii=False)
        )
        return 0
    if cmd == "media" and len(args) >= 4:
        data, mime = load_episode_media(args[1], args[3], episode_key=args[2])
        sys.stdout.write(
            json.dumps(
                {
                    "media_type": mime,
                    "data_b64": base64.b64encode(data).decode("ascii"),
                },
                ensure_ascii=False,
            )
        )
        return 0
    sys.stderr.write(f"Unknown traj_store.reader command: {args!r}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli_main())


__all__ = [
    "SourceKind",
    "detect_source_kind",
    "list_episode_wire_files",
    "list_store_episodes",
    "load_episode_atif",
    "load_episode_bundle",
    "load_episode_media",
    "read_episode_wire_request",
]
