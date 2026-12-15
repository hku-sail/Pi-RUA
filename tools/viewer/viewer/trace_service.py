"""Pure-Python embedded Trace Viewer service backed by unified RunCatalogService and bounded LRU caches."""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from .catalog import RunCatalogEntry, RunCatalogService, _workdir_stamp
from .media import sanitize_json_value
from .state import BoundedLRUCache, safe_download_filename
from .study_builder import (
    RAW_RECORDS,
    build_atif_episode_summary_and_detail,
    build_traj_store_study,
    build_workdir_episode_detail,
    build_workdir_study,
    episodes_to_csv,
    index_session_media,
    is_traj_store_source,
    is_work_dir,
    load_episode_media,
    read_traj_store_wire_request,
    read_workdir_wire_request,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

TRACE_STATIC_DIR = Path(__file__).resolve().parent / "static" / "trace"
_ARTIFACTS = frozenset(
    {
        "results.json",
        "conclusions.json",
        "protocol.json",
        "validation.json",
        "episodes.csv",
        "artifact_inventory.json",
    }
)
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def list_trace_static_files() -> frozenset[str]:
    """Return exact allowlisted single-segment filenames inside `viewer/static/trace`."""
    if not TRACE_STATIC_DIR.is_dir():
        return frozenset()
    return frozenset(
        p.name
        for p in TRACE_STATIC_DIR.iterdir()
        if p.is_file() and not p.is_symlink() and p.name != "index.html"
    )


def _pick_default_runs(runs: Sequence[dict[str, Any]], max_count: int = 3) -> list[str]:
    active = [r for r in runs if not r.get("archived_ui")]
    pool = active or list(runs)
    chosen: list[str] = []

    def add(r: dict[str, Any]) -> None:
        if len(chosen) < max_count and r["id"] not in chosen:
            chosen.append(r["id"])

    for r in pool:
        if r.get("is_running"):
            add(r)
    for r in pool:
        if r.get("pinned"):
            add(r)
    for r in pool:
        st = r.get("stats") or {}
        if (st.get("valid") or 0) > 0 or (st.get("running") or 0) > 0:
            add(r)
    for r in pool:
        add(r)
    return chosen


def _parse_byte_range(range_hdr: str, total: int) -> tuple[int, int] | None:
    m = _RANGE_RE.match(range_hdr.strip())
    if not m:
        return None
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        return None
    if not start_s:
        suffix = int(end_s)
        start = max(0, total - suffix)
        end = total - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else total - 1
    if start >= total or end < start:
        return None
    return start, min(end, total - 1)


def _serve_bytes_with_range(
    request: Request,
    data: bytes,
    media_type: str,
    *,
    download_name: str | None = None,
) -> Response:
    """Serve in-memory bytes (Parquet blobs, generated JSON) with HTTP Range support."""
    total = len(data)
    base_headers: dict[str, str] = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
    if download_name:
        safe_name = safe_download_filename(download_name)
        base_headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'

    range_hdr = request.headers.get("range")
    if range_hdr:
        parsed = _parse_byte_range(range_hdr, total)
        if parsed is None:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})
        start, end = parsed
        chunk = data[start : end + 1]
        return Response(
            content=b"" if request.method == "HEAD" else chunk,
            status_code=206,
            media_type=media_type,
            headers={
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{total}",
                "Content-Length": str(len(chunk)),
            },
        )
    return Response(
        content=b"" if request.method == "HEAD" else data,
        status_code=200,
        media_type=media_type,
        headers={**base_headers, "Content-Length": str(total)},
    )


def _serve_file_with_range(request: Request, path: Path, *, download: bool = False) -> Response:
    """Stream on-disk files/videos via native Starlette FileResponse (zero full-file read_bytes)."""
    del request
    if not path.is_file():
        raise HTTPException(404, "Not found")
    mime, _ = mimetypes.guess_type(path.name)
    media_type = mime or "application/octet-stream"
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
    if download:
        safe_name = safe_download_filename(path.name)
        headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
    return FileResponse(path, media_type=media_type, headers=headers)


def _study_totals(episodes: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {
        "episodes": len(episodes),
        "completed": sum(1 for e in episodes if e.get("completed")),
        "successes": sum(1 for e in episodes if e.get("success")),
        "runtime_errors": sum(1 for e in episodes if e.get("run_error")),
        "actions": sum(int(e.get("actions") or 0) for e in episodes),
        "simulation_steps": sum(int(e.get("steps") or 0) for e in episodes),
        "verified": len(episodes),
    }


def _empty_watch_study(watch_roots: Sequence[Path], runs: Sequence[dict[str, Any]], running_count: int) -> dict[str, Any]:
    return {
        "format": "work_dir",
        "watch_mode": True,
        "watch_roots": [str(p) for p in watch_roots],
        "available_runs_count": len(runs),
        "running_runs_count": running_count,
        "selected_runs": [],
        "name": "No experiments selected",
        "label": f"{len(runs)} discovered runs",
        "root": " | ".join(str(p) for p in watch_roots),
        "generated_at": utc_now_iso(),
        "complete": True,
        "task": "Select one or more runs from the Experiments tab to inspect or compare.",
        "protocol": {"task": "Multi-run watch mode"},
        "aggregates": [],
        "totals": _study_totals(()),
        "episodes": [],
        "validation": {"checks": {}},
        "limitations": ["Watch mode dynamically discovers running and completed experiments under configured watch roots."],
    }


def _empty_root_study(root: Path, label: str) -> dict[str, Any]:
    return {
        "name": root.name,
        "label": label,
        "root": str(root),
        "format": "work_dir",
        "generated_at": utc_now_iso(),
        "complete": True,
        "task": root.name,
        "protocol": {},
        "aggregates": [],
        "totals": _study_totals(()),
        "episodes": [],
        "validation": {"checks": {}},
        "limitations": [],
    }


class TraceService:
    """In-process Pure-Python Trace Viewer service backed by unified RunCatalogService."""

    def __init__(
        self,
        *,
        catalog: RunCatalogService | None = None,
        study_cache: BoundedLRUCache[str, tuple[str, dict[str, Any], dict[str, Any]]] | None = None,
        watch_roots: Sequence[Path] = (),
        explicit_paths: Sequence[Path] = (),
        explicit_labels: Sequence[str] = (),
        meta_file_fn: Callable[[], Path | None] | None = None,
        readonly: bool = False,
        workspace: Path | None = None,
        allowed_roots: Sequence[Path] = (),
    ) -> None:
        if catalog is not None:
            self.catalog = catalog
            self.watch_roots = list(catalog.watch_roots)
            self.explicit_entries = list(catalog.explicit_entries)
            self.readonly = catalog.readonly
            self.workspace = catalog.workspace
        else:
            explicit_entries: list[tuple[Path, str]] = []
            for idx, p in enumerate(explicit_paths):
                rp = Path(p).expanduser().resolve()
                lbl = explicit_labels[idx] if idx < len(explicit_labels) and explicit_labels[idx] else rp.name
                explicit_entries.append((rp, lbl))
            self.catalog = RunCatalogService(
                workspace=workspace,
                watch_roots=watch_roots,
                explicit_entries=explicit_entries,
                allowed_external_roots=allowed_roots,
                readonly=readonly,
                meta_file_fn=meta_file_fn,
            )
            self.watch_roots = list(self.catalog.watch_roots)
            self.explicit_entries = list(self.catalog.explicit_entries)
            self.readonly = readonly
            self.workspace = self.catalog.workspace

        self.meta_file_fn = meta_file_fn or self.catalog.resolve_metadata_store_path
        self.allowed_registered_roots = self.catalog.path_guard.allowed_roots
        self.watch_mode = self.catalog.watch_mode
        self._lock = threading.RLock()
        self._study_cache = study_cache if study_cache is not None else BoundedLRUCache(maxsize=32)

    def health(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "ok": True,
            "engine": "python",
            "watch_mode": self.watch_mode,
            "watch_roots": [str(p) for p in self.watch_roots],
            "readonly": self.readonly,
        }

    def discover_runs(self, *, force_refresh: bool = False) -> list[dict[str, Any]]:
        return [entry.to_trace_dict() for entry in self.catalog.list_runs(force_refresh=force_refresh)]

    def resolve_run_root(self, run_id: str) -> Path | None:
        entry = self.catalog.get_run(run_id)
        if entry is not None:
            return entry.root
        for rp, _ in self.explicit_entries:
            if rp.name == run_id:
                return rp
        return None

    def _get_single_root_study(
        self,
        cache_key: str,
        root: Path,
        label: str,
        *,
        id_prefix: str = "",
        arm_name: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        stamp = _workdir_stamp(root)
        cached = self._study_cache.get(cache_key)
        if cached and cached[0] == stamp:
            return cached[1], cached[2]

        if is_work_dir(root):
            study, entry_map = build_workdir_study(root, label, id_prefix=id_prefix, arm_name=arm_name)
            index: dict[str, Any] = {"format": "work_dir", "root": root, "entries": entry_map}
        elif is_traj_store_source(root):
            study, ep_key_map = build_traj_store_study(root, label, id_prefix=id_prefix, arm_name=arm_name)
            index = {"format": "traj_store", "root": root, "episode_keys": ep_key_map}
        else:
            study = _empty_root_study(root, label)
            index = {"format": "work_dir", "root": root, "entries": {}}

        self._study_cache.put(cache_key, (stamp, study, index))
        return study, index

    def _get_watch_study(self, requested_run_ids: Sequence[str]) -> dict[str, Any]:
        runs = self.discover_runs()
        by_id = {r["id"]: r for r in runs}
        by_name = {r["name"]: r for r in runs}
        picked: list[dict[str, Any]] = []
        for raw_id in requested_run_ids:
            rid = str(raw_id or "").strip()
            hit = by_id.get(rid) or by_name.get(rid)
            if hit and all(x["id"] != hit["id"] for x in picked) and len(picked) < 8:
                picked.append(hit)
        if not picked:
            for rid in _pick_default_runs(runs, 3):
                if rid in by_id:
                    picked.append(by_id[rid])
        running_count = sum(1 for r in runs if r.get("is_running"))
        if not picked:
            return _empty_watch_study(self.watch_roots, runs, running_count)

        episodes: list[dict[str, Any]] = []
        aggregates: list[dict[str, Any]] = []
        sub_studies: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for run in picked:
            st, _ = self._get_single_root_study(
                f"watch:{run['id']}",
                Path(run["root"]),
                run["name"],
                id_prefix=f"{run['id']}__",
                arm_name=run["id"],
            )
            sub_studies.append((run, st))
            for ep in st.get("episodes") or []:
                episodes.append({**ep, "run_id": run["id"], "benchmark": run["benchmark"]})
            for agg in st.get("aggregates") or []:
                aggregates.append({**agg, "run_id": run["id"]})

        base = sub_studies[0][1]
        sel_runs = [r for r, _ in sub_studies]
        return {
            **base,
            "format": base.get("format", "work_dir"),
            "watch_mode": True,
            "watch_roots": [str(p) for p in self.watch_roots],
            "available_runs_count": len(runs),
            "running_runs_count": running_count,
            "selected_runs": sel_runs,
            "name": sel_runs[0]["name"] if len(sel_runs) == 1 else f"{len(sel_runs)} runs compared",
            "label": " vs ".join(r["name"] for r in sel_runs),
            "root": " | ".join(r["root"] for r in sel_runs),
            "generated_at": utc_now_iso(),
            "complete": all((not r.get("is_running")) and st.get("complete") for r, st in sub_studies),
            "aggregates": aggregates,
            "totals": _study_totals(episodes),
            "episodes": episodes,
        }

    def get_study(self, requested_run_ids: Sequence[str] = ()) -> dict[str, Any]:
        if self.watch_mode:
            return self._get_watch_study(requested_run_ids)

        if len(self.explicit_entries) == 1:
            rp, lbl = self.explicit_entries[0]
            st, _ = self._get_single_root_study(f"explicit:0:{rp}", rp, lbl)
            return {**st, "watch_mode": False}

        episodes: list[dict[str, Any]] = []
        aggregates: list[dict[str, Any]] = []
        studies: list[dict[str, Any]] = []
        for idx, (rp, lbl) in enumerate(self.explicit_entries):
            prefix = f"r{idx}__"
            st, _ = self._get_single_root_study(f"explicit:{idx}:{rp}", rp, lbl, id_prefix=prefix, arm_name=lbl)
            studies.append(st)
            episodes.extend(st.get("episodes") or [])
            aggregates.extend(st.get("aggregates") or [])
        base = studies[0]
        return {
            **base,
            "watch_mode": False,
            "name": " vs ".join(lbl for _, lbl in self.explicit_entries),
            "label": " vs ".join(lbl for _, lbl in self.explicit_entries),
            "root": " | ".join(str(rp) for rp, _ in self.explicit_entries),
            "aggregates": aggregates,
            "totals": _study_totals(episodes),
            "episodes": episodes,
        }

    def _resolve_episode(self, ep_id: str) -> dict[str, Any]:
        """Resolve an episode id via O(1) RunCatalogService.get_run (zero full-tree scans)."""
        if self.watch_mode:
            sep = ep_id.find("__")
            if sep <= 0:
                raise HTTPException(404, f"Episode not found: {ep_id}")
            run_id = ep_id[:sep]
            run_entry: RunCatalogEntry | None = self.catalog.get_run(run_id)
            if run_entry is None:
                raise HTTPException(404, f"Episode not found: {ep_id}")
            study, index = self._get_single_root_study(
                f"watch:{run_entry.run_id}",
                run_entry.root,
                run_entry.name,
                id_prefix=f"{run_entry.run_id}__",
                arm_name=run_entry.run_id,
            )
            return self._lookup_in_study_index(ep_id, study, index)

        if len(self.explicit_entries) == 1:
            rp, lbl = self.explicit_entries[0]
            study, index = self._get_single_root_study(f"explicit:0:{rp}", rp, lbl)
            return self._lookup_in_study_index(ep_id, study, index)

        for idx, (rp, lbl) in enumerate(self.explicit_entries):
            prefix = f"r{idx}__"
            if ep_id.startswith(prefix):
                study, index = self._get_single_root_study(f"explicit:{idx}:{rp}", rp, lbl, id_prefix=prefix, arm_name=lbl)
                return self._lookup_in_study_index(ep_id, study, index)
        raise HTTPException(404, f"Episode not found: {ep_id}")

    def _lookup_in_study_index(self, ep_id: str, study: dict[str, Any], index: dict[str, Any]) -> dict[str, Any]:
        fmt = index["format"]
        root: Path = index["root"]
        summary = next((e for e in (study.get("episodes") or []) if e["episode"] == ep_id), None)
        if fmt == "traj_store":
            ep_key = (index.get("episode_keys") or {}).get(ep_id)
            if not ep_key or summary is None:
                raise HTTPException(404, f"Episode not found: {ep_id}")
            return {"format": "traj_store", "root": root, "episode_key": ep_key, "summary": summary}

        entry = (index.get("entries") or {}).get(ep_id)
        if entry is None:
            raise HTTPException(404, f"Episode not found: {ep_id}")
        if summary is None:
            parent_summary = next(
                (e for e in (study.get("episodes") or []) if e.get("job_id") == entry.get("jobId")),
                None,
            )
            summary = {**(parent_summary or {}), "episode": ep_id, "orig_episode": entry["episodeId"]}
        return {"format": "work_dir", "root": root, "entry": entry, "summary": summary}

    def get_episode_detail(self, ep_id: str) -> dict[str, Any]:
        ctx = self._resolve_episode(ep_id)
        if ctx["format"] == "traj_store":
            _, detail = build_atif_episode_summary_and_detail(
                ctx["root"],
                ep_id,
                episode_key=ctx["episode_key"],
                orig_episode=ctx["summary"].get("orig_episode"),
                arm_label=ctx["summary"].get("arm"),
            )
            return detail
        try:
            return build_workdir_episode_detail(ctx["entry"], ctx["summary"])
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    def get_episode_requests(self, ep_id: str, filename: str | None = None, *, raw: bool = False) -> dict[str, Any]:
        ctx = self._resolve_episode(ep_id)
        try:
            if ctx["format"] == "traj_store":
                return read_traj_store_wire_request(ctx["root"], ep_id, ctx["episode_key"], filename, raw=raw)
            entry = ctx["entry"]
            if entry.get("sessionDir") is not None:
                return read_workdir_wire_request(entry["sessionDir"], ep_id, filename, raw=raw)
            if entry.get("atifDir") is not None:
                return read_traj_store_wire_request(
                    entry["atifDir"], ep_id, entry.get("atifEpisodeKey"), filename, raw=raw
                )
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        raise HTTPException(404, "Request not available")

    def _serve_atif_trajectory_record(self, request: Request, root: Path, episode_key: str | None) -> Response:
        from traj_store.reader import load_episode_atif

        traj = load_episode_atif(root, episode_key=episode_key)
        payload = json.dumps(
            sanitize_json_value(traj), indent=2, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        return _serve_bytes_with_range(request, payload, "application/json; charset=utf-8", download_name="trajectory.json")

    def get_episode_record_response(self, request: Request, ep_id: str, record_name: str) -> Response:
        if record_name not in RAW_RECORDS:
            raise HTTPException(404, "Record not available")
        ctx = self._resolve_episode(ep_id)
        if ctx["format"] == "traj_store":
            if record_name != "trajectory.json":
                raise HTTPException(404, "Record not available")
            return self._serve_atif_trajectory_record(request, ctx["root"], ctx["episode_key"])

        entry = ctx["entry"]
        if entry.get("sessionDir") is not None:
            sdir = entry["sessionDir"].resolve()
            target = (sdir / record_name).resolve()
            if target.is_relative_to(sdir) and target.is_file():
                return _serve_file_with_range(request, target, download=True)
        if entry.get("atifDir") is not None:
            adir = entry["atifDir"].resolve()
            ep_key = entry.get("atifEpisodeKey")
            if record_name == "trajectory.json" and ep_key is not None:
                return self._serve_atif_trajectory_record(request, adir, ep_key)
            target = (adir / record_name).resolve()
            if target.is_relative_to(adir) and target.is_file():
                return _serve_file_with_range(request, target, download=True)
            if record_name == "trajectory.json":
                return self._serve_atif_trajectory_record(request, adir, ep_key)
        raise HTTPException(404, "Record not available")

    def get_media_response(self, request: Request, ep_id: str, media_name: str) -> Response:
        if Path(media_name).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".mp4") or ".." in media_name:
            raise HTTPException(400, "Unsupported media file")
        ctx = self._resolve_episode(ep_id)
        if ctx["format"] == "traj_store":
            try:
                data, mime = load_episode_media(ctx["root"], media_name, episode_key=ctx["episode_key"])
            except FileNotFoundError as exc:
                raise HTTPException(404, "Media not available") from exc
            return _serve_bytes_with_range(request, data, mime)

        entry = ctx["entry"]
        if entry.get("sessionDir") is not None:
            session_base = Path(entry["sessionDir"]).resolve()
            target = index_session_media(session_base).get(media_name)
            if target is not None:
                try:
                    resolved_target = target.resolve()
                except OSError:
                    resolved_target = None
                if (
                    resolved_target is not None
                    and resolved_target.is_relative_to(session_base)
                    and resolved_target.is_file()
                ):
                    return _serve_file_with_range(request, resolved_target)
        if entry.get("atifDir") is not None:
            try:
                data, mime = load_episode_media(
                    entry["atifDir"], media_name, episode_key=entry.get("atifEpisodeKey")
                )
                return _serve_bytes_with_range(request, data, mime)
            except FileNotFoundError:
                pass
        raise HTTPException(404, "Media not available")

    def get_artifact_response(self, request: Request, name: str, requested_run_ids: Sequence[str] = ()) -> Response:
        if name not in _ARTIFACTS:
            raise HTTPException(404, "Artifact not available")
        download = request.query_params.get("download") == "1"
        if name == "results.json":
            study = self.get_study(requested_run_ids)
            headers = {"Content-Disposition": 'attachment; filename="results.json"'} if download else {}
            return JSONResponse(sanitize_json_value(study), headers=headers)
        if name == "episodes.csv":
            study = self.get_study(requested_run_ids)
            csv_text = episodes_to_csv(study.get("episodes") or [])
            headers = {"Cache-Control": "no-cache"}
            if download:
                headers["Content-Disposition"] = 'attachment; filename="episodes.csv"'
            return Response(content=csv_text, media_type="text/csv; charset=utf-8", headers=headers)
        if not self.watch_mode and len(self.explicit_entries) == 1:
            base = self.explicit_entries[0][0].resolve()
            target = base / name
            try:
                resolved_target = target.resolve()
            except OSError:
                resolved_target = None
            if resolved_target is not None and resolved_target.is_relative_to(base) and resolved_target.is_file():
                return _serve_file_with_range(request, resolved_target, download=download)
        raise HTTPException(404, "Artifact not available")

    @staticmethod
    def summarize_environments(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        from .catalog import summarize_environments

        return summarize_environments(runs)

    def compare_runs(
        self,
        requested_run_ids: Sequence[str],
        *,
        baseline: str | None = None,
    ) -> dict[str, Any]:
        return self.catalog.compare_runs(requested_run_ids, baseline=baseline)


__all__ = [
    "TRACE_STATIC_DIR",
    "TraceService",
    "_serve_bytes_with_range",
    "_serve_file_with_range",
    "list_trace_static_files",
]
