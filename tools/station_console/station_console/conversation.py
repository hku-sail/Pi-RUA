"""Station adapter over the unmodified shared Trace archive parser."""

import gzip
import json
import re
import threading
from pathlib import Path

from viewer.trace_data import build_workdir_episode_detail, index_session_media, resolve_exchange_root

LOCK = threading.RLock()
CACHE = {}


def session_for(run):
    sessions = sorted((Path(run) / "agent/result/sessions").glob("*"))
    sessions = [p for p in sessions if (p / "trajectory.jsonl").exists()]
    if not sessions:
        return None
    if len(sessions) != 1:
        raise ValueError("Multiple sessions; open shared Trace to select the session")
    return sessions[0]


def detail(run):
    session = session_for(run)
    if not session:
        return dict(conversation=dict(messages=[]), exchanges=[], revision="pending")
    root, _ = resolve_exchange_root(session)
    files = list(root.glob("*/*")) + [session / "trajectory.jsonl"]
    signature = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files if p.is_file())
    with LOCK:
        key = str(run)
        if key in CACHE and CACHE[key][0] == signature:
            return CACHE[key][1]
        value = build_workdir_episode_detail(dict(sessionDir=session), dict(episode=Path(run).name))
        # Serve only the same indexed image artifacts as shared Trace, via station-scoped routes.
        encoded = json.dumps(value).replace(
            "/media/" + Path(run).name + "/", "/api/runs/" + Path(run).name + "/conversation/media/"
        )
        value = json.loads(encoded)
        value["exchanges"] = []
        for path in sorted(root.glob("exchange_*")):
            if not path.is_dir():
                continue
            meta_path = path / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            value["exchanges"].append(
                dict(
                    id=path.name,
                    complete=bool(meta.get("complete")),
                    response_archived=(path / "response.body.gz").exists(),
                    request_available=(path / "request.provider.json.gz").exists(),
                    started_at=meta.get("started_at"),
                    finished_at=meta.get("finished_at"),
                    status=meta.get("status")
                    or ("interrupted" if (Path(run) / "summary.json").exists() else "pending"),
                )
            )
        timing = {int(e["id"].split("_")[-1]): e for e in value["exchanges"]}
        for message in value["conversation"]["messages"]:
            clock = timing.get(message.get("request_call"), {})
            message["recorded_at"] = (
                clock.get("finished_at") if message["role"] == "assistant" else clock.get("started_at")
            )

        import hashlib

        value["revision"] = hashlib.sha256(repr(signature).encode()).hexdigest()
        if len(CACHE) > 8:
            CACHE.clear()
        CACHE[key] = (signature, value)
        return value


def request_detail(run, exchange):
    if not re.fullmatch(r"exchange_\d+", exchange):
        raise ValueError("Invalid exchange ID")
    session = session_for(run)
    if not session:
        raise ValueError("No session")
    root, _ = resolve_exchange_root(session)
    path = root / exchange
    request = path / "request.provider.json.gz"
    if not request.exists():
        raise ValueError("Actual provider request has not been archived yet")
    result = dict(
        exchange=exchange,
        stage="actual provider request",
        request=json.loads(gzip.decompress(request.read_bytes())),
        response=None,
        status="waiting",
        meta=None,
    )
    response = path / "response.body.gz"
    if response.exists():
        # Full original SSE is available without reconstructing or dropping reasoning deltas.
        result.update(
            response=gzip.decompress(response.read_bytes()).decode("utf-8", errors="replace"),
            status="response_archived",
        )
    meta = path / "meta.json"
    if meta.exists():
        fields = json.loads(meta.read_text())
        result["meta"] = {
            k: fields[k]
            for k in (
                "index",
                "status",
                "http_status",
                "complete",
                "started_at",
                "finished_at",
                "usage",
                "error",
                "response_error",
                "client_disconnected",
            )
            if k in fields
        }
    return result


def media_path(run, filename):
    session = session_for(run)
    if not session or Path(filename).name != filename:
        raise ValueError("Invalid media")
    path = index_session_media(session).get(filename)
    if not path or Path(path).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        raise ValueError("Image not found")
    return Path(path)
